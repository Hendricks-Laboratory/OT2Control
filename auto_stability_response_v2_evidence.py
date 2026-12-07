'''Offline-only assembly of versioned response evidence from reporting rows.

No robot, controller, file, model, or optimizer dependencies.  Raw observed
spectra must be supplied explicitly; DEBUG synthetic evidence is rejected.
'''

import datetime
import hashlib
import json
import math

from auto_stability_response_v2 import (
    RESPONSE_VERSION, StabilityResponseValidationError, calculate_well_response,
    summarize_condition,
)
from auto_stability_spectral_qc import build_stability_spectral_admissibility_records


def _timestamp(value):
    try:
        timestamp = datetime.datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    except (TypeError, ValueError) as exc:
        raise StabilityResponseValidationError('Invalid reader timestamp') from exc
    if timestamp.utcoffset() is None:
        raise StabilityResponseValidationError('Reader timestamps must include timezone')
    return timestamp


def _truth(value):
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ('true', '1'):
        return True
    if text in ('false', '0'):
        return False
    raise StabilityResponseValidationError('Ambiguous interval eligibility')


def _policy_id(response_settings, qc_settings, max_replicate_log10_sd):
    '''Content identity of all numeric response/QC settings used in this adapter.'''
    response_keys = ('decision_horizon_s', 'post_peak_horizon_s',
                     'endpoint_tolerance_s', 'min_peak_absorbance',
                     'max_peak_absorbance', 'minimum_detectable_decline')
    qc_keys = ('auto_stability_min_peak_absorbance', 'auto_stability_max_peak_absorbance',
               'auto_stability_admissible_peak_min_nm', 'auto_stability_admissible_peak_max_nm',
               'auto_stability_min_peak_prominence')
    try:
        payload = {'response_version': RESPONSE_VERSION,
                   'spectral_qc_mode': qc_settings['auto_stability_spectral_qc_mode'],
                   'response_settings': {key: float(response_settings[key]) for key in response_keys},
                   'spectral_qc_settings': {key: float(qc_settings[key]) for key in qc_keys},
                   'max_replicate_log10_sd': float(max_replicate_log10_sd)}
        encoded = json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False)
    except (KeyError, ValueError, TypeError) as exc:
        raise StabilityResponseValidationError('Invalid response policy for fingerprint') from exc
    return 'sha256:' + hashlib.sha256(encoded.encode('utf-8')).hexdigest()


def build_v2_evidence(records, expected_conditions, response_settings, qc_settings,
                      max_replicate_log10_sd):
    '''Build per-well responses and condition summaries without mutation.

    ``expected_conditions`` maps condition identities to their explicit well
    identities. Every response is derived from the saved raw-reader points,
    not a model-facing DEBUG-substituted trajectory. Missing decision-window
    spectra fail closed for that well; no substitute measurement is used.
    '''
    if (not isinstance(records, dict) or not isinstance(expected_conditions, dict)
            or not expected_conditions):
        raise StabilityResponseValidationError('Reporting records and condition mapping are required')
    evidence = records.get('raw_spectral_evidence')
    # Earlier offline review bundles omit the aggregate source label, but
    # still carry an explicit source and DEBUG flag on every evidence row.
    if not isinstance(evidence, dict) or evidence.get('evidence_source', 'raw_reader') != 'raw_reader':
        raise StabilityResponseValidationError('Immutable raw-reader evidence is required')
    if not isinstance(response_settings, dict) or not isinstance(qc_settings, dict):
        raise StabilityResponseValidationError('Response and spectral QC settings are required')
    if qc_settings.get('auto_stability_spectral_qc_mode') != 'monitor_only':
        raise StabilityResponseValidationError('Explicit Stage-14I spectral QC settings are required')
    try:
        decision_horizon = float(response_settings['decision_horizon_s'])
        qc_min = float(qc_settings['auto_stability_min_peak_absorbance'])
        qc_max = float(qc_settings['auto_stability_max_peak_absorbance'])
        response_min = float(response_settings['min_peak_absorbance'])
        response_max = float(response_settings['max_peak_absorbance'])
        peak_min_nm = float(qc_settings['auto_stability_admissible_peak_min_nm'])
        peak_max_nm = float(qc_settings['auto_stability_admissible_peak_max_nm'])
        prominence = float(qc_settings['auto_stability_min_peak_prominence'])
        post_horizon = float(response_settings['post_peak_horizon_s'])
        endpoint_tolerance = float(response_settings['endpoint_tolerance_s'])
        detectable_decline = float(response_settings['minimum_detectable_decline'])
    except (KeyError, TypeError, ValueError) as exc:
        raise StabilityResponseValidationError('Explicit response and QC bounds are required') from exc
    if not all(math.isfinite(value) for value in (
            qc_min, qc_max, response_min, response_max, peak_min_nm,
            peak_max_nm, prominence, post_horizon, endpoint_tolerance,
            detectable_decline)):
        raise StabilityResponseValidationError('Response and QC bounds must be finite')
    if (qc_min, qc_max) != (response_min, response_max):
        raise StabilityResponseValidationError('Response and spectral QC amplitude bounds must match')
    if (qc_min <= 0 or qc_max <= qc_min or peak_min_nm <= 0
            or peak_max_nm <= peak_min_nm or prominence <= 0
            or post_horizon <= 0 or endpoint_tolerance < 0 or detectable_decline <= 0):
        raise StabilityResponseValidationError('Response or QC settings are outside valid bounds')
    if not math.isfinite(decision_horizon) or decision_horizon <= 0:
        raise StabilityResponseValidationError('Decision horizon must be positive and finite')
    policy_id = _policy_id(response_settings, qc_settings, max_replicate_log10_sd)
    expected_by_well = {}
    for condition, wells in expected_conditions.items():
        if not isinstance(condition, str) or not condition.strip() or not isinstance(wells, (list, tuple)) or not wells:
            raise StabilityResponseValidationError('Each condition requires explicit well identities')
        for well in wells:
            if not isinstance(well, str) or not well.strip() or well in expected_by_well:
                raise StabilityResponseValidationError('Well identities must be unique and nonblank')
            expected_by_well[well] = condition
    trajectory_by_pair = {}
    for original in records.get('trajectory_rows', []):
        row = dict(original)
        well = str(row.get('wellname') or '').strip()
        scan = str(row.get('raw_scan_id') or '').strip()
        if well not in expected_by_well:
            continue
        if not scan or (scan, well) in trajectory_by_pair:
            raise StabilityResponseValidationError('Duplicate or blank trajectory scan identity')
        if str(row.get('condition_id') or '').strip() != expected_by_well[well]:
            raise StabilityResponseValidationError('Trajectory condition/well mismatch')
        if row.get('stability_evidence_source') != 'raw_reader' or _truth(row.get('debug_only')):
            raise StabilityResponseValidationError(
                'Synthetic or unlabelled trajectories cannot define a raw-reader reference'
            )
        trajectory_by_pair[(scan, well)] = row

    raw_rows = []
    raw_pairs = set()
    for original in evidence.get('evidence_rows', []):
        row = dict(original)
        well = str(row.get('wellname') or '').strip()
        scan = str(row.get('raw_scan_id') or '').strip()
        if well not in expected_by_well:
            continue
        if not scan or (scan, well) in raw_pairs:
            raise StabilityResponseValidationError('Duplicate or blank raw scan identity')
        raw_pairs.add((scan, well))
        trajectory = trajectory_by_pair.get((scan, well))
        if trajectory is None:
            raise StabilityResponseValidationError('Raw evidence lacks a matching trajectory')
        if row.get('stability_evidence_source') != 'raw_reader' or _truth(row.get('debug_only')):
            raise StabilityResponseValidationError('Only non-DEBUG raw-reader QC evidence is allowed')
        if str(row.get('condition_id') or '').strip() != expected_by_well[well]:
            raise StabilityResponseValidationError('Raw evidence condition/well mismatch')
        for key in ('trigger_completed_at_utc', 'scan_started_at_utc', 'scan_completed_at_utc'):
            if _timestamp(row.get(key)) != _timestamp(trajectory.get(key)):
                raise StabilityResponseValidationError('Raw/trajectory timestamps do not match')
        trigger = _timestamp(row['trigger_completed_at_utc'])
        start = (_timestamp(row['scan_started_at_utc']) - trigger).total_seconds()
        end = (_timestamp(row['scan_completed_at_utc']) - trigger).total_seconds()
        if end < start:
            raise StabilityResponseValidationError('Reader interval ends before it starts')
        trajectory_eligible = _truth(trajectory.get('metric_eligible_interval'))
        raw_eligible = _truth(row.get('metric_eligible_interval'))
        if trajectory_eligible != raw_eligible:
            raise StabilityResponseValidationError('Raw/trajectory interval eligibility differs')
        row['metric_eligible_interval'] = bool(
            raw_eligible and start >= 0 and end <= decision_horizon
        )
        row['elapsed_s_from_trigger_to_scan_start'] = start
        raw_rows.append(row)
    if raw_pairs != set(trajectory_by_pair):
        raise StabilityResponseValidationError('Trajectory lacks matching raw evidence')
    raw_evidence = {
        'evidence_rows': raw_rows,
        'spectra_by_pair': evidence.get('spectra_by_pair', {}),
    }
    qc_records = build_stability_spectral_admissibility_records(raw_evidence, qc_settings)
    qc_by_well = {row['wellname']: row for row in qc_records['per_well_rows']}
    response_by_well = {}
    missing_wells = {}
    spectra = evidence.get('spectra_by_pair', {})
    for well in sorted(expected_by_well):
        rows = [row for row in raw_rows if row['wellname'] == well and row['metric_eligible_interval']]
        rows.sort(key=lambda row: (row['elapsed_s_from_trigger_to_scan_start'], row['raw_scan_id']))
        if not rows:
            missing_wells[well] = 'no_decision_eligible_spectrum'
            continue
        first = trajectory_by_pair[(rows[0]['raw_scan_id'], well)]
        try:
            reference = float(first['reference_wavelength_nm'])
            first_lambda_max = float(first['lambda_max_nm'])
        except (KeyError, TypeError, ValueError):
            missing_wells[well] = 'missing_reference_wavelength'
            continue
        if not math.isfinite(first_lambda_max) or abs(first_lambda_max - reference) > 0.01:
            raise StabilityResponseValidationError(
                'Reference wavelength does not match the first eligible observed peak'
            )
        observations = []
        for row in rows:
            trajectory = trajectory_by_pair[(row['raw_scan_id'], well)]
            try:
                row_reference = float(trajectory['reference_wavelength_nm'])
            except (KeyError, TypeError, ValueError):
                missing_wells[well] = 'missing_reference_wavelength'
                break
            if not math.isfinite(reference) or reference <= 0 or row_reference != reference:
                raise StabilityResponseValidationError('Reference wavelength changed within a well')
            points = spectra.get((row['raw_scan_id'], well), [])
            try:
                matches = [(float(x), float(y)) for x, y in points
                           if math.isfinite(float(x)) and math.isfinite(float(y))
                           and abs(float(x) - reference) <= 0.01]
            except (TypeError, ValueError) as exc:
                raise StabilityResponseValidationError('Invalid raw spectral point') from exc
            if len(matches) != 1:
                missing_wells[well] = 'missing_or_ambiguous_raw_reference_point'
                break
            if row is rows[0]:
                try:
                    all_absorbances = [float(point[1]) for point in points
                                       if math.isfinite(float(point[1]))]
                except (TypeError, ValueError, IndexError) as exc:
                    raise StabilityResponseValidationError('Invalid first raw spectrum') from exc
                if not all_absorbances or not math.isclose(
                        matches[0][1], max(all_absorbances), rel_tol=1e-12, abs_tol=1e-12):
                    raise StabilityResponseValidationError(
                        'Reference wavelength does not identify a maximum of the first raw spectrum'
                    )
            trigger = _timestamp(row['trigger_completed_at_utc'])
            observations.append({
                'raw_scan_id': row['raw_scan_id'],
                'scan_start_s': (_timestamp(row['scan_started_at_utc']) - trigger).total_seconds(),
                'scan_end_s': (_timestamp(row['scan_completed_at_utc']) - trigger).total_seconds(),
                'absorbance': matches[0][1], 'reference_wavelength_nm': reference,
            })
        if well not in missing_wells:
            response_by_well[well] = calculate_well_response(observations, **response_settings)

    condition_summaries = {}
    for condition, wells in sorted(expected_conditions.items()):
        subset = {well: response_by_well[well] for well in wells if well in response_by_well}
        qc_subset = {well: qc_by_well[well] for well in wells if well in qc_by_well}
        summary = summarize_condition(subset, wells, max_replicate_log10_sd, qc_subset)
        summary['condition_id'] = condition
        summary['policy_id'] = policy_id
        summary['missing_evidence_by_well'] = {
            well: missing_wells[well] for well in wells if well in missing_wells
        }
        condition_summaries[condition] = summary
    return {'well_responses': response_by_well, 'spectral_qc_by_well': qc_by_well,
            'condition_summaries': condition_summaries, 'missing_wells': missing_wells,
            'evidence_source': 'raw_reader', 'policy_id': policy_id}
