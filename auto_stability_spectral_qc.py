'''Monitor-only nanocrystal spectral-admissibility evidence.

This module evaluates only immutable, blank-corrected reader spectra already
loaded by final stability reporting.  It neither opens files nor communicates
with laboratory hardware.  The resulting records are deliberately
observational in Stage 14I: they must not change scheduling, recipe selection,
model training, or condition eligibility.
'''

from __future__ import division

import math
import statistics


SPECTRAL_QC_MODE_OFF = 'off'
SPECTRAL_QC_MODE_MONITOR_ONLY = 'monitor_only'
SPECTRAL_QC_BASELINE_POINT_COUNT = 5

SPECTRAL_QC_STATUS_PASS = 'pass'
SPECTRAL_QC_STATUS_NO_DECISION_ELIGIBLE_SPECTRUM = (
    'no_decision_eligible_spectrum'
)
SPECTRAL_QC_STATUS_RAW_SPECTRUM_UNAVAILABLE = 'raw_spectrum_unavailable'
SPECTRAL_QC_STATUS_INSUFFICIENT_WAVELENGTH_POINTS = (
    'insufficient_native_wavelength_points'
)
SPECTRAL_QC_STATUS_SEPARATED_GLOBAL_MAXIMA = 'separated_global_maxima'
SPECTRAL_QC_STATUS_PEAK_AT_WAVELENGTH_BOUNDARY = (
    'peak_at_wavelength_boundary'
)
SPECTRAL_QC_STATUS_PEAK_OUTSIDE_ADMISSIBLE_RANGE = (
    'peak_outside_admissible_range'
)
SPECTRAL_QC_STATUS_PEAK_BELOW_MIN_ABSORBANCE = 'peak_below_min_absorbance'
SPECTRAL_QC_STATUS_PEAK_ABOVE_MAX_ABSORBANCE = 'peak_above_max_absorbance'
SPECTRAL_QC_STATUS_LOW_PEAK_PROMINENCE = 'low_peak_prominence'


def _text(value):
    return '' if value is None else str(value).strip()


def _finite_number(value):
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) else None


def _boolean(value):
    if isinstance(value, bool):
        return value
    return _text(value).lower() in ('1', 'true', 'yes', 'y')


def _contiguous(indices):
    '''Return whether sorted native-grid indices form one plateau.''' 
    return all(
        right == left + 1 for left, right in zip(indices, indices[1:])
    )


def evaluate_native_spectral_admissibility(points, settings):
    '''Evaluate one observed native-grid spectrum without resampling or smoothing.

    Equal-height adjacent maxima are treated as one plateau and assigned their
    arithmetic wavelength centre for the *reported descriptor* only.  Separate
    equal maxima are rejected because they do not identify one dominant peak.
    Prominence is peak height above the larger of the two edge-baseline medians;
    it uses observed samples only.
    '''
    normalized_points = []
    for point in points or []:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            continue
        wavelength = _finite_number(point[0])
        absorbance = _finite_number(point[1])
        if wavelength is not None and absorbance is not None:
            normalized_points.append((wavelength, absorbance))
    normalized_points.sort(key=lambda item: item[0])
    result = {
        'spectral_qc_status': SPECTRAL_QC_STATUS_RAW_SPECTRUM_UNAVAILABLE,
        'spectral_qc_passed': False,
        'native_point_count': len(normalized_points),
        'native_wavelength_min_nm': (
            normalized_points[0][0] if normalized_points else None
        ),
        'native_wavelength_max_nm': (
            normalized_points[-1][0] if normalized_points else None
        ),
        'dominant_peak_absorbance': None,
        'dominant_peak_plateau_start_nm': None,
        'dominant_peak_plateau_end_nm': None,
        'dominant_peak_plateau_center_nm': None,
        'dominant_peak_plateau_point_count': 0,
        'left_flank_baseline_absorbance': None,
        'right_flank_baseline_absorbance': None,
        'peak_prominence_absorbance': None,
        'peak_prominence_baseline_absorbance': None,
    }
    if not normalized_points:
        return result
    if len(normalized_points) < 3:
        result['spectral_qc_status'] = (
            SPECTRAL_QC_STATUS_INSUFFICIENT_WAVELENGTH_POINTS
        )
        return result

    peak_absorbance = max(point[1] for point in normalized_points)
    peak_indices = [
        index for index, point in enumerate(normalized_points)
        if point[1] == peak_absorbance
    ]
    result['dominant_peak_absorbance'] = peak_absorbance
    if not _contiguous(peak_indices):
        result['spectral_qc_status'] = SPECTRAL_QC_STATUS_SEPARATED_GLOBAL_MAXIMA
        return result
    start_index = peak_indices[0]
    end_index = peak_indices[-1]
    result['dominant_peak_plateau_start_nm'] = normalized_points[start_index][0]
    result['dominant_peak_plateau_end_nm'] = normalized_points[end_index][0]
    result['dominant_peak_plateau_center_nm'] = statistics.mean([
        normalized_points[index][0] for index in peak_indices
    ])
    result['dominant_peak_plateau_point_count'] = len(peak_indices)
    if start_index == 0 or end_index == len(normalized_points) - 1:
        result['spectral_qc_status'] = (
            SPECTRAL_QC_STATUS_PEAK_AT_WAVELENGTH_BOUNDARY
        )
        return result

    baseline_count = min(
        SPECTRAL_QC_BASELINE_POINT_COUNT,
        start_index,
        len(normalized_points) - end_index - 1,
    )
    if baseline_count < 1:
        result['spectral_qc_status'] = (
            SPECTRAL_QC_STATUS_INSUFFICIENT_WAVELENGTH_POINTS
        )
        return result
    left_baseline = statistics.median([
        point[1] for point in normalized_points[:baseline_count]
    ])
    right_baseline = statistics.median([
        point[1] for point in normalized_points[-baseline_count:]
    ])
    prominence_baseline = max(left_baseline, right_baseline)
    prominence = peak_absorbance - prominence_baseline
    result['left_flank_baseline_absorbance'] = left_baseline
    result['right_flank_baseline_absorbance'] = right_baseline
    result['peak_prominence_baseline_absorbance'] = prominence_baseline
    result['peak_prominence_absorbance'] = prominence

    centre = result['dominant_peak_plateau_center_nm']
    if (
            centre < settings['auto_stability_admissible_peak_min_nm']
            or centre > settings['auto_stability_admissible_peak_max_nm']):
        result['spectral_qc_status'] = (
            SPECTRAL_QC_STATUS_PEAK_OUTSIDE_ADMISSIBLE_RANGE
        )
        return result
    if peak_absorbance < settings['auto_stability_min_peak_absorbance']:
        result['spectral_qc_status'] = (
            SPECTRAL_QC_STATUS_PEAK_BELOW_MIN_ABSORBANCE
        )
        return result
    maximum = settings.get('auto_stability_max_peak_absorbance')
    if maximum is not None and peak_absorbance > maximum:
        result['spectral_qc_status'] = (
            SPECTRAL_QC_STATUS_PEAK_ABOVE_MAX_ABSORBANCE
        )
        return result
    if prominence < settings['auto_stability_min_peak_prominence']:
        result['spectral_qc_status'] = SPECTRAL_QC_STATUS_LOW_PEAK_PROMINENCE
        return result
    result['spectral_qc_status'] = SPECTRAL_QC_STATUS_PASS
    result['spectral_qc_passed'] = True
    return result


def _first_decision_eligible_rows(evidence_rows):
    '''Return one earliest fully eligible raw spectrum per logical well.''' 
    selected = {}
    for source_row in evidence_rows or []:
        if not isinstance(source_row, dict):
            continue
        row = dict(source_row)
        wellname = _text(row.get('wellname'))
        raw_scan_id = _text(row.get('raw_scan_id'))
        if not wellname or not raw_scan_id or not _boolean(
                row.get('metric_eligible_interval')):
            continue
        elapsed = _finite_number(row.get('elapsed_s_from_trigger_to_scan_start'))
        sort_key = (
            elapsed if elapsed is not None else float('inf'),
            _text(row.get('scan_started_at_utc')),
            raw_scan_id,
        )
        existing = selected.get(wellname)
        if existing is None or sort_key < existing[0]:
            selected[wellname] = (sort_key, row)
    return {wellname: value[1] for wellname, value in selected.items()}


def build_stability_spectral_admissibility_records(raw_spectral_evidence, settings):
    '''Build monitor-only per-well and condition-count spectral QC records.'''
    evidence = raw_spectral_evidence if isinstance(
        raw_spectral_evidence, dict
    ) else {}
    evidence_rows = evidence.get('evidence_rows', [])
    spectra_by_pair = evidence.get('spectra_by_pair', {})
    selected_rows = _first_decision_eligible_rows(evidence_rows)
    metadata_by_well = {}
    for source_row in evidence_rows or []:
        if not isinstance(source_row, dict):
            continue
        wellname = _text(source_row.get('wellname'))
        if not wellname:
            continue
        candidate = dict(source_row)
        elapsed = _finite_number(candidate.get(
            'elapsed_s_from_trigger_to_scan_start'
        ))
        sort_key = (
            elapsed if elapsed is not None else float('inf'),
            _text(candidate.get('scan_started_at_utc')),
            _text(candidate.get('raw_scan_id')),
        )
        existing = metadata_by_well.get(wellname)
        if existing is None or sort_key < existing[0]:
            metadata_by_well[wellname] = (sort_key, candidate)
    known_wells = sorted(metadata_by_well)
    per_well_rows = []
    for wellname in known_wells:
        source = selected_rows.get(wellname)
        metadata = source or metadata_by_well[wellname][1]
        row = {
            'wellname': wellname,
            'spectral_qc_mode': settings.get('auto_stability_spectral_qc_mode'),
            'spectral_qc_snapshot_raw_scan_id': '',
            'spectral_qc_snapshot_elapsed_s_from_trigger_to_scan_start': None,
            'reader_location': _text(metadata.get('reader_location')),
            'condition_id': _text(metadata.get('condition_id')),
            'batch_number': metadata.get('batch_number', ''),
            'reaction_number': metadata.get('reaction_number', ''),
            'spectral_qc_status': SPECTRAL_QC_STATUS_NO_DECISION_ELIGIBLE_SPECTRUM,
            'spectral_qc_passed': False,
            'admissible_peak_min_nm': settings.get(
                'auto_stability_admissible_peak_min_nm'
            ),
            'admissible_peak_max_nm': settings.get(
                'auto_stability_admissible_peak_max_nm'
            ),
            'minimum_peak_absorbance': settings.get(
                'auto_stability_min_peak_absorbance'
            ),
            'maximum_peak_absorbance': settings.get(
                'auto_stability_max_peak_absorbance'
            ),
            'minimum_peak_prominence': settings.get(
                'auto_stability_min_peak_prominence'
            ),
        }
        if source is not None:
            row.update({
                'spectral_qc_snapshot_raw_scan_id': _text(
                    source.get('raw_scan_id')
                ),
                'spectral_qc_snapshot_elapsed_s_from_trigger_to_scan_start': (
                    _finite_number(source.get(
                        'elapsed_s_from_trigger_to_scan_start'
                    ))
                ),
                'reader_location': _text(source.get('reader_location')),
                'condition_id': _text(source.get('condition_id')),
                'batch_number': source.get('batch_number', ''),
                'reaction_number': source.get('reaction_number', ''),
            })
            points = spectra_by_pair.get((
                _text(source.get('raw_scan_id')), wellname
            ), [])
            row.update(evaluate_native_spectral_admissibility(points, settings))
        else:
            # Keep the CSV schema consistent without claiming that an absent
            # eligible scan was an evaluated empty spectrum.
            row.update(evaluate_native_spectral_admissibility([], settings))
            row['spectral_qc_status'] = (
                SPECTRAL_QC_STATUS_NO_DECISION_ELIGIBLE_SPECTRUM
            )
        per_well_rows.append(row)

    grouped = {}
    for row in per_well_rows:
        group_key = (
            _text(row.get('condition_id')),
            _text(row.get('batch_number')),
        )
        grouped.setdefault(group_key, []).append(row)
    condition_rows = []
    for group_key in sorted(grouped):
        rows = grouped[group_key]
        condition_rows.append({
            'condition_id': group_key[0],
            'batch_number': group_key[1],
            'spectral_qc_mode': settings.get('auto_stability_spectral_qc_mode'),
            'well_count': len(rows),
            'pass_count': sum(bool(row['spectral_qc_passed']) for row in rows),
            'fail_count': sum(not bool(row['spectral_qc_passed']) for row in rows),
            'not_evaluated_count': sum(
                row['spectral_qc_status'] ==
                SPECTRAL_QC_STATUS_NO_DECISION_ELIGIBLE_SPECTRUM
                for row in rows
            ),
            'condition_qc_status': 'monitor_only_not_gated',
        })
    return {
        'mode': settings.get('auto_stability_spectral_qc_mode', SPECTRAL_QC_MODE_OFF),
        'per_well_rows': per_well_rows,
        'condition_rows': condition_rows,
    }
