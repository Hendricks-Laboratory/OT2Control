'''Hardware-free, versioned candidate optical-retention response.

This module is not connected to controller execution or model selection.
It computes only from explicitly supplied, completed reader intervals and
never replaces missing or censored observations with numeric model targets.
'''

import math
import statistics

from auto_stability import compute_stability_metrics


RESPONSE_VERSION = 'fixed_reference_post_peak_log_retention_v2'


class StabilityResponseValidationError(ValueError):
    '''Inputs do not support an unambiguous auditable calculation.'''


def _finite(value, name):
    if isinstance(value, bool):
        raise StabilityResponseValidationError('{} must be finite'.format(name))
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise StabilityResponseValidationError('{} must be finite'.format(name)) from exc
    if not math.isfinite(value):
        raise StabilityResponseValidationError('{} must be finite'.format(name))
    return value


def calculate_well_response(observations, decision_horizon_s,
                            post_peak_horizon_s, endpoint_tolerance_s,
                            min_peak_absorbance, max_peak_absorbance,
                            minimum_detectable_decline):
    '''Evaluate real, full reader intervals at one preselected wavelength.

    Observations contain raw_scan_id, scan_start_s, scan_end_s, absorbance,
    and reference_wavelength_nm. The provided times are relative to trigger
    completion. Only full intervals in [0, decision_horizon] participate.
    The maximum is retrospective, with ties resolved to the earliest scan.
    Endpoint ties favor the earlier scan. No interpolation is performed.
    The configured detectable-decline threshold is an explicit experimental
    assumption, not an estimate of instrument noise.
    '''
    horizon = _finite(decision_horizon_s, 'decision_horizon_s')
    post = _finite(post_peak_horizon_s, 'post_peak_horizon_s')
    tolerance = _finite(endpoint_tolerance_s, 'endpoint_tolerance_s')
    minimum = _finite(min_peak_absorbance, 'min_peak_absorbance')
    maximum = _finite(max_peak_absorbance, 'max_peak_absorbance')
    detect = _finite(minimum_detectable_decline, 'minimum_detectable_decline')
    if horizon <= 0 or post <= 0 or tolerance < 0 or minimum <= 0 or maximum <= minimum or detect <= 0:
        raise StabilityResponseValidationError('Invalid horizon, amplitude bounds, or detectable decline')
    if not isinstance(observations, (list, tuple)):
        raise StabilityResponseValidationError('observations must be a list or tuple')
    cleaned = []
    seen_ids, seen_starts, wavelengths = set(), set(), set()
    excluded_count = 0
    for row in observations:
        if not isinstance(row, dict):
            raise StabilityResponseValidationError('Each observation must be a dictionary')
        scan_id = str(row.get('raw_scan_id') or '').strip()
        start = _finite(row.get('scan_start_s'), 'scan_start_s')
        end = _finite(row.get('scan_end_s'), 'scan_end_s')
        value = _finite(row.get('absorbance'), 'absorbance')
        wavelength = _finite(row.get('reference_wavelength_nm'), 'reference_wavelength_nm')
        if not scan_id or scan_id in seen_ids or start in seen_starts:
            raise StabilityResponseValidationError('Scan identities and start times must be unique and nonblank')
        if end < start or wavelength <= 0:
            raise StabilityResponseValidationError('Invalid scan interval or reference wavelength')
        seen_ids.add(scan_id)
        seen_starts.add(start)
        wavelengths.add(wavelength)
        if start < 0 or end > horizon:
            excluded_count += 1
            continue
        cleaned.append({'raw_scan_id': scan_id, 'scan_start_s': start,
                        'scan_end_s': end, 'absorbance': value})
    if len(wavelengths) > 1:
        raise StabilityResponseValidationError('Reference wavelength must remain fixed per well')
    cleaned.sort(key=lambda row: (row['scan_start_s'], row['raw_scan_id']))
    result = {'response_version': RESPONSE_VERSION, 'status': 'insufficient_observations',
              'reference_wavelength_nm': next(iter(wavelengths), None),
              'decision_horizon_s': horizon, 'post_peak_horizon_s': post,
              'endpoint_tolerance_s': tolerance, 'min_peak_absorbance': minimum,
              'max_peak_absorbance': maximum, 'minimum_detectable_decline': detect,
              'eligible_interval_count': len(cleaned), 'excluded_interval_count': excluded_count,
              'eligible_scan_ids': [item['raw_scan_id'] for item in cleaned],
              'peak_scan_id': None, 'peak_time_s': None, 'peak_absorbance': None,
              'endpoint_scan_id': None, 'endpoint_time_s': None, 'endpoint_absorbance': None,
              'endpoint_offset_s': None, 'elapsed_s': None, 'absolute_loss': None,
              'retention': None, 'log_loss_rate_per_s': None,
              'legacy_tail_minimum_v1_status': None,
              'legacy_tail_minimum_v1_loss_rate_absorbance_per_s': None}
    legacy = compute_stability_metrics(
        [{'timestamp_s': item['scan_start_s'],
          'reference_absorbance': item['absorbance']} for item in cleaned],
        minimum, trigger_timestamp_s=0.0, observation_window_s=horizon,
    )
    result['legacy_tail_minimum_v1_status'] = legacy.get('status')
    result['legacy_tail_minimum_v1_loss_rate_absorbance_per_s'] = legacy.get(
        'loss_rate_absorbance_per_s'
    )
    if len(cleaned) < 2:
        return result
    peak_index = max(range(len(cleaned)), key=lambda index: cleaned[index]['absorbance'])
    peak = cleaned[peak_index]
    result.update({'peak_scan_id': peak['raw_scan_id'], 'peak_time_s': peak['scan_start_s'],
                   'peak_absorbance': peak['absorbance']})
    if not minimum <= peak['absorbance'] <= maximum:
        result['status'] = 'peak_outside_absorbance_bounds'
        return result
    if peak_index == len(cleaned) - 1:
        result['status'] = 'peak_at_last_observation'
        return result
    target = peak['scan_start_s'] + post
    candidates = [(abs(row['scan_start_s'] - target), row['scan_start_s'], row)
                  for row in cleaned[peak_index + 1:]
                  if abs(row['scan_start_s'] - target) <= tolerance]
    if not candidates:
        result['status'] = 'endpoint_unobserved'
        return result
    endpoint = min(candidates, key=lambda item: (item[0], item[1]))[2]
    elapsed = endpoint['scan_start_s'] - peak['scan_start_s']
    loss = peak['absorbance'] - endpoint['absorbance']
    result.update({'endpoint_scan_id': endpoint['raw_scan_id'],
                   'endpoint_time_s': endpoint['scan_start_s'],
                   'endpoint_absorbance': endpoint['absorbance'],
                   'endpoint_offset_s': endpoint['scan_start_s'] - target,
                   'elapsed_s': elapsed, 'absolute_loss': loss})
    if endpoint['absorbance'] <= 0:
        result['status'] = 'nonpositive_endpoint'
        return result
    result['retention'] = endpoint['absorbance'] / peak['absorbance']
    if loss < detect:
        result['status'] = 'decline_below_detection_limit'
        return result
    result['log_loss_rate_per_s'] = -math.log(result['retention']) / elapsed
    result['status'] = 'eligible'
    return result


def summarize_condition(responses, expected_well_ids, max_replicate_log10_sd,
                        spectral_qc_by_well):
    '''Fail closed on missing QC, censored or inconsistent replicates.

    QC records must identify the same well and an eligible raw scan;
    ``pass`` here is an explicit prerequisite, not proof of particle identity.
    '''
    if (not isinstance(responses, dict) or not isinstance(expected_well_ids, (list, tuple))
            or not isinstance(spectral_qc_by_well, dict)):
        raise StabilityResponseValidationError('Responses and expected well identities are required')
    ids = [str(value).strip() for value in expected_well_ids]
    if not ids or any(not value for value in ids) or len(ids) != len(set(ids)):
        raise StabilityResponseValidationError('Expected well identities must be nonblank and unique')
    limit = _finite(max_replicate_log10_sd, 'max_replicate_log10_sd')
    if limit <= 0:
        raise StabilityResponseValidationError('Replicate variability limit must be positive')
    summary = {'response_version': RESPONSE_VERSION, 'status': 'incomplete',
               'expected_well_count': len(ids), 'eligible_well_count': 0,
               'well_statuses': {}, 'mean_log_loss_rate_per_s': None,
               'replicate_log10_rate_sd': None, 'max_replicate_log10_sd': limit}
    if set(responses) - set(ids) or set(spectral_qc_by_well) - set(ids):
        raise StabilityResponseValidationError('Unexpected well in condition')
    config_keys = ('decision_horizon_s', 'post_peak_horizon_s', 'endpoint_tolerance_s',
                   'min_peak_absorbance', 'max_peak_absorbance', 'minimum_detectable_decline')
    configuration = None
    values = []
    for well in ids:
        response = responses.get(well)
        if not isinstance(response, dict):
            summary['well_statuses'][well] = 'missing_well'
            continue
        if response.get('response_version') != RESPONSE_VERSION:
            raise StabilityResponseValidationError('Incompatible response version')
        if any(key not in response for key in config_keys):
            raise StabilityResponseValidationError('Missing response configuration')
        row_config = tuple(_finite(response[key], key) for key in config_keys)
        if configuration is None:
            configuration = row_config
        elif configuration != row_config:
            raise StabilityResponseValidationError('Incompatible response configuration')
        qc = spectral_qc_by_well.get(well)
        if qc is not None and not isinstance(qc, dict):
            raise StabilityResponseValidationError('Spectral QC must be an auditable record')
        qc_status = qc.get('spectral_qc_status') if qc is not None else None
        if qc_status != 'pass':
            summary['well_statuses'][well] = 'spectral_qc_{}'.format(
                str(qc_status).strip() if qc_status is not None else 'missing'
            )
            continue
        scan_id = str(qc.get('spectral_qc_snapshot_raw_scan_id') or '').strip()
        eligible_scans = response.get('eligible_scan_ids', [])
        if (str(qc.get('wellname') or '').strip() != well or not scan_id
                or not eligible_scans or scan_id != eligible_scans[0]):
            raise StabilityResponseValidationError(
                'Spectral QC must match the well and first decision-eligible scan'
            )
        status = response.get('status', 'missing_status')
        summary['well_statuses'][well] = status
        if status == 'eligible':
            rate = _finite(response.get('log_loss_rate_per_s'), 'log_loss_rate_per_s')
            if rate <= 0:
                raise StabilityResponseValidationError('Eligible rate must be positive')
            values.append(rate)
    summary['eligible_well_count'] = len(values)
    if len(values) != len(ids):
        return summary
    if len(values) < 2:
        summary['status'] = 'insufficient_replicates'
        return summary
    sd = statistics.stdev(math.log10(value) for value in values)
    summary['replicate_log10_rate_sd'] = sd
    if sd > limit:
        summary['status'] = 'replicate_variability_exceeded'
        return summary
    summary['mean_log_loss_rate_per_s'] = statistics.mean(values)
    summary['status'] = 'eligible'
    return summary
