'''Strict, default-off configuration for the observational v2 shadow model.'''

import math


class StabilityShadowConfigError(ValueError):
    '''Shadow configuration is unsupported or scientifically incomplete.'''


def parse_stability_response_config(header, stability):
    '''Choose a version without changing legacy workbooks or shadow semantics.'''
    mode = str(header.get('auto_stability_response_mode', 'legacy')).strip().lower()
    if mode in ('', 'none'):
        mode = 'legacy'
    if mode not in ('legacy', 'normalized_v2'):
        raise StabilityShadowConfigError(
            'auto_stability_response_mode must be legacy or normalized_v2')
    shadow = parse_shadow_v2_config(header, stability)
    if mode == 'normalized_v2':
        if shadow['auto_stability_shadow_v2_mode'] != 'off':
            raise StabilityShadowConfigError(
                'normalized_v2 selection and observational shadow mode are mutually exclusive')
        active_header = dict(header, auto_stability_shadow_v2_mode='shadow')
        active_settings = parse_shadow_v2_config(active_header, stability)
        active_settings['auto_stability_shadow_v2_mode'] = 'off'
        shadow.update(active_settings)
    shadow['auto_stability_response_mode'] = mode
    return shadow


def parse_shadow_v2_config(header, stability):
    '''Validate explicit v2 settings before any physical connection.

    Stage 14J4 currently supports only the existing cross-batch, targeted-mix,
    raw-reader stability-only path, where decision snapshots already exist.
    '''
    raw = str(header.get('auto_stability_shadow_v2_mode', 'off')).strip().lower()
    if raw in ('', 'off', 'none', 'false', '0'):
        return {'auto_stability_shadow_v2_mode': 'off'}
    if raw != 'shadow':
        raise StabilityShadowConfigError('auto_stability_shadow_v2_mode must be off or shadow')
    if (stability.get('auto_stability_mode') != 'stability_only'
            or stability.get('auto_stability_mixing_mode') != 'pipette_mix'
            or stability.get('auto_stability_scan_schedule') != 'each_completion'
            or stability.get('auto_stability_debug_mode') != 'off'
            or stability.get('auto_stability_spectral_qc_mode') != 'monitor_only'):
        raise StabilityShadowConfigError(
            'v2 shadow requires stability_only, pipette_mix/each_completion, '
            'raw-reader DEBUG off, and spectral_qc_mode=monitor_only'
        )
    decision = stability.get('auto_stability_decision_horizon_s')
    maximum = stability.get('auto_stability_max_observation_window_s')
    if decision is None or maximum is None or not decision < maximum:
        raise StabilityShadowConfigError(
            'v2 shadow requires a decision horizon shorter than the maximum window '
            'so the validated cross-batch decision-snapshot path is active'
        )
    parsed = {'auto_stability_shadow_v2_mode': 'shadow'}
    for key, allow_zero in (
            ('auto_stability_shadow_v2_post_peak_horizon_s', False),
            ('auto_stability_shadow_v2_endpoint_tolerance_s', True),
            ('auto_stability_shadow_v2_min_detectable_decline', False)):
        value = header.get(key)
        if isinstance(value, bool):
            raise StabilityShadowConfigError('{} must be a finite number'.format(key))
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise StabilityShadowConfigError('{} is required and must be numeric'.format(key)) from exc
        if not math.isfinite(number) or number < 0 or (not allow_zero and number == 0):
            raise StabilityShadowConfigError('{} must be finite and {}'.format(
                key, 'nonnegative' if allow_zero else 'positive'))
        parsed[key] = number
    if (parsed['auto_stability_shadow_v2_post_peak_horizon_s']
            - parsed['auto_stability_shadow_v2_endpoint_tolerance_s'] > decision):
        raise StabilityShadowConfigError('v2 post-peak endpoint cannot fit inside the decision window')
    return parsed
