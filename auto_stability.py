'''Pure configuration and metric primitives for Auto optical-stability mode.

This module intentionally has no controller, robot, plate-reader, filesystem,
or Gaussian-process imports.  Stage 12A establishes the science-facing
configuration contract and deterministic calculations before later stages add
scan scheduling, data persistence, quality control, or recipe selection.

The primary per-well metric is the post-peak loss rate at one fixed reference
wavelength::

    (A_peak - A_tail_min) / (t_tail_min - t_peak)

``A_tail_min`` is the lowest valid absorbance strictly after the first maximum
within the observation window.  A trajectory without an observed post-peak
decrease is retained as an auditable incomplete observation; it is not
silently treated as a zero-loss stable sample.
'''

from __future__ import division

import math
import statistics


class AutoStabilityValidationError(ValueError):
    '''Raised when stability settings or trajectory data are ambiguous.'''


STABILITY_MODE_OFF = 'off'
STABILITY_MODE_MONITOR = 'monitor'
STABILITY_MODE_TARGET_THEN_STABILITY = 'target_then_stability'
STABILITY_MODE_STABILITY_ONLY = 'stability_only'

STABILITY_SCAN_SCHEDULE_EACH_COMPLETION = 'each_completion'
STABILITY_SCAN_SCHEDULE_CADENCED_ACTIVE_SET = 'cadenced_active_set'

STABILITY_MIXING_MODE_PLATE_SHAKE = 'plate_shake'
STABILITY_MIXING_MODE_PIPETTE_MIX = 'pipette_mix'

# Deliberately separate from post-trigger mixing: missing Header values retain
# the validated trigger -> t0 -> post-trigger-mix sequence unchanged.
STABILITY_PRETRIGGER_MIXING_MODE_OFF = 'off'
STABILITY_PRETRIGGER_MIXING_MODE_PIPETTE_MIX = 'pipette_mix'

# This is intentionally a separate, default-off test harness rather than a
# scientific stability mode. It exists solely to exercise the Stage-12F
# controller lifecycle with real reader files but deterministic model evidence
# during a clearly labelled hardware dry debug.
STABILITY_DEBUG_MODE_OFF = 'off'
STABILITY_DEBUG_MODE_SYNTHETIC_COMPANION_EVIDENCE = (
    'synthetic_companion_evidence'
)

# Stage 14I is reporting-only.  This separate default-off control makes clear
# that spectral-admissibility evidence is not yet a model or execution gate.
STABILITY_SPECTRAL_QC_MODE_OFF = 'off'
STABILITY_SPECTRAL_QC_MODE_MONITOR_ONLY = 'monitor_only'

METRIC_STATUS_ELIGIBLE = 'eligible'
METRIC_STATUS_INSUFFICIENT_OBSERVATIONS = 'insufficient_observations'
METRIC_STATUS_LOW_SIGNAL = 'low_signal'
METRIC_STATUS_NO_POST_PEAK_DECLINE = 'no_post_peak_decline'

# Stage 13A introduces the monitoring-policy vocabulary without changing the
# existing Stage-12C scheduler.  Until the later scheduler stage explicitly
# opts into adaptive retirement, every existing workbook maps to the fixed
# window policy below.
STABILITY_RETIREMENT_POLICY_FIXED_WINDOW = 'fixed_window'
STABILITY_RETIREMENT_POLICY_ADAPTIVE_PLATEAU = 'adaptive_plateau'


def _is_blank(value):
    '''Return whether a Header/trajectory value is absent without losing zero.'''
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return str(value).strip() == ''


def _canonical_token(value):
    '''Normalize a Header choice without accepting arbitrary free text.'''
    return str(value).strip().lower().replace('-', '_').replace(' ', '_')


def canonical_reagent_name(value):
    '''Match the repository's conventional underscore-separated reagent names.'''
    if _is_blank(value):
        return ''
    return '_'.join(str(value).strip().split())


def _parse_positive_finite(value, header_name):
    '''Parse one finite, strictly positive scientific setting.'''
    if _is_blank(value):
        raise AutoStabilityValidationError(
            'Header value {} is required when auto_stability_mode is '
            'enabled.'.format(header_name)
        )
    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        raise AutoStabilityValidationError(
            'Header value {} must be a finite positive number; received '
            '{!r}.'.format(header_name, value)
        )
    if not math.isfinite(numeric_value) or numeric_value <= 0.0:
        raise AutoStabilityValidationError(
            'Header value {} must be a finite positive number; received '
            '{!r}.'.format(header_name, value)
        )
    return float(numeric_value)


def _parse_nonnegative_finite(value, header_name):
    '''Parse one finite, nonnegative scientific setting.'''
    if _is_blank(value):
        raise AutoStabilityValidationError(
            'Header value {} is required for adaptive stability retirement.'
            .format(header_name)
        )
    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        raise AutoStabilityValidationError(
            'Header value {} must be a finite nonnegative number; received '
            '{!r}.'.format(header_name, value)
        )
    if not math.isfinite(numeric_value) or numeric_value < 0.0:
        raise AutoStabilityValidationError(
            'Header value {} must be a finite nonnegative number; received '
            '{!r}.'.format(header_name, value)
        )
    return float(numeric_value)


def parse_auto_stability_header_settings(header_values):
    '''Return canonical Stage-12 stability settings from a Header mapping.

    Missing stability rows return the exact inert ``off`` configuration, so
    older workbooks retain their existing Auto behavior. ``monitor``,
    ``stability_only``, and the Stage-12F configuration contract for
    ``target_then_stability`` are accepted here. Parsing itself has no
    physical or optimizer side effect. The controller keeps any active
    selection mode fail-closed until its separate selection implementation
    has been reached and validated.
    '''
    if not isinstance(header_values, dict):
        raise AutoStabilityValidationError(
            'Header settings must be supplied as a dictionary.'
        )

    raw_mode = _canonical_token(
        header_values.get('auto_stability_mode', STABILITY_MODE_OFF)
    )
    mode_aliases = {
        '': STABILITY_MODE_OFF,
        'off': STABILITY_MODE_OFF,
        'none': STABILITY_MODE_OFF,
        'disabled': STABILITY_MODE_OFF,
        'false': STABILITY_MODE_OFF,
        '0': STABILITY_MODE_OFF,
        'monitor': STABILITY_MODE_MONITOR,
        'monitoring': STABILITY_MODE_MONITOR,
        'observe': STABILITY_MODE_MONITOR,
        'target_then_stability': STABILITY_MODE_TARGET_THEN_STABILITY,
        'target_stability': STABILITY_MODE_TARGET_THEN_STABILITY,
        'stability_only': STABILITY_MODE_STABILITY_ONLY,
    }
    if raw_mode not in mode_aliases:
        raise AutoStabilityValidationError(
            'Header value auto_stability_mode must be off, monitor, or '
            'stability_only, or target_then_stability. Received: {!r}.'.format(
                raw_mode
            )
        )

    mode = mode_aliases[raw_mode]

    raw_debug_mode = _canonical_token(
        header_values.get(
            'auto_stability_debug_mode', STABILITY_DEBUG_MODE_OFF
        )
    )
    debug_mode_aliases = {
        '': STABILITY_DEBUG_MODE_OFF,
        'off': STABILITY_DEBUG_MODE_OFF,
        'none': STABILITY_DEBUG_MODE_OFF,
        'false': STABILITY_DEBUG_MODE_OFF,
        '0': STABILITY_DEBUG_MODE_OFF,
        'synthetic_companion_evidence': (
            STABILITY_DEBUG_MODE_SYNTHETIC_COMPANION_EVIDENCE
        ),
        'synthetic': STABILITY_DEBUG_MODE_SYNTHETIC_COMPANION_EVIDENCE,
    }
    if raw_debug_mode not in debug_mode_aliases:
        raise AutoStabilityValidationError(
            'Header value auto_stability_debug_mode must be off or '
            'synthetic_companion_evidence. Received: {!r}.'.format(
                raw_debug_mode
            )
        )
    debug_mode = debug_mode_aliases[raw_debug_mode]
    if (
            debug_mode != STABILITY_DEBUG_MODE_OFF
            and mode != STABILITY_MODE_STABILITY_ONLY):
        raise AutoStabilityValidationError(
            'auto_stability_debug_mode=synthetic_companion_evidence is '
            'available only with auto_stability_mode=stability_only. It is '
            'a DEBUG-ONLY model-evidence harness, never a monitor or '
            'wavelength-targeting option.'
        )

    if mode == STABILITY_MODE_OFF:
        return {
            'auto_stability_mode': STABILITY_MODE_OFF,
            'auto_stability_debug_mode': STABILITY_DEBUG_MODE_OFF,
            'auto_stability_trigger_reagent': None,
            'auto_stability_scan_schedule': None,
            'auto_stability_observation_window_s': None,
            'auto_stability_scan_interval_s': None,
            'auto_stability_min_peak_absorbance': None,
            'auto_stability_max_peak_absorbance': None,
            'auto_stability_signal_confidence_z': None,
            'auto_stability_replicate_log10_loss_rate_sd_max': None,
            'auto_stability_mixing_mode': None,
            'auto_stability_pretrigger_mixing_mode': (
                STABILITY_PRETRIGGER_MIXING_MODE_OFF
            ),
            'auto_stability_decision_horizon_s': None,
            'auto_stability_max_observation_window_s': None,
            'auto_stability_retirement_policy': None,
            'auto_stability_plateau_max_absorbance_slope_per_s': None,
            'auto_stability_spectral_qc_mode': STABILITY_SPECTRAL_QC_MODE_OFF,
            'auto_stability_admissible_peak_min_nm': None,
            'auto_stability_admissible_peak_max_nm': None,
            'auto_stability_min_peak_prominence': None,
        }

    trigger_reagent = canonical_reagent_name(
        header_values.get('auto_stability_trigger_reagent')
    )
    if not trigger_reagent:
        raise AutoStabilityValidationError(
            'Header value auto_stability_trigger_reagent is required when '
            'auto_stability_mode is enabled.'
        )

    raw_schedule = _canonical_token(
        header_values.get(
            'auto_stability_scan_schedule',
            STABILITY_SCAN_SCHEDULE_CADENCED_ACTIVE_SET
        )
    )
    schedule_aliases = {
        'each_completion': STABILITY_SCAN_SCHEDULE_EACH_COMPLETION,
        'each_complete': STABILITY_SCAN_SCHEDULE_EACH_COMPLETION,
        'cadenced_active_set': STABILITY_SCAN_SCHEDULE_CADENCED_ACTIVE_SET,
        'cadenced': STABILITY_SCAN_SCHEDULE_CADENCED_ACTIVE_SET,
        'active_set': STABILITY_SCAN_SCHEDULE_CADENCED_ACTIVE_SET,
        'default': STABILITY_SCAN_SCHEDULE_CADENCED_ACTIVE_SET,
        '': STABILITY_SCAN_SCHEDULE_CADENCED_ACTIVE_SET,
    }
    if raw_schedule not in schedule_aliases:
        raise AutoStabilityValidationError(
            'Header value auto_stability_scan_schedule must be '
            'each_completion or cadenced_active_set. Received: {!r}.'
            .format(raw_schedule)
        )
    scan_schedule = schedule_aliases[raw_schedule]

    raw_mixing_mode = _canonical_token(
        header_values.get(
            'auto_stability_mixing_mode',
            STABILITY_MIXING_MODE_PLATE_SHAKE
        )
    )
    mixing_aliases = {
        '': STABILITY_MIXING_MODE_PLATE_SHAKE,
        'plate_shake': STABILITY_MIXING_MODE_PLATE_SHAKE,
        'shake': STABILITY_MIXING_MODE_PLATE_SHAKE,
        'plate': STABILITY_MIXING_MODE_PLATE_SHAKE,
        'pipette_mix': STABILITY_MIXING_MODE_PIPETTE_MIX,
        'pipette': STABILITY_MIXING_MODE_PIPETTE_MIX,
    }
    if raw_mixing_mode not in mixing_aliases:
        raise AutoStabilityValidationError(
            'Header value auto_stability_mixing_mode must be plate_shake '
            'or pipette_mix. Received: {!r}.'.format(raw_mixing_mode)
        )
    mixing_mode = mixing_aliases[raw_mixing_mode]

    raw_pretrigger_mixing_mode = _canonical_token(
        header_values.get(
            'auto_stability_pretrigger_mixing_mode',
            STABILITY_PRETRIGGER_MIXING_MODE_OFF
        )
    )
    pretrigger_mixing_aliases = {
        '': STABILITY_PRETRIGGER_MIXING_MODE_OFF,
        'off': STABILITY_PRETRIGGER_MIXING_MODE_OFF,
        'none': STABILITY_PRETRIGGER_MIXING_MODE_OFF,
        'false': STABILITY_PRETRIGGER_MIXING_MODE_OFF,
        '0': STABILITY_PRETRIGGER_MIXING_MODE_OFF,
        'pipette_mix': STABILITY_PRETRIGGER_MIXING_MODE_PIPETTE_MIX,
        'pipette': STABILITY_PRETRIGGER_MIXING_MODE_PIPETTE_MIX,
    }
    if raw_pretrigger_mixing_mode not in pretrigger_mixing_aliases:
        raise AutoStabilityValidationError(
            'Header value auto_stability_pretrigger_mixing_mode must be off '
            'or pipette_mix. Received: {!r}.'.format(
                raw_pretrigger_mixing_mode
            )
        )
    pretrigger_mixing_mode = pretrigger_mixing_aliases[
        raw_pretrigger_mixing_mode
    ]

    observation_window_s = _parse_positive_finite(
        header_values.get('auto_stability_observation_window_s'),
        'auto_stability_observation_window_s'
    )
    # Earlier workbooks expose one observation window.  Preserve that exact
    # behavior when the optional Stage-13D-E controls are absent, while
    # allowing a stability-only targeted-mix run to freeze comparable
    # model-facing evidence before its longer raw-trajectory audit ends.
    raw_decision_horizon = header_values.get(
        'auto_stability_decision_horizon_s'
    )
    raw_max_observation_window = header_values.get(
        'auto_stability_max_observation_window_s'
    )
    decision_horizon_s = (
        observation_window_s if _is_blank(raw_decision_horizon) else
        _parse_positive_finite(
            raw_decision_horizon,
            'auto_stability_decision_horizon_s'
        )
    )
    max_observation_window_s = (
        observation_window_s if _is_blank(raw_max_observation_window) else
        _parse_positive_finite(
            raw_max_observation_window,
            'auto_stability_max_observation_window_s'
        )
    )
    if max_observation_window_s < decision_horizon_s:
        raise AutoStabilityValidationError(
            'Header value auto_stability_max_observation_window_s must be '
            'greater than or equal to '
            'auto_stability_decision_horizon_s.'
        )
    min_peak_absorbance = _parse_positive_finite(
        header_values.get('auto_stability_min_peak_absorbance'),
        'auto_stability_min_peak_absorbance'
    )

    raw_spectral_qc_mode = _canonical_token(
        header_values.get(
            'auto_stability_spectral_qc_mode',
            STABILITY_SPECTRAL_QC_MODE_OFF
        )
    )
    spectral_qc_mode_aliases = {
        '': STABILITY_SPECTRAL_QC_MODE_OFF,
        'off': STABILITY_SPECTRAL_QC_MODE_OFF,
        'none': STABILITY_SPECTRAL_QC_MODE_OFF,
        'false': STABILITY_SPECTRAL_QC_MODE_OFF,
        '0': STABILITY_SPECTRAL_QC_MODE_OFF,
        'monitor_only': STABILITY_SPECTRAL_QC_MODE_MONITOR_ONLY,
        'monitor': STABILITY_SPECTRAL_QC_MODE_MONITOR_ONLY,
    }
    if raw_spectral_qc_mode not in spectral_qc_mode_aliases:
        raise AutoStabilityValidationError(
            'Header value auto_stability_spectral_qc_mode must be off or '
            'monitor_only. Received: {!r}.'.format(raw_spectral_qc_mode)
        )
    spectral_qc_mode = spectral_qc_mode_aliases[raw_spectral_qc_mode]
    admissible_peak_min_nm = None
    admissible_peak_max_nm = None
    min_peak_prominence = None
    if spectral_qc_mode == STABILITY_SPECTRAL_QC_MODE_MONITOR_ONLY:
        admissible_peak_min_nm = _parse_positive_finite(
            header_values.get('auto_stability_admissible_peak_min_nm'),
            'auto_stability_admissible_peak_min_nm'
        )
        admissible_peak_max_nm = _parse_positive_finite(
            header_values.get('auto_stability_admissible_peak_max_nm'),
            'auto_stability_admissible_peak_max_nm'
        )
        if admissible_peak_max_nm <= admissible_peak_min_nm:
            raise AutoStabilityValidationError(
                'Header value auto_stability_admissible_peak_max_nm must be '
                'strictly greater than '
                'auto_stability_admissible_peak_min_nm.'
            )
        min_peak_prominence = _parse_positive_finite(
            header_values.get('auto_stability_min_peak_prominence'),
            'auto_stability_min_peak_prominence'
        )

    max_peak_absorbance = None
    signal_confidence_z = None
    if mode == STABILITY_MODE_STABILITY_ONLY:
        max_peak_absorbance = _parse_positive_finite(
            header_values.get('auto_stability_max_peak_absorbance'),
            'auto_stability_max_peak_absorbance'
        )
        if max_peak_absorbance <= min_peak_absorbance:
            raise AutoStabilityValidationError(
                'Header value auto_stability_max_peak_absorbance must be '
                'strictly greater than auto_stability_min_peak_absorbance '
                'for auto_stability_mode=stability_only.'
            )
        signal_confidence_z = _parse_positive_finite(
            header_values.get('auto_stability_signal_confidence_z'),
            'auto_stability_signal_confidence_z'
        )
    elif spectral_qc_mode == STABILITY_SPECTRAL_QC_MODE_MONITOR_ONLY:
        max_peak_absorbance = _parse_positive_finite(
            header_values.get('auto_stability_max_peak_absorbance'),
            'auto_stability_max_peak_absorbance'
        )
        if max_peak_absorbance <= min_peak_absorbance:
            raise AutoStabilityValidationError(
                'Header value auto_stability_max_peak_absorbance must be '
                'strictly greater than auto_stability_min_peak_absorbance '
                'when spectral-admissibility QC is monitor_only.'
            )

    if (
            mixing_mode == STABILITY_MIXING_MODE_PLATE_SHAKE
            and scan_schedule != STABILITY_SCAN_SCHEDULE_CADENCED_ACTIVE_SET):
        raise AutoStabilityValidationError(
            'Header value auto_stability_scan_schedule=each_completion is '
            'not supported with whole-plate plate_shake. Use '
            'cadenced_active_set with plate_shake, or select the paired '
            'pipette_mix/each_completion policy.'
        )
    if (
            mixing_mode == STABILITY_MIXING_MODE_PIPETTE_MIX
            and scan_schedule != STABILITY_SCAN_SCHEDULE_EACH_COMPLETION):
        raise AutoStabilityValidationError(
            'auto_stability_mixing_mode=pipette_mix requires '
            'auto_stability_scan_schedule=each_completion. The targeted '
            'P300 action is coupled to one immediate, non-shaking active-set '
            'scan after every confirmed trigger completion.'
        )
    if pretrigger_mixing_mode == STABILITY_PRETRIGGER_MIXING_MODE_PIPETTE_MIX:
        if not (
                mixing_mode == STABILITY_MIXING_MODE_PIPETTE_MIX
                and scan_schedule == STABILITY_SCAN_SCHEDULE_EACH_COMPLETION):
            raise AutoStabilityValidationError(
                'auto_stability_pretrigger_mixing_mode=pipette_mix requires '
                'the paired auto_stability_mixing_mode=pipette_mix and '
                'auto_stability_scan_schedule=each_completion policy.'
            )
    if (
            (decision_horizon_s != observation_window_s
             or max_observation_window_s != observation_window_s)
            and not (
                mode == STABILITY_MODE_STABILITY_ONLY
                and mixing_mode == STABILITY_MIXING_MODE_PIPETTE_MIX
                and scan_schedule == STABILITY_SCAN_SCHEDULE_EACH_COMPLETION
            )):
        raise AutoStabilityValidationError(
            'Separate stability decision/max observation windows are currently '
            'supported only for auto_stability_mode=stability_only with the '
            'paired pipette_mix/each_completion policy. Other modes must '
            'leave both optional values blank so they inherit '
            'auto_stability_observation_window_s.'
        )

    raw_retirement_policy = _canonical_token(
        header_values.get(
            'auto_stability_retirement_policy',
            STABILITY_RETIREMENT_POLICY_FIXED_WINDOW
        )
    )
    retirement_policy_aliases = {
        '': STABILITY_RETIREMENT_POLICY_FIXED_WINDOW,
        'fixed': STABILITY_RETIREMENT_POLICY_FIXED_WINDOW,
        'fixed_window': STABILITY_RETIREMENT_POLICY_FIXED_WINDOW,
        'adaptive': STABILITY_RETIREMENT_POLICY_ADAPTIVE_PLATEAU,
        'adaptive_plateau': STABILITY_RETIREMENT_POLICY_ADAPTIVE_PLATEAU,
    }
    if raw_retirement_policy not in retirement_policy_aliases:
        raise AutoStabilityValidationError(
            'Header value auto_stability_retirement_policy must be '
            'fixed_window or adaptive_plateau. Received: {!r}.'.format(
                raw_retirement_policy
            )
        )
    retirement_policy = retirement_policy_aliases[raw_retirement_policy]
    plateau_max_absorbance_slope_per_s = None
    if retirement_policy == STABILITY_RETIREMENT_POLICY_ADAPTIVE_PLATEAU:
        if not (
                mode == STABILITY_MODE_STABILITY_ONLY
                and mixing_mode == STABILITY_MIXING_MODE_PIPETTE_MIX
                and scan_schedule == STABILITY_SCAN_SCHEDULE_EACH_COMPLETION):
            raise AutoStabilityValidationError(
                'auto_stability_retirement_policy=adaptive_plateau is '
                'currently supported only for '
                'auto_stability_mode=stability_only with the paired '
                'pipette_mix/each_completion policy.'
            )
        plateau_max_absorbance_slope_per_s = _parse_nonnegative_finite(
            header_values.get(
                'auto_stability_plateau_max_absorbance_slope_per_s'
            ),
            'auto_stability_plateau_max_absorbance_slope_per_s'
        )
    elif not _is_blank(
            header_values.get(
                'auto_stability_plateau_max_absorbance_slope_per_s'
            )):
        raise AutoStabilityValidationError(
            'auto_stability_plateau_max_absorbance_slope_per_s is only used '
            'with auto_stability_retirement_policy=adaptive_plateau.'
        )
    # The later bounded post-batch drain continues to use this interval for
    # un-mixed cadence scans even under ``each_completion``.  It is therefore
    # required for both scientifically valid policy pairs.
    scan_interval_s = _parse_positive_finite(
        header_values.get('auto_stability_scan_interval_s'),
        'auto_stability_scan_interval_s'
    )

    replicate_log10_loss_rate_sd_max = None
    if mode in (
            STABILITY_MODE_STABILITY_ONLY,
            STABILITY_MODE_TARGET_THEN_STABILITY):
        replicate_log10_loss_rate_sd_max = _parse_positive_finite(
            header_values.get(
                'auto_stability_replicate_log10_loss_rate_sd_max'
            ),
            'auto_stability_replicate_log10_loss_rate_sd_max'
        )

    return {
        'auto_stability_mode': mode,
        'auto_stability_debug_mode': debug_mode,
        'auto_stability_trigger_reagent': trigger_reagent,
        'auto_stability_scan_schedule': scan_schedule,
        'auto_stability_observation_window_s': observation_window_s,
        'auto_stability_scan_interval_s': scan_interval_s,
        'auto_stability_min_peak_absorbance': min_peak_absorbance,
        'auto_stability_max_peak_absorbance': max_peak_absorbance,
        'auto_stability_signal_confidence_z': signal_confidence_z,
        'auto_stability_replicate_log10_loss_rate_sd_max': (
            replicate_log10_loss_rate_sd_max
        ),
        'auto_stability_mixing_mode': mixing_mode,
        'auto_stability_pretrigger_mixing_mode': pretrigger_mixing_mode,
        'auto_stability_decision_horizon_s': decision_horizon_s,
        'auto_stability_max_observation_window_s': max_observation_window_s,
        'auto_stability_retirement_policy': retirement_policy,
        'auto_stability_plateau_max_absorbance_slope_per_s': (
            plateau_max_absorbance_slope_per_s
        ),
        'auto_stability_spectral_qc_mode': spectral_qc_mode,
        'auto_stability_admissible_peak_min_nm': admissible_peak_min_nm,
        'auto_stability_admissible_peak_max_nm': admissible_peak_max_nm,
        'auto_stability_min_peak_prominence': min_peak_prominence,
    }


def validate_stability_trigger_reagent(trigger_reagent, ordered_transfer_reagents):
    '''Require the configured trigger to be the final non-water transfer.

    The controller supplies transfer reagents in the exact workbook execution
    order.  Water top-off is excluded because it is an accounting transfer,
    not a chemistry-defining completion event.  The returned string is the
    original workbook spelling, so later controller code can match its live
    dataframes without a second normalization step.
    '''
    if not ordered_transfer_reagents:
        raise AutoStabilityValidationError(
            'Stability monitoring requires at least one non-water transfer '
            'in the input template.'
        )

    canonical_trigger = canonical_reagent_name(trigger_reagent).lower()
    canonical_transfers = [
        canonical_reagent_name(reagent).lower()
        for reagent in ordered_transfer_reagents
    ]
    if canonical_trigger not in canonical_transfers:
        raise AutoStabilityValidationError(
            'Header auto_stability_trigger_reagent {!r} is not a '
            'non-water transfer reagent in the input template. Available '
            'transfer reagents in execution order: {}.'.format(
                trigger_reagent,
                ', '.join(str(reagent) for reagent in ordered_transfer_reagents)
            )
        )

    final_trigger = canonical_transfers[-1]
    if canonical_trigger != final_trigger:
        raise AutoStabilityValidationError(
            'Header auto_stability_trigger_reagent {!r} must be the final '
            'non-water transfer in the input template so a completed well is '
            'never monitored before its reaction is complete. The final '
            'non-water transfer is {!r}.'.format(
                trigger_reagent,
                ordered_transfer_reagents[-1]
            )
        )

    return ordered_transfer_reagents[-1]


def select_reference_wavelength_nm(observations):
    '''Return the first valid post-trigger lambda-max as a fixed reference.'''
    for observation in observations:
        if not isinstance(observation, dict):
            raise AutoStabilityValidationError(
                'Each stability observation must be a dictionary.'
            )
        value = observation.get('lambda_max_nm')
        if _is_blank(value):
            continue
        try:
            wavelength_nm = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(wavelength_nm):
            return wavelength_nm
    return None


def _normalized_observations(observations):
    '''Validate ordered reference-wavelength observations without reordering them.'''
    normalized = []
    previous_timestamp_s = None
    for index, observation in enumerate(observations):
        if not isinstance(observation, dict):
            raise AutoStabilityValidationError(
                'Stability observation {} must be a dictionary.'.format(index)
            )
        try:
            timestamp_s = float(observation['timestamp_s'])
            absorbance = float(observation['reference_absorbance'])
        except (KeyError, TypeError, ValueError):
            raise AutoStabilityValidationError(
                'Stability observation {} requires finite timestamp_s and '
                'reference_absorbance values.'.format(index)
            )
        if not math.isfinite(timestamp_s) or not math.isfinite(absorbance):
            raise AutoStabilityValidationError(
                'Stability observation {} requires finite timestamp_s and '
                'reference_absorbance values.'.format(index)
            )
        if (
                previous_timestamp_s is not None
                and timestamp_s <= previous_timestamp_s):
            raise AutoStabilityValidationError(
                'Stability observation timestamps must be strictly increasing; '
                'observation {} has {} after {}.'.format(
                    index, timestamp_s, previous_timestamp_s
                )
            )
        lambda_max_nm = observation.get('lambda_max_nm')
        if not _is_blank(lambda_max_nm):
            try:
                lambda_max_nm = float(lambda_max_nm)
            except (TypeError, ValueError):
                lambda_max_nm = None
            if lambda_max_nm is not None and not math.isfinite(lambda_max_nm):
                lambda_max_nm = None
        else:
            lambda_max_nm = None
        normalized.append({
            'timestamp_s': timestamp_s,
            'reference_absorbance': absorbance,
            'lambda_max_nm': lambda_max_nm,
        })
        previous_timestamp_s = timestamp_s
    return normalized


def normalize_stability_observations(observations):
    '''Return validated, ordered stability observations for pure consumers.

    This public wrapper prevents later lifecycle policies from independently
    reimplementing timestamp and absorbance validation.  It performs no I/O,
    reordering, interpolation, or spectral inference.
    '''
    return _normalized_observations(observations)


def compute_stability_metrics(observations, min_peak_absorbance,
                              trigger_timestamp_s=None,
                              observation_window_s=None):
    '''Compute auditable post-peak stability metrics for one physical well.

    ``observations`` must already represent one fixed per-well reference
    wavelength.  When an observation window is supplied, only timestamps from
    the actual trigger through ``trigger + window`` participate.  The optional
    trigger timestamp defaults to the first supplied observation solely for
    unit-level use; Stage 12B must supply the durable trigger time from its
    manifest. This pure function deliberately does not infer absorbance from a
    spectrum.
    '''
    minimum_peak = _parse_positive_finite(
        min_peak_absorbance,
        'auto_stability_min_peak_absorbance'
    )
    all_trajectory = _normalized_observations(observations)
    if trigger_timestamp_s is None:
        trigger_time_s = (
            None if not all_trajectory
            else all_trajectory[0]['timestamp_s']
        )
    else:
        try:
            trigger_time_s = float(trigger_timestamp_s)
        except (TypeError, ValueError):
            raise AutoStabilityValidationError(
                'trigger_timestamp_s must be a finite timestamp.'
            )
        if not math.isfinite(trigger_time_s):
            raise AutoStabilityValidationError(
                'trigger_timestamp_s must be a finite timestamp.'
            )

    if observation_window_s is None:
        window_s = None
    else:
        window_s = _parse_positive_finite(
            observation_window_s,
            'auto_stability_observation_window_s'
        )

    trajectory = [
        observation for observation in all_trajectory
        if (
            trigger_time_s is None
            or (
                observation['timestamp_s'] >= trigger_time_s
                and (
                    window_s is None
                    or observation['timestamp_s'] <= trigger_time_s + window_s
                )
            )
        )
    ]
    reference_wavelength_nm = select_reference_wavelength_nm(trajectory)
    result = {
        'status': METRIC_STATUS_INSUFFICIENT_OBSERVATIONS,
        'observation_count': len(all_trajectory),
        'observation_count_within_window': len(trajectory),
        'trigger_timestamp_s': trigger_time_s,
        'observation_window_s': window_s,
        'reference_wavelength_nm': reference_wavelength_nm,
        'peak_index': None,
        'peak_time_s': None,
        'peak_absorbance': None,
        'tail_min_index': None,
        'tail_min_time_s': None,
        'tail_min_absorbance': None,
        'absorbance_loss': None,
        'loss_rate_absorbance_per_s': None,
        'post_peak_decline_detected': False,
        'tail_lambda_max_nm': None,
        'lambda_drift_nm': None,
    }
    if len(trajectory) < 2:
        return result

    peak_index = max(
        range(len(trajectory)),
        key=lambda index: trajectory[index]['reference_absorbance']
    )
    peak = trajectory[peak_index]
    result.update({
        'peak_index': peak_index,
        'peak_time_s': peak['timestamp_s'],
        'peak_absorbance': peak['reference_absorbance'],
    })
    if peak['reference_absorbance'] < minimum_peak:
        result['status'] = METRIC_STATUS_LOW_SIGNAL
        return result

    tail = trajectory[peak_index + 1:]
    if not tail:
        return result

    tail_offset, tail_min = min(
        enumerate(tail),
        key=lambda item: item[1]['reference_absorbance']
    )
    tail_min_index = peak_index + 1 + tail_offset
    result.update({
        'tail_min_index': tail_min_index,
        'tail_min_time_s': tail_min['timestamp_s'],
        'tail_min_absorbance': tail_min['reference_absorbance'],
        'tail_lambda_max_nm': tail_min['lambda_max_nm'],
    })
    if reference_wavelength_nm is not None and tail_min['lambda_max_nm'] is not None:
        result['lambda_drift_nm'] = (
            tail_min['lambda_max_nm'] - reference_wavelength_nm
        )

    absorbance_loss = peak['reference_absorbance'] - tail_min['reference_absorbance']
    result['absorbance_loss'] = absorbance_loss
    if absorbance_loss <= 0.0:
        result['status'] = METRIC_STATUS_NO_POST_PEAK_DECLINE
        return result

    elapsed_s = tail_min['timestamp_s'] - peak['timestamp_s']
    if elapsed_s <= 0.0:
        raise AutoStabilityValidationError(
            'Post-peak stability timestamps must span a positive interval.'
        )
    result.update({
        'status': METRIC_STATUS_ELIGIBLE,
        'loss_rate_absorbance_per_s': absorbance_loss / elapsed_s,
        'post_peak_decline_detected': True,
    })
    return result


def aggregate_condition_stability_metrics(well_metrics):
    '''Aggregate only eligible physical-well loss rates without doing QC.

    Stage 12D will add explicit condition-level stability QC.  This helper
    preserves the total/eligible counts and sample SD needed for that later
    audit while avoiding any premature accept/reject decision.
    '''
    metric_rows = list(well_metrics or [])
    eligible_rates = []
    for metric in metric_rows:
        if not isinstance(metric, dict):
            raise AutoStabilityValidationError(
                'Each condition stability metric must be a dictionary.'
            )
        if metric.get('status') != METRIC_STATUS_ELIGIBLE:
            continue
        rate = metric.get('loss_rate_absorbance_per_s')
        try:
            rate = float(rate)
        except (TypeError, ValueError):
            raise AutoStabilityValidationError(
                'An eligible stability metric requires a finite loss rate.'
            )
        if not math.isfinite(rate) or rate < 0.0:
            raise AutoStabilityValidationError(
                'An eligible stability metric requires a finite nonnegative '
                'loss rate.'
            )
        eligible_rates.append(rate)

    result = {
        'total_well_count': len(metric_rows),
        'eligible_well_count': len(eligible_rates),
        'condition_loss_rate_mean_absorbance_per_s': None,
        'condition_loss_rate_sample_sd_absorbance_per_s': None,
        # Stage 12F compares condition replicates on the same log10 loss-rate
        # scale used by the companion GP.  Retain the raw-unit SD above for
        # scientific reporting; this separate value is deliberately not a
        # substitute for it.
        'condition_log10_loss_rate_sample_sd': None,
    }
    if not eligible_rates:
        return result

    result['condition_loss_rate_mean_absorbance_per_s'] = statistics.mean(
        eligible_rates
    )
    if len(eligible_rates) >= 2:
        result['condition_loss_rate_sample_sd_absorbance_per_s'] = (
            statistics.stdev(eligible_rates)
        )
        # Eligible Stage-12A loss rates are normally strictly positive.  Keep
        # aggregation backwards-compatible with a synthetic zero-rate audit
        # row, but do not fabricate a log-scale dispersion for it.
        if all(rate > 0.0 for rate in eligible_rates):
            result['condition_log10_loss_rate_sample_sd'] = statistics.stdev(
                [math.log10(rate) for rate in eligible_rates]
            )
    return result


def aggregate_condition_reference_peak_absorbance_metrics(well_metrics):
    '''Summarize fixed-reference peak absorbance independently of loss-rate QC.

    A usable signal observation and a usable post-peak loss-rate observation
    answer different questions.  In particular, a well which has not yet
    shown a decline can still provide valid evidence about whether a recipe
    produced measurable optical signal.  Keep that evidence separate from
    Stage-12D loss-rate eligibility so a later signal GP cannot silently
    redefine stability QC.

    The result describes only peaks measured at the fixed reference
    wavelength.  It deliberately does not apply the configured signal bounds:
    low and high finite observations remain auditable training evidence for
    the later, independent signal model.
    '''
    metric_rows = list(well_metrics or [])
    peaks = []
    for metric in metric_rows:
        if not isinstance(metric, dict):
            raise AutoStabilityValidationError(
                'Each condition reference-peak metric must be a dictionary.'
            )
        peak = metric.get('peak_absorbance')
        reference_wavelength = metric.get('reference_wavelength_nm')
        try:
            peak = float(peak)
            reference_wavelength = float(reference_wavelength)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(peak) or not math.isfinite(reference_wavelength):
            continue
        peaks.append(peak)

    result = {
        'total_well_count': len(metric_rows),
        'reference_peak_eligible_well_count': len(peaks),
        'condition_reference_peak_absorbance_mean': None,
        'condition_reference_peak_absorbance_sample_sd': None,
    }
    if not peaks:
        return result

    result['condition_reference_peak_absorbance_mean'] = statistics.mean(peaks)
    if len(peaks) >= 2:
        result['condition_reference_peak_absorbance_sample_sd'] = (
            statistics.stdev(peaks)
        )
    return result
