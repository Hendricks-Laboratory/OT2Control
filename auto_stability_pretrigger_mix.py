'''Pure controller/Pi contract for one pre-trigger stability well mix.

The normal Stage-13 targeted mix proves that the trigger was the final
transfer.  This distinct contract proves the opposite: all prior transfers
must be complete while the configured trigger is still absent.  It has no
hardware, socket, spreadsheet, observer, or controller imports.
'''

import datetime
import math


PRETRIGGER_MIX_SCHEMA_VERSION = 2
PRETRIGGER_MIX_PROTOCOL_VERSION = 'auto-pretrigger-well-mix-v2'
PRETRIGGER_MIX_COMMAND = 'mix_auto_pretrigger_well'
PRETRIGGER_MIX_ACKNOWLEDGEMENT = 'auto_pretrigger_well_mixed'
PRETRIGGER_MIX_RECORD_TYPE = 'auto_pretrigger_well_mixed'
PRETRIGGER_MIX_TIP_POLICY = 'dedicated_discarded'
PRETRIGGER_MIX_DEFAULT_VOLUME_UL = 135.0
PRETRIGGER_MIX_DEFAULT_CYCLE_COUNT = 5
PRETRIGGER_MIX_MAX_VOLUME_UL = 135.0
PRETRIGGER_MIX_MAX_FRACTION = 0.75


class AutoStabilityPretriggerMixContractError(ValueError):
    '''Raised when one pre-trigger packet is not exact and safe.'''


def _require_nonempty_string(value, field_name):
    if not isinstance(value, str) or not value.strip():
        raise AutoStabilityPretriggerMixContractError(
            '{} must be a nonempty string.'.format(field_name)
        )
    return value.strip()


def _require_nonnegative_integer(value, field_name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise AutoStabilityPretriggerMixContractError(
            '{} must be a nonnegative integer.'.format(field_name)
        )
    return value


def _require_positive_finite_number(value, field_name):
    if isinstance(value, bool):
        raise AutoStabilityPretriggerMixContractError(
            '{} must be a finite positive number.'.format(field_name)
        )
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        raise AutoStabilityPretriggerMixContractError(
            '{} must be a finite positive number.'.format(field_name)
        )
    if not math.isfinite(numeric) or numeric <= 0:
        raise AutoStabilityPretriggerMixContractError(
            '{} must be a finite positive number.'.format(field_name)
        )
    return numeric


def _require_utc_timestamp(value, field_name):
    text = _require_nonempty_string(value, field_name)
    try:
        timestamp = datetime.datetime.fromisoformat(text.replace('Z', '+00:00'))
    except ValueError:
        raise AutoStabilityPretriggerMixContractError(
            '{} must be an ISO-8601 timestamp.'.format(field_name)
        )
    if timestamp.tzinfo is None:
        raise AutoStabilityPretriggerMixContractError(
            '{} must include a timezone.'.format(field_name)
        )
    return timestamp.astimezone(datetime.timezone.utc)


def _normalize_prior_additions(value, field_name):
    '''Normalize exact ordered non-trigger additions for one physical well.'''
    if not isinstance(value, list) or not value:
        raise AutoStabilityPretriggerMixContractError(
            '{} must be a non-empty ordered list.'.format(field_name)
        )
    normalized = []
    for index, addition in enumerate(value):
        if not isinstance(addition, dict) or set(addition) != {
                'chemical_name', 'volume_uL'}:
            raise AutoStabilityPretriggerMixContractError(
                '{} entry {} has an invalid schema.'.format(field_name, index)
            )
        normalized.append({
            'chemical_name': _require_nonempty_string(
                addition['chemical_name'],
                '{} entry {} chemical_name'.format(field_name, index)
            ),
            'volume_uL': _require_positive_finite_number(
                addition['volume_uL'],
                '{} entry {} volume_uL'.format(field_name, index)
            )
        })
    return normalized


def validate_pretrigger_mix_request(request):
    '''Normalize the exact one-well packet accepted by Auto-main.

    The Pi separately proves the trigger is absent and the verified well
    history exactly equals ``expected_prior_additions`` before physical
    movement. This packet itself never establishes t0 or a stability-active
    well.
    '''
    required = {
        'schema_version', 'action_id', 'wellname', 'expected_deck_pos',
        'expected_loc', 'expected_plate_mapping_revision',
        'expected_plate_generation', 'trigger_chemical_name',
        'expected_well_volume_uL', 'expected_prior_additions',
        'mix_volume_uL', 'cycle_count'
    }
    if not isinstance(request, dict) or set(request) != required:
        raise AutoStabilityPretriggerMixContractError(
            'Pre-trigger stability-mix request has an invalid schema.'
        )
    if request['schema_version'] != PRETRIGGER_MIX_SCHEMA_VERSION:
        raise AutoStabilityPretriggerMixContractError(
            'Pre-trigger stability-mix request uses an unsupported schema.'
        )
    normalized = {
        'schema_version': PRETRIGGER_MIX_SCHEMA_VERSION,
        'action_id': _require_nonempty_string(request['action_id'], 'action_id'),
        'wellname': _require_nonempty_string(request['wellname'], 'wellname'),
        'expected_deck_pos': _require_nonnegative_integer(
            request['expected_deck_pos'], 'expected_deck_pos'
        ),
        'expected_loc': _require_nonempty_string(
            request['expected_loc'], 'expected_loc'
        ).upper(),
        'expected_plate_mapping_revision': _require_nonnegative_integer(
            request['expected_plate_mapping_revision'],
            'expected_plate_mapping_revision'
        ),
        'expected_plate_generation': _require_nonnegative_integer(
            request['expected_plate_generation'],
            'expected_plate_generation'
        ),
        'trigger_chemical_name': _require_nonempty_string(
            request['trigger_chemical_name'], 'trigger_chemical_name'
        ),
        'expected_well_volume_uL': _require_positive_finite_number(
            request['expected_well_volume_uL'], 'expected_well_volume_uL'
        ),
        'expected_prior_additions': _normalize_prior_additions(
            request['expected_prior_additions'], 'expected_prior_additions'
        ),
        'mix_volume_uL': _require_positive_finite_number(
            request['mix_volume_uL'], 'mix_volume_uL'
        ),
        'cycle_count': _require_nonnegative_integer(
            request['cycle_count'], 'cycle_count'
        )
    }
    if not normalized['wellname'].startswith('autowell'):
        raise AutoStabilityPretriggerMixContractError(
            'Pre-trigger stability mix may address Auto product wells only.'
        )
    if normalized['expected_deck_pos'] not in (4, 7):
        raise AutoStabilityPretriggerMixContractError(
            'Pre-trigger stability mix must address plate-reader deck position 4 or 7.'
        )
    if normalized['cycle_count'] < 1 or normalized['cycle_count'] > 10:
        raise AutoStabilityPretriggerMixContractError(
            'Pre-trigger stability-mix cycle_count must be from 1 through 10.'
        )
    if normalized['mix_volume_uL'] > PRETRIGGER_MIX_MAX_VOLUME_UL:
        raise AutoStabilityPretriggerMixContractError(
            'Pre-trigger stability-mix volume must not exceed {} uL.'
            .format(PRETRIGGER_MIX_MAX_VOLUME_UL)
        )
    if normalized['mix_volume_uL'] > (
            normalized['expected_well_volume_uL'] * PRETRIGGER_MIX_MAX_FRACTION
            + 1e-9):
        raise AutoStabilityPretriggerMixContractError(
            'Pre-trigger stability-mix volume exceeds the conservative '
            'fraction of the verified pre-trigger well volume.'
        )
    if any(
            addition['chemical_name'] == normalized['trigger_chemical_name']
            for addition in normalized['expected_prior_additions']):
        raise AutoStabilityPretriggerMixContractError(
            'Pre-trigger stability-mix prior additions already contain the '
            'trigger reagent.'
        )
    prior_volume_uL = sum(
        addition['volume_uL']
        for addition in normalized['expected_prior_additions']
    )
    if not math.isclose(
            prior_volume_uL, normalized['expected_well_volume_uL'],
            rel_tol=0, abs_tol=1e-6):
        raise AutoStabilityPretriggerMixContractError(
            'Pre-trigger stability-mix prior additions do not sum to the '
            'expected pre-trigger well volume.'
        )
    return normalized


def validate_pretrigger_mix_acknowledgement(acknowledgement, request):
    '''Validate a Pi acknowledgement and require a completed pre-trigger mix.'''
    request = validate_pretrigger_mix_request(request)
    required = {
        'schema_version', 'record_type', 'action_id', 'accepted', 'message',
        'wellname', 'expected_deck_pos', 'expected_loc',
        'trigger_chemical_name', 'plate_mapping_revision', 'plate_generation',
        'pipette_arm', 'expected_well_volume_uL', 'expected_prior_additions',
        'mix_volume_uL',
        'cycle_count', 'required_new_tips', 'available_new_tips', 'tip_policy',
        'physical_execution_started', 'started_at_utc', 'completed_at_utc'
    }
    if not isinstance(acknowledgement, dict) or set(acknowledgement) != required:
        raise AutoStabilityPretriggerMixContractError(
            'Pre-trigger stability-mix acknowledgement has an invalid schema.'
        )
    if acknowledgement['schema_version'] != PRETRIGGER_MIX_SCHEMA_VERSION or \
            acknowledgement['record_type'] != PRETRIGGER_MIX_RECORD_TYPE:
        raise AutoStabilityPretriggerMixContractError(
            'Pre-trigger stability-mix acknowledgement uses an unsupported record.'
        )
    if not isinstance(acknowledgement['accepted'], bool) or \
            not isinstance(acknowledgement['physical_execution_started'], bool):
        raise AutoStabilityPretriggerMixContractError(
            'Pre-trigger stability-mix acknowledgement has invalid status fields.'
        )
    _require_nonempty_string(acknowledgement['message'], 'acknowledgement.message')
    for field_name in (
            'action_id', 'wellname', 'expected_deck_pos', 'expected_loc',
            'trigger_chemical_name'):
        expected = request[field_name]
        received = acknowledgement[field_name]
        if field_name == 'expected_loc' and isinstance(received, str):
            received = received.strip().upper()
        if received != expected:
            raise AutoStabilityPretriggerMixContractError(
                'Pre-trigger stability-mix acknowledgement {} does not match '
                'the request.'.format(field_name)
            )
    if acknowledgement['plate_mapping_revision'] != request[
            'expected_plate_mapping_revision'] or acknowledgement[
                'plate_generation'] != request['expected_plate_generation']:
        raise AutoStabilityPretriggerMixContractError(
            'Pre-trigger stability-mix acknowledgement plate identity does not '
            'match the request.'
        )
    received_prior_additions = _normalize_prior_additions(
        acknowledgement['expected_prior_additions'],
        'acknowledgement.expected_prior_additions'
    )
    if received_prior_additions != request['expected_prior_additions']:
        raise AutoStabilityPretriggerMixContractError(
            'Pre-trigger stability-mix acknowledgement prior additions do '
            'not match the request.'
        )
    acknowledged_well_volume = acknowledgement['expected_well_volume_uL']
    if acknowledged_well_volume is not None:
        acknowledged_well_volume = _require_positive_finite_number(
            acknowledged_well_volume, 'acknowledgement.expected_well_volume_uL'
        )
        if not math.isclose(
                acknowledged_well_volume, request['expected_well_volume_uL'],
                rel_tol=0, abs_tol=1e-9):
            raise AutoStabilityPretriggerMixContractError(
                'Pre-trigger stability-mix acknowledgement well volume does '
                'not match the request.'
            )
    if not acknowledgement['accepted']:
        if acknowledgement['physical_execution_started']:
            raise AutoStabilityPretriggerMixContractError(
                'Pre-trigger stability-mix acknowledgement rejected after '
                'physical execution began.'
            )
        if any(acknowledgement[field_name] is not None for field_name in (
                'pipette_arm', 'mix_volume_uL', 'cycle_count',
                'required_new_tips', 'available_new_tips', 'started_at_utc',
                'completed_at_utc')):
            raise AutoStabilityPretriggerMixContractError(
                'Rejected pre-trigger stability-mix acknowledgement contains '
                'unexpected execution details.'
            )
        if acknowledgement['tip_policy'] != PRETRIGGER_MIX_TIP_POLICY:
            raise AutoStabilityPretriggerMixContractError(
                'Rejected pre-trigger stability-mix acknowledgement changed '
                'the required dedicated-tip policy.'
            )
        return dict(acknowledgement)
    if not acknowledgement['physical_execution_started']:
        raise AutoStabilityPretriggerMixContractError(
            'Accepted pre-trigger stability-mix acknowledgement does not '
            'confirm physical execution.'
        )
    if acknowledgement['pipette_arm'] not in ('left', 'right'):
        raise AutoStabilityPretriggerMixContractError(
            'Accepted pre-trigger stability-mix acknowledgement has an invalid '
            'pipette arm.'
        )
    acknowledged_volume = _require_positive_finite_number(
        acknowledgement['mix_volume_uL'], 'acknowledgement.mix_volume_uL'
    )
    if not math.isclose(
            acknowledged_volume, request['mix_volume_uL'], rel_tol=0,
            abs_tol=1e-9):
        raise AutoStabilityPretriggerMixContractError(
            'Accepted pre-trigger stability-mix acknowledgement volume does '
            'not match the request.'
        )
    if acknowledgement['cycle_count'] != request['cycle_count']:
        raise AutoStabilityPretriggerMixContractError(
            'Accepted pre-trigger stability-mix acknowledgement cycle count '
            'does not match the request.'
        )
    for field_name in ('required_new_tips', 'available_new_tips'):
        _require_nonnegative_integer(acknowledgement[field_name], field_name)
    if acknowledgement['available_new_tips'] < acknowledgement['required_new_tips']:
        raise AutoStabilityPretriggerMixContractError(
            'Accepted pre-trigger stability-mix acknowledgement reports an '
            'impossible tip count.'
        )
    if acknowledgement['tip_policy'] != PRETRIGGER_MIX_TIP_POLICY:
        raise AutoStabilityPretriggerMixContractError(
            'Accepted pre-trigger stability-mix acknowledgement changed the '
            'required dedicated-tip policy.'
        )
    started_at = _require_utc_timestamp(
        acknowledgement['started_at_utc'], 'started_at_utc'
    )
    completed_at = _require_utc_timestamp(
        acknowledgement['completed_at_utc'], 'completed_at_utc'
    )
    if completed_at < started_at:
        raise AutoStabilityPretriggerMixContractError(
            'Pre-trigger stability-mix completion precedes its start.'
        )
    return dict(acknowledgement)
