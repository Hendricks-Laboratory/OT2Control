'''Pure snapshot construction and history checks for v2 shadow reporting.'''

import copy
import json
import math
import re

from auto_stability_response_v2 import StabilityResponseValidationError
from auto_stability_response_v2_evidence import build_v2_evidence
from auto_stability_response_v2_model import build_shadow_records


def _list(value):
    if isinstance(value, (list, tuple)):
        return list(value)
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError):
        return []
    return parsed if isinstance(parsed, list) else []


def _reader_location(value):
    '''Canonicalize reader coordinates without applying robot coordinate translation.'''
    match = re.fullmatch(r'([A-H])0*([1-9]|1[0-2])', str(value or '').strip().upper())
    if not match:
        raise StabilityResponseValidationError('A physical 96-well reader location is required')
    return match.group(1) + str(int(match.group(2)))


def _require_physical_identity(records, expected, physical_metadata, batch_number):
    '''Fail closed when current-run condition, observer and scan locations disagree.'''
    expected_by_well = {}
    used_physical_identities = set()
    for condition, wells in expected.items():
        metadata = physical_metadata[condition]
        locations = metadata['replicate_well_locations']
        generations = metadata['replicate_plate_generations']
        if len(locations) != len(wells) or len(generations) != len(wells):
            raise StabilityResponseValidationError('Complete replicate reader locations and plate generations are required')
        for well, location, generation in zip(wells, locations, generations):
            if isinstance(generation, bool) or not str(generation).isdigit():
                raise StabilityResponseValidationError('A nonnegative physical plate generation is required')
            identity = (_reader_location(location), int(generation))
            if identity in used_physical_identities:
                raise StabilityResponseValidationError('Distinct v2 wells cannot share a physical plate location')
            used_physical_identities.add(identity)
            expected_by_well[well] = identity
    if len({identity[1] for identity in used_physical_identities}) != 1:
        raise StabilityResponseValidationError('A v2 batch cannot span physical plate generations')
    registered = set()
    for row in records.get('lifecycle_rows', []):
        if row.get('event_type') != 'stage13_physical_identity_registered':
            continue
        well = str(row.get('wellname') or '').strip()
        if well not in expected_by_well:
            continue
        generation = str(row.get('plate_generation', '')).strip()
        registered_location = _reader_location(row.get('reader_location'))
        if (str(row.get('batch_number', '')).strip() != str(batch_number)
                or not generation.isdigit()
                or (registered_location, int(generation)) != expected_by_well[well]):
            raise StabilityResponseValidationError(
                'Registered physical well identity disagrees with condition {}: '
                'expected location/generation {} and batch {}, recorded {}/{}/{}.'.format(
                    well, expected_by_well[well], batch_number, registered_location,
                    generation, row.get('batch_number', '')))
        registered.add(well)
    if registered != set(expected_by_well):
        raise StabilityResponseValidationError('Missing registered physical well identity for v2 evidence: {}'.format(
            ', '.join(sorted(set(expected_by_well) - registered))))
    evidence = records.get('raw_spectral_evidence') or {}
    for row in evidence.get('evidence_rows', []):
        well = str(row.get('wellname') or '').strip()
        if well not in expected_by_well:
            continue
        eligible = str(row.get('metric_eligible_interval', '')).strip().lower()
        if eligible in ('true', '1'):
            if str(row.get('batch_number', '')).strip() != str(batch_number):
                raise StabilityResponseValidationError('Reader scan batch disagrees with condition {}'.format(well))
            scan_location = _reader_location(row.get('reader_location'))
            if scan_location != expected_by_well[well][0]:
                raise StabilityResponseValidationError(
                    'Reader scan location disagrees with condition {}: expected {}, recorded {}.'.format(
                        well, expected_by_well[well][0], scan_location))


def build_shadow_batch_snapshots(records, condition_rows, batch_number,
                                 variable_reagents, minimums, maximums,
                                 response_settings, qc_settings,
                                 max_replicate_log10_sd, expected_replicates,
                                 require_physical_identity=False):
    '''Build candidate snapshots without touching a controller or prior state.'''
    names = [str(name).strip() for name in variable_reagents]
    if not names or len(names) != len(set(names)) or any(not name for name in names):
        raise StabilityResponseValidationError('Distinct variable reagent names are required')
    if len(names) != len(minimums) or len(names) != len(maximums):
        raise StabilityResponseValidationError('Concentration bounds must align with variable reagents')
    if isinstance(expected_replicates, bool) or int(expected_replicates) != expected_replicates or expected_replicates < 3:
        raise StabilityResponseValidationError('At least three explicit replicates are required')
    expected, recipes, physical_metadata = {}, {}, {}
    for ordinal, row in enumerate(condition_rows):
        if str(row.get('batch_number', '')) != str(batch_number):
            continue
        if str(row.get('executed_in_current_run', True)).lower() in ('false', '0', 'no'):
            continue
        origin = str(row.get('origin_run_directory') or '').strip()
        batch = str(row.get('batch_number', '')).strip()
        reaction = str(row.get('reaction_number', ordinal)).strip()
        if not origin or not batch or not reaction:
            raise StabilityResponseValidationError('Complete current-run condition identity is required')
        condition_id = '|'.join((origin, batch, reaction))
        if condition_id in expected:
            raise StabilityResponseValidationError('Duplicate condition identity')
        wells = [str(value).strip() for value in _list(row.get('replicate_sample_names'))]
        if len(wells) != expected_replicates or len(set(wells)) != len(wells) or not all(wells):
            raise StabilityResponseValidationError('Replicate well identities are incomplete or ambiguous')
        normalized = []
        for name, lo, hi in zip(names, minimums, maximums):
            try:
                value, lo, hi = float(row[name + '_concentration']), float(lo), float(hi)
            except (KeyError, TypeError, ValueError) as exc:
                raise StabilityResponseValidationError('Missing executed recipe or bounds') from exc
            if not all(math.isfinite(number) for number in (value, lo, hi)) or hi <= lo:
                raise StabilityResponseValidationError('Invalid executed recipe or bounds')
            scaled = (value - lo) / (hi - lo)
            if scaled < -1e-9 or scaled > 1 + 1e-9:
                raise StabilityResponseValidationError('Executed recipe outside configured bounds')
            normalized.append(min(1.0, max(0.0, scaled)))
        expected[condition_id] = wells
        recipes[condition_id] = normalized
        physical_metadata[condition_id] = {
            'replicate_well_locations': _list(row.get('replicate_well_locations')),
            'replicate_plate_generations': _list(row.get('replicate_plate_generations')),
        }
    if not expected:
        raise StabilityResponseValidationError('No current-batch conditions to freeze')
    if require_physical_identity:
        _require_physical_identity(records, expected, physical_metadata, batch_number)
    evidence = build_v2_evidence(records, expected, response_settings, qc_settings,
                                 max_replicate_log10_sd)
    snapshots = {}
    for condition_id, wells in expected.items():
        snapshots[condition_id] = {
            'condition_id': condition_id, 'batch_number': batch_number,
            'policy_id': evidence['policy_id'], 'expected_wells': list(wells),
            'normalized_recipe': recipes[condition_id],
            'condition_physical_metadata': physical_metadata[condition_id],
            'condition_summary': copy.deepcopy(evidence['condition_summaries'][condition_id]),
            'well_responses': {well: copy.deepcopy(evidence['well_responses'].get(well)) for well in wells},
            'spectral_qc_by_well': {well: copy.deepcopy(evidence['spectral_qc_by_well'].get(well)) for well in wells},
            'missing_wells': {well: evidence['missing_wells'][well] for well in wells
                              if well in evidence['missing_wells']},
        }
    return snapshots


def merge_shadow_snapshots(existing, new):
    '''Return a new complete history; reject mutations and policy mixing.'''
    if not isinstance(existing, dict) or not isinstance(new, dict) or not new:
        raise StabilityResponseValidationError('Existing and new snapshot histories are required')
    merged = copy.deepcopy(existing)
    for identity, snapshot in new.items():
        if identity != snapshot.get('condition_id'):
            raise StabilityResponseValidationError('Snapshot condition identity mismatch')
        if identity in merged and merged[identity] != snapshot:
            raise StabilityResponseValidationError('Frozen shadow snapshot cannot be changed')
        merged[identity] = copy.deepcopy(snapshot)
    policies = {row.get('policy_id') for row in merged.values()}
    if len(policies) != 1 or None in policies:
        raise StabilityResponseValidationError('Shadow snapshots cannot mix scientific policies')
    return merged


def shadow_training_records(snapshots):
    '''Bind frozen summaries to their saved normalized recipes.'''
    if not snapshots:
        raise StabilityResponseValidationError('No frozen shadow snapshots available')
    policies = {row.get('policy_id') for row in snapshots.values()}
    if len(policies) != 1 or None in policies:
        raise StabilityResponseValidationError('Shadow snapshots cannot mix scientific policies')
    evidence = {'policy_id': next(iter(policies)),
                'condition_summaries': {key: row['condition_summary']
                                        for key, row in snapshots.items()}}
    recipes = {key: row['normalized_recipe'] for key, row in snapshots.items()}
    return build_shadow_records(evidence, recipes), evidence['policy_id']
