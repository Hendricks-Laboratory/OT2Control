'''Pure snapshot construction and history checks for v2 shadow reporting.'''

import copy
import json
import math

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


def build_shadow_batch_snapshots(records, condition_rows, batch_number,
                                 variable_reagents, minimums, maximums,
                                 response_settings, qc_settings,
                                 max_replicate_log10_sd, expected_replicates):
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
