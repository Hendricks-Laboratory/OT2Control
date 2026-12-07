'''Versioned model contract for the normalized retention response.

A separately opted-in controller may use this model for selection. A fresh legacy GP backend is
used only as a numerical regression primitive; its legacy metadata is never
exposed as the meaning of this versioned target.
'''

import copy
import math
import re

from auto_stability_model import AutoStabilityModel
from auto_stability_response_v2 import RESPONSE_VERSION, StabilityResponseValidationError


def build_shadow_records(evidence, normalized_recipes):
    '''Bind each validated condition summary to its explicit physical recipe.'''
    if not isinstance(evidence, dict) or not isinstance(normalized_recipes, dict):
        raise StabilityResponseValidationError('Response evidence and recipe mapping are required')
    summaries = evidence.get('condition_summaries')
    policy = evidence.get('policy_id')
    if (not isinstance(summaries, dict) or not isinstance(policy, str)
            or not re.fullmatch(r'sha256:[0-9a-f]{64}', policy)):
        raise StabilityResponseValidationError('Versioned evidence policy and condition summaries are required')
    if set(normalized_recipes) != set(summaries):
        raise StabilityResponseValidationError('Recipe identities must exactly match condition summaries')
    result = []
    for condition in sorted(summaries):
        summary = summaries[condition]
        if (not isinstance(summary, dict) or summary.get('condition_id') != condition
                or summary.get('response_version') != RESPONSE_VERSION
                or summary.get('policy_id') != policy):
            raise StabilityResponseValidationError('Condition summary identity or response policy mismatch')
        result.append({
            'condition_id': condition, 'response_version': RESPONSE_VERSION,
            'policy_id': policy, 'status': summary.get('status'),
            'mean_log_loss_rate_per_s': summary.get('mean_log_loss_rate_per_s'),
            'normalized_recipe': copy.deepcopy(normalized_recipes[condition]),
        })
    return result


class StabilityV2ShadowModel:
    '''Fit immutable condition-level histories without mixing response policies.'''

    response_version = RESPONSE_VERSION

    def __init__(self, variable_reagents, policy_id):
        names = tuple(str(name).strip() for name in variable_reagents)
        if not names or any(not name for name in names) or len(set(names)) != len(names):
            raise StabilityResponseValidationError('Distinct variable reagent names are required')
        if not isinstance(policy_id, str) or not re.fullmatch(r'sha256:[0-9a-f]{64}', policy_id):
            raise StabilityResponseValidationError('A canonical SHA-256 response policy identity is required')
        self.variable_reagents = names
        self.policy_id = policy_id.strip()
        self._accepted = {}
        self._backend = None

    def refresh(self, condition_records):
        '''Rebuild from complete cumulative condition records, atomically.

        Every record must identify its condition, exact response version and
        policy; censored/incomplete conditions stay audit-only. Historical
        accepted records cannot be replaced, removed, or silently re-scored.
        '''
        if not isinstance(condition_records, (list, tuple)):
            raise StabilityResponseValidationError('Complete condition record history is required')
        accepted, seen, audit = {}, set(), []
        for original in condition_records:
            if not isinstance(original, dict):
                raise StabilityResponseValidationError('Condition records must be dictionaries')
            row = copy.deepcopy(original)
            condition = str(row.get('condition_id') or '').strip()
            if not condition or condition in seen:
                raise StabilityResponseValidationError('Condition identities must be unique and nonblank')
            seen.add(condition)
            if row.get('response_version') != RESPONSE_VERSION or row.get('policy_id') != self.policy_id:
                raise StabilityResponseValidationError('Response version or policy identity mismatch')
            if row.get('status') != 'eligible':
                audit.append({'condition_id': condition, 'status': 'excluded',
                              'reason': row.get('status') or 'missing_status'})
                continue
            try:
                rate = float(row['mean_log_loss_rate_per_s'])
                recipe = tuple(float(value) for value in row['normalized_recipe'])
            except (KeyError, TypeError, ValueError) as exc:
                raise StabilityResponseValidationError('Eligible record requires finite response and recipe') from exc
            if (not math.isfinite(rate) or rate <= 0 or len(recipe) != len(self.variable_reagents)
                    or any(not math.isfinite(value) or not 0 <= value <= 1 for value in recipe)):
                raise StabilityResponseValidationError('Invalid eligible response or normalized recipe')
            accepted[condition] = (recipe, rate)
            audit.append({'condition_id': condition, 'status': 'accepted', 'reason': ''})
        for condition, previous in self._accepted.items():
            if accepted.get(condition) != previous:
                raise StabilityResponseValidationError('Accepted cumulative history was removed or changed')
        backend_records = [
            {'stability_model_training_status': 'accepted',
             'normalized_recipe': list(recipe),
             'model_target_log10_loss_rate': math.log10(rate)}
            for condition, (recipe, rate) in sorted(accepted.items())
        ]
        candidate = AutoStabilityModel(self.variable_reagents)
        result = candidate.refresh_from_training_records(backend_records)
        if result.get('status') == 'fit_failed':
            return {'status': 'fit_failed', 'fitted': False,
                    'error': result.get('error'), 'accepted_condition_count': len(accepted),
                    'response_version': RESPONSE_VERSION, 'policy_id': self.policy_id,
                    'audit': audit}
        self._backend = candidate
        self._accepted = accepted
        return {'status': result.get('status'), 'fitted': bool(result.get('fitted')),
                'accepted_condition_count': len(accepted), 'response_version': RESPONSE_VERSION,
                'policy_id': self.policy_id, 'model_target_transform': 'log10(normalized_log_loss_rate_per_s)',
                'audit': audit}

    def predict(self, normalized_recipes):
        '''Return GP mean and SD in log10(k_opt / s^-1) units.'''
        if self._backend is None:
            raise StabilityResponseValidationError('No shadow model history is available')
        return self._backend.predict_log10_loss_rate_distribution(normalized_recipes)

    @property
    def status(self):
        return getattr(self._backend, 'status', 'insufficient_observations')

    @property
    def X(self):
        if self._backend is None:
            import numpy as np
            return np.empty((0, len(self.variable_reagents)))
        return self._backend.X

    def predict_log10_loss_rate_distribution(self, normalized_recipes):
        return self.predict(normalized_recipes)
