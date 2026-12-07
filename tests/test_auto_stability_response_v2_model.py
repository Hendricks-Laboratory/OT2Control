'''Hardware-free shadow model isolation and atomicity tests.'''
import unittest
from unittest import mock
import math

from auto_stability_response_v2 import RESPONSE_VERSION, StabilityResponseValidationError
from auto_stability_response_v2_model import StabilityV2ShadowModel, build_shadow_records

POLICY = 'sha256:' + 'a' * 64


def record(condition, rate, recipe):
    return {'condition_id': condition, 'response_version': RESPONSE_VERSION,
            'policy_id': POLICY, 'status': 'eligible',
            'mean_log_loss_rate_per_s': rate, 'normalized_recipe': recipe}


class FakeBackend:
    fail = False

    def __init__(self, reagents):
        self.records = []

    def refresh_from_training_records(self, records):
        self.records = records
        if self.fail:
            return {'status': 'fit_failed', 'error': 'synthetic failure'}
        return {'status': 'fitted' if len(records) >= 2 else 'insufficient_observations',
                'fitted': len(records) >= 2}

    def predict_log10_loss_rate_distribution(self, recipes):
        return len(self.records)


class ShadowModelTests(unittest.TestCase):
    def setUp(self):
        FakeBackend.fail = False
        self.patcher = mock.patch('auto_stability_response_v2_model.AutoStabilityModel', FakeBackend)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.model = StabilityV2ShadowModel(['silver', 'bromide'], POLICY)
        self.a = record('run|0|0', .001, [.1, .2])
        self.b = record('run|1|1', .002, [.3, .4])

    def test_cumulative_history_and_target_version_are_explicit(self):
        self.model.refresh([self.a])
        result = self.model.refresh([self.a, self.b])
        self.assertTrue(result['fitted'])
        self.assertEqual(2, result['accepted_condition_count'])
        self.assertEqual(RESPONSE_VERSION, result['response_version'])
        self.assertEqual('log10(normalized_log_loss_rate_per_s)', result['model_target_transform'])
        self.assertEqual(2, self.model.predict([[.1, .2]]))

    def test_old_history_cannot_be_removed_or_rescored(self):
        self.model.refresh([self.a, self.b])
        for records in ([self.b], [dict(self.a, mean_log_loss_rate_per_s=.003), self.b],
                        [dict(self.a, status='incomplete'), self.b]):
            with self.assertRaises(StabilityResponseValidationError):
                self.model.refresh(records)
        self.assertEqual(2, self.model.predict([[.1, .2]]))

    def test_failed_fit_does_not_replace_old_backend(self):
        self.model.refresh([self.a, self.b])
        FakeBackend.fail = True
        result = self.model.refresh([self.a, self.b, record('run|2|2', .003, [.5, .6])])
        self.assertEqual('fit_failed', result['status'])
        self.assertEqual(2, self.model.predict([[.1, .2]]))

    def test_mixed_policy_duplicate_identity_and_censored_values(self):
        for rows in ([dict(self.a, policy_id='other')], [self.a, self.a],
                     [dict(self.a, response_version='legacy')]):
            with self.assertRaises(StabilityResponseValidationError):
                self.model.refresh(rows)
        censored = dict(self.a, status='decline_below_detection_limit',
                        mean_log_loss_rate_per_s=None)
        result = self.model.refresh([censored])
        self.assertEqual(0, result['accepted_condition_count'])
        self.assertEqual('excluded', result['audit'][0]['status'])

    def test_evidence_recipe_binding_requires_matching_identity(self):
        summary = {'condition_id': 'run|0|0', 'response_version': RESPONSE_VERSION,
                   'policy_id': POLICY, 'status': 'eligible',
                   'mean_log_loss_rate_per_s': .001}
        evidence = {'condition_summaries': {'run|0|0': summary}, 'policy_id': POLICY}
        records = build_shadow_records(evidence, {'run|0|0': [.1, .2]})
        self.assertEqual('run|0|0', records[0]['condition_id'])
        with self.assertRaises(StabilityResponseValidationError):
            build_shadow_records(evidence, {'wrong': [.1, .2]})
        with self.assertRaises(StabilityResponseValidationError):
            build_shadow_records(dict(evidence, policy_id='sha256:' + 'b' * 64),
                                 {'run|0|0': [.1, .2]})


class ActualBackendShadowTests(unittest.TestCase):
    def test_actual_backend_fits_cumulative_history_and_returns_finite_sd(self):
        model = StabilityV2ShadowModel(['silver', 'bromide'], POLICY)
        first = record('run|0|0', .001, [.1, .2])
        second = record('run|1|1', .002, [.3, .4])
        third = record('run|2|2', .0005, [.5, .6])
        self.assertFalse(model.refresh([first])['fitted'])
        self.assertTrue(model.refresh([first, second])['fitted'])
        self.assertEqual(3, model.refresh([first, second, third])['accepted_condition_count'])
        mean, sd = model.predict([[.2, .3]])
        self.assertTrue(math.isfinite(float(mean[0])))
        self.assertTrue(math.isfinite(float(sd[0])))
        self.assertGreaterEqual(float(sd[0]), 0)


if __name__ == '__main__':
    unittest.main()
