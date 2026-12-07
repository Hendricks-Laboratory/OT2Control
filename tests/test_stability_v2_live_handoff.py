'''Hardware-free controller/model/feasible-selection v2 handoff checks.'''
import unittest
import numpy as np

from auto_stability import AutoStabilityValidationError, canonical_reagent_name
from auto_stability_response_v2_model import StabilityV2ShadowModel
from auto_stability_response_v2 import RESPONSE_VERSION
from test_stability_only_controller_lifecycle import _extract_function
from test_stability_only_selection import _model, _ConstantSignalModel

POLICY = 'sha256:' + 'a' * 64


def record(identity, recipe, rate, status='eligible'):
    return {'condition_id': identity, 'response_version': RESPONSE_VERSION,
            'policy_id': POLICY, 'status': status,
            'mean_log_loss_rate_per_s': rate, 'normalized_recipe': [recipe]}


def context():
    return _extract_function('_get_auto_stability_only_selection_context', {
        'STABILITY_MODE_STABILITY_ONLY': 'stability_only',
        'STABILITY_MODEL_STATUS_FIT_FAILED': 'fit_failed',
        'STABILITY_SIGNAL_MODEL_STATUS_FIT_FAILED': 'fit_failed',
        'AutoStabilityValidationError': AutoStabilityValidationError,
        'canonical_reagent_name': canonical_reagent_name,
    })


class HandoffTests(unittest.TestCase):
    def setup_controller(self):
        obj = type('ControllerStub', (), {})()
        obj.robo_params = {'auto_stability_mode': 'stability_only',
                           'auto_stability_response_mode': 'normalized_v2',
                           'auto_stability_trigger_reagent': 'fixed_trigger'}
        obj.variable_reagents = ['silver']
        obj.auto_stability_shadow_v2_model = StabilityV2ShadowModel(['silver'], POLICY)
        obj.auto_stability_shadow_v2_summary = obj.auto_stability_shadow_v2_model.refresh(
            [record('a', .2, .001)])
        obj.auto_stability_shadow_v2_summary['selection_role'] = 'live_v2'
        obj.auto_stability_shadow_v2_snapshots = {'a': {'condition_summary': {'status': 'eligible'}}}
        obj.auto_stability_signal_model_training_records = [
            {'condition_id': 'a', 'stability_signal_model_training_status': 'accepted'}]
        # Deliberately fitted legacy model: it must never be a v2 fallback.
        obj.auto_stability_model = type('Legacy', (), {'status': 'fitted'})()
        obj.auto_stability_model_summary = {'status': 'fitted'}
        obj.auto_stability_signal_model = _ConstantSignalModel()
        obj.auto_stability_signal_model_summary = {'status': 'fitted'}
        return obj

    def test_insufficient_or_failed_v2_never_falls_back_to_legacy(self):
        obj = self.setup_controller()
        with self.assertRaises(AutoStabilityValidationError):
            context()(obj)
        obj.auto_stability_shadow_v2_summary = {'status': 'shadow_failed', 'error': 'test'}
        with self.assertRaises(AutoStabilityValidationError):
            context()(obj)

    def test_real_v2_gp_flows_through_feasible_selector(self):
        obj = self.setup_controller()
        rows = [record('a', .2, .001), record('b', .8, .002),
                record('c', .5, None, 'incomplete')]
        obj.auto_stability_shadow_v2_summary = obj.auto_stability_shadow_v2_model.refresh(rows)
        obj.auto_stability_shadow_v2_summary['selection_role'] = 'live_v2'
        obj.auto_stability_shadow_v2_snapshots['b'] = {'condition_summary': {'status': 'eligible'}}
        obj.auto_stability_signal_model_training_records.append(
            {'condition_id': 'b', 'stability_signal_model_training_status': 'accepted'})
        obj.auto_stability_signal_model_training_records.pop()
        with self.assertRaisesRegex(AutoStabilityValidationError, 'histories do not match'):
            context()(obj)
        obj.auto_stability_signal_model_training_records.append(
            {'condition_id': 'b', 'stability_signal_model_training_status': 'accepted'})
        loss, signal, trigger = context()(obj)
        self.assertIs(loss, obj.auto_stability_shadow_v2_model)
        self.assertEqual(2, loss.X.shape[0])
        self.assertIsNone(trigger)
        optimizer = _model(volume_feasible=lambda recipe: recipe[0] >= .5)
        proposal = optimizer.getNextStabilityOnlyReaction(loss, signal, .35, .65, 1.0)
        self.assertGreaterEqual(float(proposal[0][0]), .5 - 1e-6)
        self.assertIsNone(optimizer.last_stability_only_selection_metadata[
            'predicted_stability_loss_rate_absorbance_per_s'])
        self.assertEqual(RESPONSE_VERSION, optimizer.last_stability_only_selection_metadata[
            'stability_response_version'])

    def test_v2_signal_model_filters_conditions_by_frozen_response(self):
        rows = [{'condition_id': 'a', 'stability_signal_model_training_status': 'accepted'},
                {'condition_id': 'b', 'stability_signal_model_training_status': 'accepted'}]
        def build(**kwargs):
            return [dict(row) for row in rows]
        fn = _extract_function('_refresh_auto_stability_signal_model_from_reporting', {
            'STABILITY_MODE_STABILITY_ONLY': 'stability_only',
            'build_stability_signal_model_training_records': build,
        })
        class Signal:
            def refresh_from_training_records(self, records):
                self.records = records
                return {'status': 'insufficient_observations', 'accepted_condition_count': 1}
        obj = type('ControllerStub', (), {})()
        obj.robo_params = {'auto_stability_mode': 'stability_only',
                           'auto_stability_response_mode': 'normalized_v2',
                           'auto_terminal_verbosity': 'essential'}
        obj.variable_reagents = ['silver']; obj.min_conc = [0]; obj.max_conc = [1]
        obj.auto_model_performance_rows = []
        obj.auto_stability_signal_model = Signal()
        obj.auto_stability_shadow_v2_snapshots = {
            'a': {'condition_summary': {'status': 'eligible'}},
            'b': {'condition_summary': {'status': 'incomplete'}}}
        obj._get_auto_stability_companion_reporting_records = lambda: {'condition_summaries': []}
        obj._write_auto_stability_signal_model_exports = lambda: None
        fn(obj)
        self.assertEqual(['accepted', 'rejected_v2_condition_ineligible'],
                         [r['stability_signal_model_training_status']
                          for r in obj.auto_stability_signal_model.records])


if __name__ == '__main__':
    unittest.main()
