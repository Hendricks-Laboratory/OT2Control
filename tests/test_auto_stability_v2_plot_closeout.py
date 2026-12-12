'''Hardware-free tests for v2 display and insufficient-evidence reporting.'''

import copy
import ast
import os
import sys
import tempfile
import traceback
import types
import unittest
from unittest import mock

import numpy as np

from auto_stability import AutoStabilityValidationError
from auto_stability_plotting import write_stability_plot_suite
from auto_stability_dashboard_plotting import write_stability_dashboard_plot_suite
from auto_stability_spectral_qc_plotting import write_stability_spectral_admissibility_plot_suite
from auto_stability_plot_review import (
    load_stability_plot_review_bundle, write_stability_plot_review_bundle,
)
from auto_stability_v2_plotting import v2_plot_view, write_v2_response_plot
from test_stability_only_controller_lifecycle import _extract_function


def records():
    trigger = '2026-01-01T00:00:00+00:00'
    rows = [dict(wellname='w1', raw_scan_id='s1',
                 trigger_completed_at_utc=trigger,
                 scan_started_at_utc='2026-01-01T00:00:08+00:00',
                 scan_completed_at_utc='2026-01-01T00:00:12+00:00',
                 elapsed_s_from_trigger_to_scan_start=8,
                 reference_absorbance=.5, metric_eligible_interval=True),
            dict(wellname='w1', raw_scan_id='s2',
                 trigger_completed_at_utc=trigger,
                 scan_started_at_utc='2026-01-01T00:04:55+00:00',
                 scan_completed_at_utc='2026-01-01T00:05:05+00:00',
                 elapsed_s_from_trigger_to_scan_start=295,
                 reference_absorbance=.4, metric_eligible_interval=True)]
    return {'stability_response_mode': 'normalized_v2',
            'spectral_evidence_decision_horizon_s': 300,
            'spectral_evidence_maximum_window_s': 600,
            'trajectory_rows': rows, 'well_metrics': [{'wellname': 'w1', 'status': 'eligible'}],
            'raw_spectral_evidence': {'evidence_rows': copy.deepcopy(rows), 'spectra_by_pair': {}},
            'spectral_admissibility': {'mode': 'monitor_only',
                'per_well_rows': [{'wellname': 'w1', 'spectral_qc_status': 'wrong_late_qc'}]},
            'v2_frozen_snapshots': {'condition-1': {
                'batch_number': 0, 'expected_wells': ['w1', 'w2'],
                'condition_summary': {'status': 'incomplete',
                    'mean_log_loss_rate_per_s': None,
                    'well_statuses': {'w1': 'eligible', 'w2': 'censored'}},
                'well_responses': {'w1': {'log_loss_rate_per_s': .001},
                                   'w2': {'log_loss_rate_per_s': None}},
                'spectral_qc_by_well': {'w1': {'wellname': 'w1', 'spectral_qc_status': 'pass'}}}},
            'v2_training_audit': [{'condition_id': 'condition-1',
                                   'status': 'excluded', 'reason': 'incomplete'}]}


class V2PlotTests(unittest.TestCase):
    def test_decision_view_is_copy_and_checks_entire_interval(self):
        source = records()
        original = copy.deepcopy(source)
        view = v2_plot_view(source)
        self.assertEqual(original, source)
        self.assertEqual([True, False], [r['metric_eligible_interval'] for r in view['trajectory_rows']])
        self.assertEqual([True, False], [r['metric_eligible_interval'] for r in view['raw_spectral_evidence']['evidence_rows']])
        self.assertEqual('eligible', view['well_metrics'][0]['status'])
        self.assertEqual('pass', view['spectral_admissibility']['per_well_rows'][0]['spectral_qc_status'])
        del source['trajectory_rows'][0]['scan_completed_at_utc']
        self.assertFalse(v2_plot_view(source)['trajectory_rows'][0]['metric_eligible_interval'])

    def test_v2_never_invokes_legacy_condition_plot(self):
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch('auto_stability_plotting._plot_condition_loss_rates', side_effect=AssertionError('legacy')):
                write_stability_plot_suite(v2_plot_view(records()), directory, 300, 600)

    def test_v2_snapshot_bundle_roundtrip_and_render(self):
        source = records()
        with tempfile.TemporaryDirectory() as directory:
            path = write_stability_plot_review_bundle(source, os.path.join(directory, 'bundle.json'))
            restored = load_stability_plot_review_bundle(path)
            self.assertEqual(source['v2_frozen_snapshots'], restored['v2_frozen_snapshots'])
            paths = write_v2_response_plot(restored, directory)
            self.assertEqual(1, len(paths))
            self.assertTrue(os.path.isfile(paths[0]))
            restored['v2_frozen_snapshots'] = {}
            self.assertTrue(os.path.isfile(write_v2_response_plot(restored, directory)[0]))

    def test_v2_dashboard_suppresses_legacy_metric_panels(self):
        source = records()
        source['dashboard_records'] = {'replicate_rows': [{'wellname': 'w1'}]}
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch('auto_stability_dashboard_plotting._plot_replicate_loss_rates',
                            side_effect=AssertionError('legacy metric')):
                with mock.patch('auto_stability_dashboard_plotting._plot_well_completeness_matrix',
                                side_effect=AssertionError('legacy status')):
                    self.assertEqual([], write_stability_dashboard_plot_suite(source, directory))

    def test_v2_qc_figure_has_mode_specific_filename(self):
        source = v2_plot_view(records())
        with tempfile.TemporaryDirectory() as directory:
            paths = write_stability_spectral_admissibility_plot_suite(source, directory)
            self.assertTrue(paths[0].endswith('spectral_admissibility_v2_final.png'))

    def test_legacy_records_keep_existing_behaviour(self):
        source = records()
        source.pop('stability_response_mode')
        self.assertEqual(source, v2_plot_view(source))
        self.assertEqual([], write_v2_response_plot(source, '/not-used'))


class V2CloseoutTests(unittest.TestCase):
    def _run_with_error(self, message, mode='normalized_v2'):
        run = _extract_function('_run_auto_stability_only', {
            'np': np, 'copy': copy, 'AutoStabilityValidationError': AutoStabilityValidationError})
        class Controller:
            robo_params = {'auto_model_checkpoint_mode': 'off', 'auto_stability_response_mode': mode}
            def __init__(self): self.exports = []
            def Normalize_Denormalize_Recipes(self, x, normalize_flag): return x
            def _apply_true_zero_transfer_rule_to_recipes(self, x): return x
            def _validate_auto_recipe_volume_feasibility(self, *args, **kwargs): pass
            def _export_auto_batch_recipe_design(self, **kwargs): pass
            def _execute_auto_stability_only_batch(self, **kwargs): pass
            def _get_auto_stability_only_selection_context(self): raise AutoStabilityValidationError(message)
            def _export_auto_stability_insufficient_evidence(self, error): self.exports.append(str(error))
        model = types.SimpleNamespace(_auto_model_checkpoint_imported=False, curr_iter=0,
            max_iters=1, generate_initial_design=lambda: np.array([[.2], [.8]]))
        controller = Controller()
        with self.assertRaisesRegex(AutoStabilityValidationError, message):
            run(controller, model)
        return controller

    def test_insufficient_exports_then_preserves_original_failure(self):
        controller = self._run_with_error(
            'Stability-only selection requires fitted current-run models')
        self.assertEqual([], controller.exports)
        self.assertIsInstance(controller._auto_stability_partial_report_error,
                              AutoStabilityValidationError)

    def test_unrelated_fault_and_legacy_do_not_export(self):
        self.assertFalse(hasattr(self._run_with_error('history mismatch'),
                                 '_auto_stability_partial_report_error'))
        self.assertFalse(hasattr(self._run_with_error(
            'Stability-only selection requires fitted current-run models', mode='legacy'),
            '_auto_stability_partial_report_error'))

    def test_reporting_occurs_after_inner_error_boundary_and_preserves_error(self):
        path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'controller.py')
        with open(path, encoding='utf-8') as handle:
            tree = ast.parse(handle.read())
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == 'terminal_output_capture_guard')
        namespace = {'sys': sys, 'traceback': traceback}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
                     path, 'exec'), namespace)
        calls = []
        error = AutoStabilityValidationError('insufficient')
        class Controller:
            terminal_log_file_handle = None
            _auto_stability_partial_report_error = error
            def _export_auto_stability_insufficient_evidence(self, exc):
                self.asserted = exc
                calls.append('report')
            def _stop_terminal_output_capture(self): calls.append('stop_capture')
        def after_inner_boundary(self):
            calls.append('inner_boundary')
            raise error
        controller = Controller()
        with self.assertRaises(AutoStabilityValidationError) as caught:
            namespace['terminal_output_capture_guard'](after_inner_boundary)(controller)
        self.assertIs(error, caught.exception)
        self.assertEqual(['inner_boundary', 'report', 'stop_capture'], calls)
        self.assertIsNone(controller._auto_stability_partial_report_error)

    def test_partial_export_does_not_call_normal_finalizer(self):
        fn = _extract_function('_export_auto_stability_insufficient_evidence', {'os': os})
        with tempfile.TemporaryDirectory() as directory:
            class Controller:
                out_path = directory
                robo_params = {'auto_plot_profile': 'off'}
                def __init__(self): self.calls = []
                def _export_auto_model_performance_log(self): self.calls.append('performance')
                def _generate_auto_stability_reporting_exports(self): self.calls.append('records')
                def close_connection(self): raise AssertionError('no physical teardown here')
            controller = Controller()
            fn(controller, ValueError('insufficient'))
            self.assertEqual(['performance', 'records'], controller.calls)
            with open(os.path.join(directory, 'auto_run_report.md'), encoding='utf-8') as handle:
                report = handle.read()
            self.assertIn('No further recipe was selected', report)
            self.assertIn('not a completed observation window', report)


if __name__ == '__main__':
    unittest.main()
