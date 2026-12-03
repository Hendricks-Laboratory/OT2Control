'''Source-contract checks for the isolated Stage 14G3 monitor-only route.'''

from __future__ import print_function

import ast
import os
import tempfile
import textwrap
import unittest


REPOSITORY_ROOT = os.path.dirname(os.path.dirname(__file__))
CONTROLLER_PATH = os.path.join(REPOSITORY_ROOT, 'controller.py')


def _read_controller():
    with open(CONTROLLER_PATH, encoding='utf-8') as handle:
        return handle.read()


def _class_method_source(source, class_name, method_name):
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for method in node.body:
                if isinstance(method, ast.FunctionDef) and method.name == method_name:
                    return ast.get_source_segment(source, method)
    raise AssertionError('Missing {}.{}.'.format(class_name, method_name))


class Stage14G3MonitorControllerContractTests(unittest.TestCase):
    def test_launcher_uses_dedicated_monitor_controller(self):
        source = _read_controller()
        launcher = _class_method_source(
            source, 'AutoStabilityMonitorContr', '__init__'
        )
        self.assertIn('_stability_monitor_only_execution = True', launcher)
        self.assertIn('super().__init__', launcher)
        self.assertIn('auto_stability_monitor_only', source)
        self.assertIn("elif args.mode == 'stability_monitor'", source)

    def test_monitor_execution_never_constructs_or_updates_an_optimizer(self):
        source = _read_controller()
        runner = _class_method_source(
            source, 'AutoStabilityMonitorContr', '_run_monitor_only'
        )
        self.assertNotIn('OptimizationModel(', runner)
        self.assertNotIn('initialize_optimizer(', runner)
        self.assertNotIn('model.update_', runner)
        self.assertIn("'model_updates_permitted': False", runner)
        self.assertIn("condition_type='monitor_only'", runner)
        self.assertIn('LIFECYCLE_PROCESSING_BATCH', runner)
        self.assertIn("'batch_measurement_completed'", runner)
        self.assertIn('LIFECYCLE_READY_FOR_BATCH', runner)

    def test_normal_auto_is_rejected_before_connection(self):
        source = _read_controller()
        parser_method = _class_method_source(
            source, 'AutoContr',
            '_initialize_auto_stability_monitor_only_configuration'
        )
        self.assertIn('Use -m stability_monitor.', parser_method)
        self.assertIn('auto_preparation_mode=off', parser_method)
        self.assertIn('auto_stability_debug_mode=off', parser_method)

    def test_monitor_values_are_explicitly_audit_only(self):
        source = _read_controller()
        export_method = _class_method_source(
            source, 'AutoContr', '_build_labeled_auto_experiment_data_export'
        )
        self.assertIn("'auto_stability_monitor_only'", export_method)
        self.assertIn("'lambda_max_nm_audit_only'", export_method)

    def test_fixed_conditions_are_loaded_before_connection(self):
        source = _read_controller()
        loader = _class_method_source(
            source, 'AutoStabilityMonitorContr',
            '_initialize_auto_preparation_plan'
        )
        self.assertIn('g2d.download', loader)
        self.assertIn('build_stability_monitor_condition_manifest', loader)
        self.assertIn("'auto_preparation_mode', 'off'", loader)

    def test_monitor_finalization_generates_only_reporting_artifacts(self):
        source = _read_controller()
        finalizer = _class_method_source(
            source, 'AutoStabilityMonitorContr',
            '_finalize_auto_stability_monitor_reporting_artifacts'
        )
        report_writer = _class_method_source(
            source, 'AutoStabilityMonitorContr',
            '_write_auto_stability_monitor_report'
        )
        runner = _class_method_source(
            source, 'AutoStabilityMonitorContr', '_run_monitor_only'
        )
        self.assertIn("'auto_plot_profile'", finalizer)
        self.assertIn("!= 'off'", finalizer)
        self.assertIn('_plot_auto_stability_reporting_artifacts()', finalizer)
        self.assertIn('_append_auto_plot_manifest(', finalizer)
        self.assertIn('_write_auto_stability_monitor_report()', finalizer)
        self.assertIn('Fixed-Condition Stability Monitor Run Report', report_writer)
        self.assertIn('did not construct or update an optimizer', report_writer)
        self.assertIn(
            '_finalize_auto_stability_monitor_reporting_artifacts()', runner
        )
        for prohibited in (
                'OptimizationModel(', 'initialize_optimizer(', 'model.update_'):
            self.assertNotIn(prohibited, finalizer)
            self.assertNotIn(prohibited, report_writer)

    def test_monitor_report_is_target_free_and_plot_profile_is_honored(self):
        source = _read_controller()
        report_writer_source = _class_method_source(
            source, 'AutoStabilityMonitorContr',
            '_write_auto_stability_monitor_report'
        )
        finalizer_source = _class_method_source(
            source, 'AutoStabilityMonitorContr',
            '_finalize_auto_stability_monitor_reporting_artifacts'
        )
        namespace = {'os': os}
        exec(textwrap.dedent(report_writer_source), namespace)
        exec(textwrap.dedent(finalizer_source), namespace)
        write_report = namespace['_write_auto_stability_monitor_report']
        finalize = namespace[
            '_finalize_auto_stability_monitor_reporting_artifacts'
        ]

        class Harness(object):
            def __init__(self, directory, profile):
                self.out_path = directory
                self.robo_params = {
                    'auto_plot_profile': profile,
                    'auto_stability_mixing_mode': 'pipette_mix',
                    'auto_stability_scan_schedule': 'each_completion',
                    'auto_stability_observation_window_s': 300,
                }
                self.auto_stability_monitor_manifest = {
                    'manifest_sha256': 'declared-manifest',
                    'conditions': [{'condition_id': 'declared_control'}],
                }
                self.auto_stability_reporting_summary = {
                    'trajectory_row_count': 3,
                    'well_metric_count': 1,
                    'eligible_well_count': 0,
                    'scheduler_audit_summary': {
                        'status': 'no_detected_manifest_violation'
                    },
                }
                self.plot_calls = 0
                self.manifest_calls = []

            def _plot_auto_stability_reporting_artifacts(self):
                self.plot_calls += 1
                path = os.path.join(self.out_path, 'Plots', 'stability',
                                    'monitor_final.png')
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, 'w', encoding='utf-8') as handle:
                    handle.write('derived plot')
                self.auto_stability_reporting_summary['plot_paths'] = [path]
                return [path]

            def _append_auto_plot_manifest(self, stage, paths):
                self.manifest_calls.append((stage, list(paths)))

            def _write_auto_stability_monitor_report(self):
                return write_report(self)

            def _record_auto_live_run_event(self, *args):
                raise AssertionError('no failure event is expected')

        with tempfile.TemporaryDirectory() as directory:
            rendered = Harness(directory, 'final_only')
            finalize(rendered)
            report_path = os.path.join(directory, 'auto_run_report.md')
            with open(report_path, encoding='utf-8') as handle:
                report = handle.read()
            self.assertEqual(1, rendered.plot_calls)
            self.assertEqual('final_stability_monitor',
                             rendered.manifest_calls[0][0])
            self.assertIn('Fixed-Condition Stability Monitor Run Report', report)
            self.assertIn('did not construct or update an optimizer', report)
            self.assertIn('monitor_final.png', report)
            self.assertNotIn('minimize predicted', report)

            disabled = Harness(directory, 'off')
            finalize(disabled)
            self.assertEqual(0, disabled.plot_calls)
            self.assertEqual([], disabled.manifest_calls)


if __name__ == '__main__':
    unittest.main()
