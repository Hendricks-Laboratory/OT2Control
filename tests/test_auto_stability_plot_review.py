'''Hardware-free tests for immutable final-stability plot review bundles.'''

import copy
import ast
import os
import tempfile
import unittest
from pathlib import Path

from auto_stability_plot_review import (
    load_stability_plot_review_bundle,
    render_stability_plot_review_bundle,
    write_stability_plot_review_bundle,
)


def _records():
    return {
        'trajectory_rows': [{
            'raw_scan_id': '001', 'wellname': 'well_a',
            'elapsed_s_from_trigger_to_scan_start': 10.0,
            'reference_absorbance': 0.50,
            'metric_eligible_interval': True,
            'scan_started_at_utc': '2026-12-01T00:00:10+00:00',
        }],
        'timing_rows': [{
            'raw_scan_id': '001', 'wellname': 'well_a',
            'observation_reason': 'each_completion',
            'scan_started_at_utc': '2026-12-01T00:00:10+00:00',
        }],
        'well_metrics': [{
            'wellname': 'well_a', 'batch_number': 0,
            'condition_id': 'condition_0', 'condition_type': 'monitor_only',
            'status': 'eligible',
        }],
        'condition_summaries': [{
            'batch_number': 0, 'reaction_number': 0,
            'condition_loss_rate_mean_absorbance_per_s': 0.001,
            'condition_loss_rate_sample_sd_absorbance_per_s': 0.0,
            'eligible_well_count': 1, 'total_well_count': 1,
        }],
        'lifecycle_rows': [{
            'event_type': 'trigger_transfer_completed', 'wellname': 'well_a',
            'recorded_at_utc': '2026-12-01T00:00:00+00:00',
        }],
        'raw_spectral_evidence': {
            'evidence_rows': [{
                'raw_scan_id': '001', 'wellname': 'well_a',
                'elapsed_s_from_trigger_to_scan_start': 10.0,
                'metric_eligible_interval': True,
                'lambda_max_nm': 520.0, 'peak_absorbance': 1.0,
                'fwhm_nm': 20.0, 'fwhm_status': 'defined',
            }],
            'spectra_by_pair': {('001', 'well_a'): [
                (500.0, 0.0), (510.0, 0.5), (520.0, 1.0),
                (530.0, 0.5), (540.0, 0.0),
            ]},
        },
        'spectral_evidence_decision_horizon_s': 60.0,
        'spectral_evidence_maximum_window_s': 120.0,
    }


class AutoStabilityPlotReviewTests(unittest.TestCase):
    def test_controller_final_reporting_exports_the_review_bundle(self):
        '''Keep the plotting-only review artifact wired to finalized records.'''
        source = Path(__file__).resolve().parents[1].joinpath(
            'controller.py'
        ).read_text(encoding='utf-8')
        tree = ast.parse(source, filename='controller.py')
        functions = {
            node.name: node for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef)
        }
        reporting_function = functions[
            '_generate_auto_stability_reporting_exports'
        ]
        call_names = [
            node.func.id for node in ast.walk(reporting_function)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        ]
        self.assertIn('write_stability_plot_review_bundle', call_names)
        self.assertIn('stability_plot_review_input.json', source)

    def test_bundle_round_trip_preserves_spectral_pairs_without_mutation(self):
        records = _records()
        original = copy.deepcopy(records)
        with tempfile.TemporaryDirectory() as directory:
            path = write_stability_plot_review_bundle(
                records, os.path.join(directory, 'input.json')
            )
            restored = load_stability_plot_review_bundle(path)
        self.assertEqual(records, original)
        self.assertEqual(
            records['raw_spectral_evidence']['spectra_by_pair'],
            restored['raw_spectral_evidence']['spectra_by_pair'],
        )

    def test_renderer_writes_a_new_complete_review_suite(self):
        with tempfile.TemporaryDirectory() as directory:
            input_path = write_stability_plot_review_bundle(
                _records(), os.path.join(directory, 'input.json')
            )
            output_dir = os.path.join(directory, 'review')
            os.makedirs(output_dir)
            paths = render_stability_plot_review_bundle(input_path, output_dir)
            self.assertTrue(paths)
            self.assertTrue(all(os.path.isfile(path) for path in paths))


if __name__ == '__main__':
    unittest.main()
