'''Hardware-free tests for observed-spectra animation exports.'''

import ast
import csv
import os
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from auto_stability_spectral_animation import (
    _exact_difference_points,
    write_stability_spectral_animation_suite,
)


def _records():
    return {
        'raw_spectral_evidence': {
            'evidence_rows': [
                {
                    'raw_scan_id': '001', 'wellname': 'well_a',
                    'elapsed_s_from_trigger_to_scan_start': 10.0,
                    'metric_eligible_interval': True,
                    'reader_location': 'A1',
                },
                {
                    'raw_scan_id': '002', 'wellname': 'well_a',
                    'elapsed_s_from_trigger_to_scan_start': 30.0,
                    'metric_eligible_interval': False,
                    'reader_location': 'A1',
                },
            ],
            'spectra_by_pair': {
                ('001', 'well_a'): [
                    (500.0, 0.10), (510.0, 0.50), (520.0, 0.10),
                ],
                ('002', 'well_a'): [
                    (500.0, 0.10), (510.0, 0.40), (520.0, 0.10),
                ],
            },
        },
    }


class AutoStabilitySpectralAnimationTests(unittest.TestCase):
    def test_exact_difference_never_interpolates_wavelengths(self):
        points, status = _exact_difference_points(
            [(500.0, 0.10), (510.0, 0.50)],
            [(505.0, 0.20), (510.0, 0.40)],
        )
        self.assertEqual('exact_shared_wavelengths', status)
        self.assertEqual([510.0], [point[0] for point in points])
        self.assertAlmostEqual(-0.10, points[0][1])

    def test_writer_creates_animated_gif_and_auditable_frame_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = write_stability_spectral_animation_suite(
                _records(), directory
            )
            gif_paths = [path for path in paths if path.endswith('.gif')]
            manifest_paths = [path for path in paths if path.endswith('.csv')]
            self.assertEqual(1, len(gif_paths))
            self.assertEqual(1, len(manifest_paths))
            self.assertTrue(os.path.isfile(gif_paths[0]))
            with Image.open(gif_paths[0]) as image:
                self.assertEqual(2, image.n_frames)
            with open(manifest_paths[0], newline='', encoding='utf-8') as handle:
                rows = list(csv.DictReader(handle))
        self.assertEqual(['001', '002'], [row['raw_scan_id'] for row in rows])
        self.assertEqual(['1', '2'], [row['frame_index'] for row in rows])
        self.assertEqual(['3', '3'], [row['difference_point_count'] for row in rows])
        self.assertEqual(['True', 'False'], [
            row['metric_eligible_interval'] for row in rows
        ])

    def test_controller_exports_animations_only_at_final_reporting_boundary(self):
        source = Path(__file__).resolve().parents[1].joinpath(
            'controller.py'
        ).read_text(encoding='utf-8')
        tree = ast.parse(source, filename='controller.py')
        functions = {
            node.name: node for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef)
        }
        reporting_function = functions['_plot_auto_stability_reporting_artifacts']
        call_names = [
            node.func.id for node in ast.walk(reporting_function)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        ]
        self.assertIn('write_stability_spectral_animation_suite', call_names)


if __name__ == '__main__':
    unittest.main()
