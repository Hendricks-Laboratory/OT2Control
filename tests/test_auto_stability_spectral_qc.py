'''Hardware-free Stage-14I spectral-admissibility tests.'''

import csv
import os
import tempfile
import unittest

os.environ.setdefault('MPLBACKEND', 'Agg')

from auto_stability_spectral_animation import (
    write_stability_spectral_animation_suite,
)
from auto_stability_spectral_qc import (
    SPECTRAL_QC_STATUS_LOW_PEAK_PROMINENCE,
    SPECTRAL_QC_STATUS_NO_DECISION_ELIGIBLE_SPECTRUM,
    SPECTRAL_QC_STATUS_PASS,
    SPECTRAL_QC_STATUS_PEAK_AT_WAVELENGTH_BOUNDARY,
    SPECTRAL_QC_STATUS_PEAK_OUTSIDE_ADMISSIBLE_RANGE,
    SPECTRAL_QC_STATUS_SEPARATED_GLOBAL_MAXIMA,
    build_stability_spectral_admissibility_records,
    evaluate_native_spectral_admissibility,
)
from auto_stability_spectral_qc_plotting import (
    write_stability_spectral_admissibility_plot_suite,
)


def _settings():
    return {
        'auto_stability_spectral_qc_mode': 'monitor_only',
        'auto_stability_admissible_peak_min_nm': 500.0,
        'auto_stability_admissible_peak_max_nm': 700.0,
        'auto_stability_min_peak_absorbance': 0.10,
        'auto_stability_max_peak_absorbance': 1.00,
        'auto_stability_min_peak_prominence': 0.15,
    }


def _evidence():
    return {
        'evidence_rows': [
            {
                'raw_scan_id': '001', 'wellname': 'A1',
                'condition_id': 'condition_1', 'batch_number': 0,
                'reader_location': 'A01',
                'elapsed_s_from_trigger_to_scan_start': 30.0,
                'metric_eligible_interval': True,
            },
            {
                'raw_scan_id': '002', 'wellname': 'A1',
                'condition_id': 'condition_1', 'batch_number': 0,
                'reader_location': 'A01',
                'elapsed_s_from_trigger_to_scan_start': 90.0,
                'metric_eligible_interval': True,
            },
            {
                'raw_scan_id': '001', 'wellname': 'A2',
                'condition_id': 'condition_1', 'batch_number': 0,
                'reader_location': 'B01',
                'elapsed_s_from_trigger_to_scan_start': 30.0,
                'metric_eligible_interval': False,
            },
        ],
        'spectra_by_pair': {
            ('001', 'A1'): [
                (450.0, 0.03), (500.0, 0.12), (550.0, 0.42),
                (600.0, 0.42), (650.0, 0.11), (700.0, 0.02),
            ],
            ('002', 'A1'): [
                (450.0, 0.03), (500.0, 0.12), (550.0, 0.38),
                (600.0, 0.38), (650.0, 0.11), (700.0, 0.02),
            ],
        },
    }


class AutoStabilitySpectralQcTests(unittest.TestCase):
    def test_contiguous_plateau_is_admissible_without_resampling(self):
        result = evaluate_native_spectral_admissibility(
            _evidence()['spectra_by_pair'][('001', 'A1')], _settings()
        )
        self.assertEqual(SPECTRAL_QC_STATUS_PASS, result['spectral_qc_status'])
        self.assertTrue(result['spectral_qc_passed'])
        self.assertEqual(2, result['dominant_peak_plateau_point_count'])
        self.assertAlmostEqual(575.0, result['dominant_peak_plateau_center_nm'])

    def test_rejects_uninterpretable_or_insufficient_peak_shapes(self):
        cases = [
            (
                [(450, 0.42), (500, 0.12), (550, 0.42), (600, 0.05)],
                SPECTRAL_QC_STATUS_SEPARATED_GLOBAL_MAXIMA,
            ),
            (
                [(450, 0.42), (500, 0.12), (550, 0.05)],
                SPECTRAL_QC_STATUS_PEAK_AT_WAVELENGTH_BOUNDARY,
            ),
            (
                [(400, 0.01), (450, 0.42), (500, 0.10), (550, 0.01)],
                SPECTRAL_QC_STATUS_PEAK_OUTSIDE_ADMISSIBLE_RANGE,
            ),
            (
                [(450, 0.30), (500, 0.31), (550, 0.32), (600, 0.31),
                 (650, 0.30)],
                SPECTRAL_QC_STATUS_LOW_PEAK_PROMINENCE,
            ),
        ]
        for points, expected_status in cases:
            with self.subTest(expected_status=expected_status):
                self.assertEqual(
                    expected_status,
                    evaluate_native_spectral_admissibility(
                        points, _settings()
                    )['spectral_qc_status']
                )

    def test_selects_earliest_decision_eligible_observation_only(self):
        records = build_stability_spectral_admissibility_records(
            _evidence(), _settings()
        )
        by_well = {row['wellname']: row for row in records['per_well_rows']}
        self.assertEqual('001', by_well['A1']['spectral_qc_snapshot_raw_scan_id'])
        self.assertEqual(
            SPECTRAL_QC_STATUS_PASS, by_well['A1']['spectral_qc_status']
        )
        self.assertEqual(
            SPECTRAL_QC_STATUS_NO_DECISION_ELIGIBLE_SPECTRUM,
            by_well['A2']['spectral_qc_status']
        )
        self.assertEqual(1, len(records['condition_rows']))
        self.assertEqual(1, records['condition_rows'][0]['pass_count'])
        self.assertEqual(1, records['condition_rows'][0]['not_evaluated_count'])
        self.assertEqual(
            'monitor_only_not_gated',
            records['condition_rows'][0]['condition_qc_status']
        )

    def test_plot_and_animation_manifest_remain_reporting_only(self):
        records = {
            'raw_spectral_evidence': _evidence(),
            'spectral_admissibility': (
                build_stability_spectral_admissibility_records(
                    _evidence(), _settings()
                )
            ),
        }
        with tempfile.TemporaryDirectory() as directory:
            plot_paths = write_stability_spectral_admissibility_plot_suite(
                records, directory
            )
            self.assertEqual(1, len(plot_paths))
            self.assertTrue(os.path.isfile(plot_paths[0]))
            animation_paths = write_stability_spectral_animation_suite(
                records, directory
            )
            manifest_path = [
                path for path in animation_paths if path.endswith('.csv')
            ][0]
            with open(manifest_path, newline='', encoding='utf-8') as handle:
                rows = list(csv.DictReader(handle))
        snapshot_rows = [
            row for row in rows if row['is_spectral_qc_snapshot'] == 'True'
        ]
        self.assertEqual(1, len(snapshot_rows))
        self.assertEqual('001', snapshot_rows[0]['raw_scan_id'])
        self.assertEqual(SPECTRAL_QC_STATUS_PASS,
                         snapshot_rows[0]['spectral_qc_status'])


if __name__ == '__main__':
    unittest.main()
