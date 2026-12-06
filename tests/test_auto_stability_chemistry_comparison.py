'''Hardware-free tests for the isolated chemistry comparison.'''
import csv
import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault('MPLBACKEND', 'Agg')

from auto_stability_chemistry_comparison import (
    compare_chemistry, load_chemistry_trajectories, write_comparison,
)


def _fixture(path):
    path.write_text(
        'wellname,condition_id,raw_scan_id,debug_only,stability_evidence_source,'
        'metric_eligible_interval,reference_absorbance,elapsed_s_from_trigger_to_scan_start,'
        'trigger_completed_at_utc,scan_completed_at_utc\n'
        'A1,C1,1,False,raw_reader,True,0.8,10,2026-01-01T00:00:00+00:00,2026-01-01T00:00:20+00:00\n'
        'A1,C1,2,False,raw_reader,True,0.6,110,2026-01-01T00:00:00+00:00,2026-01-01T00:02:00+00:00\n'
        'A1,C1,3,False,raw_reader,True,0.4,190,2026-01-01T00:00:00+00:00,2026-01-01T00:03:30+00:00\n'
        'A2,C1,1,False,raw_reader,True,0.8,10,2026-01-01T00:00:00+00:00,2026-01-01T00:00:20+00:00\n',
        encoding='utf-8')


class ChemistryComparisonTests(unittest.TestCase):
    def test_excludes_interval_crossing_decision_horizon(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'input.csv'
            _fixture(path)
            records = load_chemistry_trajectories(path, 200)
        self.assertEqual(2, len(records[0]['observations']))
        self.assertEqual(1, records[0]['excluded_scan_count'])

    def test_incomplete_replicates_never_rank(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'input.csv'
            _fixture(path)
            records = load_chemistry_trajectories(path, 200)
            rows, summaries = compare_chemistry(records, .1, 100, 5, 200)
        self.assertEqual(10, len(rows))
        self.assertTrue(all(row['rank'] is None for row in summaries))
        self.assertTrue(all(row['status'] == 'incomplete_not_ranked' for row in summaries))
        self.assertTrue(all(row['spectral_qc_status'] == 'not_evaluated' for row in rows))

    def test_missing_endpoint_and_no_decline_are_not_zero(self):
        records = [{'wellname': 'A1', 'condition_id': 'C1', 'excluded_scan_count': 0,
                    'observations': [{'timestamp_s': 10, 'reference_absorbance': .8},
                                     {'timestamp_s': 110, 'reference_absorbance': .7}]}]
        rows, _ = compare_chemistry(records, .1, 300, 10, 500)
        selected = {row['metric']: row for row in rows}
        self.assertIsNone(selected['normalized_retention']['value'])
        self.assertEqual('assessment_window_unobserved', selected['normalized_retention']['status'])

    def test_deterministic_outputs_and_nonoverwriting(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / 'input.csv'
            _fixture(source)
            first, second = root / 'first', root / 'second'
            write_comparison(source, first, 200, .1, 100, 5)
            write_comparison(source, second, 200, .1, 100, 5)
            for name in ('well_metric_comparison.csv', 'condition_metric_summary.csv',
                         'study_metadata.json', 'study_report.md'):
                self.assertEqual((first / name).read_bytes(), (second / name).read_bytes())
            self.assertTrue((first / 'condition_metric_comparison.png').exists())
            with self.assertRaises(FileExistsError):
                write_comparison(source, first, 200, .1, 100, 5)


if __name__ == '__main__':
    unittest.main()
