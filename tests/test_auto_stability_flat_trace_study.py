'''Offline-only scientific and evidence-boundary checks for Stage 14J6.'''
import ast
import csv
import math
import random
import tempfile
import unittest
from pathlib import Path

from scipy.stats import norm
from auto_stability_flat_trace_study import (
    DEFAULT_SETTINGS, censored_normal_diagnostic, chemistry_review, experiment,
    fixed_pair, normalized_schedule, ranking_summary, read_saved, simulate, summarize, write_package,
)
from auto_stability_response_v2 import calculate_well_response


class FlatStudyTests(unittest.TestCase):
    def test_flat_noise_free_and_signed_growth(self):
        schedule = [(0., 5.), (120., 125.), (240., 245.)]
        flat, truth = simulate(schedule, 'flat', .5, 0., 0., 0., random.Random(4))
        self.assertEqual([.5, .5, .5], truth)
        self.assertEqual(0., fixed_pair(flat))
        self.assertEqual('decline_below_detection_limit',
                         calculate_well_response(flat, **DEFAULT_SETTINGS)['status'])
        growth, _ = simulate(schedule, 'growing', .5, 0., 0., 0., random.Random(4))
        self.assertLess(fixed_pair(growth), 0.)

    def test_missing_endpoint_not_zero_or_censored(self):
        rows, _ = simulate([(0., 5.)], 'flat', .5, 0., 0., 0., random.Random(1))
        self.assertIsNone(fixed_pair(rows))
        self.assertEqual('insufficient_observations', calculate_well_response(rows, **DEFAULT_SETTINGS)['status'])

    def test_all_censored_has_one_sided_bound_not_fabricated_mle(self):
        result = censored_normal_diagnostic([-.01, .001, .002], .005, .01)
        self.assertEqual('all_censored_no_finite_mle', result['status'])
        self.assertIsNone(result['estimate'])
        self.assertAlmostEqual(.01 - .005 * norm.ppf(.05 ** (1./3)), result['upper_95'])
        mixed = censored_normal_diagnostic([-.01, .02, .015], .005, .01)
        self.assertEqual('mixed_or_observed_mle', mixed['status'])
        self.assertTrue(math.isfinite(mixed['estimate']))

    def test_reproducible_scenarios_and_rank_availability(self):
        schedule = [[(0., 5.), (110., 115.), (220., 225.), (330., 335.)]]
        first = experiment(schedule, repetitions=1, seed=7)
        self.assertEqual(first, experiment(schedule, repetitions=1, seed=7))
        wells, conditions = first
        self.assertTrue(all(row['source'] == 'synthetic' for row in wells))
        missing = [r for r in conditions if r['kind'] == 'missing_endpoint']
        self.assertTrue(all(r['censor_fixed_pair_status'] == 'missing_endpoint' for r in missing))
        self.assertTrue(all(r['censor_fixed_pair_upper_95_change'] is None for r in missing))
        self.assertTrue(summarize(wells, conditions))
        self.assertTrue(ranking_summary(conditions))

    def test_saved_source_labels_and_full_interval(self):
        columns = ['condition_id','wellname','raw_scan_id','elapsed_s_from_trigger_to_scan_start',
                   'trigger_completed_at_utc','scan_completed_at_utc','reference_absorbance',
                   'reference_wavelength_nm','stability_evidence_source','debug_only']
        row = dict(condition_id='r|0|0', wellname='A1', raw_scan_id='1',
                   elapsed_s_from_trigger_to_scan_start='4',
                   trigger_completed_at_utc='2026-01-01T00:00:00+00:00',
                   scan_completed_at_utc='2026-01-01T00:00:09+00:00',
                   reference_absorbance='.5', reference_wavelength_nm='500',
                   stability_evidence_source='raw_reader', debug_only='False')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'input.csv'
            with path.open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=columns); writer.writeheader(); writer.writerow(row)
            group = read_saved(path, 'chemistry')
            self.assertEqual([(0., 5.)], normalized_schedule(next(iter(group.values()))))
            self.assertEqual(4, len(chemistry_review(group)))
            row['debug_only'] = 'True'
            with path.open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=columns); writer.writeheader(); writer.writerow(row)
            with self.assertRaises(ValueError): read_saved(path, 'chemistry')
            row['debug_only'] = ''
            with path.open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=columns); writer.writeheader(); writer.writerow(row)
            with self.assertRaises(ValueError): read_saved(path, 'chemistry')
            row['debug_only'] = 'False'; row['reference_absorbance'] = ''
            with path.open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=columns); writer.writeheader(); writer.writerow(row)
            with self.assertRaises(ValueError): read_saved(path, 'chemistry')

    def test_study_not_imported_by_production_modules(self):
        root = Path(__file__).resolve().parents[1]
        for name in ('controller.py', 'optimizers.py', 'auto_stability_response_v2.py',
                     'auto_stability_response_v2_model.py'):
            tree = ast.parse((root/name).read_text())
            imports = [n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))]
            self.assertNotIn('auto_stability_flat_trace_study', ast.dump(ast.Module(body=imports, type_ignores=[])))

    def test_package_tables_are_byte_reproducible_and_no_overwrite(self):
        columns = ['condition_id','wellname','raw_scan_id','elapsed_s_from_trigger_to_scan_start',
                   'trigger_completed_at_utc','scan_completed_at_utc','reference_absorbance',
                   'reference_wavelength_nm','stability_evidence_source','debug_only']
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); timing = root/'timing.csv'; chemistry = root/'chemistry.csv'
            for path, source, debug in ((timing, 'synthetic_companion_evidence', 'True'),
                                        (chemistry, 'raw_reader', 'False')):
                with path.open('w', newline='') as handle:
                    writer = csv.DictWriter(handle, fieldnames=columns); writer.writeheader()
                    for index, minute in enumerate((0, 2, 4)):
                        writer.writerow(dict(condition_id='r|0|0', wellname='A1', raw_scan_id=str(index),
                            elapsed_s_from_trigger_to_scan_start=str(60*minute),
                            trigger_completed_at_utc='2026-01-01T00:00:00+00:00',
                            scan_completed_at_utc='2026-01-01T00:{:02d}:05+00:00'.format(minute),
                            reference_absorbance=str(.5-.01*index), reference_wavelength_nm='500',
                            stability_evidence_source=source, debug_only=debug))
            write_package(root/'one', timing, chemistry, repetitions=1, seed=4)
            write_package(root/'two', timing, chemistry, repetitions=1, seed=4)
            for name in ('synthetic_wells.csv','synthetic_conditions.csv','synthetic_summary.csv',
                         'synthetic_rankings.csv','chemistry_sensitivity.csv'):
                self.assertEqual((root/'one'/name).read_bytes(), (root/'two'/name).read_bytes())
            with self.assertRaises(FileExistsError):
                write_package(root/'one', timing, chemistry, repetitions=1, seed=4)


if __name__ == '__main__': unittest.main()
