'''Offline peak-reselection diagnostic tests; no hardware imports or actions.'''
import ast
import unittest
from pathlib import Path
import numpy as np

from auto_stability_peak_uncertainty_study import covariance, estimate, line_fit, run_simulations, write_package


class PeakUncertaintyStudyTests(unittest.TestCase):
    def test_known_linear_slope_and_covariance(self):
        times = np.array([0., 100., 200., 300.])
        fit = line_fit(times, .5 - .0001*times, covariance(4, .003, .4))
        self.assertAlmostEqual(.0001, fit['loss_rate'], places=10)
        self.assertGreater(fit['standard_error'], 0)
        with self.assertRaises(ValueError): covariance(4, .003, 1.)

    def test_late_peak_is_unavailable_not_zero(self):
        result = estimate([0,100,200,300], [.1,.2,.3,.4], .003, .2, 30)
        self.assertEqual('insufficient_post_peak_observations', result['status'])
        self.assertIsNone(result['loss_rate'])
        self.assertIsNone(result['bootstrap_low'])
        self.assertLess(result['full_line_loss_rate'], 0.)
        self.assertIsNotNone(result['full_line_low'])

    def test_seeded_bootstrap_is_reproducible(self):
        args = ([0,100,200,300,400,500], [.6,.59,.58,.57,.56,.55], .003, .3)
        self.assertEqual(estimate(*args, bootstrap=40, seed=21),
                         estimate(*args, bootstrap=40, seed=21))
        with self.assertRaises(ValueError): estimate([0,100,100], [.4,.3,.2], .003, .3, 30)

    def test_synthetic_cells_deterministic_and_labeled(self):
        timing = [[(0,5),(100,105),(200,205),(300,305),(400,405)]]
        first = run_simulations(timing, trials=1, bootstrap=20, seed=2)
        self.assertEqual(first, run_simulations(timing, trials=1, bootstrap=20, seed=2))
        self.assertTrue(all(row['source']=='synthetic' for row in first))
        self.assertIn('late_peak', {row['kind'] for row in first})
        self.assertTrue(all(row['status']=='insufficient_observations'
                            for row in first if row['kind']=='missing_endpoint'))

    def test_not_wired_into_production(self):
        root = Path(__file__).resolve().parents[1]
        for name in ('controller.py','optimizers.py','auto_stability_response_v2.py'):
            tree = ast.parse((root/name).read_text())
            imports = [n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))]
            self.assertNotIn('auto_stability_peak_uncertainty_study',
                             ast.dump(ast.Module(body=imports, type_ignores=[])))

    def test_refuses_output_inside_saved_input_directory(self):
        with self.assertRaisesRegex(ValueError, 'separate'):
            write_package('/private/tmp/saved/study', '/private/tmp/saved/timing.csv',
                          '/private/tmp/other/chemistry.csv')


if __name__ == '__main__': unittest.main()
