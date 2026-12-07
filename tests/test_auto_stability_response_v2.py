'''Isolated candidate-response tests; no laboratory components are imported.'''
import math
import unittest

from auto_stability_response_v2 import (
    RESPONSE_VERSION, StabilityResponseValidationError,
    calculate_well_response, summarize_condition,
)


def row(scan, start, end, value, wavelength=430):
    return {'raw_scan_id': scan, 'scan_start_s': start, 'scan_end_s': end,
            'absorbance': value, 'reference_wavelength_nm': wavelength}


def calculate(rows, **kwargs):
    settings = {'decision_horizon_s': 300, 'post_peak_horizon_s': 100,
                'endpoint_tolerance_s': 10, 'min_peak_absorbance': .1,
                'max_peak_absorbance': 1.0, 'minimum_detectable_decline': .01}
    settings.update(kwargs)
    return calculate_well_response(rows, **settings)


def qc(well):
    return {'wellname': well, 'spectral_qc_status': 'pass',
            'spectral_qc_snapshot_raw_scan_id': '1'}


class CandidateResponseTests(unittest.TestCase):
    def test_actual_interval_normalized_rate_and_tie_breaking(self):
        result = calculate([row('3', 205, 210, .4), row('1', 0, 5, .8),
                            row('2', 105, 110, .6)])
        self.assertEqual('eligible', result['status'])
        self.assertEqual('2', result['endpoint_scan_id'])
        self.assertAlmostEqual(-math.log(.75) / 105, result['log_loss_rate_per_s'])
        self.assertEqual(RESPONSE_VERSION, result['response_version'])
        self.assertEqual('eligible', result['legacy_tail_minimum_v1_status'])
        self.assertAlmostEqual(.4 / 205,
                               result['legacy_tail_minimum_v1_loss_rate_absorbance_per_s'])

    def test_end_interval_crossing_window_cannot_be_used(self):
        result = calculate([row('1', 0, 5, .8), row('2', 99, 105, .5)],
                           decision_horizon_s=100)
        self.assertEqual('insufficient_observations', result['status'])
        self.assertEqual(1, result['excluded_interval_count'])
        self.assertIsNone(result['log_loss_rate_per_s'])

    def test_no_decline_is_censored_not_zero(self):
        result = calculate([row('1', 0, 5, .8), row('2', 100, 105, .795)])
        self.assertEqual('decline_below_detection_limit', result['status'])
        self.assertIsNone(result['log_loss_rate_per_s'])

    def test_no_endpoint_or_late_peak_produce_no_score(self):
        missing = calculate([row('1', 0, 5, .8), row('2', 40, 45, .7)])
        self.assertEqual('endpoint_unobserved', missing['status'])
        late = calculate([row('1', 0, 5, .7), row('2', 100, 105, .8)])
        self.assertEqual('peak_at_last_observation', late['status'])
        self.assertIsNone(late['log_loss_rate_per_s'])

    def test_rejects_wrong_wavelength_duplicates_and_invalid_configuration(self):
        for rows in ([row('1', 0, 5, .8), row('2', 100, 105, .7, 431)],
                     [row('1', 0, 5, .8), row('1', 100, 105, .7)],
                     [row('1', 0, 5, .8), row('2', 0, 5, .7)]):
            with self.assertRaises(StabilityResponseValidationError):
                calculate(rows)
        with self.assertRaises(StabilityResponseValidationError):
            calculate([], minimum_detectable_decline=0)

    def test_spectral_bounds_and_nonpositive_endpoint(self):
        self.assertEqual('peak_outside_absorbance_bounds',
                         calculate([row('1', 0, 5, 1.2), row('2', 100, 105, .7)])['status'])
        self.assertEqual('nonpositive_endpoint',
                         calculate([row('1', 0, 5, .8), row('2', 100, 105, -.1)])['status'])

    def test_condition_requires_all_wells_and_variability_limit(self):
        good = calculate([row('1', 0, 5, .8), row('2', 100, 105, .7)])
        censored = calculate([row('1', 0, 5, .8), row('2', 100, 105, .795)])
        self.assertEqual('incomplete', summarize_condition({'A1': good, 'A2': censored},
                                                           ['A1', 'A2'], .2,
                                                           {'A1': qc('A1'), 'A2': qc('A2')})['status'])
        summary = summarize_condition({'A1': good, 'A2': good}, ['A1', 'A2'], .2,
                                      {'A1': qc('A1'), 'A2': qc('A2')})
        self.assertEqual('eligible', summary['status'])
        self.assertAlmostEqual(good['log_loss_rate_per_s'], summary['mean_log_loss_rate_per_s'])
        other = dict(good, log_loss_rate_per_s=good['log_loss_rate_per_s'] * 100)
        self.assertEqual('replicate_variability_exceeded',
                         summarize_condition({'A1': good, 'A2': other}, ['A1', 'A2'], .2,
                                             {'A1': qc('A1'), 'A2': qc('A2')})['status'])
        self.assertEqual('incomplete', summarize_condition({'A1': good, 'A2': good},
                         ['A1', 'A2'], .2, {'A1': qc('A1')})['status'])
        with self.assertRaises(StabilityResponseValidationError):
            summarize_condition({'A1': good, 'A2': dict(good, post_peak_horizon_s=120)},
                                ['A1', 'A2'], .2, {'A1': qc('A1'), 'A2': qc('A2')})
        with self.assertRaises(StabilityResponseValidationError):
            summarize_condition({'A1': good, 'A2': good}, ['A1', 'A2'], .2,
                                {'A1': qc('A2'), 'A2': qc('A2')})
        with self.assertRaises(StabilityResponseValidationError):
            summarize_condition({'A1': good, 'A2': good}, ['A1', 'A2'], .2,
                                {'A1': dict(qc('A1'), spectral_qc_snapshot_raw_scan_id='absent'),
                                 'A2': qc('A2')})

    def test_response_versions_and_condition_identity_are_fail_closed(self):
        good = calculate([row('1', 0, 5, .8), row('2', 100, 105, .7)])
        with self.assertRaises(StabilityResponseValidationError):
            summarize_condition({'A1': dict(good, response_version='legacy')}, ['A1'], .2, {'A1': qc('A1')})
        with self.assertRaises(StabilityResponseValidationError):
            summarize_condition({'A2': good}, ['A1'], .2, {'A1': qc('A1')})


if __name__ == '__main__':
    unittest.main()
