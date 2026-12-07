'''Hardware-free evidence and QC binding tests for response v2.'''

import copy
import unittest

from auto_stability_response_v2 import StabilityResponseValidationError
from auto_stability_response_v2_evidence import build_v2_evidence
from auto_stability_response_v2_model import build_shadow_records, StabilityV2ShadowModel


RESPONSE = {'decision_horizon_s': 300, 'post_peak_horizon_s': 100,
            'endpoint_tolerance_s': 5, 'min_peak_absorbance': .1,
            'max_peak_absorbance': 1, 'minimum_detectable_decline': .01}
QC = {'auto_stability_spectral_qc_mode': 'monitor_only',
      'auto_stability_min_peak_absorbance': .1, 'auto_stability_max_peak_absorbance': 1,
      'auto_stability_admissible_peak_min_nm': 400,
      'auto_stability_admissible_peak_max_nm': 700,
      'auto_stability_min_peak_prominence': .1}


def fixture():
    evidence_rows, trajectory_rows, spectra = [], [], {}
    for well in ('A1', 'A2'):
        for scan, start, end, peak in (('1', '00:00:00', '00:00:05', .8),
                                       ('2', '00:01:40', '00:01:45', .6)):
            row = {'wellname': well, 'condition_id': 'run|0|0', 'raw_scan_id': scan,
                   'trigger_completed_at_utc': '2026-01-01T00:00:00+00:00',
                   'scan_started_at_utc': '2026-01-01T{}+00:00'.format(start),
                   'scan_completed_at_utc': '2026-01-01T{}+00:00'.format(end),
                   'metric_eligible_interval': True, 'reference_wavelength_nm': 500,
                   'lambda_max_nm': 500,
                   'stability_evidence_source': 'raw_reader', 'debug_only': False}
            evidence_rows.append(dict(row))
            trajectory_rows.append(dict(row))
            spectra[(scan, well)] = [(400, .1), (500, peak), (600, .1)]
    return {'trajectory_rows': trajectory_rows,
            'raw_spectral_evidence': {'evidence_source': 'raw_reader',
                                      'evidence_rows': evidence_rows,
                                      'spectra_by_pair': spectra}}


def build(records):
    return build_v2_evidence(records, {'run|0|0': ['A1', 'A2']}, RESPONSE, QC, .2)


class ResponseEvidenceTests(unittest.TestCase):
    def test_raw_reader_evidence_links_qc_and_condition_without_mutation(self):
        records = fixture()
        original = copy.deepcopy(records)
        result = build(records)
        self.assertEqual(records, original)
        self.assertEqual('eligible', result['condition_summaries']['run|0|0']['status'])
        self.assertTrue(result['policy_id'].startswith('sha256:'))
        self.assertEqual(result['policy_id'], result['condition_summaries']['run|0|0']['policy_id'])
        self.assertEqual('1', result['spectral_qc_by_well']['A1']['spectral_qc_snapshot_raw_scan_id'])
        self.assertEqual('2', result['well_responses']['A1']['endpoint_scan_id'])

    def test_missing_reference_is_incomplete_not_replaced(self):
        records = fixture()
        records['raw_spectral_evidence']['spectra_by_pair'][('2', 'A1')] = [(400, .1), (600, .1)]
        result = build(records)
        self.assertEqual('missing_or_ambiguous_raw_reference_point', result['missing_wells']['A1'])
        self.assertEqual('incomplete', result['condition_summaries']['run|0|0']['status'])

    def test_synthetic_or_mismatched_evidence_fails_closed(self):
        for mutate in (
            lambda records: records['raw_spectral_evidence'].update(evidence_source='synthetic'),
            lambda records: records['raw_spectral_evidence']['evidence_rows'][0].update(debug_only=True),
            lambda records: records['trajectory_rows'][0].update(debug_only=True),
            lambda records: records['trajectory_rows'][0].update(stability_evidence_source='synthetic'),
            lambda records: records['trajectory_rows'][0].update(lambda_max_nm=510),
            lambda records: records['raw_spectral_evidence']['evidence_rows'][0].update(condition_id='wrong'),
            lambda records: records['raw_spectral_evidence']['evidence_rows'][0].update(scan_completed_at_utc='2026-01-01T00:00:06+00:00'),
        ):
            records = fixture()
            mutate(records)
            with self.assertRaises(StabilityResponseValidationError):
                build(records)

    def test_interval_crossing_decision_boundary_cannot_supply_endpoint(self):
        records = fixture()
        settings = dict(RESPONSE, decision_horizon_s=103)
        result = build_v2_evidence(records, {'run|0|0': ['A1', 'A2']}, settings, QC, .2)
        self.assertEqual('insufficient_observations', result['well_responses']['A1']['status'])
        self.assertEqual('incomplete', result['condition_summaries']['run|0|0']['status'])

    def test_mismatched_qc_and_response_bounds_fail_closed(self):
        with self.assertRaises(StabilityResponseValidationError):
            build_v2_evidence(fixture(), {'run|0|0': ['A1', 'A2']}, RESPONSE,
                              dict(QC, auto_stability_min_peak_absorbance=.2), .2)
        with self.assertRaises(StabilityResponseValidationError):
            build_v2_evidence(fixture(), {'run|0|0': ['A1', 'A2']}, RESPONSE,
                              dict(QC, auto_stability_min_peak_prominence=0), .2)

    def test_policy_fingerprint_changes_with_scientific_settings(self):
        first = build(fixture())['policy_id']
        second = build_v2_evidence(fixture(), {'run|0|0': ['A1', 'A2']},
                                   dict(RESPONSE, endpoint_tolerance_s=6), QC, .2)['policy_id']
        self.assertNotEqual(first, second)

    def test_raw_evidence_through_actual_shadow_gp_without_live_imports(self):
        records = fixture()
        duplicate = fixture()
        for group in (duplicate['trajectory_rows'],
                      duplicate['raw_spectral_evidence']['evidence_rows']):
            for row in group:
                row['wellname'] = {'A1': 'B1', 'A2': 'B2'}[row['wellname']]
                row['condition_id'] = 'run|1|1'
        duplicate_points = {}
        for (scan, well), points in duplicate['raw_spectral_evidence']['spectra_by_pair'].items():
            duplicate_points[(scan, {'A1': 'B1', 'A2': 'B2'}[well])] = [
                (x, value * .8) for x, value in points
            ]
        records['trajectory_rows'].extend(duplicate['trajectory_rows'])
        records['raw_spectral_evidence']['evidence_rows'].extend(
            duplicate['raw_spectral_evidence']['evidence_rows'])
        records['raw_spectral_evidence']['spectra_by_pair'].update(duplicate_points)
        evidence = build_v2_evidence(records, {'run|0|0': ['A1', 'A2'],
                                              'run|1|1': ['B1', 'B2']}, RESPONSE, QC, .2)
        records = build_shadow_records(evidence, {'run|0|0': [.2, .3],
                                                  'run|1|1': [.7, .6]})
        shadow = StabilityV2ShadowModel(['silver', 'bromide'], evidence['policy_id'])
        result = shadow.refresh(records)
        self.assertTrue(result['fitted'])
        self.assertEqual(2, result['accepted_condition_count'])
        mean, sd = shadow.predict([[.4, .5]])
        self.assertGreaterEqual(float(sd[0]), 0)


if __name__ == '__main__':
    unittest.main()
