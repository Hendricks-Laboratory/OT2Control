'''Hardware-free coverage of frozen v2 evidence and cumulative history.'''

import copy
import ast
import csv
import json
import os
from pathlib import Path
import tempfile
import unittest
from tempfile import NamedTemporaryFile

from auto_stability_response_v2 import StabilityResponseValidationError
from auto_stability_shadow_v2_runtime import (
    build_shadow_batch_snapshots, merge_shadow_snapshots, shadow_training_records,
)
from test_auto_stability_response_v2_evidence import fixture, RESPONSE, QC


def make_records():
    records = fixture()
    for key in ('trajectory_rows',):
        new = [dict(row, wellname='A3') for row in records[key] if row['wellname'] == 'A2']
        records[key].extend(new)
    raw = records['raw_spectral_evidence']
    raw['evidence_rows'].extend(
        [dict(row, wellname='A3') for row in raw['evidence_rows'] if row['wellname'] == 'A2'])
    for scan in ('1', '2'):
        raw['spectra_by_pair'][(scan, 'A3')] = copy.deepcopy(raw['spectra_by_pair'][(scan, 'A2')])
    return records


def build(records):
    rows = [{'origin_run_directory': 'run', 'batch_number': 0, 'reaction_number': 0,
             'executed_in_current_run': True, 'replicate_sample_names': '["A1", "A2", "A3"]',
             'silver_concentration': .1, 'bromide_concentration': .005}]
    return build_shadow_batch_snapshots(records, rows, 0, ['silver', 'bromide'],
                                        [0, 0], [.2, .01], RESPONSE, QC, .2, 3)


class ShadowRuntimeTests(unittest.TestCase):
    def test_active_v2_requires_consistent_physical_identity_and_scan_mapping(self):
        records = make_records()
        wells = ['A1', 'A2', 'A3']
        records['lifecycle_rows'] = [
            {'event_type': 'stage13_physical_identity_registered', 'wellname': well,
             'reader_location': well, 'plate_generation': '0', 'batch_number': '0'} for well in wells]
        for row in records['raw_spectral_evidence']['evidence_rows']:
            row['reader_location'] = row['wellname']
            row['batch_number'] = 0
        condition = {'origin_run_directory': 'run', 'batch_number': 0, 'reaction_number': 0,
                     'replicate_sample_names': '["A1", "A2", "A3"]',
                     'replicate_well_locations': '["A01", "A2", "A3"]',
                     'replicate_plate_generations': '[0, 0, 0]',
                     'silver_concentration': .1, 'bromide_concentration': .005}
        def build_physical(value, row=condition):
            return build_shadow_batch_snapshots(value, [row], 0, ['silver', 'bromide'],
                [0, 0], [.2, .01], RESPONSE, QC, .2, 3, require_physical_identity=True)
        self.assertEqual('eligible', build_physical(records)['run|0|0']['condition_summary']['status'])
        bad = copy.deepcopy(records)
        bad['raw_spectral_evidence']['evidence_rows'][0]['reader_location'] = 'H12'
        with self.assertRaisesRegex(StabilityResponseValidationError, 'scan location'):
            build_physical(bad)
        bad = copy.deepcopy(records)
        bad['lifecycle_rows'][0]['plate_generation'] = '1'
        with self.assertRaisesRegex(StabilityResponseValidationError, 'physical well identity'):
            build_physical(bad)
        bad = copy.deepcopy(records)
        bad['lifecycle_rows'] = []
        with self.assertRaisesRegex(StabilityResponseValidationError, 'Missing registered'):
            build_physical(bad)
        bad = copy.deepcopy(records)
        bad['raw_spectral_evidence']['evidence_rows'][0]['batch_number'] = 1
        with self.assertRaisesRegex(StabilityResponseValidationError, 'scan batch'):
            build_physical(bad)
        missing = dict(condition, replicate_well_locations='[]')
        with self.assertRaisesRegex(StabilityResponseValidationError, 'Complete replicate'):
            build_physical(records, missing)
        duplicate = dict(condition, replicate_well_locations='["A1", "A1", "A3"]')
        with self.assertRaisesRegex(StabilityResponseValidationError, 'share a physical'):
            build_physical(records, duplicate)
        split = dict(condition, replicate_plate_generations='[0,1,0]')
        with self.assertRaisesRegex(StabilityResponseValidationError, 'cannot span'):
            build_physical(records, split)

    def test_freezes_condition_and_preserves_source(self):
        records = make_records()
        original = copy.deepcopy(records)
        snapshots = build(records)
        self.assertEqual(records, original)
        self.assertEqual([.5, .5], snapshots['run|0|0']['normalized_recipe'])
        self.assertEqual('eligible', snapshots['run|0|0']['condition_summary']['status'])
        training, policy = shadow_training_records(snapshots)
        self.assertEqual('run|0|0', training[0]['condition_id'])
        self.assertEqual(policy, snapshots['run|0|0']['policy_id'])

    def test_later_observations_cannot_change_frozen_evidence(self):
        records = make_records()
        frozen = build(records)
        raw = records['raw_spectral_evidence']
        for key, target in (('trajectory_rows', records['trajectory_rows']),
                            ('evidence_rows', raw['evidence_rows'])):
            originals = list(target)
            for row in originals:
                if row['raw_scan_id'] == '1':
                    target.append(dict(row, raw_scan_id='3',
                                       scan_started_at_utc='2026-01-01T00:06:00+00:00',
                                       scan_completed_at_utc='2026-01-01T00:06:05+00:00'))
        for well in ('A1', 'A2', 'A3'):
            raw['spectra_by_pair'][('3', well)] = [(400, .1), (500, .2), (600, .1)]
        self.assertEqual(frozen, build(records))
        self.assertEqual(frozen, merge_shadow_snapshots(frozen, build(records)))

    def test_changed_snapshot_or_policy_cannot_enter_history(self):
        frozen = build(make_records())
        changed = copy.deepcopy(frozen)
        changed['run|0|0']['normalized_recipe'][0] = .6
        with self.assertRaises(StabilityResponseValidationError):
            merge_shadow_snapshots(frozen, changed)
        other = copy.deepcopy(frozen['run|0|0'])
        other.update(condition_id='run|1|1', policy_id='different')
        with self.assertRaises(StabilityResponseValidationError):
            merge_shadow_snapshots(frozen, {'run|1|1': other})

    def test_missing_spectrum_is_not_invented(self):
        records = make_records()
        records['raw_spectral_evidence']['spectra_by_pair'][('2', 'A3')] = []
        snapshot = build(records)['run|0|0']
        self.assertEqual('incomplete', snapshot['condition_summary']['status'])
        self.assertIn('A3', snapshot['missing_wells'])

    def test_controller_reporting_methods_are_shadow_only_and_record_failures(self):
        source = Path(__file__).resolve().parents[1] / 'controller.py'
        tree = ast.parse(source.read_text(encoding='utf-8'))
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                   and node.name == 'AutoContr')
        names = {'_refresh_auto_stability_shadow_v2', '_write_auto_stability_shadow_v2_exports',
                 '_write_auto_stability_reporting_csv'}
        methods = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in names]
        self.assertEqual(names, {node.name for node in methods})
        module = ast.Module(body=[ast.ClassDef(name='Fake', bases=[], keywords=[], body=methods,
                                                decorator_list=[])], type_ignores=[])
        ast.fix_missing_locations(module)
        namespace = {'os': os, 'json': json, 'csv': csv, 'NamedTemporaryFile': NamedTemporaryFile}
        exec(compile(module, str(source), 'exec'), namespace)
        instance = namespace['Fake']()
        instance._serialize_auto_audit_value = json.dumps
        instance.robo_params = dict(QC, auto_stability_decision_horizon_s=300,
                                    auto_stability_shadow_v2_post_peak_horizon_s=100,
                                    auto_stability_shadow_v2_endpoint_tolerance_s=5,
                                    auto_stability_shadow_v2_min_detectable_decline=.01,
                                    auto_stability_replicate_log10_loss_rate_sd_max=.2)
        instance.auto_model_performance_rows = [
            {'origin_run_directory': 'run', 'batch_number': 0, 'reaction_number': 0,
             'replicate_sample_names': '["A1", "A2", "A3"]',
             'replicate_well_locations': '["A1", "A2", "A3"]',
             'replicate_plate_generations': '[0,0,0]',
             'silver_concentration': .1, 'bromide_concentration': .005}]
        instance.variable_reagents = ['silver', 'bromide']
        instance.min_conc, instance.max_conc, instance.num_duplicates = [0, 0], [.2, .01], 3
        instance.auto_stability_shadow_v2_snapshots = {}
        instance.auto_stability_shadow_v2_model = None
        instance.auto_stability_shadow_v2_summary = None
        instance.auto_stability_shadow_v2_failed = False
        instance.legacy_model = object()
        with tempfile.TemporaryDirectory() as directory:
            instance.out_path = directory
            legacy = instance.legacy_model
            complete = make_records()
            complete['lifecycle_rows'] = [
                {'event_type': 'stage13_physical_identity_registered', 'wellname': well,
                 'reader_location': well, 'plate_generation': '0', 'batch_number': '0'} for well in ('A1','A2','A3')]
            for row in complete['raw_spectral_evidence']['evidence_rows']:
                row['reader_location'] = row['wellname']
                row['batch_number'] = 0
            instance._refresh_auto_stability_shadow_v2(0, complete)
            self.assertFalse(instance.auto_stability_shadow_v2_failed)
            self.assertIs(instance.legacy_model, legacy)
            root = Path(directory) / 'pr_data' / 'stability'
            self.assertTrue((root / 'stability_shadow_v2_snapshots.json').exists())
            self.assertTrue((root / 'stability_shadow_v2_model_status.csv').exists())
            bad = copy.deepcopy(complete)
            bad['raw_spectral_evidence']['evidence_source'] = 'synthetic'
            instance._refresh_auto_stability_shadow_v2(0, bad)
            self.assertTrue(instance.auto_stability_shadow_v2_failed)
            self.assertIs(instance.legacy_model, legacy)
            with (root / 'stability_shadow_v2_model_status.csv').open() as handle:
                self.assertEqual('shadow_failed', next(csv.DictReader(handle))['status'])
            # The live-v2 controller must enforce the physical evidence guard,
            # not merely expose it as an unused pure helper.
            instance.robo_params['auto_stability_response_mode'] = 'normalized_v2'
            instance.auto_stability_shadow_v2_snapshots = {}
            instance.auto_stability_shadow_v2_model = None
            instance.auto_stability_shadow_v2_failed = False
            instance.auto_model_performance_rows[0].update(
                replicate_well_locations='["A1", "A2", "A3"]',
                replicate_plate_generations='[0,0,0]')
            active = make_records()
            active['lifecycle_rows'] = [
                {'event_type': 'stage13_physical_identity_registered', 'wellname': well,
                 'reader_location': well, 'plate_generation': '0', 'batch_number': '0'} for well in ('A1','A2','A3')]
            for row in active['raw_spectral_evidence']['evidence_rows']:
                row['reader_location'] = row['wellname']
                row['batch_number'] = 0
            instance._refresh_auto_stability_shadow_v2(0, active)
            self.assertFalse(instance.auto_stability_shadow_v2_failed)
            self.assertEqual('live_v2', instance.auto_stability_shadow_v2_summary['selection_role'])
            active['raw_spectral_evidence']['evidence_rows'][0]['reader_location'] = 'H12'
            instance._refresh_auto_stability_shadow_v2(0, active)
            self.assertTrue(instance.auto_stability_shadow_v2_failed)
            self.assertEqual('shadow_failed', instance.auto_stability_shadow_v2_summary['status'])


if __name__ == '__main__':
    unittest.main()
