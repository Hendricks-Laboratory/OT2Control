'''Synthetic raw evidence through real v2/signal refresh and selector methods.'''
import ast
import copy
import csv
import json
import os
from pathlib import Path
import tempfile
import unittest
from tempfile import NamedTemporaryFile

from auto_stability import AutoStabilityValidationError, canonical_reagent_name
from auto_stability_signal_model import AutoStabilitySignalModel, build_stability_signal_model_training_records
from test_auto_stability_shadow_v2_runtime import make_records
from test_stability_only_selection import _model


def controller_class():
    path = Path(__file__).resolve().parents[1] / 'controller.py'
    tree = ast.parse(path.read_text())
    original = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'AutoContr')
    names = {'_refresh_auto_stability_shadow_v2', '_write_auto_stability_shadow_v2_exports',
             '_write_auto_stability_reporting_csv', '_refresh_auto_stability_signal_model_from_reporting',
             '_get_auto_stability_only_selection_context'}
    methods = [n for n in original.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in methods} == names
    cls = ast.ClassDef(name='OfflineController', bases=[], keywords=[], body=methods, decorator_list=[])
    module = ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[]))
    env = {'os': os, 'csv': csv, 'json': json, 'NamedTemporaryFile': NamedTemporaryFile,
           'STABILITY_MODE_STABILITY_ONLY': 'stability_only',
           'STABILITY_MODEL_STATUS_FIT_FAILED': 'fit_failed',
           'STABILITY_SIGNAL_MODEL_STATUS_FIT_FAILED': 'fit_failed',
           'AutoStabilityValidationError': AutoStabilityValidationError,
           'canonical_reagent_name': canonical_reagent_name,
           'build_stability_signal_model_training_records': build_stability_signal_model_training_records}
    exec(compile(module, str(path), 'exec'), env)
    return env['OfflineController']


def add_condition(records, batch, reaction, wells, initial, endpoint):
    # Clone first three sample rows but use new condition/well/scan identities.
    originals = make_records(); names = dict(zip(('A1','A2','A3'), wells))
    cid = 'run|{}|{}'.format(batch, reaction)
    for field in ('trajectory_rows',):
        for row in originals[field]:
            records[field].append(dict(row, wellname=names[row['wellname']], condition_id=cid,
                                       raw_scan_id='{}-{}'.format(batch, row['raw_scan_id'])))
    raw = records['raw_spectral_evidence']
    for row in originals['raw_spectral_evidence']['evidence_rows']:
        well = names[row['wellname']]
        raw['evidence_rows'].append(dict(row, wellname=well, condition_id=cid,
            reader_location=well, batch_number=batch, raw_scan_id='{}-{}'.format(batch, row['raw_scan_id'])))
    for (scan, well), unused in originals['raw_spectral_evidence']['spectra_by_pair'].items():
        raw['spectra_by_pair'][('{}-{}'.format(batch, scan), names[well])] = [
            (400,.1), (500,initial if scan=='1' else endpoint), (600,.1)]
    for well in wells:
        records['lifecycle_rows'].append({'event_type':'stage13_physical_identity_registered',
                                          'wellname':well, 'reader_location':well, 'plate_generation':'0',
                                          'batch_number':str(batch)})


class MultiBatchEvidenceTests(unittest.TestCase):
    def test_raw_evidence_fits_selects_and_retains_multibatch_history(self):
        records = {'trajectory_rows':[], 'raw_spectral_evidence':{'evidence_source':'raw_reader',
                   'evidence_rows':[], 'spectra_by_pair':{}}, 'lifecycle_rows':[]}
        obj = controller_class()(); obj._serialize_auto_audit_value = json.dumps
        obj.robo_params = {'auto_stability_mode':'stability_only', 'auto_stability_response_mode':'normalized_v2',
            'auto_stability_trigger_reagent':'fixed_trigger', 'auto_terminal_verbosity':'essential',
            'auto_stability_decision_horizon_s':300, 'auto_stability_shadow_v2_post_peak_horizon_s':100,
            'auto_stability_shadow_v2_endpoint_tolerance_s':5, 'auto_stability_shadow_v2_min_detectable_decline':.01,
            'auto_stability_replicate_log10_loss_rate_sd_max':.2, 'auto_stability_spectral_qc_mode':'monitor_only',
            'auto_stability_min_peak_absorbance':.1, 'auto_stability_max_peak_absorbance':1.,
            'auto_stability_admissible_peak_min_nm':400, 'auto_stability_admissible_peak_max_nm':700,
            'auto_stability_min_peak_prominence':.1}
        obj.variable_reagents=['silver']; obj.min_conc=[0]; obj.max_conc=[.2]; obj.num_duplicates=3
        obj.auto_stability_shadow_v2_snapshots={}; obj.auto_stability_shadow_v2_model=None
        obj.auto_stability_shadow_v2_summary=None; obj.auto_stability_shadow_v2_failed=False
        obj.auto_stability_signal_model=AutoStabilitySignalModel(['silver'])
        obj.auto_model_performance_rows=[]; summaries=[]
        obj._get_auto_stability_companion_reporting_records=lambda:{'condition_summaries':summaries}
        obj._write_auto_stability_signal_model_exports=lambda:None
        with tempfile.TemporaryDirectory() as directory:
            obj.out_path=directory
            for batch, batch_conditions in (
                    (0, ((0,.05,.8,.6),(1,.15,.7,.5))),
                    (1, ((2,None,.75,.58),))):
                for reaction, concentration, initial, endpoint in batch_conditions:
                    if concentration is None:
                        # Feed the actual prior selection into the synthetic
                        # second batch instead of inventing a separate recipe.
                        concentration = float(proposed[0][0]) * .2
                    wells=['{}{}'.format('ABC'[i],reaction+1) for i in range(3)]
                    add_condition(records,batch,reaction,wells,initial,endpoint)
                    obj.auto_model_performance_rows.append({'origin_run_directory':'run', 'batch_number':batch,
                        'reaction_number':reaction, 'replicate_sample_names':json.dumps(wells),
                        'replicate_well_locations':json.dumps(wells), 'replicate_plate_generations':'[0,0,0]',
                        'silver_concentration':concentration})
                    summaries.append({'condition_id':'run|{}|{}'.format(batch,reaction),
                        'condition_signal_status':'complete', 'reference_peak_eligible_well_count':3,
                        'total_well_count':3, 'condition_reference_peak_absorbance_mean':initial,
                        'condition_reference_peak_absorbance_sample_sd':0.})
                obj._refresh_auto_stability_shadow_v2(batch,records)
                self.assertFalse(obj.auto_stability_shadow_v2_failed, obj.auto_stability_shadow_v2_summary)
                obj._refresh_auto_stability_signal_model_from_reporting()
                seed_or_updated, signal, trigger = obj._get_auto_stability_only_selection_context()
                self.assertEqual(2 if batch == 0 else 3, seed_or_updated.X.shape[0])
                self.assertEqual(2 if batch == 0 else 3, signal.X.shape[0])
                if batch == 0:
                    model = _model(volume_feasible=lambda x:x[0]>=.3)
                    proposed = model.getNextStabilityOnlyReaction(seed_or_updated,signal,.1,1.,.5)
                    self.assertGreaterEqual(float(proposed[0][0]),.3-1e-6)
            loss, signal, trigger = obj._get_auto_stability_only_selection_context()
            self.assertEqual(3, loss.X.shape[0]); self.assertEqual(3, signal.X.shape[0])
            self.assertEqual({'run|0|0','run|0|1','run|1|2'}, set(obj.auto_stability_shadow_v2_snapshots))
            model = _model(volume_feasible=lambda x:x[0]>=.3)
            proposed = model.getNextStabilityOnlyReaction(loss,signal,.1,1.,.5)
            self.assertGreaterEqual(float(proposed[0][0]),.3-1e-6)
            self.assertEqual('fixed_reference_post_peak_log_retention_v2',
                             model.last_stability_only_selection_metadata['stability_response_version'])
            self.assertIsNone(trigger)
            corrupted = copy.deepcopy(records)
            row = next(r for r in corrupted['raw_spectral_evidence']['evidence_rows']
                       if r['condition_id'] == 'run|1|2')
            row['reader_location'] = 'H12'
            obj._refresh_auto_stability_shadow_v2(1, corrupted)
            self.assertTrue(obj.auto_stability_shadow_v2_failed)
            self.assertIs(loss, obj.auto_stability_shadow_v2_model)
            with self.assertRaises(AutoStabilityValidationError):
                obj._get_auto_stability_only_selection_context()


if __name__ == '__main__': unittest.main()
