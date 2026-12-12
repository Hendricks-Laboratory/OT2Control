'''Hardware-free controller tests for schema-v2 pre-trigger well mixing.'''

import ast
import copy
import math
import os
from types import SimpleNamespace
import unittest
import uuid
from unittest.mock import Mock, patch

import pandas as pd

from auto_stability import canonical_reagent_name
from auto_stability_pipette_mix import (
    TARGETED_MIX_ACKNOWLEDGEMENT,
    TARGETED_MIX_COMMAND,
    TARGETED_MIX_DEFAULT_CYCLE_COUNT,
    TARGETED_MIX_DEFAULT_VOLUME_UL,
)
from auto_stability_pretrigger_mix import (
    AutoStabilityPretriggerMixContractError,
    PRETRIGGER_MIX_ACKNOWLEDGEMENT,
    PRETRIGGER_MIX_COMMAND,
    PRETRIGGER_MIX_DEFAULT_CYCLE_COUNT,
    PRETRIGGER_MIX_DEFAULT_VOLUME_UL,
    PRETRIGGER_MIX_PROTOCOL_VERSION,
    validate_pretrigger_mix_request,
)


REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONTROLLER_PATH = os.path.join(REPOSITORY_ROOT, 'controller.py')
ARMCHAIR_PATH = os.path.join(REPOSITORY_ROOT, 'Armchair', 'armchair.py')


def _load_armchair_packet_registry():
    with open(ARMCHAIR_PATH, encoding='utf-8') as source_file:
        tree = ast.parse(source_file.read())
    armchair_class = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == 'Armchair'
    )
    assignments = {
        node.targets[0].id: node.value
        for node in armchair_class.body
        if (isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name))
    }
    packet_map = ast.literal_eval(assignments['PACK_TYPES'].args[0])
    ghost_types = ast.literal_eval(assignments['GHOST_TYPES'])
    return type(
        'ArmchairRegistryStub', (),
        {'PACK_TYPES': packet_map, 'GHOST_TYPES': ghost_types}
    )


def _load_plate_reader_mapping():
    with open(CONTROLLER_PATH, encoding='utf-8') as source_file:
        tree = ast.parse(source_file.read())
    controller_class = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == 'Controller'
    )
    assignment = next(
        node for node in controller_class.body
        if (isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == 'PLATEREADER_INDEX_TRANSLATOR')
    )
    return ast.literal_eval(assignment.value.args[0])


def _load_methods(method_names):
    with open(CONTROLLER_PATH, encoding='utf-8') as source_file:
        tree = ast.parse(source_file.read())
    auto_class = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == 'AutoContr'
    )
    controller_class = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == 'Controller'
    )
    methods = {
        node.name: node for node in auto_class.body
        if isinstance(node, ast.FunctionDef)
    }
    controller_methods = {
        node.name: node for node in controller_class.body
        if isinstance(node, ast.FunctionDef)
    }
    extracted_methods = []
    for method_name in method_names:
        if method_name in methods:
            extracted_methods.append(methods[method_name])
        else:
            extracted_methods.append(controller_methods[method_name])
    module = ast.fix_missing_locations(ast.Module(
        body=[ast.ClassDef(
            name='AutoContr', bases=[], keywords=[],
            body=extracted_methods,
            decorator_list=[]
        )], type_ignores=[]
    ))
    namespace = {
        'Armchair': _load_armchair_packet_registry(),
        'AutoStabilityPretriggerMixContractError': (
            AutoStabilityPretriggerMixContractError
        ),
        'LIFECYCLE_EXECUTING_BATCH': 'executing_batch',
        'PRETRIGGER_MIX_ACKNOWLEDGEMENT': PRETRIGGER_MIX_ACKNOWLEDGEMENT,
        'PRETRIGGER_MIX_COMMAND': PRETRIGGER_MIX_COMMAND,
        'PRETRIGGER_MIX_DEFAULT_CYCLE_COUNT': (
            PRETRIGGER_MIX_DEFAULT_CYCLE_COUNT
        ),
        'PRETRIGGER_MIX_DEFAULT_VOLUME_UL': PRETRIGGER_MIX_DEFAULT_VOLUME_UL,
        'PRETRIGGER_MIX_PROTOCOL_VERSION': PRETRIGGER_MIX_PROTOCOL_VERSION,
        'TARGETED_MIX_COMMAND': TARGETED_MIX_COMMAND,
        'TARGETED_MIX_ACKNOWLEDGEMENT': TARGETED_MIX_ACKNOWLEDGEMENT,
        'TARGETED_MIX_DEFAULT_CYCLE_COUNT': TARGETED_MIX_DEFAULT_CYCLE_COUNT,
        'TARGETED_MIX_DEFAULT_VOLUME_UL': TARGETED_MIX_DEFAULT_VOLUME_UL,
        'canonical_reagent_name': canonical_reagent_name,
        'copy': copy,
        'math': math,
        'pd': pd,
        'uuid': uuid,
        'validate_pretrigger_mix_request': validate_pretrigger_mix_request,
    }
    exec(compile(module, CONTROLLER_PATH, 'exec'), namespace)
    return namespace['AutoContr']


class PretriggerControllerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.AutoController = _load_methods([
            '_round_transfer_volume',
            '_get_auto_stability_pretrigger_prior_additions',
            '_get_auto_batch_targeted_mix_preflight_plan',
            '_require_auto_main_targeted_mix_capability',
            '_require_auto_main_pretrigger_mix_capability',
            '_get_auto_stability_robot_location',
            '_build_auto_stability_pretrigger_mix_request',
            '_get_auto_stability_reader_locations',
            '_run_auto_stability_pretrigger_mix_before_transfer',
            '_send_transfer_command',
        ])

    def _controller(self):
        controller = self.AutoController()
        controller._products = ['autowell0C1.0']
        controller.robo_params = {
            'auto_stability_trigger_reagent': 'sodium_borohydride',
            'auto_stability_mixing_mode': 'pipette_mix',
            'auto_stability_pretrigger_mixing_mode': 'pipette_mix',
        }
        controller.tot_vols = {'autowell0C1.0': 200.0}
        controller.auto_main_robot_state_snapshot = {
            'supported_commands': [
                TARGETED_MIX_COMMAND, PRETRIGGER_MIX_COMMAND
            ],
            'plate_mapping_revision': 3,
            'plate_generation': 1,
            'auto_pretrigger_well_mix_protocol_version': (
                PRETRIGGER_MIX_PROTOCOL_VERSION
            ),
        }
        controller.auto_plate_generation = 1
        controller.batch_num = 2
        controller._cached_reader_locs = {
            'autowell0C1.0': SimpleNamespace(deck_pos=4, loc='A1')
        }
        controller.PLATEREADER_INDEX_TRANSLATOR = _load_plate_reader_mapping()
        controller.auto_live_run_journal = SimpleNamespace(current_state={
            'lifecycle_state': 'executing_batch',
            'active_batch_number': 2,
        })
        return controller

    @staticmethod
    def _protocol(with_post_trigger_water=False):
        rows = [
            ('transfer', 'trisodium_citrate', 'trisodium_citrateC12.5', 30.0),
            ('transfer', 'Water', 'WaterC1.0', 120.0),
            ('transfer', 'silver_nitrate', 'silver_nitrateC0.375', 20.0),
            ('transfer', 'potassium_bromide', 'potassium_bromideC0.01', 10.0),
            ('transfer', 'sodium_borohydride', 'sodium_borohydrideC6.25', 20.0),
        ]
        if with_post_trigger_water:
            rows.append(('transfer', 'Water', 'WaterC1.0', 1.0))
        return pd.DataFrame(rows, columns=[
            'op', 'reagent', 'chemical_name', 'autowell0C1.0'
        ])

    def test_prior_additions_follow_actual_transfer_order_and_volume(self):
        controller = self._controller()
        additions = controller._get_auto_stability_pretrigger_prior_additions(
            self._protocol(), 'autowell0C1.0',
            'sodium_borohydrideC6.25', 180.0
        )
        self.assertEqual([
            {'chemical_name': 'trisodium_citrateC12.5', 'volume_uL': 30.0},
            {'chemical_name': 'WaterC1.0', 'volume_uL': 120.0},
            {'chemical_name': 'silver_nitrateC0.375', 'volume_uL': 20.0},
            {'chemical_name': 'potassium_bromideC0.01', 'volume_uL': 10.0},
        ], additions)

    def test_positive_post_trigger_addition_is_rejected_before_packet_build(self):
        controller = self._controller()
        with self.assertRaisesRegex(ValueError, 'final positive transfer'):
            controller._get_auto_stability_pretrigger_prior_additions(
                self._protocol(with_post_trigger_water=True), 'autowell0C1.0',
                'sodium_borohydrideC6.25', 180.0
            )

    def test_batch_preflight_rejects_post_trigger_addition_before_execution(self):
        controller = self._controller()
        with self.assertRaisesRegex(ValueError, 'final positive transfer'):
            controller._get_auto_batch_targeted_mix_preflight_plan(
                self._protocol(with_post_trigger_water=True)
            )

    def test_request_uses_schema_v2_and_exact_prior_additions(self):
        controller = self._controller()
        additions = controller._get_auto_stability_pretrigger_prior_additions(
            self._protocol(), 'autowell0C1.0',
            'sodium_borohydrideC6.25', 180.0
        )
        request = controller._build_auto_stability_pretrigger_mix_request(
            'autowell0C1.0', 'sodium_borohydrideC6.25', 180.0,
            additions, 135.0, 5
        )
        self.assertEqual(2, request['schema_version'])
        self.assertEqual('E1', request['expected_loc'])
        self.assertEqual(additions, request['expected_prior_additions'])

    def test_wrong_pi_pretrigger_protocol_version_fails_before_request_build(self):
        controller = self._controller()
        controller.auto_main_robot_state_snapshot[
            'auto_pretrigger_well_mix_protocol_version'
        ] = 'auto-pretrigger-well-mix-v1'
        with self.assertRaisesRegex(RuntimeError, 'protocol version'):
            controller._require_auto_main_pretrigger_mix_capability()

    def _runtime_controller(self, volume=179.99999999999997, deck_pos=4):
        controller = self._controller()
        well = 'autowell0C1.0'
        controller._cached_reader_locs[well] = SimpleNamespace(
            deck_pos=deck_pos, loc='A1', vol=volume)
        controller._update_cached_locs = Mock()
        controller._uses_auto_stability_pretrigger_pipette_mix = Mock(return_value=True)
        controller._is_auto_stability_trigger_row = Mock(return_value=True)
        controller.rxn_df = self._protocol()
        controller._request_auto_stability_pretrigger_mix = Mock(return_value={'accepted': True})
        return controller

    def test_actual_pretrigger_hook_accepts_expected_partial_volume(self):
        controller = self._runtime_controller()
        result = controller._run_auto_stability_pretrigger_mix_before_transfer(
            controller.rxn_df.iloc[-1], ('autowell0C1.0', 20.0))
        self.assertTrue(result['accepted'])
        request = controller._request_auto_stability_pretrigger_mix.call_args[0][0]
        self.assertEqual(180.0, request['expected_well_volume_uL'])
        self.assertEqual('E1', request['expected_loc'])
        self.assertEqual(180.0, sum(x['volume_uL'] for x in request['expected_prior_additions']))

    def test_pretrigger_volume_tracks_configured_final_and_trigger(self):
        controller = self._runtime_controller(volume=190.0)
        controller.tot_vols['autowell0C1.0'] = 220.0
        controller.rxn_df.loc[1, 'autowell0C1.0'] = 130.0
        controller.rxn_df.loc[4, 'autowell0C1.0'] = 30.0
        controller._run_auto_stability_pretrigger_mix_before_transfer(
            controller.rxn_df.iloc[-1], ('autowell0C1.0', 30.0))
        request = controller._request_auto_stability_pretrigger_mix.call_args[0][0]
        self.assertEqual(190.0, request['expected_well_volume_uL'])
        self.assertEqual(190.0, sum(x['volume_uL'] for x in request['expected_prior_additions']))

    def test_bad_pretrigger_volume_and_deck_fail_before_mix_packet(self):
        for volume, deck in [(179.0, 4), (180.0, 2), (200.0, 4)]:
            with self.subTest(volume=volume, deck=deck):
                controller = self._runtime_controller(volume=volume, deck_pos=deck)
                with self.assertRaisesRegex(RuntimeError, 'pre-trigger mixing'):
                    controller._run_auto_stability_pretrigger_mix_before_transfer(
                        controller.rxn_df.iloc[-1], ('autowell0C1.0', 20.0))
                controller._request_auto_stability_pretrigger_mix.assert_not_called()

    def test_default_scan_volume_still_requires_full_final_volume(self):
        controller = self._runtime_controller(volume=180.0)
        with self.assertRaisesRegex(RuntimeError, 'expected 200.0'):
            controller._get_auto_stability_reader_locations(['autowell0C1.0'])
        controller._cached_reader_locs['autowell0C1.0'].vol = 200.0
        self.assertEqual(['A1'], controller._get_auto_stability_reader_locations(['autowell0C1.0']))

    def test_pretrigger_and_completed_checks_share_existing_tolerance(self):
        well = 'autowell0C1.0'
        for expected, offset, accepted in [(180.0, 0.0005, True),
                                           (180.0, 0.002, False),
                                           (200.0, 0.0005, True),
                                           (200.0, 0.002, False)]:
            with self.subTest(expected=expected, offset=offset):
                controller = self._runtime_controller(volume=expected + offset)
                kwargs = ({'expected_volumes_uL': {well: expected}}
                          if expected == 180.0 else {})
                if accepted:
                    self.assertEqual(['A1'], controller._get_auto_stability_reader_locations([well], **kwargs))
                else:
                    with self.assertRaises(RuntimeError):
                        controller._get_auto_stability_reader_locations([well], **kwargs)

    def test_real_hook_preserves_float_artifact_cleanup_in_prior_additions(self):
        controller = self._runtime_controller()
        controller.rxn_df.loc[1, 'autowell0C1.0'] = 120.00000000000001
        controller.rxn_df.loc[2, 'autowell0C1.0'] = 19.999999999999996
        controller._run_auto_stability_pretrigger_mix_before_transfer(
            controller.rxn_df.iloc[-1], ('autowell0C1.0', 20.000000000000004))
        request = controller._request_auto_stability_pretrigger_mix.call_args[0][0]
        self.assertAlmostEqual(180.0, request['expected_well_volume_uL'])
        self.assertEqual(120.0, request['expected_prior_additions'][1]['volume_uL'])
        self.assertEqual(20.0, request['expected_prior_additions'][2]['volume_uL'])

    def test_explicit_expected_volume_cannot_be_missing_or_invalid(self):
        controller = self._runtime_controller()
        for expected in [{}, {'other': 180.0}, {'autowell0C1.0': None},
                         {'autowell0C1.0': float('nan')}, {'autowell0C1.0': 0.0}]:
            with self.subTest(expected=expected):
                with self.assertRaises(RuntimeError):
                    controller._get_auto_stability_reader_locations(
                        ['autowell0C1.0'], expected_volumes_uL=expected)
        controller._update_cached_locs.assert_not_called()

    def test_trigger_not_sent_if_pretrigger_acknowledgement_fails(self):
        controller = self._runtime_controller()
        controller._requires_auto_stability_per_well_completion = Mock(return_value=True)
        controller._request_auto_stability_pretrigger_mix.side_effect = RuntimeError('bad acknowledgment')
        controller.portal = SimpleNamespace(send_pack=Mock())
        row = controller.rxn_df.iloc[-1].copy()
        row['callbacks'] = ''
        # Local test pandas may be newer than the lab's 1.2.x and lack the
        # legacy Series.iteritems API used by the unchanged transfer path.
        with patch.object(pd.Series, 'iteritems', pd.Series.items, create=True):
            with self.assertRaisesRegex(RuntimeError, 'bad acknowledgment'):
                controller._send_transfer_command(row, 1)
        controller._request_auto_stability_pretrigger_mix.assert_called_once()
        controller.portal.send_pack.assert_not_called()

    def test_trigger_dispatch_waits_until_pretrigger_hook_completes(self):
        controller = self._runtime_controller()
        events = []
        controller._requires_auto_stability_per_well_completion = Mock(return_value=True)
        controller._request_auto_stability_pretrigger_mix = Mock(
            side_effect=lambda request: events.append(('pre_mix_ack', request)) or {'accepted': True})
        controller.portal = SimpleNamespace(
            send_pack=Mock(side_effect=lambda *args: events.append(('trigger_transfer', args)) or 1),
            burn_pipe=Mock(side_effect=lambda: events.append(('trigger_ready', None))))
        controller._record_auto_stability_trigger_dispatch = Mock(
            side_effect=lambda row, steps, command: [steps[0][0]])
        controller._confirm_auto_stability_trigger_step_completion = Mock(
            side_effect=lambda wells: events.append(('completion_hook', wells)) or True)
        controller.save = Mock()
        controller._confirm_auto_stability_trigger_completion = Mock()
        row = controller.rxn_df.iloc[-1].copy()
        row['callbacks'] = ''
        with patch.object(pd.Series, 'iteritems', pd.Series.items, create=True):
            controller._send_transfer_command(row, 1)
        self.assertEqual(['pre_mix_ack', 'trigger_transfer', 'trigger_ready', 'completion_hook'],
                         [event[0] for event in events])
        self.assertEqual(180.0, events[0][1]['expected_well_volume_uL'])


if __name__ == '__main__':
    unittest.main()
