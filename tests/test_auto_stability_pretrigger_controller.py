'''Hardware-free controller tests for schema-v2 pre-trigger well mixing.'''

import ast
import copy
import math
import os
from types import SimpleNamespace
import unittest
import uuid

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


if __name__ == '__main__':
    unittest.main()
