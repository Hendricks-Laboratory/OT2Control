'''Hardware-free Pi safety tests for one pre-trigger Auto stability mix.'''

import ast
import copy
from datetime import datetime, timezone
import math
import pathlib
import unittest


REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
ROBOT_SOURCE = REPO_ROOT / 'ot2_robot.py'


class _Well96(object):
    pass


class _TargetWell(_Well96):
    def __init__(self):
        self.name = 'autowell0C1.0'
        self.deck_pos = 4
        self.loc = 'A1'
        self.vol = 180.0
        self.labware = object()
        self.history = [
            ('2026-12-04T00:00:00+00:00', 'WaterC1.0', 120.0),
            ('2026-12-04T00:00:01+00:00', 'silver_nitrateC0.375', 20.0),
            ('2026-12-04T00:00:02+00:00', 'potassium_bromideC0.01', 40.0),
        ]
        self.mix_calls = []
        self.raise_on_mix = False

    def mix_targeted(self, pipette, volume_uL, cycles):
        self.mix_calls.append((pipette, volume_uL, cycles))
        if self.raise_on_mix:
            raise RuntimeError('synthetic pre-trigger mix fault')


class _TipWell(object):
    def __init__(self):
        self.has_tip = True


class _Pipette(object):
    def __init__(self, has_tip=True):
        self.has_tip = has_tip
        self.min_volume = 20.0
        self.max_volume = 300.0
        self.tip_racks = []
        self.calls = []

    def pick_up_tip(self):
        self.calls.append('pick_up_tip')
        self.has_tip = True

    def drop_tip(self):
        self.calls.append('drop_tip')
        self.has_tip = False


class _Pytz(object):
    utc = timezone.utc

    @staticmethod
    def timezone(unused_name):
        return timezone.utc


def _robot_class():
    source_tree = ast.parse(ROBOT_SOURCE.read_text())
    robot = next(
        node for node in source_tree.body
        if isinstance(node, ast.ClassDef) and node.name == 'OT2Robot'
    )
    method_names = {
        '_preflight_number',
        '_get_auto_completed_well_mix_p300_arm',
        '_count_available_tips',
        '_normalize_auto_pretrigger_prior_additions',
        '_validate_auto_pretrigger_well_mix_request',
        '_build_auto_pretrigger_well_mix_plan',
        '_execute_auto_pretrigger_well_mix_plan',
    }
    methods = []
    for node in robot.body:
        if isinstance(node, ast.FunctionDef) and node.name in method_names:
            method = copy.deepcopy(node)
            method.decorator_list = [
                decorator for decorator in method.decorator_list
                if isinstance(decorator, ast.Name)
                and decorator.id == 'staticmethod'
            ]
            methods.append(method)
    constants = [
        copy.deepcopy(node) for node in robot.body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id in {
            'AUTO_COMPLETED_WELL_MIX_REQUIRED_PIPETTE_VOLUME_UL',
            'AUTO_PRETRIGGER_WELL_MIX_MAX_FRACTION',
            'AUTO_PRETRIGGER_WELL_MIX_MAX_VOLUME_UL',
            'AUTO_PRETRIGGER_WELL_MIX_MIN_VOLUME_UL',
            'AUTO_PRETRIGGER_WELL_MIX_MAX_CYCLES',
        }
    ]
    if len(methods) != len(method_names) or len(constants) != 5:
        raise AssertionError('required pre-trigger Pi helpers are absent.')
    module = ast.fix_missing_locations(ast.Module(
        body=[ast.ClassDef(
            name='OT2Robot', bases=[], keywords=[],
            body=constants + methods, decorator_list=[]
        )], type_ignores=[]
    ))
    namespace = {
        'datetime': datetime,
        'math': math,
        'pytz': _Pytz,
        'Well96': _Well96,
    }
    exec(compile(module, str(ROBOT_SOURCE), 'exec'), namespace)
    return namespace['OT2Robot']


class AutoMainPretriggerWellMixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.Robot = _robot_class()

    def _robot(self, right_clean=True, right_tip_count=2):
        robot = self.Robot()
        right = _Pipette(has_tip=True)
        robot.pipettes = {
            'left': {
                'size': 20.0, 'last_used': 'clean',
                'pipette': _Pipette(),
                'configured_tip_wells': [_TipWell() for _ in range(4)],
            },
            'right': {
                'size': 300.0,
                'last_used': 'clean' if right_clean else 'silver_nitrateC0.375',
                'pipette': right,
                'configured_tip_wells': [_TipWell() for _ in range(right_tip_count)],
            },
        }
        target = _TargetWell()
        robot.containers = {target.name: target}
        robot.lab_deck = [None] * 8
        robot.lab_deck[4] = type(
            'Plate', (), {'name': 'platereader4', 'labware': target.labware}
        )()
        robot.plate_mapping_revision = 3
        robot.plate_generation = 1
        robot.protocol = type('Protocol', (), {'_commands': []})()
        return robot, target, right

    @staticmethod
    def _request(**overrides):
        request = {
            'schema_version': 2,
            'action_id': 'pre-mix-001',
            'wellname': 'autowell0C1.0',
            'expected_deck_pos': 4,
            'expected_loc': 'A1',
            'expected_plate_mapping_revision': 3,
            'expected_plate_generation': 1,
            'trigger_chemical_name': 'sodium_borohydrideC6.25',
            'expected_well_volume_uL': 180.0,
            'expected_prior_additions': [
                {'chemical_name': 'WaterC1.0', 'volume_uL': 120.0},
                {'chemical_name': 'silver_nitrateC0.375', 'volume_uL': 20.0},
                {'chemical_name': 'potassium_bromideC0.01', 'volume_uL': 40.0},
            ],
            'mix_volume_uL': 135.0,
            'cycle_count': 5,
        }
        request.update(overrides)
        return request

    def test_exact_pretrigger_plan_proves_history_and_uses_p300(self):
        robot, target, _ = self._robot()

        plan = robot._build_auto_pretrigger_well_mix_plan(self._request())

        self.assertIs(target, plan['target'])
        self.assertEqual('right', plan['pipette_arm'])
        self.assertEqual(180.0, plan['well_volume_uL'])
        self.assertEqual(135.0, plan['mix_volume_uL'])
        self.assertTrue(plan['use_existing_clean_tip'])
        self.assertEqual(1, plan['required_new_tips'])

    def test_rejects_trigger_presence_or_any_prior_history_difference(self):
        for mutation in ('trigger_present', 'wrong_volume', 'wrong_order'):
            robot, target, right = self._robot()
            if mutation == 'trigger_present':
                target.history.append((
                    '2026-12-04T00:00:03+00:00',
                    'sodium_borohydrideC6.25', 20.0
                ))
                target.vol = 200.0
            elif mutation == 'wrong_volume':
                target.history[1] = (
                    target.history[1][0], target.history[1][1], 19.0
                )
            else:
                target.history[1], target.history[2] = (
                    target.history[2], target.history[1]
                )
            with self.subTest(mutation=mutation):
                with self.assertRaises(ValueError):
                    robot._build_auto_pretrigger_well_mix_plan(self._request())
                self.assertEqual([], right.calls)
                self.assertEqual([], target.mix_calls)

    def test_execution_uses_the_existing_targeted_geometry_and_restores_clean_tip(self):
        robot, target, right = self._robot()
        plan = robot._build_auto_pretrigger_well_mix_plan(self._request())

        robot._execute_auto_pretrigger_well_mix_plan(plan)

        self.assertEqual([(right, 135.0, 5)], target.mix_calls)
        self.assertEqual(['drop_tip', 'pick_up_tip'], right.calls)
        self.assertTrue(right.has_tip)
        self.assertEqual('clean', robot.pipettes['right']['last_used'])

    def test_dirty_p300_requires_two_fresh_tips_before_any_motion(self):
        robot, target, right = self._robot(right_clean=False, right_tip_count=1)

        with self.assertRaisesRegex(ValueError, 'needs 2 unused right tip'):
            robot._build_auto_pretrigger_well_mix_plan(self._request())

        self.assertEqual([], right.calls)
        self.assertEqual([], target.mix_calls)

    def test_rejects_configured_p300_that_disagrees_with_loaded_capacity(self):
        robot, target, right = self._robot()
        right.max_volume = 20.0

        with self.assertRaisesRegex(
                ValueError, 'configuration disagrees with the loaded'):
            robot._build_auto_pretrigger_well_mix_plan(self._request())

        self.assertEqual([], right.calls)
        self.assertEqual([], target.mix_calls)


if __name__ == '__main__':
    unittest.main()
