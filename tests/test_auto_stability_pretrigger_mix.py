'''Hardware-free pre-trigger stability mix wire-contract tests.'''

import unittest

from auto_stability_pretrigger_mix import (
    AutoStabilityPretriggerMixContractError,
    validate_pretrigger_mix_acknowledgement,
    validate_pretrigger_mix_request,
)


def _request():
    return {
        'schema_version': 2,
        'action_id': 'auto-stability-pretrigger-mix-001',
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


def _acknowledgement(request=None):
    request = request or _request()
    return {
        'schema_version': 2,
        'record_type': 'auto_pretrigger_well_mixed',
        'action_id': request['action_id'],
        'accepted': True,
        'message': 'pre-trigger Auto well mixing completed',
        'wellname': request['wellname'],
        'expected_deck_pos': request['expected_deck_pos'],
        'expected_loc': request['expected_loc'],
        'trigger_chemical_name': request['trigger_chemical_name'],
        'plate_mapping_revision': request['expected_plate_mapping_revision'],
        'plate_generation': request['expected_plate_generation'],
        'pipette_arm': 'right',
        'expected_well_volume_uL': request['expected_well_volume_uL'],
        'expected_prior_additions': request['expected_prior_additions'],
        'mix_volume_uL': request['mix_volume_uL'],
        'cycle_count': request['cycle_count'],
        'required_new_tips': 1,
        'available_new_tips': 24,
        'tip_policy': 'dedicated_discarded',
        'physical_execution_started': True,
        'started_at_utc': '2026-12-04T12:00:00+00:00',
        'completed_at_utc': '2026-12-04T12:00:02+00:00',
    }


class PretriggerMixWireContractTests(unittest.TestCase):
    def test_exact_request_and_acknowledgement_are_accepted(self):
        request = validate_pretrigger_mix_request(_request())
        acknowledgement = validate_pretrigger_mix_acknowledgement(
            _acknowledgement(request), request
        )
        self.assertTrue(acknowledgement['accepted'])

    def test_request_rejects_unsafe_fraction_or_wrong_target(self):
        for field_name, value in (
                ('wellname', 'manualwell0'),
                ('expected_deck_pos', 3),
                ('mix_volume_uL', 135.1),
                ('expected_well_volume_uL', 179.0),
                ('cycle_count', 0),
                ('cycle_count', 11)):
            request = _request()
            request[field_name] = value
            with self.subTest(field_name=field_name, value=value):
                with self.assertRaises(AutoStabilityPretriggerMixContractError):
                    validate_pretrigger_mix_request(request)

    def test_request_rejects_missing_wrong_or_trigger_containing_history(self):
        for value in (
                [],
                [{'chemical_name': 'WaterC1.0', 'volume_uL': 179.0}],
                [{'chemical_name': 'sodium_borohydrideC6.25',
                  'volume_uL': 180.0}]):
            request = _request()
            request['expected_prior_additions'] = value
            with self.subTest(value=value):
                with self.assertRaises(AutoStabilityPretriggerMixContractError):
                    validate_pretrigger_mix_request(request)

    def test_acknowledgement_must_preserve_identity_volume_and_time(self):
        request = _request()
        for field_name, value in (
                ('wellname', 'autowell99C1.0'),
                ('expected_well_volume_uL', 200.0),
                ('mix_volume_uL', 120.0),
                ('expected_prior_additions', [
                    {'chemical_name': 'WaterC1.0', 'volume_uL': 180.0}
                ]),
                ('plate_generation', 2),
                ('completed_at_utc', '2026-12-04T11:59:59+00:00')):
            acknowledgement = _acknowledgement(request)
            acknowledgement[field_name] = value
            with self.subTest(field_name=field_name):
                with self.assertRaises(AutoStabilityPretriggerMixContractError):
                    validate_pretrigger_mix_acknowledgement(
                        acknowledgement, request
                    )

    def test_clean_rejection_is_parseable_but_not_successful(self):
        request = _request()
        acknowledgement = _acknowledgement(request)
        acknowledgement.update({
            'accepted': False,
            'message': 'trigger transfer is already present',
            'pipette_arm': None,
            'mix_volume_uL': None,
            'cycle_count': None,
            'required_new_tips': None,
            'available_new_tips': None,
            'physical_execution_started': False,
            'started_at_utc': None,
            'completed_at_utc': None,
        })
        result = validate_pretrigger_mix_acknowledgement(
            acknowledgement, request
        )
        self.assertFalse(result['accepted'])


if __name__ == '__main__':
    unittest.main()
