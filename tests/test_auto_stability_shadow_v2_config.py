'''Offline validation for the opt-in v2 shadow configuration.'''
import unittest

from auto_stability_shadow_v2_config import (parse_shadow_v2_config,
    parse_stability_response_config, StabilityShadowConfigError)


def stability():
    return {'auto_stability_mode': 'stability_only', 'auto_stability_mixing_mode': 'pipette_mix',
            'auto_stability_scan_schedule': 'each_completion', 'auto_stability_debug_mode': 'off',
            'auto_stability_spectral_qc_mode': 'monitor_only',
            'auto_stability_decision_horizon_s': 300, 'auto_stability_max_observation_window_s': 600}


def header():
    return {'auto_stability_shadow_v2_mode': 'shadow',
            'auto_stability_shadow_v2_post_peak_horizon_s': 120,
            'auto_stability_shadow_v2_endpoint_tolerance_s': 30,
            'auto_stability_shadow_v2_min_detectable_decline': .01}


class ShadowConfigTests(unittest.TestCase):
    def test_default_is_inert(self):
        self.assertEqual({'auto_stability_shadow_v2_mode': 'off'}, parse_shadow_v2_config({}, {}))

    def test_explicit_settings_are_canonical(self):
        self.assertEqual('shadow', parse_shadow_v2_config(header(), stability())['auto_stability_shadow_v2_mode'])

    def test_unsupported_routes_and_debug_evidence_fail_closed(self):
        for change in ({'auto_stability_mode': 'monitor'}, {'auto_stability_debug_mode': 'synthetic_companion_evidence'},
                       {'auto_stability_spectral_qc_mode': 'off'}, {'auto_stability_max_observation_window_s': 300}):
            with self.subTest(change=change), self.assertRaises(StabilityShadowConfigError):
                parse_shadow_v2_config(header(), dict(stability(), **change))

    def test_missing_invalid_and_impossible_settings_fail(self):
        for change in ({'auto_stability_shadow_v2_mode': 'active'},
                       {'auto_stability_shadow_v2_min_detectable_decline': ''},
                       {'auto_stability_shadow_v2_post_peak_horizon_s': 0},
                       {'auto_stability_shadow_v2_endpoint_tolerance_s': -1},
                       {'auto_stability_shadow_v2_post_peak_horizon_s': 500}):
            with self.subTest(change=change), self.assertRaises(StabilityShadowConfigError):
                parse_shadow_v2_config(dict(header(), **change), stability())

    def test_live_v2_is_explicit_and_cannot_share_shadow_mode(self):
        self.assertEqual('legacy', parse_stability_response_config({}, {})['auto_stability_response_mode'])
        active = dict(header(), auto_stability_shadow_v2_mode='off',
                      auto_stability_response_mode='normalized_v2')
        settings = parse_stability_response_config(active, stability())
        self.assertEqual('normalized_v2', settings['auto_stability_response_mode'])
        self.assertEqual('off', settings['auto_stability_shadow_v2_mode'])
        for changed in (dict(active, auto_stability_shadow_v2_mode='shadow'),
                        dict(active, auto_stability_response_mode='unknown'),
                        dict(active, auto_stability_shadow_v2_min_detectable_decline='')):
            with self.assertRaises(StabilityShadowConfigError):
                parse_stability_response_config(changed, stability())
        with self.assertRaises(StabilityShadowConfigError):
            parse_stability_response_config(active, dict(stability(), auto_stability_debug_mode='synthetic_companion_evidence'))


if __name__ == '__main__':
    unittest.main()
