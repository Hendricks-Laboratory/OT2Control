'''Stage-12B observer tests with no controller, reader, or robot imports.'''

import csv
import os
import tempfile
import unittest

from auto_stability_observer import (
    ACTIVATION_STATUS_ACTIVE,
    ACTIVATION_STATUS_PENDING,
    ACTIVATION_STATUS_WINDOW_COMPLETE,
    AutoStabilityObserver,
    AutoStabilityObserverError,
    STABILITY_OBSERVER_SCHEMA_VERSION,
)


class AutoStabilityObserverTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.timestamps = iter([
            '2026-09-09T10:00:{:02d}+00:00'.format(second)
            for second in range(40)
        ])
        self.observer = AutoStabilityObserver(
            pr_data_path=self.temporary_directory.name,
            run_id='DEBUG-STABILITY-001',
            trigger_reagent='sodium_borohydride',
            now=lambda: next(self.timestamps)
        )

    def tearDown(self):
        self.temporary_directory.cleanup()

    def _manifest_rows(self):
        with open(
                self.observer.manifest_path,
                newline='',
                encoding='utf-8') as manifest_file:
            return list(csv.DictReader(manifest_file))

    def test_dispatch_is_pending_until_existing_completion_barrier(self):
        event = self.observer.record_trigger_transfer_dispatched(
            batch_number=0,
            wellname='autowell0C1.0',
            transfer_volume_uL=20.0,
            trigger_command_id=17
        )

        self.assertEqual(
            event['activation_status'], ACTIVATION_STATUS_PENDING
        )
        self.assertEqual(self.observer.get_active_wells(), [])
        self.assertEqual(
            event['schema_version'], STABILITY_OBSERVER_SCHEMA_VERSION
        )
        self.assertEqual(STABILITY_OBSERVER_SCHEMA_VERSION, 9)

        completion = self.observer.confirm_trigger_transfer_completed(
            'autowell0C1.0'
        )
        self.assertEqual(
            completion['activation_status'], ACTIVATION_STATUS_ACTIVE
        )
        self.assertEqual(
            completion['trigger_completion_time_basis'],
            'controller_observed_save_ftp_barrier'
        )
        self.assertEqual(
            [entry['wellname'] for entry in self.observer.get_active_wells()],
            ['autowell0C1.0']
        )

    def test_per_well_transfer_ready_is_an_explicit_completion_basis(self):
        self.observer.record_trigger_transfer_dispatched(
            0, 'autowell0C2.0', 12.0, 21
        )

        completion = self.observer.confirm_trigger_transfer_completed(
            'autowell0C2.0',
            completion_time_basis='controller_observed_transfer_ready'
        )

        self.assertEqual(
            completion['trigger_completion_time_basis'],
            'controller_observed_transfer_ready'
        )

    def test_pretrigger_mix_does_not_activate_or_set_trigger_timing(self):
        request = {
            'action_id': 'pretrigger-001',
            'wellname': 'autowell0C1.0',
            'mix_volume_uL': 135.0,
            'cycle_count': 5,
        }
        intent = self.observer.record_pretrigger_pipette_mix_intent(request, 0)
        acknowledgement = self.observer.record_pretrigger_pipette_mix_acknowledged({
            'action_id': 'pretrigger-001',
            'wellname': 'autowell0C1.0',
            'pipette_arm': 'right',
            'mix_volume_uL': 135.0,
            'cycle_count': 5,
            'tip_policy': 'dedicated_discarded',
            'completed_at_utc': '2026-09-09T10:00:03+00:00',
        })
        self.assertEqual('pretrigger', intent['mix_phase'])
        self.assertEqual('pretrigger', acknowledgement['mix_phase'])
        self.assertEqual(self.observer.get_active_wells(), [])
        with self.assertRaisesRegex(AutoStabilityObserverError, 'No stability trigger'):
            self.observer.confirm_trigger_transfer_completed('autowell0C1.0')

    def test_raw_scan_reservations_are_unique_and_create_no_scan_file(self):
        self.observer.record_trigger_transfer_dispatched(
            2, 'autowell2C1.0', 15.0, 31
        )
        self.observer.confirm_trigger_transfer_completed('autowell2C1.0')

        first = self.observer.reserve_raw_scan(2, 'autowell2C1.0')
        second = self.observer.reserve_raw_scan(2, 'autowell2C1.0')

        self.assertNotEqual(
            first['raw_scan_relative_path'], second['raw_scan_relative_path']
        )
        self.assertTrue(
            first['raw_scan_relative_path'].startswith(
                os.path.join('stability', 'raw_scans')
            )
        )
        self.assertFalse(
            os.path.exists(os.path.join(
                self.temporary_directory.name,
                first['raw_scan_relative_path']
            ))
        )

        rows = self._manifest_rows()
        self.assertEqual(rows[0]['event_type'], 'observer_initialized')
        self.assertEqual(rows[-1]['event_type'], 'raw_scan_reserved')
        self.assertEqual(rows[-1]['raw_scan_id'], '0002')

    def test_reservation_persists_one_explicit_reader_location_per_well(self):
        self.observer.record_trigger_transfer_dispatched(
            2, 'autowell2C1.0', 15.0, 31
        )
        self.observer.confirm_trigger_transfer_completed('autowell2C1.0')

        reservation = self.observer.reserve_raw_scan(
            2, 'autowell2C1.0', reader_locations=['B7']
        )
        completed = self.observer.record_raw_scan_completed(
            reservation, '2026-09-09T10:00:06+00:00',
            '2026-09-09T10:00:07+00:00', 12.0,
            observation_reason='trigger_completion'
        )

        self.assertEqual(
            reservation['active_well_locations'], 'autowell2C1.0=B7'
        )
        self.assertEqual(
            completed['active_well_locations'], 'autowell2C1.0=B7'
        )
        with self.assertRaises(AutoStabilityObserverError):
            self.observer.reserve_raw_scan(2, 'autowell2C1.0', ['B7', 'C7'])

    def test_cross_batch_reservation_uses_newest_batch_anchor_and_audits_all(self):
        for batch_number, wellname in (
                (0, 'autowell0C1.0'), (1, 'autowell1C1.0')):
            self.observer.record_trigger_transfer_dispatched(
                batch_number, wellname, 15.0, batch_number + 1
            )
            self.observer.confirm_trigger_transfer_completed(wellname)
        reservation = self.observer.reserve_raw_scan(
            1,
            ['autowell0C1.0', 'autowell1C1.0'],
            reader_locations=['A1', 'B1']
        )
        self.assertEqual('0;1', reservation['active_batch_numbers'])
        self.assertIn('batch_001', reservation['raw_scan_basename'])
        with self.assertRaisesRegex(AutoStabilityObserverError, 'newest'):
            self.observer.reserve_raw_scan(
                0, ['autowell0C1.0', 'autowell1C1.0']
            )

    def test_decision_horizon_is_durable_without_retiring_the_well(self):
        clock = [10.0]
        observer = AutoStabilityObserver(
            pr_data_path=self.temporary_directory.name,
            run_id='DEBUG-STABILITY-DECISION',
            trigger_reagent='sodium_borohydride',
            now=lambda: '2026-09-09T11:00:00+00:00',
            monotonic_clock=lambda: clock[0],
        )
        observer.record_trigger_transfer_dispatched(0, 'autowell0C1.0', 20, 1)
        observer.confirm_trigger_transfer_completed('autowell0C1.0')
        with self.assertRaisesRegex(AutoStabilityObserverError, 'not reached'):
            observer.record_decision_horizons_reached(
                ['autowell0C1.0'], 30, 90, now_monotonic_s=39.9
            )
        events = observer.record_decision_horizons_reached(
            ['autowell0C1.0'], 30, 90, now_monotonic_s=40.0
        )
        self.assertEqual(['decision_horizon_reached'], [
            event['event_type'] for event in events
        ])
        self.assertEqual(['autowell0C1.0'], [
            record['wellname'] for record in observer.get_active_wells()
        ])
        self.assertEqual([], observer.record_decision_horizons_reached(
            ['autowell0C1.0'], 30, 90, now_monotonic_s=41.0
        ))

    def test_decision_horizon_remains_recordable_after_normal_window_retirement(self):
        clock = [10.0]
        observer = AutoStabilityObserver(
            pr_data_path=self.temporary_directory.name,
            run_id='DEBUG-STABILITY-RETIRED-DECISION',
            trigger_reagent='sodium_borohydride',
            now=lambda: '2026-09-09T11:00:00+00:00',
            monotonic_clock=lambda: clock[0],
        )
        observer.record_trigger_transfer_dispatched(0, 'autowell0C1.0', 20, 1)
        observer.confirm_trigger_transfer_completed('autowell0C1.0')
        observer.complete_expired_observation_windows(
            90, now_monotonic_s=100.0
        )

        self.assertEqual([], observer.get_active_wells())
        records = observer.get_trigger_completed_wells(['autowell0C1.0'])
        self.assertEqual(
            ACTIVATION_STATUS_WINDOW_COMPLETE,
            records[0]['activation_status']
        )
        events = observer.record_decision_horizons_reached(
            ['autowell0C1.0'], 30, 90, now_monotonic_s=100.0
        )
        self.assertEqual(['decision_horizon_reached'], [
            event['event_type'] for event in events
        ])
        self.assertEqual(
            ACTIVATION_STATUS_WINDOW_COMPLETE,
            events[0]['activation_status']
        )
        self.assertIn('without reactivating the well', events[0]['notes'])

    def test_completed_trigger_records_reject_pending_or_unknown_wells(self):
        self.observer.record_trigger_transfer_dispatched(
            0, 'autowell0C1.0', 20, 1
        )
        with self.assertRaisesRegex(AutoStabilityObserverError, 'no completed'):
            self.observer.get_trigger_completed_wells(['autowell0C1.0'])
        with self.assertRaisesRegex(AutoStabilityObserverError, 'No stability'):
            self.observer.get_trigger_completed_wells(['autowell1C1.0'])

    def test_active_set_scan_records_one_file_and_a_cadence_deadline(self):
        monotonic_time = [100.0]
        observer = AutoStabilityObserver(
            pr_data_path=self.temporary_directory.name,
            run_id='DEBUG-STABILITY-CADENCE',
            trigger_reagent='sodium_borohydride',
            now=lambda: '2026-09-09T11:00:00+00:00',
            monotonic_clock=lambda: monotonic_time[0]
        )
        for wellname in ('autowell0C1.0', 'autowell1C1.0'):
            observer.record_trigger_transfer_dispatched(
                0, wellname, 20.0, 20
            )
            observer.confirm_trigger_transfer_completed(wellname)

        reservation = observer.reserve_raw_scan(
            0,
            ['autowell0C1.0', 'autowell1C1.0']
        )
        completion = observer.record_raw_scan_completed(
            reservation=reservation,
            scan_started_at_utc='2026-09-09T11:00:01+00:00',
            scan_completed_at_utc='2026-09-09T11:00:05+00:00',
            scan_started_monotonic_s=101.0,
            observation_reason='trigger_completion',
            mixing_mode='plate_shake',
            shake_duration_s=30.0,
            shake_started_at_utc='2026-09-09T11:00:00+00:00',
            shake_completed_at_utc='2026-09-09T11:00:01+00:00'
        )

        self.assertEqual(completion['event_type'], 'raw_scan_completed')
        self.assertEqual(
            completion['active_wellnames'], 'autowell0C1.0;autowell1C1.0'
        )
        self.assertEqual(completion['observation_reason'], 'trigger_completion')
        self.assertEqual(completion['mixing_mode'], 'plate_shake')
        self.assertEqual(completion['shake_duration_s'], 30.0)
        self.assertEqual(
            observer.get_next_cadence_deadline(60, 10), 111.0
        )

        observer.complete_expired_observation_windows(
            60,
            now_monotonic_s=160.0
        )
        self.assertEqual(observer.get_active_wells(), [])
        self.assertEqual(
            self._manifest_rows()[-1]['event_type'],
            'observation_window_completed'
        )

    def test_adaptive_retirement_records_reason_and_plateau_audit(self):
        self.observer.record_trigger_transfer_dispatched(
            0, 'autowell0C1.0', 20.0, 1
        )
        self.observer.confirm_trigger_transfer_completed('autowell0C1.0')
        events = self.observer.record_adaptive_lifecycle_retirements(
            {
                'autowell0C1.0': {
                    'retired': True,
                    'decision_ready': True,
                    'state': 'plateau_confirmed',
                    'retirement_reason': 'plateau_confirmed',
                    'plateau': {
                        'post_peak_observation_count': 3,
                        'recent_interval_slopes_absorbance_per_s': [
                            -0.001, -0.0005,
                        ],
                    },
                },
            },
            {
                'adaptive_retirement_enabled': True,
                'decision_horizon_s': 30.0,
                'max_observation_window_s': 90.0,
                'plateau_max_absorbance_slope_per_s': 0.002,
            }
        )
        self.assertEqual(['observation_plateau_confirmed'], [
            event['event_type'] for event in events
        ])
        self.assertEqual([], self.observer.get_active_wells())
        row = self._manifest_rows()[-1]
        self.assertEqual('plateau_confirmed', row['retirement_reason'])
        self.assertEqual('plateau_confirmed', row['lifecycle_state'])
        self.assertEqual('3', row['plateau_post_peak_observation_count'])
        self.assertEqual(
            '-0.001;-0.0005',
            row['plateau_recent_interval_slopes_absorbance_per_s']
        )

    def test_adaptive_retirement_refuses_unsupported_or_early_result(self):
        self.observer.record_trigger_transfer_dispatched(
            0, 'autowell0C2.0', 20.0, 2
        )
        self.observer.confirm_trigger_transfer_completed('autowell0C2.0')
        policy = {
            'adaptive_retirement_enabled': True,
            'decision_horizon_s': 30.0,
            'max_observation_window_s': 90.0,
            'plateau_max_absorbance_slope_per_s': 0.002,
        }
        with self.assertRaisesRegex(AutoStabilityObserverError, 'not decision-ready'):
            self.observer.record_adaptive_lifecycle_retirements(
                {
                    'autowell0C2.0': {
                        'retired': True,
                        'decision_ready': False,
                        'retirement_reason': 'plateau_confirmed',
                    },
                }, policy
            )
        with self.assertRaisesRegex(AutoStabilityObserverError, 'unsupported'):
            self.observer.record_adaptive_lifecycle_retirements(
                {
                    'autowell0C2.0': {
                        'retired': True,
                        'decision_ready': True,
                        'retirement_reason': 'maximum_observation_window_expired',
                    },
                }, policy
            )

    def test_cadence_never_schedules_a_reader_start_after_window_end(self):
        monotonic_time = [10.0]
        observer = AutoStabilityObserver(
            pr_data_path=self.temporary_directory.name,
            run_id='DEBUG-STABILITY-WINDOW',
            trigger_reagent='sodium_borohydride',
            now=lambda: '2026-09-09T12:00:00+00:00',
            monotonic_clock=lambda: monotonic_time[0]
        )
        observer.record_trigger_transfer_dispatched(0, 'autowell0C3.0', 12, 3)
        observer.confirm_trigger_transfer_completed('autowell0C3.0')
        reservation = observer.reserve_raw_scan(0, 'autowell0C3.0')
        observer.record_raw_scan_completed(
            reservation,
            '2026-09-09T12:00:01+00:00',
            '2026-09-09T12:00:02+00:00',
            scan_started_monotonic_s=55.0,
            observation_reason='cadenced_active_set'
        )

        # 10 + 60 is the window endpoint. The next 15-second cadence would
        # begin at 70, so Stage 12C must not create an out-of-window scan.
        self.assertIsNone(observer.get_next_cadence_deadline(60, 15))
        observer.complete_expired_observation_windows(
            60,
            now_monotonic_s=69.9
        )
        self.assertEqual(len(observer.get_active_wells()), 1)
        observer.complete_expired_observation_windows(
            60,
            now_monotonic_s=70.0
        )
        self.assertEqual(observer.get_active_wells(), [])

    def test_reader_start_eligibility_excludes_stale_wells_without_mutation(self):
        monotonic_time = [10.0]
        observer = AutoStabilityObserver(
            pr_data_path=self.temporary_directory.name,
            run_id='DEBUG-STABILITY-STAGING',
            trigger_reagent='sodium_borohydride',
            now=lambda: '2026-09-09T12:00:00+00:00',
            monotonic_clock=lambda: monotonic_time[0]
        )
        for wellname, activation_time in (
                ('autowell0C3.0', 10.0),
                ('autowell1C3.0', 25.0)):
            monotonic_time[0] = activation_time
            observer.record_trigger_transfer_dispatched(0, wellname, 12, 3)
            observer.confirm_trigger_transfer_completed(wellname)

        # At scan start 75, the 60 s window is closed for the first well but
        # still open for the second. Reader staging must not keep the first
        # well in the active-set layout merely because it was active earlier.
        eligible = observer.get_active_wells_within_observation_window(
            60,
            now_monotonic_s=75.0
        )
        self.assertEqual(
            [record['wellname'] for record in eligible],
            ['autowell1C3.0']
        )
        self.assertEqual(
            [record['wellname'] for record in observer.get_active_wells()],
            ['autowell0C3.0', 'autowell1C3.0']
        )

        with self.assertRaises(AutoStabilityObserverError):
            observer.record_raw_scan_skipped_expired(
                0,
                ['autowell0C3.0', 'autowell1C3.0'],
                'cadenced_active_set',
                60,
                75.0
            )

        skipped = observer.record_raw_scan_skipped_expired(
            0,
            ['autowell0C3.0', 'autowell1C3.0'],
            'cadenced_active_set',
            60,
            85.0
        )
        self.assertEqual(skipped['event_type'], 'raw_scan_skipped_expired')
        self.assertEqual(skipped['raw_scan_id'], '')
        self.assertEqual(
            self._manifest_rows()[-1]['active_wellnames'],
            'autowell0C3.0;autowell1C3.0'
        )

    def test_invalid_transition_cannot_create_a_false_active_well(self):
        with self.assertRaises(AutoStabilityObserverError):
            self.observer.confirm_trigger_transfer_completed('missing-well')
        with self.assertRaises(AutoStabilityObserverError):
            self.observer.reserve_raw_scan(0, 'missing-well')

        self.observer.record_trigger_transfer_dispatched(
            0, 'autowell0C2.0', 10.0, 18
        )
        with self.assertRaises(AutoStabilityObserverError):
            self.observer.reserve_raw_scan(0, 'autowell0C2.0')
        self.assertEqual(self.observer.get_active_wells(), [])

    def test_targeted_mix_provenance_requires_one_active_pending_intent(self):
        self.observer.record_trigger_transfer_dispatched(
            0, 'autowell0C2.0', 10.0, 18
        )
        self.observer.confirm_trigger_transfer_completed('autowell0C2.0')
        request = {
            'action_id': 'targeted-mix-001',
            'wellname': 'autowell0C2.0',
            'mix_volume_uL': 20.0,
            'cycle_count': 1
        }
        intent = self.observer.record_targeted_pipette_mix_intent(request, 0)
        duplicate_request = dict(request)
        duplicate_request['action_id'] = 'targeted-mix-duplicate'
        with self.assertRaisesRegex(AutoStabilityObserverError, 'already recorded'):
            self.observer.record_targeted_pipette_mix_intent(
                duplicate_request, 0
            )
        acknowledgement = self.observer.record_targeted_pipette_mix_acknowledged({
            'action_id': 'targeted-mix-001',
            'wellname': 'autowell0C2.0',
            'pipette_arm': 'right',
            'mix_volume_uL': 20.0,
            'cycle_count': 1,
            'tip_policy': 'dedicated_discarded',
            'completed_at_utc': '2026-09-09T10:00:07+00:00'
        })

        self.assertEqual(
            'targeted_pipette_mix_intent_recorded', intent['event_type']
        )
        self.assertEqual(
            'targeted_pipette_mix_acknowledged', acknowledgement['event_type']
        )
        self.assertEqual(
            'right', acknowledgement['targeted_mix_pipette_arm']
        )
        self.assertEqual(
            'targeted-mix-001',
            self._manifest_rows()[-1]['targeted_mix_action_id']
        )
        with self.assertRaises(AutoStabilityObserverError):
            self.observer.record_targeted_pipette_mix_acknowledged({
                'action_id': 'targeted-mix-001',
                'wellname': 'autowell0C2.0'
            })

    def test_stage13_identity_and_cross_batch_plan_are_dormant_and_explicit(self):
        monotonic_time = [10.0]
        observer = AutoStabilityObserver(
            pr_data_path=self.temporary_directory.name,
            run_id='DEBUG-STABILITY-STAGE13D',
            trigger_reagent='sodium_borohydride',
            now=lambda: '2026-10-02T12:00:00+00:00',
            monotonic_clock=lambda: monotonic_time[0]
        )
        for batch_number, wellname, reader_location in (
                (0, 'autowell0C1.0', 'A1'),
                (1, 'autowell1C1.0', 'B1')):
            observer.record_trigger_transfer_dispatched(
                batch_number, wellname, 20.0, batch_number + 1
            )
            observer.confirm_trigger_transfer_completed(wellname)
            observer.register_stage13_physical_identity(
                wellname, 2, 7, 4, reader_location
            )
            monotonic_time[0] += 5.0

        policy = {
            'decision_horizon_s': 30.0,
            'max_observation_window_s': 90.0,
            'adaptive_retirement_enabled': False,
            'plateau_min_tail_observation_count': 3,
            'plateau_consecutive_interval_count': 2,
            'plateau_max_absorbance_slope_per_s': 0.002,
        }
        plan = observer.plan_stage13_per_trigger_active_set(
            'autowell1C1.0', 20.0, policy, 0.10
        )

        self.assertEqual(plan['scan_wellnames'], [
            'autowell0C1.0', 'autowell1C1.0'
        ])
        self.assertEqual(plan['active_batch_numbers'], [0, 1])
        self.assertEqual(
            self._manifest_rows()[-1]['event_type'],
            'stage13_physical_identity_registered'
        )

        for batch_number, wellname in (
                (0, 'autowell0C1.0'),
                (1, 'autowell1C1.0')):
            action_id = 'targeted-mix-{}'.format(wellname)
            observer.record_targeted_pipette_mix_intent({
                'action_id': action_id,
                'wellname': wellname,
                'mix_volume_uL': 20.0,
                'cycle_count': 1
            }, batch_number)
            observer.record_targeted_pipette_mix_acknowledged({
                'action_id': action_id,
                'wellname': wellname,
                'pipette_arm': 'left',
                'mix_volume_uL': 20.0,
                'cycle_count': 1,
                'tip_policy': 'dedicated_discarded',
                'completed_at_utc': '2026-10-02T12:00:10+00:00'
            })

        event_count_before_plan = len(self._manifest_rows())
        post_mix_plan = observer.plan_stage13_post_mix_active_set(
            'autowell1C1.0', 20.0, policy, 0.10
        )
        self.assertTrue(post_mix_plan['targeted_mix_acknowledgement_required'])
        self.assertEqual(post_mix_plan['scan_wellnames'], [
            'autowell0C1.0', 'autowell1C1.0'
        ])
        self.assertEqual(post_mix_plan['targeted_mix_action_ids'], [
            'targeted-mix-autowell0C1.0',
            'targeted-mix-autowell1C1.0'
        ])
        self.assertEqual(event_count_before_plan, len(self._manifest_rows()))


if __name__ == '__main__':
    unittest.main()
