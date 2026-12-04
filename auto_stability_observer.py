'''Controller-side audit state for Auto stability monitoring.

Stage 12B deliberately records only facts already observable from the normal
Auto execution path.  In particular, a transfer dispatch is *not* treated as
physical completion. The controller promotes a well to the active set only
after an explicitly recorded controller completion point. Stage 12C uses the
Pi's existing transfer ``ready`` acknowledgement for a per-well
controller-observed timing reference; the manifest records that limited but
auditable time basis rather than claiming a direct dispense timestamp.

This module has no robot, plate-reader, pandas, or optimizer dependencies so
its state transitions can be tested without laboratory hardware.
'''

import csv
import datetime
import math
import os
import tempfile
import time

from auto_stability_per_trigger import (
    AutoStabilityPerTriggerError,
    build_per_trigger_active_set,
    build_per_trigger_post_mix_active_set,
    normalize_physical_identity,
)


# Version 3 adds the logical-well -> physical-reader-location mapping used by
# Stage 12D to reload each immutable raw scan without guessing from a later
# plate state. Every manifest is run-local, so no in-place migration is needed.
# Version 4 adds structured targeted-pipette-mix provenance. Version 5 adds
# an explicit registered physical identity for the future Stage-13D
# cross-batch active-set contract. Version 6 records the batch identities
# represented by a cross-batch raw scan while retaining the newest batch as
# the scan's filename/audit anchor. Existing reporting readers ignore fields
# they do not need and continue to read older run-local manifests by name.
# Version 7 adds explicit fixed-horizon and maximum-window lifecycle events
# for cross-batch decision-snapshot auditability. Version 8 adds auditable
# raw-evidence adaptive retirement events; it never changes reader scheduling
# itself or substitutes synthetic debug evidence for a physical observation.
# Version 9 adds auditable pre-trigger mixing while keeping it separate from
# trigger completion, t0, and active-well membership.
STABILITY_OBSERVER_SCHEMA_VERSION = 9

ACTIVATION_STATUS_PENDING = 'pending_trigger_completion'
ACTIVATION_STATUS_ACTIVE = 'active'
ACTIVATION_STATUS_WINDOW_COMPLETE = 'observation_window_complete'


MANIFEST_COLUMNS = (
    'schema_version',
    'event_sequence',
    'event_type',
    'recorded_at_utc',
    'run_id',
    'batch_number',
    'wellname',
    'trigger_reagent',
    'transfer_volume_uL',
    'trigger_command_id',
    'activation_status',
    'trigger_transfer_dispatched_at_utc',
    'trigger_transfer_completion_observed_at_utc',
    'trigger_completion_time_basis',
    'trigger_completion_sequence',
    'targeted_mix_action_id',
    'targeted_mix_pipette_arm',
    'targeted_mix_volume_uL',
    'targeted_mix_cycle_count',
    'targeted_mix_tip_policy',
    'targeted_mix_acknowledged_at_utc',
    'mix_phase',
    'plate_generation',
    'plate_mapping_revision',
    'plate_deck_pos',
    'reader_location',
    'raw_scan_id',
    'raw_scan_basename',
    'raw_scan_relative_path',
    'active_wellnames',
    'active_batch_numbers',
    'active_well_locations',
    'observation_reason',
    'mixing_mode',
    'shake_duration_s',
    'shake_started_at_utc',
    'shake_completed_at_utc',
    'scan_started_at_utc',
    'scan_completed_at_utc',
    'scan_time_basis',
    'decision_horizon_s',
    'max_observation_window_s',
    'retirement_reason',
    'lifecycle_state',
    'plateau_post_peak_observation_count',
    'plateau_recent_interval_slopes_absorbance_per_s',
    'plateau_max_absorbance_slope_per_s',
    'notes',
)


class AutoStabilityObserverError(RuntimeError):
    '''Raised when an observer transition would make the audit trail invalid.'''


def _utc_now_string():
    '''Return an explicit, timezone-aware UTC timestamp for durable records.'''
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _safe_filename_component(value):
    '''Make a stable human-readable filename component without path traversal.'''
    text = str(value).strip()
    if not text:
        raise AutoStabilityObserverError('Filename component cannot be blank.')
    return ''.join(
        character if character.isalnum() or character in ('-', '_') else '_'
        for character in text
    )


class AutoStabilityObserver:
    '''Append-only stability manifest and active-completed-well registry.

    ``record_trigger_transfer_dispatched`` records a robot command as pending.
    ``confirm_trigger_transfer_completed`` is intentionally separate so a
    controller cannot confuse a socket dispatch timestamp with physical work.
    Stage 12C uses the same registry to schedule scans. Its raw scans are
    whole-active-set files rather than per-well files: one plate-reader file
    can contain many well trajectories, while each well remains separately
    timestamped in the manifest event that references that file.
    '''

    def __init__(
            self,
            pr_data_path,
            run_id,
            trigger_reagent,
            now=None,
            monotonic_clock=None):
        self.pr_data_path = os.path.abspath(str(pr_data_path))
        self.run_id = str(run_id).strip()
        self.trigger_reagent = str(trigger_reagent).strip()
        self._now = now or _utc_now_string
        self._monotonic_clock = monotonic_clock or time.monotonic
        self._event_sequence = 0
        self._scan_sequence = 0
        self._trigger_completion_sequence = 0
        self._active_wells = {}
        self._targeted_mix_actions = {}
        self._pretrigger_mix_actions = {}
        self._events = []

        if not self.run_id:
            raise AutoStabilityObserverError('run_id cannot be blank.')
        if not self.trigger_reagent:
            raise AutoStabilityObserverError(
                'trigger_reagent cannot be blank.'
            )

        self.stability_path = os.path.join(self.pr_data_path, 'stability')
        self.raw_scan_path = os.path.join(self.stability_path, 'raw_scans')
        self.manifest_path = os.path.join(
            self.pr_data_path,
            'auto_stability_scan_manifest.csv'
        )
        os.makedirs(self.raw_scan_path, exist_ok=True)
        self._append_event(
            'observer_initialized',
            notes=(
                'Stage-12 stability observer initialized. A valid active '
                'trigger completion may subsequently schedule a Stage-12C '
                'reader observation.'
            )
        )

    @staticmethod
    def _coerce_positive_volume(volume_uL):
        try:
            value = float(volume_uL)
        except (TypeError, ValueError):
            raise AutoStabilityObserverError(
                'Trigger transfer volume must be numeric.'
            )
        if not math.isfinite(value) or value <= 0:
            raise AutoStabilityObserverError(
                'Trigger transfer volume must be finite and greater than 0 uL.'
            )
        return value

    @staticmethod
    def _require_wellname(wellname):
        value = str(wellname).strip()
        if not value:
            raise AutoStabilityObserverError('wellname cannot be blank.')
        return value

    def _append_event(self, event_type, **values):
        self._event_sequence += 1
        event = {column: '' for column in MANIFEST_COLUMNS}
        event.update({
            'schema_version': STABILITY_OBSERVER_SCHEMA_VERSION,
            'event_sequence': self._event_sequence,
            'event_type': str(event_type),
            'recorded_at_utc': self._now(),
            'run_id': self.run_id,
            'trigger_reagent': self.trigger_reagent,
        })
        event.update(values)
        self._events.append(event)
        self._write_manifest()
        return dict(event)

    def _write_manifest(self):
        '''Atomically replace the CSV so an interruption cannot leave a half row.'''
        file_descriptor = None
        temporary_path = None
        try:
            file_descriptor, temporary_path = tempfile.mkstemp(
                prefix='.auto_stability_scan_manifest.',
                suffix='.tmp',
                dir=self.pr_data_path
            )
            with os.fdopen(file_descriptor, 'w', newline='', encoding='utf-8') as handle:
                file_descriptor = None
                writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
                writer.writeheader()
                writer.writerows(self._events)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, self.manifest_path)
            temporary_path = None
        except OSError as exc:
            raise AutoStabilityObserverError(
                'Could not atomically write stability manifest {}: {}.'.format(
                    self.manifest_path,
                    exc
                )
            )
        finally:
            if file_descriptor is not None:
                os.close(file_descriptor)
            if temporary_path is not None and os.path.exists(temporary_path):
                os.remove(temporary_path)

    def record_trigger_transfer_dispatched(
            self,
            batch_number,
            wellname,
            transfer_volume_uL,
            trigger_command_id):
        '''Record a sent trigger-transfer packet without claiming completion.'''
        wellname = self._require_wellname(wellname)
        if wellname in self._active_wells:
            raise AutoStabilityObserverError(
                'A stability trigger was already recorded for well {}.'.format(
                    wellname
                )
            )

        transfer_volume_uL = self._coerce_positive_volume(transfer_volume_uL)
        dispatched_at_utc = self._now()
        self._active_wells[wellname] = {
            'batch_number': int(batch_number),
            'wellname': wellname,
            'trigger_reagent': self.trigger_reagent,
            'transfer_volume_uL': transfer_volume_uL,
            'trigger_command_id': str(trigger_command_id),
            'activation_status': ACTIVATION_STATUS_PENDING,
            'trigger_transfer_dispatched_at_utc': dispatched_at_utc,
            'trigger_transfer_completion_observed_at_utc': None,
            'trigger_completion_time_basis': 'unconfirmed_dispatch',
            'trigger_completion_sequence': None,
            # Monotonic timing is intentionally in-memory only. Stage 10's
            # fail-closed interruption behavior does not resume a partially
            # observed trajectory, so it never needs to survive a restart.
            'activation_monotonic_s': None,
            'last_observation_monotonic_s': None,
            'last_scan_completed_monotonic_s': None,
            'observation_count': 0,
            'decision_horizon_recorded': False,
            # Physical identity is registered separately only by the future
            # Stage-13D scheduler after it has refreshed the reader mapping.
            # Stage-12 behavior deliberately does not depend on these fields.
            'plate_generation': None,
            'plate_mapping_revision': None,
            'deck_pos': None,
            'reader_location': None,
        }
        return self._append_event(
            'trigger_transfer_dispatched',
            batch_number=int(batch_number),
            wellname=wellname,
            transfer_volume_uL=transfer_volume_uL,
            trigger_command_id=str(trigger_command_id),
            activation_status=ACTIVATION_STATUS_PENDING,
            trigger_transfer_dispatched_at_utc=dispatched_at_utc,
            trigger_completion_time_basis='unconfirmed_dispatch',
            notes=(
                'Command was dispatched only. The well is not active until '
                'the controller records an explicit completion point.'
            )
        )

    def confirm_trigger_transfer_completed(
            self, wellname,
            completion_time_basis='controller_observed_save_ftp_barrier'):
        '''Promote a pending well after an explicit controller completion point.'''
        wellname = self._require_wellname(wellname)
        record = self._active_wells.get(wellname)
        if record is None:
            raise AutoStabilityObserverError(
                'No stability trigger is pending for well {}.'.format(wellname)
            )
        if record['activation_status'] != ACTIVATION_STATUS_PENDING:
            raise AutoStabilityObserverError(
                'Well {} is not awaiting trigger completion.'.format(wellname)
            )

        if completion_time_basis not in (
                'controller_observed_save_ftp_barrier',
                'controller_observed_transfer_ready'):
            raise AutoStabilityObserverError(
                'Unsupported trigger completion time basis: {}.'.format(
                    completion_time_basis
                )
            )

        completed_at_utc = self._now()
        self._trigger_completion_sequence += 1
        record['activation_status'] = ACTIVATION_STATUS_ACTIVE
        record['trigger_transfer_completion_observed_at_utc'] = completed_at_utc
        record['trigger_completion_time_basis'] = completion_time_basis
        record['trigger_completion_sequence'] = (
            self._trigger_completion_sequence
        )
        record['activation_monotonic_s'] = self._monotonic_clock()
        record['last_observation_monotonic_s'] = None
        record['last_scan_completed_monotonic_s'] = None
        record['observation_count'] = 0
        return self._append_event(
            'trigger_transfer_completed',
            batch_number=record['batch_number'],
            wellname=wellname,
            transfer_volume_uL=record['transfer_volume_uL'],
            trigger_command_id=record['trigger_command_id'],
            activation_status=ACTIVATION_STATUS_ACTIVE,
            trigger_transfer_dispatched_at_utc=(
                record['trigger_transfer_dispatched_at_utc']
            ),
            trigger_transfer_completion_observed_at_utc=completed_at_utc,
            trigger_completion_time_basis=completion_time_basis,
            trigger_completion_sequence=record['trigger_completion_sequence'],
            notes=(
                'The controller observed the configured completion point '
                'after the trigger command. This establishes a per-well '
                'timing reference before Stage 12C schedules any active-well '
                'observation.'
            )
        )

    def get_active_wells(self):
        '''Return the currently observable wells in trigger-completion order.'''
        return [
            dict(record)
            for record in self._active_wells.values()
            if record['activation_status'] == ACTIVATION_STATUS_ACTIVE
        ]

    def get_trigger_completed_wells(self, wellnames):
        '''Return durable completed-trigger records, including normal retirements.

        A maximum-window retirement stops *future reader observations*; it
        must not erase the completed trigger identity, timing reference, or
        decision-horizon provenance needed by the cross-batch scheduler.  A
        pending dispatch is deliberately not returned here, because it has no
        controller-observed completion time and therefore cannot support a
        decision snapshot.
        '''
        if isinstance(wellnames, str):
            wellnames = [wellnames]
        try:
            normalized_wellnames = [
                self._require_wellname(value) for value in wellnames
            ]
        except TypeError:
            raise AutoStabilityObserverError(
                'Completed trigger wellnames must be a wellname or an '
                'iterable of wellnames.'
            )
        if not normalized_wellnames:
            raise AutoStabilityObserverError(
                'At least one completed trigger well is required.'
            )
        if len(set(normalized_wellnames)) != len(normalized_wellnames):
            raise AutoStabilityObserverError(
                'Completed trigger wellnames cannot contain duplicates.'
            )

        records = []
        for wellname in normalized_wellnames:
            record = self._active_wells.get(wellname)
            if record is None:
                raise AutoStabilityObserverError(
                    'No stability trigger record exists for well {}.'.format(
                        wellname
                    )
                )
            if record['activation_status'] not in (
                    ACTIVATION_STATUS_ACTIVE,
                    ACTIVATION_STATUS_WINDOW_COMPLETE):
                raise AutoStabilityObserverError(
                    'Stability trigger for well {} has no completed '
                    'observation lifecycle.'.format(wellname)
                )
            if record['activation_monotonic_s'] is None:
                raise AutoStabilityObserverError(
                    'Completed stability trigger for well {} has no '
                    'monotonic activation time.'.format(wellname)
                )
            records.append(dict(record))
        return records

    def record_decision_horizons_reached(
            self, wellnames, decision_horizon_s, max_observation_window_s,
            now_monotonic_s=None):
        '''Durably record fixed-horizon readiness without retiring a well.

        This is a timing fact only. It neither evaluates spectral QC nor
        claims a model update; the controller later freezes those derived
        values from immutable reader files. A well remains active until its
        maximum window reaches a separately recorded retirement boundary.
        '''
        try:
            decision_horizon_s = float(decision_horizon_s)
            max_observation_window_s = float(max_observation_window_s)
        except (TypeError, ValueError):
            raise AutoStabilityObserverError(
                'Decision and maximum observation windows must be numeric.'
            )
        if (
                not math.isfinite(decision_horizon_s)
                or not math.isfinite(max_observation_window_s)
                or decision_horizon_s <= 0.0
                or max_observation_window_s < decision_horizon_s):
            raise AutoStabilityObserverError(
                'Decision and maximum observation windows are invalid.'
            )
        if now_monotonic_s is None:
            now_monotonic_s = self._monotonic_clock()
        try:
            now_monotonic_s = float(now_monotonic_s)
        except (TypeError, ValueError):
            raise AutoStabilityObserverError(
                'Decision-horizon time must be numeric.'
            )
        if not math.isfinite(now_monotonic_s):
            raise AutoStabilityObserverError(
                'Decision-horizon time must be finite.'
            )
        normalized_wellnames = [
            record['wellname']
            for record in self.get_trigger_completed_wells(wellnames)
        ]
        events = []
        for wellname in normalized_wellnames:
            record = self._active_wells[wellname]
            if now_monotonic_s < (
                    record['activation_monotonic_s'] + decision_horizon_s):
                raise AutoStabilityObserverError(
                    'Well {} has not reached the fixed decision horizon.'
                    .format(wellname)
                )
            if record['decision_horizon_recorded']:
                continue
            record['decision_horizon_recorded'] = True
            events.append(self._append_event(
                'decision_horizon_reached',
                batch_number=record['batch_number'],
                wellname=wellname,
                transfer_volume_uL=record['transfer_volume_uL'],
                trigger_command_id=record['trigger_command_id'],
                activation_status=record['activation_status'],
                trigger_completion_sequence=(
                    record['trigger_completion_sequence']
                ),
                plate_generation=record.get('plate_generation', ''),
                plate_mapping_revision=record.get(
                    'plate_mapping_revision', ''
                ),
                plate_deck_pos=record.get('deck_pos', ''),
                reader_location=record.get('reader_location', ''),
                decision_horizon_s=decision_horizon_s,
                max_observation_window_s=max_observation_window_s,
                notes=(
                    'Fixed decision horizon reached after {} recorded '
                    'stability scan(s). {}'.format(
                        record['observation_count'],
                        'The well remains active for audit-only observation '
                        'until a maximum-window retirement event.'
                        if record['activation_status'] == (
                            ACTIVATION_STATUS_ACTIVE
                        ) else
                        'The maximum observation window had already closed; '
                        'this event records decision readiness without '
                        'reactivating the well.'
                    )
                )
            ))
        return events

    def register_stage13_physical_identity(
            self,
            wellname,
            plate_generation,
            plate_mapping_revision,
            deck_pos,
            reader_location):
        '''Register one refreshed physical identity for a future Stage-13 scan.

        This records only a controller-resolved mapping; it does not move a
        plate, reserve a scan, send a Pi packet, or alter the Stage-12 active
        set. A later per-trigger scheduler must register every active well
        before it asks the strict cross-batch planner to scan them together.
        '''
        wellname = self._require_wellname(wellname)
        record = self._active_wells.get(wellname)
        if record is None or record['activation_status'] != ACTIVATION_STATUS_ACTIVE:
            raise AutoStabilityObserverError(
                'Physical identity requires an active completed trigger well: {}.'
                .format(wellname)
            )
        identity_record = {
            'plate_generation': plate_generation,
            'plate_mapping_revision': plate_mapping_revision,
            'deck_pos': deck_pos,
            'reader_location': reader_location,
        }
        try:
            identity = normalize_physical_identity(identity_record)
        except AutoStabilityPerTriggerError as exc:
            raise AutoStabilityObserverError(
                'Invalid Stage-13 physical identity for {}: {}.'.format(
                    wellname, exc
                )
            )
        # The planner's canonicalized identity is preferable to duplicating
        # parser rules here.
        record['plate_generation'] = identity['plate_generation']
        record['plate_mapping_revision'] = identity['plate_mapping_revision']
        record['deck_pos'] = identity['deck_pos']
        record['reader_location'] = identity['reader_location']
        return self._append_event(
            'stage13_physical_identity_registered',
            batch_number=record['batch_number'],
            wellname=wellname,
            activation_status=ACTIVATION_STATUS_ACTIVE,
            trigger_completion_sequence=record['trigger_completion_sequence'],
            plate_generation=record['plate_generation'],
            plate_mapping_revision=record['plate_mapping_revision'],
            plate_deck_pos=record['deck_pos'],
            reader_location=record['reader_location'],
            notes=(
                'Registered the refreshed logical-well to physical plate and '
                'reader identity for a future Stage-13 per-trigger scan. No '
                'reader reservation, plate motion, or robot command occurred.'
            )
        )

    def plan_stage13_per_trigger_active_set(
            self,
            triggering_wellname,
            now_monotonic_s,
            monitoring_policy,
            minimum_peak_absorbance,
            observations_by_well=None):
        '''Return a non-mutating cross-batch active-set plan for Stage 13D.

        The plan is deliberately not appended to the manifest yet: it is an
        in-memory decision boundary, and the later scheduler must first make
        lifecycle retirements durable and then reserve the actual raw scan.
        Keeping that sequence separate prevents this foundation from claiming
        an unperformed reader acquisition or changing Stage-12 behavior.
        '''
        try:
            return build_per_trigger_active_set(
                active_well_records=self.get_active_wells(),
                triggering_wellname=triggering_wellname,
                now_monotonic_s=now_monotonic_s,
                monitoring_policy=monitoring_policy,
                minimum_peak_absorbance=minimum_peak_absorbance,
                observations_by_well=observations_by_well,
            )
        except AutoStabilityPerTriggerError as exc:
            raise AutoStabilityObserverError(
                'Cannot build Stage-13 per-trigger active set: {}.'.format(exc)
            )

    def plan_stage13_post_mix_active_set(
            self,
            triggering_wellname,
            now_monotonic_s,
            monitoring_policy,
            minimum_peak_absorbance,
            observations_by_well=None):
        '''Return a future scan plan only after all active mixes are acknowledged.

        This is the Stage-13D-C pure planning boundary. It deliberately does
        not reserve a reader path, append a scan event, dispatch a Pi packet,
        or change ordinary Stage-12 behavior. The later runtime scheduler
        will call it after a Stage-13C acknowledged mix for the new well.
        '''
        try:
            return build_per_trigger_post_mix_active_set(
                active_well_records=self.get_active_wells(),
                triggering_wellname=triggering_wellname,
                now_monotonic_s=now_monotonic_s,
                monitoring_policy=monitoring_policy,
                minimum_peak_absorbance=minimum_peak_absorbance,
                acknowledged_mix_actions_by_well=(
                    self._get_acknowledged_targeted_mix_actions_by_well()
                ),
                observations_by_well=observations_by_well,
            )
        except AutoStabilityPerTriggerError as exc:
            raise AutoStabilityObserverError(
                'Cannot build Stage-13 post-mix active set: {}.'.format(exc)
            )

    def _get_acknowledged_targeted_mix_actions_by_well(self):
        '''Expose only one confirmed targeted-mix action per active well.'''
        actions_by_well = {}
        for action_id, action in self._targeted_mix_actions.items():
            if not action.get('acknowledged'):
                continue
            wellname = self._require_wellname(action.get('wellname'))
            active_record = self._active_wells.get(wellname)
            if (active_record is None
                    or active_record['activation_status']
                    != ACTIVATION_STATUS_ACTIVE):
                continue
            if wellname in actions_by_well:
                raise AutoStabilityObserverError(
                    'Multiple acknowledged targeted mixes exist for active '
                    'well {}.'.format(wellname)
                )
            actions_by_well[wellname] = {
                'action_id': action_id,
                'wellname': wellname,
                'batch_number': action.get('batch_number'),
                'acknowledged': True
            }
        return actions_by_well

    def record_targeted_pipette_mix_intent(self, request, batch_number):
        '''Durably record a future targeted-mix intent before Pi dispatch.

        The request is already validated at the controller contract boundary.
        This observer verifies only lifecycle facts it owns: the well must be
        active, associated with the same batch, and have at most one active
        mix action. This does not claim that the robot moved.
        '''
        if not isinstance(request, dict):
            raise AutoStabilityObserverError(
                'Targeted pipette-mix request must be a dictionary.'
            )
        wellname = self._require_wellname(request.get('wellname'))
        action_id = str(request.get('action_id', '')).strip()
        if not action_id:
            raise AutoStabilityObserverError(
                'Targeted pipette-mix action_id cannot be blank.'
            )
        record = self._active_wells.get(wellname)
        if record is None or record['activation_status'] != ACTIVATION_STATUS_ACTIVE:
            raise AutoStabilityObserverError(
                'Targeted pipette mix requires an active completed trigger '
                'well: {}.'.format(wellname)
            )
        if int(batch_number) != record['batch_number']:
            raise AutoStabilityObserverError(
                'Targeted pipette mix batch does not match active well {}.'
                .format(wellname)
            )
        if action_id in self._targeted_mix_actions:
            raise AutoStabilityObserverError(
                'Targeted pipette-mix action {} was already recorded.'
                .format(action_id)
            )
        if any(
                existing_action.get('wellname') == wellname
                for existing_action in self._targeted_mix_actions.values()):
            raise AutoStabilityObserverError(
                'Targeted pipette mix was already recorded for active well {}.'
                .format(wellname)
            )
        self._targeted_mix_actions[action_id] = {
            'wellname': wellname,
            'batch_number': int(batch_number),
            'acknowledged': False
        }
        return self._append_event(
            'targeted_pipette_mix_intent_recorded',
            batch_number=int(batch_number),
            wellname=wellname,
            activation_status=ACTIVATION_STATUS_ACTIVE,
            targeted_mix_action_id=action_id,
            targeted_mix_volume_uL=float(request['mix_volume_uL']),
            targeted_mix_cycle_count=int(request['cycle_count']),
            targeted_mix_tip_policy='dedicated_discarded',
            mix_phase='posttrigger',
            notes=(
                'Controller recorded an exact targeted-pipette-mix intent '
                'before dispatch. No acknowledgement or robot motion is '
                'claimed by this manifest event.'
            )
        )

    def record_targeted_pipette_mix_acknowledged(self, acknowledgement):
        '''Record one validated successful Pi acknowledgement for an intent.'''
        if not isinstance(acknowledgement, dict):
            raise AutoStabilityObserverError(
                'Targeted pipette-mix acknowledgement must be a dictionary.'
            )
        action_id = str(acknowledgement.get('action_id', '')).strip()
        action = self._targeted_mix_actions.get(action_id)
        if action is None or action['acknowledged']:
            raise AutoStabilityObserverError(
                'Targeted pipette-mix acknowledgement has no pending intent.'
            )
        wellname = self._require_wellname(acknowledgement.get('wellname'))
        if wellname != action['wellname']:
            raise AutoStabilityObserverError(
                'Targeted pipette-mix acknowledgement changed its well.'
            )
        action['acknowledged'] = True
        return self._append_event(
            'targeted_pipette_mix_acknowledged',
            batch_number=action['batch_number'],
            wellname=wellname,
            activation_status=ACTIVATION_STATUS_ACTIVE,
            targeted_mix_action_id=action_id,
            targeted_mix_pipette_arm=str(acknowledgement['pipette_arm']),
            targeted_mix_volume_uL=float(acknowledgement['mix_volume_uL']),
            targeted_mix_cycle_count=int(acknowledgement['cycle_count']),
            targeted_mix_tip_policy=str(acknowledgement['tip_policy']),
            targeted_mix_acknowledged_at_utc=str(
                acknowledgement['completed_at_utc']
            ),
            mix_phase='posttrigger',
            notes=(
                'Pi acknowledged completion of the exact targeted mix. The '
                'acknowledgement timestamps and dedicated-tip policy are '
                'recorded without inferring a dispense-level timestamp.'
            )
        )

    def record_pretrigger_pipette_mix_intent(self, request, batch_number):
        '''Record one pre-trigger mix intent without activating a stability well.'''
        if not isinstance(request, dict):
            raise AutoStabilityObserverError(
                'Pre-trigger pipette-mix request must be a dictionary.'
            )
        wellname = self._require_wellname(request.get('wellname'))
        action_id = str(request.get('action_id', '')).strip()
        if not action_id:
            raise AutoStabilityObserverError(
                'Pre-trigger pipette-mix action_id cannot be blank.'
            )
        if wellname in self._active_wells:
            raise AutoStabilityObserverError(
                'Pre-trigger pipette mix must precede trigger dispatch for {}.'
                .format(wellname)
            )
        if action_id in self._pretrigger_mix_actions:
            raise AutoStabilityObserverError(
                'Pre-trigger pipette-mix action {} was already recorded.'
                .format(action_id)
            )
        if any(
                action.get('wellname') == wellname
                for action in self._pretrigger_mix_actions.values()):
            raise AutoStabilityObserverError(
                'Pre-trigger pipette mix was already recorded for {}.'
                .format(wellname)
            )
        self._pretrigger_mix_actions[action_id] = {
            'wellname': wellname,
            'batch_number': int(batch_number),
            'acknowledged': False
        }
        return self._append_event(
            'pretrigger_pipette_mix_intent_recorded',
            batch_number=int(batch_number),
            wellname=wellname,
            activation_status=ACTIVATION_STATUS_PENDING,
            targeted_mix_action_id=action_id,
            targeted_mix_volume_uL=float(request['mix_volume_uL']),
            targeted_mix_cycle_count=int(request['cycle_count']),
            targeted_mix_tip_policy='dedicated_discarded',
            mix_phase='pretrigger',
            notes=(
                'Controller recorded an exact pre-trigger pipette-mix intent '
                'before dispatch. The configured trigger remains absent; no '
                't0, activation, or reader observation is claimed.'
            )
        )

    def record_pretrigger_pipette_mix_acknowledged(self, acknowledgement):
        '''Record a pre-trigger acknowledgement without changing trigger state.'''
        if not isinstance(acknowledgement, dict):
            raise AutoStabilityObserverError(
                'Pre-trigger pipette-mix acknowledgement must be a dictionary.'
            )
        action_id = str(acknowledgement.get('action_id', '')).strip()
        action = self._pretrigger_mix_actions.get(action_id)
        if action is None or action['acknowledged']:
            raise AutoStabilityObserverError(
                'Pre-trigger pipette-mix acknowledgement has no pending intent.'
            )
        wellname = self._require_wellname(acknowledgement.get('wellname'))
        if wellname != action['wellname']:
            raise AutoStabilityObserverError(
                'Pre-trigger pipette-mix acknowledgement changed its well.'
            )
        if wellname in self._active_wells:
            raise AutoStabilityObserverError(
                'Pre-trigger acknowledgement arrived after trigger dispatch '
                'for {}.'.format(wellname)
            )
        action['acknowledged'] = True
        return self._append_event(
            'pretrigger_pipette_mix_acknowledged',
            batch_number=action['batch_number'],
            wellname=wellname,
            activation_status=ACTIVATION_STATUS_PENDING,
            targeted_mix_action_id=action_id,
            targeted_mix_pipette_arm=str(acknowledgement['pipette_arm']),
            targeted_mix_volume_uL=float(acknowledgement['mix_volume_uL']),
            targeted_mix_cycle_count=int(acknowledgement['cycle_count']),
            targeted_mix_tip_policy=str(acknowledgement['tip_policy']),
            targeted_mix_acknowledged_at_utc=str(
                acknowledgement['completed_at_utc']
            ),
            mix_phase='pretrigger',
            notes=(
                'Pi acknowledged completion of the exact pre-trigger mix. '
                'The configured trigger remains undispatched, so this event '
                'does not establish t0 or active-well membership.'
            )
        )

    def get_active_wells_within_observation_window(
            self, observation_window_s, now_monotonic_s=None):
        '''Return active wells whose window remains open at reader-scan start.

        A plate-reader acquisition has a measurable interval, not an invented
        per-well instantaneous timestamp.  Stage 12C therefore uses the
        controller's ``run_protocol`` start boundary as the eligibility
        decision and retains both reader interval endpoints in the manifest.
        This helper is intentionally non-mutating: the scheduler separately
        records expired windows after reader access has been released.
        '''
        try:
            observation_window_s = float(observation_window_s)
        except (TypeError, ValueError):
            raise AutoStabilityObserverError(
                'Observation window must be numeric.'
            )
        if not math.isfinite(observation_window_s) or observation_window_s <= 0:
            raise AutoStabilityObserverError(
                'Observation window must be finite and positive.'
            )
        if now_monotonic_s is None:
            now_monotonic_s = self._monotonic_clock()
        try:
            now_monotonic_s = float(now_monotonic_s)
        except (TypeError, ValueError):
            raise AutoStabilityObserverError(
                'Observation time must be numeric.'
            )
        if not math.isfinite(now_monotonic_s):
            raise AutoStabilityObserverError(
                'Observation time must be finite.'
            )

        eligible_records = []
        for record in self.get_active_wells():
            activation_time = record['activation_monotonic_s']
            if activation_time is None:
                raise AutoStabilityObserverError(
                    'Active well {} has no monotonic activation time.'.format(
                        record['wellname']
                    )
                )
            if now_monotonic_s < activation_time + observation_window_s:
                eligible_records.append(record)
        return eligible_records

    def record_raw_scan_skipped_expired(
            self,
            batch_number,
            wellnames,
            observation_reason,
            observation_window_s,
            now_monotonic_s):
        '''Record why reader staging produced no in-window raw measurement.'''
        wellnames = self._normalize_active_wellnames(wellnames)
        batch_number = int(batch_number)
        for wellname in wellnames:
            if self._active_wells[wellname]['batch_number'] != batch_number:
                raise AutoStabilityObserverError(
                    'Skipped raw-scan batch {} does not match active well {}.'
                    .format(batch_number, wellname)
                )
        observation_reason = str(observation_reason).strip()
        if not observation_reason:
            raise AutoStabilityObserverError(
                'observation_reason cannot be blank.'
            )
        remaining_records = self.get_active_wells_within_observation_window(
            observation_window_s,
            now_monotonic_s=now_monotonic_s
        )
        if remaining_records:
            raise AutoStabilityObserverError(
                'A raw stability scan cannot be marked skipped as expired '
                'while an active well remains in-window.'
            )
        return self._append_event(
            'raw_scan_skipped_expired',
            batch_number=batch_number,
            wellname='__active_set__',
            activation_status=ACTIVATION_STATUS_ACTIVE,
            active_wellnames=';'.join(wellnames),
            observation_reason=observation_reason,
            scan_time_basis='reader_scan_start_window_eligibility',
            notes=(
                'No raw stability scan was reserved or run because reader '
                'staging reached the scan-start boundary after every '
                'candidate well\'s configured observation window had closed.'
            )
        )

    def _normalize_active_wellnames(self, wellnames):
        if isinstance(wellnames, str):
            wellnames = [wellnames]
        try:
            normalized = [self._require_wellname(value) for value in wellnames]
        except TypeError:
            raise AutoStabilityObserverError(
                'Active wellnames must be a wellname or an iterable of wellnames.'
            )
        if not normalized:
            raise AutoStabilityObserverError(
                'At least one active well is required for a stability scan.'
            )
        if len(set(normalized)) != len(normalized):
            raise AutoStabilityObserverError(
                'A stability scan cannot list the same well more than once.'
            )
        for wellname in normalized:
            record = self._active_wells.get(wellname)
            if record is None or record['activation_status'] != ACTIVATION_STATUS_ACTIVE:
                raise AutoStabilityObserverError(
                    'Stability scans can include only active wells: {}.'.format(
                        wellname
                    )
                )
        return normalized

    @staticmethod
    def _normalize_active_well_locations(wellnames, reader_locations):
        '''Serialize one explicit logical-well -> reader-location mapping.

        The Stage-12C scan layout is positional.  Persisting the resolved
        physical locations at reservation time prevents Stage 12D from
        attempting to reconstruct a historical layout after a plate swap.
        Older direct callers may omit the optional mapping; that remains
        backward compatible but is deliberately blank/auditable rather than
        guessed later.
        '''
        if reader_locations is None:
            return ''
        if isinstance(reader_locations, str):
            reader_locations = [reader_locations]
        try:
            locations = [str(value).strip() for value in reader_locations]
        except TypeError:
            raise AutoStabilityObserverError(
                'Reader locations must be an iterable matching active wells.'
            )
        if len(locations) != len(wellnames) or any(not value for value in locations):
            raise AutoStabilityObserverError(
                'Reader locations must contain one nonblank coordinate for '
                'each active well.'
            )
        if len(set(locations)) != len(locations):
            raise AutoStabilityObserverError(
                'A stability scan cannot map two active wells to one reader '
                'location.'
            )
        return ';'.join(
            '{}={}'.format(wellname, location)
            for wellname, location in zip(wellnames, locations)
        )

    def reserve_raw_scan(self, batch_number, wellnames, reader_locations=None):
        '''Reserve one unique, unmerged raw path for an active-well scan.

        This method only writes a manifest entry. It does not create a scan
        file, invoke the reader, or alter ordinary reader callbacks.  The
        later Stage 12C reader call writes one file for the full active set.
        '''
        wellnames = self._normalize_active_wellnames(wellnames)
        active_well_locations = self._normalize_active_well_locations(
            wellnames, reader_locations
        )
        batch_number = int(batch_number)
        records = [self._active_wells[wellname] for wellname in wellnames]
        active_batch_numbers = sorted({
            int(record['batch_number']) for record in records
        })
        # A cross-batch observation is anchored to the newest represented
        # batch, which is the only batch that can have caused this scan. This
        # retains a deterministic filename and rejects a stale caller that
        # tries to describe an older scan as if it represented newer wells.
        if batch_number != active_batch_numbers[-1]:
            raise AutoStabilityObserverError(
                'Raw-scan anchor batch {} must equal the newest active '
                'well batch {}.'.format(batch_number, active_batch_numbers[-1])
            )

        self._scan_sequence += 1
        scan_id = '{:04d}'.format(self._scan_sequence)
        basename = 'stability_batch_{:03d}_active_set_scan_{}'.format(
            batch_number,
            scan_id
        )
        relative_path = os.path.join(
            'stability',
            'raw_scans',
            basename + '.csv'
        )
        return self._append_event(
            'raw_scan_reserved',
            batch_number=batch_number,
            wellname='__active_set__',
            activation_status=ACTIVATION_STATUS_ACTIVE,
            raw_scan_id=scan_id,
            raw_scan_basename=basename,
            raw_scan_relative_path=relative_path,
            active_wellnames=';'.join(wellnames),
            active_batch_numbers=';'.join(
                str(number) for number in active_batch_numbers
            ),
            active_well_locations=active_well_locations,
            notes=(
                'Reserved for one unmerged active-well raw scan anchored to '
                'the newest represented batch. The reader has not yet been '
                'invoked.'
            )
        )

    def record_raw_scan_completed(
            self,
            reservation,
            scan_started_at_utc,
            scan_completed_at_utc,
            scan_started_monotonic_s,
            scan_completed_monotonic_s=None,
            observation_reason=None,
            mixing_mode='none',
            shake_duration_s=0.0,
            shake_started_at_utc=None,
            shake_completed_at_utc=None):
        '''Record one durable active-set observation after its raw file exists.'''
        if not isinstance(reservation, dict):
            raise AutoStabilityObserverError(
                'Raw-scan reservation must be the manifest event dictionary.'
            )
        if reservation.get('event_type') != 'raw_scan_reserved':
            raise AutoStabilityObserverError(
                'Only a raw_scan_reserved event can be completed.'
            )
        wellnames = self._normalize_active_wellnames(
            reservation.get('active_wellnames', '').split(';')
        )
        try:
            scan_started_monotonic_s = float(scan_started_monotonic_s)
        except (TypeError, ValueError):
            raise AutoStabilityObserverError(
                'scan_started_monotonic_s must be numeric.'
            )
        if not math.isfinite(scan_started_monotonic_s):
            raise AutoStabilityObserverError(
                'scan_started_monotonic_s must be finite.'
            )
        if scan_completed_monotonic_s is None:
            scan_completed_monotonic_s = scan_started_monotonic_s
        try:
            scan_completed_monotonic_s = float(scan_completed_monotonic_s)
        except (TypeError, ValueError):
            raise AutoStabilityObserverError(
                'scan_completed_monotonic_s must be numeric.'
            )
        if (
                not math.isfinite(scan_completed_monotonic_s)
                or scan_completed_monotonic_s < scan_started_monotonic_s):
            raise AutoStabilityObserverError(
                'scan_completed_monotonic_s must be finite and no earlier '
                'than scan_started_monotonic_s.'
            )
        try:
            shake_duration_s = float(shake_duration_s)
        except (TypeError, ValueError):
            raise AutoStabilityObserverError(
                'shake_duration_s must be numeric.'
            )
        if not math.isfinite(shake_duration_s) or shake_duration_s < 0:
            raise AutoStabilityObserverError(
                'shake_duration_s must be finite and nonnegative.'
            )
        mixing_mode = str(mixing_mode).strip() or 'none'
        observation_reason = str(observation_reason).strip()
        if not observation_reason:
            raise AutoStabilityObserverError(
                'observation_reason cannot be blank.'
            )
        if shake_duration_s > 0 and mixing_mode == 'none':
            raise AutoStabilityObserverError(
                'A positive shake duration requires a mixing mode.'
            )

        for wellname in wellnames:
            record = self._active_wells[wellname]
            record['last_observation_monotonic_s'] = scan_started_monotonic_s
            record['last_scan_completed_monotonic_s'] = (
                scan_completed_monotonic_s
            )
            record['observation_count'] += 1

        return self._append_event(
            'raw_scan_completed',
            batch_number=reservation['batch_number'],
            wellname='__active_set__',
            activation_status=ACTIVATION_STATUS_ACTIVE,
            raw_scan_id=reservation['raw_scan_id'],
            raw_scan_basename=reservation['raw_scan_basename'],
            raw_scan_relative_path=reservation['raw_scan_relative_path'],
            active_wellnames=';'.join(wellnames),
            active_batch_numbers=reservation.get('active_batch_numbers', ''),
            active_well_locations=reservation.get('active_well_locations', ''),
            observation_reason=observation_reason,
            mixing_mode=mixing_mode,
            shake_duration_s=shake_duration_s,
            shake_started_at_utc=(
                '' if shake_started_at_utc is None else str(shake_started_at_utc)
            ),
            shake_completed_at_utc=(
                '' if shake_completed_at_utc is None else str(shake_completed_at_utc)
            ),
            scan_started_at_utc=str(scan_started_at_utc),
            scan_completed_at_utc=str(scan_completed_at_utc),
            scan_time_basis=(
                'controller_plate_reader_run_protocol_interval'
            ),
            notes=(
                'Unmerged active-well scan completed and its raw file was '
                'moved into the stability raw-scan directory. Mixing and '
                'reader timing fields describe this exact observation.'
            )
        )

    def get_next_cadence_deadline(
            self, observation_window_s, scan_interval_s):
        '''Return the next in-window cadence deadline, or ``None`` if absent.'''
        try:
            observation_window_s = float(observation_window_s)
            scan_interval_s = float(scan_interval_s)
        except (TypeError, ValueError):
            raise AutoStabilityObserverError(
                'Observation window and cadence interval must be numeric.'
            )
        if observation_window_s <= 0 or scan_interval_s <= 0:
            raise AutoStabilityObserverError(
                'Observation window and cadence interval must be positive.'
            )

        deadlines = []
        for record in self.get_active_wells():
            activation_time = record['activation_monotonic_s']
            last_observation = record['last_observation_monotonic_s']
            if activation_time is None:
                raise AutoStabilityObserverError(
                    'Active well {} has no monotonic activation time.'.format(
                        record['wellname']
                    )
                )
            window_end = activation_time + observation_window_s
            if last_observation is None:
                deadlines.append(activation_time)
                continue
            # Cadence begins after reader completion, not reader start. A
            # slow shake/read therefore cannot cause an immediate catch-up
            # scan that would repeatedly perturb the plate without spacing.
            last_completed = record['last_scan_completed_monotonic_s']
            if last_completed is None:
                last_completed = last_observation
            next_deadline = last_completed + scan_interval_s
            # Do not start a scan after the bounded window solely to meet a
            # cadence. A scan triggered by another currently active well may
            # still add an earlier valid observation for this well.
            if next_deadline < window_end:
                deadlines.append(next_deadline)
        return min(deadlines) if deadlines else None

    def get_next_window_expiration_deadline(self, observation_window_s):
        '''Return the earliest remaining active observation-window endpoint.'''
        try:
            observation_window_s = float(observation_window_s)
        except (TypeError, ValueError):
            raise AutoStabilityObserverError(
                'Observation window must be numeric.'
            )
        if observation_window_s <= 0:
            raise AutoStabilityObserverError(
                'Observation window must be positive.'
            )
        deadlines = []
        for record in self.get_active_wells():
            activation_time = record['activation_monotonic_s']
            if activation_time is None:
                raise AutoStabilityObserverError(
                    'Active well {} has no monotonic activation time.'.format(
                        record['wellname']
                    )
                )
            deadlines.append(activation_time + observation_window_s)
        return min(deadlines) if deadlines else None

    def complete_expired_observation_windows(
            self, observation_window_s, now_monotonic_s=None):
        '''Mark bounded windows complete without pretending an extra scan occurred.'''
        try:
            observation_window_s = float(observation_window_s)
        except (TypeError, ValueError):
            raise AutoStabilityObserverError(
                'Observation window must be numeric.'
            )
        if observation_window_s <= 0:
            raise AutoStabilityObserverError(
                'Observation window must be positive.'
            )
        if now_monotonic_s is None:
            now_monotonic_s = self._monotonic_clock()
        completed = []
        for record in list(self._active_wells.values()):
            if record['activation_status'] != ACTIVATION_STATUS_ACTIVE:
                continue
            if now_monotonic_s < (
                    record['activation_monotonic_s'] + observation_window_s):
                continue
            record['activation_status'] = ACTIVATION_STATUS_WINDOW_COMPLETE
            completed.append(record['wellname'])
            self._append_event(
                'observation_window_completed',
                batch_number=record['batch_number'],
                wellname=record['wellname'],
                transfer_volume_uL=record['transfer_volume_uL'],
                trigger_command_id=record['trigger_command_id'],
                activation_status=ACTIVATION_STATUS_WINDOW_COMPLETE,
                trigger_transfer_dispatched_at_utc=(
                    record['trigger_transfer_dispatched_at_utc']
                ),
                trigger_transfer_completion_observed_at_utc=(
                    record['trigger_transfer_completion_observed_at_utc']
                ),
                trigger_completion_time_basis=(
                    record['trigger_completion_time_basis']
                ),
                plate_generation=record.get('plate_generation', ''),
                plate_mapping_revision=record.get(
                    'plate_mapping_revision', ''
                ),
                plate_deck_pos=record.get('deck_pos', ''),
                reader_location=record.get('reader_location', ''),
                notes=(
                    'Configured maximum stability observation window elapsed '
                    'after {} '
                    'recorded stability scan(s). No additional scan was '
                    'invented at the window boundary.'.format(
                        record['observation_count']
                    )
                ),
                max_observation_window_s=observation_window_s,
                retirement_reason='maximum_observation_window_expired'
            )
        return completed

    def record_adaptive_lifecycle_retirements(
            self, lifecycle_records, monitoring_policy):
        '''Durably retire only controller-evaluated adaptive terminal wells.

        The controller supplies lifecycle results derived from immutable,
        blank-corrected raw reader files. This observer intentionally refuses
        maximum-window retirement here because the established
        ``complete_expired_observation_windows`` path owns that boundary.
        Thus an unavailable raw file can only leave a well active until the
        maximum window; it cannot create a speculative early retirement.
        '''
        if not isinstance(lifecycle_records, dict):
            raise AutoStabilityObserverError(
                'Adaptive lifecycle records must be a dictionary by wellname.'
            )
        if not isinstance(monitoring_policy, dict):
            raise AutoStabilityObserverError(
                'Adaptive monitoring policy must be a dictionary.'
            )
        if monitoring_policy.get('adaptive_retirement_enabled') is not True:
            return []
        events = []
        for wellname, lifecycle in lifecycle_records.items():
            wellname = self._require_wellname(wellname)
            record = self._active_wells.get(wellname)
            if record is None or record['activation_status'] != ACTIVATION_STATUS_ACTIVE:
                raise AutoStabilityObserverError(
                    'Adaptive retirement requires an active completed well: {}.'
                    .format(wellname)
                )
            if not isinstance(lifecycle, dict) or lifecycle.get('retired') is not True:
                continue
            retirement_reason = lifecycle.get('retirement_reason')
            if retirement_reason not in (
                    'plateau_confirmed', 'terminal_low_signal'):
                raise AutoStabilityObserverError(
                    'Adaptive retirement for {} has unsupported reason {!r}.'
                    .format(wellname, retirement_reason)
                )
            if lifecycle.get('decision_ready') is not True:
                raise AutoStabilityObserverError(
                    'Adaptive retirement for {} is not decision-ready.'
                    .format(wellname)
                )
            plateau = lifecycle.get('plateau') or {}
            record['activation_status'] = ACTIVATION_STATUS_WINDOW_COMPLETE
            event_type = (
                'observation_plateau_confirmed'
                if retirement_reason == 'plateau_confirmed'
                else 'observation_terminal_qc_excluded'
            )
            events.append(self._append_event(
                event_type,
                batch_number=record['batch_number'],
                wellname=wellname,
                transfer_volume_uL=record['transfer_volume_uL'],
                trigger_command_id=record['trigger_command_id'],
                activation_status=ACTIVATION_STATUS_WINDOW_COMPLETE,
                trigger_completion_sequence=(
                    record['trigger_completion_sequence']
                ),
                plate_generation=record.get('plate_generation', ''),
                plate_mapping_revision=record.get(
                    'plate_mapping_revision', ''
                ),
                plate_deck_pos=record.get('deck_pos', ''),
                reader_location=record.get('reader_location', ''),
                decision_horizon_s=monitoring_policy['decision_horizon_s'],
                max_observation_window_s=(
                    monitoring_policy['max_observation_window_s']
                ),
                retirement_reason=retirement_reason,
                lifecycle_state=lifecycle.get('state', ''),
                plateau_post_peak_observation_count=plateau.get(
                    'post_peak_observation_count', ''
                ),
                plateau_recent_interval_slopes_absorbance_per_s=';'.join(
                    str(value) for value in plateau.get(
                        'recent_interval_slopes_absorbance_per_s', []
                    )
                ),
                plateau_max_absorbance_slope_per_s=monitoring_policy[
                    'plateau_max_absorbance_slope_per_s'
                ],
                notes=(
                    'Adaptive retirement was derived from immutable '
                    'blank-corrected raw reader evidence after the fixed '
                    'decision horizon and before the maximum observation '
                    'window. Recorded stability scan count: {}.'
                    .format(record['observation_count'])
                )
            ))
        return events
