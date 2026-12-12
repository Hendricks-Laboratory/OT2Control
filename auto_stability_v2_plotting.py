'''Read-only visualisation of frozen live-v2 evidence and decision timing.'''

import copy
import datetime
import math
import os
import textwrap

import matplotlib.pyplot as plt


def _time(value):
    try:
        result = datetime.datetime.fromisoformat(str(value).replace('Z', '+00:00'))
        return result if result.utcoffset() is not None else None
    except (TypeError, ValueError):
        return None


def v2_plot_view(records):
    '''Copy records for display; never revise the measured or frozen evidence.'''
    view = copy.deepcopy(records)
    if view.get('stability_response_mode') != 'normalized_v2':
        return view
    try:
        horizon = float(view['spectral_evidence_decision_horizon_s'])
        if not math.isfinite(horizon) or horizon <= 0:
            raise ValueError('invalid decision horizon')
    except (KeyError, TypeError, ValueError):
        horizon = None
    statuses = {}
    frozen_qc = []
    for snapshot in (view.get('v2_frozen_snapshots') or {}).values():
        summary = snapshot.get('condition_summary') or {}
        statuses.update(summary.get('well_statuses') or {})
        frozen_qc.extend(copy.deepcopy(row) for row in
                         (snapshot.get('spectral_qc_by_well') or {}).values()
                         if isinstance(row, dict))
    for row in view.get('well_metrics', []) or []:
        row['status'] = statuses.get(row.get('wellname'), 'v2_snapshot_unavailable')
    groups = [view.get('trajectory_rows', [])]
    groups.append((view.get('raw_spectral_evidence') or {}).get('evidence_rows', []))
    for rows in groups:
        for row in rows or []:
            trigger = _time(row.get('trigger_completed_at_utc'))
            start = _time(row.get('scan_started_at_utc'))
            end = _time(row.get('scan_completed_at_utc'))
            original_eligible = str(row.get('metric_eligible_interval', '')).strip().lower() in ('true', '1')
            row['metric_eligible_interval'] = bool(
                original_eligible and horizon is not None and trigger and start and end
                and 0 <= (start - trigger).total_seconds()
                and start <= end and (end - trigger).total_seconds() <= horizon
            )
    # The ordinary report QC is derived over the final observation window.
    # Active-v2 figures and animation markers must use only the frozen QC
    # decisions actually associated with the model-facing snapshots.
    if isinstance(view.get('spectral_admissibility'), dict):
        view['spectral_admissibility']['per_well_rows'] = frozen_qc
    from auto_stability_dashboard import build_stability_dashboard_records
    view['dashboard_records'] = build_stability_dashboard_records(view)
    return view


def _finite(value):
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def write_v2_response_plot(records, output_dir):
    '''Display frozen well responses and actual condition training statuses.'''
    if records.get('stability_response_mode') != 'normalized_v2':
        return []
    snapshots = records.get('v2_frozen_snapshots') or {}
    audit = {str(row.get('condition_id')): row for row in
             (records.get('v2_training_audit') or []) if isinstance(row, dict)}
    ordered = sorted(snapshots.items())
    fig, ax = plt.subplots(figsize=(11, max(4.5, 1.4 * max(1, len(ordered)) + 2)))
    if not ordered:
        ax.text(.5, .5, 'No frozen v2 decision snapshots available',
                transform=ax.transAxes, ha='center', va='center')
        ax.set_yticks([])
    for index, (identity, snapshot) in enumerate(ordered):
        summary = snapshot.get('condition_summary') or {}
        wells = snapshot.get('expected_wells') or []
        responses = snapshot.get('well_responses') or {}
        statuses = summary.get('well_statuses') or {}
        for offset, well in enumerate(wells):
            response = responses.get(well) or {}
            rate = _finite(response.get('log_loss_rate_per_s'))
            status = statuses.get(well, 'status_unavailable')
            if rate is not None and rate > 0:
                ax.scatter(rate, index + (offset - (len(wells)-1)/2)*0.12,
                           color='#2563eb' if status == 'eligible' else '#9ca3af',
                           marker='o' if status == 'eligible' else 'x', zorder=3)
        mean = _finite(summary.get('mean_log_loss_rate_per_s'))
        if summary.get('status') == 'eligible' and mean is not None and mean > 0:
            # Keep the mean from obscuring a replicate with the same value.
            ax.scatter(mean, index + 0.25, marker='D', color='#111827', s=36, zorder=4)
        training = audit.get(identity, {})
        missing = snapshot.get('missing_wells') or {}
        reasons = ', '.join('{}: {}{}'.format(
            w, statuses.get(w, 'unavailable'),
            ' (' + str(missing[w]) + ')' if w in missing else '') for w in wells)
        variability = _finite(summary.get('replicate_log10_rate_sd'))
        variability_label = '{:.4g}'.format(variability) if variability is not None else 'unavailable'
        detail = '{}; training eligibility: {}{}; log10 SD: {}. {}'.format(
            summary.get('status', 'unavailable'), training.get('status', 'not_recorded'),
            (' (' + str(training['reason']) + ')') if training.get('reason') else '',
            variability_label, reasons)
        ax.text(1.02, index, textwrap.fill(detail, width=52),
            transform=ax.get_yaxis_transform(), va='center', fontsize=8)
    if ordered:
        ax.set_yticks(range(len(ordered)))
        ax.set_yticklabels(['Condition {} (batch {})'.format(
            str(identity).rsplit('|', 1)[-1], snapshot.get('batch_number', '?'))
            for identity, snapshot in ordered])
        ax.set_ylim(-0.5, len(ordered) - 0.5)
    ax.set_xlabel('Normalized post-peak log-loss rate k (1/s; lower is more stable)')
    fig.suptitle('Frozen v2 decision evidence — model: {}'.format(
        records.get('v2_model_status', 'not recorded')), fontsize=13)
    fig.text(.5, .89, 'Circles: eligible wells | crosses: excluded numeric wells | '
             'diamonds: eligible condition means', ha='center', fontsize=8)
    ax.grid(axis='x', alpha=.2)
    fig.subplots_adjust(left=.17, right=.55, top=.79, bottom=.16)
    directory = os.path.join(output_dir, 'v2_response')
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, 'stability_v2_frozen_response_final.png')
    try:
        fig.savefig(path, dpi=200, bbox_inches='tight')
    finally:
        plt.close(fig)
    return [path]
