'''Final reporting plot for monitor-only spectral-admissibility evidence.'''

from __future__ import division

import os

import matplotlib.pyplot as plt


def write_stability_spectral_admissibility_plot_suite(records, output_dir):
    '''Write one final, observational peak-location summary figure.'''
    qc_records = records.get('spectral_admissibility', {}) if isinstance(
        records, dict
    ) else {}
    rows = qc_records.get('per_well_rows', []) if isinstance(
        qc_records, dict
    ) else []
    if not rows:
        return []
    ordered_rows = sorted(rows, key=lambda row: str(row.get('wellname', '')))
    figure, axis = plt.subplots(figsize=(10.5, max(3.2, 0.62 * len(rows) + 1.8)))
    lower = ordered_rows[0].get('admissible_peak_min_nm')
    upper = ordered_rows[0].get('admissible_peak_max_nm')
    if lower is not None and upper is not None:
        axis.axvspan(lower, upper, color='#dcfce7', alpha=0.65,
                    label='Admissible λmax window')
        axis.axvline(lower, color='#15803d', linewidth=0.9)
        axis.axvline(upper, color='#15803d', linewidth=0.9)
    y_positions = list(range(len(ordered_rows)))
    statuses = []
    for row, y_position in zip(ordered_rows, y_positions):
        peak = row.get('dominant_peak_plateau_center_nm')
        passed = bool(row.get('spectral_qc_passed'))
        color = '#15803d' if passed else '#b91c1c'
        if peak is not None:
            axis.scatter([peak], [y_position], color=color, s=52, zorder=3)
        else:
            axis.scatter([], [])
        statuses.append(row.get('spectral_qc_status', ''))
    axis.set_yticks(y_positions)
    axis.set_yticklabels([
        '{} — {}'.format(row.get('wellname', '?'), status)
        for row, status in zip(ordered_rows, statuses)
    ], fontsize=8)
    axis.invert_yaxis()
    axis.set_xlabel('Dominant peak plateau centre (nm)')
    active_v2 = records.get('stability_response_mode') == 'normalized_v2'
    axis.set_title('Spectral-admissibility QC — {}'.format(
        'frozen v2 decision snapshot' if active_v2 else 'monitor-only snapshot'))
    axis.grid(axis='x', alpha=0.2)
    axis.text(
        0.0, -0.16,
        ('Frozen per-well QC is one requirement for v2 condition eligibility; '
         'passing does not prove nanocrystal identity.' if active_v2 else
         'Earliest fully decision-eligible observed spectrum per well. '
         'Pass/fail is audit evidence only; it does not gate this run.'),
        transform=axis.transAxes, fontsize=8, va='top'
    )
    figure.tight_layout()
    figure.subplots_adjust(bottom=0.21)
    output_path = os.path.join(
        output_dir, 'spectral_evidence',
        ('spectral_admissibility_v2_final.png' if active_v2 else
         'spectral_admissibility_monitor_only.png')
    )
    directory = os.path.dirname(output_path)
    if not os.path.isdir(directory):
        os.makedirs(directory)
    figure.savefig(output_path, dpi=180, bbox_inches='tight')
    plt.close(figure)
    return [output_path]
