'''Offline animated views of observed optical-stability spectral evidence.

The writer consumes only finalized reporting records.  It cannot communicate
with a robot or reader, alter model-facing evidence, or fabricate/resample a
spectrum.  Each difference trace uses only wavelengths observed exactly in
both the current and baseline reader scans.
'''

from __future__ import division

import csv
import math
import os
import re

import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter

from auto_stability_plotting import _build_spectral_evidence_plot_data


SPECTRAL_ANIMATION_SUITE_VERSION = 1
_GIF_FPS = 2
_GIF_DPI = 110


def _safe_filename_component(value):
    '''Return a stable filename component without changing the source identity.'''
    normalized = re.sub(r'[^A-Za-z0-9._-]+', '_', str(value).strip())
    return normalized.strip('._') or 'unnamed_well'


def _padded_limits(values, fractional_padding=0.06, minimum_padding=0.02):
    '''Return fixed, finite axis limits that cannot create frame-to-frame drift.'''
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        return (0.0, 1.0)
    lower = min(finite)
    upper = max(finite)
    extent = upper - lower
    padding = max(abs(extent) * fractional_padding, minimum_padding)
    if extent == 0.0:
        padding = max(abs(lower) * fractional_padding, minimum_padding)
    return (lower - padding, upper + padding)


def _exact_difference_points(baseline_points, current_points):
    '''Return current-minus-baseline values only on exact shared wavelengths.'''
    baseline = {float(wavelength): float(absorbance)
                for wavelength, absorbance in baseline_points}
    current = {float(wavelength): float(absorbance)
               for wavelength, absorbance in current_points}
    shared_wavelengths = sorted(set(baseline).intersection(current))
    if not shared_wavelengths:
        return [], 'no_exact_shared_wavelengths'
    return [
        (wavelength, current[wavelength] - baseline[wavelength])
        for wavelength in shared_wavelengths
    ], 'exact_shared_wavelengths'


def _frame_manifest_rows(wellname, rows, animation_path, qc_rows_by_pair):
    '''Build auditable frame metadata without altering raw evidence rows.'''
    baseline = rows[0]
    baseline_scan_id = str(baseline.get('raw_scan_id', '')).strip()
    manifest_rows = []
    for frame_index, row in enumerate(rows, 1):
        difference_points, difference_status = _exact_difference_points(
            baseline['_points'], row['_points']
        )
        qc_row = qc_rows_by_pair.get((
            wellname, str(row.get('raw_scan_id', '')).strip()
        ), {})
        manifest_rows.append({
            'wellname': wellname,
            'frame_index': frame_index,
            'frame_count': len(rows),
            'raw_scan_id': str(row.get('raw_scan_id', '')).strip(),
            'elapsed_s_from_trigger_to_scan_start': row['_elapsed_s'],
            'reader_location': str(row.get('reader_location', '')).strip(),
            'metric_eligible_interval': bool(row['_eligible']),
            'baseline_raw_scan_id': baseline_scan_id,
            'difference_status': difference_status,
            'difference_point_count': len(difference_points),
            'is_spectral_qc_snapshot': bool(qc_row),
            'spectral_qc_status': qc_row.get('spectral_qc_status', ''),
            'spectral_qc_passed': qc_row.get('spectral_qc_passed', ''),
            'animation_path': animation_path,
        })
    return manifest_rows


def _render_well_animation(
        wellname, rows, output_path, debug_companion_active, qc_rows_by_pair):
    '''Render one paired raw-overlay and exact-difference GIF for one well.'''
    all_wavelengths = [
        wavelength for row in rows for wavelength, unused_absorbance in row['_points']
    ]
    all_absorbance = [
        absorbance for row in rows for unused_wavelength, absorbance in row['_points']
    ]
    baseline = rows[0]
    all_differences = []
    for row in rows:
        difference_points, unused_status = _exact_difference_points(
            baseline['_points'], row['_points']
        )
        all_differences.extend(value for unused_wavelength, value in difference_points)
    wavelength_limits = _padded_limits(all_wavelengths, minimum_padding=2.0)
    absorbance_limits = _padded_limits(all_absorbance, minimum_padding=0.02)
    difference_extent = max([abs(value) for value in all_differences] or [0.0])
    difference_extent = max(difference_extent * 1.08, 0.02)

    figure, axes = plt.subplots(1, 2, figsize=(12, 5.4), squeeze=False)
    raw_axis, difference_axis = axes[0]
    baseline_scan_id = str(baseline.get('raw_scan_id', '')).strip()
    notice = (
        'Observed blank-corrected reader spectra only; '
        'difference = current minus first observed scan at exact shared wavelengths.'
    )
    if debug_companion_active:
        notice += ' DEBUG companion evidence is not shown.'
    writer = PillowWriter(fps=_GIF_FPS)
    try:
        with writer.saving(figure, output_path, dpi=_GIF_DPI):
            for frame_index, row in enumerate(rows, 1):
                raw_axis.clear()
                difference_axis.clear()
                for previous in rows[:frame_index - 1]:
                    raw_axis.plot(
                        [point[0] for point in previous['_points']],
                        [point[1] for point in previous['_points']],
                        color='0.72', linewidth=0.8, alpha=0.55,
                    )
                current_color = '#1f77b4' if row['_eligible'] else '#6b7280'
                raw_axis.plot(
                    [point[0] for point in row['_points']],
                    [point[1] for point in row['_points']],
                    color=current_color,
                    linestyle='-' if row['_eligible'] else '--',
                    linewidth=1.8,
                    label='Current observed scan',
                )
                raw_axis.set_xlim(wavelength_limits)
                raw_axis.set_ylim(absorbance_limits)
                raw_axis.set_title('Cumulative observed spectra')
                raw_axis.set_xlabel('Wavelength (nm)')
                raw_axis.set_ylabel('Blank-corrected absorbance')
                raw_axis.grid(alpha=0.18)
                raw_axis.legend(loc='upper right', fontsize=8)

                difference_points, difference_status = _exact_difference_points(
                    baseline['_points'], row['_points']
                )
                difference_axis.axhline(0.0, color='0.25', linewidth=0.8)
                if difference_points:
                    difference_axis.plot(
                        [point[0] for point in difference_points],
                        [point[1] for point in difference_points],
                        color=current_color,
                        linestyle='-' if row['_eligible'] else '--',
                        linewidth=1.6,
                    )
                else:
                    difference_axis.text(
                        0.5, 0.5,
                        'No exact shared wavelengths with baseline',
                        ha='center', va='center', transform=difference_axis.transAxes,
                        fontsize=9,
                    )
                difference_axis.set_xlim(wavelength_limits)
                difference_axis.set_ylim(-difference_extent, difference_extent)
                difference_axis.set_title(
                    'Difference from first observed scan ({})'.format(
                        baseline_scan_id or 'unavailable'
                    )
                )
                difference_axis.set_xlabel('Wavelength (nm)')
                difference_axis.set_ylabel('Δ blank-corrected absorbance')
                difference_axis.grid(alpha=0.18)

                state = 'decision-eligible' if row['_eligible'] else 'audit-only'
                qc_row = qc_rows_by_pair.get((
                    wellname, str(row.get('raw_scan_id', '')).strip()
                ), {})
                qc_suffix = ''
                if qc_row:
                    qc_suffix = ' — spectral QC: {}'.format(
                        qc_row.get('spectral_qc_status', 'unknown')
                    )
                figure.suptitle(
                    '{} — frame {}/{} — scan {} — {:.1f} s — {}{}'.format(
                        wellname, frame_index, len(rows),
                        str(row.get('raw_scan_id', '')).strip() or '?',
                        row['_elapsed_s'], state, qc_suffix,
                    ), fontsize=12,
                )
                figure.text(0.5, 0.02, notice, ha='center', va='bottom',
                            fontsize=7.5)
                figure.subplots_adjust(top=0.85, bottom=0.16, wspace=0.30)
                writer.grab_frame()
    finally:
        plt.close(figure)


def _write_frame_manifest(rows, output_path):
    '''Write a compact frame-to-evidence map for external audit and review.'''
    fieldnames = [
        'wellname', 'frame_index', 'frame_count', 'raw_scan_id',
        'elapsed_s_from_trigger_to_scan_start', 'reader_location',
        'metric_eligible_interval', 'baseline_raw_scan_id',
        'difference_status', 'difference_point_count',
        'is_spectral_qc_snapshot', 'spectral_qc_status',
        'spectral_qc_passed', 'animation_path',
    ]
    with open(output_path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return output_path


def write_stability_spectral_animation_suite(records, output_dir):
    '''Write paired per-well animation GIFs from immutable final evidence.'''
    plot_data = _build_spectral_evidence_plot_data(records)
    if not plot_data['by_well']:
        return []
    animation_dir = os.path.join(
        output_dir, 'spectral_evidence', 'animations'
    )
    if not os.path.isdir(animation_dir):
        os.makedirs(animation_dir)
    paths = []
    manifest_rows = []
    qc_rows_by_pair = {}
    admissibility = records.get('spectral_admissibility', {})
    for source_row in admissibility.get('per_well_rows', []):
        if not isinstance(source_row, dict):
            continue
        wellname = str(source_row.get('wellname', '')).strip()
        raw_scan_id = str(source_row.get(
            'spectral_qc_snapshot_raw_scan_id', ''
        )).strip()
        if wellname and raw_scan_id:
            qc_rows_by_pair[(wellname, raw_scan_id)] = dict(source_row)
    for wellname in sorted(plot_data['by_well']):
        rows = plot_data['by_well'][wellname]
        output_path = os.path.join(
            animation_dir,
            '{}_spectral_evolution.gif'.format(
                _safe_filename_component(wellname)
            ),
        )
        _render_well_animation(
            wellname, rows, output_path,
            plot_data['debug_companion_active'],
            qc_rows_by_pair,
        )
        paths.append(output_path)
        manifest_rows.extend(_frame_manifest_rows(
            wellname, rows, output_path, qc_rows_by_pair
        ))
    paths.append(_write_frame_manifest(
        manifest_rows,
        os.path.join(animation_dir, 'stability_spectral_animation_frames.csv'),
    ))
    return paths
