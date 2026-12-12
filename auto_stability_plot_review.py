'''Immutable input bundles and offline rendering for final stability figures.

This module is deliberately separate from controller, reader, and robot code.
It serializes the already finalized reporting records, including the observed
spectral points that were used to make the final figures.  A later review can
therefore invoke the same plot writers without reopening reader files,
reconstructing a plate layout, or rerunning any laboratory work.
'''

from __future__ import division

import copy
import json
import math
import os
from tempfile import NamedTemporaryFile


STABILITY_PLOT_REVIEW_BUNDLE_VERSION = 1


def _json_value(value):
    '''Return a non-mutating JSON-safe representation of reporting data.'''
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    item_method = getattr(value, 'item', None)
    if callable(item_method):
        return _json_value(item_method())
    return str(value)


def build_stability_plot_review_bundle(records):
    '''Make a portable, read-only final-figure input bundle from records.'''
    if not isinstance(records, dict):
        raise ValueError('stability plot review requires reporting records.')
    copied_records = copy.deepcopy(records)
    evidence = copied_records.get('raw_spectral_evidence', {})
    if not isinstance(evidence, dict):
        evidence = {}
        copied_records['raw_spectral_evidence'] = evidence
    spectra_by_pair = evidence.pop('spectra_by_pair', {})
    serialized_pairs = []
    for key, points in sorted(
            spectra_by_pair.items(), key=lambda item: (str(item[0][0]), str(item[0][1]))):
        if not isinstance(key, tuple) or len(key) != 2:
            continue
        serialized_pairs.append({
            'raw_scan_id': str(key[0]),
            'wellname': str(key[1]),
            'points': _json_value(points),
        })
    evidence['spectra_by_pair_rows'] = serialized_pairs
    return {
        'schema_version': STABILITY_PLOT_REVIEW_BUNDLE_VERSION,
        'records': _json_value(copied_records),
    }


def write_stability_plot_review_bundle(records, output_path):
    '''Atomically persist immutable inputs for later plotting-only review.'''
    bundle = build_stability_plot_review_bundle(records)
    output_directory = os.path.dirname(output_path)
    if output_directory and not os.path.isdir(output_directory):
        os.makedirs(output_directory)
    temporary_path = None
    try:
        with NamedTemporaryFile(
                mode='w', encoding='utf-8', dir=output_directory or None,
                delete=False) as handle:
            temporary_path = handle.name
            json.dump(bundle, handle, indent=2, sort_keys=True)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, output_path)
        temporary_path = None
    finally:
        if temporary_path is not None and os.path.exists(temporary_path):
            os.remove(temporary_path)
    return output_path


def load_stability_plot_review_bundle(input_path):
    '''Load a saved review bundle and restore spectral-pair dictionary keys.'''
    with open(input_path, encoding='utf-8') as handle:
        bundle = json.load(handle)
    if not isinstance(bundle, dict):
        raise ValueError('stability plot review bundle must be a JSON object.')
    if bundle.get('schema_version') != STABILITY_PLOT_REVIEW_BUNDLE_VERSION:
        raise ValueError('unsupported stability plot review bundle version.')
    records = bundle.get('records')
    if not isinstance(records, dict):
        raise ValueError('stability plot review bundle has no record dictionary.')
    copied_records = copy.deepcopy(records)
    evidence = copied_records.get('raw_spectral_evidence', {})
    if not isinstance(evidence, dict):
        raise ValueError('stability plot review bundle has invalid spectral evidence.')
    spectra_by_pair = {}
    for row in evidence.pop('spectra_by_pair_rows', []) or []:
        if not isinstance(row, dict):
            continue
        raw_scan_id = str(row.get('raw_scan_id', '')).strip()
        wellname = str(row.get('wellname', '')).strip()
        if raw_scan_id and wellname:
            points = []
            for point in row.get('points', []) or []:
                if isinstance(point, (list, tuple)) and len(point) == 2:
                    points.append((point[0], point[1]))
            spectra_by_pair[(raw_scan_id, wellname)] = points
    evidence['spectra_by_pair'] = spectra_by_pair
    return copied_records


def render_stability_plot_review_bundle(input_path, output_dir):
    '''Render all final stability figures from immutable review-bundle data.'''
    from auto_stability_dashboard_plotting import write_stability_dashboard_plot_suite
    from auto_stability_plotting import (
        write_stability_plot_suite,
        write_stability_spectral_evidence_plot_suite,
    )
    from auto_stability_spectral_animation import (
        write_stability_spectral_animation_suite,
    )
    from auto_stability_spectral_qc_plotting import (
        write_stability_spectral_admissibility_plot_suite,
    )

    from auto_stability_v2_plotting import v2_plot_view, write_v2_response_plot

    records = v2_plot_view(load_stability_plot_review_bundle(input_path))
    paths = write_stability_plot_suite(
        records,
        output_dir,
        decision_horizon_s=records.get('spectral_evidence_decision_horizon_s'),
        maximum_window_s=records.get('spectral_evidence_maximum_window_s'),
    )
    paths.extend(write_stability_spectral_evidence_plot_suite(records, output_dir))
    paths.extend(write_stability_spectral_admissibility_plot_suite(
        records, output_dir
    ))
    paths.extend(write_stability_spectral_animation_suite(records, output_dir))
    paths.extend(write_stability_dashboard_plot_suite(records, output_dir))
    paths.extend(write_v2_response_plot(records, output_dir))
    return paths
