'''Offline Stage 14J1 comparison of immutable chemistry trajectories.

No controller, optimizer, hardware, workbook, or live-run imports. All
parameters are explicit exploratory inputs, not approved production policy.
'''
import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from auto_stability_metric_study import compare_stage14g2_metrics
from auto_stability_metric_study_package import METRIC_ORDER as STUDY_METRIC_ORDER, _metric_value

METRIC_ORDER = tuple(
    'fixed_horizon_raw_loss' if name == 'fixed_horizon_raw_loss_rate' else name
    for name in STUDY_METRIC_ORDER
)


def _number(value, label):
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ValueError('{} must be finite'.format(label))
    if not math.isfinite(result):
        raise ValueError('{} must be finite'.format(label))
    return result


def _bool(value):
    text = str(value).strip().lower()
    if text in ('true', '1'):
        return True
    if text in ('false', '0'):
        return False
    raise ValueError('Ambiguous Boolean value: {!r}'.format(value))


def load_chemistry_trajectories(path, decision_horizon_s):
    '''Select fully eligible reader intervals ending within the decision window.'''
    from datetime import datetime
    grouped = {}
    with Path(path).open(newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        required = {'wellname', 'condition_id', 'raw_scan_id', 'debug_only',
                    'metric_eligible_interval', 'reference_absorbance',
                    'elapsed_s_from_trigger_to_scan_start',
                    'trigger_completed_at_utc', 'scan_completed_at_utc'}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError('Missing trajectory columns: {}'.format(sorted(missing)))
        for row in reader:
            if _bool(row['debug_only']) or row.get('stability_evidence_source') != 'raw_reader':
                raise ValueError('Only non-debug raw-reader chemistry evidence is accepted')
            well, condition = row['wellname'].strip(), row['condition_id'].strip()
            if not well or not condition:
                raise ValueError('Well and condition identities must be present')
            record = grouped.setdefault(well, {'wellname': well, 'condition_id': condition,
                                               'observations': [], 'excluded_scan_count': 0})
            if record['condition_id'] != condition:
                raise ValueError('Conflicting condition identity for {}'.format(well))
            start = _number(row['elapsed_s_from_trigger_to_scan_start'], 'elapsed time')
            try:
                trigger = datetime.fromisoformat(row['trigger_completed_at_utc'])
                end = datetime.fromisoformat(row['scan_completed_at_utc'])
                end_elapsed = (end - trigger).total_seconds()
            except (ValueError, TypeError) as exc:
                raise ValueError('Invalid reader interval for {}'.format(well)) from exc
            if start < 0 or end_elapsed < start:
                raise ValueError('Invalid reader interval for {}'.format(well))
            if not _bool(row['metric_eligible_interval']) or end_elapsed > decision_horizon_s:
                record['excluded_scan_count'] += 1
                continue
            record['observations'].append({
                'timestamp_s': start,
                'reference_absorbance': _number(row['reference_absorbance'], 'absorbance'),
                'raw_scan_id': row['raw_scan_id'],
            })
    for record in grouped.values():
        record['observations'].sort(key=lambda item: item['timestamp_s'])
        times = [row['timestamp_s'] for row in record['observations']]
        if len(times) != len(set(times)):
            raise ValueError('Duplicate timestamps for {}'.format(record['wellname']))
    return [grouped[key] for key in sorted(grouped)]


def compare_chemistry(records, minimum_peak, post_peak_horizon_s, tolerance_s,
                      decision_horizon_s, qc_by_well=None):
    '''Retain well-level metrics and condition summaries; never gate on QC.'''
    qc_by_well = qc_by_well or {}
    rows = []
    for record in records:
        results = compare_stage14g2_metrics(
            record['observations'], minimum_peak, post_peak_horizon_s,
            tolerance_s, trigger_timestamp_s=0.0,
            observation_window_s=decision_horizon_s,
        )
        for name in METRIC_ORDER:
            source_name = 'fixed_horizon_raw_loss_rate' if name == 'fixed_horizon_raw_loss' else name
            result = results[source_name]
            value = (_metric_value(source_name, result) if name != 'fixed_horizon_raw_loss'
                     else result.get('absorbance_loss') if result.get('status') == 'eligible'
                     else None)
            rows.append({
                'wellname': record['wellname'], 'condition_id': record['condition_id'],
                'metric': name, 'status': result.get('status'),
                'value': value,
                'peak_time_s': result.get('peak_time_s'),
                'peak_absorbance': result.get('peak_absorbance'),
                'endpoint_time_s': result.get('endpoint_time_s'),
                'endpoint_offset_s': result.get('endpoint_timing_offset_s'),
                'excluded_scan_count': record['excluded_scan_count'],
                'spectral_qc_status': qc_by_well.get(record['wellname'], 'not_evaluated'),
                'evidence_source': 'chemistry_raw_reader',
            })
    groups = defaultdict(list)
    for row in rows:
        groups[(row['condition_id'], row['metric'])].append(row)
    summaries = []
    for (condition, metric), members in sorted(groups.items()):
        values = [row['value'] for row in members if row['value'] is not None]
        complete = len(values) == len(members) and bool(values)
        summaries.append({
            'condition_id': condition, 'metric': metric,
            'well_count': len(members), 'available_count': len(values),
            'status': 'complete' if complete else 'incomplete_not_ranked',
            'mean': statistics.mean(values) if complete else None,
            'sample_sd': statistics.stdev(values) if complete and len(values) > 1 else None,
            'rank': None,
        })
    for metric in METRIC_ORDER:
        eligible = [row for row in summaries if row['metric'] == metric and row['status'] == 'complete']
        eligible.sort(key=lambda row: ((-row['mean'] if metric == 'normalized_retention' else row['mean']), row['condition_id']))
        if len(eligible) >= 2:
            for index, row in enumerate(eligible):
                row['rank'] = 1 + sum(other['mean'] != row['mean'] for other in eligible[:index])
    return rows, summaries


def _write_csv(path, rows):
    if not rows:
        raise ValueError('Refusing to write empty comparison')
    with path.open('x', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_figures(output_dir, rows, summaries):
    '''Create separate native-unit condition panels; never normalize metrics together.'''
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(len(METRIC_ORDER), 1, figsize=(9, 13))
    labels = {
        'legacy_tail_minimum_v1': 'Legacy loss rate\n(absorbance/s)',
        'fixed_horizon_raw_loss': 'Fixed-horizon loss\n(absorbance)',
        'normalized_retention': 'Retention\n(fraction)',
        'log_loss_rate': 'Log-loss rate\n(1/s)',
        'robust_post_peak_slope': 'Robust loss slope\n(absorbance/s)',
    }
    for axis, metric in zip(axes, METRIC_ORDER):
        selected = [row for row in summaries if row['metric'] == metric]
        for index, row in enumerate(selected):
            if row['mean'] is not None:
                axis.scatter(index, row['mean'], color='#1f77b4')
                if row['sample_sd'] is not None:
                    axis.errorbar(index, row['mean'], yerr=row['sample_sd'],
                                  color='#1f77b4', capsize=3, fmt='none')
            else:
                axis.text(index, .5, 'unavailable', ha='center', va='center',
                          transform=axis.get_xaxis_transform(), fontsize=8)
        axis.set_xticks(range(len(selected)))
        axis.set_xticklabels([row['condition_id'] for row in selected], fontsize=7)
        axis.set_xlim(-0.5, max(0.5, len(selected) - 0.5))
        axis.set_ylabel(labels[metric], fontsize=8)
        axis.grid(axis='y', alpha=.2)
    figure.suptitle('Exploratory chemistry comparison — complete replicate groups only')
    figure.tight_layout(rect=(0, 0, 1, .97))
    figure.savefig(output_dir / 'condition_metric_comparison.png', dpi=150)
    plt.close(figure)


def write_comparison(input_path, output_dir, decision_horizon_s, minimum_peak,
                     post_peak_horizon_s, tolerance_s, qc_path=None):
    decision = _number(decision_horizon_s, 'decision horizon')
    minimum = _number(minimum_peak, 'minimum peak')
    horizon = _number(post_peak_horizon_s, 'post-peak horizon')
    tolerance = _number(tolerance_s, 'endpoint tolerance')
    if min(decision, minimum, horizon) <= 0 or tolerance < 0:
        raise ValueError('Horizons and minimum peak must be positive; tolerance nonnegative')
    input_path = Path(input_path).resolve()
    output_dir = Path(output_dir).resolve()
    if input_path == output_dir or input_path in output_dir.parents:
        raise ValueError('Output must be separate from input evidence')
    qc = {}
    if qc_path:
        with Path(qc_path).open(newline='', encoding='utf-8') as handle:
            for row in csv.DictReader(handle):
                well = row.get('wellname', '').strip()
                if not well or well in qc or not row.get('spectral_qc_status'):
                    raise ValueError('Invalid or duplicate QC well record')
                qc[well] = row
    records = load_chemistry_trajectories(input_path, decision)
    if qc and set(qc) != {row['wellname'] for row in records}:
        raise ValueError('QC well identities do not exactly match trajectories')
    for record in records:
        if qc:
            qc_row = qc[record['wellname']]
            if qc_row.get('condition_id') != record['condition_id']:
                raise ValueError('QC condition identity does not match trajectory')
            scan = qc_row.get('spectral_qc_snapshot_raw_scan_id', '')
            if scan and scan not in {observation['raw_scan_id'] for observation in record['observations']}:
                raise ValueError('QC snapshot is not an eligible trajectory scan')
    qc_status = {well: row['spectral_qc_status'] for well, row in qc.items()}
    well_rows, summaries = compare_chemistry(records, minimum, horizon, tolerance, decision, qc_status)
    output_dir.mkdir(parents=True, exist_ok=False)
    _write_csv(output_dir / 'well_metric_comparison.csv', well_rows)
    _write_csv(output_dir / 'condition_metric_summary.csv', summaries)
    _write_figures(output_dir, well_rows, summaries)
    metadata = {'schema': 'stage14j1-v1', 'source': 'chemistry_raw_reader',
                'input_sha256': hashlib.sha256(input_path.read_bytes()).hexdigest(),
                'qc_sha256': hashlib.sha256(Path(qc_path).read_bytes()).hexdigest() if qc_path else None,
                'decision_horizon_s': decision, 'post_peak_horizon_s': horizon,
                'endpoint_tolerance_s': tolerance, 'minimum_peak_absorbance': minimum,
                'parameters_are_exploratory': True}
    (output_dir / 'study_metadata.json').write_text(json.dumps(metadata, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    lines = ['# Stage 14J1: offline chemistry metric comparison', '',
             'Exploratory parameters; no metric or thresholds are approved by this study.',
             'Only fully eligible reader intervals ending within the trigger-based decision horizon are used.',
             'Fixed-horizon metrics use the same observed post-peak endpoint; no interpolation.',
             'Conditions with any unavailable replicate are not ranked; at least two complete conditions are required for a ranking. Spectral QC is observational only.', '',
             '| Condition | Metric | Available wells | Mean | Rank | Status |',
             '|---|---|---:|---:|---:|---|']
    for row in summaries:
        lines.append('| {} | {} | {}/{} | {} | {} | {} |'.format(
            row['condition_id'].replace('|', '\\|'), row['metric'], row['available_count'], row['well_count'],
            '' if row['mean'] is None else '{:.6g}'.format(row['mean']),
            row['rank'] or '', row['status']))
    lines.extend(['', '## Availability and ranking comparison', ''])
    for metric in METRIC_ORDER:
        metric_rows = [row for row in summaries if row['metric'] == metric]
        ranked = [row for row in metric_rows if row['rank'] is not None]
        winners = [row['condition_id'] for row in ranked if row['rank'] == 1]
        lines.append('- {}: {} of {} conditions complete; {}.'.format(
            metric, sum(row['status'] == 'complete' for row in metric_rows),
            len(metric_rows), ('rank-one: ' + ', '.join(winners)) if winners
            else 'insufficient complete conditions for comparison'))
    lines.extend(['', 'QC was not used to exclude wells or select a winner.',
                  'A single chemistry run and exploratory endpoint settings do not establish a production metric.'])
    (output_dir / 'study_report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return well_rows, summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trajectories', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--decision-horizon-s', type=float, required=True)
    parser.add_argument('--min-peak', type=float, required=True)
    parser.add_argument('--post-peak-horizon-s', type=float, required=True)
    parser.add_argument('--endpoint-tolerance-s', type=float, required=True)
    parser.add_argument('--spectral-qc-csv')
    args = parser.parse_args()
    write_comparison(args.trajectories, args.output_dir, args.decision_horizon_s,
                     args.min_peak, args.post_peak_horizon_s, args.endpoint_tolerance_s,
                     args.spectral_qc_csv)


if __name__ == '__main__':
    main()
