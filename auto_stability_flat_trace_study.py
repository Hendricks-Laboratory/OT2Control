'''Offline Stage 14J6: flat-trace noise and censoring diagnostics.

No live controller, robot, reader, workbook or optimizer integration. Simulated
noise and reference-chemistry comparisons do not calibrate the lab reader.
'''
import argparse
import csv
import datetime
import hashlib
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from scipy.optimize import minimize_scalar
from scipy.stats import norm

from auto_stability_response_v2 import calculate_well_response

SCHEMA = 'stage14j6-flat-trace-v1'
DEFAULT_SETTINGS = {'decision_horizon_s': 600., 'post_peak_horizon_s': 120.,
                    'endpoint_tolerance_s': 30., 'min_peak_absorbance': .05,
                    'max_peak_absorbance': 2., 'minimum_detectable_decline': .01}


def read_saved(path, source):
    '''Read saved values and full intervals; preserve source/debug labels.'''
    if source not in ('water_timing', 'chemistry'):
        raise ValueError('explicit water_timing or chemistry label required')
    path = Path(path)
    grouped = defaultdict(list)
    with path.open(newline='', encoding='utf-8') as handle:
        for line_number, row in enumerate(csv.DictReader(handle), start=2):
            try:
                start = float(row['elapsed_s_from_trigger_to_scan_start'])
                trigger = datetime.datetime.fromisoformat(row['trigger_completed_at_utc'].replace('Z', '+00:00'))
                end = datetime.datetime.fromisoformat(row['scan_completed_at_utc'].replace('Z', '+00:00'))
                seconds = (end - trigger).total_seconds()
                value = float(row['reference_absorbance'])
                wavelength = float(row['reference_wavelength_nm'])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError('missing or malformed saved trajectory at line {}'.format(line_number)) from exc
            if not all(math.isfinite(v) for v in (start, seconds, value, wavelength)):
                raise ValueError('nonfinite saved trajectory value at line {}'.format(line_number))
            if trigger.utcoffset() is None or end.utcoffset() is None:
                raise ValueError('saved reader timestamps require explicit timezone')
            if seconds < start:
                raise ValueError('invalid reader interval')
            debug_text = str(row.get('debug_only', '')).strip().lower()
            if debug_text not in ('true', 'false', '1', '0'):
                raise ValueError('saved DEBUG provenance must be explicit')
            debug = debug_text in ('true', '1')
            if source == 'chemistry' and (debug or row.get('stability_evidence_source') != 'raw_reader'):
                raise ValueError('chemistry must be explicitly non-DEBUG raw-reader evidence')
            key = (row['condition_id'], row['wellname'])
            if not all(str(part).strip() for part in key) or not str(row.get('raw_scan_id', '')).strip():
                raise ValueError('condition, well and raw scan identities are required')
            grouped[key].append({'raw_scan_id': row['raw_scan_id'], 'scan_start_s': start,
                                 'scan_end_s': seconds, 'absorbance': value,
                                 'reference_wavelength_nm': wavelength})
    for key in grouped:
        grouped[key].sort(key=lambda row: (row['scan_start_s'], row['raw_scan_id']))
        starts = [row['scan_start_s'] for row in grouped[key]]
        scans = [row['raw_scan_id'] for row in grouped[key]]
        if len(starts) != len(set(starts)) or len(scans) != len(set(scans)):
            raise ValueError('duplicate saved scan identity or time for {}'.format(key))
    if not grouped:
        raise ValueError('no usable saved trajectories')
    return dict(grouped)


def normalized_schedule(rows):
    '''Use saved reader intervals only as a synthetic timing pattern.'''
    base = rows[0]['scan_start_s']
    return [(r['scan_start_s'] - base, r['scan_end_s'] - base) for r in rows[:7]]


def fixed_pair(rows):
    '''Prespecified first/second scan signed loss; not a post-formation claim.'''
    if len(rows) < 2:
        return None
    dt = rows[1]['scan_start_s'] - rows[0]['scan_start_s']
    if dt <= 0:
        return None
    return (rows[0]['absorbance'] - rows[1]['absorbance']) / dt


def censored_normal_diagnostic(changes, sigma, threshold, alpha=.05):
    '''Fixed-pair, left-censored normal example; known sigma, independent wells.

    This is not the likelihood for retrospective v2 peak-selected responses.
    All-censored samples have no finite MLE; return only a one-sided bound.
    '''
    if not changes or sigma <= 0 or not 0 < alpha < 1:
        raise ValueError('nonempty changes, positive known sigma and alpha required')
    censored = [x for x in changes if x < threshold]
    observed = [x for x in changes if x >= threshold]
    if not observed:
        upper = threshold - sigma * norm.ppf(alpha ** (1. / len(changes)))
        return {'status': 'all_censored_no_finite_mle', 'estimate': None,
                'upper_95': float(upper), 'censored_count': len(censored)}
    def objective(mu):
        return -(sum(norm.logpdf((x - mu) / sigma) - math.log(sigma) for x in observed)
                 + len(censored) * norm.logcdf((threshold - mu) / sigma))
    low = min([threshold] + observed) - 15 * sigma
    high = max([threshold] + observed) + 15 * sigma
    fit = minimize_scalar(objective, bounds=(low, high), method='bounded',
                          options={'xatol': max(1e-12, sigma * 1e-6)})
    if not fit.success or not math.isfinite(fit.fun) or min(fit.x-low, high-fit.x) < sigma * .01:
        return {'status': 'unidentified_or_fit_failed', 'estimate': None,
                'upper_95': None, 'censored_count': len(censored)}
    return {'status': 'mixed_or_observed_mle', 'estimate': float(fit.x),
            'upper_95': None, 'censored_count': len(censored)}


def simulate(schedule, kind, amplitude, sigma, rho, drift, rng):
    '''Synthetic fixed-wavelength traces, with known AR(1) noise parameters.'''
    rows, truths = [], []
    noise = rng.gauss(0, sigma)
    for index, (start, end) in enumerate(schedule):
        if index:
            noise = rho * noise + math.sqrt(1-rho*rho) * rng.gauss(0, sigma)
        rate = {'flat': 0., 'slow': .0002, 'fast': .001,
                'growing': -.0002, 'late_peak': -.0002, 'spectral_shift': 0.}[kind]
        if kind == 'late_peak':
            true = amplitude * math.exp(.0002 * min(start, 300.) - .0008 * max(0., start-300.))
        elif kind == 'spectral_shift':
            # Fixed-wavelength loss from an assumed moving Gaussian band; not
            # a full spectral simulation or identification of real particles.
            true = amplitude * math.exp(-.5 * ((.025 * start) / 35.) ** 2)
        else:
            true = amplitude * math.exp(-rate * start)
        measured = true + noise + drift * start
        rows.append({'raw_scan_id': str(index+1), 'scan_start_s': start,
                     'scan_end_s': end, 'absorbance': measured,
                     'reference_wavelength_nm': 500.})
        truths.append(true)
    return rows, truths


def experiment(timing, repetitions=80, seed=1423):
    '''Return deterministic per-well and condition-level simulation rows.'''
    if repetitions < 1:
        raise ValueError('repetitions must be positive')
    rng = random.Random(seed)
    wells, conditions = [], []
    kinds = ('flat', 'slow', 'fast', 'growing', 'late_peak', 'spectral_shift', 'missing_endpoint')
    for kind in kinds:
        for amplitude in (.15, .55):
            for sigma in (.001, .005):
                for rho in (0., .7):
                    for drift in (0., .00001):
                        for trial in range(repetitions):
                            changes, condition_status, v2_rates, signed_rates = [], [], [], []
                            true_change = None
                            pattern = timing[trial % len(timing)]
                            schedule = list(pattern)
                            if kind == 'missing_endpoint':
                                schedule = schedule[:1]
                            schedule = [(a, b) for a, b in schedule if b <= DEFAULT_SETTINGS['decision_horizon_s']]
                            if not schedule:
                                raise ValueError('timing pattern has no in-window observation')
                            for replicate in range(3):
                                rows, truth = simulate(schedule, 'flat' if kind == 'missing_endpoint' else kind,
                                                       amplitude, sigma, rho, drift, rng)
                                result = calculate_well_response(rows, **DEFAULT_SETTINGS)
                                signed = fixed_pair(rows)
                                truth_rate = None
                                coverage = None
                                if signed is not None:
                                    dt = rows[1]['scan_start_s'] - rows[0]['scan_start_s']
                                    truth_rate = (truth[0]-truth[1])/dt
                                    se = sigma * math.sqrt(2*(1-rho)) / dt
                                    coverage = abs(signed-truth_rate) <= 1.96*se
                                    changes.append((rows[0]['absorbance']-rows[1]['absorbance']))
                                    signed_rates.append(signed)
                                    true_change = truth[0] - truth[1]
                                condition_status.append(result['status'])
                                if result['log_loss_rate_per_s'] is not None:
                                    v2_rates.append(result['log_loss_rate_per_s'])
                                wells.append({'source':'synthetic', 'kind':kind, 'amplitude':amplitude,
                                    'noise_sd_assumed':sigma, 'ar1_assumed':rho, 'drift_per_s_assumed':drift,
                                    'trial':trial, 'replicate':replicate, 'timing_index':trial % len(timing),
                                    'v2_status':result['status'], 'v2_rate':result['log_loss_rate_per_s'],
                                    'v2_peak_s':result['peak_time_s'], 'v2_endpoint_s':result['endpoint_time_s'],
                                    'fixed_pair_signed_loss_per_s':signed, 'fixed_pair_truth_per_s':truth_rate,
                                    'fixed_pair_nominal_95_coverage':coverage})
                            diagnostic = None
                            if len(changes) == 3:
                                diagnostic = censored_normal_diagnostic(
                                    changes, sigma*math.sqrt(2*(1-rho)),
                                    DEFAULT_SETTINGS['minimum_detectable_decline'])
                            conditions.append({'source':'synthetic', 'kind':kind, 'amplitude':amplitude,
                                'noise_sd_assumed':sigma, 'ar1_assumed':rho, 'drift_per_s_assumed':drift,
                                'trial':trial, 'v2_all_three_eligible':all(x == 'eligible' for x in condition_status),
                                'v2_mean_rate_if_complete': statistics.mean(v2_rates) if len(v2_rates) == 3 else None,
                                'fixed_pair_mean_signed_rate': statistics.mean(signed_rates) if len(signed_rates) == 3 else None,
                                'fixed_pair_truth_change': true_change,
                                'censor_fixed_pair_status': diagnostic['status'] if diagnostic else 'missing_endpoint',
                                'censor_fixed_pair_estimate_change': diagnostic['estimate'] if diagnostic else None,
                                'censor_fixed_pair_upper_95_change': diagnostic['upper_95'] if diagnostic else None,
                                'censor_fixed_pair_count': diagnostic['censored_count'] if diagnostic else None})
    return wells, conditions


def summarize(wells, conditions):
    group_fields = ('kind','amplitude','noise_sd_assumed','ar1_assumed','drift_per_s_assumed')
    grouped, grouped_conditions = defaultdict(list), defaultdict(list)
    for row in wells: grouped[tuple(row[k] for k in group_fields)].append(row)
    for row in conditions: grouped_conditions[tuple(row[k] for k in group_fields)].append(row)
    output = []
    for key, records in sorted(grouped.items()):
        rates = [r['v2_rate'] for r in records if r['v2_rate'] is not None]
        signed = [r['fixed_pair_signed_loss_per_s'] for r in records if r['fixed_pair_signed_loss_per_s'] is not None]
        truths = [r['fixed_pair_truth_per_s'] for r in records if r['fixed_pair_truth_per_s'] is not None]
        coverage = [r['fixed_pair_nominal_95_coverage'] for r in records if r['fixed_pair_nominal_95_coverage'] is not None]
        cs = grouped_conditions[key]
        fitted = [r for r in cs if r['censor_fixed_pair_estimate_change'] is not None]
        censored = [r for r in cs if r['censor_fixed_pair_upper_95_change'] is not None]
        row = dict(zip(group_fields, key))
        row.update({'source':'synthetic', 'well_count':len(records),
                    'v2_eligible_fraction':len(rates)/len(records),
                    'v2_rate_median_eligible':statistics.median(rates) if rates else None,
                    'fixed_pair_mean_bias_per_s':statistics.mean(a-b for a,b in zip(signed, truths)) if signed else None,
                    'fixed_pair_nominal_95_coverage':sum(coverage)/len(coverage) if coverage else None,
                    'v2_complete_condition_fraction':sum(r['v2_all_three_eligible'] for r in cs)/len(cs),
                    'all_censored_condition_fraction':sum(r['censor_fixed_pair_status']=='all_censored_no_finite_mle' for r in cs)/len(cs),
                    'censored_fit_conditional_mean_bias':statistics.mean(r['censor_fixed_pair_estimate_change'] - r['fixed_pair_truth_change'] for r in fitted) if fitted else None,
                    'all_censored_upper_bound_conditional_coverage':sum(r['fixed_pair_truth_change'] <= r['censor_fixed_pair_upper_95_change'] for r in censored)/len(censored) if censored else None,
                    'v2_status_counts':json.dumps(dict(sorted(Counter(r['v2_status'] for r in records).items())), sort_keys=True)})
        output.append(row)
    return output


def ranking_summary(conditions):
    '''Compare flat vs slow truth for matched simulated trial/parameter cells.'''
    by_key = defaultdict(dict)
    for row in conditions:
        if row['kind'] not in ('flat', 'slow'): continue
        key = tuple(row[k] for k in ('amplitude','noise_sd_assumed','ar1_assumed','drift_per_s_assumed','trial'))
        by_key[key][row['kind']] = row
    cells = defaultdict(list)
    for key, pair in by_key.items():
        if set(pair) == {'flat','slow'}: cells[key[:-1]].append(pair)
    output = []
    for key, pairs in sorted(cells.items()):
        valid_v2 = [p for p in pairs if p['flat']['v2_mean_rate_if_complete'] is not None
                    and p['slow']['v2_mean_rate_if_complete'] is not None]
        valid_signed = [p for p in pairs if p['flat']['fixed_pair_mean_signed_rate'] is not None
                        and p['slow']['fixed_pair_mean_signed_rate'] is not None]
        row = dict(zip(('amplitude','noise_sd_assumed','ar1_assumed','drift_per_s_assumed'), key))
        row.update({'source':'synthetic', 'pair_count':len(pairs), 'v2_comparable_count':len(valid_v2),
                    'v2_correct_fraction_when_comparable':sum(p['flat']['v2_mean_rate_if_complete'] < p['slow']['v2_mean_rate_if_complete'] for p in valid_v2)/len(valid_v2) if valid_v2 else None,
                    'fixed_pair_comparable_count':len(valid_signed),
                    'fixed_pair_correct_fraction_when_comparable':sum(p['flat']['fixed_pair_mean_signed_rate'] < p['slow']['fixed_pair_mean_signed_rate'] for p in valid_signed)/len(valid_signed) if valid_signed else None})
        output.append(row)
    return output


def chemistry_review(groups):
    output = []
    for (condition, well), rows in sorted(groups.items()):
        for threshold in (.002, .005, .01, .02):
            result = calculate_well_response(rows, **dict(DEFAULT_SETTINGS, decision_horizon_s=1800.,
                                                          minimum_detectable_decline=threshold))
            output.append({'source':'chemistry', 'condition_id':condition, 'wellname':well,
                       'scan_count':len(rows), 'v2_status':result['status'],
                       'detection_threshold_assumed':threshold,
                       'v2_rate':result['log_loss_rate_per_s'], 'absolute_loss':result['absolute_loss'],
                       'peak_time_s':result['peak_time_s'], 'endpoint_time_s':result['endpoint_time_s'],
                       'fixed_pair_signed_loss_per_s':fixed_pair(rows),
                       'spectral_qc_applied':False})
    return output


def write_figures(output, summary, ranking):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for amplitude in (.15, .55):
        rows = sorted((r for r in summary if r['kind']=='flat' and r['amplitude']==amplitude
                       and r['ar1_assumed']==0 and r['drift_per_s_assumed']==0),
                      key=lambda r:r['noise_sd_assumed'])
        axes[0].plot([r['noise_sd_assumed'] for r in rows],
                     [r['v2_complete_condition_fraction'] for r in rows], marker='o',
                     label='A = {}'.format(amplitude))
        axes[1].plot([r['noise_sd_assumed'] for r in rows],
                     [r['fixed_pair_nominal_95_coverage'] for r in rows], marker='o',
                     label='A = {}'.format(amplitude))
    axes[0].set(title='Flat: all 3 wells eligible for v2', ylabel='Condition fraction', xlabel='Assumed noise SD (absorbance)', ylim=(0,1))
    axes[1].axhline(.95, color='grey', linestyle='--', label='Nominal 95%')
    axes[1].set(title='Fixed-pair signed-loss interval coverage', ylabel='Well fraction', xlabel='Assumed noise SD (absorbance)', ylim=(0,1))
    for ax in axes: ax.legend(fontsize=8); ax.grid(alpha=.2)
    fig.suptitle('Synthetic only · independent noise · no baseline drift', fontsize=11)
    fig.savefig(output/'flat_uncertainty.png', dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8.5,4.5), constrained_layout=True)
    rows = [r for r in ranking if r['ar1_assumed']==0 and r['drift_per_s_assumed']==0]
    labels = ['A={} / σ={}'.format(r['amplitude'],r['noise_sd_assumed']) for r in rows]
    x = list(range(len(rows)))
    ax.bar([i-.26 for i in x], [r['v2_comparable_count']/r['pair_count'] for r in rows], width=.24, label='V2: both conditions comparable')
    v2_valid = [(i,r['v2_correct_fraction_when_comparable']) for i,r in enumerate(rows)
                if r['v2_correct_fraction_when_comparable'] is not None]
    if v2_valid:
        ax.bar([i for i,v in v2_valid], [v for i,v in v2_valid], width=.24, label='V2: correct among comparable')
    for i,r in enumerate(rows):
        if r['v2_correct_fraction_when_comparable'] is None:
            ax.text(i, .04, 'N/A', rotation=90, ha='center', va='bottom', fontsize=8)
        ax.text(i-.26, .01, '{}/{}'.format(r['v2_comparable_count'], r['pair_count']),
                rotation=90, ha='center', va='bottom', fontsize=7)
    ax.bar([i+.26 for i in x], [r['fixed_pair_correct_fraction_when_comparable'] for r in rows],
           width=.24, label='Fixed pair: correct among comparable')
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0,1); ax.set_ylabel('Fraction')
    ax.set_title('Synthetic flat vs slow: availability and conditional ranking\n'
                 'Fixed pair and post-peak v2 measure different intervals', fontsize=10)
    ax.legend(fontsize=8); ax.grid(axis='y',alpha=.2)
    fig.savefig(output/'flat_vs_slow_ranking.png', dpi=150); plt.close(fig)


def write_report(output, summary, ranking, chemistry, metadata):
    lines = ['# Stage 14J6 — Offline flat-trace study', '',
             '**Research only. No model, optimizer, threshold, instrument calibration, or physical workflow is changed.**', '',
             'Seed {}; {} independent simulated three-well conditions per scenario cell; results have Monte Carlo uncertainty.'.format(metadata['seed'], metadata['trials_per_scenario']), '',
             '## Evidence and assumptions', '',
             '- Synthetic trajectories are scalar fixed-wavelength measurements with assumed AR(1) noise; they are not real spectra. Synthetic timing derives from saved water-run reader intervals only.',
             '- The `spectral_shift` case is a Gaussian-band fixed-wavelength proxy; full spectra, real spectral QC, mixing and chemistry are not simulated.',
             '- V2 uses its actual retrospective maximum and actual reader intervals; the signed and censored comparisons use a predeclared first/second scan pair. These are different scientific estimands, not interchangeable post-formation metrics.',
             '- The fixed-pair confidence interval assumes known noise, known temporal correlation, independent wells and no drift. Coverage under injected drift is therefore a stress test of a deliberately wrong model.',
             '- The censored-normal diagnostic assumes known independent normal errors and left-censoring of observed fixed-pair changes. It is not the v2 peak-selection likelihood or a GP; all-censored samples have no finite maximum-likelihood estimate.',
             '- The all-censored upper bound is derived from an unconditional sampling calculation; coverage conditional on all results being censored is not guaranteed to be 95%.',
             '- V2 simulation completeness means all three well responses are eligible; full production replicate-SD and spectral QC gates are not simulated.',
             '- Chemistry rows use saved trajectory values and test-only thresholds; spectral admissibility QC was not reapplied. They do not establish chemical stability or instrument noise.',
             '- Decision window 600 s for simulation, 1800 s for chemistry, H=120 s, ±30 s endpoint tolerance; these are post hoc study choices, not production recommendations.',
             '- Fixed-pair first/second comparison may include growth; passing it does not prove nanocrystal formation or post-formation stability.', '',
             '## Selected synthetic results', '']
    for amp in (.15,.55):
        for sigma in (.001,.005):
            r = next(x for x in summary if x['kind']=='flat' and x['amplitude']==amp
                     and x['noise_sd_assumed']==sigma and x['ar1_assumed']==0 and x['drift_per_s_assumed']==0)
            lines.append('- Flat A={:.2f}, assumed σ={:.3f}: v2 three-well complete {:.1%}; fixed-pair interval coverage {:.1%}; fixed-pair all-censored groups {:.1%}.'.format(
                amp, sigma, r['v2_complete_condition_fraction'], r['fixed_pair_nominal_95_coverage'], r['all_censored_condition_fraction']))
    drift_case = next(x for x in summary if x['kind']=='flat' and x['amplitude']==.55
                      and x['noise_sd_assumed']==.001 and x['ar1_assumed']==0
                      and x['drift_per_s_assumed']==.00001)
    lines.append('- Misspecified interval stress test: with assumed drift 0.00001 absorbance/s, '
                 'A=0.55 and σ=0.001, fixed-pair coverage was {:.1%}; no drift correction '
                 'was included in that interval.'.format(drift_case['fixed_pair_nominal_95_coverage']))
    lines += ['', '## Chemistry sensitivity (no spectral QC applied)', '']
    for threshold in (.002,.005,.01,.02):
        rows = [r for r in chemistry if r['detection_threshold_assumed']==threshold]
        counts = dict(sorted(Counter(r['v2_status'] for r in rows).items()))
        lines.append('- Assumed threshold {} absorbance: {}.'.format(threshold, counts))
    lines += ['', '## Interpretation and next decision', '',
              'The study distinguishes censoring from missing scans and illustrates the potential loss of flat conditions. The simple censored likelihood is an example under restrictive assumptions, not a validated optimizer. Evaluate a full model of the actual peak-selection rule and measured covariance before any live use; keep the existing v2 policy until separately approved.',
              '', 'Repeated scans of stable signal-bearing controls and blanks at the same settings, across wells and on separate occasions, are proposed to estimate within-well noise, cross-well/shared drift, mixing effects, and repeatability. Choose materials, optical ranges, plate layout and lab safety controls with the researcher before physical testing.',
              '', 'Tables preserve scenario, timing, source and status labels. Inputs are read only; SHA-256 and parameters are in metadata.json.']
    (output/'study_report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def write_csv(path, rows):
    if not rows: raise ValueError('cannot write empty study table')
    with path.open('x', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def write_package(output, timing_path, chemistry_path, repetitions=80, seed=1423):
    '''Write a new offline package, never overwrite inputs or existing output.'''
    output = Path(output)
    timing_path, chemistry_path = Path(timing_path), Path(chemistry_path)
    if output.resolve() in (timing_path.resolve().parent, chemistry_path.resolve().parent):
        raise ValueError('output must be a new separate directory')
    timing_groups = read_saved(timing_path, 'water_timing')
    chemistry_groups = read_saved(chemistry_path, 'chemistry')
    patterns = [normalized_schedule(rows) for _, rows in sorted(timing_groups.items()) if len(rows) >= 3]
    if not patterns: raise ValueError('at least one saved timing pattern with three scans is required')
    wells, conditions = experiment(patterns, repetitions, seed)
    summary = summarize(wells, conditions)
    chemistry = chemistry_review(chemistry_groups)
    output.mkdir(parents=True, exist_ok=False)
    rankings = ranking_summary(conditions)
    for name, rows in (('synthetic_wells.csv', wells), ('synthetic_conditions.csv', conditions),
                       ('synthetic_summary.csv', summary), ('synthetic_rankings.csv', rankings),
                       ('chemistry_sensitivity.csv', chemistry)):
        write_csv(output/name, rows)
    metadata = {'schema':SCHEMA, 'seed':seed, 'trials_per_scenario':repetitions,
                'response_settings_exploratory':DEFAULT_SETTINGS, 'timing_source':'water_timing_only',
                'chemistry_source':'chemistry_observational',
                'inputs':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (timing_path, chemistry_path)}}
    (output/'metadata.json').write_text(json.dumps(metadata, indent=2, sort_keys=True)+'\n', encoding='utf-8')
    write_figures(output, summary, rankings)
    write_report(output, summary, rankings, chemistry, metadata)
    return output, summary, chemistry


def main():
    parser = argparse.ArgumentParser(description='Hardware-free illustrative flat-trace study')
    parser.add_argument('--output', required=True); parser.add_argument('--timing', required=True)
    parser.add_argument('--chemistry', required=True); parser.add_argument('--trials', type=int, default=80)
    parser.add_argument('--seed', type=int, default=1423)
    args = parser.parse_args()
    output, summary, chemistry = write_package(args.output, args.timing, args.chemistry, args.trials, args.seed)
    print('Wrote', output, 'scenario groups', len(summary), 'chemistry sensitivity rows', len(chemistry))


if __name__ == '__main__': main()
