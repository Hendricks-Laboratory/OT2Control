'''Offline bootstrap study of noisy peak-selected stability trajectories.

Exploratory normal-linear bootstrap; not a validated selective likelihood,
censored GP, chemistry identity test, or live optimizer component.
'''
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import norm

from auto_stability_flat_trace_study import read_saved, normalized_schedule


def covariance(count, sigma, rho):
    if count < 1 or not math.isfinite(sigma) or sigma <= 0 or not 0 <= rho < 1:
        raise ValueError('positive known noise and AR correlation in [0, 1) are required')
    i = np.arange(count)
    return sigma**2 * rho**np.abs(i[:, None] - i[None, :])


def line_fit(times, values, covariance_matrix):
    '''GLS signed loss slope and standard error for a prespecified subset.'''
    times = np.asarray(times, dtype=float)
    values = np.asarray(values, dtype=float)
    if len(times) < 3 or not np.all(np.isfinite(times)) or not np.all(np.isfinite(values)):
        return None
    design = np.column_stack((np.ones(len(times)), times-times[0]))
    try:
        solved_x = np.linalg.solve(covariance_matrix, design)
        information = design.T @ solved_x
        inverse = np.linalg.inv(information)
        coefficients = inverse @ design.T @ np.linalg.solve(covariance_matrix, values)
    except np.linalg.LinAlgError:
        return None
    if inverse[1, 1] <= 0 or not np.all(np.isfinite(coefficients)):
        return None
    return {'intercept':float(coefficients[0]), 'loss_rate':float(-coefficients[1]),
            'standard_error':float(math.sqrt(inverse[1, 1]))}


def estimate(times, values, sigma, rho, bootstrap=200, seed=1, minimum_success=.8):
    '''Reselect a noisy temporal maximum on every parametric bootstrap draw.

    The full trajectory is fitted with a single linear mean and known AR(1)
    covariance solely as a bootstrap generator. This can be misspecified for
    formation, nonlinear change and drift. Percentile intervals are exploratory
    and not guaranteed selection-adjusted confidence intervals.
    '''
    times = np.asarray(times, dtype=float); values = np.asarray(values, dtype=float)
    if times.ndim != 1 or values.shape != times.shape or len(times) < 3:
        return {'status':'insufficient_observations'}
    if not np.all(np.isfinite(times)) or not np.all(np.isfinite(values)) or np.any(np.diff(times) <= 0):
        raise ValueError('finite strictly increasing observations required')
    if bootstrap < 20 or not 0 < minimum_success <= 1:
        raise ValueError('at least 20 draws and valid success fraction required')
    cov = covariance(len(times), sigma, rho)
    full = line_fit(times, values, cov)
    peak = int(np.argmax(values))
    result = {'status':'insufficient_post_peak_observations', 'peak_index':peak,
              'peak_time_s':float(times[peak]), 'post_peak_count':len(times)-peak,
              'loss_rate':None, 'naive_low':None, 'naive_high':None,
              'bootstrap_low':None, 'bootstrap_high':None, 'bootstrap_success_count':0,
              'bootstrap_draw_count':bootstrap,
              'full_line_loss_rate':full['loss_rate'] if full else None,
              'full_line_low':full['loss_rate']-norm.ppf(.975)*full['standard_error'] if full else None,
              'full_line_high':full['loss_rate']+norm.ppf(.975)*full['standard_error'] if full else None}
    if len(times)-peak < 3:
        return result
    post = line_fit(times[peak:], values[peak:], cov[peak:,peak:])
    if post is None or full is None:
        result['status'] = 'singular_fit'; return result
    center = full['intercept'] - full['loss_rate']*(times-times[0])
    rng = np.random.RandomState(seed)
    draws = rng.multivariate_normal(center, cov, size=bootstrap)
    slopes = []
    for draw in draws:
        index = int(np.argmax(draw))
        if len(times)-index < 3:
            continue
        fitted = line_fit(times[index:], draw[index:], cov[index:,index:])
        if fitted is not None:
            slopes.append(fitted['loss_rate'])
    result.update({'loss_rate':post['loss_rate'],
                   'naive_low':post['loss_rate']-norm.ppf(.975)*post['standard_error'],
                   'naive_high':post['loss_rate']+norm.ppf(.975)*post['standard_error'],
                   'bootstrap_success_count':len(slopes)})
    if len(slopes) < math.ceil(bootstrap*minimum_success):
        result['status'] = 'bootstrap_selection_too_often_unavailable'
        return result
    low, high = np.percentile(slopes, [2.5, 97.5])
    result.update(status='exploratory_interval', bootstrap_low=float(low), bootstrap_high=float(high))
    return result


def run_simulations(timing, trials=30, bootstrap=120, seed=1423):
    '''Known-truth linear, late-peak and drift cases with saved timing.'''
    if not timing or trials < 1 or bootstrap < 20:
        raise ValueError('timing, positive trials, and at least 20 bootstrap draws are required')
    rng = np.random.RandomState(seed); rows = []
    for kind in ('flat','slow','growing','late_peak','missing_endpoint'):
        for amplitude in (.15,.55):
            for sigma in (.001,.005):
                for rho in (0.,.7):
                    for drift in (0.,.00001):
                        for trial in range(trials):
                            times = np.asarray([p[0] for p in timing[trial % len(timing)]], dtype=float)
                            if kind == 'missing_endpoint': times = times[:2]
                            if len(times) < 2: continue
                            rate = {'flat':0., 'slow':.00001, 'growing':-.00001,
                                    'late_peak':0., 'missing_endpoint':0.}[kind]
                            truth = amplitude-rate*times
                            if kind == 'late_peak':
                                peak_time = times[len(times)//2]
                                truth = amplitude + .00002*np.minimum(times, peak_time) - .00004*np.maximum(times-peak_time,0)
                            cov = covariance(len(times), sigma, rho)
                            observed = truth + drift*times + rng.multivariate_normal(np.zeros(len(times)), cov)
                            result = estimate(times, observed, sigma, rho, bootstrap, seed + len(rows))
                            idx = result.get('peak_index')
                            oracle = None
                            full_truth_fit = line_fit(times, truth, cov)
                            full_oracle = full_truth_fit['loss_rate'] if full_truth_fit else None
                            if idx is not None and len(times)-idx >= 3:
                                fit = line_fit(times[idx:], truth[idx:], cov[idx:,idx:])
                                oracle = fit['loss_rate'] if fit else None
                            result.update({'source':'synthetic', 'kind':kind,'amplitude':amplitude,
                                           'noise_sd_assumed':sigma,'ar1_assumed':rho,
                                           'drift_per_s_assumed':drift,'trial':trial,
                                           'oracle_selected_segment_loss':oracle,
                                           'oracle_full_line_loss':full_oracle})
                            rows.append(result)
    return rows


def aggregate(rows):
    keys = ('kind','amplitude','noise_sd_assumed','ar1_assumed','drift_per_s_assumed')
    groups = defaultdict(list)
    for row in rows: groups[tuple(row[k] for k in keys)].append(row)
    out = []
    for key, group in sorted(groups.items()):
        naive = [r for r in group if r.get('naive_low') is not None and r.get('oracle_selected_segment_loss') is not None]
        boot = [r for r in group if r.get('bootstrap_low') is not None and r.get('oracle_selected_segment_loss') is not None]
        full = [r for r in group if r.get('full_line_low') is not None and r.get('oracle_full_line_loss') is not None]
        row = dict(zip(keys,key)); row.update({
            'source':'synthetic','trial_count':len(group), 'naive_available':len(naive),
            'bootstrap_available':len(boot),
            'full_line_available':len(full),
            'full_line_coverage':sum(r['full_line_low'] <= r['oracle_full_line_loss'] <= r['full_line_high'] for r in full)/len(full) if full else None,
            'naive_coverage_conditional':sum(r['naive_low'] <= r['oracle_selected_segment_loss'] <= r['naive_high'] for r in naive)/len(naive) if naive else None,
            'bootstrap_coverage_conditional':sum(r['bootstrap_low'] <= r['oracle_selected_segment_loss'] <= r['bootstrap_high'] for r in boot)/len(boot) if boot else None,
            'naive_mean_bias_conditional':float(np.mean([r['loss_rate']-r['oracle_selected_segment_loss'] for r in naive])) if naive else None})
        out.append(row)
    return out


def chemistry_review(groups, sigma, rho, bootstrap, seed):
    output = []
    for i, ((condition, well), rows) in enumerate(sorted(groups.items())):
        eligible = [r for r in rows if r['scan_start_s'] >= 0 and r['scan_end_s'] <= 1800]
        if len({r['reference_wavelength_nm'] for r in eligible}) > 1:
            raise ValueError('reference wavelength changed within saved chemistry well {}'.format(well))
        result = estimate([r['scan_start_s'] for r in eligible], [r['absorbance'] for r in eligible],
                          sigma, rho, bootstrap, seed+i)
        result.update({'source':'chemistry','condition_id':condition,'wellname':well,
                       'assumed_noise_sd':sigma,'assumed_ar1':rho,'spectral_qc_applied':False})
        output.append(result)
    return output


def write_csv(path, rows):
    keys = sorted({key for row in rows for key in row})
    with path.open('x', newline='', encoding='utf-8') as handle:
        writer=csv.DictWriter(handle, fieldnames=keys); writer.writeheader(); writer.writerows(rows)


def write_report(output, summary, observations, metadata):
    from collections import Counter
    lines = ['# Peak-reselection bootstrap: exploratory assessment', '',
             '**Not calibrated, not a censored likelihood, not a live model.**', '',
             'The bootstrap reselects the observed maximum on each simulated draw, but draws from a single full-trajectory linear mean and assumes known AR(1) noise. It is a heuristic under test, not guaranteed selective inference.',
             'Coverage is evaluated against the noiseless slope of the segment selected in each simulation, conditional on an interval being available; it is not unconditional coverage or validation of a fixed chemical stability endpoint.',
             'Each exploratory slope requires at least three observations including and after the selected maximum. A bootstrap interval is withheld when fewer than 80% of draws produce an eligible slope; 80% is a study choice, not a calibrated rule.',
             'Simulation uses saved reader scan-start patterns. It does not reproduce full reader-interval scheduling or the v2 endpoint rule, and it does not apply spectral QC.',
             'A prespecified full-trajectory linear comparator is included without selecting a peak. Its slope can mix formation with later behavior; it is not equivalent to a post-peak objective.',
             'Chemistry is observational, with assumed—not measured—noise SD 0.003 and per-scan AR(1) correlation 0.3; QC is not reapplied. No resulting interval establishes nanocrystal identity or stability.',
             'Seed {}, {} trials per cell, {} bootstrap draws; per-cell counts are small and estimates have substantial Monte Carlo uncertainty.'.format(metadata['seed'],metadata['trials_per_cell'],metadata['bootstrap_draws']),
             '', '## Chemistry diagnostic availability', '']
    counts = Counter(row['status'] for row in observations)
    lines.append('- Six saved RTG_019 wells: {}.'.format(dict(sorted(counts.items()))))
    lines += ['', '## Selected synthetic cells', '']
    for sigma in (.001,.005):
        row=next(r for r in summary if r['kind']=='flat' and r['amplitude']==.55
                 and r['noise_sd_assumed']==sigma and r['ar1_assumed']==0 and r['drift_per_s_assumed']==0)
        lines.append('- Flat A=0.55, assumed σ={}: {} of {} trials produced an exploratory bootstrap interval; conditional coverage = {}. Prespecified full-line interval coverage = {} ({} available).'.format(
            sigma,row['bootstrap_available'],row['trial_count'],row['bootstrap_coverage_conditional'],row['full_line_coverage'],row['full_line_available']))
    lines += ['', '## Decision', '',
              'Do not replace v2 with this heuristic on the strength of these results. Low availability and model misspecification must be addressed; first evaluate approaches that use the full time series and explicitly represent formation/peak uncertainty, with measured instrument variability and a prespecified validation study. Continue to keep missing and censored observations distinct.',
              '', 'See CSVs for every scenario and scan-level diagnostic. Original inputs were read-only; source hashes and assumptions are in metadata.json.']
    (output/'research_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def write_figure(output, summary):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    rows = [r for r in summary if r['kind']=='flat' and r['ar1_assumed']==0 and r['drift_per_s_assumed']==0]
    x=np.arange(len(rows)); fig, ax=plt.subplots(figsize=(8,4.5),constrained_layout=True)
    ax.bar(x,[r['bootstrap_available']/r['trial_count'] for r in rows], color='#407ead')
    for i,r in enumerate(rows):
        ax.text(i,.02,'{}/{}'.format(r['bootstrap_available'],r['trial_count']),ha='center',va='bottom',fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(['A={}\nσ={}'.format(r['amplitude'],r['noise_sd_assumed']) for r in rows])
    ax.set_ylim(0,1); ax.set_ylabel('Fraction of simulated trials')
    ax.set_title('Exploratory bootstrap interval availability\nSynthetic flat traces; known noise; no drift')
    ax.grid(axis='y',alpha=.2); fig.savefig(output/'bootstrap_availability.png',dpi=150); plt.close(fig)


def write_package(output, timing, chemistry, trials=30, bootstrap=120, seed=1423):
    timing, chemistry, output = Path(timing), Path(chemistry), Path(output)
    resolved_output = output.resolve()
    for source in (timing, chemistry):
        source_dir = source.resolve().parent
        if resolved_output == source_dir or source_dir in resolved_output.parents:
            raise ValueError('output must be separate from source-data directories')
    water_groups = read_saved(timing, 'water_timing')
    chemistry_groups = read_saved(chemistry, 'chemistry')
    schedules = [normalized_schedule(rows) for _, rows in sorted(water_groups.items()) if len(rows)>=3]
    if not schedules: raise ValueError('saved timing patterns require at least three scans')
    simulations = run_simulations(schedules, trials, bootstrap, seed)
    summary = aggregate(simulations)
    observations = chemistry_review(chemistry_groups, .003, .3, bootstrap, seed)
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output/'synthetic_trials.csv', simulations)
    write_csv(output/'synthetic_summary.csv', summary)
    write_csv(output/'chemistry_diagnostic.csv', observations)
    metadata={'schema':'peak-reselection-bootstrap-v1','seed':seed,
              'bootstrap_draws':bootstrap,'trials_per_cell':trials,
              'minimum_bootstrap_success_fraction':.8,
              'chemistry_assumptions':{'noise_sd':.003,'ar1_per_scan':.3,'measured':False},
              'bootstrap_generator':'single linear mean, known AR1 covariance; reselect maximum',
              'analysis_times':'saved scan starts; simulation does not apply full interval scheduling',
              'input_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (timing,chemistry)},
              'analysis_only':True}
    (output/'metadata.json').write_text(json.dumps(metadata,sort_keys=True,indent=2)+'\n',encoding='utf-8')
    write_report(output, summary, observations, metadata)
    write_figure(output, summary)
    return summary, observations


def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',required=True); p.add_argument('--timing',required=True)
    p.add_argument('--chemistry',required=True); p.add_argument('--trials',type=int,default=30)
    p.add_argument('--bootstrap',type=int,default=120); p.add_argument('--seed',type=int,default=1423)
    a=p.parse_args(); summary, obs=write_package(a.output,a.timing,a.chemistry,a.trials,a.bootstrap,a.seed)
    print('Offline study complete:',len(summary),'scenario cells;',len(obs),'chemistry diagnostics')


if __name__ == '__main__': main()
