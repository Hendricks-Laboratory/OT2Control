# Stage 14J3 — Provisional stability-response research

Status: in progress; offline scientific decision draft, not an approved
production contract. No robot, reader, optimizer, or scheduler changes.

## Decision being investigated

Find an optical-stability response that can support an early, supervised
closed-loop experiment without confusing a low-signal or malformed spectrum
with a good nanocrystal sample. Preserve the originally requested absolute
post-peak decline rate as an audit comparator. Do not silently re-score or
combine histories from different response definitions.

The leading candidate is a measured post-peak retention R = A_endpoint / A_peak
and time-adjusted log loss k = -ln(R) / elapsed time at one immutable,
documented reference wavelength. This is an operational optical descriptor,
not a validated first-order kinetic mechanism or proof of colloidal stability.
Peak height/wavelength, spectral shape, fitted width where justified, and
read/QC provenance remain separate evidence. Neither R nor k is approved for
production selection at this stage.

## Chemistry evidence: RTG_019

Six wells in two conditions; the saved monitor run's decision window was
1800 s after each trigger, and its minimum peak absorbance setting was 0.1.
The following are post hoc reanalyses of the same data, not independent
replications or pre-registered parameter choices:

| Post-peak H | Endpoint tolerance | Eligible wells | Both conditions complete? |
|---:|---:|---:|---|
| 120 s | +/- 15 s | 1/6 | no |
| 120 s | +/- 30 s | 6/6 | yes |
| 180 s | +/- 30 s | 5/6 | no |
| 180 s | +/- 60 s | 6/6 | yes |
| 300 s | +/- 60 s | 5/6 | no |
| 600 s | +/- 60 s | 5/6 | no |

For 120 +/- 30 s, actual post-peak intervals were 104.6–111.2 s. At both
fully available settings, retention and log loss ranked condition 0 ahead of
condition 1, as did the legacy tail-minimum and robust-slope comparators.
Three wells per condition and one run do not establish a robust ranking,
an optimal horizon, or acceptable limits. Tolerances affect endpoint
availability and should be chosen prospectively; choosing them to maximize
this dataset's score risks overfitting.

The current offline study chooses the maximum over the complete decision
window. It is retrospective: its selected peak cannot be treated as having
been known at that earlier peak time. A run may calculate it after the
decision window, using only observations whose complete reader interval is
within the window. A future online peak-confirmation policy is a separate
design. Finding a post-peak endpoint is not guaranteed by existing scheduling.

## Synthetic stress check: peak-selection bias

An exploratory, seeded simulation (Python random seed 1423) generated 3,000
trajectories per case with seven samples at 0, 105, ..., 630 s, independent
Gaussian measurement noise SD 0.003 absorbance, nominal amplitude 0.55, and
true exponential decay rates 0, 0.0002, and 0.001 per second. The existing
offline comparator selected the maximum over the complete window, then the
observed sample 105 seconds after that maximum. This is an illustrative
statistical simulation, not a measurement of reader noise or chemistry.

- True flat case: 2,574/3,000 were marked eligible and 426 had insufficient
  post-peak observations; the median eligible estimated rate was
  0.00007603/s despite a true rate of zero.
- True decay 0.0002/s: 3,000/3,000 eligible; median 0.00020018/s.
- True decay 0.001/s: 3,000/3,000 eligible; median 0.00099756/s.

The maximum-selection step and noise create apparent post-peak decline for
flat signals. Consequently, neither an arbitrary positive measured loss nor
the current `eligible` status proves a real decline. Excluding all no-decline
or late-peak wells could systematically discard the most stable recipes.
Do not treat a missing endpoint or a censored flat trace as an exact zero or
as a failed synthesis. A tested noise-aware and censoring-aware training policy
is needed before the candidate response directs live selection.

An additional exploratory 1,000-trajectory-per-cell grid used the same
seven-scan cadence and seed 1423 for flat signals, amplitudes 0.15 and 0.55,
noise SDs 0.001, 0.003 and 0.01, and AR(1) correlations 0 and 0.7. Under this
specific simulation, 841/1000 independent-noise traces and 803/1000 correlated
traces were eligible (the others had insufficient post-peak observations).
At SD 0.003, median eligible log-loss was approximately 0.0002774/s at
amplitude 0.15 versus 0.0000762/s at 0.55 for independent noise; correlated
noise gave approximately 0.0001329/s and 0.0000365/s respectively. This is
not a calibrated instrument-noise model. It illustrates that normalization
does not eliminate low-signal problems: fixed absolute noise is larger relative
to a weaker signal, so a weak flat trace can falsely look less stable too.

As a diagnostic contrast, 10,000 fixed, preselected independent sample pairs
were drawn from a flat signal (seed 1423; noise SD 0.003; separation 105 s).
Signed log rates had means approximately -0.000000022/s and +0.000000452/s
at amplitudes 0.15 and 0.55, with respective SDs 0.0002673/s and 0.0000741/s.
This illustrates the large uncertainty at low signal and the artificial bias
introduced by selecting a maximum. It is not evidence that fixed-time pairs
capture post-formation stability: they may instead measure growth. A signed
rate must not be inserted into the existing positive-only GP/log-transform
without a separately designed, tested treatment of its sign and uncertainty.

## Exploratory width sensitivity on RTG_019

The saved review bundle contains 102 observed scan/well spectra. As a
diagnostic only, scipy `find_peaks` with a 0.005 absorbance prominence threshold
identified the unfiltered global maximum as a qualifying interior peak in
71/102 spectra. With an 11-point, third-order Savitzky–Golay filter it did so
in 102/102. For the 71 matched cases, the median smoothed-minus-raw width was
-0.02 nm (range -0.40 to +0.24 nm), and the maximum's wavelength shift was
-2 to +3 nm. Width here is `scipy.signal.peak_widths` at half *prominence*,
not necessarily half-height above a physically appropriate baseline and not a
validated FWHM. The method uses a local contour and the filtered data; it must
not be described as the Kenis Gaussian/half-Gaussian fit, as direct particle
size dispersion, or as a replacement for raw evidence. Changes to smoothing,
peak-selection, baseline, overlap and limits can change availability and
interpretation. A count of numeric results is not a measure of scientific
accuracy. External code, physical baseline choices and visual/fit-residual
review remain outstanding.

## Time normalization is not interchangeable with raw retention

For example, R=0.95 at 90 s gives k=0.00056993/s; R=0.94 at 150 s gives
k=0.00041250/s. Retention ranks the first as better; time-adjusted loss ranks
the second as better. Rate normalization assumes an operational comparison
across intervals and may obscure nonlinear changes. Report actual times, and
compare conclusions across tolerance settings rather than claiming the two
metrics are equivalent when elapsed times differ.

## Fixed-wavelength loss versus the moving peak in RTG_019

For the six 120 +/- 30 s post-peak comparison pairs already selected from
the immutable run, fixed-reference retention ranged 0.9510–0.9910. In wells
3 and 5 it was 0.9510 and 0.9733, while the ratio of the two independently
located raw spectral maxima was approximately 1.0069 and 1.0102; the peak
locations shifted -8 and -7 nm respectively. These paired values do not prove
particle loss or retained particle concentration: a shift changes absorbance
at a fixed wavelength, and moving maxima have their own noise/selection bias.
The metrics represent different scientific objectives. A fixed-reference
response intentionally penalizes loss at the original wavelength, including
loss caused by peak motion; preserving a moving peak alone can conceal changes
in color, shape or composition. An explicit policy and drift reporting are
therefore required before using either as a model target.

Visual review of the saved six-well raw-spectrum atlas shows evolving main
bands and visible short-wavelength shoulders, especially for the second
condition. A minimal single-Gaussian plus linear-baseline exploratory fit to
the first spectrum of each well between 350 and 700 nm returned component
widths of about 109–115 nm and residual RMSE about 0.0066–0.0199 absorbance.
Its fitted peak centers differed from raw maxima, and no residual-structure,
uncertainty, baseline sensitivity or multi-peak validation has been completed.
The bounded illustrative fit does not establish valid FWHM, an appropriate
silver-nanocrystal model, or particle-size distribution. Neither this fit nor
the half-prominence diagnostic is proposed as production code.

## Proposed implementation plan for approval (not yet authorized)

### A. Offline response contract and synthetic/real-data validation

Implement a separately versioned response in pure, hardware-free code with a
single fixed-wavelength `post_peak_log_retention_rate` candidate. Define the
operational goal as retaining optical response at the first valid observed
peak wavelength; report spectral shifts and moving-peak diagnostics separately.
Use actual real scans and a predeclared post-peak H and endpoint tolerance,
both explicitly configured and recorded. Calculate only after the well's
trigger-based decision horizon, using full reader intervals within it. The
retrospectively selected observed maximum is a calculation anchor, not a claim
of real-time detection, and t0 stays trigger completion. H=120 s and tolerance
30 s are only an exploratory starting pair, not a validated or hard-coded
default. Preserve raw rates, retention, elapsed times and legacy-v1 metrics.

Create distinct, auditable states for valid evidence, spectral-QC failure,
missing endpoint, peak at/near decision boundary, uncertain or undetectable
decline, invalid ratios, and incomplete replicates. A noise threshold cannot
be invented from uncalibrated laboratory data. Test a configured detection
limit or explicit uncertainty model against flat, growth, decay, nonlinear,
drift, blank mismatch, missing and correlated-noise synthetic trajectories.
When a value is censored, do not fabricate zero, a poor score, a good score, or
an exact response. Initial model compatibility may exclude censored outcomes
with a clearly visible reason; if too few training conditions remain, stop
before selecting a new recipe. This is conservative but can lose the most
stable candidates; evaluate censored-likelihood or noise-aware alternatives as
a separate versioned model design rather than pretending the existing
positive-log GP supports censoring.

Keep all well outcomes, mappings, excluded observations and scan timestamps;
create a condition-level result with a predeclared replicate completeness and
variability policy. No repeated scan is a new recipe or independent replicate.
Stage 14I QC rules need independent scientific review and explicit user bounds
before becoming model eligibility: a passing screen cannot prove crystal
identity. Keep FWHM diagnostic-only until a model, baseline, uncertainty and
chemistry-specific plausibility have been validated. The public CdSe repository
lists training/model notebooks and data; the spectral fitting routine and
license were not established from the inspected listings. Do not copy code
without confirming source and reuse permissions.

Validate Python 3.9, deterministic synthetic fixtures, snapshot boundaries,
missing/late/out-of-order intervals, plateau/flat/rising trajectories,
noise/multiple peaks, spectral QC, condition identity and replicate policies.
Reanalyse RTG_019 observationally without rewriting saved raw evidence. This
part changes no controller, optimizer, Pi or workbook.

### B. Model integration and supervised validation

After A's evidence is reviewed, connect only the approved response version to
stability-only model training and feasible recipe selection. Explicitly label
model target, units, configuration, counts and rejection reasons in reports,
checkpoints and plots. Separate histories/compatibility checks prevent mixing
legacy absolute-loss and new normalized-response targets; do not silently
reinterpret checkpoints. Preserve cumulative training, uncertainty units,
all source/tip/volume/plate/true-zero feasibility checks, and condition-level
replicate handling. Training updates must be atomic. Exclude missing or
censored values rather than recoding them; stop explicitly if insufficient
eligible conditions exist or no feasible candidate is available.

Use source-level cross-branch contract review, Python 3.9 compilation,
synthetic integration and failure-path tests, full relevant regressions and
saved-run replay before any physical run. If timing or scan scheduling is
changed, require an explicitly supervised bounded water debug of those paths;
otherwise decide the necessary water checkpoint after the actual diff and
evidence review rather than assume it away. A first small supervised chemistry
optimization is a separate approval gate. The later target-wavelength-plus-
stability mode and new FWHM-driven objectives are outside this implementation.

## Provisional disposition for a future contract

1. Preserve fixed-wavelength raw spectra, timing, peak, endpoint, raw loss,
   retention, log loss, and original legacy metric separately.
2. Require documented raw-spectrum signal and admissibility checks before
   training; Stage 14I is currently monitor-only and is not proven to confirm
   nanocrystal formation. Establish material-appropriate limits with the user.
3. Treat missing endpoints, a peak at the decision boundary, uncertain
   decline, and low/invalid signal as explicit non-numeric or censored states.
   Distinguish insufficient observation from physically invalid chemistry.
4. Preserve well-level evidence and condition-level replicate completeness,
   spread, and exclusions. Never represent correlated repeated scans as
   independent recipes. Define an explicit minimum replicate and variability
   policy before model integration.
5. Investigate uncertainty-aware/noise-aware estimation or censored responses
   offline before deciding how a GP can learn from near-flat trajectories.
   A conventional GP must not receive arbitrary numeric substitutes.
6. Keep peak drift, shape and FWHM diagnostic. The Kenis InP Gaussian-mixture
   and CdSe half-Gaussian approaches inspire comparative testing, but neither
   establishes a correct model or particle-size distribution for silver
   nanocrystals. Manual inspection, fit residuals, uncertainty, failed fits,
   model assumptions and independent material evidence remain necessary.

## Remaining work before a response decision

- Repeat synthetic tests across amplitudes, correlated noise, flat/rising and
  plateau traces, early/late or multiple peaks, nonlinear decay, and missing
  endpoints. Quantify selection bias and ranking changes.
- Compare plausible peak definitions, fit/baseline approaches and uncertainty
  using the 102 immutable RTG_019 spectra; do not modify raw data. Verify any
  external code's source, license and suitability before copying or executing.
- Evaluate whether a practical endpoint and finite observation window can be
  scheduled for realistically late-forming wells without hiding missing data.
- Propose model training/selection behavior for valid, censored, and invalid
  outcomes, plus a supervised first chemistry test and stop conditions.
- Obtain explicit approval of the versioned response, QC bounds and any
  deployment-changing plan. This research memo does not authorize activation.

Sources: Vikram et al. (2021), https://doi.org/10.1039/D1NR05497J;
Xu et al. (2024), https://doi.org/10.1021/acs.chemmater.3c02751.
