# Stage 14J7 — Exploratory peak-reselection uncertainty diagnostic

Status: offline research only; no live model or instrument changes.

## Question and method

The current v2 response selects the largest measured absorbance
retrospectively. A maximum selected from noisy measurements tends to make
subsequent values look lower even when the underlying signal is flat. We
tested a parametric bootstrap diagnostic that fits a single linear mean to
the full observed fixed-wavelength trajectory, simulates correlated
Gaussian noise with assumed known AR(1) covariance, reselects the maximum
in each draw, and computes a GLS loss slope after that draw's maximum.

At least three observations including and after the selected maximum are
required. A percentile interval is withheld if fewer than 80% of bootstrap
draws have an eligible slope; 80% is a test-only choice, not a calibrated
rule. The reported `naive` interval treats the selected segment as fixed
and should not be mistaken for selection-adjusted inference. The bootstrap
is a heuristic, not a selective-inference guarantee, a censored Gaussian
process, or a justified chemistry model. A single linear bootstrap mean may
be wrong for formation, nonlinear decline, spectral shift, or drift.

Known-truth simulations used seed 1423, 100 trials and 100 bootstrap draws
per trial, amplitudes 0.15 and 0.55, assumed noise SD 0.001 and 0.005,
AR(1) correlations 0 and 0.7, and drift 0 and 0.00001 absorbance/s. Cases
included flat, slow decline, growth, late peak and missing observations.
The timing source was the saved 14C2 water-run scan-start pattern only, not
its synthetic DEBUG absorbance values. This diagnostic does not reproduce
complete reader-interval eligibility or the v2 endpoint rule; it does not
apply spectral QC. Coverage is computed conditional on an interval being
available against the noiseless slope of the **selected segment**, which
can differ across trials and is not a fixed post-formation objective.

## Results and limits

In the two illustrative flat A=0.55 cells with independent noise and no
drift, only 4/100 and 3/100 trials produced an exploratory bootstrap
interval at noise SD 0.001 and 0.005, respectively. None of those few
intervals covered the selected-segment truth, but the denominators are far
too small for a precise general coverage estimate. A prespecified full-line
GLS comparator, which did not select a peak, was available in 100/100 trials
and showed 96% and 97% coverage under the correctly assumed noise model.
It is not a replacement: the full trajectory may include crystal formation
and may be nonlinear. These are simulated observations, not reader noise
or real-chemistry validation.

On the six saved RTG_019 trajectories, four exploratory bootstrap intervals
were withheld because fewer than 80% of bootstrap draws retained enough
post-peak observations; two intervals were generated. The chemistry analysis
assumed noise SD 0.003 and AR(1) correlation 0.3 without measuring either;
spectral admissibility QC was not reapplied. The values do not establish
particle identity, stability or optimizer performance.

## Disposition

Do not deploy this bootstrap as a correction to v2. Its poor availability
and dependence on a full-trajectory linear generator make it an informative
negative result, not a validated solution. Continue the conservative v2
pathway and retain raw spectra, time and censoring statuses. Further offline
work can investigate generative formation-plus-post-formation models and
censoring-aware likelihoods under explicit assumptions, but they need
careful synthetic coverage tests, measured reader variability, held-out
chemistry and separate approval before affecting selection. Reference-scan
planning remains documented in `STAGE_14J6_FLAT_TRACE_STUDY.md`; no physical
reference experiment has been approved or run by this stage.

`auto_stability_peak_uncertainty_study.py` is an isolated offline tool. Its
CSV and metadata outputs include scenario assumptions and source hashes. It
does not import or change the controller, optimizer, Pi, reader or workbook.
