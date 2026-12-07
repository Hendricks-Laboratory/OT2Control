# Stage 14J6 — Flat-trace uncertainty study

Status: offline exploratory study; no live response or model policy changed.

## Question and evidence

Study whether a flat-looking fixed-reference trajectory can contribute
information without being substituted with zero or automatically treated as
a failed synthesis. The synthetic timing patterns were derived from the saved
DEBUGRTG_STAGE14C2_ADAPTIVE_WATER_3 reader intervals; its synthetic DEBUG
absorbance values were **not** used as physical noise or chemistry data.
RTG_019 saved non-DEBUG raw-reader trajectory values were reanalysed
observationally. The original source files were read only.

The deterministic study used seed 1423 and 120 independent three-well
conditions per scenario cell. Seven behavior families include flat, slow
and fast decline, growth, a late peak, a fixed-wavelength proxy for band
movement, and missing endpoints. It varies initial amplitudes 0.15 and 0.55,
assumed independent noise SD 0.001 and 0.005, AR(1) correlation 0 and 0.7,
and additive drift 0 and 0.00001 absorbance/s. These are synthetic values,
not measurements of the laboratory instrument. The band-movement case is a
scalar Gaussian-band proxy, not a complete simulated spectrum. Neither
spectral QC nor the production replicate-SD gate was simulated.

## What was compared

1. The actual v2 per-well response with retrospective maximum, H=120 s,
   tolerance ±30 s, and assumed detectable decline of 0.01 absorbance.
   A simulated condition is counted complete only if all three responses
   are eligible. It is not evidence that the full production gate would pass.
2. Signed change between the first two prespecified observations, with a
   nominal 95% interval assuming the simulation's noise SD and temporal
   correlation are known. This has a different estimand: it may measure
   growth, not post-formation decay. Coverage under added drift deliberately
   tests a misspecified no-drift interval.
3. An illustrative fixed-pair left-censored normal likelihood with known
   noise and independent wells. This is an intercept-only diagnostic, not a
   censored Gaussian process and not a likelihood for the v2 maximum-selection
   mechanism. If all values are censored, the likelihood has no finite
   unrestricted maximum: the implementation returns a one-sided bound,
   not an invented maximum-likelihood estimate. That bound is derived from
   an unconditional sampling calculation; nominal coverage conditional on
   observing all values censored is not guaranteed.

## Main observations

For flat simulations with independent noise and no drift, the fraction with
all three v2 responses eligible was 0%, 0%, 0%, and 0.8% across the four
amplitude/noise combinations. Under the same idealized assumptions, the
fixed-pair nominal 95% intervals covered their fixed-pair truth in
approximately 95.0–96.4% of simulated wells. These counts demonstrate
behavior under the stated assumptions; they do not demonstrate coverage on
real chemistry or make the fixed-pair response a validated replacement. In
an illustrative flat A=0.55, noise SD 0.001 and drift 0.00001 absorbance/s
case, the misspecified no-drift interval covered its truth in 87.5% of
simulated wells. This is not an estimate of actual reader drift or laboratory
interval coverage.

On RTG_019, under a test-only 1800 s decision window, H=120 s and ±30 s
tolerance, thresholds 0.002, 0.005, 0.01 and 0.02 absorbance yielded
respectively 6, 6, 4 and 1 eligible wells out of 6. Spectral QC was not
reapplied in this sensitivity table. The thresholds are post hoc and do not
estimate reader detection limits. A missing endpoint must remain distinct
from a below-threshold measurement. Low variability can also reflect an
unsuitable or blank spectrum, so spectral evidence remains necessary.

## Recommendation

Do not replace the conservative v2 policy with the fixed-pair diagnostic or
an ordinary Gaussian GP trained on invented zeros. Develop an offline
candidate that explicitly models the actual peak-selection rule, temporal
covariance and censoring, with well/condition identity and replicate
uncertainty preserved. Compare it with the current version on synthetic
ground truth, negative controls and withheld chemistry. Do not assume a
simple left-censoring likelihood is valid for values chosen relative to a
noisy maximum; the selection process changes the distribution.

## Draft reference-scan design — not approved for execution

1. Select a blank and one optically stable, signal-bearing reference whose
   compatibility and stability are established with the lab. Prepare three
   distinct low/middle/high absorbance levels in the intended measurement
   range; exact materials and levels are decisions for the researcher.
2. As a starting layout for review, use three independently prepared wells
   for each of the blank plus three levels (12 wells total), distributed
   across the plate rather than treating consecutive serial scans as
   replicates. Predeclare physical positions and record preparation identity.
3. Use the existing reader method and blank-processing workflow, with
   repeated full spectra spanning at least the intended decision horizon
   at a realistic acquisition cadence. Save every raw file, scan interval,
   well mapping, temperature and run configuration. A separate physical
   blank must not silently be subtracted twice on top of the current fixed
   software blank; resolve the blank-correction policy before analysis.
4. Repeat on a second independently prepared plate/occasion to distinguish
   within-well repeatability, between-well variability and occasion effects.
   Plate closure, evaporation, lighting and temperature should be controlled
   and recorded. Assess reference photostability and drift rather than
   presuming the reference is perfectly constant.
5. If the researcher wants to measure effects of the existing pipette
   mixing, propose a separate paired mixing/no-mixing comparison with its
   own contamination and movement review. Do not introduce a new robot
   action as part of this offline stage.
6. Analyze fixed-wavelength residuals and scan-to-scan differences by signal
   level; estimate temporal correlation and shared drift separately from
   independent well/occasion variation. Compare optical shape and wavelength
   changes too. Reserve independent data for checking any proposed noise
   model or threshold, and report uncertainty and sample size.

This 12-well, two-occasion layout is a starting proposal, not a powered or
approved SOP. The lab must agree on materials, concentrations, plate layout,
cadence, number of scans and repetitions before physical testing. A stable
optical reference is not automatically a nanocrystal identity standard.

The `auto_stability_flat_trace_study.py` command writes a new directory with
tables, figures, a Markdown report and input SHA-256 metadata. It reads only
explicitly supplied completed trajectory CSVs and does not initialize or
control hardware. The locally generated report and plots are disposable
review artifacts; input data and reproducible analysis code remain separate.
