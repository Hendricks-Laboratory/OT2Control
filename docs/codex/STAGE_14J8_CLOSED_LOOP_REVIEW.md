# Stage 14J8 — Stability-only v2 closed-loop readiness review

Status: hardware-free review and evidence-integrity patch; not physical or
chemical execution clearance.

## Scope and evidence

Manually traced default/opt-in response configuration, raw-reader evidence,
decision snapshots, per-well and condition QC, v2 and signal model refresh,
candidate selection, output metadata, and the existing physical-feasibility
and packet boundaries. No hardware, reader, robot, Pi connection, controller
launcher, live spreadsheet or credentials were used. The lab deployment was
not inspected. The working branch was Auto-RTG; an unrelated untracked
`optimizers 2.py` was preserved and not used in this review.

## Finding and correction: physical evidence identity

Before the patch, a synthetic record could name the correct logical well
and condition while its raw reader location was inconsistent with the
condition's saved physical location; v2 could still call the condition
eligible. The previous code retained both values but did not compare them.
This was a data-to-model integrity gap, not evidence that any historic run
actually mapped a well incorrectly.

The v2 controller pathway now requires each expected logical well to have a
physical reader coordinate and plate generation, an observer registration
with matching batch/location/generation, and a matching physical reader
location and batch for every decision-eligible raw scan. It canonicalizes
reader labels such as A01 and A1 without applying a robot-coordinate
translation. Duplicate physical locations and a batch spanning plate
generations are rejected. Both optional observational shadow and active v2
use this check; a failure in active v2 blocks the next selection. Legacy mode
and physical movements are unchanged. The low-level offline snapshot helper
still has an explicit optional flag so historical observational analysis can
choose its requirements rather than infer missing metadata.

The actual saved RTG_019 monitor run (38 raw scans) and 14C2 water run (13
raw scans) passed the strict identity check in offline reconstructed records;
their decision-boundary reconstructions matched full-data reconstruction.
The water run used DEBUG synthetic companion evidence originally; replaying
its separately saved raw scans is a counterfactual timing/identity test, not
evidence of chemistry or a live v2 run. RTG_019 was monitor-only. Under
illustrative settings its v2 replay still accepted only one condition, not
enough to fit a real-chemistry v2 GP.

## Synthetic integration and compatibility

An extracted-controller, hardware-free integration test constructs synthetic
raw-reader-like evidence for two seed conditions, applies physical identity
and spectral/replicate checks, fits the real local v2 and signal GP backends,
uses the existing constrained selector, feeds the selected concentration
into a later synthetic batch, and confirms both models retain all three
conditions. A deliberate physical-location mismatch then makes v2 fail
closed before another selection. Separate tests cover absent identity,
batch mismatch, duplicate locations, split plate generations, no eligible
evidence, policy mismatch, no legacy fallback, and existing constraints.
The physical-feasibility function in this integration test is a stub; this
is not an end-to-end physical protocol simulation.

Read-only source inspection compared local Auto-RTG to local Auto-main
`c2b21b5`: post-trigger and optional pre-trigger mix packet identifiers and
ghost registration match, as do their request field sets and acknowledgement
field sets. The base state protocol is v10 and the optional pre-trigger
capability is separately versioned. This is a source-level review of the
local branch only; no deployed Pi version, acknowledgement on a live socket,
pipette clearance, or physical motion was verified. This patch does not change
Auto-main or introduce packets.

## Next validation decision

A short, supervised water run is recommended for the newly integrated v2
controller route and identity/audit path, using a deliberately bounded
setup. Water will normally lack the signal needed to train a v2 model, so a
clear insufficient-evidence stop is an expected and useful result; it cannot
prove a model update or recipe selection. For a first chemistry validation,
the user must choose provisional response and QC settings; at least two
eligible conditions are needed for fitting and a subsequent feasible recipe
must be observed to demonstrate the loop. Scientific thresholds, identity,
flat-trace censoring and mixing effectiveness remain unvalidated.

The optional pre-trigger mix was added after prior chemistry evidence. Leave
it off for a narrowly scoped v2 check unless its own paired Auto-main version
and new movement have been separately reviewed and supervised in water.
Earlier post-trigger movement evidence does not validate the new pre-trigger
sequence. Neither a code review nor any synthetic result authorizes unattended
operation or assures physical clearance.
