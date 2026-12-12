# Auto Mode Validation Notes

**Repository:** Hendricks-Laboratory / OT2Control  
**Branch context:** Historical stable baseline plus active Auto-RTG development record
**Stable branch:** `Auto-RTG-v1`
**Active development branch:** `Auto-RTG`
**Prepared for:** Branch-local documentation / validation notes  
**Originally prepared:** 2026-06-08  
**Updated through:** 2026-11-14

---

## Purpose

This note documents the **stable v1 Auto mode implementation and validation status** based on the branch history, dry/debug output, water-only testing, RTG_008 real-reagent validation, later RTG_009/DEBUGRTG output validation, replicate-QC and report work, lifecycle-coordinated plotting, cumulative GP-history repair, corrected 2D heatmap orientation, and the July 13, 2026 stable-checkpoint debug run and post-fix design-space plot validation.

It is intended as a branch-specific record of:

- what has been implemented,
- what has been validated,
- what design decisions were made,
- what remains deferred,
- and what the next development steps should be.

> [!NOTE]  
> This note is **not** intended to describe the whole shared `OT2Control` repository.  
> It specifically documents Auto mode branch work around autonomous reaction selection, true-zero reagent handling, volume feasibility, mixed mask optimization, cumulative GP model history, model-performance logging, lifecycle-aware plotting, debug exports, terminal-output capture, reporting, and protocol validation.

---

# Current Auto-RTG Development Record — Complete Reconciliation, September 7, 2026

> [!IMPORTANT]
> The older sections below preserve historical `Auto-RTG-v1` validation
> evidence. This section is authoritative for active work on `Auto-RTG`.
> `main` and `Auto-RTG-v1` remain protected; development stays on `Auto-RTG`.
> Statements in the historical sections that describe acquisition modes,
> source-volume preflight, or other features as deferred are not current
> `Auto-RTG` status.

## Reconciliation scope and code identity

This current record was reconciled against the complete repository range from
the pre-Auto-RTG baseline branch to the active branch, rather than against one
recent feature commit only.

| Item | Reconciled value |
|---|---|
| Baseline branch and commit | `Auto` at `356971a` (`Last TODO`) |
| Initial reconciliation snapshot | `Auto-RTG` at `b152ed1` (`Update Auto-RTG validation record for current report features`) |
| Last reviewed Auto-RTG code commit | `9c83b94` (`Add audited optical-stability reporting and QC exports`) |
| Paired Pi development revision | `origin/Auto-main` at `65aad07` (`Validate temperature-controlled Auto preparation water on the Pi`) |
| Relationship | `Auto` is an ancestor of `Auto-RTG`; the merge base is `356971a` |
| Reviewed range | `Auto...Auto-RTG`, containing 238 commits |
| Files changed in the range | Controller, optimizer, Pi-protocol, checkpoint, run-state, synchronization, preparation, plot/report, test, and governance/documentation code; generated run artifacts remain excluded |
| Latest focused validation | Stage 9 preparation work was closed under the accepted controlled-debug review and configuration refinements; Stages 10–11 retain their recorded hardware-free validation scope. The 2026-09-11 controlled Stage 12C dry debug passed the bounded plate-shake monitor contract, including the corrected reader-shake command and in-window active-set membership. The 2026-09-14 Stage 12D controlled dry debug produced complete manifest-linked exports, interval-aware trajectory/QC evidence, and final reporting. Stages 12E and 12F-C/D/E/F are implemented and hardware-free validated; Stage 12F-G adds a default-off synthetic-evidence harness solely to exercise the stability-only lifecycle during its required controlled dry debug. Python 3.9 compilation, focused tests, and the complete 404-test suite passed. This harness preserves and validates raw reader data before substituting only model-facing DEBUG-only evidence. It does not clear chemistry, unattended operation, large cohorts, or scientific use of synthetic outputs. |

The reconciliation inspected current controller, optimizer, robot-container,
plot/report, state/recovery, preparation, and test code as well as the
accumulated Git history. Automated validation did not run a controller
launcher, robot, plate reader, credential workflow, or live protocol.
Controlled dry-debug observations cited below are human-supervised lab evidence
and do not establish real-chemistry or unattended-run clearance.

## Pre-stability checkpoint — `Auto-RTG-v1.2.0`

On 2026-09-07, the local branch `Auto-RTG-v1.2.0` was created at commit
`5feb18f` (`Document Stage 12 stability-mode plan`). It is the preserved
pre-implementation checkpoint for the nanocrystal optical-stability project.
`Auto-RTG` remains the sole working branch for all later Stage 12 work.

The checkpoint contains the current Auto-RTG behavior through the completed
Stage 9 preparation work, Stage 10 fault-evidence contracts, and Stage 11
local Live-Run workbook/recovery work. It also contains the initial Stage 12
planning record, but **no Stage 12 stability code**: it does not add stability
Header parsing, reader scans, shaking behavior, manifests, metrics, QC, a
second GP, or stability-directed recipe selection.

This checkpoint is a rollback and comparison baseline, not a claim of new
physical validation. Its documented evidence remains the stage-specific
hardware-free and controlled-debug evidence already recorded below; it does
not establish real-chemistry clearance, unattended-run clearance, or physical
validation of the planned stability feature.

## Current branch purpose

`Auto-RTG` is a target-seeking, physically constrained Bayesian-optimization
workflow. It proposes robot-executable formulations near a requested λmax
target while retaining condition-level replicate QC, cumulative GP history,
true-zero masks, water/overflow feasibility, and controller-owned stopping.

The optimizer and protocol path accept a general number of variable reagents.
Two-variable GP-surface visualizations remain direct physical concentration
maps. The established three-variable conditional slice atlases are retained.
For four or more variable reagents, Auto-RTG now generates every two-reagent
conditional GP slice, freezing all remaining reagents at one shared
QC-aware reference recipe (the best QC-approved observed condition when
available). These are paginated into readable atlases and saved individually,
alongside mean, uncertainty, target-probability, and feasibility-overlay
variants. Higher-dimensional plots are conditional views, projections, or
summaries; they do not claim that a two-dimensional image fully represents the
corresponding chemistry space.

The active branch also supports ordered acquisition portfolios. A `core3`
batch compares `exploit`, `explore`, and `balanced` selections from the same
current QC-approved cumulative GP model; the modes do not maintain isolated
model histories. Each selected condition is then measured with its configured
duplicate count and returns through the usual QC/model-update pathway.

## Implemented active-branch capabilities

| Capability | Current status | Validation scope |
|---|---|---|
| Constraint-aware volume-feasible maximin initial design, cumulative GP history, and post-update plot refresh | Implemented | All-ON seed pools are directly sampled from the executable transfer-volume simplex; true-zero and restrictive custom-bound cases retain the mask-aware feasibility-filtered path. Synthetic five-variable volume, final-guard, cumulative-history, and timing regression tests; controlled debug-output review |
| Physical recipe constraints: overflow, water top-off, 5 uL executable-transfer bounds, mixed masks, and all-off exclusion | Implemented | Isolated feasibility, mask, and controller-handoff tests |
| `exploit`, `explore`, `balanced`, and `target_ei` acquisition modes | Implemented | Synthetic scoring and controller/optimizer integration tests; dry-debug review |
| Selective true-zero variable-reagent masks | Implemented | Header normalization, controller-bound/repair, mask, and feasibility-overlay regression tests |
| Ordered `acquisition_modes` portfolios and `core3` | Implemented | Synthetic portfolio/controller handoff tests |
| QC-approved condition-level target-EI incumbent | Implemented | Synthetic incumbent and stop-eligibility tests |
| Friendly `portfolio_min_distance` inputs plus numeric values | Implemented | Header normalization tests |
| Condition-level replicate QC, GP-training eligibility, and controller-owned target stopping | Implemented | Isolated condition/QC/stop-eligibility regression tests; saved-run review |
| Configurable condition target tolerance and replicate-SD target-decision gate | Implemented | Header and target-decision regression tests |
| Two-variable GP mean/uncertainty heatmaps and matching mask-aware feasibility overlays | Implemented | Static/synthetic orientation, continuous 0–5 uL exclusion, exact-zero edge, all-off exclusion, and rendering-semantics tests |
| Three-variable mean, uncertainty, target-probability, and mask-aware feasibility slice atlases | Implemented | Static/synthetic conditional-slice, true-zero/mask feasibility, and tolerance-propagation tests; controlled debug-output review |
| Four-or-more-variable all-pair conditional GP slice atlases and standalone slices | Implemented | Synthetic four-variable pair/held-recipe, true-zero/mask feasibility, rendering/path validation, compact atlas-layout regression checks, and full hardware-free test suite |
| Dimension-aware design-space plots and portfolio trace with mode-specific markers | Implemented | Isolated plot-classification and marker/error-bar legend tests, plus collision-aware condition-label and compact-header layout checks |
| Categorized Auto plot folders and plot manifest | Implemented in `cf2fcb9` | Python 3.9 compilation and isolated path tests |
| Condition-level recipe-concentration history plots | Implemented | Variable-only and complete-recipe grouped bar charts use executed final concentrations in mM, write under `Plots/recipe_history`, obey plot profiles, append to the plot manifest, and appear in the final report; isolated lifecycle, report, data-contract, and rendering tests |
| Controller-side source-volume preflight and reserve volume | Implemented | Isolated fail-closed preflight tests; needs run-specific source-inventory review |
| Calibrated robot-side tube tare defaults with controller-side legacy-offset retirement | Implemented; static/synthetic validation passed | Pi runtime owns calibrated 2 mL, 15 mL, and 50 mL tare constants. Auto rejects a nonzero historical Header offset rather than double-correcting measured source mass. Physical weighing remains human-verified. |
| Terminal verbosity and lifecycle progress messages | Implemented | Header normalization and source-level lifecycle review |
| Portable Auto model checkpoint packages (`save` and `import` modes) | Implemented | Hardware-free JSON/NumPy archive round-trip, integrity, manual inbox and prior-run source selection, immutable lineage copy/provenance, compatibility, fresh reconstruction, Header, and save-boundary tests |
| Stage 1 controller-local live-run journal | Implemented; normal dry debug passed | Two one-well controlled dry runs produced immutable parsed input/Header/runtime snapshots, valid SHA-256 manifests, atomic finalized state, and ordered lifecycle events through batch completion and finalization. It is local-only and fail-closed; it does not add cloud synchronization, Pi state, recovery prompts, or change scientific/model behavior. Python 3.9 contract, journal durability, failure-path, and static controller-placement tests passed. |
| Stage 2 local Live workbook and offline sync queue | Implemented; hardware-free validation passed | Every durable Stage 1 revision now atomically refreshes `Live_Run/<effective-data-dir>_LIVE.xlsx`, then preserves a checksum-identified per-revision snapshot before adding it to `Run_State/pending_cloud_sync.jsonl`. The queue supports strict FIFO replay through an injected adapter, stops on the first failure, and preserves unsynchronized order. No Drive adapter, credential access, or remote request is configured yet, so normal Auto execution remains offline-capable; a controlled local-workbook dry debug is still required before a later, separately approved Drive integration. |
| Stage 3 Pi `Auto-main` compatibility snapshot | Implemented; controlled dry debug passed | The separately deployed `Auto-main` Pi branch reports a versioned, read-only state snapshot before Auto execution begins. The controller validates the protocol/tare-calibration contract, records the accepted snapshot in durable run state, and rejects incompatible deployments. This does not modify the protected Pi `main` checkout or change transfer behavior. |
| Stage 4 exact Pi next-batch resource preflight | Implemented; hardware-free and controlled dry-debug validation passed | With `auto_source_volume_check=required`, the controller retains its aggregate source audit and sends the exact next-batch transfer plan to `Auto-main`. The Pi non-mutatively simulates current per-container usable volume, same-name backup selection, pipette-size-dependent transfer steps, and fresh-tip availability. A structured deficit rejects the batch before execution; a passed allocation is journaled. Controlled dry tests confirmed a valid backup allocation, insufficient-source rejection, and an `H12` one-tip rack rejection before liquid transfer. Isolated backup-switch, source/reserve, insufficient-tip, malformed-payload, no-mutation, configured-tip-suffix, and controller fail-closed tests passed. |
| Stage 6 same-container source-refill hold | Implemented; controlled dry-debug exercised | A recoverable source-volume deficit enters a durable, operator-supervised pre-batch hold. The only inventory-changing action is `refill_same_container`: the Pi validates the exact existing source identity, stale-revision guard, calibrated tube tare, nonnegative mass, and tube capacity before updating only that tube’s inventory. The controller refreshes its audit cache and re-runs both aggregate and exact Pi preflights on the unchanged dataframe before any transfer. `retry_preflight` performs no inventory mutation; `end_run` fails closed. New sources, concentration/deck/labware changes, recipe regeneration, and unattended continuation remain out of scope. |
| Stage 8 complete tip-rack replacement hold | Implemented; controlled dry-debug exercised | An insufficient-tip deficit can pause only at a safe pre-batch boundary. The operator may replace the complete rack set for one affected pipette, the Pi resets those configured rack positions, and the controller re-runs exact preflight before the unchanged batch proceeds. The flow is terminal-only, durable, and fails closed for partial, stale, malformed, or declined actions. |
| Between-batch identical plate replacement | Implemented; controlled dry-debug exercised | Plate-capacity preflight warns rather than blocks when a run may outgrow one plate. At a completed-batch boundary, the operator may replace the same plate type and position; the controller records a new physical plate generation while preserving globally unique logical condition/well audit identities. A batch larger than one plate remains rejected. |
| Auto output-directory collision isolation | Implemented; dry debug passed | A repeated Header `data_dir` prompted for exact `yes`, created the first unused `_N` sibling, and preserved separate output and `Run_State` records. Noninteractive collisions fail closed. The requested and effective directories are retained in the runtime baseline and final report. |
| Auto early terminal transcript | Implemented; normal dry debug passed | Auto buffers Header parsing, safety warnings, and output-directory collision messages in memory after the Header download. Once the approved per-run `Debug/terminal_output.txt` can be opened, it prepends that transcript and continues normal live capture. The July 29 `DEBUGRTG_STAGE1_5` audit confirmed the buffered setup record and live-capture marker were present in the saved log, while the copied interactive terminal showed the expected later live-capture marker. Early setup failure restores normal streams and creates no transcript artifact. |
| Import-only run-context lineage, tabular snapshots, final cross-run plots, and reporting | Implemented | Existing-output imports flatten and checksum-identify ancestor runs without nesting; they export de-duplicated native condition and well-level replicate CSV snapshots plus source-availability diagnostics. Final import-only plots provide separate current-run-only and cumulative-lineage λmax progress and replicate views from those flat snapshots, with run identity and provenance-aware semantics. The final report describes lineage scope, source availability, condition/replicate row counts, raw-scan deferral, and links the generated cross-run figures. Manual checkpoint imports remain model-only. Raw scan ingestion remains deferred. Python 3.9 isolated lineage, branching, duplicate-conflict, legacy, tabular-history, cross-run rendering, and report tests passed. |
| Shared seed/optimizer λmax extraction | Implemented | The seed batch and every later optimizer or imported-continuation batch use one class-scoped blank-correction and scan-quality helper; isolated regression test prevents a seed-local helper scope failure |
| SciPy boundary-status recovery | Implemented | Deterministic optimizer recovery test |
| Current-controller completion report marker | Implemented | Saved-log regression test; a normal Auto completion is no longer reported as `Unknown` |
| Configured target-stop, acquisition, and portfolio report provenance | Implemented | Hardware-free report regression test with an early-stop condition and physical replicate-well locations |
| Labeled raw well-level Auto export | Implemented | Hardware-free export regression test; exported columns identify final-reaction concentration in mM and measured λmax in nm without changing internal training data |
| Reader-oriented report appendix and plate-reuse guidance | Implemented | Hardware-free report regression tests for appendix ordering, physical well span, remaining sequential capacity, and next-well recommendation |
| Objective UV scan-quality diagnostics | Implemented, warning-only by default | Records blank-corrected peak height and 300/1000 nm boundary maxima; legacy worksheets retain warning-only behavior |
| Boundary-aware exact-λmax routing | Implemented, opt-in | `boundary_aware` excludes only exact 300/1000 nm maxima from exact-λmax QC/training and target decisions while preserving raw outcomes |
| Usable-spectrum probability classifier and conditional/joint maps | Implemented, observational | Cumulative binary GPy classifier learns interior versus exact-boundary outcomes; it does not yet affect acquisition or stopping |
| Imported-continuation reaction and batch numbering | Implemented in `248d95d` | A resumed run continues numbering above its imported history instead of restarting at zero; isolated tests assert no duplicate batch/reaction keys and cover the exact key-name defect that caused the reset |
| Per-row Auto run provenance (`executed_in_current_run`, `origin_run_directory`) | Implemented in `248d95d` | Distinguishes conditions this run physically executed from inherited checkpoint history, and survives multi-generation imports; physical-well reporting is scoped to locally executed rows |
| Inherited seed-design figure and report labeling | Implemented in `248d95d` | An imported run titles seed figures and report headings `Inherited Seed Design (from <run>)`, naming the run that built the seed rather than the immediate import source |
| Auto design-space gridline styling | Implemented in `4ae04b1` | Green dashed gridlines drawn behind plotted points across every design-space dimensionality, including the 3D pane grid, which ignores ordinary Matplotlib grid keyword arguments |
| Pairwise/parallel label and higher-dimensional atlas layout | Implemented | Pairwise and parallel-coordinate condition labels move text only through deterministic non-overlapping positions while plotted recipes remain exact. Shared title/legend headers and higher-dimensional atlas spacing are compacted without changing 300-DPI export or GP/feasibility grid density. Standalone slices retain their centered axis-label/colorbar group and compact annotation band. Source-level layout regression tests and synthetic Matplotlib rendering passed. |
| Stage 9.0/9A grouped Auto preparation schema and planner | Implemented; hardware-free validation complete | `auto_preparation` now describes one stock source group, a working concentration, a destination labware/container type, and `tube_count × final_volume_per_tube_uL`. The pure `C_stock × V_stock = C_working × V_final` manifest expands deterministic per-tube and group-total transfers, rejects invalid dilution or 0–5 uL transfers, and fails closed for unknown stocks or output-name collisions. Physical capacity is deliberately deferred to Auto-main runtime geometry; the misleading legacy `Tube20000uL` identifier is not used as a capacity authority. |
| Stage 9B Auto-main group reservation | Implemented; static/synthetic contract validation complete | `auto_preparation_mode=required` performs a versioned, read-only Auto-main reservation handshake before seed generation. Auto-main validates stock-group and selected-water availability using its whole-aspiration backup-source simulation, checks runtime destination-tube capacity, and reserves distinct empty locations in a copied deck view. Explicit ordered `destination_locs` and `destination_deck_positions` bind a group to declared `empty` locations; blank retains compatible-empty allocation. Per-row `water_source_policy` defaults to location-based `auto`, while `temperature_controlled` requires water physically placed on the temperature module and `ambient` requires ordinary water outside it. The internal key `ColdWaterC1.0` remains a compatibility name only; Header temperature controls heating or cooling. |
| Stage 9C grouped preparation execution and activation | Implemented; controlled-debug closure accepted | Auto-main rebuilds and compares the reservation against current source state before the first liquid move, claims all reserved destinations, then performs water → stock → mix once per tube. The early controlled run completed the physical sequence and Pi acknowledgement but controller activation failed closed on a stale manifest key (`stock_reagent`). Commit `882b1d1` aligned activation with the planner’s canonical `stock_source_group` and per-tube volume fields; later controlled-debug review and configuration refinements closed Stage 9 for project planning. Completed same-name working tubes are registered as a `MultiContainer` for normal automatic source switching. This closure does not claim exhaustive physical validation of every optional preparation topology; those remain targeted future checks when used. |
| Stage 10A interrupted-run fault evidence contract | Implemented; hardware-free validation passed | Adds terminal preparation-fault and partial-batch-fault contracts plus an atomic local `Run_State/Fault_Evidence/<fault_id>/` package writer. Records retain the last durable event, explicit physical-outcome uncertainty, exception summary/trace, batch context, and optional planned protocol CSV. Duplicate evidence is refused and an interrupted package is never exposed at its final path. This stage does not yet catch controller faults, alter Auto-main/Pi behavior, synchronize a Live workbook, retry, resume, train a model, or finalize a normal report after a fault. |
| Stage 10B controller fault classification and evidence capture | Implemented; hardware-free validation passed | The real Auto controller now classifies only failures after preparation dispatch or a durable executing/measuring/processing batch boundary. It writes immutable local evidence before recording the terminal fault lifecycle state, preserves the original exception, and bypasses generic `close_connection()` completion saving so it cannot create a normal checkpoint, report, model update, retry, or continuation after a potentially partial operation. Earlier setup/preflight failures retain legacy handling. No Auto-main/Pi behavior, physical stop command, Live-workbook fault display, or recovery action is added. |
| Stage 10C terminal-fault Live workbook display | Implemented; hardware-free validation passed | After the Stage 10B terminal transition is durable, the local `Live_Run/*_LIVE.xlsx` mirror receives a read-only `Fault Disposition` sheet. It prominently identifies the fault ID, scope, physical-outcome certainty, last durable event, local evidence location, and required human review. It queues the rendered mirror for the existing future-sync mechanism only; it accepts no operator input and does not resume, retry, update a model, create completion output, or alter Auto-main/Pi behavior. |
| Stage 11A retired remote-publication boundary | Offline test-only historical code; not integrated | `auto_live_run_remote.py` is a dependency-free contract that was never connected to the controller. It does not load a cloud SDK or credentials, make a network call, change the Pi, alter the original workbook, or operate on remote files. It is retained as inert historical test coverage and is not the planned Drive publication mechanism. |
| Stage 11B Lab-PC synchronized Live output | Revised direction; no direct cloud integration | The uncommitted Drive-API publisher prototype was removed. The supported Drive-visible path is the existing desktop synchronization of `/mnt/c/Users/science_356_lab/Robot_Files/Protocol_Outputs`; the controller-written status workbook already renders below each normal run folder in `Live_Run/`. A later operator-action workflow will use a separate workbook in that same directory and retain terminal entry as the offline fallback. No API client, credential access, network call, second cloud namespace, or original-workbook modification is part of this design. |
| Stage 11C1 separate local operator-action workbook shell | Implemented; hardware-free validation passed | At local live-journal initialization, Auto atomically creates one non-overwriting `Live_Run/<run>_OPERATOR_ACTIONS.xlsx` beside the regenerated status workbook. Its instructions, inactive request metadata, and response fields establish the future synchronized-action schema without accepting any response. Status refreshes never overwrite this separate file. No Drive API, network, credential access, original-workbook change, Pi action, recovery action, recipe, model, or execution behavior is added. |
| Stage 11C2 active same-container source-refill workbook response | Implemented; hardware-free validation passed; controlled dry debug required | Only the existing source-volume pre-batch hold may activate the separate action workbook. A request binds the run ID, fresh request ID, held batch/action, expected post-activation journal revision, permitted terminal-equivalent actions, and exact preflight candidates. The standard-library XLSX reader accepts only a matching, explicitly confirmed response (`REFILL` plus listed candidate and finite measured mass; `RETRY`; or `END`). Invalid/stale/mismatched responses write a durable rejection and receive a new request identity without changing Pi state. A valid refill still uses the existing Pi mass-refresh and unchanged-batch preflight path; terminal recovery remains the offline fallback. No Drive API, credentials, remote calls, recipe/model changes, new Pi command, or unattended continuation is added. |
| Stage 12A optical-stability configuration and metric contract | Implemented; Python 3.9 compilation and hardware-free synthetic tests passed; no dry debug required | `auto_stability.py` provides a pure, monitor-only Header parser and deterministic fixed-window post-peak metric. Missing settings remain inert (`off`). Monitor mode requires an explicit final non-water trigger reagent, positive observation window, signal floor, and cadence interval. The validated baseline pair is `plate_shake`/`cadenced_active_set`; the later bounded Stage 13D-D pair is `pipette_mix`/`each_completion`, while all unpaired or unknown values fail closed. This configuration component itself does not access hardware, QC, GP, or acquisition behavior. |
| Stage 12B observer and scan-manifest foundation | Implemented; Python 3.9 compilation and hardware-free transition/source-contract tests passed; no dry debug required in isolation | For a real monitor-mode run only, the controller initializes an atomic `pr_data/auto_stability_scan_manifest.csv` plus `pr_data/stability/raw_scans/`. It records each configured-trigger transfer as **pending** at dispatch, then promotes that well only after a recorded controller completion point. Stage 12C uses the existing Pi transfer `ready` acknowledgement to establish a per-well controller-observed completion reference; it remains explicitly distinct from a direct dispense timestamp. The observer reserves deterministic unique raw-scan paths without creating a scan file. Stage 12B itself introduced no reader call, plate shake, new Pi packet, model update, or recipe-selection behavior. |
| Stage 12C active-set shake/scan scheduler | Implemented; hardware-free scheduler/source-contract tests and controlled dry debug passed; closed as bounded plate-shake monitoring only | In monitor mode, the final trigger reagent is dispatched one well at a time so each well receives an explicit Pi `ready`-acknowledged controller timestamp; source choice, transfer volume, and tip policy remain unchanged. After the completed trigger cohort, Auto performs one standard 30 s whole-plate shake followed by one unmerged scan of every eligible active well. Each raw CSV moves to its reserved `pr_data/stability/raw_scans/` path without entering the legacy aggregate reader file. Manifest schema v3 records the immutable logical-well→physical-reader-location mapping in addition to the per-well completion basis, observation reason, mixing mode, shake duration/interval, and reader start/end UTC interval. `cadenced_active_set` adds unshaken scans only while wells remain within their configured window; `each_completion` is deliberately rejected because it cannot create a time-resolved trajectory with the current nonperturbing whole-plate policy. Every batch waits until active windows are closed before later selection. Missing reader output, mixed-batch scans, or invalid reader locations fail closed. This changes Lab-PC reader behavior only; no new Pi packet or Auto-main change is introduced. |
| Stage 12D stability reporting and QC | Implemented; controlled dry-debug closed for the bounded monitor/reporting contract | `auto_stability_reporting.py` is a pure post-run analysis layer. It classifies reader intervals, retains every manifest-linked observation in the trajectory/timing audit, and allows a stability metric only when the full reader interval lies within the well’s window. It reports requested-versus-observed cadence without claiming a serial reader met a fixed cadence. The controller reloads immutable raw scans only through the saved logical-well→reader-location mapping, applies the established Auto blank correction to a deep in-memory copy, and refuses to infer a missing historical layout. It exports timing, trajectory, well-metric, condition-summary, and QC CSVs under `pr_data/stability/`; condition summaries preserve missing replicates rather than shrinking a denominator. The 2026-09-14 controlled dry debug recorded two trigger wells, three raw scans, six fully in-window trajectory rows, two correctly excluded low-signal metrics, one no-eligible-wells condition summary, and the final plot/report. The closeout patch makes the live countdown erase shorter prior text and makes QC explanations identify the actual metric gate. Monitor-mode stability data do not affect λmax GP training, recipe selection, target stopping, or robot behavior. |

### Stage 12C controlled dry-debug closure — 2026-09-11

The controlled dry debug in
`DEBUGRTG_STAGE12C_STABILITYcorrection2` completed normally after the
reader-shake integer-normalization correction. It validates the bounded
Stage 12C scheduler contract, not real chemistry or long-cohort throughput:

- two independent sodium-borohydride trigger completions were durably
  recorded before either well became active;
- the reader accepted one standardized 30 s whole-plate shake;
- raw scan `0001` retained both active reader wells (`A01`, `B01`) without
  entering the legacy aggregate scan;
- raw scan `0002` retained only `B01`, correctly excluding `A01` after its
  own 180 s observation window elapsed;
- the ordinary Auto scan remained a separate compatibility acquisition; and
- the manifest, raw files, terminal transcript, and final run journal all
  completed without a controller/reader fault.

The run also establishes important bounded-mode limitations. The first raw
scan began 69.1–85.6 s after the two trigger acknowledgements because reader
staging and the whole-plate shake precede it; it is therefore a timestamped
first post-trigger observation, not a per-well `t0` measurement. The second
raw scan began within B01's 180 s window but its full reader interval ended
after that boundary. The current manifest correctly preserves the interval,
but Stage 12D must classify interval/window relationships explicitly before
using a scan in a stability metric. Likewise, a requested cadence is a
minimum scheduler target rather than a guaranteed physical interval while
the single reader also services the ordinary Auto scan and protocol work.

Stage 12C is consequently closed only for the following controlled policy:
one shake per completed trigger cohort, subsequent unshaken cadence scans,
and no later batch until every active window closes. It must not be presented
as large-batch stability-optimization clearance. The targeted pipette-mixing
follow-on below is the required route to efficient overlapping active cohorts
without repeatedly perturbing older trajectories.

### Stage 12D controlled dry-debug closure — 2026-09-14

The controlled dry debug in `DEBUGRTG_STAGE12D_REPORTING` finalized normally
with a two-well trigger cohort, a 360 s observation window, a requested 60 s
cadence, and plate-shake monitoring. It validates the bounded reporting/QC
contract, not real nanocrystal stability or stability-directed selection:

- both sodium-borohydride trigger transfers were durably recorded before the
  wells became active;
- three unmerged raw active-set scans were retained under
  `pr_data/stability/raw_scans/`, with immutable logical-well to reader-location
  mapping for both wells;
- all six reader intervals were wholly inside their respective observation
  windows and were therefore retained as metric-eligible trajectories;
- the serial reader deferred the two cadence scans by about 24.5 s and 24.3 s;
  the timing audit accurately labels that observed behavior instead of claiming
  a fixed 60 s cadence;
- the dry blank-corrected peaks were below the configured 0.1 absorbance
  threshold, so both well metrics were correctly excluded as `low_signal` and
  the condition summary preserved its two-well denominator as
  `no_eligible_wells`; no artificial stability rate was created; and
- the stability trajectory plot, final report, run journal, and all five
  stability CSV exports were present with no controller/reader fault.

The human-visible countdown initially left duplicate terminal characters when
its text shortened (for example, `10 s` to `9 s`) and could end at `1 s` when
the deadline arrived during a sleep interval. The Stage 12D closeout patch
clears the trailing text and prints an explicit `0 s` boundary without altering
the monotonic deadline or reader scheduler. It also corrects the final
`low_signal` QC explanation so it names the signal threshold rather than the
separate interval-eligibility gate. These presentation/audit-text corrections
do not alter physical execution, raw data, timing eligibility, metric
calculation, λmax QC, model training, recipe selection, or target stopping.

### Stage 12E companion stability-model implementation — 2026-09-14

Stage 12E introduces `auto_stability_model.py`, a separate cumulative
`GPy.models.GPRegression` over **condition-level** optical-stability outcomes.
It does not reuse, replace, or mutate the primary target-wavelength
`OptimizationModel`, its `optimizer.X/Y` history, λmax QC, target stopping,
acquisition scoring, or any robot/reader command.

- The physical response remains the Stage-12A/12D post-peak loss rate in
  absorbance/s. Eligible positive rates are transformed internally to
  `log10(loss_rate_absorbance_per_s)` for regression; the raw rate and the
  normalized recipe remain in the training audit.
- A condition is accepted only when Stage-12D classifies it `complete`:
  every expected physical replicate has an eligible stability metric, the
  condition mean loss rate is finite and positive, and every executed variable
  concentration maps into the current normalized bounds. Ordinary λmax QC is
  intentionally independent rather than being misapplied as stability QC.
- Imported λmax-history conditions, partial/no-signal trajectories, missing
  condition provenance, invalid rates, and invalid/out-of-bounds recipes are
  retained as explicit rejections in
  `pr_data/stability/stability_model_training_audit.csv`; they cannot become
  stability evidence by implication.
- The controller refreshes this companion model only after the Stage-12C
  observation window is closed and ordinary condition provenance has been
  recorded. It rebuilds from complete current-run history, writes a companion
  `stability_model_state.csv`, and refuses a refresh that would regress the
  accepted cumulative count. A load, export, or numerical failure is
  report-only in `monitor` mode and cannot interrupt the existing λmax run.
- At least two accepted conditions are required before the companion GP is
  labeled fitted. The one-condition state is retained as audit history but is
  honestly labeled insufficient. No prediction drives an Auto recipe in this
  stage; Stage 12F must add and validate that explicit selection contract.

Hardware-free Python 3.9 compilation and 41 focused Stage-12A–E unit/source
tests passed, including condition eligibility/provenance, log-target mapping,
import exclusion, cumulative fitting, atomic numerical failure, prevention of
history regression, and source-level proof that the refresh path does not
invoke selection, λmax-model update, Pi communication, or execution. No dry
debug is required for Stage 12E alone.

### Stage 12F-A target-then-stability configuration contract — 2026-09-16

Stage 12F-A recognizes `auto_stability_mode=target_then_stability` without
silently treating it as monitoring. It requires the ordinary enabled-stability
Header settings plus an explicit positive finite
`auto_stability_replicate_log10_loss_rate_sd_max`, expressed in
`log10(absorbance loss / second)` units. This is the future condition-level
replicate-variability ceiling; it has no default because its scientific
strictness must be chosen deliberately.

The controller validates the final trigger-reagent order and requires the
single legacy `exploit` acquisition interface, no portfolio, and at least
three physical duplicates. It then intentionally raises a clear pre-hardware
validation error. Thus Stage 12F-A changes no scan, shake, robot, Pi,
primary-GP, stability-GP, or recipe-ranking behavior. `stability_only`,
pipette mixing, no-added mixing, `target_ei`, and `core3` remain unavailable
for active stability selection until their dedicated design and validation.

### Stage 12F-B target-then-stability selection — 2026-09-17

Stage 12F-B enables the explicitly configured
`auto_stability_mode=target_then_stability` pathway on the Lab PC only. It
does not change Auto-main/Pi code, reader command syntax, plate-shake policy,
ordinary `off`/`monitor` Auto behavior, primary wavelength-GP history, target
stopping, source-volume preflight, or controller-side recipe validation.

- The existing primary wavelength GP remains the first lexicographic gate.
  The optimizer searches only candidates that retain all ordinary mask,
  exact-zero, executable-transfer, water-top-off, overflow, and controller
  volume rules. Where the trigger reagent is a variable, its OFF masks are
  excluded before optimization rather than repaired after selection.
- When the companion stability GP has fewer than two accepted conditions, the
  run is explicitly labeled `lambda_bootstrap_stability_model_insufficient`
  and uses the existing target-distance (`exploit`) objective with the trigger
  mask still ON. A companion reporting/fit failure instead blocks the next
  proposal before new wells, reader work, or liquid handling.
- Once fitted, the companion GP predicts
  `log10(loss_rate_absorbance_per_s)` independently. It ranks only numerically
  found candidates whose primary-GP mean lies within the existing Header
  wavelength tolerance. The lower predicted log loss rate wins; no arbitrary
  wavelength/stability weighted sum is introduced. If that constrained search
  finds no target-compatible physically executable result, it explicitly falls
  back to the wavelength-target objective rather than selecting a stable blank.
- Active stability training additionally requires a finite replicate sample SD
  on the log10 loss-rate scale and rejects a complete condition that exceeds
  the explicit Header limit
  `auto_stability_replicate_log10_loss_rate_sd_max`. Raw loss-rate SD and all
  rejected provenance remain in the stability audit CSV.
- Selection-time stability status, companion model state, trigger-mask policy,
  target compatibility tolerance/count, predicted log loss-rate mean/SD, and
  raw-unit loss-rate conversion are retained in the condition performance log
  and recipe-design provenance. The final report distinguishes passive
  monitoring from active lexicographic selection.

Hardware-free validation on 2026-09-17 used Python 3.9.6. Compilation,
AST/duplicate-method checks, focused synthetic target-first/stability-second
tests, mask/trigger/fallback tests, model-QC tests, controller source-contract
tests, and the complete 375-test suite passed. The full suite includes legacy
mask-selection, controller handoff, report, volume, import, and checkpoint
regression coverage. This is not physical clearance: the required next gate
is the third human-controlled dry debug with `target_then_stability` enabled
and a safe small batch before any chemistry run.

### Stage 12F-C standalone stability-only configuration contract — 2026-09-18

The scientific priority has been refined: standalone optical-stability
selection precedes the optional target-then-stability hybrid. Stage 12F-C now
accepts `auto_stability_mode=stability_only` as a deliberately **target-free**
Header contract on the Lab PC.

- `target` and `target_tolerance_nm` must both be blank or omitted. This is
  checked in the shared Header parser before Auto-specific configuration, so a
  blank spreadsheet cell represented internally as `NaN` is handled as blank
  rather than producing an accidental numeric wavelength objective.
- It requires explicit user-selected
  `auto_stability_min_peak_absorbance`,
  `auto_stability_max_peak_absorbance`, and
  `auto_stability_signal_confidence_z`, and
  `auto_stability_replicate_log10_loss_rate_sd_max` values. The upper bound
  must be strictly above the lower bound. `signal_confidence_z` makes the
  required predictive interval explicit rather than hiding a confidence rule.
  These are scientific run settings, not hidden code defaults.
- The current protocol validates trigger order, plate-shake cadence, the
  single `exploit` interface/no portfolio, and at least three physical
  duplicates exactly as for other active stability modes. It records that no
  wavelength target, target stopping, or lambda-selection gate is configured.
- The launcher then fails closed before constructing the legacy
  target-seeking `OptimizationModel`, starting a simulation, connecting to the
  Pi, or sending reader/robot work. Stage 12F-D through 12F-F must add the
  separate optical-signal model, selector, and controller lifecycle before
  this mode can execute.

This stage does not alter Auto-main/Pi, reader command syntax, shakes, scan
scheduling, ordinary λmax optimization, λmax QC, target stopping, source
preflight, or existing `target_then_stability` behavior. Hardware-free
validation used Python 3.9.6: compilation, focused Header/controller tests,
and the complete 378-test suite passed. It is configuration validation only;
it requires no dry debug and is not physical clearance.

### Stage 12F-D reference-peak signal companion model — 2026-09-18

Stage 12F-D adds the independent optical-signal evidence needed before a
future stability-only selector can reject blank, weak, or saturated candidates
without reintroducing a hidden wavelength target.

- Stage-12D condition summaries now separately aggregate finite
  fixed-reference peak absorbance across the planned physical replicate set.
  `condition_signal_status` is `complete`, `partial`, or
  `no_eligible_signal_wells`; it does not alter the established
  `condition_stability_status` or loss-rate QC.
- A finite reference peak is retained as signal evidence even if its trajectory
  was low signal or had no observed post-peak decline. Low and high signal
  observations are therefore not silently discarded before later candidate
  bounds are applied.
- `auto_stability_signal_model.py` provides a distinct cumulative GPy
  regression from normalized recipe to raw blank-corrected reference-peak
  absorbance. It has its own state, units, audit fields, and atomic
  no-history-regression guard; it cannot mutate the lambda-max GP or the
  Stage-12E loss-rate GP.
- Training requires complete current-run manifest provenance and an exact
  recipe mapping. Imported lambda-only history, missing/partial evidence,
  duplicate identities, orphan summaries, and out-of-bounds recipes receive
  explicit rejected audit records. Signal bounds are deliberately not training
  exclusions: they are future user-selected candidate constraints.

This is still a pure model/reporting layer. It adds no controller model
refresh, candidate selection, simulation, reader/robot command, Auto-main/Pi
change, target-stopping change, or normal Auto behavior change. Hardware-free
validation used Python 3.9.6: compilation, aggregation/reporting coverage,
signal model eligibility/provenance/atomicity/prediction tests, legacy
loss-model tests, and the complete suite passed. A dry debug is not useful
until controller lifecycle and selection work exists.

### Stage 12F-E target-free stability-only optimizer — 2026-09-18

Stage 12F-E implements the model-side stability-only selector, without yet
wiring it into controller execution.

- `auto_stability_signal_confidence_z` is now required for
  `auto_stability_mode=stability_only`. For every candidate, the signal model
  must predict an entire interval
  `peak_mean ± z × peak_SD` inside the user-selected minimum/maximum
  reference-peak absorbance range.
- Existing mixed-mask candidate generation remains the only source of
  candidates. Exact-zero masks, executable transfers, water branches,
  overflow, and volume feasibility are all preserved. A variable trigger is
  required ON through the existing mask pathway; it is never repaired after
  selection.
- Only candidates that pass the physical gates and the whole signal interval
  gate can be ranked. The selected candidate minimizes predicted log10
  post-peak loss rate; uncertainty provides deterministic tie breaking but is
  not mixed with absorbance or wavelength units in a weighted objective.
- Both companion models must be fitted. There is no lambda-max prediction,
  target fallback, model bootstrap fallback, relaxed signal bound, or recipe
  return when evidence is insufficient or no candidate qualifies. A structured
  fail-closed metadata record preserves all per-mask rejection diagnostics.

This stage changes no controller call site, recipe dispatch, robot/reader
command, Auto-main/Pi behavior, primary lambda GP, target stopping, or normal
Auto mode. Stage 12F-F must explicitly instantiate/refresh both models,
connect this selector at the safe next-batch boundary, and export its
provenance before a controlled dry debug is appropriate.

### Stage 12F-F target-free stability-only controller lifecycle — 2026-09-18

Stage 12F-F completes the Lab-PC-only controller path for
`auto_stability_mode=stability_only`. It is intentionally a distinct
execution route rather than a variation of ordinary wavelength-target Auto.

- Each run begins with the existing volume-feasible maximin seed design. It
  requires at least two unique seed conditions and three physical duplicates
  per condition. After each completed batch, the Stage-12D immutable
  trajectory/reporting data rebuild both current-run companion GPs: one for
  log10 post-peak loss rate and one for reference-peak absorbance.
- Subsequent batches call only `getNextStabilityOnlyReaction`. It retains the
  complete pre-existing mask, true-zero, executable-transfer, water top-off,
  overflow, source, and controller recipe checks. The trigger variable, when
  variable, remains ON through mask generation. A candidate must place its
  full predicted reference-peak interval (`mean ± z × SD`) within the Header
  absorbance bounds; among eligible candidates, the predicted log loss rate is
  minimized. A missing, insufficient, or failed companion model, or no
  eligible candidate, blocks before a new recipe/well/robot command.
- Ordinary λmax scans remain required raw protocol evidence, but are labeled
  `audit_only`. They are not used to initialize or update the ordinary lambda
  GP, calculate target error, select recipes, synchronize target-EI, stop the
  run, produce lambda-GP plots, or create/import checkpoints. The raw export
  names this column `lambda_max_nm_audit_only`.
- This mode requires `auto_model_checkpoint_mode=OFF` and
  `auto_plot_profile=off`; its final report and the stability CSV suite record
  the target-free selection contract and both companion model states. The
  existing λmax workflow, `off`, `monitor`, and `target_then_stability` routes
  are unchanged. Auto-main/Pi code is unchanged.
- The legacy `DummyMLModel` preflight simulator has no target-free
  companion-model lifecycle, so this mode fails clearly before physical work
  when simulation is requested. Use `--no-sim` for the controlled physical dry
  debug; this is a limitation of the old simulator, not a model fallback.

Hardware-free validation used Python 3.9.6. Python compilation, AST and
duplicate-method checks, synthetic controller-lifecycle tests, target-free
selection/model tests, backward-compatible controller extraction tests, and
the complete 399-test suite passed. This is not chemistry clearance. The next
required gate is a controlled `--no-sim` dry debug that verifies the seed
batch, active-well stability scans, both model-refresh audits, target-free
selection provenance, ordinary wavelength audit labeling, and the fail-closed
no-candidate/model-failure paths.

### Stage 12F-G controlled dry-debug synthetic-evidence harness — 2026-09-20

The next required Stage-12F gate is a physical `--no-sim` dry debug. Empty
plates cannot supply scientifically meaningful nanocrystal trajectories, so
the ordinary stability-only lifecycle would correctly fail before it could
exercise its second (stability-selected) batch. Stage 12F-G adds an explicitly
default-off, **DEBUG ONLY** harness for that narrow validation purpose:

- Header value `auto_stability_debug_mode` accepts `off` (the backward-
  compatible default) or `synthetic_companion_evidence`. The latter is valid
  only with `auto_stability_mode=stability_only`; it is rejected for `off`,
  `monitor`, and `target_then_stability` rather than silently changing an
  ordinary run.
- The physical protocol, trigger timing, plate shake, raw stability scan
  schedule, source/volume/tip checks, reader acquisition, and all controller
  hard stops remain unchanged. Every manifest-linked raw reader file must
  still be loaded and blank-corrected through the normal path. A missing or
  non-finite raw reader spectrum fails closed; the fixture cannot cover up a
  reader/manifest failure.
- Only after that raw-data verification, deterministic bounded synthetic
  spectra are supplied to the established reporting and two companion-model
  paths. They are keyed to the same immutable raw-scan IDs, logical wells,
  timestamps, and condition/replicate provenance. Replicates agree exactly;
  distinct conditions have distinct synthetic trajectories, allowing the
  loss-rate and signal GPs and the target-free selected-batch path to be
  exercised without claiming an optical measurement.
- Every affected performance row, reporting row, model-training row, model
  state, live-journal event, final report, and the dedicated
  `pr_data/stability/stability_debug_synthetic_evidence.csv` audit file is
  marked with `stability_evidence_source=synthetic_companion_evidence` and
  `debug_only=true` as appropriate. The ordinary raw reader files and scan
  manifest remain separately preserved. The fixture is never a checkpoint,
  import, or scientific-history source.
- A lifecycle defect found while preparing this gate was corrected: the shared
  reporting helper now recognizes `stability_only` alongside monitor and the
  hybrid mode. Without that correction, both required stability-only
  companion-model refreshes would fail after a seed batch.

Hardware-free validation on Python 3.9.6 passed: compilation, AST and
duplicate-method checks, the focused Stage-12 tests, and the complete
404-test suite. Pure tests prove raw-pair verification, synthetic trajectory
ordering, replicate agreement, condition-level reporting eligibility, and
fail-closed behavior on a missing reader pair. This does **not** clear the
physical dry debug, chemistry, unattended operation, or scientific use of
the resulting synthetic outputs. The next gate remains a controlled
`--no-sim` dry debug with this Header value enabled, followed by human review
of the manifest, raw reader files, DEBUG-only evidence CSV, both companion
model audits, selection provenance, and final report.

### Stage 12F-G dry-debug startup contract correction — 2026-09-21

The first controlled `--no-sim` dry-debug attempt stopped before the controller
opened a robot or plate-reader connection. The Stage 12F-G controller emitted
new durable stability-only journal milestones, but the corresponding names had
not yet been registered in the shared live-run event schema. The journal
correctly failed closed rather than writing an unvalidated event. A legacy
generic error path then attempted portal cleanup even though no portal had
been created, obscuring the actionable setup exception with a secondary
`AttributeError`.

The correction registers all five Stage-12 stability-only milestones with the
canonical journal contract: debug-fixture enabled, stability batch measurement
completed, companion models refreshed, stability batch completed, and
stability run finalized. The Auto error handler now preserves an original
pre-connection exception without attempting nonexistent portal cleanup. An AST
regression test additionally requires every literal controller event and
transition name to be schema-approved, preventing the same integration gap
when later milestones are added.

Hardware-free validation on Python 3.9.6 passed: compilation, focused journal
and fault-handler contract tests, a direct journal-write check for every new
event, and the complete 406-test suite. This correction changes no recipe,
source-volume, reader, shake, scan, Pi/Auto-main, or chemistry behavior. The
controlled `--no-sim` dry debug remains the next required gate.

### Stage 12F-G companion-model NumPy boundary correction — 2026-09-21

The next controlled `--no-sim` dry debug successfully completed its first
stability-only seed batch: all six trigger transfers, the 30 s whole-plate
shake, three preserved raw active-set scans, immutable manifest records, and
the new stability-only journal milestones were recorded. The run then stopped
before creating a stability-selected batch because both companion-model refresh
functions received the controller's normal NumPy variable-reagent array but
used a Python truthiness fallback (`variable_reagents or []`). A multi-element
NumPy array intentionally has no single Boolean value, so both refreshes
reported the same ambiguity error and the stability-only selection gate failed
closed before any further recipe, well, or robot command was created.

The correction changes those two pure model-input boundaries to treat only
`None` as a missing reagent sequence; normal lists and the controller's NumPy
arrays are now accepted identically. Focused regression tests exercise the
exact two-variable NumPy input for both loss-rate and reference-peak training
builders. Python 3.9.6 compilation, focused stability/lifecycle tests, AST
checks, and the complete 408-test suite passed. This changes no recipe,
transfer, source-volume, reader, shake, scan, Pi/Auto-main, or chemistry
behavior.

The required next gate is a repeat of the same controlled `--no-sim` dry
debug. Acceptance requires both training-audit CSVs to contain the two
accepted seed conditions, both companion-model states to be `fitted`, one
stability-selected follow-up batch to be selected and executed, and the final
DEBUG-only reporting/export path to complete. The preserved raw reader files
remain the validation source for reader/manifest integrity; synthetic evidence
remains model-facing dry-debug evidence only and is not chemistry clearance.

### Stage 12F-G controlled stability-only dry-debug closeout — 2026-09-21

The repeat controlled `--no-sim` dry debug completed successfully as
`DEBUGRTG_STAGE12F_2` on Auto-RTG commit `8e48d68`. It preserved six immutable,
manifest-linked active-set reader files after nine confirmed trigger transfers:
three scans for the two seed conditions and three scans for one subsequent
stability-selected condition. All 25 DEBUG-only synthetic-evidence records
first verified their corresponding preserved raw-reader spectrum. Both the
loss-rate and reference-peak companion models fitted from the two seed
conditions, the stability-only selector produced one physical-volume-feasible
and signal-compatible follow-up condition, and both models finished with three
accepted condition-level records. The durable run journal reached `finalized`.

The run also demonstrated two deliberate Stage 12C limitations rather than
failures: requested cadence was deferred by the serial reader and recorded as
such, and scan intervals that crossed an individual well's fixed observation
window end were retained but excluded from its metric. The dry debug used
`synthetic_companion_evidence`; it validates execution, timing provenance,
manifest integrity, reporting, companion-model refresh, and fail-closed
selection flow, but is not nanocrystal chemistry evidence or chemistry
clearance. A nonblocking empty-legend message came from the ordinary overlay
plot operation on the dry plate and did not affect stability artifacts.

### Stage 13 per-trigger adaptive monitoring refinement — 2026-09-21

Stage 12 remains the validated interim plate-shake implementation. It records
one controller-observed trigger time per physical well and scans an active set,
but it waits for a completed trigger cohort, applies one whole-plate shake, and
blocks the following batch until the fixed observation windows drain. It must
not be represented as the final long-cohort stability workflow.

The documented Stage 13 direction is a targeted-pipette-mixing and per-trigger
active-set scheduler. After **each** confirmed final-trigger transfer, Auto
will record that physical well's `t0`, mix only that newly completed well, then
perform one immutable reader acquisition over every still-active well from the
current and all earlier batches. A completion-triggered acquisition must not be
silently coalesced away. Cadenced scans may occur only between trigger events
when useful; their actual timing remains auditable and they must not duplicate
the required completion-triggered acquisition. Older wells must never be
whole-plate re-shaken or re-pipette-mixed merely because a later well was
created.

Stage 13 separates the following scientifically distinct time concepts:

| Term | Contract |
|---|---|
| **Trigger `t0`** | The controller-observed completion of the final trigger transfer for one physical well; never a batch timestamp or assumed reader time. |
| **Decision horizon** | A fixed, common post-trigger interval used to derive comparable per-well metrics and the QC-approved condition-level aggregate that may train/select the stability GP. |
| **Maximum observation window** | The longest period for which an individual well may remain under extended monitoring. It may exceed the decision horizon. |
| **Plateau confirmation** | A post-decision-horizon, adequately sampled, adequate-signal finding that the recent tail is no longer changing within configured statistical/noise limits across multiple scans. It is not a visual judgement or a one-scan result. |

Each physical well retains its own timestamped trajectory, blank/signal status,
and stability metric. Replicates are independent observations for trajectory
QC and aggregation, but they are **not** independent duplicate GP recipe
points: the stability and signal GPs continue to receive only one
QC-approved condition-level summary per recipe. This prevents a condition from
receiving extra model weight merely because it has more valid replicates.

A well remains active only while it is within its own maximum observation
window and has neither a confirmed plateau nor a terminal QC-invalid state.
Once no further recipe batch is scheduled, Auto enters a final monitoring-drain
phase and ends only after the active-well set is empty. Thus earlier batches
can continue contributing extended trajectories while later batches are
prepared, and the final batch remains observed until every well has either
plateaued, expired, or reached a terminal QC outcome. A condition may become
decision-ready after its fixed horizon while its individual wells remain active
for extended reporting; extended observations must not make GP training targets
non-comparable across conditions.

For backward compatibility, the future configuration contract must preserve
current fixed-window runs. The existing `auto_stability_observation_window_s`
will remain accepted and map to equal decision and maximum windows unless the
new explicit decision/max-window settings are supplied. Adaptive retirement
must be opt-in until hardware-free and controlled dry-debug validation is
complete. No Stage 13 change may weaken transfer, volume, source, mask,
replicate-QC, or reader-provenance safeguards.

### Stage 13A lifecycle contract implemented — 2026-09-21

Stage 13A adds no Pi command, robot movement, reader call, scheduler change,
optimizer-selection change, or workbook requirement. It adds a pure,
synthetically tested lifecycle contract in `auto_stability_lifecycle.py`:

- distinct fixed decision-horizon and maximum-observation-window concepts;
- pending, active, decision-ready, plateau-confirmed, maximum-window-expired,
  and terminal-QC-excluded well states;
- a quantitative plateau candidate rule requiring a valid signal, an observed
  post-peak decline, sufficient post-peak observations, and sustained bounded
  recent absolute slopes;
- a prohibition on plateau or terminal low-signal retirement before the fixed
  decision horizon; and
- condition readiness that requires every uniquely named replicate to be
  decision ready, preserving one condition-level GP observation rather than
  duplicate well weighting.

Current workbooks remain behaviorally unchanged: their existing
`auto_stability_observation_window_s` is mapped internally to both future
horizons and the retirement policy remains `fixed_window`. Adaptive retirement
is only a pure, uncalled contract until the later per-trigger scheduler stage
deliberately enables it. The existing Stage-12C scheduler continues to use
only its validated single observation window.

### Stage 13B/13C targeted-mix boundary — 2026-10-02

Stage 13B is the narrowly scoped **Auto-main** capability already isolated on
the separate `Auto-main` branch: it accepts one exact completed Auto-well mix
request, validates the current well/plate/trigger/tip state, uses its
dedicated-tip policy, and returns a completion acknowledgement. It is not a
generic mix endpoint and has not changed `main`. Its physical behavior still
requires the separately supervised water-only validation described below.

Stage 13C now adds the matching **Lab-PC controller contract**, but does not
schedule or send it in an ordinary Auto run. It creates a versioned request
only from a fresh reader-location cache and matching plate generation, writes
both journal and stability-manifest intent records before dispatch, and accepts
only an exact successful Pi acknowledgement. A timeout, malformed packet,
rejection, or restart leaves a durable unacknowledged/rejected record and
raises; the action is never resent automatically. The existing Header parser
continues to accept only `plate_shake`, so this dormant contract cannot change
current Stage-12 transfer, reader, or mixing behavior. Stage 13C raised the
observer manifest to schema v4 solely to add structured targeted-mix
provenance; reporting continues to read earlier v3 manifests by named columns.

### Stage 13D-A cross-batch active-set contract — 2026-10-02

Stage 13D-A adds only a pure, dormant planning boundary for the later
per-trigger scheduler.  It does not add a Header option, Pi packet dispatch,
reader operation, plate motion, targeted mix, transfer, model update, or
ordinary Stage-12 behavior change.  `auto_stability_per_trigger.py` accepts
only active completed wells with an explicitly registered physical identity
(plate generation, mapping revision, deck position, and reader coordinate),
evaluates every well through the Stage-13A lifecycle policy, and returns one
ordered `each_completion` scan plan.

The plan deliberately allows wells from earlier batches **only** when all
still-active wells resolve to the same physical plate identity. It includes
decision-ready wells until they retire, reports lifecycle-retired wells
explicitly rather than dropping them silently, and refuses mixed generations,
mapping revisions, deck positions, duplicate reader locations, missing
identity, future activation times, or unknown trajectory evidence. The
observer's schema-v5 identity-registration event records controller-resolved
mapping provenance without claiming that a scan occurred. A later 13D-C
scheduler must make retirements durable, obtain the Stage-13C targeted-mix
acknowledgement, reserve the raw scan, and only then operate the reader; no
runtime call site invokes this contract yet.

### Stage 13D-B targeted-mix resource preflight — 2026-10-02

Stage 13D-B extends the existing exact next-batch Pi preflight with a
backward-compatible schema-v2 request only for the future `pipette_mix`
policy. It interleaves one dedicated P300 mixing-tip simulation immediately
after each planned final-trigger transfer, preserving the same dirty-tip
replacement and post-mix fresh-clean-tip policy that the independently
validated Stage-13B action will use. The result retains an auditable
per-well `targeted_mix_requirements` record alongside ordinary source and tip
requirements, and fails before any transfer when aggregate rack inventory is
insufficient.

Schema-v1 requests and responses are unchanged for all current
`plate_shake` runs. The current Header parser still rejects `pipette_mix`, so
this stage sends no new Pi packet in an executable Auto run, moves no robot
hardware, consumes no tips, and does not change reader, source, recipe, QC,
or model behavior. The Pi validates that each requested mix is bound to an
ordered final-trigger transfer and that its 20 uL one-cycle conservative plan
fits the expected well volume; the later physical action will still perform
the stricter live plate, well-history, pipette, and actual-volume checks
immediately before movement. Python 3.9 compilation, static duplicate-method
checks, controller contract tests, Pi preflight/targeted-mix tests, malformed
request rejection, non-mutation tests, and diff checks passed. No physical or
controlled dry-debug claim is made at this preflight-only stage.

### Stage 13D-C acknowledged-mix scan-planning contract — 2026-10-02

Stage 13D-C adds a stricter, still-pure companion to the Stage-13D-A planner.
Before a future `each_completion` reader acquisition can be planned, every
active well must have exactly one successful Stage-13C targeted-mix
acknowledgement with the same logical well and batch identity. The returned
plan preserves the already-validated completion ordering, physical plate
identity, lifecycle retirement, and nonduplicative reader layout, while also
recording the acknowledged action ID associated with each planned well and
the triggering well. A missing, unacknowledged, duplicate, mismatched-well,
or mismatched-batch action fails closed before a reader reservation can exist.

This contract writes no new manifest event when it plans: the existing
acknowledgement is already durable evidence, and a later runtime stage must
make lifecycle retirement durable, reserve an immutable raw path, and only
then operate the reader. It does not enable the Header values, send a Pi
packet, move a pipette, consume a tip, shake or move a plate, scan a reader,
change recipes/models/QC, or alter the validated `plate_shake` scheduler.
Python 3.9 compilation, pure planner/observer regression tests, the focused
Stage-13C handshake tests, the 92-test stability suite, AST duplicate-method
checks, and diff checks passed. No dry-debug or physical-execution claim is
made at this planning-only stage.

### Stage 13D-D bounded per-trigger runtime integration — 2026-10-02

Stage 13D-D connects the previously isolated contracts only for the exact
paired Header policy `auto_stability_mixing_mode=pipette_mix` and
`auto_stability_scan_schedule=each_completion`. After each existing
per-well trigger-transfer `ready` acknowledgement, the controller refreshes
and records that well's plate identity, records targeted-mix intent, requires
one exact successful Auto-main acknowledgement for the fixed one-cycle 20 uL
P300 mix, then plans and reserves one unmerged reader scan. The scan includes
only acknowledged-mix active wells and retains the existing reader-access
sequence, but does **not** issue a whole-plate shake. The cohort finalizer is
explicitly inert for this policy, so it cannot add a second scan or re-mix the
completed wells.

This is intentionally a **bounded first runtime integration**, not the full
Stage 13D cross-batch scheduler. It accepts active wells only from the current
batch and preserves the existing post-batch fixed-window drain. Later drain
scans use the configured cadence without any additional mix and record
`mixing_mode=none`; the required completion-triggered scan alone records
`mixing_mode=pipette_mix`. Cross-batch overlapping monitoring, separate
decision/max-window Header controls, adaptive plateau retirement, and final
empty-active-set drain remain later work. The ordinary
`plate_shake`/`cadenced_active_set` path is unchanged.

Hardware-free source-extracted tests cover Header pairing, fail-closed
unpaired runtime configuration, transfer-ready → identity → request → exact
acknowledgement → strict plan → scan ordering, no cohort scan after the
per-well path, unshaken reader provenance, and fixed-window policy behavior.
The 2026-10-04 pre-debug review also confirmed that the active development
machine exposes `/usr/bin/python3` as Python 3.9.6: compilation plus 79
focused controller/observer/packet compatibility tests passed without
hardware access. The paired Auto-main review requires protocol
`auto-main-state-v10`, which fail-closes older Pi builds before batch
execution and requires the physical mixing instrument to be one verified P300
(300 uL) rather than silently falling back to another pipette. A combined
source/diff review and 45 focused Auto-main contract tests also passed. No
robot, reader, server, or protocol was run. The next required evidence is a
human-supervised water-only dry debug on the separately validated Auto-main
build; this documentation does not establish physical clearance or
chemical-use clearance.

### Stage 13D-D reader-to-robot coordinate correction — 2026-10-07

The first supervised water-only Stage 13D-D attempt correctly stopped before
the targeted P300 mix began. The ordinary trigger-transfer packet names only
the logical Auto well, which the Pi resolves through its own native physical
container registry. The new targeted-mix packet additionally carries an
explicit physical-well assertion. The controller's established location cache
intentionally stores reader-layout coordinates for scans, so the initial
packet accidentally supplied reader `A1` where the Pi's registered physical
well was `E1` on `platereader4`.

The controller now performs the inverse conversion only while building that
explicit Pi assertion. It uses the pre-existing 96-entry bidirectional
reader/OT-2 translation table, verifies that the mapped labware agrees with
the cached plate deck position, and fails closed before dispatch on a blank,
unknown, non-integral, non-reader, or cross-plate location. The reader cache,
reader scan layouts, ordinary logical-name transfer packets, Pi mapping, and
Auto-main code are unchanged. The adjacent immutable observer record retains
the reader coordinate, while the targeted-mix intent/acknowledgement retains
the native Pi coordinate, making both dialects auditable without expanding the
wire schema.

Hardware-free validation on Python 3.9.6 verified all 96 mappings are unique
and plate-matched, cross-checked the saved failed-run physical and translated
well maps, rejected an intentionally cross-plate cache before a packet could
be sent, exercised both reader plates, compiled the affected files, and
passed the focused Stage 13 suite plus all 452 local tests. This correction
does not prove physical liquid placement or mixing. A fresh human-supervised
water-only run must confirm that the first request for logical reader `A1`
contains native `expected_loc=E1`, receives a successful Pi acknowledgement,
and only then begins the first targeted mix and reader acquisition.

### Stage 13D-D/13E supervised six-well water debug — 2026-10-07

The supervised water-only run
`DEBUGRTG_STAGE13_PREP_PIPETTE_WATER_1_3` completed the first physical
validation of the bounded per-trigger path after the coordinate correction.
It prepared one 1,000 uL working tube, executed six trigger transfers, and
received six exact Auto-main acknowledgements for the fixed targeted-mix
configuration: one dedicated right-arm P300 tip, one 20 uL aspiration/dispense
cycle, and the configured 2 mm 96-well clearance for each completed well.
Human observation reported no collision or unintended movement. This validates
the configured conservative movement only; it is not a chemical-mixing-quality
claim and does not validate a larger mix volume or additional cycles.

Each trigger well followed the intended individual lifecycle: pending trigger
dispatch, controller-observed transfer completion, resolved reader/native Pi
identity, durable targeted-mix intent, successful mix acknowledgement, and an
unmerged `each_completion` reader acquisition. The manifest contains 51 events
and seven immutable raw active-set scans. The six completion-triggered scan
sets contained 1, 2, 3, 2, 2, and 3 acknowledged-mix active wells,
respectively, followed by one one-well cadence scan. Those changing counts are
expected: earlier wells expire from the 240 s fixed observation window while
newer wells are still active; they do not mean that activation or scanning was
skipped. Every one of the six logical wells has its own trigger timestamp,
physical reader location, raw-scan membership, trajectory rows, and two
metric-eligible observations. Boundary-spanning intervals were retained as raw
evidence and correctly excluded from the metric rather than being relabeled as
valid observations.

This run used the explicit `synthetic_companion_evidence` debug harness. Raw
reader files were still required, acquired, and manifest-linked, but the six
model-facing well metrics, condition summaries, and companion-model training
records are labeled `debug_only=true` and are not nanocrystal stability
evidence. The run validates physical mixing, per-well activation, exact
controller/Pi handoff, reader scan membership, timing provenance, individual
trajectory accounting, and the synthetic debug lifecycle. It does **not**
validate chemistry-derived stability metrics, mixing sufficiency for the real
reaction, cross-batch active-well overlap, adaptive plateau retirement, or
stability-directed chemistry selection. The relevant artifacts are
`pr_data/auto_stability_scan_manifest.csv`,
`pr_data/stability/stability_well_trajectories.csv`,
`pr_data/stability/stability_well_metrics.csv`,
`pr_data/stability/stability_scan_timing_audit.csv`, and
`pr_data/stability/stability_debug_synthetic_evidence.csv` inside that run
folder.

### Stage 13D-E fixed-horizon cross-batch implementation — 2026-10-08

Stage 13D-E now has a branch-local code implementation, validated by Python
3.9 compilation, source-structure checks, hardware-free synthetic tests, and
the controlled fixed-window cross-batch water validation recorded below. It
has not received chemical validation.

For the exact `stability_only` + `pipette_mix` + `each_completion` policy, the
Header may now separate the positive decision horizon
`auto_stability_decision_horizon_s` from the positive maximum audit window
`auto_stability_max_observation_window_s`; the maximum must be at least the
decision horizon. Older workbooks that provide only
`auto_stability_observation_window_s` remain single-window compatible because
that value supplies both horizons. Separate horizons fail closed outside this
exact targeted stability-only policy, rather than silently changing monitor or
target-then-stability behavior.

At the decision horizon, each condition receives an immutable, auditable
snapshot based only on intervals fully contained in that condition's decision
window. The stability and reference-peak companion GPs consume those frozen
condition-level records for subsequent selection. Reader observations continue
until each individual well reaches its maximum window, but those extended
measurements are audit-only: they cannot revise an earlier selection snapshot.
The run exports frozen decision condition and per-well CSVs plus a lifecycle
audit containing trigger, plate identity, decision-horizon, and retirement
events.

The Stage 13 per-trigger reader path can now scan the union of current and
earlier active wells only when they share the same physical plate generation,
mapping revision, deck slot, and reader plate identity. It never remixes or
reshakes older wells. A new plate replacement is blocked while any active
trajectory remains, preventing cross-plate ambiguity. The final run drain
continues only audit collection through the individual maximum windows. This
stage deliberately does not add adaptive plateau retirement, alter the P300
mix command, alter tip use, alter ordinary Auto behavior, or change Auto-main
or Pi packets.

The next required gate is a supervised two-small-batch water-only debug with
the decision horizon shorter than the maximum window. It must inspect
same-plate mixed-batch scan membership, trigger-to-reader timestamps,
decision-snapshot immutability, companion-model provenance, extended audit
records, and the fail-closed plate-replacement boundary before any chemistry
or unattended use.

### Stage 13G-B supervised mix-calibration Pi boundary — 2026-10-16

Stage 13G is a deliberately separate, supervised calibration workflow for
selecting a future production well-mixing cycle count. It is **not** the
ordinary stability mixer and must not be used to infer stability chemistry.
The reviewed calibration geometry is exactly one P300 `mix(1, 150 uL, well,
rate=1.0)` at 2 mm aspirate and dispense clearance in one 200 uL well. The
planned controller workflow will assemble the well from one 180 uL base source
and one final 20 uL trigger source, acquire a baseline, then perform ten
separate mix/scan cycles. The staged two-dye assay uses robot-added
copper/EDTA base followed by Acid Red 1 trigger; a water-only run is the first
physical gate.

Stage 13G-A added only the inert Header/configuration contract. Stage 13G-B
adds the paired Lab-PC/Auto-main packet registry, a separate versioned Pi
snapshot capability, a no-motion calibration preflight, and a distinct Pi
well-mix primitive. The preflight verifies one registered plate-reader
location, exact 200/150 uL/ten-cycle/2 mm values, explicit distinct base and
trigger source identities, a verified loaded P300 whose actual range includes
150 uL, and at least eleven unused P300 tips. Eleven tips conservatively cover
the first mix after a potentially dirty P300 plus every individual mix/scan
cycle and final clean-tip restoration. It consumes no liquid or tips, and it
records only an in-memory authorization binding the first action to that exact
preflight.

Each later Pi mix action independently revalidates plate identity, native
well binding, exactly two recorded base-then-trigger transfers (180 then 20
uL), final 200 uL well volume, P300 identity/range, current tip availability,
strict cycle order, and non-replayed action IDs. A failed or replayed request
does not move hardware; an exception after a mix begins is intentionally not
converted to a success acknowledgement. The pre-existing production targeted
stability mixer remains its own 20 uL, one-cycle, 1 mm path with its existing
50% well-volume guard; this stage does not alter it.

Python 3.9 compilation, packet-pair source checks, geometry-isolation checks,
seven Lab-PC pure-contract tests, five new Pi stub tests, the existing 15 Pi
snapshot tests, 12 existing production targeted-mix tests, 17 existing
Lab-PC handshake tests, and the complete 50-test Auto-main isolated suite
passed. No controller execution path calls the new packets yet; no reader,
robot, Pi deployment, water debug, or dye assay was run. Physical clearance,
mixing quality, and the number of production cycles remain unvalidated until
the later supervised calibration workflow and its water-first test.

### Stage 13G-C1/C2a calibration-only assay contract — 2026-10-16

Stages 13G-C1 and C2a add no controller execution path. They provide a pure
configuration and plan boundary for the supervised P300 mix calibration. C2a
supersedes C1's earlier ambiguous `base`/`trigger` terminology and its
copper-first provisional order. A same-stage correction replaces C2a's
provisional 0.36 mM/20 uL profile with the actually available 1.44 mM Acid
Red 1 pair and the corresponding QC-table 5 uL target dispense. The reviewed
two-dye profile is explicitly aligned to the QC dye-assay order:

```text
5 uL Acid Red 1 (1.44 mM, prepared in 8 mM copper sulfate) first
→ 195 uL copper sulfate dye (8 mM) second
→ selected-well baseline scan 00
→ (one 150 uL Pi mix → one selected-well raw scan) × 10
```

The final well volume is fixed at 200 uL. The two-dye Header therefore names
the `qc_two_dye_5ul_red` assay profile, one first reagent, one second reagent,
and exactly one physical reader well (`A1` through `H12`); it does not accept
ordinary Input Template transfer steps as a substitute for the assay profile.
The configuration parser rejects missing/unknown two-dye profiles, duplicate
sources, incompatible reader locations, and every non-off
`auto_stability_mode`. A separate pure source-metadata validator requires the
resolved first/second source identities and concentrations to match Acid Red 1
at 1.44 mM and copper sulfate dye at 8 mM before a later controller can build
a run plan.

The plan derives the corresponding OT-2 location and reader deck through the
existing controller translator, so an operator never enters conflicting reader
and robot coordinates. It explicitly forbids ordinary Auto and stability
execution, retains eleven unmerged scan intents (baseline index 0 followed by
post-mix indices 1 through 10), and requires a unique ordered non-retryable Pi
mix request for every cycle. The deployed Pi preflight packet retains its
historical identity-only `base_chemical_name`/`trigger_chemical_name` field
names for version-1 compatibility; the pure plan maps first to the former and
second to the latter only at that boundary. Transfer order and transfer volume
are defined solely by the explicit first/second plan steps.

The configuration and plan modules import no controller, reader, socket,
robot, filesystem, or spreadsheet-I/O code. They cannot create a physical
action and do not yet resolve spreadsheet sources, perform inventory preflight,
initialize a robot, create a well, send a packet, transfer liquid, scan a
plate, write an output, or change a model. Python 3.9.6 compilation and 36
focused configuration/protocol/plan plus existing targeted-stability regression
tests passed. Stage 13G-C2b must connect this fixed contract through a dedicated
calibration-only controller entry point and retain the same fail-closed
preflight, acknowledgement, and raw-scan boundaries.

### Stage 13G-C2b calibration execution boundary — 2026-10-16

Stage 13G-C2b adds a hardware-free calibration execution state machine and a
normal-Auto rejection gate. An enabled `auto_mix_calibration_mode` is parsed
while `AutoContr` is still disconnected, then rejected from ordinary `-m auto`;
it cannot accidentally construct a GP, generate recipes, enter a batch
lifecycle, or interpret the assay as a stability run.

The isolated executor accepts only a fully validated C2a plan and an injected
adapter. Before its first transfer it requires an all-resources report tied to
the exact plate generation/revision, the reviewed first/second source names and
volumes, available source volume for both transfers, one ordinary P20 tip, one
ordinary P300 tip, eleven *separate* dedicated P300 mix tips, and reader
coverage at both 520 and 730 nm. It then requires the existing no-motion Pi
calibration acknowledgement. Only after both barriers pass can it enact the
immutable sequence:

```text
5 uL Acid Red 1 -> 195 uL copper sulfate dye -> baseline scan
-> (one acknowledged mix -> one scan) x10
```

Every transfer, mix, and scan is dispatched exactly once by the adapter. A
missing resource, rejected Pi preflight, rejected mix, malformed
acknowledgement, or adapter exception halts the sequence; no automatic retry
or continuation is allowed. The state machine intentionally imports no
controller, reader, socket, Armchair, or OT-2 module and was validated only
with a fake adapter.

The currently deployed version-1 Pi calibration preflight cannot provide the
required ordinary-transfer source/tip proof, and C2a does not yet establish a
dedicated Pi container for the selected reader well. Therefore C2b **does not
yet expose a runnable CLI or physical controller entry point**. The next stage
must add a narrow paired Auto-main resource-preflight/container-binding
extension and then a dedicated controller adapter; no water or dye experiment
is authorized from C2b alone. Python 3.9.6 compilation, 43 focused
configuration/protocol/plan/execution and existing targeted-stability
regression tests passed. No robot, plate reader, socket, or live workbook was
accessed.

### Stage 13G-C2c paired resource-preflight contract — 2026-10-16

Stage 13G-C2c defines the paired Auto-main/Lab-PC version-2 contract required
to make C2b's all-resources barrier meaningful. It adds four new local ghost
packet identities, deliberately separate from normal Auto packets:

```text
bind_auto_mix_calibration_well
auto_mix_calibration_well_bound
preflight_auto_mix_calibration_resources
auto_mix_calibration_resources_preflight
```

The first no-motion exchange binds exactly one vacant, translated reader-well
location to the dedicated logical calibration well. It echoes the expected deck
position, OT-2 location, plate mapping revision, and plate generation. An
accepted response must prove the location was vacant and a binding was created;
a rejected response is forbidden from claiming that it changed state.

The second no-motion exchange is tied to that binding and simulates the whole
assay before either source is transferred. It requires evidence for the exact
first/second source allocations (5/195 uL for the two-dye profile or 20/180 uL
for water safety), source volume available above native dead-volume rules, one
ordinary P20 tip, one ordinary P300 tip, and eleven independent P300 mix tips.
The v2 capability validator also requires the pre-existing v1 calibration
preflight/mix commands, so a partial Pi implementation cannot advertise
readiness.

The paired Auto-main C2d implementation now supplies the matching v2
no-motion handlers: it binds the verified vacant reader location as one
calibration `Well96`, then uses the Pi's native source/dead-volume and tip
simulation for the exact first/second assay transfers. Its snapshot advertises
the complete v1/v2 command set. The controller must still validate that exact
evidence before any calibration execution is enabled. Python 3.9.6
compilation and focused calibration/stability regression tests passed. No
physical endpoint, reader, socket, workbook, or robot was accessed.

### Stage 13G-C2eA controller preflight bridge — 2026-10-16

Stage C2eA adds the narrow Lab-PC controller transport and hardware-free
orchestrator for the paired calibration preflight. It is deliberately not a
CLI launcher and is never called through normal `-m auto`; enabled calibration
Header settings continue to be rejected by `AutoContr` before that workflow
can create recipes, model state, batches, or stability observations.

For one already-built immutable C2a plan, the bridge permits only this order:

```text
read-only Pi snapshot
-> v1 no-motion calibration preflight
-> v2 vacant-reader-well binding
-> v2 native source/tip resource preflight
-> durable accepted-preflight JSON record
```

The controller transport exposes no transfer, pipette-mix, home, reader macro,
tip, or normal execution operation. Any missing/incompatible v2 capability,
malformed acknowledgement, stale identity, source/tip deficit, rejected
well-binding, or rejected preflight aborts before the following request. The
durable record identifies the calibration ID, bound logical/physical well,
assay profile, immutable plate identity, the exact Pi acknowledgements, and
the intended eleven scans; it explicitly records that physical execution has
not started and automatic retry is forbidden.

The legacy reader API offers no read-only query of a named protocol's
wavelength range. C2eA therefore verifies only that an existing scan protocol
has been named; it records `deferred_until_first_raw_scan` instead of claiming
that 520/730 nm coverage is proven. C2eB must validate that coverage directly
from the first immutable raw scan before the first pipette-mix cycle.

Python 3.9.6 compilation, 36 focused C1–C2eA configuration/plan/protocol/
resource/preflight tests, controller AST packet-only checks, and whitespace
diff validation passed. No controller launcher, robot, Pi connection, reader,
workbook, or physical command was run. C2eB remains required to attach the
approved preflight bridge to the established transfer and selected-well scan
paths; no water or dye commissioning run is authorized from C2eA alone.

### Stage 13G-C2eB/C3 isolated execution and review exports — 2026-10-16

Stage C2eB now connects the existing C2eA evidence to a **separate** command
line route, `-m mix_calibration`. It is not an alternative path through
ordinary `-m auto`: the route constructs neither an optimizer nor an Auto
batch, recipe, stability observer, aggregate scan, or model update. It rejects
simulation and `--no-pr`; a real, established reader scan protocol and an
explicit `y`/`yes` confirmation are required. Normal Auto behavior remains
unchanged, and no Auto-main code was changed in this stage.

After C2eA has accepted and atomically recorded the v1/v2 snapshot,
well-binding, and source/tip preflight, C2eB consumes that record rather than
replaying it. This is necessary because a second v1 preflight correctly sees
that the calibration well has already been bound. Before physical work, the
controller revalidates the full immutable record against the plan. It then
executes exactly once:

```text
profile-locked first ordinary transfer
-> profile-locked second ordinary transfer
-> one selected-well, unmerged baseline scan
-> (one acknowledged Pi P300 mix -> one selected-well, unmerged scan) × 10
```

The ordinary transfer engine still selects its normal appropriate pipette; it
is not reimplemented or overridden by calibration code. The separate Pi packet
remains responsible for the reviewed 150 uL P300 well-mix action. The raw
baseline scan proves 520/730 nm coverage for the two-dye profile before the
first mix. If coverage is absent, or any transfer, reader, packet, or
acknowledgement fails, execution stops without an automatic retry or replay.

Stage C3 records one raw spectrum per scan under
`pr_data/mix_calibration/raw_scans/`, an in-progress/final JSON manifest,
per-cycle CSV metrics, a full-spectra overlay, and a 520/730 nm convergence
plot. Metrics retain scan timestamps, elapsed time from the baseline scan
start, per-wavelength values and deltas, plus full-spectrum RMS and maximum
change. The artifacts intentionally do **not** pick a production mix count;
that remains a human scientific decision after review. Raw files are moved to
their final manifest paths before the corresponding metric is written, so a
reporting failure cannot create a manifest that names a missing raw file.

Python 3.9.6 compilation, AST duplicate-method checks, whitespace-diff
validation, and 46 focused calibration/targeted-mixing synthetic tests passed.
The synthetic tests cover profile-locked transfer/mix/scan order, rejection
before transfer, a missing 730 nm baseline that stops before the first mix,
raw artifact/CSV/manifest/plot output, timing metrics, unmerged reader scans,
and raw-file preservation order. No controller launcher, robot, Pi, reader,
workbook, or physical command was run. This code is ready only for a
human-supervised, water-first commissioning run after combined-file review;
physical clearance, transfer behavior, reader protocol behavior, and mixing
quality are not established by static or synthetic validation.

### Calibration-transfer compatibility hardening — 2026-10-21

Static review after the calibration commissioning errors identified that C2eB
had reused the generic Pi `transfer` packet. That route is appropriate for
ordinary Auto operation, but it can legitimately switch a `MultiContainer` to
another same-name source or call the legacy `make more` fallback. Neither
behavior is permissible for a one-well calibration whose two measured sources
are deliberately singular and profile-locked.

The paired uncommitted Auto-RTG/Auto-main hardening patch replaces that path
with the versioned `auto-mix-calibration-v4` source-transfer contract:

```text
transfer_auto_mix_calibration_source (0x29)
-> auto_mix_calibration_source_transferred (0x2A)
```

Each addition carries the accepted C2eA preflight, binding, and resource IDs;
its immutable reader-well identity; source identity; profile position; and
exact volume. Auto-main rejects a `Well96` or `MultiContainer` source,
rechecks live aspiratible volume, persists an attempted transfer ID before a
physical action, rejects replay/out-of-order transfers, and invokes the normal
pipette-selection/transfer primitive with automatic `make more` disabled. It
also applies the same established clean-tip gate as an ordinary transfer. The
mix action cannot start until both acknowledged source additions have produced
the exact reviewed target-well history. This changes only calibration mode;
ordinary Auto, stability, preparation, and generic transfer behavior retain
their existing route and fallback semantics.

The patch also makes accepted source/mix acknowledgements require ordered
timezone-bearing ISO-8601 timestamps and makes calibration error cleanup reset
the Armchair error state before using the normal Pi `save -> close` shutdown
handshake. Hardware-free evidence: Python 3.9 compilation, whitespace checks,
AST packet/duplicate-method/source-route checks, 25 focused calibration tests,
and the complete 513-test suite passed against the paired local Auto-main
worktree. It is **not deployed or physically validated**: a controlled,
human-supervised water calibration remains required after both paired commits
are independently reviewed, published, and installed on the lab PC/Pi.

### Stage 13G-C2eC Deck Positions calibration-target correction — 2026-10-16

The initial calibration Header required a second reader-well declaration even
though Deck Positions already owns the established reader-facing first usable
well. That duplicate could disagree with the ordinary Auto plate start (for
example, Header `C4` versus Deck Positions `A1`) and would make a calibration
target ambiguous. C2eC makes the controller-preserved Deck Positions value the
only calibration routing authority. It continues through the existing
reader-to-robot mapping before the immutable v1/v2 plan is built.

The former Header value is now optional legacy compatibility metadata only.
When present, it is normalized and must equal the Deck Positions value; any
mismatch fails during plan construction before the controller requests a Pi
snapshot, sends a calibration packet, transfers liquid, mixes, homes, or
scans. Plan schema v4 records the Deck Positions provenance and the optional
matching legacy value. The reviewed transfer volumes, tip requirements,
150 uL P300/2 mm mix request, scan sequence, ordinary Auto mode, stability
mode, packet schemas, and Auto-main physical handlers are unchanged.

Hardware-free validation used Python 3.9.6 compilation, AST parsing and
duplicate-method checks, targeted configuration/plan/preflight/resource/
execution/reporting tests, the Stage 12/13 stability regression suite, and
the complete local 510-test suite. New tests cover a Header-free target,
matching and mismatched legacy Headers, both `platereader4` and
`platereader7` mappings, provenance tampering, and a read-only local Git
comparison of the paired `Auto-main` packet registry, handlers, snapshot
capabilities, protocol version, and acknowledgements. The current local
`Auto-main` revision provides all required v1/v2 calibration commands and
packet pairs. No Pi, reader, socket, workbook, controller launcher, or
physical command was accessed. A supervised water run must still confirm that
the revision deployed on the Pi advertises the same complete snapshot before
any liquid-handling step.

### Stage 13G-C2eD exact-profile Pi history guard and water commissioning findings — 2026-10-16

The first controlled water commissioning attempts exposed two Pi-side guard
defects after the calibration-only route had already passed its no-motion
checks. Both failures were fail-closed: neither began a P300 mix.

The first defect was an obsolete Pi assumption that the two transfers were
always `180` then `20` uL. That order is incompatible with the reviewed water
profile, `water_safety_20ul_first`, which intentionally transfers `20` then
`180` uL. The paired Lab-PC/Auto-main v3 contract therefore carries an
immutable `assay_profile`, `first_transfer_volume_uL`, and
`second_transfer_volume_uL` in every calibration preflight and mix request.
The Pi accepts only the exact reviewed sequence for the selected profile:

```text
water_safety_20ul_first: 20 uL -> 180 uL
qc_two_dye_5ul_red:       5 uL -> 195 uL
```

The second controlled water attempt confirmed the corrected ordered
transfers, the selected-well baseline scan, and terminal traceback capture,
then stopped before cycle 1 mixing because the Pi preflight handler had not
persisted those three v3 identity values in its in-memory authorization
record. The resulting action/preflight mismatch was correctly rejected before
P300 motion. Auto-main commit `740b78f` persists the profile and exact
volumes, and adds a handler-level regression test that exercises the actual
preflight-storage path rather than constructing a synthetic record by hand.

Hardware-free validation after that correction used Python 3.9.6:

- Auto-main full suite: 59 passed;
- paired PC/Pi calibration contract suite: 50 passed;
- the complete Lab-PC suite was already passing at 511 tests for the paired
  v3 contract revision; and
- Python compilation, AST duplicate-method checks, and whitespace diff checks
  passed.

The current v3 persistence correction is **statically and synthetically
validated only**. It has not yet received a successful controlled water run
with the deployed `740b78f` Pi commit. A future retry must use a fresh,
unallocated calibration well because the failed commissioning attempt already
performed both water transfers and its baseline scan. It must not be treated as
evidence for physical mixing quality, dye-assay convergence, production
stability scheduling, or unattended operation.

### Stage 14C1 fixed-window cross-batch water validation — 2026-11-10

Stage 14C1 is the controlled physical validation gate for the fixed-window,
per-trigger cross-batch scheduler. Its intended proof is narrower than a
general successful Auto run: after Batch 1 begins, at least one immutable raw
scan must contain still-active wells from both Batch 0 and Batch 1, without
another transfer, targeted mix, or shake of the older Batch-0 wells.

The first 2026-11-10 water attempt
`DEBUGRTG_STAGE14C1_CROSS_BATCH_WATER_2` exposed a controller-side
retirement-state defect. A valid Batch-0 well that had reached its individual
maximum observation window could no longer be recognized as a completed
member of the already-ready decision cohort. The controller failed closed
before Batch 1 with a cross-batch scheduling error; it did not retry any
physical action. Auto-RTG commit `e303436` corrected that distinction: a
decision snapshot may retain a completed well in either the active or the
normal `observation_window_complete` state, while only active wells remain
eligible for subsequent scans. Unknown or pending wells still fail closed.

The corrected 2026-11-10 water run
`DEBUGRTG_STAGE14C1_CROSS_BATCH_WATER_3` completed and cleanly finalized on
Auto-RTG commit `e303436` with the following deliberately DEBUG-only
configuration:

- `stability_only`, `pipette_mix`, `each_completion`, and `fixed_window`;
- 300 s decision horizon and 600 s maximum observation window;
- two seed conditions in Batch 0, each with three physical replicates;
- one stability-selected Batch-1 condition with three physical replicates;
- synthetic companion evidence enabled, with all real reader files preserved
  but excluded from scientific model interpretation.

The run verified all of the following physical/audit facts:

- both batch preflights passed;
- all nine final-trigger transfers completed;
- Auto-main acknowledged exactly one targeted P300 `150 uL x 5` mix for each
  newly completed well, with no later mix or transfer to an older well;
- 16 immutable raw reader files, 16 completed manifest records, and 43
  manifest-to-trajectory memberships were preserved and mutually consistent;
- every recorded logical-well to reader-well mapping matched the final
  translated plate map;
- all nine wells received a frozen 300 s decision snapshot and a final
  maximum-window trajectory record; and
- the companion-model audit, condition-level exports, run report, and journal
  all finalized without a fault event.

This run validates the `e303436` retirement correction, normal fixed-window
retirement, per-trigger targeted mixing, raw-scan preservation, decision
snapshot immutability, Batch-1 selection, and final drain behavior. It does
**not** close the specific Stage 14C1 cross-batch-union gate: no completed raw
scan had `active_batch_numbers` containing both `0` and `1`.

That limitation is a bounded-test timing configuration issue, not a packet,
mapping, or scheduler failure. The first Batch-0 trigger completed at
05:23:36 UTC, while the first Batch-1 raw scan began at 05:46:08 UTC—about
1,351 s later. The configured 600 s maximum window therefore correctly
retired every Batch-0 well before that scan. The scheduler must not override
that scientific maximum merely to force a mixed-batch observation.

The required deferred Stage 14C1 retry is the same controlled water workflow
with a fresh output directory and:

```text
auto_stability_decision_horizon_s          300
auto_stability_max_observation_window_s    1800
auto_stability_scan_schedule               each_completion
auto_stability_retirement_policy           fixed_window
initial_data                               2
num_duplicates                             3
max_iterations                             1
auto_stability_debug_mode                  synthetic_companion_evidence
```

The 1,800 s maximum window provides a practical margin for the observed
reader/robot timing. The retry must show at least one raw-scan manifest record
with active batches `0;1`, preserve correct reader locations and trigger
times for both batches, show no additional Batch-0 targeted mix packet, and
complete the final fixed-window drain. It is intentionally deferred until the
next available controlled water-debug session. Later adaptive-retirement
validation must remain a separate checkpoint: low-signal water can retire
older wells at the decision horizon and would mask this fixed-window union
test.

#### Stage 14C1 retry completed — 2026-11-11

The deferred retry completed successfully as
`DEBUGRTG_STAGE14C1_CROSS_BATCH_WATER_5`, using the required
`stability_only` / `pipette_mix` / `each_completion` / `fixed_window`
configuration, a 300 s decision horizon, an 1,800 s maximum observation
window, two Batch-0 seed conditions (six wells), and one Batch-1
stability-selected condition (three wells). The run used
`synthetic_companion_evidence`: real reader files were acquired and preserved,
but all model-facing stability values are explicitly DEBUG-only and are not
chemical evidence.

The immutable evidence closes the fixed-window cross-batch scheduler gate:

- all nine final-trigger transfers completed, and the Pi protocol record
  corroborates exactly one acknowledged right-arm P300 `150 uL x 5` targeted
  mix for each newly completed well, with the `dedicated_discarded` tip policy;
- 26 unique raw active-set scans were reserved, completed, and preserved with
  no missing manifest-referenced raw file; scans `0009` through `0017`
  contained active wells from **both** batches (`active_batch_numbers = 0;1`);
- the manifest preserved one immutable logical-to-reader location per
  represented well. The Pi's well-history coordinates and the reader-layout
  coordinates differ by the established plate-reader translation, and the
  final translated well map agrees with every manifest reader location;
- no older Batch-0 well received a later trigger transfer or another targeted
  mix. The post-trigger cadence scans were reader-only; each Batch-0 well
  retired only at its individual fixed 1,800 s maximum-window boundary;
- all nine wells received frozen 300 s decision snapshots, while later
  observations remained separately recorded audit-only evidence; and
- independent recomputation from the saved manifest produced
  `no_detected_manifest_violation` with nine completed triggers, nine
  acknowledged targeted mixes, 26 raw scans, and a detected cross-batch union.
  The frozen-snapshot audit also recomputed as
  `no_detected_snapshot_violation`.

The run measured, rather than assumed, reader throughput. First scan starts
occurred 73–94 s after individual trigger completion. Requested 60 s cadence
boundaries were observed 23.9–30.8 s late because reader work is serial and
the present conservative reader-access sequence performs acknowledged robot
homing before each scan. These are correctly labeled
`deferred_by_serial_reader` in `stability_scan_timing_audit.csv`; they are not
manifest violations. The reader-clear optimization remains a separate
fail-closed future improvement and must not be folded into this validation.

This closes the fixed-window physical cross-batch scheduler checkpoint. It
does not validate adaptive plateau retirement, chemistry-derived stability,
spectral interpretation, long-cohort production throughput, or unattended
chemistry operation.

### Stage 14D scheduler audit summary — 2026-11-10

Stage 14D adds a strictly post-run, reporting-only audit artifact:

```text
pr_data/stability/stability_scheduler_audit_summary.json
```

It is derived exclusively from the already immutable append-only stability
manifest. It does not send a Pi packet, access the reader, schedule a scan,
alter a model, change a workbook setting, or modify Auto-main. The summary
records the declared stability scheduler configuration; each trigger-complete
well's batch identity, targeted-mix acknowledgement count, raw-scan
membership, decision-horizon event, and final lifecycle retirement; completed
raw-scan membership and logical-to-reader mapping integrity; and explicit
manifest contradictions. The latter include duplicate mix acknowledgements,
re-scanning a retired well, changed batch identity, missing trigger
completion, duplicate/missing raw-scan identifiers, and malformed or
incomplete scan mappings.

For the narrowly supported `pipette_mix` + `each_completion` route, the audit
also checks that every trigger-complete well has exactly one acknowledged
targeted mix. A `no_detected_manifest_violation` result is intentionally
limited: it means the controller's durable record has none of those detectable
contradictions. It is not an independent claim that physical robot or reader
behavior was correct. Raw-file loading/blank correction remains the existing
Stage-12D reporting responsibility, and controlled water evidence remains
required for the deferred Stage 14C2 adaptive-retirement gate. The fixed-window
Stage 14C1 gate is closed by the 2026-11-11 cross-batch water run above.

The JSON write is atomic. If this additional diagnostic cannot be produced,
the established stability CSV exports remain available and the terminal and
run report explicitly disclose the missing summary. Python 3.9 compilation,
source-isolated atomic-write verification, focused Stage 12–14 tests, and the
complete 539-test hardware-free suite passed. No controlled run is required
for Stage 14D itself.

### Stage 14E1 frozen decision-snapshot integrity audit — 2026-11-10

Stage 14E1 adds a second, independent post-run evidence check for the
cross-batch stability-only route:

```text
pr_data/stability/stability_decision_snapshot_integrity_audit.json
```

It applies only when the validated cross-batch policy is actually active:
`stability_only`, `pipette_mix`, `each_completion`, and a decision horizon
shorter than the maximum observation window. Other stability policies receive
an explicit `not_applicable` result, rather than a false missing-snapshot
warning.

The artifact reads existing saved files only: the append-only observer
manifest, frozen condition and well snapshot CSVs, and the final condition,
well-metric, and trajectory CSVs. It records SHA-256 checksums and
output-relative paths for each available source file, then verifies that every
frozen condition has linked well evidence; condition and well identities are
unique; snapshot rows are marked frozen and use the configured decision
horizon; each saved well maps to exactly one manifest trigger-completion and
decision-horizon event with the same batch identity; and saved condition
replicate counts agree with their linked well rows. Missing required saved
evidence and mismatches are explicit audit violations.

The final report links the new JSON and distinguishes this saved-controller
evidence review from a physical claim. It never reads a later extended-window
observation into a frozen decision, changes a recipe or model, schedules a
scan, sends a packet, changes Auto-main, or affects normal Auto, dilution, or
target-wavelength behavior. Its atomic JSON write is best-effort: failure is
reported in the terminal and final report without suppressing established
stability CSV exports.

Python 3.9 compilation, AST duplicate-method detection, a source-isolated
atomic writer/checksum test, pure valid/invalid/not-applicable snapshot tests,
and the focused Stage 12–14 hardware-free suite passed. A controlled water
run is not needed to validate this reporting-only stage; the fixed-window
Stage 14C1 water checkpoint is now closed, while the separate Stage 14C2
adaptive-retirement checkpoint remains required.

### Stage 14F1 final stability evidence plot suite — 2026-11-11

Stage 14F1 adds a final, reporting-only visualization layer under:

```text
Plots/stability/
```

It consumes only the completed Stage-12D/13/14 reporting records already
derived from the immutable manifest and raw-reader evidence. It does not open
a reader file, alter a manifest or CSV, fit a model, change a frozen decision
snapshot, schedule a scan, send a packet, alter a workbook, or modify
Auto-main. It therefore cannot affect the physical run that produced the
records.

The suite contains a paginated per-well trajectory atlas, condition-level
loss-rate summaries with eligible-replicate denominators, a well lifecycle
timeline, a raw-scan membership matrix, and a decision-window versus later
audit-only evidence view. The legacy final trajectory and condition-summary
filenames remain available for report compatibility. All figures preserve the
controller's interval-eligibility decision: points from reader intervals that
were not wholly inside a well's metric window remain visible as audit-only and
are never rendered as model-facing evidence. DEBUG-only synthetic companion
evidence receives an explicit visual warning.

For `stability_only`, the existing `auto_plot_profile` now controls only this
final report suite: `off` remains no figures, while `standard` and
`final_only` request the same final stability outputs. The ordinary Auto
lambda-max plot coordinator is still bypassed, so no absent lambda GP is
plotted and no in-run plotting delay is added. Generated paths are appended to
the normal plot manifest and linked from the stability-only final report.

Python 3.9 compilation, an AST controller-boundary check, synthetic
cross-batch/missing-data/debug-label plot tests, the focused 132-test stability
suite, and the complete 549-test hardware-free suite passed. This validates
the data/plotting contract only; human visual review of the first controlled
water-run figures remains required before presenting the plots as a finalized
laboratory reporting format. Stage 14C1 is physically validated; the separate
Stage 14C2 adaptive-retirement water checkpoint remains unchanged.

### Planned stability-evidence expansion — 2026-11-11

The existing Stage 12–14 evidence system is deliberately strong on execution
provenance: immutable reader-scan membership, physical-well identity,
trigger-relative timestamps, model-window eligibility, frozen decision
snapshots, and later audit-only observations. Stage 14F1 adds an organized
final figure suite for those records. It is **not yet a complete spectral
stability presentation suite**.

Literature review for the intended silver-nanocrystal use case supports
examining a time-resolved spectrum as more than one falling absorbance value:
peak position, peak intensity, width/broadening, and long-wavelength shape can
all change as colloids grow, aggregate, sediment, dissolve, or change surface
environment. Those optical changes are informative but not individually
mechanism-specific. The planned outputs must therefore display the observations
and their quality without calling a feature "aggregation" or "dissolution"
unless separately established by orthogonal evidence. The following planning
record is informed by the time-resolved AgNP UV–Vis examples and NIST UV–Vis
measurement guidance consulted on 2026-11-11:

- https://pubs.rsc.org/en/content/articlehtml/2026/na/d5na01153a
- https://pubs.acs.org/doi/10.1021/acsomega.0c02007
- https://pmc.ncbi.nlm.nih.gov/articles/PMC11833013/
- https://www.nist.gov/system/files/documents/2023/08/31/UV-Vis_Protocol_26082023.pdf

At the time this planning record was created, none of the stages below was
implemented. Individual later implementation records state their approved
scope. Except where a later record explicitly says otherwise, the plan does
not change physical liquid handling, reader scheduling, packet contracts, the
current stability optimizer, workbook schema, Auto-main, raw reader files,
existing CSVs, or frozen decision evidence.

#### Potential future scheduler-efficiency improvement — reader-clear state

The current stability scan paths deliberately send the Pi a fresh `home`
command and wait for its acknowledgement before every `PlateIn` command. This
is the established conservative reader-access sequence: it guarantees that an
OT-2 arm is clear of the plate-reader tray after a trigger transfer or targeted
well mix before the tray moves. It is correct, but it adds avoidable elapsed
time to a sequence of reader-only cadence scans when the robot has not moved
since the preceding confirmed home/scan cycle.

**Future scoped improvement:** introduce a controller-owned, fail-closed
``reader_clear`` state. A reader scan may skip a redundant new home only when
the controller can prove that (1) the Pi has acknowledged a prior home after
the last liquid-handling or other robot-motion packet, (2) no intervening
packet can move an arm or alter the physical plate state, and (3) the same
validated plate identity remains in use. Any transfer, targeted mix, manual
recovery, pause/restart, uncertain acknowledgement, changed plate identity,
or error must invalidate the state and require a new acknowledged home before
`PlateIn`.

This is not an optimization to apply ad hoc to the running scheduler. It
requires a narrow physical-behavior stage with packet-sequence tests, explicit
failure-path tests, source review of every arm-moving packet, a controlled
water validation, and audit logging of whether a scan used a new home or a
previously confirmed reader-clear state. Until that stage is approved and
validated, every scheduler scan continues to home deliberately.

### Stage 14F2 full-spectrum stability evidence plots — 2026-11-11

Stage 14F2 adds a reporting-only full-spectrum evidence layer to the final
stability export. It retains the established fixed-reference trajectories from
Stage 12D/14F1 and adds the following raw-reader artifacts:

```text
pr_data/stability/stability_spectral_features.csv
Plots/stability/spectral_evidence/raw_amplitude/
Plots/stability/spectral_evidence/normalized_shape/
Plots/stability/spectral_evidence/features/
```

The feature CSV preserves the immutable raw-scan ID and relative source path,
logical well, physical reader location, condition/batch identity,
trigger-relative scan time, interval eligibility, raw-reader source, native
wavelength range/count, `lambda_max`, peak height, FWHM, and an explicit
feature-status field. The figures are paginated per-well native-grid waterfall
atlases for raw blank-corrected amplitude and normalized spectral shape, plus
separate time-series atlases for `lambda_max`, peak height, and FWHM. Solid
traces/points are metric-eligible; dashed traces/points are later audit-only
observations. The time-feature panels label the controller's decision horizon
and maximum observation window with dotted orange and red boundaries.

FWHM is intentionally conservative: it is defined only for a single unique,
strict interior maximum with an observed half-height bracket on both sides.
The crossing is linearly located only inside those measured brackets. Tied,
boundary, nonpositive, multi-peak, shoulder, sparse, or unbracketed spectra
remain explicitly undefined; the software neither smooths nor invents missing
wavelength values. Normalized plots are a shape-comparison aid only and never
replace the raw-amplitude evidence.

Most importantly, the Stage 14F2 records are built from the completed,
blank-corrected raw-reader spectra *before* any optional DEBUG synthetic
companion-evidence substitution. Therefore a water-debug run's spectral
figures remain genuine reader observations even when the separate synthetic
companion data path is used to exercise model plumbing. A visible figure footer
states that distinction. These additions do not change reader acquisition,
robot movement, packet contracts, workbook schema, stability metrics, model
training, optimizer selection, or Auto-main behavior.

Python 3.9 compilation, AST duplicate-method detection, a controller-boundary
test proving raw spectra are retained before DEBUG substitution, synthetic
feature/nonmutation/output tests, a manual rendered-figure review, the focused
58-test Stage 12–14 suite, and the complete 554-test hardware-free suite
passed. The complete suite contains expected legacy-library deprecation
warnings and a deliberately exercised malformed-reader failure-path warning;
neither is a Stage 14F2 failure. This validates the software and reporting
contract, not chemical interpretation. The next controlled water or chemistry
run should include human review of the generated figures; no dedicated physical
run is required solely for this reporting stage.

#### Stage 14F3 — replicate, completeness, and reader-throughput dashboard — 2026-11-12

Stage 14F3 is implemented as a final, reporting-only layer. It consumes the
completed Stage-12D/13/14 reporting dictionary after its final QC rows and
provenance fields have been attached. It does not open raw-reader data, alter a
manifest or prior CSV, decide QC, train a model, select a recipe, schedule a
scan, send a packet, modify a workbook, or change Auto-main behavior.

It exports two audit tables:

```text
pr_data/stability/stability_replicate_completeness.csv
pr_data/stability/stability_reader_throughput.csv
```

and writes four organized figures:

```text
Plots/stability/replicate_completeness/stability_loss_rate_replicates_final.png
Plots/stability/replicate_completeness/stability_reference_peak_replicates_final.png
Plots/stability/replicate_completeness/stability_well_completeness_qc_final.png
Plots/stability/reader_throughput/stability_reader_throughput_final.png
```

The loss-rate and reference-peak panels retain individual physical wells,
explicitly call out unavailable/excluded observations, report each condition's
eligible/planned denominator, and label variability as **sample SD**. Signal
quality remains separate from stability-loss-rate eligibility. The completeness
matrix shows the terminal metric status and preserves the full reason in the
CSV. The throughput table/figure reduce timing evidence by immutable
`raw_scan_id`, so an active-set scan containing several wells is counted once;
it reports actual scan duration, active/eligible/audit-only membership,
achieved cadence-delay summaries, and trigger-to-first-scan delay rather than
presenting requested cadence as observed timing.

No dashboard value changes a scientific decision. There is no automatic
rejection, interpolation, resampling, or new physical behavior. The existing
lifecycle, scan-membership, and decision-boundary figures remain the detailed
execution/audit views.

Python 3.9 compilation, AST duplicate-method inspection, synthetic partial-
replicate/missing-trajectory tests, an exact-once multiwell-scan timing test,
dashboard output/layout tests, a controller source-boundary test, the focused
62-test Stage 12–14 suite, and the complete hardware-free suite passed. This
validates the derived-reporting contract only. Human review of the new F2/F3
figures will be combined with the deferred Stage 14C2 adaptive-retirement
water checkpoint; no separate water run is required solely for F3.

#### Stage 14C2 adaptive-retirement water run — partial fault and repair — 2026-11-12

`DEBUGRTG_STAGE14C2_ADAPTIVE_WATER_1` completed four trigger transfers and
four acknowledged targeted P300 mixes. Its first three immutable raw scans
expanded the active set as intended from one well, to two wells, to three
wells. Before the fourth completion-triggered reader scan, the controller
correctly retired the first well as `terminal_low_signal` from raw-reader
evidence after the decision horizon. It then incorrectly handed that newly
retired well's observations to the next active-only per-trigger planner. The
planner rejected the stale input before reader execution, entering the
required no-resume partial-batch fault disposition. No automatic retry,
model update, report finalization, or claim about the fourth scan occurred.

The controller repair retains every raw trajectory and retirement event, but
filters only the short-lived scheduling observation view after the observer's
durable retirement transition. Therefore the next plan receives evidence only
for wells that remain active; strict rejection of genuinely unknown or
unmapped observation sources is unchanged. Python 3.9 compilation, the
focused 65-test Stage 12–14 scheduler/observer/lifecycle/reporting suite, and
the complete 558-test hardware-free suite passed after the repair.

The fresh controlled water run `DEBUGRTG_STAGE14C2_ADAPTIVE_WATER_3` completed
normally on 2026-11-12 and closes this checkpoint for the intended
**terminal-low-signal** path. It completed nine configured trigger transfers,
nine individually acknowledged right-arm P300 targeted mixes (`150 uL x 5`),
and thirteen immutable active-set raw scans across two batches. After each
terminal-low-signal retirement, later scans included only wells that remained
active; the prior stale-observation planner failure did not recur. The run
finalized without a fault, automatic retry, or missing manifest-linked raw
file. All 24 recorded well/scan intervals were fully inside their respective
maximum windows. The scheduler audit and frozen decision-snapshot audit both
reported no detected violation.

This validates the controller/Pi execution path, adaptive retirement,
post-retirement scan membership, targeted-mix provenance, final reporting,
and DEBUG-only companion-model lifecycle for a water run. It does **not**
validate a genuine `plateau_confirmed` retirement, chemical stability,
scientific signal bounds, or interpretation of the synthetic companion data.
The run intentionally used `synthetic_companion_evidence`; real reader files
were retained and parsed, but model-facing values remain DEBUG-only and must
not be used as chemical evidence. A later signal-bearing experiment is
required for genuine plateau confirmation and chemistry-directed conclusions.

#### Planned interactive plate-map explorer — 2026-11-12

A future reporting stage will add an optional, self-contained interactive
96-well plate explorer built from a laboratory-provided plate image and the
immutable logical-well to physical-reader-location mapping already retained in
the stability manifest. Selecting a well will expose its measured stability
trajectory, spectra, lifecycle/timing provenance, QC disposition, and related
condition summary. It must remain a read-only post-run artifact: it may not
drive robot actions, mutate a run record, infer unmapped locations, or replace
the CSV/PNG evidence suite. Image registration and the exact interactive
format are deliberately deferred until a representative plate image is
provided and reviewed.

#### Revised Stage 14G–I stability-response roadmap — 2026-11-14

This is the authoritative forward plan for the stability response after the
Stage 14G1 hardware-free study. It supersedes only earlier *future-tense*
statements that describe the raw tail-minimum rate as the intended eventual
primary optimizer target. It does not rewrite any historical implementation or
validation record.

##### Current response: retained legacy/audit metric, not approved for new selection

The implemented response remains:

```text
legacy_tail_minimum_v1 =
    (A_peak - A_tail_min) / (t_tail_min - t_peak)
```

where `A_tail_min` is the lowest eligible observation after the observed peak.
It remains exported in all existing stability evidence, reports, and historical
run records. No existing history will be reinterpreted, re-scored, or silently
combined with a later response definition.

The Stage 14G1 deterministic study used the real asynchronous timing envelopes
from `DEBUGRTG_STAGE14C2_ADAPTIVE_WATER_3` and controlled synthetic trajectories.
It established two design facts:

1. Raw absorbance loss rate is confounded by initial optical amplitude. Under
   equal fractional decay with realistic simulated read noise, a lower-amplitude
   sample was incorrectly ranked as more stable in 92.1% of trials solely
   because its absolute absorbance change was smaller.
2. A one-sided "first scan after horizon" rule can needlessly discard usable
   asynchronous trajectories. For a 120 s post-peak illustrative horizon, none
   of the nine saved water-run timing patterns supplied a one-sided endpoint,
   while every pattern supplied an actual endpoint within a symmetric +/-60 s
   timing envelope.

These are scheduler/statistical results, not chemistry evidence. The water run
used DEBUG-only synthetic companion values, so it cannot determine a chemical
horizon, signal threshold, spectral tolerance, or final model response. It
does, however, rule out promoting unnormalized raw tail loss as the default
future stability-selection target without a versioned redesign.

##### Pre-registered candidate response for evaluation, not yet active

The leading candidate is a time-standardized, normalized optical-retention
response. For an observed post-peak assessment scan at `t*`:

```text
R_H = A_reference(t*) / A_peak
L_H = 1 - R_H
k_opt = -ln(R_H) / (t* - t_peak)
```

`R_H` (higher is more stable) is the proposed primary selection response;
`L_H` and `k_opt` are equivalent audit/kinetic representations when a fixed
assessment horizon is used. `A_reference` is measured at the immutable,
per-well reference wavelength already retained by the stability data contract.
The system will preserve the actual timestamps rather than assume a nominal
reader cadence.

The candidate response has the following non-negotiable semantics:

- the scheduler must target a declared post-peak horizon `H` and preserve a
  declared acceptable timing tolerance `delta`;
- `t*` must be a real reader acquisition in the predeclared interval around
  `H`; no spectrum, absorbance value, or endpoint may be interpolated;
- missing an eligible assessment endpoint is a distinct missing/non-decision
  status, never a zero-loss, failed-chemistry, or favorable-stability value;
- no demonstrated post-peak decline is a censored/no-decline status until a
  separately approved treatment is supported by chemistry data; it must not be
  fabricated as an exact zero decay rate;
- the existing peak-amplitude eligibility bounds remain separate from the
  stability response, so weak/blank spectra cannot win by having a small raw
  loss;
- peak-wavelength drift, broadening, and full-spectrum shape change remain
  independently exported spectral-integrity evidence. They will initially be
  explicit gates or QC dispositions, not an undocumented weighted mixture with
  absorbance retention;
- `legacy_tail_minimum_v1` remains available in every response-versioned CSV,
  plot, report, and run manifest for comparison and reproducibility.

The robust Theil-Sen-style post-peak slope remains a useful secondary QC and
sensitivity diagnostic. It must not become the initial primary response because
it requires at least three post-peak observations and was unavailable for a
substantial fraction of the saved short trajectories. It is valuable for
detecting whether a retention result is supported by an internally consistent
trend, not for discarding the only valid endpoint evidence from a sparse well.

##### Stage 14G1 — completed: hardware-free comparator foundation

`auto_stability_metric_study.py` is a pure, deterministic comparison harness
with no controller, optimizer, workbook, robot, reader, filesystem, or
model-selection integration. It returns the production tail-minimum result
unchanged beside a non-interpolating fixed-horizon comparator and a robust
post-peak slope comparator. Its tests cover known linear decay, unequal scan
density, missing endpoints, low signal, timing validation, and static isolation
from production execution modules. Stage 14G1 changed no live behavior.

##### Stage 14G2 — offline reproducibility and sensitivity study

**Purpose:** convert the Stage 14G1 harness into a reproducible decision-study
artifact without changing any controller or optimizer behavior.

**Scope:**

1. Define a versioned, deterministic scenario matrix covering realistic peak
   amplitudes, onset/peak timing, monotonic and nonlinear decline, scan-density
   imbalance, missing scans, reader-delay patterns, and bounded measurement
   noise. Every scenario must state its known ground truth and random seed.
2. Ingest only immutable saved-run trajectory exports through an offline reader;
   do not access a workbook, robot, Pi, or live reader. Label DEBUG-only water
   companion evidence as timing/scheduler evidence, never chemistry evidence.
3. Compare legacy raw tail-minimum, fixed-horizon raw loss, normalized retention,
   log-loss rate, and robust slope for availability, amplitude sensitivity,
   scan-count sensitivity, ranking agreement with simulated truth, and missing
   endpoint behavior.
4. Generate an offline CSV/Markdown decision package and figures that make the
   trade-offs explicit. Results must identify assumptions rather than imply a
   physical ground truth from synthetic data.

**Required validation:** pure Python 3.9 tests; deterministic rerun equality;
saved-run parsing fixtures; no controller/optimizer import or production call
site; manual review that every figure says whether its source is synthetic,
water-timing, or chemistry evidence.

**Exit condition:** a documented candidate specification and a list of chemical
parameters that cannot be selected from water/synthetic data. No response
version, Header, model target, scheduler, or recipe selection changes occur in
this stage.

**Implementation record (2026-11-14):** implemented as an isolated offline
study package. It creates a deterministic synthetic scenario matrix and can
ingest immutable `stability_well_trajectories.csv` exports. The package writes
scenario-level metric results, availability and known-truth-ranking summaries,
a Markdown report, and source-labeled diagnostic figures. It compares the
unchanged `legacy_tail_minimum_v1` result with fixed-horizon raw loss,
normalized retention, log-loss rate, and robust post-peak slope. DEBUG-only
saved trajectories are automatically labeled `water_timing`; neither these nor
synthetic trajectories are chemical-stability evidence. The package has no
controller, optimizer, workbook, packet, robot, reader, or model-selection
integration, and it does not choose a response version or scientific
parameters. Stage 14G3 remains required for those decisions.
Python 3.9 compilation, 16 focused Stage 14G1/G2 tests, and the 574-test
repository suite passed; the generated diagnostic figures were reviewed for
source labeling and readable presentation.

##### Stage 14G3 — chemistry monitor pilot and parameter calibration

**Purpose:** obtain the real nanocrystal trajectories needed to choose `H`,
`delta`, signal bounds, and spectral-integrity criteria.

**Protocol boundary:** use monitor-only acquisition. No stability response,
optimizer ranking, recipe choice, target stopping, or automatic chemistry
decision may depend on the pilot result. The exact chemistry controls and safe
recipe set require laboratory/PI approval before execution.

**Stage 14G3A implementation record (2026-11-14):** the first bounded
software portion of this pilot is implemented on `Auto-RTG` as a dedicated
`stability_monitor` launcher and controller route. It accepts only an explicit
`stability_monitor_conditions` worksheet containing an operator-declared
`condition_id`, positive `replicate_count`, and one exact final-reaction
concentration column for every variable reagent. The worksheet is validated
and hashed before any robot/reader connection. The resulting immutable manifest
is written to the run evidence package before a connection is created.

The route is deliberately target-free and monitor-only: Header
`auto_stability_mode=monitor` and
`auto_stability_monitor_only=required` are required; `target` and
`target_tolerance_nm` must be blank; Auto preparation, model checkpointing,
and synthetic stability evidence are prohibited. Normal `-m auto` rejects this
opt-in setting before connection so it cannot silently construct an optimizer.
The route constructs no `OptimizationModel`, makes no acquisition call, updates
no GP or model history, applies no target stop, and never selects/retries a
condition based on observed spectra.

For each declared condition, it reuses the already validated Auto source and
tip preflight, transfer, trigger-confirmation, configured stability mixing,
reader, active-well observation, and raw-evidence paths. It introduces no
packet, Pi/Auto-main code, or physical movement. Existing raw scans, trajectory
exports, condition-level audit rows, and Stage 12D/14 reporting artifacts are
retained; lambda maxima are explicitly labeled audit-only. In this initial
bounded pilot route, each declared condition completes its existing maximum
observation window before the next declared condition begins. It therefore does
not claim new cross-batch scheduler behavior.

Hardware-free validation passed Python 3.9 compilation, duplicate-method/AST
checks, monitor-manifest rejection tests, dedicated route-isolation tests, and
the focused 159-test Stage 12–14/preparation regression suite. This is not a
physical clearance: a controlled water debug remains required before a
chemistry-monitor pilot, followed by the separately approved chemistry and
scientific review described below.

##### Stage 14G3B — planned controlled fixed-condition water validation

**Purpose:** validate the complete Stage 14G3A integration boundary with
non-chemical liquid before the monitor-only route receives any chemistry-pilot
material. This is a protocol-integration test, not evidence for optical
stability or a candidate response.

**Planned configuration:** run the dedicated `stability_monitor` launcher,
with `auto_stability_mode=monitor` and
`auto_stability_monitor_only=required`. The normal wavelength `target` and
`target_tolerance_nm` fields remain blank; preparation, model checkpoints, and
synthetic stability evidence remain off. Use two explicit, volume-feasible
water conditions in `stability_monitor_conditions`, each with a unique
condition ID and declared replicate count. The run uses only the already
validated mixing and reader configuration; it introduces no new movement,
packet, or Auto-main behavior.

**Required review evidence:**

- the immutable hashed condition manifest is present before connection;
- conditions execute only in declared worksheet order, with no generated or
  retried conditions;
- normal source/tip preflight and trigger-to-reader mapping remain intact;
- every raw scan, active-well record, physical reader location, and condition
  identifier is traceable through the manifest and stability CSVs;
- `monitor_only` condition rows retain λmax as audit-only and contain no GP,
  acquisition, target-stop, or checkpoint result; and
- lifecycle evidence shows each condition drains its bounded observation window
  before the next begins, with no unplanned cross-batch claim.

**Exit condition:** human review accepts the water-run provenance and confirms
that the bounded monitor route preserved the established physical and audit
contracts. A passing water run validates integration only; it does not select
`H`, timing tolerance, signal bounds, spectral-QC thresholds, or a chemistry
response version.

**Stage 14G3B controlled water result (2026-12-03):**
`DEBUGRTG_STAGE14G3B_MONITOR_WATER_3` completed normally with two explicit
monitor-only conditions, two physical replicates per condition, four confirmed
trigger transfers, four acknowledged targeted P300 mixes (5 cycles at 150 uL),
and eight manifest-linked raw active-well scans. The normal aggregate and Pi
exact source/tip preflights passed for both declared batches. The logical
well-to-reader mapping was preserved as robot wells `E1:E4` to reader wells
`A1:D1`; no condition was generated, retried, optimizer-selected, or used for
model training. The monitor contract intentionally drained each condition's
window before beginning the next, so the absence of a cross-batch scan union
is expected and is not a scheduler claim.

The saved Header configured a 300 s fixed observation window, not 30 minutes.
All four water wells were correctly classified `low_signal` (blank-corrected
reference peaks 0.006–0.012 against the configured 0.10 gate), and no false
stability rate was emitted. Nine trajectory intervals were fully inside their
respective windows; two boundary-spanning reader intervals were retained as
raw audit evidence but correctly excluded from the metric. This validates
monitor-route execution/provenance and low-signal failure behavior, not
chemical stability or a final response parameter.

Post-run review found a controller-only reporting gap: unlike the
stability-only route, the monitor route exported CSV audits but did not honor
`auto_plot_profile=final_only` by writing the existing final stability plot
suite or a monitor-specific final report. The active Auto-RTG follow-up adds
these read-only final outputs after monitor evidence is immutable, labels the
report as fixed-condition/non-optimizing, and retains `off` as no-plot mode.
It changes no robot, reader, packet, optimizer, source, or model behavior;
Python 3.9 compilation, source-level route-isolation checks, a report-rendering
harness, and the full 584-test hardware-free suite passed with a
noninteractive plotting backend. No additional physical water run is required
solely to validate this post-run reporting correction.

**Evidence required:**

- replicate trajectories spanning the practical range from stable to visibly
  changing products, with complete raw spectra and actual reader timestamps;
- representative formation/peak timing following the final trigger addition;
- per-well amplitude, wavelength drift, peak width/shape, and endpoint-retention
  distributions;
- reader-throughput evidence under the intended batch size, including the
  fraction of wells that receive an assessment scan inside candidate `H +/-
  delta` windows; and
- independent scientific review of whether optical changes reflect the intended
  stability phenomenon rather than blank, path-length, dilution, sedimentation,
  or instrument artifacts.

**Exit condition:** a signed scientific decision record naming the horizon,
timing tolerance, reference-wavelength rule, signal gate, no-decline/censoring
policy, spectral-integrity dispositions, and chemistry scope of the response.

##### Stage 14G4 — decision memo and response contract freeze

**Purpose:** convert the G2/G3 evidence into one reviewable, versioned contract
before any implementation affects a model.

The memo must select exactly one of the following outcomes:

1. retain `legacy_tail_minimum_v1` as the primary response;
2. adopt the fixed-horizon normalized-retention response as a new version; or
3. defer active stability selection because no response is yet scientifically
   supported.

It must state why raw loss is or is not retained, how missing/censored wells
are treated, whether spectral drift/broadening is a hard gate or audit-only,
which values become Header-configurable versus fixed protocol policy, and how
legacy-v1 history remains isolated from newer history. This is the approval gate
for Stage 14H. Without it, later stages remain prohibited.

##### Stage 14H1 — response-versioned, read-only data contract

**Purpose:** add the approved response calculation alongside the legacy metric
without affecting recipe selection.

**Implementation scope:** response-version identifier; immutable per-well and
condition-level columns for `R_H`, `L_H`, `k_opt`, endpoint identity/timestamp,
timing offset from `H`, and status; legacy-v1 metric preserved unchanged;
explicit handling for unavailable, low-signal, spectral-QC, and censored
trajectories. Older workbooks default to `legacy_tail_minimum_v1` behavior.

**Validation:** pure calculations, schema/backward-compatibility tests,
version-separation tests, historical-export regression, and no controller/Pi
behavior change. No physical debug is required for this calculation-only stage.

##### Stage 14H2 — endpoint-scheduling guarantee and controlled water debug

**Purpose:** ensure the scheduler can acquire the assessment evidence defined
by the approved response contract instead of merely hoping a cadence falls
near it.

**Implementation scope:** controller-side, timestamped planning for the
declared assessment window; bounded scheduling that preserves active-well and
cross-batch safety invariants; clear non-decision status when physical reader
throughput cannot meet the contract. No new liquid-handling movement and no
Auto-main modification are expected unless a packet-contract review identifies
a genuine need.

**Validation:** hardware-free scheduler simulations, then one controlled water
run that verifies requested versus achieved endpoint timing, mixed-batch
membership, no duplicate mix/transfer, endpoint provenance, and fail-closed
behavior when the reader cannot satisfy the window. Water does not validate
the chemical response itself.

##### Stage 14H3 — spectral-integrity QC and evidence suite

**Purpose:** make the response scientifically interpretable rather than a
single-number absorbance artifact.

**Implementation scope:** approved spectral drift, broadening/shape, blank,
and signal dispositions; full raw-spectrum overlays at peak/endpoint; plots of
retention versus actual elapsed time; endpoint-timing distributions; response
status counts; and condition-replicate agreement plots. Raw and normalized
responses must be visibly distinguished.

**Validation:** synthetic spectra plus saved-run fixtures, plot review, and
backward-compatibility checks. This remains reporting/QC-only; it does not yet
train or select with the new response.

##### Stage 14H4 — shadow response model

**Purpose:** fit the approved versioned stability response in parallel with
the existing systems while preserving observation-only operation.

**Implementation scope:** separate, cumulative model history keyed by response
version; no mixture of v1 and new-response training rows; model-health,
coverage, and uncertainty exports; counterfactual candidate rankings written
for review only. The ordinary lambda model and any existing stability model
remain operationally authoritative.

**Validation:** synthetic ground-truth ranking tests, atomic model-update
tests, version-isolation tests, and controlled monitor-mode chemistry review.
No recipe is selected from the shadow result.

##### Stage 14H5 — monitored chemistry confirmation

**Purpose:** confirm that endpoint retention, spectral QC, and shadow rankings
match scientifically reviewed chemistry before autonomous selection changes.

**Protocol boundary:** human-supervised, small-batch monitor mode only. Compare
replicate and condition-level behavior, raw spectra, endpoint timing, legacy
metric, normalized retention, robust-slope QC, and shadow-model rankings.

**Exit condition:** laboratory approval that the response measures the intended
optical stability and that its failure/censoring behavior is scientifically
acceptable. Otherwise revise the response contract and return to Stage 14G4.

##### Stage 14H6 — controlled activation of stability-only response version

**Purpose:** allow `stability_only` to select recipes using the validated,
versioned response only after all prior gates close.

**Implementation scope:** explicit Header selection of an approved response
version, fail-closed rejection of unapproved/mixed histories, selection/model
provenance, report labeling, and compatibility behavior for legacy workbooks.
No weighted mixture with lambda optimization is introduced here.

**Validation:** exhaustive synthetic selection/feasibility/atomicity tests;
one controlled water execution for lifecycle integration; then a separately
approved, directly supervised small chemistry run. The new response may not be
used for unattended or high-occupancy optimization until that review closes.

##### Stage 14I — optional target-then-stability extension

Only after Stage 14H6 is validated may the lexicographic
`target_then_stability` mode be updated to use the approved response version.
The ordering remains scientifically explicit: first satisfy the wavelength
criterion, then rank only the target-compatible and spectral-QC-approved
candidates by stability. This is a separate stage with separate synthetic,
water-lifecycle, and chemistry validation; it is not a weighted average of nm
error and optical retention.

##### Deferred stability follow-ons

- interactive read-only plate-map explorer using the immutable well mapping;
- richer full-spectrum distance/shape models after enough chemistry spectra
  exist to validate them;
- statistically supported handling of no-decline right-censored trajectories;
- alternative area-under-spectrum or multivariate/Pareto response definitions;
- chemistry-specific plate-shake versus targeted-pipette-mix comparisons;
- unattended or high-occupancy stability optimization.

#### Recommended sequencing from the current state

1. Perform one controlled Stage 14G3B water debug using an explicit
   fixed-condition worksheet. Verify manifest provenance, target-free rejection
   behavior, ordinary source/tip preflight, trigger/scan mapping, and audit-only
   exports. This validates integration, not chemistry.
2. Use the separately approved monitor-only chemistry pilot to gather the
   Stage 14G3 evidence. It remains fixed-condition, human supervised, and
   non-optimizing.
3. Do not begin Stage 14H implementation, change a Header, alter the current
   legacy metric, or modify optimizer behavior until Stage 14G3 chemistry
   evidence and Stage 14G4 scientific approval exist.
4. After approval, implement and validate H1 through H4 before a monitor-only
   chemistry confirmation in H5.
5. Treat H6 and the later hybrid Stage 14I as separate controlled activation
   projects, not as automatic consequences of an encouraging monitor run.

### Stage 12–13 implemented optical-stability record

Stage 12A–12F records the original implemented monitoring, trajectory-reporting,
stability-QC, companion-model, target-free stability-only selection, and
DEBUG-only dry-debug foundation. Stages 13 and 14 subsequently added targeted
mixing, cross-batch scheduler validation, adaptive lifecycle behavior, and the
reporting suite. This is retained as a historical implementation record; the
Stage 14G–I roadmap above defines the remaining response-science work and
prohibits treating DEBUG-only evidence as chemical evidence.

#### Current implemented data contract: legacy response v1

For every completed physical well, Auto will ultimately collect a timestamped
UV–Vis trajectory after an explicit trigger reagent has completed the reaction.
The trigger is usually sodium borohydride but must never be hard-coded; it must
be validated as a final chemistry-defining addition for the specific recipe.
A well enters the active scan set only when every required reaction component
is complete.

The currently implemented legacy stability response is a fixed-window
post-peak raw loss rate:

```text
loss_rate = (A_peak - A_tail_min) / (t_tail_min - t_peak)
```

`A_tail_min` is the lowest valid value after `A_peak` within the configured
post-peak observation window. Times come from actual reader acquisition
timestamps rather than assumed scan intervals. Lower loss rate means greater
optical stability. A trajectory with no valid post-peak follow-up is
scientifically insufficient, not silently favorable.

The primary optimization signal will use absorbance at a fixed reference
wavelength for that physical well, established from its first valid
post-trigger λmax. This prevents ordinary λmax drift from being mislabeled as
absorbance loss. Each scan must additionally preserve peak absorbance, peak
wavelength, λmax drift, time since trigger addition, time since its relevant
shake event, raw scan filename, reader timestamp, and the raw trace. Peak
envelope loss remains an audit measurement. A configurable minimum peak
absorbance excludes blank or low-signal wells from stability training and
stability-directed selection. This section documents the as-built v1 behavior
and historical Stage 12–13 implementation; it does not authorize raw loss as
the future primary target. The 2026-11-14 Stage 14G–I roadmap above is
authoritative for all response-version and future-selection work.

#### Modes, mixing, and scan scheduling

`off` preserves exact legacy Auto behavior. `monitor` records trajectories,
logs, and plots without changing recipe selection. The implemented
`stability_only` mode has no wavelength target and currently uses the legacy
v1 post-peak raw-loss response only among candidates predicted to remain within
the configured usable reference-peak absorbance range. The separately
implemented `target_then_stability` mode is the lexicographic hybrid. No mode
may use the proposed normalized-retention response until the Stage 14G4 decision
and all applicable Stage 14H gates close. Stage 12F-F provides the separate
target-free controller route; it never silently behaves as `monitor` or reuses
a hidden wavelength target. Its legacy dummy preflight simulation remains
explicitly unavailable, so its controlled dry-debug workflow uses `--no-sim`.

`target_then_stability` is lexicographic rather than a weighted sum of
nanometers and absorbance/time:

1. retain every existing physical-feasibility, mask, exact-zero, executable
   transfer, water, overflow, and source constraint;
2. first favor candidates predicted to meet the λmax target tolerance;
3. among target-compatible candidates, prefer lower predicted loss rates; and
4. if no candidate is target-compatible, retain the λmax-target objective rather
   than select a spectrally stable blank.

The initial supported mixing method is `plate_shake`, accurately described as
a whole-plate reader shake. Current Stage 12C applies it once after a completed
trigger cohort and then blocks a later batch until every active window closes.
This avoids repeated shake perturbation of older trajectories, but makes its
first observations increasingly distant from the trigger for long cohorts.
The narrowly supported `pipette_mix` route is now the Stage 13
`stability_only` + `each_completion` policy, using the separately validated
conservative P300 command; it remains unvalidated for cross-batch behavior and
for chemistry. `none` remains reserved. The scheduler must record the actual
mixing policy and event time; it must never claim a cohort-level post-shake
scan is a per-well `t0` measurement.

Two scan schedules are planned:

| Schedule | Behavior | Intended use |
|---|---|---|
| `each_completion` | After each confirmed targeted trigger mix, scan the newly complete well and every earlier eligible active well on the same physical plate. | Implemented only for `stability_only` + `pipette_mix`; controlled fixed-window cross-batch water validation is complete, while adaptive-retirement and chemistry validation remain separate. |
| `cadenced_active_set` | Current bounded policy: after a completed trigger cohort, take one whole-plate-shaken active-set scan, then take unshaken active-set scans at requested cadence boundaries while in-window. | Current monitor-only default; actual timing is retained rather than assumed. |

Strict `each_completion` would produce 2,628 well-spectrum observations for
72 completed wells before follow-up scans. That reader-throughput cost is an
intentional Stage 13 tradeoff for reduced trigger-to-first-observation delay
and richer early trajectories; it must be measured in dry debug and chemistry
comparison rather than assumed acceptable. `cadenced_active_set` remains the
current Stage 12 plate-shake policy. In Stage 13, a fixed decision horizon
makes a condition ready for comparable GP use while its individual wells may
continue under the maximum observation window; after the final scheduled batch
the run drains only when no active well remains. The current reader is serial,
so every requested cadence remains a target; exports must preserve
requested-versus-achieved timing and interval-boundary status rather than infer
a regular sampling interval.

`target_ei` and `core3` remain λ-only while stability is in `monitor` mode.
They must be rejected clearly—not silently repurposed—when active stability
selection is first introduced, until separately designed stability-aware
acquisition behavior exists. Trigger-reagent true-zero masks must be excluded
when active stability is enabled because an untriggered condition has no
meaningful stability trajectory.

#### Staged implementation and validation gates

| Stage | Scope | Validation gate |
|---|---|---|
| **12A** | Backward-compatible Header parsing and validation; trigger validation; fixed-window trajectory metrics, low-signal handling, λmax drift, and condition-level aggregation functions. Settings are `auto_stability_mode`, `auto_stability_trigger_reagent`, `auto_stability_scan_schedule`, `auto_stability_observation_window_s`, `auto_stability_scan_interval_s`, `auto_stability_min_peak_absorbance`, and `auto_stability_mixing_mode`. No robot, scan, shake, model, or acquisition behavior changes. | **Implemented.** Python 3.9 compilation and Header/synthetic trajectory tests passed, including a source-level contract that the configuration method does not invoke physical or optimizer methods. No dry debug is needed. |
| **12B** | Auto-only timestamped scan manifest and active-completed-well observer; unique unmerged raw scan reservations; raw scan and manifest paths under `pr_data/stability/` and `pr_data/auto_stability_scan_manifest.csv`. A trigger dispatch is recorded as pending, then becomes active only after a recorded controller completion point. Stage 12C uses the existing Pi transfer `ready` acknowledgement as a per-well controller-observed timing reference. Ordinary callbacks are preserved. | **Implemented.** Python 3.9 compilation and controller-free observer/source-contract tests passed. No scheduling-enabled dry debug was needed for this foundation alone. |
| **12C** | Plate-shake active-well scheduler: after a trigger-completed cohort, one 30 s whole-plate shake and one unmerged active-set scan are performed. `cadenced_active_set` adds unshaken scans while a well is eligible; `each_completion` is rejected until a separately validated nonperturbing policy exists. Raw CSVs move to `pr_data/stability/raw_scans/`, manifest schema v3 records the immutable active logical-well→physical-reader-location mapping as well as trigger basis, observation reason, mixing/shake provenance, and reader start/end UTC timestamps, and a batch blocks until every window ends. Missing raw output, invalid reader location/volume, or active wells from multiple batches fail closed. | **Implemented and controlled dry-debug closed.** The 2026-09-11 dry debug verified trigger timing, active-well membership, shake/scan sequence, raw-scan preservation, manifest accuracy, no merged kinetic scans, and correct post-window exclusion. It does not clear long-cohort chemistry or stability-directed selection. |
| **12D** | Stability data/reporting layer: classify reader intervals as fully in-window, boundary-spanning, or outside; export requested-versus-achieved cadence; parse immutable raw per-well trajectories; apply separate stability QC; aggregate valid physical-well replicates to conditions; export stability CSVs, plots, and report sections. λmax QC and stability QC remain separate. The default metric path excludes boundary-spanning intervals while retaining them as auditable raw evidence. | **Implemented and controlled dry-debug closed.** The 2026-09-14 dry debug verified CSV/report/plot export, immutable raw-layout mapping, full-interval eligibility, observed cadence labeling, low-signal exclusion without a fabricated rate, stable condition denominators, and the report-only boundary. Countdown/QC-text closeout regressions are covered by hardware-free tests. It does not clear chemistry-derived stability performance, long cohorts, or stability-directed selection. |
| **12E** | A separate cumulative stability GP trained only on complete, QC-approved condition-level stability observations. It uses `log10(loss rate in absorbance/s)` internally while preserving raw rates and recipe provenance in an audit export. Imported λmax-only history is explicitly excluded; the λmax GP and its history remain unchanged. | **Implemented; hardware-free validation passed.** Python 3.9 compilation and focused synthetic/source-contract tests verify eligibility/provenance, cumulative/atomic model refresh, no-history-regression, and observational controller placement. No dry debug is required at this point. |
| **12F-A/B** | Target-then-stability Header contract and lexicographic λmax-first hybrid selection. It is retained as the later optional combined mode. | Hardware-free validation passed; controlled dry debug remains required before any chemistry use in this hybrid mode. |
| **12F-C** | Target-free `stability_only` Header contract: blank/omitted target and target tolerance; required user-selected minimum/maximum reference-peak absorbance, signal-confidence multiplier, and replicate log-loss-rate variability bounds. | **Implemented; incorporated into 12F-F lifecycle validation.** |
| **12F-D** | Independent cumulative reference-peak absorbance companion model, with condition-level signal provenance kept separate from the loss-rate GP and λmax GP. | **Implemented; incorporated into 12F-F lifecycle validation.** |
| **12F-E** | Stability-only optimizer: retain all physical/mask constraints, require the signal-model predictive interval to lie within the user-selected absorbance bounds, then minimize predicted post-peak log loss rate. No λmax fallback; insufficient evidence or no eligible candidate stops before a new recipe. | **Implemented; incorporated into 12F-F lifecycle validation.** |
| **12F-F** | Controller lifecycle, current-run companion-model refresh gate, target-free selection provenance, stability-only CSV/report exports, and explicit ordinary-wavelength audit labeling. λmax remains raw observational provenance only; target stopping, target plots, checkpoint import/save, and target-EI are inapplicable. | **Implemented and controlled dry-debug closed.** The 2026-09-21 `DEBUGRTG_STAGE12F_2` `--no-sim` run verified immutable raw scans/manifest linkage, DEBUG-only evidence labeling, companion-model fitting, stability-selected follow-up execution, final exports, and clean journal finalization. It does not clear chemistry interpretation, long-cohort timing, or targeted pipette mixing. |
| **12G** | Small controlled chemistry validation in `monitor` mode: few conditions, triplicates, one trigger, fixed cadence, plate shake only, and a short scientifically meaningful observation window. | Human review of curves, peak timing, cadence, replicate agreement, and scientifically justified absorbance bounds before real chemical stability evidence is used to assess or support stability-only selection. |
| **13A** | Pure monitoring lifecycle contract: fixed decision horizon versus maximum observation window, plateau-confirmation candidate requirements, terminal-QC retirement semantics, condition-level readiness, and backward-compatible fixed-window Header mapping. Targeted pipette-mixing hardware constraints remain deliberately deferred to 13B. | **Implemented; hardware-free validation passed.** Python 3.9 compilation, stability regression tests, pure lifecycle transition tests, and AST/diff review passed. No robot, reader, scheduler, GP-selection, or workbook behavior changed. |
| **13B** | Narrow Auto-main/Pi well-mixing capability with validated destination, pipette suitability, volume, tip state, contamination policy, completion acknowledgement, and compatibility snapshot update. Pi `main` remains untouched; only `Auto-main` changes through the established bundle workflow. | **Implemented on Auto-main; static/Pi simulation review passed.** It is not cleared for an unattended or chemistry run; first physical use remains the supervised water-only test. |
| **13C** | Lab-PC controller-to-Pi targeted-mix handshake: exact request/acknowledgement schema, capability and current plate-identity gate, pre-dispatch journal plus observer-manifest intent, structured completion provenance, and explicit no-retry handling for timeout/malformed/rejected responses. The existing `plate_shake` path remains unchanged and this handshake is not yet scheduled. | **Implemented; hardware-free Python 3.9 contract, observer, lifecycle-event, AST, and diff checks passed.** No robot, reader, transfer, mixing, schedule, or Header behavior changes. |
| **13D** | Per-trigger overlapping-active-set scheduler: after each confirmed trigger completion and targeted mix, perform one immutable reader acquisition over the union of eligible new and older active wells across batches; preserve per-well trigger/batch provenance; never re-shake or re-mix older wells; support nonduplicative between-trigger cadence; freeze decision-ready conditions for later model selection while older wells remain under extended audit observation; and after the final scheduled batch, drain monitoring until no active well remains. | **13D-A through 13D-E are implemented with hardware-free validation and the 2026-11-11 fixed-window cross-batch water validation is closed.** The two-batch run verified same-plate mixed-batch scans, immutable decision snapshots, extended audit collection, and final draining. Adaptive plateau retirement remains deferred. |
| **13E** | Supervised physical water-only targeted-mix validation: begin at the conservative one-cycle 20 uL P300 path in actual 96-well reaction wells, then evaluate any separately approved volume escalation. Confirm actual plate geometry, tip handling, reader-tray state, and no unintended movement before any chemistry. | **Conservative 20 uL x 1 configuration validated across six water-only wells on 2026-10-07.** This does not establish chemical mixing quality, validate a larger mix volume/cycle count, or clear large-batch stability-directed chemistry selection. |
| **13F** | Reader-acquisition consolidation and small chemistry comparison of plate shake versus targeted pipette mixing, preserving ordinary λmax processing and stability provenance without duplicate reader passes. | Regression plus human review of trajectory reproducibility, time-to-first-observation, λmax impact, practical reader throughput, and chemistry evidence before large-batch stability-directed selection. |

Later follow-ons after the staged targeted-mixing work are stability-aware
`core3`, stability-aware target-EI or Pareto selection, alternative spectral
metrics such as integrated area, and special handling for intentionally stable
low-signal conditions.

### Current acquisition semantics

Every candidate first passes the existing mask and physical-feasibility route.
The remaining selection score is minimized as follows:

| Mode | Minimized score |
|---|---|
| `exploit` | `(predicted_mean_nm - target_nm)^2` |
| `explore` | `-predicted_standard_deviation_nm` |
| `balanced` | `abs(predicted_mean_nm - target_nm) - weight * predicted_standard_deviation_nm` |
| `target_ei` | negative expected improvement in QC-approved condition-level target error |

`target_ei` is not ordinary expected improvement on raw λmax, and its
incumbent is never set by one favorable replicate. The all-off mask remains
excluded; ON variable reagents must be at least 5 µL; OFF reagents are exactly
zero; water top-off is either zero or at least 5 µL; overflow is infeasible.

When `allow_true_zero` is enabled, the optional Header
`true_zero_reagents` setting selects which variable reagents may be exactly
zero. It accepts comma- or semicolon-separated canonical variable-reagent
names case-insensitively, plus `all` and `none` aliases. Unselected variable
reagents remain required ON and retain their 5 µL-equivalent lower bound.
The all-off recipe remains excluded. A missing list preserves legacy behavior:
all variable reagents are eligible when `allow_true_zero` is true, and none
are eligible when it is false. Unknown, duplicate, fixed-reagent, or
contradictory Header values fail before Auto execution.

### Boundary-aware spectral-response foundation — July 23, 2026

The optional Header `auto_spectral_response_policy` now provides an explicit,
backward-compatible distinction between an exact interior λmax observation and
a scan-boundary-censored outcome:

| Policy | Behavior |
|---|---|
| `audit_only` (default) | Retains historic behavior: exact 300/1000 nm maxima remain finite λmax values for QC, primary-GP training, incumbents, and stopping, while their boundary status is audited. |
| `boundary_aware` | Treats only an extracted maximum exactly at 300 or 1000 nm as censored. It remains in raw well/condition audit output, but is excluded from exact-λmax QC, primary-GP training, target-EI incumbents, and target stopping. No arbitrary low-signal or near-edge cutoff is used. |

The controller records an immutable per-replicate observation type
(`interior_peak`, `lower_scan_censored`, `upper_scan_censored`, or
`unknown_scan_quality`), exact-λmax eligibility and reason, and
future usable-spectrum-model eligibility in `auto_model_performance_log.csv`.
The report summarizes those counts and identifies the active policy.

An interior pair plus one censored replicate can train the primary λmax GP and
can support a target decision if it passes the existing two-replicate and
replicate-SD gates. A fully censored later optimizer batch leaves primary GP
history unchanged but is counted as a completed physical batch, avoiding
history corruption or an unbounded retry loop. A fully censored initial seed
batch fails clearly because no exact λmax GP can be initialized.

Validation on July 23 used `/usr/bin/python3` version 3.9.6: `py_compile`
passed for `controller.py`, `optimizers.py`, and the focused test module;
130 focused isolated tests and 134 total isolated tests passed. The focused
Stage 3 tests also verified fresh cumulative binary classifier reconstruction,
finite probability output, binary-history validation, and controller replay of
interior/censored replicate labels. No controller launcher, robot, plate
reader, credential workflow, or live protocol ran.

The local review environment now contains `GPy 1.13.2` with its compatible
NumPy/SciPy requirements. `GPy.models.GPClassification` returns finite
probabilities in `[0, 1]` when constructed from cumulative binary
observations. Its returned variance is not finite in this environment and is
therefore never used. Additionally, calling `set_XY()` after changing the
observation count fails in GPy's EP inference implementation. Auto-RTG
therefore rebuilds a fresh classifier from the complete cumulative assessed
replicate history after each batch rather than mutating it in place.

Under `boundary_aware`, each objectively assessed replicate contributes one
binary outcome: `interior_peak` is usable and exact 300/1000 nm boundary
maxima are not usable. Unknown scan quality is retained in audit output but
does not become a guessed binary failure. The companion classifier is passive:
it does not change masks, transfer bounds, physical feasibility, primary
lambda-GP training, target-EI incumbents, early stopping, or acquisition.

Existing conditional mean and GP-SD maps are now explicitly interpreted as
`lambda max | interpretable spectrum`. Separate maps show
`P(interpretable interior spectrum)` and the joint quantity
`P(interpretable spectrum) × P(target window | interpretable spectrum)`.
Optical reliability is never shown with the gray physical-infeasibility
overlay, because a recipe can be physically executable yet optically
unreliable. Reliability-aware acquisition remains a separately approved,
future Stage 5 policy decision.

### Vectorized conditional-slice feasibility — July 30, 2026

High-dimensional conditional slices retain their established GP prediction
grids and scalar physical rules, but the plotting path now evaluates raw
recipe feasibility in chunk-bounded NumPy batches rather than calling the
scalar helper once per plotted point. The batch implementation preserves the
0-or-at-least-5 uL variable-transfer rule, selected true-zero eligibility,
all-variable-off exclusion, water top-off executability, and overflow
rejection. It is read-only and affects no robot transfer, optimizer selection,
model history, QC decision, or plot-grid definition.

Synthetic 2D through 5D tests compare batched outputs with the established
scalar evaluator for permitted zeros, disallowed/non-executable transfers,
all-off recipes, overflow, per-reagent transfer volumes, water balance, and
final mask feasibility. The controller prefers the batch helper when supplied
by `OptimizationModel` and retains its scalar fallback for legacy isolated
test doubles.

### Bounded conditional-slice rendering — Stage 5 Part 2

After the complete read-only panel snapshot has been built in the parent
controller, each higher-dimensional atlas page and standalone conditional
slice is now an independent bounded process-pool task. Workers load only the
precomputed NumPy/pure-Python panel snapshot and one render-plan selection;
they never receive, refit, or query the live GP, robot client, or controller
execution state. The pool is capped at four workers and leaves one detected
CPU available, avoiding unbounded CPU and memory pressure on the lab PC.

The parent preserves the original deterministic artifact order, shared field
color limits, filenames, folders, overlays, and reference markers. It reports
one carriage-return live terminal status line (`completed/total | elapsed`),
with saved-transcript milestones rather than one line per artifact. A worker
failure cancels queued work, raises a clear error identifying completed work,
and retains already-written artifacts for audit; it does not silently return a
partial suite. Source-level and synthetic orchestration tests confirm that the
parent submits each planned artifact once, restores serial output ordering, and
that child workers use the immutable snapshot with parallel rendering disabled
to prevent recursion.

The controlled five-variable `DEBUGRTG_STAGE5_part1` dry run completed both
the after-model-update and final conditional-slice suites without a traceback;
the terminal recorded 60 generated conditional-slice artifacts per suite. Its
observed plotting interval was approximately 40 seconds. A presentation-only
follow-up makes standalone slice headers responsive to the wrapped main title,
two-column legend height, and wrapped `Hold:` provenance annotation, so long
held-reagent lists cannot be cut off at the export edge. The same follow-up
compacts the pairwise design-space title/legend band without moving any plotted
recipe coordinates or changing GP, feasibility, or execution behavior. Later
controlled output review found and corrected atlas row/footer collisions; those
layout changes remain presentation-only and do not change numerical panels,
feasibility, or robot behavior.

### Imported-continuation numbering, run provenance, and seed labeling — July 24, 2026

Commits `4ae04b1` (plot styling) and `248d95d` (numbering, provenance, seed
labeling). This work began as a read-only audit of a deliberately paired debug
run set supplied by the project owner: `RTG_debuggingsave2` ran
`auto_model_checkpoint_mode = save`, and `RTG_debuggingimport` then resumed
from that run's `model_final.zip` through the prior-run import route. Only
`data_dir` and the checkpoint mode differed between the two worksheets.

#### What the audit confirmed as already correct

Checkpoint save/import behaved as designed. Packages were written at all three
boundaries, contained only checksummed JSON/NumPy payloads, and the resumed run
skipped its seed design, archived the source immutably, and wrote
`import_provenance.json`. Cumulative GP history was preserved exactly across
the import boundary: ten imported observations plus seven new QC-included
replicate rows produced seventeen, with no regression to seed-plus-newest.
Volume invariants held exactly, with water pinned near its 5 µL floor and the
variable total capped at 195 µL. Acquisition scores reproduced their documented
formulas to full precision.

#### Defect 1 — condition counter read a key the controller never writes

The import restore path computed its starting condition number from
`row.get('condition_number')`, but performance rows use `reaction_number`. The
lookup therefore always found nothing and reset the counter to zero instead of
continuing above the imported history.

This survived review because the corresponding test fixture invented the same
`condition_number` key. Production and test agreed with each other and both
disagreed with the real row schema. The fixture now mirrors the keys the
controller actually writes, and a regression test asserts `condition_number` is
not honored for numbering.

#### Defect 2 — batch counter never advanced past the imported history

`_run()` resets `batch_num` to zero for every protocol, and the seed path's
"batch 0 is the seed" increment sits after the import early-return, so it never
executed on the continuation route. The resumed batch was therefore labeled
batch 0, colliding with the imported seed batch and producing
`model_after_batch_000.zip`.

Both counters now derive from a shared `_get_next_auto_number_after_rows`
helper that ignores missing, non-numeric, and boolean values, so a partially
populated legacy row cannot pull numbering back onto existing keys. Against the
supplied checkpoint the condition counter continues at 4 and the first
continuation batch is 2.

#### Downstream defects repaired by the numbering fix

| Artifact | Prior behavior | Current behavior |
|---|---|---|
| `lambda_progress_final.png` | The `batch_number <= N` window silently dropped three of seven conditions, and two more overlapped at one x-position | All seven conditions render at distinct positions |
| `acquisition_portfolio_trace_final.png` | The inherited seed marker was overplotted by a new selection sharing its condition number | Seed and each portfolio mode occupy their own condition |
| `auto_design_space_exploration_*.png` | Duplicate condition annotations collided and the best-condition star was drawn on two unrelated recipes | Unique annotations and exactly one best-condition marker |
| Checkpoint and GP-surface filenames | A resumed run reused source-run batch numbers | Numbering continues across the lineage |

#### Per-row run provenance

Performance rows now carry two audit fields. `executed_in_current_run`
separates conditions this run physically executed from inherited checkpoint
history. `origin_run_directory` records the output directory of the run that
produced the condition; the run directory is used rather than the experiment
name because a save/import pair commonly shares one worksheet name.

On import the executed marker is forced to false rather than trusted, so a
second-generation import cannot inherit a stale true, while
`origin_run_directory` is preserved rather than overwritten. A row lacking the
stamp is backfilled from the immediate source. Rows written before these fields
existed are treated as locally executed, so older runs and older checkpoint
packages report unchanged.

Physical-well reporting is now scoped to locally executed rows. Previously the
report unioned the source run's well locations with the resumed run's, claiming
twelve wells spanning A1 through D2 for a run that used nine wells spanning A1
through A2, and advancing the same-plate reuse recommendation to `E2` instead
of `B2`. An imported continuation always starts a fresh plate.

#### Inherited seed-design labeling

An imported run performs no seed design, yet emitted figures titled
`Initial Maximin Seed Design` containing the source run's seed condition. Seed
figures and their report headings now read
`Inherited Seed Design (from <run>)`.

The named run is resolved from the seed row's own `origin_run_directory` stamp
rather than from this run's immediate import source, so a lineage of A imported
into B imported into C still attributes the seed to A. Fallbacks cover
pre-provenance packages (immediate source folder), the manual inbox route
(source run id), and finally a generic label. Titles route through one helper
for figures and one for report headings, so the default wording remains
declared at each call site. Filenames are deliberately unchanged, because plot
path routing and report lookups key on the
`initial_maximin_seed_design_` prefix.

#### Plot styling

Design-space gridlines were previously drawn in Matplotlib's default light grey
at 35 percent alpha and were effectively invisible. They are now green dashed
lines drawn behind plotted data. The three-dimensional case required a separate
mechanism: `Axes3D.grid()` only toggles visibility and silently ignores styling
keyword arguments, so pane grid appearance is set through each axis's
`_axinfo['grid']` entry.

#### Validation

Python 3.9.6 `py_compile` passed for `controller.py` and `optimizers.py`. The
full isolated hardware-free suite passed at 168 tests, up from 150 before this
work, including two new classes covering continuation numbering, well-span
scoping, and inherited seed labeling across single and multi-generation
imports.

Behavior was additionally checked by extracting the real controller plotting
and provenance methods from source and re-rendering the supplied
`RTG_debuggingimport` artifacts under both the as-executed and corrected
numbering, then comparing the outputs. A simulated third-generation import
confirmed that seed attribution survives more than one hop. No controller
launcher, robot, plate reader, credential workflow, or live protocol ran.

#### Reagent-free debug-run caveat

The two supplied runs were executed with no reagents loaded, which the project
owner confirmed was intentional. Every extracted λmax in both runs is therefore
an artifact of subtracting the hardcoded blank reference from an essentially
non-absorbing well: raw absorbance was flat within roughly ±0.003 AU, every
blank-corrected peak height was negative, and the reported maxima track the
minimum of the hardcoded blank array near 683 nm together with a shallow
secondary region near 824 nm. Replicate SD of exactly 0.0000 nm follows from
that determinism rather than from measurement agreement.

This is expected for a plumbing run and is not a defect. It is recorded here so
these two runs are read as mechanism validation only. Their checkpoints must
not be reused as a scientific prior, and the λmax values in their logs and
reports carry no chemical meaning.

#### Deliberately unchanged

Report condition counts still describe the model's full history rather than
this run's physical execution, and the exploration plot does not visually
distinguish inherited from newly executed optimizer conditions. Both now have
the provenance fields available should the project owner want them scoped.
Scan-quality gating remains warning-only, so a condition whose spectrum carries
no real peak can still pass QC; that remains the previously recorded deferred
issue rather than something addressed here.

### Current spreadsheet Header interface

Header rows are read by key, so their physical row order does not matter.
Every setting below is resolved before Auto execution. New optional settings
retain the stated legacy defaults when their Header row is absent.

| Header key | Current behavior and legacy default |
|---|---|
| `using_temp_ctrl`, `temp` | Existing temperature-module settings. `using_temp_ctrl` must be `yes` to enable temperature control; `temp` is then required and constrained to 4–95 °C. |
| `data_dir` | Existing output-directory identifier used by the Auto workflow. |
| `dilution_cont`, `dilution_vol` | Existing dilution-container and dilution-volume settings. |
| `target` | Required λmax target in nm. |
| `initial_data`, `max_iterations` | Required seed-condition count and maximum optimizer-batch count. |
| `num_duplicates` | Physical replicate wells per selected condition; defaults to `3`; must be at least `1`. In a portfolio, this count applies independently to each listed acquisition mode. |
| `target_tolerance_nm` | Maximum absolute condition-mean target error eligible for an early stop; defaults to `10` nm. It does not bypass QC or replicate-agreement requirements. |
| `replicate_sd_tolerance_nm` | Maximum sample SD across QC-included replicates for a condition to establish a target-EI incumbent or an early stop; defaults to `25` nm. It gates target decisions, not normal model-training eligibility. |
| `allow_true_zero` | Enables true-zero search. A missing row remains `false`, preserving legacy all-ON optimization. |
| `true_zero_reagents` | Optional selective true-zero list used only when `allow_true_zero` is enabled. It accepts case-insensitive comma- or semicolon-separated variable-reagent names, plus `all` and `none`. A missing list preserves legacy all-or-none true-zero behavior. |
| `acquisition_mode` | Singular interface: `exploit`, `explore`, `balanced`, or `target_ei`; missing defaults to `exploit`. `target_ei` requires at least two duplicates so a replicate-agreement decision is defined. When a portfolio is active, set this field explicitly to `off`. |
| `acquisition_modes` | Optional ordered semicolon-separated portfolio with no duplicate canonical modes. `core3` expands to `exploit;explore;balanced`. `off` disables the portfolio. The listed order is a preference order only when selections collide within the configured diversity radius; all modes otherwise select from the same pre-batch cumulative GP. A portfolio containing `target_ei` also requires at least two duplicates. |
| `portfolio_min_distance` | Portfolio diversity radius in normalized design space. Friendly values include `none` = `0.00`, `modest` = `0.05`, `strong` = `0.10`, and `very_strong` = `0.15`; finite numeric input from `0` through `1` is also accepted. It is inactive when `acquisition_modes` is off. |
| `auto_plot_profile` | `standard`, `final_only`, or `off`; missing defaults to `standard`. It controls automatic diagnostic/final plots, not model fitting, acquisition, QC, or execution. |
| `auto_terminal_verbosity` | `essential`, `standard`, or `diagnostic`; missing defaults to `standard`. `off` means essential safety/scientific output, not silence; `limited` maps to standard; `all` maps to diagnostic. Persistent CSV/report audit output is unaffected. |
| `auto_model_checkpoint_mode` | `off` (legacy default), `save`, or `import`. `save` exports immutable JSON/NumPy packages after the seed GP fit, every completed optimizer batch, and finalization to `Model_Checkpoints/`. For `import`, before completing the reagent sheet choose either `manual` (place exactly one compatible package in this run's `Model_Checkpoints/Import_Here/`) or `run` (enter an exact prior `Protocol_Outputs` folder name such as `RTG_020`, then select `final`, `seed`, `batch N`, or a listed package filename). Prior-run selection is restricted to direct output-run children and canonical checkpoint files; arbitrary paths are rejected. Auto checksum-validates and archive-copies the source, writes `import_provenance.json`, then rebuilds a fresh model from numeric cumulative history after confirming current chemistry, normalized bounds, and spectral-response policy compatibility. The imported model skips a new seed design; `max_iterations` applies to new batches only. |
| `auto_preparation_mode` | `off` (legacy default) or `required`. `required` requires a validated `auto_preparation` worksheet and runs its grouped working-solution preparation once after the Auto-main handshake and before seed generation. It cannot currently be combined with checkpoint import. The worksheet uses `enabled`, `stock_source_group`, `stock_concentration_mM`, `working_concentration_mM`, `tube_count`, `final_volume_per_tube_uL`, `destination_labware`, and `destination_container`; optional ordered `destination_locs` and `destination_deck_positions` reserve declared-`empty` locations, while optional `water_source_policy` accepts `auto` (location-based behavior), `temperature_controlled`, or `ambient`. `temperature_controlled` selects water on the temperature module; its actual temperature comes from Header settings. Each enabled row produces identical working tubes through water → stock → mix. Auto-main remains the authority for physical destination availability and capacity. |
| `auto_source_volume_check` | `off` (legacy default) or `required`. `required` performs a fail-closed aggregate source-inventory preflight before each batch. |
| `auto_source_reserve_volume_uL` | Nonnegative additional source reserve beyond the robot's dead-volume calculation; defaults to `0`. It matters only when source-volume checking is required. |
| `auto_plate_replacement_mode` | Retired compatibility key. Omit this row for new worksheets. Existing values are tolerated and ignored: controlled between-batch identical-plate replacement is a built-in terminal operator hold, not a spreadsheet-selectable mode. |
| `pi_legacy_tare_offset_g` | Retired compatibility key. Omit this row. A blank or explicit `0` is accepted as a no-op for worksheet migration; any nonzero or invalid value fails before execution because the calibrated Pi uses the measured mass unchanged. |
| `auto_spectral_response_policy` | `audit_only` (default; preserves legacy finite-boundary treatment) or `boundary_aware` (censors only exact 300/1000 nm maxima from exact-λmax routing). Aliases `audit`, `boundary`, and `censored` are accepted. |

The singular and portfolio acquisition interfaces are deliberately mutually
explicit. A new portfolio worksheet must put `off` in `acquisition_mode`; a
legacy worksheet lacking `acquisition_modes` remains singular and defaults to
`exploit`. This prevents a spreadsheet from silently mixing two selection
interfaces.

### Tare correction and calibrated Raspberry Pi runtime

The robot runtime owns the calibrated tube tare constants: 1.4 → 1.7 g for
the 2 mL class, 6.9731 → 7.2731 g for the physical 15 mL tube class, and
13.3950 → 13.6950 g for the 50 mL class. Auto-RTG sends the measured
tube-plus-solution masses unchanged; it no longer performs a controller-side
payload adjustment. Historical worksheets with a nonzero
`pi_legacy_tare_offset_g` fail clearly before execution so they cannot
double-correct the calibrated runtime. This does not substitute for physical
tare verification.

### Current report provenance

`auto_run_report.md` records the configured target tolerance and replicate-SD
tolerance alongside the condition-level QC stopping rule. When terminal output
records a validated target stop, the report identifies the triggering batch,
condition, QC-cleaned mean, target error, replicate SD, and physical replicate
well locations captured in `auto_model_performance_log.csv`. It also defines
each active acquisition mode and explains the ordered portfolio's normalized
RMS diversity radius. These report fields are audit metadata only; they do not
alter recipe selection, QC, GP training, or robot execution.

The report keeps compact reader-facing results, warnings, and conclusion ahead
of the complete machine-oriented audit appendix. The appendix remains in the
same Markdown file after the conclusion so Markdown-aware viewers can expand
full recipe, mask, optimizer, QC, and volume-balance records, while Google
Drive plain-text preview reaches the scientific narrative first.

Experiment Overview also derives the physical plate-well span from recorded
condition-level replicate-well locations. It reports the first and final wells
in controller plate order, unique physical-well count, remaining sequential
well capacity, and the recommended next plate-reader starting well for
same-plate reuse. This is audit-derived guidance, not a capacity prediction;
the operator must still confirm that no other wells were used before reusing
the plate.

`experiment_data.csv` remains the physical-well-level export. Its Auto
variable-reagent columns are labeled as final-reaction concentrations in mM
and its response column as λmax in nm. These labels clarify exported physical
units without changing internal normalized GP coordinates, raw data, model
training, recipe selection, or execution.

### July 21, 2026 — Selective true-zero and report-usability follow-up

The active branch incorporated selective true-zero masks, explicit raw-data
column labels, and report usability/provenance improvements in:

```text
7567290  Add selective true-zero controls and label Auto experiment exports
2678599  Improve Auto report readability and plate reuse guidance
```

The source-level validation at the time of this follow-up covered Header parsing,
selective mask generation, controller transfer validation, 2D feasibility
overlay semantics, legacy all-or-none true-zero compatibility, labeled raw
export columns, appendix placement after the conclusion, and plate-span/reuse
guidance. That point-in-time hardware-free suite result was 118 passing tests
after compilation using the available local runtime. The superseding current
reconciliation result is 121 passing tests and is recorded above.
No controller launcher, robot, plate reader, credentials, or live protocol
path was invoked. These results validate code behavior and audit output only;
they do not substitute for a supervised physical validation of selective
true-zero chemistry or same-plate reuse.

### Current plotting/output behavior

New controller-generated Auto plots use this categorized layout. Existing
root-level plot locations remain readable through report fallback logic.

```text
Plots/
  progress/
  design_space/
  gp_surfaces/
    2d/
      mean/
        atlases/
      uncertainty/
        atlases/
      {field}/feasibility_overlays/
        atlases/
    3d/
      {mean, uncertainty, target_probability}/
        atlases/
        conditional_slices/
        feasibility_overlays/
          atlases/
          conditional_slices/
    {4d-and-higher}/
      {mean, uncertainty, target_probability}/
        atlases/
        conditional_slices/
        feasibility_overlays/
          atlases/
          conditional_slices/
  auto_plot_manifest.csv
```

All GP-surface artifacts now use the same directory vocabulary. An `atlases`
folder contains the complete surface for that field (a single 2D map, a 3D
three-slice atlas, or a paginated higher-dimensional atlas); a
`conditional_slices` folder contains individual held-recipe views; and
`feasibility_overlays` mirrors the same distinction for physical-constraint
diagnostics. Existing filenames remain stable for report compatibility.

For each three-variable plot stage, the five established multi-panel slice
atlases are preserved. Fifteen standalone conditional slices are added: one
per held reagent for mean, uncertainty, target probability, mean-feasibility,
and uncertainty-feasibility. These are renderings of the same already-computed
conditional GP panel data; they do not change model fitting, acquisition,
recipe generation, or robot execution. They add expected rendering time.

### Dimension-aware plotting scope

| Variable-reagent count | Current Auto plot behavior | Interpretation boundary |
|---:|---|---|
| 0 | No design-space plot; a warning explains that no variable concentration columns were found. | No chemistry-space visualization is possible. |
| 1 | Seed and full 1D design-space strip plots. | Direct physical concentration axis. |
| 2 | Square seed/full design-space plots; GP mean and uncertainty heatmaps; separate feasibility-overlay versions of those heatmaps. | Both axes are physical reagent concentrations. The original and overlay figures remain distinct artifacts. |
| 3 | Pairwise and cubic seed/full design-space plots; conditional mean, uncertainty, target-probability, and feasibility slice atlases plus standalone slices. | Each GP slice holds one reagent at a stated physical concentration while displaying the other two. It is a conditional view, not a full 3D response surface. |
| 4–6 | Complete pairwise-projection and parallel-coordinate seed/full design-space plots, plus every two-reagent conditional GP slice as paginated atlases and standalone views. | Each slice holds all non-displayed reagents at one stated shared QC-aware reference recipe; projections and slices do not show a complete multidimensional response surface. |
| 7+ | Compact pairwise, parallel-coordinate, and two-component PCA seed/full design-space plots, plus paginated all-pair conditional GP slice atlases and standalone views. | PCA axes are display coordinates rather than physical reagent axes. Conditional-slice count grows as D choose 2, so plot generation time and output volume increase with dimension. |

Portfolio runs also produce an acquisition trace alongside the ordinary
progress and replicate plots. The trace uses mode-specific markers for
`exploit`, `explore`, and `balanced`, distinguishes filled QC-included observed
condition means from hollow GP predictions, and labels observed SEM separately
from predictive GP SD. Its data are common-model portfolio diagnostics; it
does not create separate GPs or alter the ordinary cumulative plots.

## Current hardware-free validation evidence

```text
Baseline: Auto at 356971a
Active commit: Auto-RTG at b152ed1
Reviewed range: Auto...Auto-RTG (174 commits)
```

The reconciled current source passed the following hardware-free validation on
Python 3.9.6:

```text
PYTHONPYCACHEPREFIX=/tmp/ot2control_pycache /usr/bin/python3 -m py_compile \
  controller.py optimizers.py ot2_robot.py tests/test_acquisition_scoring.py \
  tests/test_auto_plot_organization.py
/usr/bin/python3 -m unittest -v tests.test_auto_plot_organization \
  tests.test_acquisition_scoring
```

Result: 121 isolated tests passed. Source-level AST inspection also found no
duplicate class-method definitions in `controller.py`, `optimizers.py`, or
`ot2_robot.py`. No controller launcher, robot, plate reader, credentials, or
live protocol path was invoked. These results validate isolated code behavior
and audit output only; they do not establish physical readiness or replace a
human-supervised dry/debug or chemistry review.

`git diff --check Auto...Auto-RTG` still reports accumulated trailing
whitespace in historical legacy code and Markdown hard-break lines. That is a
nonfunctional formatting debt in the full branch range, not a failed
controller/optimizer validation. It should be addressed only in a separate
formatting-only review, not mixed into scientific or robot-control work.

### RTG_014 output-audit follow-up — July 17, 2026

The saved RTG_014 three-variable chemistry output was reviewed after it
stopped on a validated condition-level target hit. The categorized plot files
and manifest were produced correctly, but two presentation/report defects were
identified:

- standalone conditional-slice titles and legends could be clipped because
  their compact canvas did not accommodate long reagent and feasibility labels;
- the Markdown report still hard-coded root-level final progress/replicate
  paths, causing broken embeds and false `not found` entries despite the files
  existing in `Plots/progress/`.

The subsequent active-branch follow-up gives individual slices a wrapped title and
dedicated legend band, routes final progress/replicate report links and file
status through the categorized-path resolver, and records an explicit
condition-level-target-hit exit reason. It does not change chemistry,
liquid-handling, GP fitting, QC, acquisition, or stopping behavior. This
follow-up requires a later controlled output review to validate the rendered
standalone figures in the lab environment.

### Spreadsheet-configurable replicate agreement — July 20, 2026

`replicate_sd_tolerance_nm` is an optional Header setting for the maximum
sample SD across QC-included replicates of a single condition when deciding
whether that condition may establish a target-EI incumbent or stop an Auto
run. A missing value preserves the established 25 nm default. This is a
replicate-SD threshold, not an SEM threshold: more replicates can lower SEM
without making their individual λmax values agree more closely.

The setting does not change replicate outlier exclusion, model-training
eligibility, GP fitting, acquisition scoring, or liquid handling. It only
controls the stricter target-decision gate already applied after QC. For
example, a value of `15` nm rejects a condition with a QC-included replicate
SD above 15 nm as a target-EI incumbent and early-stop candidate, while its
approved observations may still contribute to GP training.

## Recommended roadmap from the current state

### 1. Next controlled validation: short three-variable output audit

Before adding further visualization or acquisition features, run a small,
human-supervised three-variable dry/debug or water-only workflow using the
current `Auto-RTG` commit. Confirm the output folders, plot manifest,
standalone slices, lifecycle messages, source preflight, recipe-design CSVs,
volume balances, performance log, and report in the actual lab environment.
This is an output/workflow check, not a claim of chemical optimization.

### 2. Before a medium supervised three-variable chemistry run

The next high-value work is operational and scientific hardening—not more
cosmetic plotting.

1. **Review the new λmax scan-quality diagnostics and specify a chemistry
   policy.** The performance log now records blank-corrected peak height and
   endpoint maxima as warning-only metadata. Low-amplitude or edge-dominated
   spectra can still yield numeric λmax values that are not scientifically
   informative. Before changing model eligibility, explicitly choose and
   validate any peak-height, prominence, or signal-to-noise threshold against
   chemistry-relevant controls.
2. **Verify source inventory against prepared vessels.** The source preflight
   is fail-closed only when cached source inventory is current. Confirm vessel
   identity, aspiratable volume, reserve, and full-batch demand. Do not assume
   that an aggregate controller-side check proves automatic backup-source
   switching at the robot-control layer. Keep
   `auto_source_volume_check` set to `required` for supervised chemistry runs;
   the reserve setting is intentionally inactive when the check is `off`.
3. **Resolve or audit water-tip reuse.** A transfer/tip audit CSV and explicit
   tip-policy decision are advisable before a larger or contamination-sensitive
   chemistry campaign, especially if water-used tips can transition to other
   reagents.
4. **Run the medium `core3` experiment under direct supervision.** With six
   seed conditions, two optimizer iterations, three modes, and three
   duplicates, the planned total is 36 wells:

   ```text
   seeds:      6 conditions × 3 duplicates = 18 wells
   iterations: 2 × 3 modes × 3 duplicates = 18 wells
   total:                                 36 wells
   ```

   Interpret it as controlled chemistry validation. Review every
   condition-level QC decision and selected acquisition mode before claiming
   optimization success.

### 3. After that run passes review

- repeat the chemistry system on another day to assess reproducibility;
- compare portfolio-mode outcomes using their common cumulative GP history;
- decide whether `target_ei` adds practical value for the chemistry;
- only then increase plate occupancy or iteration count.

### 4. Implemented safety feature: same-container source refill at batch boundary

The implemented `auto_source_volume_check=required` preflight is intentionally
an operational gate rather than an acquisition constraint. After the optimizer
has selected the next scientifically appropriate batch, the controller builds
the exact duplicate-expanded protocol dataframe and checks its resolved
transfers against current robot-reported aggregate aspiratable inventory plus
the configured reserve. It must continue to reject a deficient batch before
any liquid handling begins.

Stage 6 now provides the narrowest safe human-supervised replenishment path at
that boundary:

1. retain the already selected, fully audited batch without re-optimizing it;
2. present the insufficient source, available aspiratable volume, planned
   demand, reserve, and deficit in terminal output and a persistent audit file;
3. pause before protocol execution, allowing the operator to refill and
   reweigh the **same registered source container**;
4. validate the same source identity, fixed calibrated tare, physical tube
   capacity, and a monotonic Pi inventory revision; then either execute the
   unchanged approved batch after both preflights pass or fail closed.

The controller may keep a shadow withdrawal ledger for prediction and audit,
but a fresh robot inventory response at every batch boundary remains the
authority because actual consumption can differ through dead volume, priming,
retries, manual handling, or robot-side tube switching. This feature must not
silently alter GP acquisition scores or make a scientifically valuable recipe
unavailable merely because a stock is temporarily low.

This feature is deliberately not a general recovery system: it cannot add or
substitute a source, change concentration or mapping, alter the recipe, or
continue without an interactive operator. Complete tip-rack and identical-plate
replacement now have their own separately validated pre-batch holds; they do
not broaden same-container source refill.

### Deferred, not immediate

- further plot styling unless a new controlled output audit finds a readability
  defect;
- source substitution or unattended registration of new reagent sources;
- a Drive adapter and editable remote workbook action surface; the local Live
  workbook and durable offline queue exist, but no network dependency is
  configured;
- targeted controlled checks of grouped Auto preparation topologies when they
  are used (for example, explicit destinations or each preparation-water
  policy); Stage 9 itself is closed under the accepted controlled-debug review;
- imported-model reconciliation with required Auto preparation;
- Stage 12D–13 optical nanocrystal-stability work: interval-aware trajectory
  QC/reporting, separate stability modeling and lexicographic selection, then
  validated targeted pipette mixing and reader-acquisition consolidation;
- broader model changes such as heteroscedastic/noise-aware GP fitting;
- unattended or large-scale chemistry optimization;
- promotion of `Auto-RTG` into `Auto-RTG-v1`.

---


# Historical Stable-v1 Record — Not Current Auto-RTG Status

> [!IMPORTANT]
> Everything below this heading is retained as provenance for the stable-v1
> checkpoint and the development plan that preceded `Auto-RTG`. It is not a
> current implementation checklist. References to `stable/auto-rtg-v1`,
> `feature/acquisition-modes`, deferred acquisition modes, or a missing
> source-volume hard-stop describe the historical state, not the active
> `Auto-RTG` branch reconciled above.

# Stable V1 Branch Checkpoint

## Branch designation

The validated software baseline documented by this file is intended to live on:

```text
stable/auto-rtg-v1
```

New acquisition-function development should branch from this checkpoint into:

```text
feature/acquisition-modes
```

The stable branch should not receive experimental acquisition-function changes directly. It should move
only after a later feature branch passes static validation, synthetic optimizer tests, a controlled debug
run, and review of the generated scientific outputs.

## Validated code identity

The stable checkpoint was validated with the following file identities:

| File used for stable checkpoint | Equivalent uploaded copy | SHA-256 |
|---|---|---|
| `controller(199).py` | `controller(200).py` | `41b52de144646fc6b79731e4d6114aa733224cee9a40493fb828a95caa398081` |
| `optimizers(77).py` | `optimizers(78).py` | `85d08e67cb4788f5e337ed00478f031077d09a284638adb20274e8536e5fac23` |

The paired copies are byte-for-byte identical. The version numbers in parentheses are local upload labels,
not repository filenames; the repository files remain `controller.py` and `optimizers.py`.

## Stable-checkpoint validation evidence

The July 13 checkpoint includes:

- successful Python 3.9 parsing and compilation of the controller and optimizer,
- validation of the controller-to-optimizer public interface,
- corrected cumulative GP training history across successive batches,
- corrected 2D GP heatmap orientation,
- post-model-update prediction and uncertainty grid refresh,
- removal of stale pre-experiment grid refresh,
- condition-level replicate QC and model-training selection,
- target-hit and max-iteration stop-state preservation,
- standard lifecycle plot generation after measurement, after model update, and at finalization,
- successful generation of seed-only and full Auto design-space plots after the NumPy-array bounds fix,
- CSV, report, terminal-log, recipe-debug, and plot output generation,
- and clean finalization without a pre-success traceback or post-success cleanup warning.

## What “stable v1” means

`stable/auto-rtg-v1` is a reproducible software and protocol baseline for the currently implemented
GP-guided target-distance optimizer. It is suitable as a rollback point and as the parent branch for new
features.

It does **not** mean that every scientific or operational enhancement is complete. The following remain
known, nonblocking limitations:

- the current optimizer uses target-distance exploitation rather than selectable acquisition modes,
- UV overlay plots still use a fixed `0–1` absorbance axis and can look blank for near-zero signals,
- low-amplitude spectra can produce mathematically valid but scientifically weak λmax calls,
- source/deck-volume hard-stop validation is still deferred,
- water-used tip contamination policy is still deferred,
- and larger real-chemistry reproducibility testing is still required.

Where an older historical section below describes a feature as compile-only, pending, or using an earlier
filename, the July 13 stable-checkpoint sections are authoritative for the stable branch.

---

# High-Level Status

The stable v1 Auto mode branch has reached a substantially more mature validation milestone than the original June 8 notes. The branch now supports:

- volume-safe Auto recipe generation,
- true-zero variable reagent handling,
- mixed discrete/continuous mask optimization,
- condition-level model-performance logging,
- condition-level stopping logic,
- lambda-max progress plotting,
- final Auto progress summary plotting,
- fixed 300–1000 nm lambda-display-window plotting with error bars clipped only at the display boundary,
- 2D GP prediction heatmaps,
- 2D GP uncertainty heatmaps,
- scientifically correct 2D GP reagent-axis orientation,
- cumulative GP training history across all completed optimizer batches,
- lifecycle-coordinated per-batch and final Auto plotting,
- separate seed-only and full design-space exploration plots,
- organized debug output folders,
- terminal-output capture to the run-specific Debug folder,
- notebook-ready Auto run report generation,
- source-aligned padded Markdown condition tables,
- read-only dimension-aware initial-training/design-space plotting,
- conditional report embedding of generated design-space plots,
- and a cleaner division between primary results and debug/audit artifacts.

The latest validated checkpoint confirmed the complete two-seed/two-iteration Auto lifecycle, cumulative GP updates, post-batch heatmap timing, corrected heatmap orientation, replicate QC, target-based stopping, final reporting, and restored seed/exploration design-space plots.

| Area | Current status |
|---|---|
| Normalized recipe generation | Implemented |
| Concentration-to-volume conversion | Implemented |
| Independent reagent bounds | Implemented |
| True-zero variable reagent support | Implemented |
| Variable reagent executable-volume handling | Implemented |
| Water top-off feasibility | Implemented |
| Fixed reagent parsing from original template | Implemented |
| 200 µL well-volume preservation | Validated |
| Multi-fixed-reagent sheets | Validated |
| Mixed discrete/continuous mask optimizer | Implemented |
| Controller final hard-stop | Preserved |
| Condition-level Auto model-performance log | Implemented and validated |
| Condition-level stopping rule | Implemented and validated |
| Lambda-max progress plots | Implemented and validated |
| Final lambda-max summary plot | Implemented and validated |
| Replicate-level lambda diagnostic plots | Implemented and validated |
| Replicate QC metadata and model-training flags | Implemented and validated |
| Optional error-bar display cap | Implemented and validated |
| 2D GP prediction heatmap | Implemented and validated |
| 2D GP uncertainty heatmap | Implemented and validated |
| Correct 2D GP axis orientation | Implemented and validated |
| Post-batch GP grid refresh timing | Implemented and validated |
| Cumulative optimizer/GP training history | Implemented and validated |
| Auto plot profiles (`standard`, `final_only`, `off`) | Implemented and validated |
| Seed-only design-space plots | Implemented and validated |
| Seed-plus-iterations exploration plots | Implemented and validated |
| Stable v1 rollback checkpoint | Documented for `stable/auto-rtg-v1` |
| Terminal output saved to Debug folder | Implemented and validated |
| Notebook-ready Auto run report | Implemented and validated |
| Padded Markdown compact condition table | Implemented and validated |
| Dimension-aware seed and full-exploration design-space plots | Implemented and validated |
| Conditional design-plot report embedding | Implemented and validated |
| Auto recipe-design exports moved to Debug subfolder | Implemented and validated |
| Optimizer duplicate max-iteration print | Removed / controller owns user-facing stop print |
| Water-used tip handling | Deferred |
| Source/deck volume hard-stop | Deferred |
| Spreadsheet-selectable acquisition modes | Deferred to `feature/acquisition-modes` |

Validated behavior includes:

- Auto recipes are generated in normalized model space and converted to physical transfer volumes.
- Variable reagents can be independently bounded by their own concentration/volume limits rather than forced into an old equal-split/simplex-like search region.
- True-zero behavior is supported for variable reagents when enabled in the Header.
- Variable reagent transfers are treated as physically executable only when they are exactly `0 µL` or at least `5 µL`.
- Water top-off is handled separately from true-zero reagent repair.
- Water top-off must be exactly `0 µL` or at least `5 µL`; `0 < water < 5 µL` is invalid.
- Fixed reagent volumes are parsed from the original input template rather than from mutated live recipe dataframes.
- Total well volume remains constrained to the intended total volume, currently `200 µL` in tested RTG workflows.
- More complex sheets containing multiple fixed reagents were handled successfully.
- The mixed discrete/continuous mask optimizer can choose which variable reagents are OFF or ON.
- OFF variable reagents are forced to exact zero.
- ON variable reagents are optimized continuously within executable transfer bounds.
- The controller remains the final hard-stop layer before protocol execution.
- Debug exports now include enough recipe-level information to verify concentration repair, transfer volumes, water top-off, and volume feasibility.
- Auto performance logging now records condition-level model predictions and condition-level measured outcomes.
- The lambda-progress plots show observed mean ± SEM and GP prediction ± SD across condition number.
- The 2D GP uncertainty plot shows the GP model's predictive standard deviation in nanometers, not replicate variability.
- Terminal output is mirrored to `Debug/terminal_output.txt` while preserving normal terminal printing.

> [!IMPORTANT]  
> The current implementation has passed software/protocol validation, water-only physical validation, debug-output validation, and at least one small real-reagent closed-loop validation. Before larger autonomous chemistry runs, the remaining operational hardening tasks are source/deck-volume validation, tip-contamination audit behavior, broader real-chemistry reproducibility testing, and eventual uncertainty-aware acquisition.

---

# Commit History and Development Summary

The Auto mode branch history shows a progression from low-level dataframe and transfer debugging into volume-aware recipe validation, true-zero behavior, continuous optimization, mixed mask optimization, model-performance logging, plotting, terminal-output capture, and debug-output organization.

---

## May 26, 2026 — Debug Export Foundation

**Relevant commits:**

- Add debug output for concentration-to-volume conversion
- Save concentration-to-volume debug CSV to Desktop
- Add debug exports for initial reaction and recipe dataframes

### Purpose

These commits established the initial debug-export foundation needed to inspect how input recipe concentrations were translated into physical transfer volumes. Auto mode depends on safely converting model-space recipes into robot-executable liquid handling commands, so early CSV visibility was essential.

The debug files made it possible to compare:

- initial reaction dataframe rows,
- recipe dataframe rows,
- concentration-to-volume conversion output,
- expected transfer volumes,
- generated robot-facing recipe instructions.

### Outcome

These exports became the basis for later diagnosing volume artifacts, zero-transfer behavior, recipe feasibility, and water top-off logic.

---

## May 27, 2026 — Transfer Normalization and Command Logging

**Relevant commits:**

- Save debug dataframes to Desktop folder
- Add transfer command debug logging
- Normalize transfer volumes before robot commands
- Retitled normalize function to be consistent with linguistic logic of rest of branch

### Purpose

This group improved visibility into the actual transfer commands being sent toward the robot-control layer and introduced safer normalization of transfer volumes prior to execution.

The practical reason for this work was to avoid robot commands being generated from raw dataframe artifacts or unclean floating-point values. It also made transfer command generation easier to inspect when a protocol did not behave as expected.

### Key behavior

- Transfer volumes were normalized before robot commands.
- Transfer-command debug information became available.
- Debug dataframes could be saved for inspection.
- Function names were cleaned up for consistency.

---

## May 29, 2026 — Experiment Data Update Debugging

**Relevant commits:**

- Add debug logging for experiment data updates
- Fix experiment data update dataframe construction
- small temp print statement adjustment
- printing experiment data DF
- removing print statement clutter

### Purpose

This group focused on the experiment-data update path. Auto mode needs to append new observed outcomes after each batch so the optimizer can train/update on the most recent results.

### Outcome

The branch moved closer to a complete closed-loop Auto cycle:

```text
1. generate recipes
2. execute or simulate recipes
3. collect scan data
4. update experiment_data
5. retrain/update model
6. suggest next recipe
```

---

## June 1, 2026 — Transfer Artifact Handling and Clearer Progress Output

**Relevant commits:**

- adding documentation to update experiment data
- Fix Auto experiment data logging
- Handle floating-point volume artifacts more safely
- small compatibility fix
- Improve float tolerance in transfer volume handling
- Handle NaN product volumes before transfer commands
- Add clearer Auto model progress output
- print statement terminal output adjustments
- adjusting prints again
- Clean up regex escape warnings
- add debug prints to test execute scan changes
- small debug change

### Purpose

This group improved robustness around transfer values, missing values, and terminal visibility.

### Important issues addressed

- Floating-point volume artifacts could create misleading tiny transfer values.
- NaN product volumes needed to be handled before transfer commands.
- Terminal output needed to clearly indicate model/protocol progress.
- Experiment-data logging needed to be consistent enough for debugging.

### Outcome

The Auto mode run became more inspectable from the terminal, and small numerical artifacts became less likely to propagate into robot transfer commands.

---

## June 2, 2026 — Capacity and Filename Prechecks

**Relevant commits:**

- Add Auto well capacity precheck
- Tag Auto scan output filenames with experiment name
- Use reaction sheet name in Auto scan filenames
- cleaning up precheck statements
- Add Auto pipette tip readiness prompts
- Add Auto pipette tip capacity precheck
- removing per-batch pipette prompt
- Additional tweaks to pipette tip estimation precheck
- small tweaks to pipette estimator

### Purpose

This group added pre-run safety and usability checks.

### Key behavior

- Auto mode can check whether the run has enough destination wells.
- Auto mode can estimate whether enough pipette tips are available.
- Scan output filenames include the experiment/reaction sheet name, making generated files easier to associate with a run.
- Some manual prompts were cleaned up or removed to make runs smoother.

### Outcome

The branch gained basic preflight safety around well capacity and tip capacity.

> [!NOTE]  
> These checks are useful but separate from later physical recipe-feasibility checks. Well capacity answers whether there are enough wells for planned samples. Tip capacity estimates whether the protocol has enough tips. Later work added checks for whether each recipe physically fits in its well volume.

---

## June 3, 2026 — Plotter, Maximin Seeding, and True-Zero Repair

**Relevant commits:**

- Update .gitignore
- Fixing the 2D plotter
- Adjusting plot limits
- Stop tracking .DS_Store
- Fix Auto GPR plotting model access
- Use maximin LHS for Auto initial design
- Apply true-zero repair to Auto recipes
- Small fix for true-zero repair
- Another patch for true zero repair
- Adjusting true zero repair functions

### Purpose

This group moved the optimizer toward better initial design behavior and introduced true-zero repair.

### Maximin initial design

The initial Auto seed design was moved toward a maximin Latin-hypercube-style approach to improve spread across the variable-reagent search space. The goal was to avoid poorly distributed initial experiments and improve model learning from early data.

### True-zero repair

The true-zero repair work addressed a major physical reality of the robot: variable reagents cannot be treated as continuously meaningful between `0` and `5 µL`. That region is chemically/model-wise misleading because the robot cannot execute tiny reagent volumes reliably.

| Variable reagent state | Physical meaning |
|---|---|
| OFF | exactly `0 µL` |
| ON | at least `5 µL` |
| `0 < volume < 5 µL` | invalid / not meaningful chemistry |

### Outcome

True-zero repair began preventing the optimizer/controller from interpreting non-executable tiny reagent volumes as valid chemistry. This became the foundation for the later mixed mask optimizer.

---

## June 4, 2026 — Continuous Optimizer and True-Zero-Aware Optimization

**Relevant commits:**

- Debugging csv for the LHS maximin implementation
- Update debug csv to include conc repair column
- Debugging the debugging csv export
- Read Auto replicate count from Header
- Fixing experiment_data csv
- Replace grid search with continuous optimizer
- Slight tweak of last push for code consistency
- Adjusting new optimizer to accept true zero bounds
- Allow controller to pass true zero optionally
- Make optimizer fallback more robust
- Improving controller handling of 0 volume transfers

### Purpose

This group replaced the old 2D brute-force grid search with a more dimension-general continuous optimizer and connected true-zero behavior more deeply into the optimization path.

### Major change: replacing brute-force grid search

The prior grid search was effectively tied to a 2D reaction space and used a dense grid approach. This was not scalable or appropriate for future 3D/multi-dimensional reagent spaces.

The new continuous optimizer searched normalized `0–1` reagent space and evaluated candidate recipes according to predicted target-distance behavior. For 2D experiments, the system still maintained the old prediction-grid output for plotting.

### True-zero-aware optimizer behavior

The optimizer was updated so candidates could be repaired according to true-zero rules before being scored and returned. This prevented the optimizer from searching the non-executable `0–5 µL` region as though it were meaningful.

### Replicate count

The Auto replicate count was moved into the Header using:

```text
num_duplicates
```

allowing repeated wells to be generated more flexibly from the input sheet.

### Zero-transfer handling

The controller was improved so `0`-volume transfer rows were skipped rather than generating robot commands for non-transfers.

### Outcome

By the end of this stage, Auto mode had:

- a more dimension-general optimizer,
- true-zero-aware candidate handling,
- Header-controlled duplicate counts,
- better debug CSVs,
- and improved handling of zero-volume transfers.

---

## June 5, 2026 — Volume-Aware Auto Recipe Checks

**Relevant commits:**

- Adding volume helpers for conc limit implementation
- Add volume-aware Auto recipe checks
- Making get fixed reagent volumes more robust
- Slight tweaks to volume helper
- Fix volume-feasible maximin seeding
- Fix fixed-volume parsing and water feasibility
- Update error code and documentation for volume overfill

### Purpose

This group was a major safety and correctness milestone. It added explicit physical volume feasibility logic for Auto-generated recipes.

### Key decisions implemented

#### 1. Independent variable reagent bounds

Variable reagents are no longer artificially constrained by an equal-split assumption. Each variable reagent can have an independent maximum based on the remaining available volume after fixed reagents are accounted for.

High/high combinations may physically overfill the well, so those combinations are rejected by feasibility checks rather than prevented by artificial equal-split bounds.

#### 2. Fixed reagent volume parsing from the original template

A bug was found where fixed reagent parsing could accidentally inspect mutated live dataframes after generated protocol rows had been added. This caused reagents such as Water, silver nitrate, and potassium bromide to be misclassified or confused as fixed reagents after batch 0.

The fix was to parse fixed reagent volumes from the original input template and stored fixed reagent list rather than the live generated `rxn_df`.

#### 3. Water top-off feasibility

Water is not treated like a true-zero reagent. Water is the top-off needed to keep the final well volume at the intended total.

| Water top-off | Status | Reason |
|---:|---|---|
| `0 µL` | Valid | no water needed |
| `>= 5 µL` | Valid | executable transfer |
| `0 < water < 5 µL` | Invalid | required but not executable |
| `< 0 µL` | Invalid | overflow |

This rule is essential because skipping a required `1–4 µL` water top-off would underfill the well and change the actual concentrations.

#### 4. Controller hard-stop

The controller became the final authority for physical feasibility. Even if the optimizer suggests something bad, the controller checks the recipe before execution and hard-stops invalid volume combinations.

#### 5. Volume-aware initial seeding

The initial maximin seed generator was repaired after an early failure mode where a full Latin hypercube design was rejected if any point overfilled.

The improved approach:

```text
1. build a feasible candidate pool
2. reject physically invalid candidates
3. greedily select a maximin subset from feasible candidates
```

### Outcome

The Auto branch could now generate seed recipes and optimizer-suggested recipes that:

- fit within the total well volume,
- preserve fixed reagent volumes,
- top off with executable water volumes,
- skip true-zero variable reagents correctly,
- reject overflow or invalid water-top-off recipes.

---

## June 8, 2026 — Mixed Mask Optimizer Implementation

**Relevant commits:**

- Add mixed mask optimizer scaffolding
- Logic adjustments for last push
- Add Auto mode validation notes

### Purpose

This group added the first mixed discrete/continuous optimizer implementation and captured the branch state in validation notes.

### Core idea

The optimizer now uses binary reagent masks to separate reagent presence/absence from continuous concentration optimization.

| Mask value | Meaning | Optimizer behavior |
|---:|---|---|
| `0` | reagent OFF | forced to exact zero |
| `1` | reagent ON | optimized continuously |

ON reagents have lower bounds corresponding to executable transfer volume, currently `5 µL`-equivalent. OFF reagents are not included in the active continuous search.

The mask optimizer therefore avoids treating the forbidden `0–5 µL` region as a continuous chemical response region.

### `allow_true_zero` behavior

#### When `allow_true_zero = TRUE`

The optimizer considers all non-empty ON/OFF masks.

For a 2D variable-reagent system:

```text
[1, 0]
[0, 1]
[1, 1]
```

The all-off mask is excluded by default because the workflow already uses blank/background subtraction.

#### When `allow_true_zero = FALSE`

The optimizer uses only the all-ON mask.

For a 2D variable-reagent system:

```text
[1, 1]
```

### Implemented helpers

- `_generate_reagent_masks()`
- `_get_active_mask_indices()`
- `_expand_masked_candidate_to_full_recipe()`
- `_get_masked_bounds()`
- `_masked_target_distance_objective()`
- `_get_reagent_masks_for_current_settings()`
- `_generate_feasible_masked_starting_points()`
- `_optimize_single_mask()`
- `_optimize_target_distance_with_masks()`

### Controller integration

- `OptimizationModel` now accepts `allow_true_zero`.
- `launch_auto()` passes `allow_true_zero` from `auto.robo_params`.
- `getNextReaction()` now calls `_optimize_target_distance_with_masks()`.
- `getNextReaction()` still returns `[best_x]`, preserving the controller-facing return format.
- The optimizer stores the selected mask and prediction values for downstream logging.

### Outcome

The mixed mask optimizer now behaves consistently with the intended true-zero chemistry logic and with the controller’s physical-volume safety layer.

---

## June 9, 2026 — Auto Model-Performance Logging and Lambda Progress Plot Foundation

**Relevant commits:**

- Add Auto mode model-performance logging
- Adjusting std math logic
- Add Auto progress plots and true-zero repair warning
- Pushing the previous push but for real
- Polish Auto lambda-progress plots
- Adjusting Auto lambda-progress plots
- Removing unused code
- Adjusting lambda max progress plots
- Remove plotting offsets

### Purpose

This group turned Auto mode from a protocol generator with debug CSVs into a more inspectable autonomous model loop. The key addition was condition-level model-performance logging and a first version of lambda-max progress plotting.

### Condition-level performance logging

The branch gained `auto_model_performance_log.csv`, a condition-level log separate from physical-well `experiment_data.csv`.

The distinction is important:

| File | Level | Purpose |
|---|---|---|
| `experiment_data.csv` | physical well / replicate | raw executed well-level data |
| `auto_model_performance_log.csv` | unique condition | model-vs-outcome performance tracking |

The performance log records one row per unique condition, including seed conditions and optimizer-selected conditions. Duplicate wells are summarized before being logged at the condition level.

### Prediction logging

For optimizer-selected rows, the branch logs:

- GP predicted lambda max mean in nm,
- GP predicted lambda max standard deviation in nm,
- actual measured mean lambda max,
- actual measured sample SD,
- actual measured SEM,
- target error,
- prediction error,
- closest-to-target-so-far information,
- recipe feasibility fields.

A key correction was made to the GP standard deviation conversion. The GP returns a predictive standard deviation in normalized model space, so the conversion to nanometers is:

```python
predicted_lambda_std_nm = normalized_std * 600.0
```

It should not be square-rooted again.

### Lambda progress plots

The first Auto lambda-progress plots were added. These plots show condition number on the x-axis and lambda max on the y-axis, with:

- observed condition mean ± SEM,
- GP prediction ± GP SD,
- target lambda line,
- batch-to-batch progress across Auto conditions.

### Outcome

By the end of this stage, Auto mode could produce a condition-level record of how well the GP model’s predictions matched observed results, and could visualize progress toward the target over time.

---

## June 10, 2026 — Condition-Level Stop Rule, Final Summary Plot, and Plot Readability

**Relevant commits:**

- Add final Auto λmax progress summary plot
- Fix Auto stopping rule to require validated duplicate-level target hit
- Improve Auto λmax progress plot readability with robust y-axis scaling
- Adjusting plot visuals

### Purpose

This group improved both scientific correctness and plot readability.

### Condition-level stopping rule

The stopping rule was moved away from raw physical-replicate logic and into condition-level duplicate summary logic.

The reason was that a single physical replicate can accidentally hit the target even when the duplicate condition is not reliable. In duplicate-based Auto mode, stopping should not be triggered by one lucky or noisy well.

The controller now checks condition-level summary metrics before accepting a target hit, including:

- mean target error,
- duplicate/replicate variability,
- target tolerance,
- replicate SD tolerance.

The optimizer’s internal `update_quit()` still tracks max-iteration state, but target-based stopping is intentionally controlled by the controller using summarized condition-level data.

### Final lambda progress plot

The controller now produces a final summary plot:

```text
lambda_progress_final.png
```

This is exported alongside the batch-wise lambda-progress plots.

### Robust y-axis scaling

The lambda-progress plot moved toward robust y-axis scaling so outlier means or huge uncertainty values would not make the whole plot unreadable.

### Outcome

The Auto mode loop became less likely to terminate on a false-positive noisy replicate, and the final run output became more reviewable.

---

## June 11, 2026 — Error-Bar Display Capping, 2D GP Uncertainty Heatmaps, Plot Polishing, and Debug Logging

**Relevant commits:**

- Adding optional error bar visual capping
- Adjusting clip functionality
- Adjusting wording for scientific clarity
- Warning adjustments
- Implemented 2D GP uncertainty heatmap support for Auto mode.
- Adjusting plot spacing
- Restoring cap annotations
- Tidying up graph axes titles
- Adjust plot margins
- Adjusting plot margin again
- Finalizing lambda plot
- Organize Auto debug outputs and save terminal logs
- Improving auto terminal saving
- Polish Auto debug logging and output organization

### Purpose

This was a large polish and output-validation stage. It focused on making Auto mode outputs scientifically interpretable, visually readable, and easier to debug after a run.

### Optional lambda-progress error-bar display cap

The lambda progress plot gained optional display capping for very large error bars.

This feature is visual only. Raw SEM and GP SD values remain in the CSV logs. The display cap prevents one extremely large SEM or GP predictive SD from dominating the plot and making all other points unreadable.

The terminology was intentionally changed from “clipped” to “display-capped” for scientific clarity.

| Term | Meaning |
|---|---|
| raw SEM / raw GP SD | preserved in CSV/log values |
| display-capped error bar | visually shortened for readability only |

The plot annotation is shown only when a cap is actually applied. The preferred annotation content was restored as:

```text
Display cap: 75 nm | GP SD display-capped at conditions ... | SEM display-capped at conditions ...
```

### Plot axis and spacing polish

The lambda-progress plot was refined through several iterations to reduce whitespace while avoiding overlap between the x-axis label and the display-cap annotation.

The validated settings reached in this stage were:

```python
ax.set_xlabel('Reaction condition number', labelpad=2)
```

and, when the display-cap annotation is present:

```python
fig.text(
    0.5,
    0.018,
    display_cap_note,
    ha='center',
    va='center',
    fontsize=7.3,
    color='0.35'
)

bottom_margin = 0.20
```

A later plot-margin adjustment was explored to provide slightly more spacing between the x-axis title and the annotation. The final margin should be treated as a visual parameter rather than a scientific/logical change.

### 2D GP uncertainty heatmaps

The 2D GPR plotting path was expanded from only predicted lambda max to both:

```text
gpr_predictions_batch_X.png
gpr_uncertainty_batch_X.png
```

The prediction heatmap shows:

```text
GP predicted lambda max in nm
```

The uncertainty heatmap shows:

```text
GP predictive standard deviation of lambda max in nm
```

The uncertainty plot is model uncertainty, not replicate variability.

In code, this comes from the GP prediction call:

```python
normalized_predictions, normalized_prediction_stds = self.gp_model.predict(grid_points)
```

and conversion back to nanometers:

```python
prediction_uncertainty_nm = normalized_prediction_std * 600.0
```

Therefore, an uncertainty heatmap colorbar value of `400` means:

```text
GP predictive SD ≈ 400 nm
```

It does not mean the predicted lambda max is 400 nm. It means the model is extremely uncertain there. Large uncertainty values are especially expected early in sparse runs.

### 2D-only behavior

The 2D heatmaps are intentionally only generated when exactly two variable reagents are active in the plotting context. For non-2D cases, the plotter skips cleanly rather than trying to visualize higher-dimensional surfaces incorrectly.

### Terminal-output capture

Auto mode now mirrors terminal output to:

```text
Debug/terminal_output.txt
```

while preserving normal terminal printing.

The implementation uses:

- `TeeTerminalOutput` to write each stdout/stderr message to both the original stream and a log file,
- `_start_terminal_output_capture()` to start capture once after output folders exist,
- `_stop_terminal_output_capture()` to restore stdout/stderr and close the file safely,
- `terminal_output_capture_guard()` to finalize capture after `_run()` succeeds or fails,
- and a `launch_auto()` outer cleanup guard to close capture if the run exits before `_run()` begins.

The terminal capture is process-local. It wraps `sys.stdout` and `sys.stderr` only inside the running Python process. It does not alter the macOS Terminal app, other tabs, shell environment, PATH, or other processes.

### Debug-output organization

Auto recipe-design CSVs were moved out of `pr_data` and into:

```text
Debug/auto_recipe_design/
```

This separates debug/audit artifacts from primary plate-reader/model outputs.

The intended output layout became:

```text
DEBUGRTG_007/
  Plots/
    lambda_progress_after_batch_*.png
    lambda_progress_final.png
    gpr_predictions_batch_*.png
    gpr_uncertainty_batch_*.png

  pr_data/
    experiment_data.csv
    auto_model_performance_log.csv
    *_auto_scan-*.csv
    *full_df.csv

  Debug/
    terminal_output.txt
    auto_recipe_design/
      auto_recipe_design_batch_*.csv

  Eve_Files/
    protocol_record.txt
    wellmap.tsv
    well_history.tsv
    translated_wellmap.tsv
```

### Validation performed

The terminal-output/debug-saves run validated that:

- `Debug/terminal_output.txt` was created,
- terminal output was captured from capture start through shutdown,
- terminal output capture closed cleanly,
- `auto_recipe_design_*.csv` files were written to `Debug/auto_recipe_design/`,
- recipe-design files were no longer loose in `pr_data`,
- lambda-progress plots were generated,
- final lambda-progress plot was generated,
- 2D GP prediction heatmaps were generated,
- 2D GP uncertainty heatmaps were generated,
- `auto_model_performance_log.csv` contained condition-level rows,
- and the run completed successfully.

### Outcome

By the end of June 11, Auto mode had much cleaner output artifacts and much better post-run debuggability.

---

## June 12, 2026 — Plot Margin Fix and Optimizer Internal Quit Logic Cleanup

**Relevant commits:**

- Plot margin fix
- Adjusting optimizer internal quit logic

### Purpose

This stage cleaned up the remaining visual and terminal-output polish issues noticed during debug-output validation.

### Plot margin fix

The lambda-progress annotation spacing was revisited after real debug images showed the display-cap annotation and x-axis label were close. The current working interpretation is that the visual margin is a plot-polish parameter and should be tuned by inspecting real generated output.

The validated settings at one point were:

```python
labelpad=2
annotation y=0.018
fontsize=7.3
bottom_margin=0.20
```

A later margin adjustment can increase bottom spacing slightly if needed, without affecting the data, model, or optimization logic.

### Optimizer internal quit logic

During terminal-log validation, the max-iteration exit message appeared twice:

```text
Exit due to max_iters
<<controller>> Exit due to max_iters
```

The source was two print locations:

1. `OptimizationModel.update_quit()` printed:

```python
print("Exit due to max_iters")
```

2. The controller printed:

```python
print("<<controller>> Exit due to max_iters")
```

The cleaner design is for the optimizer to silently maintain its internal `quit` flag and for the controller to own user-facing stop messages. This is also consistent with the current architecture where condition-level stopping and duplicate-aware validation are controller responsibilities.

The optimizer `update_quit()` should therefore set:

```python
self.quit = True
```

when `curr_iter >= max_iters`, but should not print the user-facing max-iteration message.

### Outcome

Terminal output becomes less redundant, and stop-message ownership is cleaner:

| Layer | Responsibility |
|---|---|
| optimizer | maintain internal `quit` state |
| controller | report user-facing stop reason |

---

## June 13–15, 2026 — Real-Reagent Baseline, Replicate QC, Model-Training Metadata, and Replicate Diagnostic Plots

**Relevant development work:**

- Validated RTG_008 as the first real-reagent Auto mode closed-loop baseline.
- Added condition-level replicate QC fields to `auto_model_performance_log.csv`.
- Added raw and QC-cleaned lambda summary columns.
- Added model-training decision metadata so flagged or QC-excluded conditions remain auditable.
- Integrated QC-filtered replicate values into GP model training while preserving raw well-level values.
- Added companion replicate-level lambda diagnostic plots.
- Added spreadsheet-triggered UV-vis overlay support alongside 2D GPR plots.
- Iteratively refined replicate diagnostic plot layout through `controller(141).py` to `controller(147).py`.

### RTG_008 real-reagent validation baseline

RTG_008 should be treated as a successful small real-reagent validation of the Auto mode pipeline.

Observed behavior:

- Auto mode generated initial seed recipes.
- Real reagents were transferred.
- Real spectra were collected.
- Lambda max values were extracted.
- `experiment_data.csv` was updated.
- The optimizer selected a subsequent recipe.
- True-zero / mask logic worked.
- Volume accounting worked.
- Water top-off worked.
- Total well volume remained `200 µL`.
- The run reached the normal success message:

```text
Success!!!
```

A post-success Eve/serial teardown error occurred after the success message. This is interpreted as a shutdown/communication teardown issue, not an optimizer, recipe, volume, scan, or model-update failure.

Important RTG_008 result:

| Metric | Value |
|---|---:|
| Target lambda max | `650 nm` |
| Optimizer-selected replicate 1 | `689 nm` |
| Optimizer-selected replicate 2 | `648 nm` |
| Duplicate mean | `668.5 nm` |
| Mean error from target | `18.5 nm` |
| Closest individual replicate | `648 nm` |

Interpretation:

- The real-reagent loop worked end-to-end.
- One duplicate landed extremely close to the 650 nm target.
- The condition-level mean was still outside a strict 10 nm target window, supporting the later duplicate/replicate-aware stopping-rule design.

### RTG_008 volume validation

The fixed reagent total in the real validation was `90 µL`:

| Fixed reagent | Volume |
|---|---:|
| trisodium_citrate | `20 µL` |
| hydrogen_peroxide | `50 µL` |
| sodium_borohydride | `20 µL` |
| **Total fixed volume** | **`90 µL`** |

Example optimizer-selected batch recipe:

| Volume component | Volume |
|---|---:|
| Fixed volume | `90.000000 µL` |
| Variable volume | `88.891374 µL` |
| Water | `21.108626 µL` |
| **Total** | **`200.000000 µL`** |
| Volume feasible | True |
| Water transfer executable | True |

This confirmed that the water top-off rule and 200 µL final-volume invariant held during real-reagent execution.

### Replicate QC policy

Replicate QC was added to distinguish raw well-level observations from QC-cleaned condition summaries.

Important functions added or refined:

- `_get_auto_replicate_outlier_threshold_nm()`
- `_run_lambda_replicate_qc(lambda_values)`
- `_get_auto_model_training_decision_from_replicate_qc(replicate_qc)`
- `_build_auto_qc_model_training_data(unique_recipes, lambda_max_values)`

Default replicate outlier threshold:

```text
50 nm
```

Triplicate behavior:

1. Find the closest pair of valid replicate lambda values.
2. Treat that pair as agreement only if the closest-pair distance is `<= replicate_outlier_threshold_nm`.
3. Exclude the third value only if it is more than the threshold away from **both** members of the closest pair. A value within the threshold of either agreeing member is retained.
4. If no tight pair exists, flag the condition as `flagged_not_excluded` and preserve all valid replicates.

Examples:

| Replicates | QC result | Training behavior |
|---|---|---|
| `650, 653, 980` | `excluded_replicate` | train on `650, 653` |
| `650, 720, 790` | `flagged_not_excluded` | train on all valid replicates, but tag condition |
| `650, 660, 670` | `passed` | train on all valid replicates |
| `600, 640, 690` | `passed` | `690` is within 50 nm of the nearer closest-pair member (`640`), so it is retained |
| `650, 650, 900, 900` | `flagged_not_excluded` | train on all valid replicates, no automatic exclusion |

The guiding design choice was conservative data preservation. A suspicious replicate is excluded only when there is a clear internally consistent pair and one outlier. Ambiguous spread is flagged but not discarded.

### Model-training metadata

The performance log now separates replicate QC status from model-training decisions.

Model-training policy:

| QC status | Model-training behavior |
|---|---|
| `passed` | use all valid replicates |
| `excluded_replicate` | use QC-included replicates only |
| `flagged_not_excluded` | still use all valid replicates, tagged as `used_flagged_condition` |
| no valid usable values | skip condition / fail cleanly if no training data remain |

Important model-training metadata columns:

- `use_for_model_training`
- `model_training_status`
- `n_replicates_used_for_model_training`
- `model_training_reason`

This allows the GP model to learn from as much data as possible while keeping questionable or QC-altered conditions auditable.

### Expanded `auto_model_performance_log.csv`

The performance log now includes raw replicate values, QC-cleaned values, replicate inclusion flags, QC status, and model-training metadata.

Important added columns include:

- `actual_lambda_values_raw_nm`
- `actual_lambda_mean_raw_nm`
- `actual_lambda_sd_raw_nm`
- `actual_lambda_sem_raw_nm`
- `actual_lambda_values_qc_nm`
- `actual_lambda_mean_qc_nm`
- `actual_lambda_sd_qc_nm`
- `actual_lambda_sem_qc_nm`
- `actual_lambda_rep_1_nm`
- `actual_lambda_rep_2_nm`
- `actual_lambda_rep_3_nm`
- `actual_lambda_rep_1_included_in_qc`
- `actual_lambda_rep_2_included_in_qc`
- `actual_lambda_rep_3_included_in_qc`
- `n_replicates_total`
- `n_replicates_valid`
- `n_replicates_used`
- `n_replicates_excluded`
- `excluded_replicate_indices`
- `excluded_lambda_values_nm`
- `replicate_qc_status`
- `replicate_qc_reason`
- `replicate_outlier_threshold_nm`
- `use_for_model_training`
- `model_training_status`
- `model_training_reason`

Backward-compatible columns remain:

- `actual_lambda_mean_nm`
- `actual_lambda_sd_nm`
- `actual_lambda_sem_nm`
- `target_error_nm`
- `prediction_error_nm`

These backward-compatible fields now represent QC-cleaned condition summaries.

### Replicate diagnostic plots

A new companion plotting function was added:

```text
_plot_lambda_replicate_progress_after_batch()
```

Generated outputs:

```text
lambda_replicates_after_batch_X.png
lambda_replicates_final.png
```

These plots are companion diagnostic plots and do not replace the main condition-level lambda-progress plots.

The replicate plots show:

- QC-included replicate lambda values as blue open circles.
- QC-excluded replicate lambda values as red x markers.
- GP prediction ± GP SD as orange square/errorbar.
- Target lambda max as a dashed gray horizontal line.
- Bottom annotation notes for display-capped GP SD, QC exclusions, and flagged-not-excluded conditions.

Important display decisions:

- Raw replicate values are not display-capped.
- GP SD error bars are display-capped for readability.
- Replicates are plotted at the exact same x-position for the same reaction condition.
- No horizontal jitter is used because the user preferred exact condition alignment.
- Identical replicate values therefore overplot exactly and may visually look like fewer points.

Possible future refinement:

- Add multiplicity annotations such as `×2` or `×3` for exactly overlapping replicate markers.
- Do not add jitter unless the user explicitly requests it.

### Replicate diagnostic plot layout status

The replicate diagnostic plot underwent several layout refinements to fit the title, legend/key, plot body, x-axis title, and bottom annotations without overlap.

Latest validated file in the prior chat:

```text
controller(147).py
```

Validated settings in `controller(147).py`:

```python
bbox_to_anchor=(0.5, 1.015)
top=0.86
bottom_margin = 0.18   # when annotation note is present
bottom_margin = 0.11   # when no annotation note is present
```

A fake-data plot was generated from the verbatim uploaded function and looked substantially improved.

Latest requested small adjustment, not yet validated in a new uploaded file at the time of this note:

```python
ax.set_xlabel('Reaction condition number', labelpad=5)
```

and:

```python
bottom_margin = 0.195  # when annotation note is present
bottom_margin = 0.12   # when no annotation note is present
```

Keep unchanged:

```python
bbox_to_anchor=(0.5, 1.015)
top=0.86
```

This adjustment is only intended to add slight breathing room between:

- x-axis ticks/axis and the x-axis title,
- and the x-axis title and the bottom annotations.

It should not alter optimization, QC, model training, or scientific data values.

### Spreadsheet-triggered plots

The spreadsheet protocol now supports both GP model plots and UV-vis overlay plots.

Recommended plot rows:

```text
operation = plot
scan filename = auto_scan
plot filename = auto_plot
plot protocol = 2d_gpr
Template = 1
```

and:

```text
operation = plot
scan filename = auto_scan
plot filename = auto_uv_overlay
plot protocol = OVERLAY
Template = 1
```

The `2d_gpr` plot generates:

- `gpr_predictions_batch_X.png`
- `gpr_uncertainty_batch_X.png`

The `OVERLAY` plot generates raw UV-vis overlay plots and includes all wells, including QC-excluded wells, for auditability.

### Key debug-output observations from later runs

A later replicate/debug output confirmed that QC and model-training metadata behaved as intended.

Example condition outcomes:

| Condition | Replicates | QC status | Model-training behavior |
|---:|---|---|---|
| 0 | `689, 683, 683` | `passed` | use all |
| 1 | `689, 689, 689` | `passed` | use all |
| 2 | `684, 824, 630` | `flagged_not_excluded` | use all, tagged |
| 3 | `824, 683, 824` | `excluded_replicate` | use `824, 824`; exclude `683` |

Another debug output showed that apparent missing replicate points were actually overplotted identical values because replicate x-offsets are intentionally zero.

Example:

| Condition | Values | Visual result |
|---:|---|---|
| 0 | `689, 824, 824` | red x at 689; two blue circles exactly overlap at 824 |
| 1 | `824, 824, 630` | two blue circles exactly overlap at 824; red x at 630 |
| 3 | `824, 824, 824` | three blue circles exactly overlap at 824 |

This is expected with no jitter.


---

## June 16, 2026 — Notebook-Ready Report Tables and Read-Only Design-Space Visualization

> [!NOTE]  
> Stable v1 supersedes the early `initial_training_design_*` output names described historically in this section. The validated stable filenames use separate `initial_maximin_seed_design_*` and `auto_design_space_exploration_*` families.

### Purpose

This update improved the Auto mode reporting layer without changing optimizer behavior, recipe generation, QC handling, model training, robot execution, spreadsheet-triggered plot rows, or the existing 2D GPR prediction/uncertainty heatmaps.

The objective was to make each completed Auto run more self-documenting and notebook-ready by:

- cleaning up the compact condition table in `auto_run_report.md`,
- preserving raw Markdown readability for Git diffs and notebook review,
- adding read-only design-space visualizations of initial seed and optimizer-selected conditions,
- wiring design-space plot generation defensively into the final run export path,
- and conditionally embedding generated design-space plots in the Markdown report.

### Report table formatting update

The Auto report now uses reusable Markdown table-formatting helpers rather than manually concatenated pipe-table strings.

New report-helper behavior includes:

- escaping pipe characters and line breaks inside table cells,
- replacing missing compact-table values with `—`,
- formatting scalar numeric values more compactly,
- formatting replicate lists as clean comma-separated values rather than code-like list strings,
- and generating padded Markdown source tables so raw `.md` output aligns cleanly in text editors and Git diffs.

This fixes the issue where the rendered Markdown table was valid but the raw inline table grid appeared visually misaligned in source view.

### Compact condition table behavior

The compact condition table remains condition-level and includes:

- condition number,
- batch number,
- condition type,
- predicted λmax,
- GP SD,
- raw λmax replicate values,
- QC-used λmax replicate values,
- mean λmax,
- target error,
- and replicate QC status.

The update is formatting-only. It does not change the condition-level data, raw well-level data, QC-cleaned values, excluded replicate preservation, prediction values, or target-error calculations.

### Design-space plotting subsystem

A read-only, dimension-aware plotting subsystem was added for initial-training/design-space visualization.

The subsystem reads from a deep copy of:

```python
self.auto_model_performance_rows
```

and detects variable reagent concentration columns based on the existing convention:

```text
<reagent_name>_concentration
```

Visible axis labels follow the same convention already used by the existing 2D GPR heatmaps:

```text
<reagent_name> (mM)
```

This keeps the new 2D design-space plots visually consistent with the already implemented 2D GPR prediction and uncertainty plots.

### Automatic design-space plot behavior

The dispatcher `_plot_initial_training_designs_after_run()` generates plots based on the number of detected variable reagent concentration columns.

| Variable reagent count | Automatically generated design-space plots |
|---:|---|
| 0 | no plot; warning only |
| 1 | `initial_training_design_1d.png` |
| 2 | `initial_training_design_2d.png` |
| 3 | `initial_training_design_pairwise.png` and `initial_training_design_3d.png` |
| 4–6 | `initial_training_design_pairwise.png` and `initial_training_design_parallel_coordinates.png` |
| 7+ | `initial_training_design_pairwise_compact.png`, `initial_training_design_parallel_coordinates.png`, and `initial_training_design_pca.png` |

For exactly three variable reagents, the 3D scatter plot is intentionally generated every time, not treated as optional.

### Defensive plotting behavior

Design-space plotting is deliberately non-critical. The final `_run()` path now calls the dispatcher after final lambda plots and before report generation:

```text
_export_auto_model_performance_log()
_plot_lambda_progress_after_batch(... final ...)
_plot_lambda_replicate_progress_after_batch(... final ...)
_plot_initial_training_designs_after_run()
_write_auto_run_report()
```

The design-space plotting call is wrapped in `try/except`, and each individual plot type is also guarded inside the dispatcher.

Expected failure behavior:

- a plotting failure prints a controller warning,
- Auto mode continues,
- robot shutdown is not blocked,
- CSV export is not blocked,
- final lambda plots are not blocked,
- and report generation is not blocked.

### Report embedding behavior

The report now conditionally embeds generated design-space plots. The helper `_auto_report_plot_markdown_if_exists()` checks whether a plot exists before adding Markdown image references.

The report can now include:

- 1D reagent-space design plots,
- 2D reagent-space design plots,
- pairwise design-space projections,
- mandatory 3D design-space scatter plots for three-variable runs,
- parallel-coordinate design summaries,
- compact pairwise high-dimensional summaries,
- and PCA design-space summaries.

Only plots that actually exist are embedded in the report. The `Generated Files` section lists all possible design-space plot outputs as present or not generated.

### Spreadsheet input-template decision

No change was made to the spreadsheet-triggered plotting rows.

The current recommended plot rows remain:

```text
plot | auto_scan | auto_plot       | 2d_gpr
plot | auto_scan | auto_uv_overlay | OVERLAY
```

The new design-space plots are intentionally generated from the controller after the Auto run is complete, rather than from the spreadsheet input template. This prevents the new reporting plots from interfering with existing scan-driven plot behavior.

This preserves the existing roles:

| Plot family | Trigger/source | Purpose |
|---|---|---|
| `2d_gpr` | spreadsheet plot row | GP prediction and uncertainty heatmaps |
| `OVERLAY` | spreadsheet plot row | UV-vis scan overlays |
| `initial_training_design_*` | final controller export path | executable design-space visualization |

### Validation checkpoint

`controller(162).py` was syntax/compile validated after these changes.

Confirmed implementation state:

- report table helpers present once,
- old `_markdown_safe` and `_condition_table_value` references removed,
- read-only design-space plot methods present once,
- design-space dispatcher present once,
- design-space plotting wired into `_run()` with defensive `try/except`,
- design-space plots generated before report generation,
- optional report plot-embedding helper present,
- `auto_run_report.md` conditionally embeds generated design-space plots,
- `Generated Files` records design-space plot presence/absence,
- existing spreadsheet-driven `2d_gpr` and `OVERLAY` behavior preserved,
- no changes made to optimizer, QC, model training, recipe generation, robot execution, or loop data.

### Remaining validation task

The next validation task is to run or simulate against a completed Auto output folder such as `DEBUGRTG_007` and confirm:

- expected design-space PNG files are created for the detected dimensionality,
- generated plots use correct reagent labels and units,
- report image links render correctly,
- padded Markdown condition table aligns in raw source view,
- `Generated Files` correctly marks design plots as present or not generated,
- and design-space plotting remains warning-only if a plot fails.

---


## July 9–13, 2026 — Plot Lifecycle, Cumulative GP Repair, Heatmap Orientation, and Stable V1 Validation

### Purpose

This stage converted several Auto plotting and optimizer behaviors from loosely coupled features into a
validated lifecycle and corrected two scientifically important GP issues.

### General Auto plotting profiles

The optional Header setting:

```text
auto_plot_profile
```

supports:

| Value | Behavior |
|---|---|
| `standard` | generate applicable per-batch plots and final outputs |
| `final_only` | suppress per-batch Auto diagnostics and generate final plots/report |
| `off` | suppress automatic Auto diagnostics and summary plots |

Older spreadsheets default to `standard`.

The controller now coordinates automatic plotting by lifecycle stage:

```text
after_measurement
after_model_update
final
```

Scan-derived UV overlays remain spreadsheet-triggered, while GP and Auto diagnostic plots are generated
at the scientifically appropriate model lifecycle stage.

### Cumulative GP-history defect and correction

A major optimizer defect was identified in the model-update path. The GP model received cumulative arrays,
but the GPyOpt optimizer object's `X` and `Y` arrays were not synchronized after a successful update.

Before correction, a longer run could evolve as:

```text
seed
seed + batch 1
seed + batch 2
seed + batch 3
```

instead of preserving:

```text
seed
seed + batch 1
seed + batch 1 + batch 2
seed + batch 1 + batch 2 + batch 3
```

The corrected `update_experiment_data()` now updates the GP first and then synchronizes:

```python
self.optimizer.X
self.optimizer.Y
```

with complete cumulative copies. The update remains atomic: if GP updating fails, optimizer history,
iteration count, and stop state are left unchanged.

This was not merely a visualization fix. In runs with three or more optimizer iterations, the old behavior
could have caused later reaction selection to forget older optimizer-generated experiments.

### 2D GP heatmap-axis correction

The previous prediction-grid code used ordinary `meshgrid`/C-order flattening and then transposed the
reshaped prediction array. Under that coordinate ordering, the transpose swapped the relationship between
the reagent coordinates and the displayed matrix cells.

Stable v1 now explicitly uses:

```text
columns = first variable reagent = x-axis
rows    = second variable reagent = y-axis
```

with no final transpose.

The correction was validated with an intentionally asymmetric synthetic surface and confirmed against the
real debug plots. The GP prediction and uncertainty maps now share the same correct orientation.

### Post-update heatmap timing

The stale prediction-grid refresh inside `getNextReaction()` was removed. The controller now refreshes the
full GP prediction and uncertainty grids only after the completed batch has been incorporated into the
fitted model.

Therefore:

```text
gpr_predictions_batch_0.png
```

represents the seed-fitted model, and:

```text
gpr_predictions_batch_N.png
```

represents the cumulative model that actually includes Batch N.

### July 13 DEBUGRTG_009 validation configuration

| Setting | Value |
|---|---:|
| Initial seed conditions | `2` |
| Maximum optimizer iterations | `2` |
| Replicates per condition | `3` |
| True-zero mixed masks | enabled |
| Auto plot profile | `standard` |
| Target λmax | `625 nm` |

Observed lifecycle:

```text
2 seed conditions
+ 2 optimizer-selected conditions
= 4 unique conditions
= 12 physical replicate wells
```

The run stopped after Batch 2 because the controller accepted a validated condition-level target hit:

```text
QC-cleaned mean λmax = 630 nm
target error         = 5 nm
replicate SD         = 0 nm
```

One `683 nm` replicate was excluded from that condition under the configured `50 nm` outlier threshold;
the two included values were `630, 630 nm`.

### Cumulative model-update evidence

The optimizer terminal output recorded:

```text
after Batch 1: 7 cumulative observations, 3 new
after Batch 2: 9 cumulative observations, 2 new
```

The second update retained the earlier optimizer batch and added only the two QC-included observations from
the final condition.

### Restored seed and exploration plots

The first DEBUGRTG_009 archive exposed a final plotting defect:

```text
The truth value of an array with more than one element is ambiguous.
```

`self.variable_reagents` was a NumPy array, and the executable-bounds helper attempted to use it in a Python
truth-value expression.

The stable controller normalizes that collection explicitly. The post-fix validation generated:

```text
initial_maximin_seed_design_2d.png
auto_design_space_exploration_2d.png
```

Both use identical executable concentration bounds, identical 3% display padding, a physically square
plotting panel, and the centralized Auto font sizes. The seed-only figure therefore does not autoscale
tightly around the seed points and remains directly comparable with the full exploration figure.

### Stable v1 output set

For a two-variable run using `auto_plot_profile = standard`, the validated output family includes:

```text
Plots/
  auto_uv_overlay-0.png
  auto_uv_overlay-1.png
  auto_uv_overlay-2.png
  gpr_predictions_batch_0.png
  gpr_predictions_batch_1.png
  gpr_predictions_batch_2.png
  gpr_uncertainty_batch_0.png
  gpr_uncertainty_batch_1.png
  gpr_uncertainty_batch_2.png
  lambda_progress_after_batch_0.png
  lambda_progress_after_batch_1.png
  lambda_progress_after_batch_2.png
  lambda_progress_final.png
  lambda_replicates_after_batch_0.png
  lambda_replicates_after_batch_1.png
  lambda_replicates_after_batch_2.png
  lambda_replicates_final.png
  initial_maximin_seed_design_2d.png
  auto_design_space_exploration_2d.png
```

Primary and audit outputs also include:

```text
pr_data/experiment_data.csv
pr_data/auto_model_performance_log.csv
pr_data/auto_run_report.md
Debug/terminal_output.txt
Debug/auto_recipe_design/auto_recipe_design_batch_*.csv
Eve_Files/protocol_record.txt
Eve_Files/wellmap.tsv
Eve_Files/well_history.tsv
Eve_Files/translated_wellmap.tsv
```

### Scientific caveat from the debug spectra

The UV overlay traces in this debug run were close to baseline relative to the fixed `0–1` absorbance axis.
The run is therefore strong evidence for software, robot, plate-reader, data-flow, QC, GP-update, plotting,
and reporting behavior, but not strong evidence that the apparent λmax values represented robust chemical
absorbance peaks.

A later scientific-hardening feature should reject or flag λmax values when peak height, prominence, or
signal-to-noise is inadequate.

### Stable checkpoint outcome

The paired stable controller and optimizer are accepted as the rollback baseline for the current
target-distance Auto workflow. Acquisition-mode work should start from this checkpoint on
`feature/acquisition-modes`.

---

# Current Technical Architecture

## 1. Optimizer model and masks

The optimizer uses one GP model over full normalized recipe vectors. True-zero behavior is handled by candidate generation/search masks, not by creating separate model structures.

- OFF reagents are exact zero.
- ON reagents are optimized continuously.
- Non-executable `0–5 µL` reagent regions are avoided.
- The all-off mask is excluded when true-zero is enabled.
- If true-zero is disabled, only the all-ON mask is used.

## 2. Acquisition behavior

Stable v1 intentionally preserves the validated target-distance exploitation objective:

```text
choose the feasible candidate whose GP mean λmax is closest to the target
```

The optimizer stores:

- selected mask,
- predicted λmax mean in nm,
- predicted GP standard deviation in nm,
- suggested normalized recipe,
- and volume-balance information.

Although `optimizers.py` contains legacy names such as `EI`, `MPI`, and `LCB`, those names are not the
active mixed-mask recipe-selection policy in stable v1. The custom mask-constrained target-distance
objective is the operative selection behavior.

Spreadsheet-selectable acquisition modes are intentionally deferred to `feature/acquisition-modes`.
The planned canonical modes are:

| Planned mode | Intended behavior |
|---|---|
| `exploit` | preserve stable-v1 closest-to-target mean selection |
| `explore` | prioritize maximum GP predictive uncertainty |
| `balanced` | target-aware hybrid of target proximity and uncertainty |
| `target_ei` | expected improvement in best QC-approved target error |

Older spreadsheets must continue to default to `exploit` so the stable-v1 behavior remains reproducible.

## 3. Prediction and uncertainty units

The model operates in normalized output space and converts back to nanometers.

Predicted mean:

```python
predicted_lambda_mean_nm = normalized_mean * 600.0 + 300.0
```

Predicted standard deviation:

```python
predicted_lambda_std_nm = normalized_std * 600.0
```

The standard deviation is already a standard deviation and should not be square-rooted again.

## 4. Condition-level logging

The branch now keeps physical-well raw data and condition-level model-performance data separate.

`experiment_data.csv` remains physical-well level.

`auto_model_performance_log.csv` is condition-level and contains summarized duplicate statistics and model predictions.

## 5. Plotting outputs

The plot outputs are:

| File | Meaning |
|---|---|
| `lambda_progress_after_batch_X.png` | cumulative lambda progress through batch X |
| `lambda_progress_final.png` | final full-run lambda progress summary |
| `gpr_predictions_batch_X.png` | 2D GP predicted lambda max surface |
| `gpr_uncertainty_batch_X.png` | 2D GP predictive SD surface |
| `initial_maximin_seed_design_2d.png` | seed-only 2D executable design-space view |
| `auto_design_space_exploration_2d.png` | seed plus optimizer-selected 2D design-space view |

## 6. Debug output organization

Current intended structure:

```text
DEBUGRTG_###/
  Plots/
    auto_uv_overlay-*.png
    lambda_progress_after_batch_*.png
    lambda_progress_final.png
    lambda_replicates_after_batch_*.png
    lambda_replicates_final.png
    gpr_predictions_batch_*.png
    gpr_uncertainty_batch_*.png
    initial_maximin_seed_design_*.png
    auto_design_space_exploration_*.png

  pr_data/
    experiment_data.csv
    auto_model_performance_log.csv
    auto_run_report.md
    *_auto_scan-*.csv
    *full_df.csv

  Debug/
    terminal_output.txt
    auto_recipe_design/
      auto_recipe_design_batch_*.csv

  Eve_Files/
    protocol_record.txt
    wellmap.tsv
    well_history.tsv
    translated_wellmap.tsv
```

---

# Validation Runs Completed

## 1. Dry Debug Protocol Validation

A dry/debug protocol run was performed with small conservative settings:

| Setting | Value |
|---|---:|
| `initial_data` | `5` |
| `max_iterations` | `1` |
| `num_duplicates` | `2` |
| `allow_true_zero` | `TRUE` |

The run exercised the controller/optimizer/protocol generation path.

### Observed validation results

- The protocol completed with `Success!!!`.
- The optimizer generated a volume-feasible maximin initial design.
- The mixed mask optimizer selected a non-empty mask.
- One observed selected mask was `[0, 1]`.
- OFF reagent transfer was skipped correctly.
- ON reagent transfer was retained at an executable `5 µL` boundary.
- Water top-off adjusted to preserve `200 µL` total well volume.
- Debug CSV rows showed volume feasibility.
- Water top-off values were either `0` or `>= 5 µL`.
- Variable reagent transfers were either `0` or `>= 5 µL`.

### Interpretation

The dry debug run passed the software/protocol-generation validation.

> [!NOTE]  
> Spectral/lambda-max values from this run were not considered chemically meaningful because the spectrometer was being run without a meaningful sample, so noise/edge maxima were expected.

---

## 2. Water-Only Physical Validation

A water-only physical validation was performed using water in place of the actual chemical reagents while preserving the input sheet reagent names, concentrations, and source mapping.

This was intentionally **not** a chemistry validation. It was a liquid-handling and protocol validation.

> [!WARNING]  
> One output folder name did not exactly match the input sheet name because the working directory/experiment directory was accidentally left as `RTG_007`. The run should be interpreted according to the provided water-only input and output files, not the mismatched folder label alone.

### Observed validation results

- The run used a more complex input sheet than the earlier simple debug setup.
- The sheet included multiple fixed reagents.
- Fixed reagent volume totaled `90 µL` in the validated run.

| Fixed reagent | Volume |
|---|---:|
| trisodium_citrate | `20 µL` |
| hydrogen_peroxide | `50 µL` |
| sodium_borohydride | `20 µL` |
| **Total fixed volume** | **`90 µL`** |

One selected optimizer recipe had:

| Volume component | Volume |
|---|---:|
| Fixed volume | `90.0000 µL` |
| Variable volume | `95.5581 µL` |
| Water | `14.4419 µL` |
| **Total** | **`200.0000 µL`** |
| Volume feasible | True |

Water top-off was valid because:

```text
14.4419 µL >= 5 µL
```

Recipe debug outputs showed:

- `volume_feasible = True`
- `volume_does_not_overflow = True`
- `water_transfer_executable = True`

### Interpretation

The water-only physical validation confirmed that the volume logic scales beyond the simplest citrate/silver/bromide setup.

The controller correctly accounted for multiple fixed reagents and still adjusted water to maintain `200 µL` total well volume.

---

## 3. Multi-Iteration Debug Output Validation

A later debug run validated the newer logging/plotting/output organization.

### Observed output structure

The expected files were generated:

```text
DEBUGRTG_007/
  Debug/
    terminal_output.txt
    auto_recipe_design/
      auto_recipe_design_batch_0.csv
      auto_recipe_design_batch_1.csv
      auto_recipe_design_batch_2.csv
      auto_recipe_design_batch_3.csv
      auto_recipe_design_batch_4.csv

  Plots/
    lambda_progress_after_batch_0.png
    lambda_progress_after_batch_1.png
    lambda_progress_after_batch_2.png
    lambda_progress_after_batch_3.png
    lambda_progress_after_batch_4.png
    lambda_progress_final.png
    gpr_predictions_batch_1.png
    gpr_predictions_batch_2.png
    gpr_predictions_batch_3.png
    gpr_predictions_batch_4.png
    gpr_uncertainty_batch_1.png
    gpr_uncertainty_batch_2.png
    gpr_uncertainty_batch_3.png
    gpr_uncertainty_batch_4.png

  pr_data/
    experiment_data.csv
    auto_model_performance_log.csv
    DEBUGRTG_007_auto_scan-0.csv
    DEBUGRTG_007_auto_scan-1.csv
    DEBUGRTG_007_auto_scan-2.csv
    DEBUGRTG_007_auto_scan-3.csv
    DEBUGRTG_007_auto_scan-4.csv
    DEBUGRTG_007full_df.csv
```

### Terminal log validation

`Debug/terminal_output.txt` was created and captured the run from terminal-capture start through shutdown.

It included the expected start marker:

```text
<<controller>> saving terminal output to .../DEBUGRTG_007/Debug/terminal_output.txt
```

It included the successful end of the run:

```text
Success!!!
<<controller>> shutting down
<<Reader>> executing: ... Terminate
<<controller>> terminal output capture complete
```

No traceback or error markers were found in the validated successful run.

### Performance log validation

`auto_model_performance_log.csv` contained condition-level rows consistent with the run structure:

- seed conditions,
- optimizer-selected conditions,
- prediction fields,
- observed duplicate summary fields,
- volume feasibility fields,
- and closest-to-target tracking.

The uncertainty values in early batches were large, which is expected because the GP model had sparse early data. Later batches showed lower GP predictive SD.

### Interpretation

This run validated the latest output organization and terminal-saving behavior.

---


## 4. July 13, 2026 Stable V1 Checkpoint Run

This controlled debug run is the main validation checkpoint for `stable/auto-rtg-v1`.

### Configuration

| Setting | Value |
|---|---:|
| `initial_data` | `2` |
| `max_iterations` | `2` |
| `num_duplicates` | `3` |
| `allow_true_zero` | `TRUE` |
| `auto_plot_profile` | `standard` |
| target λmax | `625 nm` |

### Validated outcomes

- The seed batch and two optimizer-selected batches executed.
- All recipes remained volume-feasible.
- True-zero mixed masks were exercised.
- Batch 1 selected mask `[0, 1]`.
- Batch 2 selected mask `[1, 0]`.
- Batch 2 used the model containing seeds plus Batch 1.
- The final model retained seeds plus both optimizer batches.
- The final update used only the two QC-included `630 nm` replicates from condition 3.
- GP prediction and uncertainty grids refreshed after each model update.
- Heatmap x-axis data corresponded to silver nitrate.
- Heatmap y-axis data corresponded to potassium bromide.
- Condition-level target stopping accepted `630 ± 0 nm` against the `625 nm` target.
- The run exported well-level data, condition-level performance data, report, terminal log, and recipe audit CSVs.
- The post-fix plot rerun generated both the seed-only and full-exploration 2D design-space plots.
- No pre-success traceback or post-success cleanup warning was identified.

### Interpretation

This run validates the software and protocol behavior that defines stable v1. It does not establish robust
chemical optimization because the measured UV signals were close to baseline. The stable branch should
therefore be described as a validated automation and Bayesian-optimization software baseline, not as a
fully validated chemistry model.

---

# Current Implementation Invariants

The current Auto mode branch should preserve these invariants.

## 1. Final Well Volume Invariant

For every generated recipe:

```text
fixed reagent volume + variable reagent volume + water top-off = total well volume
```

In tested workflows:

```text
total well volume = 200 µL
```

---

## 2. Variable Reagent Transfer Invariant

Each variable reagent transfer should be either:

| Transfer volume | Meaning |
|---:|---|
| `0 µL` | OFF / true-zero |
| `>= 5 µL` | ON / present |
| `0 < volume < 5 µL` | invalid / non-executable |

The optimizer should not intentionally search or return variable reagent volumes in the non-executable `0–5 µL` region.

---

## 3. Water Top-Off Invariant

Water top-off should be either:

| Water top-off | Status |
|---:|---|
| `0 µL` | Valid |
| `>= 5 µL` | Valid |
| `0 < water < 5 µL` | Invalid |

Water top-off must not be in the range:

```text
0 < water < 5 µL
```

because skipping required water would underfill the well and alter concentrations.

---

## 4. Overflow Invariant

A recipe is invalid if:

```text
fixed reagent volume + variable reagent volume > total well volume
```

The optimizer should avoid this and the controller should hard-stop it.

---

## 5. Mask Invariant

When true-zero is enabled:

- non-empty masks are allowed,
- all-off mask is excluded by default,
- OFF reagents are exactly zero,
- ON reagents are bounded to executable transfer regions.

When true-zero is disabled:

- only all-ON mask is used.

---

## 6. Controller Authority Invariant

Even if the optimizer suggests a bad candidate, the controller remains the final execution guard. The controller must validate volume feasibility before robot execution.

---

## 7. Condition-Level Stop Invariant

Auto mode should not stop based on one lucky replicate well. A target hit should be accepted only after duplicate-level/condition-level summary criteria are satisfied.

The controller owns this user-facing stop decision.

---

## 8. Terminal Capture Invariant

Terminal capture should mirror output, not hijack it.

The implementation should:

- preserve normal terminal printing,
- write a copy to `Debug/terminal_output.txt`,
- restore stdout/stderr after success or error,
- close the log if setup exits before `_run()` begins,
- and avoid affecting other Terminal tabs or shell processes.

---

# Current Known Deferred Issues

## 1. Water-used tips are currently treated as clean enough

Water-used tips are currently treated as clean enough in `ot2_robot.py`.

### Observed behavior

The water-only physical run suggested that the robot/protocol may reuse water-used tips when switching from water to another reagent source. The protocol record indicated transitions where no visible drop/pickup occurred between `WaterC1.0` and `trisodium_citrateC12.5`.

### Relevant code pattern

`ot2_robot.py` appears to treat `WaterC1.0` as an acceptable/clean tip state in lists such as:

```python
['WaterC1.0', 'clean', src]
```

and:

```python
['clean', 'WaterC1.0']
```

### Why this matters

For real chemistry, a water-used tip is not the same thing as a fresh tip. Even if water is chemically harmless, the tip may have contacted product wells, carried droplets, or overwritten prior history in `last_used`.

The safer rule is:

| Tip state | Should count as clean? |
|---|---|
| fresh / clean tip | Yes |
| same source reagent, same transfer group | Usually reusable |
| water-used tip | Not automatically clean |
| different source reagent | Fresh tip required |

### Current decision

This issue is deferred for now and should be revisited before higher-risk or larger real chemistry runs.

It does **not** invalidate the volume/optimizer validation, but it is relevant for contamination-sensitive chemistry.

### Recommended later fix

Remove `WaterC1.0` from clean-enough tip lists in `ot2_robot.py`, including logic in:

- `_exec_transfer()`
- `_get_clean_tips()`
- `_liquid_transfer()`
- `_mix()`

### Recommended later debug enhancement

Add a transfer/tip audit CSV at the robot-control layer logging:

- transfer group starts,
- source reagent name,
- destination,
- volume,
- selected arm/pipette,
- `last_used` before transfer,
- `last_used` after transfer,
- tip pickup events,
- tip drop events.

This would definitively distinguish between reusing the same pipette body and reusing the same physical tip.

---

## 2. Source/deck volume validation is not yet a hard-stop

The controller currently checks whether each recipe fits into a well. It does not yet fully hard-stop a batch that demands too much total source volume from a reagent tube or reservoir.

This should be added before scaling to larger autonomous runs.

---

## 3. Spreadsheet-selectable acquisition modes are deferred to the acquisition feature branch

Stable v1 uses target-distance exploitation based on GP mean λmax. GP uncertainty is logged and plotted,
but it does not yet alter recipe selection.

The next feature branch is:

```text
feature/acquisition-modes
```

The planned first release should support:

```text
exploit
explore
balanced
target_ei
```

All four modes must preserve the stable mixed-mask search, exact-zero behavior, executable transfer bounds,
water top-off rules, volume-feasibility penalties, cumulative GP history, replicate-QC model training, and
controller hard-stop.

The stable branch should not be modified during this work.

---

# Recommended Next Steps

## 1. Preserve the Stable V1 Checkpoint

Commit this document with the validated controller and optimizer on:

```text
stable/auto-rtg-v1
```

Treat that branch as the rollback baseline. Do not add acquisition-mode experiments directly to it.

Create the next development branch from the exact stable commit:

```text
feature/acquisition-modes
```

The first implementation step on that branch is to add and validate the optional Header
`acquisition_mode` parser without changing recipe selection yet.

## 2. Implement Acquisition Modes in Controlled Stages

Recommended canonical spreadsheet values:

| Mode | Stable-v1 relationship |
|---|---|
| `exploit` | exact backward-compatible stable-v1 behavior |
| `explore` | maximum predictive uncertainty |
| `balanced` | target-aware hybrid |
| `target_ei` | expected improvement in target error |

Required validation sequence:

```text
Header parsing and aliases
→ controller-to-optimizer propagation
→ target-aware acquisition score functions
→ mask and volume-feasibility integration
→ acquisition metadata logging
→ synthetic mode-separation tests
→ regression test of exploit against stable v1
→ controlled debug run
→ generated-output audit
```


## 3. Continued Small Real-Chemistry Validation / Scale-Up

The first small real-reagent validation has passed. The next scientific validation should remain conservative and should test repeatability, reporting outputs, replicate QC behavior, and modestly larger Auto loops rather than jumping directly to a large autonomous campaign.

| Setting | Value |
|---|---:|
| `initial_data` | `5` |
| `max_iterations` | `1` |
| `num_duplicates` | `2` |
| `allow_true_zero` | `TRUE` |

### Purpose

- Confirm that real spectra produce meaningful lambda-max values.
- Confirm replicates are not wildly inconsistent.
- Confirm the optimizer update path behaves with real data.
- Confirm selected masks make chemical sense.
- Verify debug CSVs still show valid volume behavior.
- Verify terminal-output capture works during a real run as it did in debug validation.

This run should be treated as a small validation run, not a full autonomous optimization campaign.

---

## 4. Add Optimizer Mask-Result Export

A useful next code improvement is an optimizer-side CSV export summarizing the mask search.

For each allowed mask, export:

- mask,
- success/failure,
- optimizer message,
- objective value,
- predicted lambda max,
- predicted GP SD,
- selected/not selected,
- normalized full recipe,
- active-only candidate,
- fixed volume,
- variable volume,
- water volume,
- volume feasibility.

### Purpose

This would make optimizer decisions transparent. It would answer questions such as:

- Why did the optimizer choose `[0, 1]` instead of `[1, 0]`?
- Was another mask infeasible?
- Was the selected point on a boundary?
- Did masks differ mainly by predicted lambda max or by feasibility constraints?

---

## 5. Add Deck/Source-Volume Validation Before Scaling

The next major safety feature before larger runs should be a batch-level deck/source-volume validator.

Before execution, calculate total required source volume for the full batch, including duplicates, for every source reagent:

- Water,
- fixed reagents,
- variable reagents.

Then compare required volume against available deck/source volume with a safety margin.

### Purpose

Independent reagent bounds make high-volume reagent usage more likely than the old equal-split approach. Source depletion is therefore one of the next likely practical risks when scaling.

---

## 6. Consider Uncertainty-Plot Display Scaling

The uncertainty heatmap currently shows raw GP predictive SD in nm. In sparse early batches this can be very large, sometimes hundreds of nm.

This is technically correct, but may make the heatmap visually dominated by huge early uncertainty values.

A later visualization-only improvement could add robust color scaling or a display cap for the uncertainty heatmap, while preserving raw uncertainty values in logs.

---

## 7. Gradual Scale-Up Plan

After small real-chemistry validation passes, scale gradually.

### Stage A

| Setting | Value |
|---|---:|
| `initial_data` | `5` |
| `max_iterations` | `1` |
| `num_duplicates` | `2` |

### Stage B

| Setting | Value |
|---|---:|
| `initial_data` | `8` |
| `max_iterations` | `2` |
| `num_duplicates` | `2` |

### Stage C

| Setting | Value |
|---|---:|
| `initial_data` | `10` |
| `max_iterations` | `3` |
| `num_duplicates` | `2` |

> [!CAUTION]  
> Do not jump directly to a large autonomous run until deck/source-volume validation and spectral behavior are better characterized.

---

## 8. Later Model/Chemistry Improvements

Later improvements may include:

- duplicate-aware model aggregation,
- better replicate handling,
- improved lambda-max extraction,
- edge-maximum detection and rejection,
- spectral smoothing or preprocessing,
- acquisition-function alternatives beyond pure target-distance,
- uncertainty-aware acquisition,
- batch candidate selection,
- deck-volume-aware optimizer penalties,
- transfer/tip audit logging.

---

# Validation Summary

## Current status

The Auto mode branch has reached the `stable/auto-rtg-v1` checkpoint. It has passed the main optimizer/protocol validation milestone for mixed-mask optimization and volume-safe recipe generation, as well as validation of cumulative GP history, corrected heatmap orientation, lifecycle-aware plotting, condition-level QC/logging, final reporting, and seed/full-exploration design-space plot generation.

## Validated

- true-zero variable reagent handling,
- mixed mask optimizer path,
- independent reagent bounds,
- multi-fixed-reagent volume handling,
- water top-off logic,
- `200 µL` well-volume preservation,
- dry/debug protocol execution,
- water-only physical liquid-handling volume validation,
- condition-level Auto model-performance logging,
- condition-level stopping logic,
- final lambda progress plot export,
- fixed-window lambda display with boundary-clipped error-bar annotation behavior,
- 2D GP prediction heatmap generation,
- 2D GP uncertainty heatmap generation,
- correct mapping of the first variable reagent to heatmap columns/x-axis,
- correct mapping of the second variable reagent to heatmap rows/y-axis,
- cumulative GP and optimizer history across successive batches,
- post-model-update heatmap refresh timing,
- `standard`, `final_only`, and `off` Auto plot-profile parsing and lifecycle behavior,
- seed-only and seed-plus-iterations design-space plots,
- stable controller/optimizer interface compatibility,
- terminal-output capture to `Debug/terminal_output.txt`,
- recipe-design debug export relocation to `Debug/auto_recipe_design/`,
- notebook-ready report table formatting,
- read-only design-space plotting methods,
- defensive design-space plot generation from `_run()`,
- conditional design-space plot embedding in `auto_run_report.md`,
- and optimizer/controller stop-message cleanup.

## Deferred

- water-used tip behavior in `ot2_robot.py`,
- transfer/tip audit CSV,
- deck/source-volume hard-stop,
- broader real-chemistry reproducibility / scale-up validation,
- spreadsheet-selectable acquisition modes on `feature/acquisition-modes`,
- spectral signal-quality gating,
- larger autonomous scale-up.

## Recommended immediate next step

Commit the validated code and this document to `stable/auto-rtg-v1`, create
`feature/acquisition-modes` from that exact checkpoint, and resume the acquisition-mode implementation with
the Header parser as the first isolated change.

Continue small, cautious real-chemistry validation in parallel and review:

- spectra,
- replicate consistency,
- mask selection,
- debug CSV volume fields,
- `auto_model_performance_log.csv`,
- lambda progress plots,
- GP prediction heatmaps,
- GP uncertainty heatmaps,
- and `Debug/terminal_output.txt`.

Only after that should the system be scaled to larger autonomous optimization runs.

---

## Stage 14H — Stability plot-suite remediation (implemented; offline validated)

**Scope:** reporting only. No spreadsheet fields, controller execution order,
robot movement, reader command, source/tip validation, scheduler policy,
stability metric, GP behavior, or Auto-main packet was changed.

**Implemented improvements:**

- The final per-well trajectory atlas is now the single trajectory view; the
  redundant legacy combined trajectory figure is no longer produced.
- The condition loss-rate chart has one canonical output path rather than two
  visually redundant copies.
- Condition and batch labels use plain language (`Condition N`, `batch N`).
- Scan-membership output is paginated at sixteen scans per page, preserving all
  raw scan membership while avoiding an impractically tall figure.
- Legends, shared axis labels, and spectral-provenance footers use reserved
  layout bands to avoid collisions with panels and labels.
- When no observed spectrum yields an unambiguous FWHM, a single availability
  figure reports the count and recorded reasons. The renderer neither
  interpolates nor invents a width.
- A finalized run now writes
  `pr_data/stability/stability_plot_review_input.json`. The offline renderer
  `tools/render_stability_plot_review.py` reuses the same plot writers to make
  review figures in a new directory without rerunning chemistry, a reader, or
  a controller.

**Evidence and verification:**

- The immutable raw-reader evidence from
  `RTG_019_STABILITY_MONITOR_1` was rerendered through the new review-bundle
  path. The final set contained sixteen figures, including three readable
  scan-membership pages and the honest FWHM availability summary.
- Python 3.9 compilation, AST parsing/duplicate-method detection, and the
  stability-focused offline test suite passed. Local testing is software-only;
  it does not validate laboratory hardware or chemistry.

**Remaining limitation:** the historic chemistry run demonstrates that the
plot suite faithfully reports that run's saved evidence. It does not itself
validate the scientific adequacy of a future optimization response or replace
the planned monitor-only chemistry evidence needed to select that response.

**Required follow-on before closed-loop stability selection:** the existing
minimum/maximum reference-peak absorbance gate rejects blank, weak, and
over-range signal, but it does not by itself establish that an accepted
spectrum is nanocrystal-like. Before stability can determine a new recipe,
add a condition-level nanocrystal spectral-admissibility gate with auditable
per-well reasons. The gate should require a valid interior spectral peak,
material-specific wavelength and prominence bounds, the existing amplitude
range, and replicate consensus. Spectral similarity to a confirmed
nanocrystal reference may be added once a suitable reference condition is
selected. FWHM must remain descriptive rather than required until it is
defined reliably for the chemistry; the present historic data had no
unambiguous FWHM values. Conditions that fail this gate must remain visible in
reports but must not train or guide a stability optimizer.

**Spectral-evolution review artifacts:** finalized stability reports now also
write one paired GIF per observed well under
`Plots/stability/spectral_evidence/animations/`. The left panel cumulatively
overlays observed blank-corrected spectra in scan order; the right panel shows
the current spectrum minus that well's first observed scan. Difference values
are computed only at exactly shared reader wavelengths—never by interpolation
or resampling. Each frame identifies raw scan ID, elapsed time, and
decision-eligible versus audit-only status. The adjacent
`stability_spectral_animation_frames.csv` maps every frame to its raw evidence.
These artifacts are review-only and are failure-isolated at the controller's
post-run plotting boundary.

---

## Stage 14I — Nanocrystal spectral-admissibility QC (implemented; monitor-only)

**Scope:** Stage 14I adds post-run, per-well spectral-admissibility evidence
only. It does not alter a transfer, pipette mix, reader command, timing
window, source/tip check, scheduler decision, condition eligibility,
model-training record, companion model, optimizer, recipe selection, target
stopping, or Auto-main/Pi packet.

**Configuration:** older workbooks remain inert because
`auto_stability_spectral_qc_mode` defaults to `off`. An explicit
`monitor_only` setting requires the following Header values before any
execution begins:

- `auto_stability_admissible_peak_min_nm`;
- `auto_stability_admissible_peak_max_nm` (strictly greater than the minimum);
- existing `auto_stability_min_peak_absorbance` and
  `auto_stability_max_peak_absorbance` (the latter strictly greater); and
- `auto_stability_min_peak_prominence`.

**Evidence contract:** for each logical well, the evaluator selects only the
earliest observed spectrum whose complete reader interval is decision-eligible.
It uses the existing immutable, blank-corrected native wavelength grid. It
does not smooth, resample, interpolate, invent an endpoint, or substitute
DEBUG companion spectra. Adjacent equal-height maxima are retained as one
plateau and reported by its observed wavelength-centre descriptor; separated
equal maxima, boundary peaks, out-of-range peaks, amplitude failures, low
prominence, missing spectra, and missing decision-eligible spectra remain
explicit, auditable statuses.

**Outputs:** when explicitly enabled, final reporting writes
`pr_data/stability/stability_spectral_admissibility.csv`,
`condition_spectral_admissibility_summary.csv`, and
`Plots/stability/spectral_evidence/spectral_admissibility_monitor_only.png`.
The condition table reports counts only and is labelled
`monitor_only_not_gated`. The per-well animation-frame manifest identifies the
single frame used as that well's QC snapshot; all other frames remain
non-snapshots. The immutable plot-review bundle carries the same records, so
the figure can be regenerated without reader files, a controller, or
chemistry.

**Verification:** Python 3.9 compilation, AST parsing, duplicate-method
detection, focused parser/QC/animation/review tests, and the complete local
hardware-free suite passed (`611` tests). The QC evaluator was additionally
run against the immutable `RTG_019_STABILITY_MONITOR_1` review bundle with
deliberately broad *test-only* bounds; all six stored wells produced a status
and the monitor-only summary figure rendered. That check validates data flow
and rendering only; it does not establish scientific admissibility thresholds
for the chemistry and does not clear physical operation.

**Next decision stage:** Stage 14J must compare the candidate stability
responses against the monitor-only chemistry evidence, choose and version the
production response only after scientific review, and only then permit a
separate proposal to use spectral-admissibility QC as a condition/model gate.

---

## Stage 14J1 — Offline chemistry metric comparison

Implemented an isolated, explicitly parameterized comparison of saved raw-reader
well trajectories. It evaluates the legacy post-peak tail-minimum rate,
fixed-horizon raw loss, normalized retention, log-loss rate, and robust
post-peak slope. A reader interval must finish inside the trigger-based decision
window; endpoint horizon and tolerance are separately specified relative to the
observed peak. No missing endpoint is interpolated, and conditions with missing
replicate metrics are not ranked. Optional supplied Stage 14I QC evidence is
display-only, not a filter. The offline tool writes well and condition CSVs,
parameter/input-hash metadata, a report and an exploratory figure to a new
output directory. It does not change controller, optimizer, Pi, hardware,
workbook, or production response behavior.

An exploratory RTG_019 comparison used its recorded 1800 s window and 0.1
minimum peak, with provisional 300 s post-peak horizon and 60 s tolerance.
One of three wells in condition 0 lacked an endpoint within that window, so
fixed-horizon condition comparison is incomplete. Legacy and robust-slope
comparisons ranked condition 0 ahead of condition 1 on this one run. These
choices and findings are exploratory, not validation of any production metric,
chemistry QC threshold, or closed-loop optimization. A broader sensitivity
review and scientific decision remain before activation.

Python 3.9 compilation and 13 focused hardware-free tests passed. No water or
chemistry experiment was run as part of this offline stage.

---

## Stage 14J2 — Stability objective and spectral-analysis research (in progress)

**Purpose:** conduct a dedicated evidence-led review before selecting a
provisional closed-loop response. This stage considers the RTG_019 chemistry
evidence, the existing offline metric study, the Kenis group's published
methods, and any additional methods/code its researchers choose to share.
It does not itself approve a metric, modify the controller, optimizer, reader,
Pi, workbook, physical protocol, or claim chemistry validation.

**Initial literature findings:** Vikram et al. (2021), DOI
10.1039/d1nr05497j, fitted InP absorption spectra with a mixture of Gaussian
functions and used fitted peak position and FWHM in an autonomous flow
workflow. Xu et al. (2024), DOI 10.1021/acs.chemmater.3c02751, reported a
half-Gaussian fit to the lowest-energy absorption peak or shoulder for CdSe,
tracked absorption and emission peaks and widths, and explicitly discussed
insufficient signals and biases from overlapping absorption. These are
semiconductor quantum-dot studies; their peak models, thresholds, and
interpretations cannot be assumed valid for this project's silver
nanocrystals. The 2024 paper points to the public repository
https://github.com/AutonomousWorkflows/CdSe_ML; its actual fitting implementation,
provenance, license, and relevance remain to be assessed before reuse.

**Current implementation limitation:** the existing FWHM extractor accepts
only one strict interior local maximum and linearly interpolates half-height
crossings within observed brackets. RTG_019's existing feature export records
no defined FWHM; nonunique maxima or additional local peaks caused rejection.
This is evidence that the current rule is restrictive, not proof that a fitted
width is scientifically reliable. Blank-corrected spectra and scan evidence
remain unchanged.

**Research plan:** investigate candidate peak-selection, baseline, smoothing,
fitting and width methods on synthetic ground truth and immutable RTG_019
spectra, including peaks/shoulders, multiple maxima, clipped/boundary peaks,
noise, blank mismatch, and fit uncertainty. Compare raw versus normalized
post-peak objectives under unequal timing, late peaks, missing endpoints,
no-decline/censored observations, and replicate variability; assess wavelength
drift and shape/width separately from amplitude. Compare results against manual
review and any external methods received, preserving attribution and license
requirements. Document method-specific limitations, extrapolation, and
uncertainty; no method or fit may be presented as a validated particle-size
distribution without independent evidence.

**Exit:** provide a versioned, reviewable scientific decision memo and a
bounded implementation plan for approval. The memo must separate observations,
inferences, synthetic tests, and unverified assumptions; explain what can be
deployed provisionally and what needs later chemistry validation. No additional
hardware run is required solely to begin this research.

**Initial RTG_019 sensitivity audit:** re-evaluated the immutable well
trajectories with the existing offline comparison at the recorded 1800 s
trigger-based decision window and minimum absorbance 0.1. For post-peak
horizons/tolerances of 120 +/- 30 s and 180 +/- 60 s, all six wells supplied
eligible observed endpoints. At 300 +/- 60 s, five of six did. In this one
run, both normalized retention and log-loss rate ranked condition 0 ahead of
condition 1 for the two fully available settings. For 120 +/- 30 s, the actual
peak-to-endpoint intervals were approximately 104.6–111.2 s. These are
retrospective, post hoc results from two conditions and are not independent
validation or justification for a fixed production horizon.

**Important correction to the earlier candidate description:** retention and
time-normalized log-loss rate do not necessarily yield the same ranking when
actual endpoint intervals differ. They are monotonically equivalent only when
the comparison interval is the same. The apparent peak in this offline study
is chosen over the complete decision window, so it is a retrospective maximum;
it must not be assumed knowable in real time. A future scheduler needs an
explicit, tested peak-confirmation/revision policy or a different fixed-time
contract, and must not silently use future information for earlier decisions.
No-decline/censoring, noise bias from selecting a maximum, effective observation
windows, and resource/timing feasibility remain decision issues.

**Stage 14J3 research begun:** see
`docs/codex/STAGE_14J3_RESPONSE_RESEARCH.md` for the initial response-study
memo, timing sensitivity table, and an explicitly synthetic maximum-selection
bias experiment. In that illustrative simulation, 2,574 of 3,000 flat
underlying trajectories were labeled eligible despite no real decay. This
does not estimate the laboratory reader's noise; it shows why a noise-aware
no-decline/censoring policy is required before activating the objective. The
candidate response remains unapproved. Python 3.9 focused Stage 14G and 14J1
tests passed (20 tests); no live behavior was changed or hardware run.

**Stage 14J3 follow-up:** expanded the illustrative flat-signal simulation
across amplitudes, absolute noise and serial correlation. Normalization did
not remove relative-noise sensitivity: weaker flat signals had larger
apparent fractional loss under the simulated fixed absolute noise. A separate
fixed-pair signed-rate simulation illustrates the bias/variance tradeoff but
does not establish that fixed-time pairs isolate post-formation stability.
An exploratory SciPy half-prominence-width diagnostic on the 102 saved
RTG_019 spectra generated candidate widths, but these are not validated FWHM,
are not Kenis-group fits, and must not be used in an optimizer. See the 14J3
memo for parameters, counts and limitations. No production metric is selected.

**Stage 14J3 expanded review:** compared fixed-reference and moving-peak
retention on the six saved 120 +/- 30 s chemistry pairs. In two wells the
fixed-reference absorbance fell while separately selected moving-peak height
increased; fixed-wavelength loss includes spectral motion and must not be
interpreted as particle loss alone. Visually reviewed the saved spectra and
performed a limited illustrative one-Gaussian fit; those fits are not
validated FWHM or a particle-size determination. The research memo now
contains a two-part implementation plan and validation gates for approval.
The published CdSe repository was located, but its peak-fitting routine and
license have not been verified. No external code was executed or incorporated;
no production code, physical behavior, or model target was changed.

**Approved response implementation — in progress:** added isolated
`auto_stability_response_v2.py` with a versioned fixed-reference post-peak
log-retention candidate, explicit full-reader-interval/decision-window checks,
an explicitly supplied minimum detectable decline, no numeric score for
below-detection or missing endpoints, and the unchanged legacy comparator.
The condition summary rejects missing or failed spectral QC, mismatched QC
well/scan identity, mixed response configurations, incomplete replicates and
excessive replicate variability. This is not connected to the controller,
optimizer, workbook, Pi or robot and does not yet implement the approved
end-to-end response/versioned model handoff. Stage 14I QC is not a proven
nanocrystal-identity test. The full response policy and its configured
detection threshold require scientific review before production use.

An exploratory saved RTG_019 replay used H=120 s, tolerance=30 s, decision
window 1800 s, absorbance bounds 0.1–2.0 and an arbitrary 0.01 absorbance
detection threshold. Four wells returned numeric rates; two were censored.
The threshold is not measured instrument noise, and this replay did not apply
production spectral QC. A condition requiring every replicate would therefore
remain incomplete. This is a feasibility warning, not an approved parameter
choice. The focused v2 unit tests passed under Python 3.9. A full hardware-free
suite passed 623 tests before the final QC-binding/legacy-comparator refinements;
the focused v2 tests passed again after those refinements. Further integration,
full final regressions and review remain required.

**Continuation — isolated evidence adapter and shadow model:** added
`auto_stability_response_v2_evidence.py`, which derives responses from
explicit raw-reader spectra, matches condition/well/scan/timestamp identities,
rejects synthetic trajectory references, and binds Stage 14I QC to each
well's first decision-eligible scan. It retains missing raw reference points
as incomplete rather than substituting them. Explicit response, QC and
replicate settings receive a SHA-256 policy identity.

Added `auto_stability_response_v2_model.py`, an isolated shadow-model wrapper
using the established GP as a numerical backend. It binds each condition to
an explicitly supplied normalized recipe, forbids duplicate identities,
version/policy mixing, removed or rescored accepted history, and preserves
the previous backend on a failed refresh. The external target is labeled
`log10(normalized_log_loss_rate_per_s)` rather than the legacy absolute-loss
units. It does not propose recipes and has no controller/optimizer call site.
The adapter and model are not a live integration or deployment clearance.

The saved RTG_019 review bundle passed through the new adapter using broad
test-only QC bounds, an illustrative 0.01 absorbance detection threshold,
and synthetic recipes supplied solely for plumbing. One of two conditions
remained incomplete due to two censored wells; the shadow GP correctly
reported insufficient observations with only one accepted condition. Those
settings and synthetic recipes must not be interpreted as a chemistry result
or calibrated policy. Python 3.9 compilation and 53 focused response, evidence,
shadow-model, existing model, QC and reporting tests passed; an actual GPy
backend test covered cumulative synthetic fitting and finite prediction/SD.
Final full-suite and cross-branch review, snapshot persistence, configuration,
reporting and live model/selection integration remain required.

**Offline checkpoint:** the adapter now checks that the fixed reference is
the first eligible trajectory peak and an actual maximum in the matched raw
spectrum. A synthetic end-to-end test exercises raw spectra through QC,
condition aggregation and an actual two-condition shadow GP. The 635-test
hardware-free suite passed before the final first-peak verification and the
last end-to-end test; the 21 focused new response/evidence/model tests passed
after those changes. The earlier immutable RTG_019 bundle was replayed again
after the first-peak check and retained the same one-accepted-condition result
under explicitly test-only settings. Dependency deprecation warnings remain.
No full final suite has yet been rerun after the latest verification changes.

**Stage 14J4 — optional v2 shadow integration:** the fixed-reference v2
response can now be enabled for observational use on the existing
stability-only, pipette-mix/each-completion cross-batch path. It is off by
default; older workbooks therefore retain their previous selection behavior.
When explicitly enabled, the Header must provide the post-peak horizon,
endpoint tolerance and minimum detectable decline; existing explicit
spectral-QC and replicate-variability settings also apply. Synthetic DEBUG
evidence and unsupported modes are rejected during configuration. These
parameters are not scientifically calibrated defaults.

At a batch decision snapshot, raw-reader evidence is checked against well,
condition, scan and interval identities. Complete v2 responses, censored or
missing evidence, QC outcomes, recipe identities and the existing physical
location/plate-generation metadata are frozen separately from the legacy
model. Later observations are audit-only. Snapshot policies cannot be mixed
or previously frozen conditions changed. The separate shadow GP is rebuilt
from cumulative eligible shadow evidence and never proposes recipes or
modifies legacy model state. Per-well and condition CSVs, a training audit,
model-status CSV, snapshot JSON and report entry identify the observational
path. An error disables further shadow refreshes for the run and records a
warning/status when possible; the legacy path continues independently.

Hardware-free validation: Python 3.9 compilation passed for controller,
optimizer and changed modules/tests; AST parsing found no duplicate class
methods in five inspected modules; nine focused configuration/runtime tests
and the full 645-test local suite passed. Tests include raw-evidence
identity, later-scan immutability, missing evidence, policy/history rejection,
and a synthetic controller-method failure path. Matplotlib/pyparsing and
paramz deprecation warnings occurred. The test environment is not the lab-PC
environment. No hardware, Pi connection, protocol launcher, Auto-main code,
packet, movement or live recipe-selection path was changed or exercised.
This is source/synthetic validation, not a controlled-run or chemistry
validation. Response parameters, spectral admissibility, FWHM interpretation
and suitability of v2 for live optimization remain scientific review items.
The next review should exercise saved real-format output and controller
integration before a combined controlled water/chemistry checkpoint is
planned; do not claim that this stage alone validates chemistry or authorizes
autonomous use of the v2 model.

**14J4 saved-data integration review:** replayed the actual saved RTG_019
chemistry manifest, 38 reader files, performance rows and 1800-second
decision window using extracted existing reader parsing/blank correction,
the production reporting/evidence builders, v2 shadow snapshot functions,
and extracted controller export methods without initializing hardware. All
38 scan files loaded with no reported load errors. For both conditions,
rebuilding the v2 snapshot from scans present by the last replicate's
decision boundary matched reconstruction from all final scans. With
illustrative H=120 s, tolerance=30 s, detection limit=0.01 absorbance,
amplitude range 0.1–2.0, wavelength range 350–900 nm, prominence 0.005,
replicate SD limit 0.2, and test-only recipe-normalization bounds, one
three-well condition was eligible; the other was incomplete because two
wells were below the illustrative decline-detection threshold. The isolated
controller exports produced the snapshot and four audit CSVs and correctly
reported insufficient observations for a fitted shadow GP. These choices
are exploratory, post hoc, not calibrated instrument-noise limits, and do
not establish chemical stability or validate an optimization ranking.

The DEBUGRTG_STAGE14C2_ADAPTIVE_WATER_3 raw reader files were also replayed:
13/13 loaded, and decision-boundary reconstructions matched final-data
reconstructions for both batches. All three conditions were ineligible
under those same illustrative spectral gates; water is not chemical evidence.
That original run used synthetic companion DEBUG evidence, so replay of its
separately saved raw spectra is an offline counterfactual, not a claim that
the current raw-only shadow mode could have been enabled in that run. The
14G3B monitor-water run has two replicates per condition and is not a valid
three-replicate stability-only shadow integration test. RTG_019 itself was
also monitor-only, so its extracted-method replay is not a top-level live
cross-batch execution. Physical deployment, live snapshot sequencing and
a GP fit from multiple QC-eligible real chemistry conditions remain untested.
No source-code defect was established by these replays; no controller,
optimizer, packet or physical behavior was changed in this review.

**Stage 14J5 — opt-in v2 stability-only selection:** implemented the explicit
Header `auto_stability_response_mode=normalized_v2`; missing/blank or
`legacy` preserves legacy stability-selection behavior. V2 selection reuses
the cross-batch raw-reader v2 evidence path and existing physical candidate
feasibility checks, requires the explicit v2 horizon, tolerance, detection
limit and spectral/replicate settings, and cannot be combined with shadow
mode, synthetic DEBUG evidence, monitor/target-then-stability execution,
or non-cross-batch scheduling. Existing stability-only checkpoint mode
remains OFF. No historical legacy model/checkpoint is reinterpreted.

The v2 GP and reference-peak GP train separately on matching eligible
condition identities. Missing/censored responses and failed QC are retained
as exclusions; no numerical substitute is injected. Selection verifies the
active response version, policy, fitted model states and matching condition
histories and fails closed before the next proposed recipe if these checks
fail. Selection metadata distinguishes normalized log-loss rate (1/s) from
legacy absolute absorbance-loss rate; logs, recipe exports and the run report
record the active response/policy. The separate legacy model remains an audit
comparator, not a fallback for v2 selection. A QC pass is not proof of the
desired nanocrystal identity.

Hardware-free verification: Python 3.9 compilation passed; AST inspection
found no duplicate methods in four changed modules; the full local unittest
suite passed 650 tests with matplotlib/pyparsing and paramz deprecation
warnings. Synthetic tests exercised a fitted v2 GPy backend through the
existing constrained selector, rejected mismatched signal-model histories,
and blocked v2 fallback to a fitted legacy model. RTG_019 saved-data replay
still yielded one eligible condition under illustrative test-only settings,
insufficient for fitting; this is not a successful real-chemistry optimizer
test. No hardware, Pi connection, protocol launcher, Auto-main packet,
reader scheduling or movement was changed or executed. The local Python
environment does not replicate every lab-PC production dependency. This is
software validation only: a combined-file/real-data review and an explicitly
approved supervised validation plan remain before deployment or chemistry.

**Stage 14J6 — flat-trace and uncertainty study:** added the isolated,
hardware-free `auto_stability_flat_trace_study.py` study and the research
record `docs/codex/STAGE_14J6_FLAT_TRACE_STUDY.md`. The deterministic
simulation used saved 14C2 water-run timing only (not its synthetic DEBUG
absorbance as measurement noise), seed 1423 and 120 simulated three-well
conditions per scenario cell. It compares the actual v2 per-well response,
an uncertainty interval for a prespecified signed first/second-scan change,
and an illustrative fixed-pair censored-normal likelihood. These estimands
are different; the censoring diagnostic is not a v2 peak-selection likelihood
or a censored GP. Missing endpoints never become zero, and all-censored
samples have no fabricated finite maximum-likelihood estimate.

Under the explicitly simulated assumptions and an illustrative 0.01
absorbance threshold, 0–0.8% of flat three-well conditions were v2-complete
in the four independent-noise/no-drift cells. The nominal fixed-pair 95%
intervals covered their own simulated fixed-pair truth 95.0–96.4% of the
wells in those cells, where the noise model was assumed known. This is not
laboratory coverage or evidence that the fixed-pair response measures
post-formation stability. RTG_019 reanalysis with illustrative thresholds
0.002, 0.005, 0.01 and 0.02 absorbance returned respectively 6, 6, 4 and 1
eligible wells of six; no spectral QC was reapplied. These are post hoc
sensitivity results, not instrument detection limits or validated chemistry.

Recommendation: preserve conservative live v2 behavior until a noise-aware
approach models the actual peak-selection mechanism and is tested using
measured reader variability. The companion research note outlines a
reference-scan study for later lab approval; no reference experiment was
run. The study changes no live controller, optimizer, spreadsheet, Auto-main,
packet or physical operation. Python 3.9 compilation and seven focused tests
passed; the hardware-free regression suite passed 657 tests. Matplotlib and
related dependency deprecation warnings appeared on an unsuppressed focused
run. Generated package tables are reproducible for a fixed seed and source
files. The test-only local environment is not identical to lab deployment.

**Stage 14J7 — exploratory peak-reselection uncertainty:** added isolated
`auto_stability_peak_uncertainty_study.py` and
`docs/codex/STAGE_14J7_PEAK_UNCERTAINTY.md`. This tests a parametric
bootstrap that reselects a noisy maximum on every draw, using an assumed
full-trajectory linear mean and known AR(1) covariance. The resulting
percentile interval is not guaranteed selective inference and is not a
censored GP. A prespecified full-line GLS comparator avoids choosing a
noisy maximum but can include formation and measures a different target.

With saved 14C2 water scan-start patterns, 100 simulation trials per cell,
100 draws and the explicitly assumed synthetic noise, illustrative flat
A=0.55, independent/no-drift cells yielded intervals for only 4/100 and
3/100 trials at noise SD 0.001 and 0.005. None of those few intervals
covered the selected-segment truth; denominators are too small for precise
coverage claims. Full-line intervals were available 100/100 and covered
their own full-line truth 96% and 97% under the assumed correct noise
model; they do not validate a post-formation stability objective. RTG_019
replay yielded two exploratory intervals and withheld four, under assumed
noise SD 0.003 and AR(1) correlation 0.3 with no new spectral QC. None
of these assumptions is calibrated reader noise or chemistry validation.

Do not promote this bootstrap into v2 selection. A formation-plus-decay
generative model and actual noise characterization remain research options,
not prerequisites automatically proven by this study. The module is not
imported by controller/optimizer, and no live behavior, Pi or hardware was
changed. Python 3.9 compilation, six focused tests, and 663 hardware-free
tests passed. Local package warnings and nonidentical lab-PC dependencies
remain. Source hashes and all synthetic scenario outputs are saved in the
temporary review package; the research note records the limitations.

**Stage 14J8 — closed-loop v2 readiness review:** traced configuration,
decision snapshots, raw evidence, QC, model histories, selection, reporting,
feasibility and the local PC/Pi contract. Found that v2 could accept an
otherwise-valid logical well whose raw reader location disagreed with the
condition's recorded physical coordinate. This was demonstrated with
synthetic evidence; it is not evidence of an actual historical mismatch.

The v2 controller path now verifies recorded replicate reader locations and
plate generations against observer registration and eligible raw scans,
including batch identity. It rejects duplicate physical locations and a
batch spanning plate generations. Reader coordinates are normalized only
for equivalent formats; no robot-coordinate transform or motion was changed.
The check applies to shadow and active v2 and is failure-isolated from
legacy selection; an active-v2 failure blocks subsequent v2 recipe selection.

The RTG_019 monitor data (38 raw scans) and 14C2 water raw scans (13) passed
the strict offline identity check and decision-window reconstruction. The
water run originally used DEBUG synthetic companion data; raw replay is a
counterfactual identity/timing check, not a live-v2 or chemistry test.
RTG_019 supplied only one v2-eligible condition under illustrative settings,
so it did not fit or demonstrate a chemistry model.

An isolated synthetic integration test drove two seed conditions through
raw-evidence/QC processing, both real local GP backends, the existing
constrained selector, a later synthetic batch using the selected recipe, and
cumulative model refresh. A mismatched scan location caused a sticky v2
failure and blocked the next selection. Its physical-feasibility callback is
stubbed; no physical protocol was simulated. Local Auto-main c2b21b5 and
Auto-RTG post/pre-trigger mix packet IDs, ghost registrations, request and
acknowledgement field sets were compared read-only and matched. The deployed
Pi version and real movement were not checked.

Python 3.9 compilation, AST/duplicate-method inspection and the complete
hardware-free suite passed (665 tests). The local test environment differs
from lab-PC production dependencies; focused runs displayed existing paramz
deprecation warnings. No protected baseline, credentials or hardware were
accessed. The unrelated untracked `optimizers 2.py` was not changed.

A short supervised water debug is recommended to exercise the new live-v2
controller route and evidence guard. Water's expected low signal cannot
validate v2 GP fitting or chemistry; an explicit insufficient-evidence stop
is a possible successful debug outcome. The newer optional pre-trigger mix
is a separate movement and should be left off for a narrow first test unless
its own deployed compatibility and supervised movement validation have been
completed. Scientific thresholds, crystal identity and chemical closed-loop
performance remain open. Details are in
`docs/codex/STAGE_14J8_CLOSED_LOOP_REVIEW.md`.

---

## Stage 14J9 — Mode-aware v2 reporting and insufficient-evidence closeout

Implemented 2026-12-11 on Auto-RTG. Active normalized-v2 plots now use the
frozen versioned well responses, condition summaries, QC decisions and
training eligibility audit. They omit the legacy absolute-loss and legacy
replicate-QC plots; shared raw spectral, trajectory and timing views remain.
The v2 response figure reports normalized k in 1/s, the condition mean and
log10 replicate SD, and missing/censored/QC reasons without inventing values.
Its model status and training eligibility are distinct. In-window scans are
not automatically model-eligible. Spectral QC in a v2 figure is the frozen
decision QC, not a later max-window monitor-only decision. Plotting projections
re-evaluate full reader intervals against the decision horizon without mutating
the source records or model snapshots. The review bundle preserves this v2
evidence so the same writers can render offline. Legacy bundles retain their
legacy default. FWHM remains the existing diagnostic; no fitting method or
scientific threshold was promoted.

For the specific active-v2, insufficient-fitted-model selection stop, the
original exception is still raised and the existing error handler runs first.
Only then does the capture wrapper attempt partial audit exports, figures and a
clearly incomplete report; failure of reporting cannot hide the original
exception. This path does not drain outstanding windows, select another
recipe, or call a new physical operation. Other errors and legacy operation
retain the previous handling. The partial report is not a successful run or
proof that all observation windows completed.

Python 3.9 compilation and AST duplicate-method checks passed. The complete
hardware-free suite passed 675 tests before a final marker-offset-only plot
adjustment; the 10 focused v2 tests passed after that adjustment. The suite
showed existing dependency deprecation warnings. A synthetic example was
rendered and visually inspected; it is not chemistry. No actual lab-PC/Pi
deployment, water validation, real-chemistry v2 fitting, or new physical
movement was tested. The local test dependencies do not exactly reproduce the
lab PC. A supervised water debug and subsequent chemistry validation remain
necessary; pre-trigger mixing is a separate movement whose deployed capability
and supervised water behavior have not been verified by this work.

---

## Stage 14J9 pre-trigger partial-volume correction

On 2026-12-11 the controlled `DEBUGRTG_STAGE14J9_V2_PREPOST_WATER_1`
water attempt stopped at the first trigger-row pre-mix hook. The reader-location
helper checked the pre-trigger cached volume of 179.99999999999997 uL against
the 200 uL finished-well total. The attached terminal traceback shows that the
failure happened before a pre-trigger mix request or that trigger transfer was
dispatched; the misleading message mentioned scanning because the helper was
shared with scan staging. Previous non-trigger transfers had occurred and the
run was conservatively classified as a potentially partial transfer fault.
The full output folder was not available for this code-only correction.

The pre-trigger hook now supplies each well's configured total minus its own
trigger transfer as an explicit expected volume to the existing reader-location
validator. The normal scan and post-trigger callers retain the configured final
volume check. Both use the existing absolute 0.001 uL `math.isclose` tolerance.
Before a pre-mix request the separately existing prior-additions sum check and
the Pi's exact-history and volume safeguards remain in force; the Pi uses a
stricter 0.000001 uL tolerance for those checks, so controller acceptance alone
does not imply Pi acceptance. No hard-coded reaction or trigger volume was
added. No packet, reader-coordinate mapping, liquid transfer, mix volume,
clearance, observer timing, or Auto-main runtime was changed.

Hardware-free Python 3.9 tests exercised the actual hook at the reported
floating-point value, different configured final/trigger volumes, invalid
volume and deck, default full-volume scan behavior, 0.001 uL comparison
boundaries, artifact cleanup, and trigger dispatch only after the pre-mix hook
returns. The local environment's newer pandas required a test-only shim for
the legacy `Series.iteritems` used by unchanged production code. Compilation,
AST duplicate-definition checks, 12 targeted-mix handshake tests, source-level
Auto-RTG/Auto-main pre-trigger request/acknowledgment and packet/version
comparison, and the complete 684-test hardware-free suite passed. Existing
dependency deprecation warnings remain; the local dependencies differ from the
lab PC. No physical system, Pi connection, protocol or credentials were used.
These results do not validate physical clearance, mixing, deployed code, a
successful water retry or chemistry.

The accidental tracked `optimizers 2.py` was removed from Auto-RTG after its
Git blob was verified identical to `optimizers.py`; the actual optimizer was
not modified and the duplicate remains in Git history. The next step after
review and deployment is a fresh, supervised water debug; preserve the prior
partial output and verify the physical setup rather than resuming that run.

---

# End of Auto Mode Validation Notes
