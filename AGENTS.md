# Repository instructions

## Reporting CLI recovery - 17 December 2026

NERSC63357847 finished all24 BH-1 winners but its parallel launcher's final
aggregate command passed unsupported --source-revision. The outer launcher
is maintained in CV_TEPID_ADAPT/experiments/parallel_paper_grid.py, with no
DV executable counterpart. Fix that command builder and exercise real
production parsers; retain source checks for candidate/finalize and JCH/PF.
Shared numerical cores do not need modification. Preserve winner/checkpoint
identities and recover aggregation only, including dependency-bound report
followups for other affected BH/BKC allocations. Do not repeat/cancel them.

## Reclaim each finished candidate slot - 17 December 2026

The scheduler must account for actual live candidate futures, rather than
workers//3 whole-cell groups. Admit each available strategy set together,
then return each worker slot immediately when its candidate ends, even if
other strategies of that cell continue. Preserve first-target G+50, scientific
settings and original source-bound checkpoint identities. Increase only the
two NERSC BKC allocations to four nodes/eight workers each (192G per worker),
and resume
existing outputs safely, retaining the old tournament run token. Use an
explicitly versioned scheduler-only overlay if necessary to avoid relabeling
unchanged numerical checkpoints. Do not change the JCH, BH or PF jobs.

## Parallel initializations with first-target plus fifty pool operations - 17 December 2026

For new cell tournaments use first_converged_pool_plus50_parallel_v1. Run
all available fresh/temperature/rank strategies concurrently. The first
target-reaching candidate at G retained pool operations atomically fixes
the peer allowance at G+50. Later arrivals do not change it. Include initial
and rescue operations; do not count physical decomposition costs, parameters,
discarded trials or ADAPT counters. Stop at accepted safe boundaries, including
when already beyond a newly published limit; retain the saved circuit and
normal final optimization. Target attainment takes precedence. There is no
shared limit before the first convergence and no rescue-failure plateau stop.
Preserve all other v9 settings and winner selection. Use fresh source/protocol
outputs, preserve old checkpoints/results, and cancel/replace all twelve jobs
with NERSC BKC/JCH and SeaWulf BH/PF as previously routed. Reserve enough
worker slots/memory for three simultaneous strategies per cell. Journal
IDs outside the repositories. This supersedes the earlier fully independent
tournament policy; standalone optimizers still have null fixed budgets.

## Unlimited rescue cycles - 17 December 2026

Current policy is gradient_drop_relative_progress_v9_no_plateau_stop. The
user removed rescue-based plateau stopping in every model. Keep the two-order
gradient trigger, three accepted ordinary observations, ten-new-ordinary-gate
cooldown, full comparison passes and lowest-physical-F retention. The one-
percent relative-F label and consecutive failures are diagnostic only; there
is no failure limit, plateau decision or rescue-count stopping reason. Reject
finite failure limits and older restart identities. Preserve rank accuracy
and genuine numerical/error exits, fixed BFGS500/gtol1e-10, window10/full10,
no near-target pass, max-ten continuation and null gate/main-ADAPT budgets.

Cancel current TEPID runs on NERSC/SeaWulf, preserve all historical results,
and submit fresh scans: NERSC two BKC+Kerr cases U/J=-.5,-1 plus four JCH
cases; SeaWulf BH Lambda=-3,-1,+1,+3 plus PF D16/D32. Keep raw starts,
top5/four starts, three strategies, six geometric temperatures, eta=.01 and
ranks357 for BKC+Kerr/ranks3579 for BH,JCH,PF. Use bounded independent-
candidate parallelism and adequate memory. NERSC regular CPU jobs allow48h;
SeaWulf extended96shared has a450G/two-node user quota. Verify actual model
profiles, committed hashes and Slurm requests; use immutable source and fresh
revision-bound outputs, updating CURRENT and external job journals. Keep both
GitHub cores matched. All NERSC transport uses codex-nersc.exe. Renew using
the official sshproxy helper with host permissions so it opens the usual
external browser, never a manually opened ChatGPT-browser login. This note
supersedes all earlier plateau rules and cluster routing instructions below.

## NERSC BKC+Kerr two-order rerun - 17 December 2026

The user authorizes fresh NERSC BKC+Kerr U/J=-0.5,-1.0 scans using the
current v8 two-order rescue protocol, superseding yesterday's NERSC stop-only
instruction for these cases. Preserve raw occupation-aware NS3,D6,
Delta/J=.5,mu/J=-3.5,PBC,even parity, ranks3/5/7, six geometric temperatures,
eta=.01, top-five/four-start screening, three initialization strategies,
joint spherical diagonal-Boltzmann weights, fixed BFGS500/gtol1e-10,
recent-ten/full-ten scheduling, max-ten continuation and null main budgets.
Use bounded parallel independent candidates with adequate memory per worker,
fresh revision-bound outputs, immutable verified CV source and the approved
NERSC gateway. Preserve historical checkpoints/results and current SeaWulf
jobs. Keep numerical cores synchronized; log operational job IDs externally.

## Two-order gradient-drop rescue - 16 December 2026

Current policy is gradient_drop_relative_progress_v8_two_order_drop_no_bfgs_veto.
Trigger at maximum eligible pool-selection gradient g_k <= 1e-2 g_ref,
where g_ref is the largest previous ordinary-decision maximum in that
candidate. Preserve three accepted ordinary observations, full-pass/rescan
confirmation, ten-new-ordinary-addition cooldown, one-percent relative-F
success, five consecutive confirmed failures, equal-operation best-F
retention and the absence of a branch-BFGS convergence veto. Keep fixed
BFGS500/gtol1e-10, last-ten/full-ten optimization, no near-target pass,
max-ten continuation and null physical/main-ADAPT caps unchanged.

The user requested cancellation of the current TEPID runs on both clusters,
then authorized fresh SeaWulf submissions for four BH, four JCH and two PF
paper cases after this update. Keep BKC+Kerr stopped; do not resubmit NERSC.
Retain the latest ranks, grids, selectors and resource requests. Preserve all frozen sources,
results and checkpoints; the changed threshold has a new protocol identity
and must reject older restart state rather than silently relabeling it.
Keep both GitHub numerical cores matched, validate the actual production
profiles, stage verified immutable sources and update CURRENT on accessible
clusters. Record cancellation/deployment details outside the repositories.
This instruction supersedes all earlier three-order defaults below.

## Validate resolved rescue identities before deployment - 16 December 2026

Every active model/profile and result metadata must identify the same rescue
policy as GradientRescueController. The v7 controller update left literal v6
tournament labels behind; startup validation correctly rejected all twelve
SeaWulf jobs before ADAPT. Keep startup checks enabled. Update all current
BH/BKC/JCH/PF profile labels and verify the actual twelve resolved production
profiles, not only controller unit tests and Slurm resource validation. Keep
the no-BFGS-veto rule and every numerical setting unchanged. Correct both
GitHub repositories and replace the affected queued/failed cluster jobs with
verified source snapshots, retaining completed cells/checkpoints/provenance.

## Remove the rescue-cycle BFGS veto - 16 December 2026

Current policy is gradient_drop_relative_progress_v7_no_bfgs_veto. For valid,
finite, equal-operation branches, a relative improvement below one percent
counts as an unsuccessful cycle regardless of BFGS gradient convergence or
missing quality diagnostics. Preserve the numerical-resolution check, full
optimization attempts, BFGS500/gtol1e-10 and their diagnostic records. Keep
the three-order/three-addition trigger, ten-ordinary-addition cooldown, five
consecutive failures, best-F retention and max-ten continuation unchanged.
This supersedes every earlier branch-gradient veto below.

The user authorized applying this to all current NERSC and SeaWulf runs.
Use new immutable committed sources and explicitly journal any checkpoint
migration. Preserve old sources/results/history; retain completed cells and
resume unfinished candidates from accepted ADAPT boundaries. Historical
inconclusive cycles are not retrospectively reclassified. Keep the two GitHub
cores matched and all other job parameters/resources unchanged.

## Gradient-drop rescue and ten-iteration continuation - 16 December 2026

- New runs use gradient_drop_relative_progress_v6_bfgs1em10. Track each
  ordinary iteration's maximum eligible pool-selection gradient. Three orders
  below its preceding candidate maximum for three accepted ordinary additions
  triggers a full-pass/rescan and an equal-operation rescue comparison.
  Retain the reference across rescues. Exact diagonalization is not an input
  to rescue triggering or relative progress; rank accuracy stops stay separate.
- After a comparison require ten new ordinary pool additions. Rescue gates
  and discarded trials do not count. Keep the lowest physical F even below
  one percent. r_i=(F_previous_retained-F_retained)/abs(F_previous_retained)
  covers cooldown plus comparison; r_i>=.01 resets failures. Stop after five
  consecutive confirmed failures only when both branches have valid full-pass
  quality, gradient_tolerance_met=true and finite infinity norms <=1e-10.
  Inconclusive cycles cannot increment failures. Keep the best circuit and
  save the reason "insufficient relative progress after five rescue cycles".
- Persist the gradient reference/streak, rewind state, cycle baseline and
  failures for resume. New protocols reject old state. Inherit at most ten
  ADAPT iterations, with an earlier actual state allowed if unavailable;
  disable every deeper-parent ladder/request. Keep separate Procedure B to
  ten, raw starts, top-five/four-start screening, BFGS500/gtol1e-10, ten-operation
  scheduling, the removed near-target pass and null main architecture caps.
- Keep both repositories matched and preserve frozen paper data. The user
  authorized NERSC BH -3,-1,+1,+3, four JCH cases and PF D16/D32, plus the
  two paper BKC+Kerr cases on SeaWulf with this protocol. Use verified committed
  sources, fresh outputs, 48-hour NERSC CPU resources and seven-day SeaWulf
  resources with bounded parallelism and adequate per-worker memory. Preserve
  unrelated jobs and record operational IDs outside Git.

## No target-proximity full optimization - 15 December 2026

- The shared optimizer must not schedule a full pass from Delta F_opt <=
  2*tau. Keep recent-ten updates, periodic ten-pool-operation full passes and
  explicit rescue/comparison/reporting passes, BFGS-500/gtol1e-10 and v5 stops.
- The retired near_rank_target_factor field is zero-only (disabled); reject
  nonzero settings. New protocols include no_near_target_full_v1. Preserve
  supplied results and old identities; keep the two GitHub cores matched.
- This change does not deploy or relaunch cluster jobs and does not implement
  the separately discussed gradient-drop rescue controller.

## PF correlation tables and source identities

- Keep the later c8835ed Desktop curves in `paper_data_and_plots/PF/Electronic dipole autocorrelation/`
  distinct from the earlier 5e03da7 curves in `paper_data_and_plots/PF/manuscript_correlations/`.
  Preserve each source's original numerical exports, PDFs and native counts.
- Generate the LaTeX table and its unrounded source/hash record from the
  adjacent complex samples with `paper_data_and_plots/PF/reproduce_correlation_table.py`.
  Run `python paper_data_and_plots/PF/reproduce_correlation_table.py --all --check`
  after editing table exports or related instructions. Never carry table
  entries or prose numbers between frozen circuit sources by hand.

- Keep the repository limited to files needed for manuscript runs, plot
  reproduction, and the explicitly requested bounded model checks. Do not
  add a `tests/` folder or developer-only dependency files.

## Restore the strict BFGS plateau safeguard - 2 December 2026

- New runs use best_equal_pool_operation_rate_v5_bfgs1em10. A slow,
  nonaccelerating plateau needs BOTH valid ordinary/structured branches with
  full-pass gradient_tolerance_met=true and finite gradient infinity norms
  <=1e-10. Missing or incomplete quality remains inconclusive; keep the best
  physical-F state and continue. Target attainment/acceleration take priority.
- Keep standard full passes, BFGS-500/gtol1e-10, 1% rate windows and null main
  budgets. Restore only the stopping requirement, without an extra polishing
  loop. Preserve parent_plateau_guard_v1 and skip unavailable deeper seeds.
- Advance new identities, reject v4 restart state and preserve saved results,
  immutable cluster sources and unrelated work. This code change does not
  authorize cluster cancellation or relaunch. Keep both implementations matched.

## Parent checkpoints respect confirmed plateaus - 2 December 2026

- BH, BKC/BKC+Kerr and the shared JCH/PF workflow retain v5 plateau detection
  and the rank reference when constructing deeper parent checkpoints. Defer
  only accuracy stopping to the requested seed milestone; main budgets remain null.
- Do not extend completed parents beyond a confirmed plateau. Persist shorter
  terminal extensions with their true depth/reason as unavailable deeper seeds.
  Cache that outcome across resumes, skip missing deeper restarts and retain
  other valid candidates for selection. Keep basic iteration-ten Procedure B
  and the frozen reported result unchanged.
- New identities include parent_plateau_guard_v1. Keep the two implementations
  matched, preserve historical data and do not reuse forced-extension outputs.
  This code-only fix does not authorize cluster changes or resubmission.

## Historical v4 policy - superseded by the v5 safeguard above

- The earlier best_equal_pool_operation_rate_v4 policy required a plateau
  requires valid finite equal-operation branches, rank-target checking first
  and a slow best rate without acceleration beyond numerical resolution.
- Branch BFGS gradient convergence is diagnostic only, never a plateau veto.
  Remove the associated extra polishing path; preserve standard full-pass
  attempts and BFGS-500/gtol1e-10. Keep the best incumbent and its rate history.
- Reject v3 optimizer restart state under v4. Preserve historical supplied
  results and protocols. This code request does not authorize cluster changes.
- Keep the shared optimizer identical to the current CV_TEPID_ADAPT core and
  test the historical flat-objective case with a false gradient-quality flag.

## JCH Kerr and cross-Kerr pool - 1 December 2026

- New fixed-Q JCH runs include JCHK_i (n_i^2) and JCHCK_ij (n_i n_j)
  for every site and unordered site pair. At three sites the pool has 24
  one-parameter, unit-cost operations. Preserve the Hamiltonian, complete
  Q=3,D=4 sector, raw references, weights and existing 12-operation rescue.
- New schemas/protocols record fixed_q_kerr_cross_kerr_v1, the ordered pool
  and native cost map. Preserve historical 18-operator results and never
  resume them as new-pool runs. Test full-space generators, finite unitaries,
  derivatives, charge conservation, metadata and real optimizer execution.
- The user authorized four fresh screened three-strategy NERSC cases at
  J/g=0.5,1.5 and delta/g=0,2, ranks3/5/7/9, eta=.01, six unchanged
  5%-90% geometric grids, fixed BFGS and null architecture budgets. Retain
  the historical 48-hour exclusive CPU-node/full-parent-memory envelope,
  four 16-CPU workers and 48G per candidate. Use verified committed source
  snapshots and fresh outputs. This request authorizes cancellation of the
  user's existing running NERSC jobs before this new launch; preserve data.

- Keep one current implementation per model in `code/models/` and shared
  numerical/workflow helpers in `code/core/`. Do not add historical code
  snapshots, profile-specific source trees, or a source assembly layer.
- Use `jobs/cases.json` for the paper parameter grids. New runs use the final
  implementation. Preserve the distinction between new runs and saved data.
- Preserve supplied numerical data, circuits, and reference PDFs in
  `paper_data_and_plots/`. Generate outputs under `runs/`.
- Keep the saved BH +3, m=9 target miss explicit. Do not relabel old results
  with current optimization settings or native costs.
- Run `python jobs/reproduce.py verify` after changes.
  Check rendered figures after changing plot entry points.
- Submit cluster jobs only when requested. For NERSC tests use the bounded
  cases in `jobs/smoke.py` and `jobs/nersc_smoke.slurm`. Stage a committed
  snapshot in a revision-stamped directory, verify every tracked file with a
  SHA-256 manifest, and use separate outputs. Preserve other jobs and results.
- Keep diagnostic gate limits out of production grids. A smoke-test pass
  checks execution and circuit replay, not convergence of a paper grid.
- Inspect Git status and the remote tip before pushing. Preserve other work
  and never force-push.
- Use ordinary hyphens and concise factual documentation.
