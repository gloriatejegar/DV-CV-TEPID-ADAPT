# Repository instructions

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
- Run `python -m pytest -q` and `python jobs/reproduce.py verify` after changes.
  Check rendered figures after changing plot entry points.
- Submit cluster jobs only when requested. For SeaWulf tests use the bounded
  cases in `jobs/smoke.py` and `jobs/seawulf_smoke.slurm`. Stage a committed
  snapshot in a revision-stamped directory, verify every tracked file with a
  SHA-256 manifest, and use separate outputs. Preserve other jobs and results.
- Keep diagnostic gate limits out of production grids. A smoke-test pass
  checks execution and circuit replay, not convergence of a paper grid.
- Inspect Git status and the remote tip before pushing. Preserve other work
  and never force-push.
- Use ordinary hyphens and concise factual documentation.
