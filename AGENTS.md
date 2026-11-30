# Repository instructions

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
