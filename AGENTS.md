# Repository instructions

- This repository reproduces the paper and the supplied TEPID RESULTS bundle.
  Keep exploratory studies and cluster maintenance code in CV_TEPID_ADAPT.
- Read `docs/reproduction.md` and the relevant entry in `jobs/cases.json`.
- Preserve files listed in `provenance/desktop_results.json`,
  `provenance/rank_scan.json`, and `provenance/manuscript_pf.json` byte for byte.
  Generate outputs under `runs/`.
- Preserve the exact source modules listed in `provenance/source_files.json`.
  Changes to scientific behavior require a new profile and separate outputs.
- Keep the historical source, stopping rules, gate costs, and JCH shared
  first-success policy attached to their original data.
- Keep the BH +3, m=9 target miss explicit. Do not relabel it as converged.
- Run `python -m pytest -q` and `python jobs/reproduce.py verify` after changes.
  Check rendered figures after changing plot entry points.
- Do not submit or cancel cluster jobs as part of repository maintenance.
- Inspect Git status and the remote tip before pushing. Preserve other work
  and never force-push.
- Use ordinary hyphens in prose. Keep documentation factual and concise.
