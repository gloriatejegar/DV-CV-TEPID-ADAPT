# Paper data and plots

`BH/`, `BKC+Kerr/`, `JCH/`, and the original PF folders preserve the supplied
desktop result collection. `PF/rank_scan/` adds the molecular rank extension.
`PF/manuscript_scan/` and `PF/manuscript_correlations/` retain the older PF
data printed in the paper. Original metadata remain with each dataset.

Run `jobs/reproduce.py` from the repository root to verify or regenerate
figures under `runs/reproduction/`. The figure mapping is in
`docs/reproduction.md`. Saved historical datasets do not select an older
code version. New calculations all use `code/models/`.
