# Paper data and plots

`BH/`, `BKC+Kerr/`, `JCH/`, and `PF/` contain the supplied desktop result
collection. Every imported file is listed in `provenance/desktop_results.json`
at the repository root, with its original SHA-256 hash.

`PF/rank_scan/` adds the completed molecular rank extension from the source
repository. Its inputs and source paths are listed in `provenance/rank_scan.json`.

`PF/manuscript_scan/` and `PF/manuscript_correlations/` preserve the older PF
data printed in the paper. The supplied desktop PF folders retain the later
revision. The two sets have separate source and data inventories.

Run the repository's `jobs/reproduce.py` commands to verify or regenerate
results in `runs/reproduction/`. Each model folder retains its original scripts
and documentation. The figure-to-data mapping is in `docs/reproduction.md`.
