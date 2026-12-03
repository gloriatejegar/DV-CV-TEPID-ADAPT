# Paper data and plots

`BH/`, `BKC+Kerr/`, `JCH/`, and the original PF folders preserve the supplied
desktop result collection. `PF/rank_scan/` adds the molecular rank extension.
`PF/manuscript_scan/` and `PF/manuscript_correlations/` retain the older PF
data printed in the paper. Original metadata remain with each dataset.

Run `jobs/reproduce.py` from the repository root to verify or regenerate
figures under `runs/reproduction/`. The figure mapping is in
`docs/reproduction.md`. Saved historical datasets do not select an older
code version. New calculations all use `code/models/`.

`circuit_resources/` reproduces the intermediate-temperature CV/hybrid gate and
CNOT comparison with standard Python, including portable selected inputs,
Pauli-weight costs, source hashes and the reference table. From the repository
root, run:

```text
python paper_data_and_plots/circuit_resources/reproduce_table.py --check-sources --output-dir runs/circuit_resources
```
