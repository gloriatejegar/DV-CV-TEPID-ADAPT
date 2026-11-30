# DV-CV-TEPID-ADAPT

Code and data for *Adaptive thermal-state preparation with qubits and qumodes*.
The calculations cover Bose-Hubbard, the bosonic Kitaev chain with Kerr
interactions, Jaynes-Cummings-Hubbard, and H2 coupled to a cavity mode.

## Files

- `code/models/`: one final entry point for each of the four models.
- `code/core/`: gates, Hamiltonians, optimization, and calculation helpers.
- `jobs/`: parameter grids, run commands, plotting/replay commands, and a Slurm template.
- `paper_data_and_plots/`: the supplied TEPID RESULTS collection and paper datasets.
- `tests/`: checks of the models, grids, and saved results.
- `docs/reproduction.md`: figure mapping and numerical settings.

All model jobs use the same current implementation. There is no historical
source selection, source assembly step, or separate provenance directory.
The code is based on CV_TEPID_ADAPT revision `477ec2a`.

## Install

Use Python 3.12 with a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\Activate.ps1`.
Saved-data checks and plots need only `requirements-plot.txt`.
Article plots also use LaTeX, amsmath, amssymb, dvipng, and Computer Modern.

## Run calculations

```bash
python jobs/run.py list
python jobs/check_case.py bh_m3
python jobs/run.py run bh_m3 --dry-run
python jobs/run.py run bh_m3
```

The four model entry points are:

```text
code/models/bose_hubbard.py
code/models/bkc_kerr.py
code/models/jaynes_cummings_hubbard.py
code/models/pauli_fierz.py
```

Use `jobs/run.py` to run a full temperature/rank grid with fresh starts and
continuations. Results and worker logs go under `runs/final/`. Repeat a command
with the same work directory to reuse completed records. The run identity
records the code fingerprint, settings, and library versions.

`pf_rank_scan` uses the PF entry point with reference updates enabled. It
shares the same PF Hamiltonian, gates, and optimizer as the smaller-rank scan.
Its full grid requires a NERSC compute node.

The batch template takes one case name:

```bash
sbatch --account=ACCOUNT --partition=PARTITION jobs/paper_cpu.slurm bh_m3
```

Set `TEPID_PYTHON` to the environment's Python and `TEPID_WORK_DIR` to the
output directory when needed. Adjust scheduler options for the cluster.
Submit from a saved checkout and keep the code unchanged during a run.

To test one rank-3 cell per model at the paper system sizes:

```bash
python jobs/smoke.py bh --source-revision "$(git rev-parse HEAD)"
python jobs/smoke.py bkc_kerr --source-revision "$(git rev-parse HEAD)"
python jobs/smoke.py jch --source-revision "$(git rev-parse HEAD)"
python jobs/smoke.py pf --source-revision "$(git rev-parse HEAD)"
```

These tests use fresh starts, top-five screening, four starts, and the standard
BFGS settings. BH, BKC+Kerr, and JCH use the first paper temperature. PF uses
the last temperature with continuation disabled, since its initial state already
meets the rank target at the first temperature. They allow at most 12 gates (14 native
gates for PF). Each test checks the spectrum and grid, finalizes a cell, and
replays its saved circuit to check thermodynamics, probabilities, gate counts,
and branch orthogonality. Reports go under `runs/smoke/`. Add `--verify-only`
to replay an existing test. A pass does not require the paper accuracy target.

`jobs/seawulf_smoke.slurm` runs one of these tests with 4 CPUs, 32 GB, and a
one-hour limit. It requires `TEPID_REPO`, `TEPID_REVISION`, `TEPID_RUNTIME`, and
`TEPID_WORK_DIR`. The source snapshot must contain `SOURCE_REVISION` and a
`SOURCE_SHA256SUMS` manifest of its tracked files.

## Reproduce saved figures and checks

```bash
python jobs/reproduce.py verify
python jobs/reproduce.py plots
python jobs/reproduce.py correlations
python jobs/reproduce.py cutoffs
```

These commands use the saved data and write under `runs/reproduction/`.
Use `plots --no-tex` for previews without LaTeX.

The saved paper and desktop PF datasets differ, so both remain in the data
folder. The plot commands reproduce each dataset. Fresh optimizations use
the final code and may produce different circuits and gate counts from the
historical runs. The older executable versions are no longer included.

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The checks cover exact spectra, temperature grids, symmetry, gate costs,
small ADAPT calculations, and the saved correlation and rank-scan results.
The [reproduction notes](docs/reproduction.md) map the data to the paper figures.
