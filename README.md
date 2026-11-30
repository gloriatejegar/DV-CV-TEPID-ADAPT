# DV-CV-TEPID-ADAPT

Code and data for *Adaptive thermal-state preparation with qubits and qumodes*.
The calculations cover the Bose-Hubbard model, bosonic Kitaev chain with Kerr
interactions, Jaynes-Cummings-Hubbard model, and H2 coupled to a cavity mode.

## Files

- `paper_data_and_plots/`: the supplied TEPID RESULTS collection and the molecular rank scan.
- `jobs/`: commands for the paper grids, saved-data checks, and plotting.
- `src/`: the solver modules imported by those jobs, extracted from CV_TEPID_ADAPT.
- `provenance/`: source revisions and SHA-256 inventories.
- `docs/reproduction.md`: figure mapping, protocols, and run details.

## Install

Use Python 3.12 with a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\Activate.ps1`.
Saved-data checks and plots need only `requirements-plot.txt`.
The article plots also use LaTeX, amsmath, amssymb, dvipng, and Computer Modern.

## Reproduce saved results

```bash
python jobs/reproduce.py verify
python jobs/reproduce.py plots
```

Outputs go to `runs/reproduction/`. The committed data and PDFs remain the
reference copies. Use `plots --no-tex` for previews without LaTeX.

To recalculate the correlation and cutoff checks:

```bash
python jobs/reproduce.py correlations
python jobs/reproduce.py cutoffs
```

The PF correlation check re-propagates the supplied frozen states at D=32,
48, and 64. It checks all complex curves against the saved results.

## Run the state-preparation jobs

```bash
python jobs/run.py list
python jobs/check_case.py bh_m3
python jobs/run.py run bh_m3 --dry-run
python jobs/run.py run bh_m3
```

Each case runs its temperature and rank grid, including fresh starts and the
available continuation candidates. Results and worker logs go under `runs/`.
Repeat a command with the same work directory to reuse completed records.
An interrupted optimizer phase can require repeated work.

The batch template takes one case name:

```bash
sbatch --account=ACCOUNT --partition=PARTITION jobs/paper_cpu.slurm bh_m3
```

Set `TEPID_PYTHON` to the environment's Python and `TEPID_WORK_DIR` to the
output directory when needed. The template requests one CPU node, eight CPU
cores, node memory, and 48 hours. Adjust scheduler options for the cluster.
Submit from a saved checkout and keep that checkout unchanged during a run.
The full `pf_rank_scan` driver requires a NERSC compute node.

## Recorded results

| Study | Cases | Ranks | Selected cells meeting target |
| --- | --- | --- | --- |
| Bose-Hubbard | Lambda = -3, -1, +1, +3 | 3, 5, 7, 9 | 95/96 |
| BKC+Kerr | U/J = -0.5, -1 | 3, 5, 7 | 36/36 |
| JCH | J/g = 0.5, 1.5; delta/g = 0, 2 | 3, 5, 7, 9 | 96/96 |
| Molecule-cavity | D = 16, 32 | 3, 5, 7, 9 | 48/48 |

The coldest Lambda = +3, m = 9 Bose-Hubbard point is a nonconverged
654-gate checkpoint. Its target miss and stopping metadata are retained.

The molecular rank scan adds 78 selected cells through m = 100. It uses
reference updates and the target `max(0.1 * Delta F_rank, 1e-4 Eh)`.
Those settings differ from the four main scans.

The PF results printed in the paper predate the desktop PF update.
`PF/manuscript_scan/` and `PF/manuscript_correlations/` preserve the paper's
data. Use `pf_paper_d16` and `pf_paper_d32` for those jobs, or `pf_d16` and
`pf_d32` for the desktop version. Their maximum gate counts are 753/1031
and 892/1003, respectively. Each version retains its source and gate costs.

Source files are shared where their bytes match. `jobs/run.py` assembles the
chosen protocol under `runs/_source/` and verifies its hashes before use.
The [reproduction notes](docs/reproduction.md) identify the historical JCH
tournament rule and the source information available for each dataset.
