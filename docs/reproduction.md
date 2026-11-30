# Reproduction notes

## Figures and tables

Figure numbers refer to the 30 November 2026 manuscript supplied with this task.

| Paper content | Saved inputs and plots | Scientific jobs |
| --- | --- | --- |
| Table I, BH and BKC+Kerr gate percentages | `BH/data/gate_pool_percentages.json`, `BKC+Kerr/data/gate_pool_percentages.json` | Four BH grids, two BKC grids |
| Table I, JCH gate percentages | `JCH/gate_composition/` | Four JCH grids |
| Table I and Table X, PF gate resources | `PF/Cutoff and resource checks/` | `pf_d16`, `pf_d32` |
| Figures 4-5, Table III | `BH/` | `bh_m3`, `bh_m1`, `bh_p1`, `bh_p3` |
| Figure 6, Table IV | `BKC+Kerr/` | `bkc_um05`, `bkc_um10` |
| Figure 7, Table V | `JCH/` | `jch_j05_d0`, `jch_j15_d0`, `jch_j05_d2`, `jch_j15_d2` |
| Figure 8, Table VI | `PF/manuscript_scan/` | `pf_paper_d16`, `pf_paper_d32` |
| Updated desktop PF thermodynamics | `PF/Section V/` | `pf_d16`, `pf_d32` |
| Figure 9 | `PF/rank_scan/` | `pf_rank_scan` |
| Figures 10-11, Table VII | `BH/Density and current autocorrelations/` | Saved-state post-processing |
| Figures 12-13, Table VIII | `PF/manuscript_correlations/` | Saved-state post-processing |
| Updated desktop PF correlations | `PF/Electronic dipole autocorrelation/` | Saved-state post-processing |
| Figure 15 | `BKC+Kerr/Cutoff checks/` | Exact finite-cutoff post-processing |
| Figure 16 | `PF/Cutoff and resource checks/` | Exact finite-cutoff post-processing |

Paths in this table are relative to `paper_data_and_plots/`. Figure 14 and
OTOC calculations are excluded at the author's request. Figures 1-3 are
method and loading diagrams rather than numerical jobs.

The data directory also preserves the supplied single-panel PDFs, imaginary
correlation plots, resource checks, and gate-composition exports. The original
desktop scripts and data are copied byte for byte. Some one-time import scripts
retain their original workstation defaults. The commands under `jobs/` use the
bundled inputs and write to a separate working copy.

## Source selection

| Profile | Source revision in CV_TEPID_ADAPT | Use |
| --- | --- | --- |
| `bh_weak` | `1760d2b3d6823a6428748f8b098b32774d49dae1` | Lambda = -1, +1 |
| `bh_strong` | `e8d56feed1388a58f12daf66f1c8460d2d1a7de2` | Lambda = -3, +3 |
| `bkc_kerr` | `d52822381348bffd6ceb4623d70cc18ef6cd44ee` | Capped D=6, fixed-BFGS protocol |
| `jch` | `24727ee0fa59c7c07df9633c1f8ec5398223996f` | Historical uncapped four-case scan |
| `pf` | `c8835ed123d15da8f672cf04845dcb782984ca06` | D=16 and D=32 scans |
| `pf_manuscript` | `5e03da7b7241bddcca0d340a4075b25c3a6aafb2` | PF data printed in the manuscript |

BH, JCH, and PF revisions come from the supplied result metadata. The BKC
plotting exports omit the original job's Git revision. The retained BKC source
matches their v18 protocol, 250-gate cap, exact spectra, and temperature grids.
Its revision is the reproduction source, not a claimed original job identity.

The rank extension comes from
`results/molecule_cavity_rank_scan_2026-11-13/` in upstream revision
`477ec2a506a18c85d85f58b4d7d53a2b54d1299f`. It uses the PF source above.
The four extension modules are retained unchanged. Its recorded library
versions are JAX/JAXlib 0.11.0, NumPy 2.2.6, and SciPy 1.16.3.

`provenance/source_files.json` lists every retained module, its original path,
revision, storage path, and SHA-256. The set is the transitive local-import
closure of each paper driver. A few plotting and initialization modules remain
because the scientific drivers import them. Unrelated experiment entry points,
cluster maintenance scripts, exploratory studies, caches, and restart archives
are omitted. Matching modules are stored once under `src/common/`; changed
versions are under `src/protocols/`. Run the assembled profile through `jobs/`.

New run identities describe this extracted source set. The rank extension's
source fingerprint changes when unrelated upstream modules are omitted.
Do not use this checkout to resume original process checkpoints. Compact saved
states remain usable for the included replay checks.

The paper PF exports were recovered from the archived workspace reports
`output/pdf/pf_result_figures_20261026` and `output/pdf/pf_correlations_20261026`.
They match the printed 753/1031 maximum gate counts and Table VIII's
preparation errors. Their original hashes and paths are recorded in
`provenance/manuscript_pf.json`. Plotting and replay reuse the supplied desktop
scripts in the generated working directory. No duplicate solver is introduced.

## Numerical settings

The main scans use six geometric temperatures spanning exact ground-state
populations of 5% to 90%, joint spherical probabilities, top-five candidate
screening with four local starts, and BFGS with a 500-iteration limit and
gradient tolerance 1e-10. The preparation target is
`max(0.01 * Delta F_rank, 1e-10)` in the model's energy unit.

BH has three periodic sites, nine bosons, and a complete 55-state sector.
Negative Lambda denotes repulsion. BKC+Kerr has three periodic sites, D=6,
even parity, Delta/J=0.5, and mu/J=-3.5. Its sector has 108 states.
JCH uses three qubits and three modes, Q=3, D=4, g=1, and a complete
38-state sector. PF uses H2/STO-3G at 0.74 Angstrom, lambda=0.25,
omega=1 Eh, and the full Ne=2, Sz=0 sector of dimension 4D.

The BKC study has a 250-gate cap. BH, JCH, and updated desktop PF grids have null fixed
architecture budgets. JCH retains the historical shared first-success gate
ceiling among candidates. It is not the later independent-strategy protocol.
Within that historical policy, process scheduling can affect when the shared
ceiling is published. The worker count is therefore recorded in run logs and
should be retained when comparing fresh trajectories.

BH, BKC, and JCH retain gate-count optimization and rescue units from their
source revisions. PF uses whole pool operations for optimization windows and
rescue matching, with separate native resource counts: PFBQ=8, PFAQ=14,
PFNU=2, and rescue=27. Loading and probability preparation are additional costs.

The manuscript PF source has no fixed native-gate cap, retains a 500-addition
main budget and the shared first-success ceiling, and uses native-cost
optimization/rescue units. Its original resource map is PFBQ=16, PFAQ=22,
and rescue=43. Those are the costs attached to the paper's 753/1031 counts.
The supplied manuscript's Table X instead uses the later 8/14/27 convention.
This repository preserves both recorded studies without relabeling old counts.
The desktop PF source uses independent strategies, null architecture budgets,
pool-operation optimization/rescue units, and the 8/14/27 native convention.

The rank scan uses reference updates selected from diagonal branch-energy
expectations and target `max(0.1 * Delta F_rank, 1e-4 Eh)`. It retains all
13 ranks in its records, while Figure 9 displays nine. The manuscript's
description of a 10% target omits this absolute floor and reference update.

## Running grids

`jobs/run.py` creates temperature/rank dependency waves, runs each applicable
candidate, finalizes cells, and aggregates the grid. One worker is the default.
Each scientific candidate retains four local screening starts. To run separate
candidate processes concurrently inside a Slurm allocation:

```bash
python jobs/run.py run pf_d32 --workers 2 --slurm-steps \
  --cpus-per-worker 8 --memory-per-worker 48G --work-dir /scratch/tepid-run
```

Size the parent allocation for all concurrent steps and the coordinator.
The memory option is a scheduler resource limit, not an architecture cap.
Choose a new work directory for a changed source, runtime, or numerical setting.
The runner never submits or cancels allocations. The supplied batch template
runs one candidate at a time within an allocation.

Status and aggregation use the same case settings:

```bash
python jobs/run.py status pf_d32
python jobs/run.py aggregate pf_d32
```

For the rank scan, the original driver enforces NERSC compute-node execution.
Its small local control uses D=4 and ranks 3 and 5:

```bash
python jobs/run.py prepare pf_rank_scan
python runs/_source/rank_extension/experiments/pf_reference_tournament.py status \
  --source runs/_source/pf --output runs/rank_smoke --cutoff 4 --ranks 3 5 --smoke
```

The rank-smoke directory is a separate diagnostic and cannot resume the D=32
paper grid.

## Validation and limits

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python jobs/reproduce.py verify
```

Tests check source and data hashes, dependency coverage, grid ordering, exact
spectra, thermal-population endpoints, symmetry conservation, and PF resource
counts. The saved-data verification replays correlations, cutoff/resource
checks, and all 78 rank-scan winners.

These checks do not rerun the long ADAPT tournaments. Floating-point libraries,
backend, worker timing, and stopping tolerances can change a fresh optimization
trajectory. The saved exports and source identities define the reported
results. Library versions absent from the original exports are not inferred.

The coldest attractive BH m=9 result remains a target miss. Its rescue branches
had zero optimization steps with gradients above tolerance, so the observed
stall does not certify an automatic plateau stop. The original cancellation
and incomplete-tournament metadata remain in the supplied data.

Thermal rank, variational preparation, and local Fock cutoff are separate
errors. BH and JCH represent their complete conserved sectors. BKC and PF
need cutoff checks. Correlations use exact Hamiltonian evolution of frozen
prepared states. Hardware noise, finite shots, and evolution-synthesis error
are outside these tests.
