# DV-CV-TEPID-ADAPT

New three-strategy cell tournaments use `first_converged_pool_plus50_parallel_v1`:
the first target-reaching circuit at G pool operations fixes the peer limit
at G+50. Count pool operations, including rescue blocks, separately from native
decomposition costs. Initializations run concurrently in production; unlimited
eligible rescue cycles remain enabled until an accuracy, peer-budget or genuine
numerical exit. See [the full protocol](docs/gradient_rescue_protocol.md).


New runs use [two-order gradient-drop rescue](docs/gradient_rescue_protocol.md) and
continuation checkpoints no deeper than iteration ten. Periodic full
reoptimization remains; the former target-proximity (2*tau) pass is removed.

Code and data for *Adaptive thermal-state preparation with qubits and qumodes*.
The calculations prepare thermal ensembles for Bose-Hubbard, the bosonic
Kitaev chain with Kerr interactions, Jaynes-Cummings-Hubbard, and H2 coupled
to a cavity mode through the Pauli-Fierz Hamiltonian.

## State representation and objective

For a chosen rank $m$, the code selects $m$ orthogonal reference states
$|c_k\rangle$ and applies the same circuit $U(\theta)$ to every state:

```math
\rho_m = \sum_{k=0}^{m-1} \mu_k |\psi_k\rangle\langle\psi_k|, \qquad |\psi_k\rangle = U(\theta)|c_k\rangle.
```

The probabilities satisfy $\mu_k \geq 0$ and $\sum_k \mu_k = 1$.
The optimizer minimizes the Helmholtz free energy at inverse temperature $\beta$:

```math
F(\mu,\theta) = \sum_{k=0}^{m-1} \mu_k\langle\psi_k|H|\psi_k\rangle + \frac{1}{\beta}\sum_{k=0}^{m-1} \mu_k\ln\mu_k.
```

Unitary evolution preserves branch orthogonality, so the entropy is
$S=-\sum_k\mu_k\ln\mu_k$. The simulator evolves the $m$ state vectors and
evaluates their energies. Circuit angles and probability parameters are
optimized together. Spherical coordinates enforce the probability constraints.
JAX evaluates the numerical objectives and gradients; SciPy runs BFGS.

## How a calculation runs

1. [jobs/run.py](jobs/run.py) reads a case from
   [jobs/cases.json](jobs/cases.json). The case supplies the model, driver
   arguments, environment settings, ranks, and expected temperatures.
2. The model driver constructs the Hamiltonian in its retained symmetry
   sector and defines the allowed gate pool. Exact diagonalization supplies
   reference thermodynamics and a six-point geometric temperature grid.
   The grid endpoints have exact ground-state populations of 5% and 90%.
3. A fresh candidate starts with an empty circuit. Reference configurations
   come from the model basis, and their diagonal Hamiltonian energies set
   the initial Boltzmann probabilities.
4. ADAPT evaluates the free-energy gradient for appending each eligible pool
   operation at identity. It screens the five highest-ranked operations.
   Each gets four local BFGS starts: identity and three random starts.
   These trials optimize the new operation's parameters with the existing
   circuit and probabilities held fixed. The trial with the lowest free
   energy supplies the next operation.
5. After an addition, BFGS jointly optimizes the probabilities and the last
   ten pool operations. A full circuit optimization follows ten new pool
   operations, and before rescue and reporting.
   Each BFGS invocation allows 500 iterations and uses gradient tolerance
   $10^{-10}$.
6. A three-order drop in the maximum pool-selection gradient must persist
   through three ordinary additions. After a confirming full pass/rescan,
   compare the model-specific structured block with ordinary ADAPT at equal
   final pool-operation count. Retain the lowest physical free energy, then
   require ten new ordinary additions before another comparison. A cycle's
   one-percent relative free-energy improvement resets consecutive failures.
   Five confirmed unsuccessful cycles stop; both branches must have finite
   full-pass gradient infinity norms <=$10^{-10}$ and convergence flags to
   count a failure. Exact diagonalization is not an input to these decisions.
7. The workflow saves each candidate, selects a winner for the temperature
   and rank, and exports the case's thermodynamic tables and figures.

## Temperature and rank continuation

A cell is one pair of inverse temperature and rank. Each cell compares its
available starting strategies:

- `fresh_start`: build a circuit from the model's reference configurations.
- `adaptive_temperature_continuation`: inherit a circuit from the preceding
  temperature at the same rank and reoptimize at the new temperature.
- `adaptive_rank_continuation`: inherit a circuit from the preceding rank at
  the same temperature, add reference branches, and initialize their weights.

The runner processes cells in dependency waves so both parent cells are
finished before their children start. The first cell has a fresh candidate;
interior cells have all three strategies. Candidates grow independently.

Continuation uses the parent's checkpoint at ADAPT iteration 10, or its last
available earlier checkpoint. If a parent meets the target before iteration
10, a separate extension prepares the continuation checkpoint. Its reported
result remains the state that met the target. Missing the accuracy target
does not request a deeper parent. Explicit or cached inherited states above
iteration ten are rejected.

Among candidates that meet the accuracy target, the winner has the fewest
counted gates, with free energy breaking ties. If none meet the target, the
winner has the lowest free energy.

## Accuracy and gate counts

Exact diagonalization gives the full Gibbs free energy $F_\mathrm{exact}$
and the minimum free energy attainable with rank $m$, $F_m^\star$.
The output separates two errors:

```math
\Delta F_\mathrm{opt}=F-F_m^\star, \qquad \Delta F_\mathrm{rank}=F_m^\star-F_\mathrm{exact}.
```

The main scans meet their preparation target when

```math
\Delta F_\mathrm{opt} \leq \max(0.01\,\Delta F_\mathrm{rank},10^{-10}).
```

The floor uses the model's energy unit. Gate and ADAPT-addition budgets are
unbounded in the paper grids. The saved `stopping_reason` identifies target
attainment, a genuine gradient/numerical exit, or an explicit diagnostic limit.
Rescue failures do not stop ADAPT; comparisons repeat after the ten-ordinary-
addition cooldown. See [the current protocol](docs/gradient_rescue_protocol.md).

Optimization windows and rescue comparisons count whole pool operations.
The reported `num_adapt_gates` uses the model's gate-cost map. For PF,
`PFBQ` costs 8 native gates, `PFAQ` costs 14, and `PFNU` costs 2.
The six-operation PF rescue block costs 27 native gates. Loading and
probability-preparation costs are recorded separately in the resource data.

## Models

- **Bose-Hubbard:** [bose_hubbard.py](code/models/bose_hubbard.py) configures
  three periodic sites and nine bosons in the complete 55-state sector.
  Cases `bh_m3`, `bh_m1`, `bh_p1`, and `bh_p3` use
  $\Lambda=-3,-1,+1,+3$. Each runs ranks 3, 5, 7, and 9. Energies use $J=1$.
- **BKC+Kerr:** [bkc_kerr.py](code/models/bkc_kerr.py) configures three
  periodic sites with local dimension $D=6$ in the 108-state even-parity
  sector. Pairing is $\Delta/J=0.5$ and chemical potential is $\mu/J=-3.5$.
  Cases `bkc_um05` and `bkc_um10` use $U/J=-0.5,-1$ and ranks 3, 5, and 7.
  The pool includes beam splitters, squeezing, phase rotations, Kerr, and
  cross-Kerr gates. Energies use $J=1$.
- **Jaynes-Cummings-Hubbard:**
  [jaynes_cummings_hubbard.py](code/models/jaynes_cummings_hubbard.py)
  configures three sites with total excitation $Q=3$ and local boson
  dimension $D=4$, giving a complete 38-state sector.
  Cases `jch_j05_d0`, `jch_j15_d0`, `jch_j05_d2`, and `jch_j15_d2`
  combine $J/g=0.5,1.5$ with $\delta/g=0,2$. Ranks are 3, 5, 7, and 9;
  $g=1$. The Hamiltonian subtracts the constant $\omega_c Q$.
  The 24-operator pool contains local number/qubit phases, red-sideband
  X/Y, all-pair beam-splitter X/Y, local Kerr, and all-pair cross-Kerr.
  Kerr and cross-Kerr each count once and preserve total excitation.
  The rescue block contains 12 operations. Candidates grow independently
  under the three continuation strategies.
- **Pauli-Fierz:** [pauli_fierz.py](code/models/pauli_fierz.py) configures
  H2 in STO-3G at bond length 0.74 Angstrom, coupling $\lambda=0.25$,
  and cavity frequency $\omega=1$ Hartree. Cases `pf_d16` and `pf_d32`
  retain 16 and 32 photon levels, giving dimensions 64 and 128 in the
  full $N_e=2$, $S_z=0$ electronic sector. Ranks are 3, 5, 7, and 9.

## Code layout

- [code/models/](code/models/) contains the four model entry points and their
  calculation settings.
- [code/core/tepid_ho_optimization.py](code/core/tepid_ho_optimization.py)
  implements `TEPIDGenericAdaptOptimizer`, the shared ADAPT, BFGS, and rescue loop.
- [code/core/tepid_ho_ansatz.py](code/core/tepid_ho_ansatz.py) applies gates to
  the reference ensemble and maps probability parameters to weights.
  [gates_opt.py](code/core/gates_opt.py) and
  [gate_pools.py](code/core/gate_pools.py) define gate implementations and pools.
- [code/core/tepid_sector.py](code/core/tepid_sector.py),
  [tepid_jaynes_cummings.py](code/core/tepid_jaynes_cummings.py), and
  [tepid_pauli_fierz.py](code/core/tepid_pauli_fierz.py) provide sector and
  model operators. The BH and BKC calculation helpers build their Hamiltonians
  and run their candidate workflows.
- [code/core/tepid_continuation.py](code/core/tepid_continuation.py),
  [tepid_tournament_coordination.py](code/core/tepid_tournament_coordination.py),
  and [tepid_checkpoint.py](code/core/tepid_checkpoint.py) handle inherited
  states, winner selection, and optimizer restart records. PF reuses the
  candidate workflow defined in the JCH entry point.
- [jobs/](jobs/) contains the case runner, model checks, saved-data replay,
  small calculation tests, and Slurm launchers.
- [paper_data_and_plots/](paper_data_and_plots/) contains numerical exports,
  saved circuits, correlation data, plotting scripts, and PDFs.
- [docs/reproduction.md](docs/reproduction.md) maps datasets to paper figures
  and tables.
- `runs/` holds generated calculations, logs, and reproduced plots.

## Install and run

Use Python 3.12. From the repository root, create an environment and install
the numerical dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\Activate.ps1`.

List cases, check a model against its saved spectrum and temperature grid,
then run a full case:

```bash
python jobs/run.py list
python jobs/check_case.py bh_m3
python jobs/run.py run bh_m3
```

The BH example runs 24 cells: six temperatures crossed with four ranks.
Inspect completed cells or rebuild their aggregate outputs with:

```bash
python jobs/run.py status bh_m3
python jobs/run.py aggregate bh_m3
```

The runner enables 64-bit JAX calculations and runs one candidate process at
a time by default. Its command help lists controls for concurrent workers,
Slurm steps, output directories, and printing the planned commands:

```bash
python jobs/run.py -h
```

### Output files

Calculations go under `runs/final/CASE/`:

- `reproduction_identity.json` records the case settings, code fingerprint,
  and numerical environment.
- `logs/` contains a log for each candidate, cell finalization, and aggregation.
- `cells/` contains strategy JSON files and a selected `winner.json` per cell.
  Cell folder names encode the rank and either the temperature index or beta.
- Aggregate CSV, JSON, and figure files collect the selected cell results.

Candidate and winner records include `selected_gates`, `theta_params`,
`weight_params`, `mu`, `energy`, `entropy`, `free_energy`, and
`num_adapt_gates`. The fields `circuit_optimization_gap`, `rank_truncation_gap`,
and `rank_error_stop_threshold` describe the accuracy test.
`reported_state` freezes the reported circuit; `continuation_checkpoint`
stores the state prepared for child calculations.

Repeating the run command reuses completed records. Code, case settings,
and the numerical environment must match the run identity. Use a separate
output directory for each configuration.

### Cluster jobs

Activate the numerical environment, set the cluster account and partition,
and submit a case from the repository root:

```bash
export SBATCH_ACCOUNT=ACCOUNT
export SBATCH_PARTITION=PARTITION
export TEPID_PYTHON=/path/to/environment/bin/python
export TEPID_WORK_DIR=/path/to/results
sbatch jobs/paper_cpu.slurm bh_m3
```

The template requests one node, 8 CPUs, all node memory, and 48 hours.
Set its resource directives for the cluster allocation. Run from a committed
snapshot and keep that source fixed for the duration of the job.

## Saved data and figures

Install `requirements-plot.txt` to check and plot the saved datasets.
Article plots use LaTeX, amsmath, amssymb, dvipng, and Computer Modern.

```bash
python jobs/reproduce.py verify
python jobs/reproduce.py plots
python jobs/reproduce.py correlations
python jobs/reproduce.py cutoffs
```

The replay command copies the data into `runs/reproduction/` before writing
outputs. `plots` rebuilds figures from saved exports. `correlations` replays
the saved BH circuits and verifies the PF correlation curves. `cutoffs`
assembles the cutoff and resource comparisons from their bundled records.

Under `paper_data_and_plots/`, the PF thermodynamics datasets are in
`PF/manuscript_scan/` and `PF/Section V/`. Dipole correlation datasets are in
`PF/manuscript_correlations/` and `PF/Electronic dipole autocorrelation/`.
The rank scan is in `PF/rank_scan/`. For the current Desktop dipole figures,
use the matching generated table in
[PF/Electronic dipole autocorrelation/correlation_error_table.tex](paper_data_and_plots/PF/Electronic%20dipole%20autocorrelation/correlation_error_table.tex).
The earlier manuscript curves and their own table remain separate. The
[PF source comparison](paper_data_and_plots/PF/README.md) identifies both
frozen sources and documents table regeneration with standard Python.
Dataset descriptions and figure mapping are in
[docs/reproduction.md](docs/reproduction.md).

The saved BH result at the coldest temperature for $\Lambda=+3$, $m=9$
misses its preparation target.

## Bounded model checks

[jobs/smoke.py](jobs/smoke.py) runs one rank-3 cell for `bh`, `bkc_kerr`,
`jch`, or `pf` at the paper system sizes. BH, BKC+Kerr, and JCH use the
first temperature; PF uses the last temperature with continuation disabled.
The tests allow 12 gates for BH, BKC+Kerr, and JCH, and 14 native gates for PF.
They check the model spectrum and grid, optimize and finalize a cell, then
replay its saved circuit to verify probabilities, thermodynamics, gate counts,
and branch orthogonality. Reports are written under `runs/smoke/`.
The checks validate execution and circuit replay. Each calculation stops at
the accuracy target or its diagnostic gate bound.

```bash
python jobs/smoke.py -h
```

[jobs/nersc_smoke.slurm](jobs/nersc_smoke.slurm) runs the same bounded test on
a NERSC Perlmutter CPU node with 16 CPUs and a 30-minute debug allocation.
It takes the model name and reads `TEPID_REPO`, `TEPID_REVISION`, and
`TEPID_WORK_DIR` from the submission environment. The source snapshot contains
a `SOURCE_REVISION` marker and a `SOURCE_SHA256SUMS` manifest covering every
tracked file; the batch script verifies them before starting Python. It uses
the `pytorch/2.6.0-1` module's Python environment with CPU JAX and 64-bit arithmetic.
Set the account and QoS for your allocation before submission:

```bash
export TEPID_REPO=/path/to/immutable/snapshot
export TEPID_REVISION=FULL_GIT_REVISION
export TEPID_WORK_DIR=/path/to/fresh/checks
sbatch jobs/nersc_smoke.slurm bh
```

Submit separately for `bkc_kerr`, `jch`, and `pf`. See
[docs/reproduction.md](docs/reproduction.md) for source staging and data provenance.

[Validation results](docs/validation_20261202.json) include the four successful
NERSC model checks, numerical replay reports, environment details, and
figure-reproduction checks.
