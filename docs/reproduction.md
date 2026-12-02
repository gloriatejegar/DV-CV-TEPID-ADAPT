# Reproduction notes

## One implementation per model

`code/models/` contains four entry points: Bose-Hubbard, BKC+Kerr,
Jaynes-Cummings-Hubbard, and Pauli-Fierz. Shared numerical code and workflow
helpers are in `code/core/`. The implementation comes from the final
production code in CV_TEPID_ADAPT revision
`477ec2a506a18c85d85f58b4d7d53a2b54d1299f`.

The original import paths were adjusted to this layout. The BKC rank-profile
wrapper was folded into its model entry point. The PF rank extension is an
option of the same PF entry point and uses the same backend. Historical
implementations and the source-catalog assembly layer have been removed.

## Current calculation settings

The main grids use six geometric temperatures spanning exact ground-state
populations of 5% to 90%, joint spherical probabilities, top-five screening
with four local starts, and BFGS with 500 iterations and gradient tolerance
1e-10 per invocation. Their preparation target is
`max(0.01 * Delta F_rank, 1e-10)` in the model's energy unit.

- BH: three periodic sites, nine bosons, complete 55-state sector,
  Lambda = -3, -1, +1, +3, and ranks 3, 5, 7, 9.
- BKC+Kerr: three periodic sites, D=6, even parity, Delta/J=0.5,
  mu/J=-3.5, U/J=-0.5 or -1, and ranks 3, 5, 7.
- JCH: three qubits and modes, Q=3, D=4, g=1, a complete 38-state sector,
  J/g=0.5 or 1.5, delta/g=0 or 2, and ranks 3, 5, 7, 9.
- PF: H2/STO-3G at 0.74 Angstrom, lambda=0.25, omega=1 Eh,
  D=16 or 32, the full Ne=2, Sz=0 sector, and ranks 3, 5, 7, 9.

The current code uses independent strategy trajectories, null fixed gate and
main-addition budgets, pool-operation optimization windows and rescue
comparisons, and the current PF native costs PFBQ=8, PFAQ=14, PFNU=2,
and rescue=27. Loading and probability preparation are additional costs.

New runs use best_equal_pool_operation_rate_v4. Full optimization of the
ordinary and structured comparison branches is attempted, but meeting the
BFGS gradient tolerance is not an additional condition for a progress-rate
plateau. Keep finite valid branches, target priority, best-incumbent retention,
the two-window 1% trigger and the rate/no-acceleration numerical checks.
Gradient-quality diagnostics remain available; the quality-driven retry path
is removed. BFGS settings are unchanged. V3 optimizer restart state is
incompatible with v4, and the supplied paper data retain their saved policies.

The rank-100 PF scan enables reference updates with target
`max(0.1 * Delta F_rank, 1e-4 Eh)`. This is a calculation option on the
same PF backend, not a separate implementation.

## Figure mapping

Paths below are relative to `paper_data_and_plots/`.

| Paper content | Saved results |
| --- | --- |
| Figures 4-5, Table III | `BH/` |
| Figure 6, Table IV | `BKC+Kerr/` |
| Figure 7, Table V | `JCH/` |
| Figure 8, Table VI | `PF/manuscript_scan/` |
| Figure 9 | `PF/rank_scan/` |
| Figures 10-11, Table VII | `BH/Density and current autocorrelations/` |
| Figures 12-13, Table VIII | `PF/manuscript_correlations/` |
| Figure 15 | `BKC+Kerr/Cutoff checks/` |
| Figure 16 and PF resources | `PF/Cutoff and resource checks/` |
| Updated desktop PF thermodynamics | `PF/Section V/` |
| Updated desktop PF correlations | `PF/Electronic dipole autocorrelation/` |

Gate composition is in the BH/BKC data exports, `JCH/gate_composition/`,
and the PF resource checks. Figure 14 and OTOCs are excluded at the author's
request. Figures 1-3 are method/loading diagrams.

Saved data retain their original metadata and numerical values. The paper PF
and later desktop PF results differ, so both are retained as datasets. The
older paper counts used a different native convention. The BH coldest +3,
m=9 checkpoint remains a target miss. These records are not relabeled as
results of the current code.

## Commands

```bash
python jobs/run.py list
python jobs/run.py run pf_d32 --dry-run
python jobs/run.py status pf_d32
python jobs/run.py aggregate pf_d32
```

For concurrent candidates inside a Slurm allocation:

```bash
python jobs/run.py run pf_d32 --workers 2 --slurm-steps \
  --cpus-per-worker 8 --memory-per-worker 48G --work-dir /scratch/tepid-run
```

Size the allocation for the workers and coordinator. Memory is a scheduler
resource limit, not a gate cap. The runner does not submit allocations.
Use a new work directory when code, numerical settings, or libraries change.
The default `runs/final/` is separate from the former versioned-run outputs.

For the small local PF reference-update control:

```bash
python code/models/pauli_fierz.py --reference-updates status \
  --output runs/rank_smoke --cutoff 4 --ranks 3 5 --smoke
```

`jobs/reproduce.py` verifies and plots the saved results in a working copy.
It does not need the former provenance folder. Bundle manifests embedded in
the saved datasets still support their own checks. Some original one-time
import scripts retain workstation defaults; use the `jobs/` commands for
the bundled data.

The current implementation can rerun the physical calculations, but changed
optimization policies can change the selected circuits and gate counts.
Replotting the saved data reproduces the historical figures. Long production
tournaments were not repeated during this repository cleanup.
