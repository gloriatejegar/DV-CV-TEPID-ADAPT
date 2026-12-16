# Reproduction notes

## Current rescue protocol - 16 December 2026

New calculations use gradient_drop_relative_progress_v6_bfgs1em10 and
continuation_max10_no_deeper_v1. See gradient_rescue_protocol.md for the
three-order gradient drop persisting through three ordinary additions,
fixed ten-addition cooldown, one-percent relative-F success reset and five
quality-confirmed consecutive failures. Rescue decisions do not use exact
spectra or truncation errors. Keep the best circuit, including sub-one-percent
improvements. Inherit only a genuine iteration-ten or earlier checkpoint;
deeper-parent extensions and explicit/cached deeper requests are disabled.
The two repositories' optimizer/controller implementations are identical.
Supplied paper datasets remain historical and are not relabeled as v6 runs.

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

## Target-proximity full passes removed - 15 December 2026

Current code includes no_near_target_full_v1. Routine append optimization
never schedules an extra full pass from proximity to the rank target (the
former 2*tau rule). The recent-ten window, ten-pool-operation periodic full
passes, explicit rescue/comparison/reporting full passes and BFGS settings
remain. The retired near_rank_target_factor field accepts only 0 (disabled).
Nonzero requests are rejected. Supplied results retain their original
policies; new protocols differ and must not resume older-policy records.
This change does not implement the separately discussed gradient-drop rescue
or alter cluster deployments.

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

Current cycles use physical relative progress, r_i=(F_previous-F_retained)/
abs(F_previous), across cooldown plus comparison. Only r_i>=.01 resets the
failure counter. A smaller reduction requires valid ordinary and structured
branches, both with full-pass convergence flags and finite gradient infinity
norms <=1e-10, to count a failure. Incomplete quality remains inconclusive.
The separate benchmark rank target has priority. BFGS remains 500 iterations/
gtol=1e-10. New protocol identities reject older restart state, and supplied
datasets retain their original numerical values and saved policies.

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
| Earlier PF correlation figures and table | `PF/manuscript_correlations/` |
| Figure 15 | `BKC+Kerr/Cutoff checks/` |
| Figure 16 and PF resources | `PF/Cutoff and resource checks/` |
| Updated desktop PF thermodynamics | `PF/Section V/` |
| Current Desktop PF correlations and corrected error table | `PF/Electronic dipole autocorrelation/` |

Gate composition is in the BH/BKC data exports, `JCH/gate_composition/`,
and the PF resource checks. Figure 14 and OTOCs are excluded at the author's
request. Figures 1-3 are method/loading diagrams.

The JCH bundle matches the 2 December Desktop collection: 96 selected
circuits from jobs 62378237, 62370702, 62370707 and 62370709 at source
`66af6ffa4f52939cbbc335bd6148faa8e264b02f`, including local Kerr and cross-Kerr.
Its local `source_results/` and SHA-256 manifests support rebuilding the
plotting exports and independently replaying every selected circuit.

Saved data retain their original metadata and numerical values. The paper PF
and later desktop PF results differ, so both are retained as datasets. The
older paper counts used a different native convention. The BH coldest +3,
m=9 checkpoint remains a target miss. These records are not relabeled as
results of the current code.

## PF dipole table consistency

The current Desktop PF figures use source `c8835ed` and m=9 native counts
457/1003. Their preparation maxima are 0.019636467724442% and
0.000150007928117869%; their total maxima are 0.398589863720248% and
0.00166790843263459%. Use the adjacent `correlation_error_table.tex` and
update prose to the same values (0.40% and 0.0017% total, at two significant
figures). The earlier `5e03da7` curves have preparation maxima 0.045% and
0.00052% when rounded; those entries belong only to `manuscript_correlations/`.

Each bundle now includes a generated table and a JSON record of all unrounded
maximum/RMS percentages, normalization, source identity and input hashes.
From the repository root, run:

```text
python paper_data_and_plots/PF/reproduce_correlation_table.py --all
python paper_data_and_plots/PF/reproduce_correlation_table.py --all --check
```

The standard-library generator reads all 2001 complex samples per m=9 state
and validates the exported CSV/JSON metrics before writing. It does not
optimize or infer RMS errors from the appearance of a PDF. `jobs/reproduce.py`
checks both tables during verification and correlation replay, and regenerates
them during plot reproduction. Dataset source revisions and original figures
are preserved; historical table entries are never relabeled as later results.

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
the saved datasets still support their own checks. Workstation-only BH/BKC/PF
import scripts have been removed;
their portable full-precision plotting inputs are already bundled. No sibling
checkout, Desktop folder or cluster access is needed for saved-data reproduction.

The current implementation can rerun the physical calculations, but changed
optimization policies can change the selected circuits and gate counts.
Replotting the saved data reproduces the historical figures. Long production
tournaments were not repeated during this repository cleanup.

## NERSC bounded checks

Use a committed snapshot of this repository. From a Git checkout on NERSC,
archive the desired revision into a new directory and create these markers
before submitting `jobs/nersc_smoke.slurm`:

```bash
revision=$(git rev-parse HEAD)
snapshot=/pscratch/sd/g/$USER/dv-cv-tepid-$revision
mkdir "$snapshot"
git archive "$revision" | tar -x -C "$snapshot"
printf '%s\n' "$revision" > "$snapshot/SOURCE_REVISION"
git ls-tree -r --name-only "$revision" | while IFS= read -r path; do
  (cd "$snapshot" && sha256sum "$path")
done > "$snapshot/SOURCE_SHA256SUMS"
```

Set `TEPID_REPO` to that snapshot, `TEPID_REVISION` to the full revision, and
`TEPID_WORK_DIR` to a new output directory. Check one rank-3 cell per model:
BH Lambda=-1, BKC U/J=-0.5, JCH J/g=0.5 and delta/g=0, and PF D=16.
All retain paper system sizes and BFGS settings. Diagnostic gate bounds
limit cost; passing verifies real optimization and saved-circuit replay,
not convergence of an uncapped manuscript grid. Existing jobs, source
snapshots and results are not modified.

## Completed checks - 2 December 2026

The numerical code at GitHub commit
`7f01905db24b20634da4f20fb4b19c836adb85c2` passed all four Perlmutter checks.
Each used rank 3, CPU JAX with 64-bit arithmetic, and the standard paper
Hamiltonian, sector, screening and BFGS settings. Every tracked source file
was checked against its SHA-256 before execution. Outputs are separate from
the immutable source and manuscript datasets.

| Model and parameters | Job | Compute time | Final gates | Outcome |
| --- | --- | --- | --- | --- |
| BH, Lambda=-1, beta*J=0.0598000699 | 62453400 | 1 min 12 s | 2 | Passed; rank target met |
| BKC+Kerr, U/J=-0.5, beta*J=0.0687763496 | 62453401 | 2 min 1 s | 12 | Passed; diagnostic gate bound |
| JCH, J/g=0.5, delta/g=0, beta*g=0.1482667844 | 62453405 | 38 s | 12 | Passed; diagnostic gate bound |
| PF, D=16, beta*Eh=4.4360679261 | 62453407 | 29 s | 14 native | Passed; diagnostic gate bound |

All four jobs completed with exit code 0. Saved-circuit replay reproduced
free energies exactly; maximum branch-orthogonality residual was 4.45e-16.
Validation of that earlier snapshot passed 113 tests, all saved-data verifiers,
complete LaTeX plot generation, BH/PF correlation replay, and BKC/PF cutoff
reconstruction.
The 71 resulting PDFs were rendered and visually inspected, including the
nine refreshed JCH PDFs. The known saved BH +3, m=9 target miss is preserved.
The optional test suite and its developer dependencies were subsequently
removed from the reproduction repository. The historical validation record
continues to identify the snapshot on which those tests ran.

[validation_20261202.json](validation_20261202.json) records full precision,
source hashes, runtime versions, model/spectrum checks, gate bounds and
scheduler receipts. These short checks establish execution and replay at
the chosen points. They do not replace uncapped manuscript-grid convergence
tests or relabel historical results with current optimization settings.
