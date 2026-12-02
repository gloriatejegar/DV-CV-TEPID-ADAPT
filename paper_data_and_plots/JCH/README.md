# JCH results with Kerr and cross-Kerr gates

Updated 2 December 2026 from the four completed NERSC runs at source revision
`66af6ffa4f52939cbbc335bd6148faa8e264b02f`. This folder contains only these new
results. All 96 selected final circuits met their rank stopping targets.

| Case | J/g | delta/g | Job | Runtime | Targets met |
| --- | --- | --- | --- | --- | --- |
| jch_j05_d0 | 0.5 | 0 | 62378237 | 08:23:23 | 24/24 |
| jch_j15_d0 | 1.5 | 0 | 62370702 | 07:52:59 | 24/24 |
| jch_j05_d2 | 0.5 | 2 | 62370707 | 13:41:31 | 24/24 |
| jch_j15_d2 | 1.5 | 2 | 62370709 | 04:19:25 | 24/24 |

## Scientific conventions

The model has three periodic sites, Q=3, D=4, g=1, a complete 38-state fixed-Q
sector, ranks 3/5/7/9, and eta_rank=0.01. Each case has six geometrically spaced
inverse temperatures, with exact full-Gibbs ground-state populations of 5% and
90% at the endpoints. D=Q+1 contains the full sector, so there is no further
local photon-cutoff error within that sector.

The 24-member symmetry-preserving pool includes three local Kerr gates
`JCHK_i`, with generator n_i^2, and three cross-Kerr gates `JCHCK_i_j`, with
generator n_i n_j. It also includes the two red-sideband quadratures, two
beam-splitter quadratures, bosonic number rotations and qubit Z rotations.
Each pool operation has unit physical gate cost. Inclusion in the pool does
not require the optimizer to select a gate. In particular, the selected
J/g=1.5, delta/g=2 circuits use only JCHBSY and JCHRY.

These runs use raw initialization, joint spherical thermal weights, top-five
finite-angle screening with four starts, and independent three-strategy
tournaments. Both fixed physical-gate and ADAPT-addition caps are null. There
is no shared first-success growth ceiling. Routine optimization uses a
ten-gate window, with full reoptimization every ten gates and near the target;
BFGS allows 500 iterations with fixed gtol=1e-10. Selected final circuits
include inherited and accepted rescue gates; continuation-only extensions
and discarded candidates are not reported as selected circuits.

Energies and free energies use H'=H_JCH-omega_c*Q, in units of g. Keep rank
truncation error separate from circuit optimization error. Fidelity uses the
squared Uhlmann convention; state branches are compared with exact degenerate
energy eigenspaces. State-point relative errors concern mean energy; the
rho_m and rho_G endpoints concern free energy. Relative error denominators
are max(abs(exact reference),1e-12). Exact rank-m/full-Gibbs fidelity is
Z_m/Z_full, not its square.

## Contents

- `data/`: four full-precision portable plotting JSON exports, each with 24
  selected cells, the complete spectrum and 32 final-temperature accuracy
  points, plus source hashes and protocol metadata.
- `source_results/`: collected selected records, including the final ordered
  gates, angles, references, probabilities and diagnostics, with the original
  selected-results, state-accuracy and exact-curve CSV files, run manifests and
  LaTeX tables. Its provenance manifest includes scheduler accounting and
  SHA-256 hashes of the collected files and original NERSC winner/analysis
  records. Bulky continuation-only checkpoints and rescue histories are omitted.
- `gate_composition/`: reproducible gate counts and full-precision percentages
  for all cases, ranks, temperatures, endpoints and hopping groups. All eight
  families and all 24 pool entries are retained, including zeros. Percentages
  weight each occurrence by the pooled final gate count and sum to 100% before
  display rounding.
- `pdf/`: nine regenerated PDFs and matching PNG previews: four thermodynamics
  figures, two standalone free-energy panels, a two-case state-accuracy figure
  and two standalone accuracy panels.
- `validation.json`: numerical, provenance and PDF verification results.

The thermodynamics figures show free energy, mean energy, entropy and squared
full-Gibbs fidelity. Solid black curves are exact full-sector results; colored
dashed curves are exact rank-m results. Stars, circles and triangles denote
fresh starts, temperature continuation and rank continuation. Points are not
interpolated. The selected state-accuracy cases are (J/g,delta/g)=(0.5,0) and
(1.5,2), at beta*g=2.61696980 and 0.80663357. These illustrate contrasting
regimes, rather than a controlled change in one parameter. Filled squares
show infidelity, open circles show relative error, and a dashed separator
groups the two Gibbs-state endpoints. Both accuracy axes share log limits.

## Reproduce locally

Plotting requires Python, NumPy, Matplotlib and LaTeX with amssymb and dvipng.
Use `--no-tex` for Matplotlib mathtext. No optimizer or cluster is used.

```text
python assemble_data.py
python gate_composition/analyze_gate_composition.py --source-root source_results
python plot_four_panels.py --png-preview
python plot_four_panels.py --free-energy-only --case jch_j05_d0 --png-preview
python plot_four_panels.py --free-energy-only --case jch_j15_d2 --png-preview
python plot_state_accuracy.py --png-preview
python plot_state_accuracy.py --single-panels --png-preview
python validate_results.py
```

To regenerate only the gate reports from the adjacent frozen named circuits,
run `python gate_composition/analyze_gate_composition.py`. To rebuild plotting
exports from a different copy of these collected sources, pass
`assemble_data.py --source-root PATH`. The assembler verifies hashes and
reconstructs the exact Hamiltonian spectrum independently with NumPy.
The independent validator reconstructs all 96 saved circuits and checks their
energies, entropies, free energies, orthogonality, branch projectors and Gibbs
fidelities. At partially included degenerate rank boundaries it retains the
saved solver convention and checks the reported rank fidelity against the
original CSV, rather than choosing a new degenerate eigenbasis.
