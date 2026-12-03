# BKC+Kerr result figures

This bundle contains three article-sized vector PDFs for the completed raw-initialization BKC+Kerr scans:

| PDF | Content |
| --- | --- |
| `pdf/bkc_kerr_um05_four_panel.pdf` | Thermodynamics at U/J = -0.5 (SeaWulf 2264193; 18/18 cells met target) |
| `pdf/bkc_kerr_um10_four_panel.pdf` | Thermodynamics at U/J = -1.0 (SeaWulf 2264194; 18/18 cells met target) |
| `pdf/bkc_kerr_state_accuracy_um05_um10.pdf` | Final-temperature branch and Gibbs-state accuracy for both interactions |

The state-accuracy PDF keeps the supplied data and visual style, with `(a)` and `(b)` moved just above the upper-left corner of their respective panels. The thermodynamics PDFs use the same outside-upper-left placement for `(a)`-`(d)`.

`data/bkc_kerr_um05.json` and `data/bkc_kerr_um10.json` are validated plotting exports, one per run. Each includes the finite-sector eigenvalues, all 18 selected cell observables, strategy markers, gate counts, convergence status, final-temperature state-accuracy points, and source-file SHA-256 hashes. These are **derived exports**, not original optimizer checkpoints or raw `winner.json` records. Selected-cell free energies come from the unrounded summary CSV; energy, entropy, and fidelity were rounded to nine decimals in the source observables CSV.

With NumPy, Matplotlib, and LaTeX (including `amssymb`) installed, regenerate the PDFs using only the adjacent JSON data:

```text
python plot_four_panels.py
python plot_state_accuracy.py
```

The validated JSON exports are bundled inputs with their original source hashes. Neither plotting script needs external source files, runs an optimization or accesses SeaWulf. The exact full-sector curves refer to the even-parity, finite-`D=6` computational sector; they do not by themselves establish cutoff convergence.

<!-- BEGIN BKC+KERR GATE POOL PERCENTAGES -->
## Final-circuit gate percentages

The weak and strong interaction scans are U/J = -0.5 and -1.0, respectively.
Each contains 18 selected final circuits: ranks 3, 5, and 7 at six temperatures.
Each percentage divides a gate count by the total number of physical gates
across those selected circuits. Longer circuits therefore contribute more gates.

| Gate family | Weak: -0.5 | Strong: -1.0 |
| --- | ---: | ---: |
| BSU (Beam splitter) | 277 (18.62%) | 285 (19.76%) |
| S2U (Two-mode squeezer) | 369 (24.80%) | 351 (24.34%) |
| SU (Single-mode squeezer) | 353 (23.72%) | 331 (22.95%) |
| R (Rotation) | 85 (5.71%) | 77 (5.34%) |
| K (Local Kerr) | 186 (12.50%) | 181 (12.55%) |
| CK (Cross-Kerr) | 218 (14.65%) | 217 (15.05%) |
| **Total physical gates** | **1,488** | **1,442** |

Sites are numbered from zero. Pair labels are unordered pairs written in
ascending order. The percentages in the next table use the same denominators
as the family table.

| Pool operator | Weak count | Weak share | Strong count | Strong share |
| --- | ---: | ---: | ---: | ---: |
| BSU_0_1 | 84 | 5.65% | 81 | 5.62% |
| BSU_0_2 | 99 | 6.65% | 96 | 6.66% |
| BSU_1_2 | 94 | 6.32% | 108 | 7.49% |
| S2U_0_1 | 125 | 8.40% | 121 | 8.39% |
| S2U_0_2 | 121 | 8.13% | 117 | 8.11% |
| S2U_1_2 | 123 | 8.27% | 113 | 7.84% |
| SU_0 | 117 | 7.86% | 109 | 7.56% |
| SU_1 | 122 | 8.20% | 117 | 8.11% |
| SU_2 | 114 | 7.66% | 105 | 7.28% |
| R_0 | 29 | 1.95% | 23 | 1.60% |
| R_1 | 33 | 2.22% | 26 | 1.80% |
| R_2 | 23 | 1.55% | 28 | 1.94% |
| K_0 | 64 | 4.30% | 61 | 4.23% |
| K_1 | 65 | 4.37% | 62 | 4.30% |
| K_2 | 57 | 3.83% | 58 | 4.02% |
| CK_0_1 | 77 | 5.17% | 76 | 5.27% |
| CK_0_2 | 68 | 4.57% | 70 | 4.85% |
| CK_1_2 | 73 | 4.91% | 71 | 4.92% |

Each selected circuit is counted once. Gates inherited through continuation
and gates retained from accepted rescue blocks are included. Initial reference
and probability loading, discarded candidates, and trial gates are excluded.
Every saved BKC+Kerr pool operation counts as one physical gate, including
two-parameter BSU and S2U operations. Display percentages are rounded.

`data/gate_pool_percentages.json` contains the integer counts, full-precision
percentages, counting rules, SeaWulf job IDs, and raw-result provenance.
The counts come from the `selected_gates` sequences in all 36 SeaWulf
`winner.json` files for jobs 2264193 and 2264194; the gate totals match
the summed `num_physical_gates` in the adjacent plotting exports.
The `cells` array now also gives the exact family/operator counts for every
selected circuit. `data/selected_final_circuits.json` preserves all 36 original
ordered gate lists, full-precision angles, source revisions, protocols and
winner-file SHA-256 hashes, recovered from the historical SeaWulf runs on
3 December 2026. Run `python analyze_gate_composition.py` to rebuild the
per-circuit counts and verify that they reproduce the existing pooled results.
This is local postprocessing and does not run an optimization.

For the main-text case U/J=-1, m=7, beta*J=0.8000441066760686, the selected
227-gate circuit contains 32 BSU, 43 S2U, 47 SU, 20 R, 41 K and 44 CK gates.
The corresponding U/J=-0.5 cold-endpoint m=7 circuit contains 214 gates:
34 BSU, 48 S2U, 41 SU, 22 R, 34 K and 35 CK.
<!-- END BKC+KERR GATE POOL PERCENTAGES -->

## Standalone accuracy panels

Run `python plot_state_accuracy.py --single-panels` to regenerate the two
additional case-specific PDFs in `pdf/`. Each has its own paired square-circle
legend, both accuracy axes and the shared Gibbs-state group separator,
with a (b) label above the upper-left corner. The panels use a 3.55-inch single-column width.

## Standalone free-energy panels

Run `python plot_four_panels.py --free-energy-only --case CASE` to reproduce
a standalone first panel labeled (a), with its own inset rank legend.
The case names matching the standalone accuracy PDFs are `bkc_kerr_um05`, `bkc_kerr_um10`.
The outputs are `pdf/CASE_free_energy.pdf`.
