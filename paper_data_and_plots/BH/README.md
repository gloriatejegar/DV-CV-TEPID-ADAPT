# Bose-Hubbard result figures

This folder follows the BKC+Kerr/JCH layout: plotting scripts, `data/`, and `pdf/`.

The [density and current autocorrelation bundle](Density%20and%20current%20autocorrelations/README.md)
adds three correlation PDFs for the finalized interior-temperature m=9 states:
Lambda_BH=-3 at beta*J=0.46312848281447905 (34 gates), and +3 at
beta*J=0.45994149630234465 (91 gates). Both met the rank target. The subfolder
contains its own data, plotting/replay scripts and verifier, following the PF
correlation-folder pattern. These states differ from the cold-endpoint states
used in the accuracy figure below.


| PDF in `pdf/` | Content |
|---|---|
| `bh_lambda_m1_four_panel.pdf` | Thermodynamics, Lambda_BH=-1 |
| `bh_lambda_p1_four_panel.pdf` | Thermodynamics, Lambda_BH=+1 |
| `bh_lambda_m3_four_panel.pdf` | Thermodynamics, Lambda_BH=-3 |
| `bh_lambda_p3_four_panel.pdf` | Thermodynamics, Lambda_BH=+3 |
| `bh_state_accuracy_lambda_m3_p3.pdf` | Final-temperature accuracy for -3,+3 |

The accuracy figure contrasts repulsive and attractive interactions at the same
magnitude. Each uses its own final temperature at 90% exact full-Gibbs ground
population. For +3, m=9, **the optimizer stalled above the rank target**.
The dagger marks its last saved checkpoint at 654 gates: the optimization
free-energy error was 1.1071e-7 J, compared with the 9.7073e-8 J target.
The other 95 selected cells met target.

The final equal-gate ordinary/rescue comparison recorded zero BFGS iterations
and zero free-energy improvement in both branches. Their gradient infinity
norm was 1.1243e-6, above the required 1e-10, so the comparison was inconclusive.
This supports the observed optimizer-stall description, without establishing
a certified algorithmic plateau stop. The run was subsequently cancelled at
the user's request; the exported `user_stopped_optimizer_stall` reason and
`tournament_finalized: false` preserve that provenance. The checkpoint is
nonconverged and is not a finalized tournament winner.

The four JSON files contain full-precision plotting data, exact spectra, cell
observables, final-temperature accuracy and original source hashes. They are
derived exports, not optimizer checkpoints. The parameters are three periodic
sites, nine bosons, complete 55-state sector, ranks 3/5/7/9, six temperatures,
raw initialization, eta_rank=0.01 and no gate/main-ADAPT cap.

With NumPy, Matplotlib and LaTeX with amssymb installed, regenerate the five PDFs:

```text
python plot_four_panels.py
python plot_state_accuracy.py
```

`--no-tex` is an optional font fallback. `assemble_data.py` refreshes the four JSON
files from the preserved workspace report. Neither plotting script needs the
repository, raw checkpoints or cluster access. The full archive, tables, source
records and validation remain in
`C:/Users/TESTER/Documents/CV_TEPID_ADAPT/output/pdf/bh_results_desktop_20261030`.

<!-- BEGIN BH GATE POOL PERCENTAGES -->
## Final-circuit gate percentages

Weak interactions mean |Lambda_BH|=1 and strong interactions mean |Lambda_BH|=3.
These percentages pool every gate occurrence across all finalized cells, covering
all six temperatures and ranks 3,5,7,9. Each percentage is 100 times its count
divided by the sum of the final physical gate counts in the same column.
Thus longer circuits contribute more occurrences. Each shared circuit is counted
once, including inherited gates and accepted rescue gates. A two-parameter BS
counts as one gate. Reference/probability loading and discarded trials are excluded.

| Gate family | Lambda=-1 | Lambda=+1 | Lambda=-3 | Lambda=+3 | Weak combined | Strong combined |
|---|---:|---:|---:|---:|---:|---:|
| BS (beam splitter) | 48.43% | 39.59% | 46.53% | 42.66% | 42.65% | 43.76% |
| R (phase rotation) | 1.39% | 0.00% | 0.19% | 0.62% | 0.48% | 0.50% |
| K (Kerr) | 23.69% | 32.60% | 26.83% | 28.67% | 29.52% | 28.15% |
| CK (cross-Kerr) | 26.48% | 27.81% | 26.45% | 28.05% | 27.35% | 27.59% |
| Total physical gates | 287 | 543 | 518 | 1294 | 830 | 1812 |
| Finalized circuits | 24 | 24 | 24 | 23 | 48 | 47 |

The pool contains 12 operators when sites are distinguished. Site labels are
zero-based. The mode ordering below matches the saved pool.

| Pool operator | Weak count | Weak percentage | Strong count | Strong percentage |
|---|---:|---:|---:|---:|
| BS_0_1 | 117 | 14.10% | 252 | 13.91% |
| BS_1_2 | 106 | 12.77% | 257 | 14.18% |
| BS_2_0 | 131 | 15.78% | 284 | 15.67% |
| R_0 | 1 | 0.12% | 2 | 0.11% |
| R_1 | 1 | 0.12% | 2 | 0.11% |
| R_2 | 2 | 0.24% | 5 | 0.28% |
| K_0 | 85 | 10.24% | 158 | 8.72% |
| K_1 | 82 | 9.88% | 187 | 10.32% |
| K_2 | 78 | 9.40% | 165 | 9.11% |
| CK_0_1 | 74 | 8.92% | 158 | 8.72% |
| CK_1_2 | 74 | 8.92% | 164 | 9.05% |
| CK_2_0 | 79 | 9.52% | 178 | 9.82% |

There are 48 finalized weak-interaction circuits and 47 finalized strong-interaction
circuits. The user-stopped Lambda=+3, beta*J=1.5808247243840015, m=9 checkpoint
at 654 gates is excluded because its tournament was unfinished. All 95 included
circuits met the rank target. Values are rounded only for display and can sum
to 99.99% or 100.01% after rounding.

`data/gate_pool_percentages.json` retains the integer counts, unrounded percentages,
all four separate interactions, the 12 pool operators, per-cell counts and source hashes.
<!-- END BH GATE POOL PERCENTAGES -->

## Standalone accuracy panels

Run `python plot_state_accuracy.py --single-panels` to regenerate the two
additional case-specific PDFs in `pdf/`. Each has its own paired square-circle
legend, both accuracy axes and the shared Gibbs-state group separator,
with a (b) label above the upper-left corner. The panels use a 3.55-inch single-column width.

## Standalone free-energy panels

Run `python plot_four_panels.py --free-energy-only --case CASE` to reproduce
a standalone first panel labeled (a), with its own inset rank legend.
The case names matching the standalone accuracy PDFs are `bh_lambda_m3`, `bh_lambda_p3`.
The outputs are `pdf/CASE_free_energy.pdf`.
