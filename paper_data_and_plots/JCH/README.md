# JCH result figures

This folder mirrors the BKC+Kerr figure bundle. It contains the four completed
uncapped raw-initialization JCH cases, with one article-sized thermodynamics
PDF per case and a two-panel state-accuracy PDF for contrasting regimes.

| PDF | J/g | delta/g | NERSC job | Met target |
| --- | --- | --- | --- | --- |
| `pdf/jch_j05_d0_four_panel.pdf` | 0.5 | 0 | 59708451 | 24/24 |
| `pdf/jch_j15_d0_four_panel.pdf` | 1.5 | 0 | 59708452 | 24/24 |
| `pdf/jch_j05_d2_four_panel.pdf` | 0.5 | 2 | 59708453 | 24/24 |
| `pdf/jch_j15_d2_four_panel.pdf` | 1.5 | 2 | 59708455 | 24/24 |
| `pdf/jch_state_accuracy_two_cases.pdf` | 0.5 and 1.5 | 0 and 2 | 59708451 and 59708455 | 8/8 final-temperature cells |

The plots use the same article typography, colors, marker sizes, and inset rank
legend as the BKC+Kerr folder. All panel letters remain outside and above
the upper-left corner; the state-accuracy case parameters sit inside each
panel's upper-left corner, matching the requested BKC+Kerr parameter placement.
Thermodynamics panels show free energy, mean energy, entropy, and squared
Uhlmann fidelity with the exact full Gibbs state. Solid black curves are exact
full-sector results; colored dashed curves are exact rank-m results. Stars,
circles, and triangles are selected fresh-start, temperature-continuation,
and rank-continuation TEPID results, respectively. Points are not interpolated.
All selected cells met the rank target, so no target-miss dagger is needed.

## Data and conventions

`data/jch_j05_d0.json`, `data/jch_j15_d0.json`, `data/jch_j05_d2.json`, and
`data/jch_j15_d2.json` are full-precision, validated derived plotting exports,
not original solver checkpoints. Each contains the exact 38-level spectrum,
all 24 selected cells (observables, gate counts, strategy and target flags),
32 final-temperature accuracy points, run configuration and source hashes.
Unlike the BKC observable exports, these JCH observables were not rounded to
nine decimals. The reported-source revision is
`24727ee0fa59c7c07df9633c1f8ec5398223996f` (12 October 2026).

All cases use three periodic sites, Q=3, D=4, g=1, ranks 3/5/7/9, and
eta_rank=0.01. D=Q+1 includes the complete fixed-Q sector: there is no further
local photon-cutoff truncation within it. Each six-point geometric beta*g grid
has exact ground-state-population endpoints 5% and 90%, computed separately
for each Hamiltonian. Raw means no initial physical gate block; probabilities
start from diagonal Boltzmann energies (uniform at resonance) and remain
joint optimization variables. Both fixed physical-gate and main ADAPT-addition
limits were disabled. This historical run snapshot retained a shared
first-success tournament ceiling; it is not the later independent-strategy
protocol. Gate counts are the selected reported circuit, not discarded trials.

Energies and free energies use H'=H_JCH-omega_c*Q, in units of g. This constant
sector shift leaves Gibbs probabilities and free-energy gaps unchanged, but
relative energy/free-energy errors depend on the energy origin. The error
denominator is max(abs(exact reference),1e-12).

The state-accuracy figure selects two representative, contrasting regimes:
`(a)` (J/g,delta/g)=(0.5,0), lower hopping at resonance, and `(b)` (1.5,2),
higher hopping at positive detuning. This illustrates different regimes, not
a controlled change of only one parameter. Each uses its own final beta*g,
respectively 2.61696980 and 0.80663357, at the same exact full-sector ground
population of 90%. The four thermodynamics PDFs and all four datasets remain
unchanged. The previous four-case accuracy figure and its script are retained
in `archive/state_accuracy_four_cases/`.
Filled squares show infidelity on the left axis; open circles show relative
error on the right. Both axes and both panels use identical log limits and
ticks. State columns 0 through m-1 compare energy-sorted prepared branches
with the exact degenerate energy eigenspaces, with relative mean-energy errors.
The rho_m and rho_G columns compare the prepared density matrix with exact
rank-m and full Gibbs states; their relative errors concern free energy.
The exact rank-m full-Gibbs fidelity curve is Z_m/Z_full, not its square.

## Regenerate figures

With Python, NumPy, Matplotlib and LaTeX (including `amssymb` and `dvipng`):

```text
python plot_four_panels.py
python plot_state_accuracy.py
```

Both scripts work from only the adjacent JSON data, without NERSC, JAX or
original checkpoints. Use `--no-tex` if LaTeX is unavailable, or `--png-preview`
to also produce PNGs. Use `python plot_four_panels.py --case jch_j05_d0` to
regenerate just one case. Font-cache files stay in `.mplconfig/`.
The four thermodynamics PDFs use separate local renderer processes to avoid
cross-figure TeX font-subsetting artifacts; these are plotting processes only.

`assemble_data.py` optionally rebuilds the JSON exports from the archived
Overleaf source package in the CV-TEPID-ADAPT workspace. It checks original
source hashes, independently reconstructs the exact Hamiltonian spectrum, and
compares reported cell/accuracy values with the saved selected records. It
never optimizes. To use a moved source package:

```text
python assemble_data.py --source-root "path/to/archived/overleaf"
```

The default source is the existing
`output/pdf/results_with_jch_20261014/overleaf` package in Gloria's original
CV-TEPID-ADAPT workspace. Rebuilding data requires that source; plotting does not.

## Standalone accuracy panels

Run `python plot_state_accuracy.py --single-panels` to regenerate the two
additional case-specific PDFs in `pdf/`. Each has its own paired square-circle
legend, both accuracy axes and the shared Gibbs-state group separator,
with a (b) label above the upper-left corner. The panels use a 3.55-inch single-column width.

## Standalone free-energy panels

Run `python plot_four_panels.py --free-energy-only --case CASE` to reproduce
a standalone first panel labeled (a), with its own inset rank legend.
The case names matching the standalone accuracy PDFs are `jch_j05_d0`, `jch_j15_d2`.
The outputs are `pdf/CASE_free_energy.pdf`.
