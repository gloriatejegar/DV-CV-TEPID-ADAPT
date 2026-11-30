# BH density and current autocorrelations

This portable bundle follows the PF correlation-folder pattern: four Python
scripts, adjacent `data/`, and three vector PDFs in `pdf/`.

| PDF | Content |
| --- | --- |
| `pdf/bh_thermal_correlation_real.pdf` | Real density-imbalance and bond-current correlations |
| `pdf/bh_thermal_correlation_imaginary.pdf` | Imaginary components of the same unsymmetrized correlations |
| `pdf/bh_thermal_correlation_complex_error.pdf` | Preparation, rank-truncation and total complex-error magnitudes |

The selected finalized m=9 states are Lambda_BH=-3 at
beta*J=0.46312848281447905 (34 physical gates, fresh start), and Lambda_BH=+3
at beta*J=0.45994149630234465 (91 gates, rank continuation). Both met the
1% rank-aware free-energy target. They are interior thermal points, distinct
from the cold-endpoint states in the parent folder's accuracy figure and from
the nonconverged +3 cold-endpoint checkpoint.

All propagation uses the complete three-site, nine-boson, periodic 55-state
sector. Saved circuit parameters and probabilities are held fixed; coherences
are retained and intermediate dynamics are not projected into the rank-nine
span. Curves use 2001 times over 0 <= tau=t*J/hbar <= 20. Each observable and
case uses its full-Gibbs C_G(0) to normalize all curves and errors. Differences
are taken as complex numbers before taking error magnitudes. The close but
different temperatures do not form an exactly matched-temperature control.

With Python, NumPy, SciPy, Matplotlib and LaTeX (including amsmath, amssymb
and dvipng) installed, run from this folder:

```text
python plot_correlations.py
python verify_exports.py --write-manifest
```

The plotting script reads only adjacent exports and writes only the three PDFs.
It uses the PF autocorrelation style: 9-point Computer Modern, inward ticks,
and panel labels just above the upper-left corners. Use `--no-tex` for a preview
without LaTeX.
Font caches live in the system temporary directory. `verify_exports.py`
reconstructs both frozen circuits, reproduces the complex curves and sampled
error metrics, checks independent matrix exponentials, and verifies file hashes.
Use `python verify_exports.py` to verify the bundle as delivered.

To recalculate the exported curves from the compact saved circuits:

```text
python compute_correlations.py
python plot_correlations.py
python verify_exports.py --write-manifest
```

These are post-processing commands: no ADAPT optimization, repository checkout,
original raw checkpoints, or cluster access is needed. The JSON/NPZ files retain
full precision and original winner hashes; the CSV reports unrounded errors.

The revised manuscript section, compiled preview, full audits and replacement
ZIP remain outside this minimal result bundle, in
`C:/Users/TESTER/Documents/CV_TEPID_ADAPT/output/pdf/correlations_pm3_20261030`
and the Downloads folder.
