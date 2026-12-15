# PF correlation tables and source versions

The saved PF correlation datasets use the same physical model, temperatures,
rank and normalization, but different frozen variational circuits. Use each
dataset's own figures and generated table together.

| Dataset | Source revision | Saved m=9 native gates | Preparation maxima (%) |
| --- | --- | --- | --- |
| [Verified Desktop results](Electronic%20dipole%20autocorrelation/README.md) | `c8835ed123d15da8f672cf04845dcb782984ca06` | 457, 1003 | 0.019636467724442, 0.000150007928117869 |
| [Earlier manuscript results](manuscript_correlations/README.md) | `5e03da7b7241bddcca0d340a4075b25c3a6aafb2` | 510, 1031 | 0.0454374853251112, 0.000524527845574559 |

Rows within each dataset are ordered by beta*Eh=2.3626493809961477 and
4.436067926057149. Gate counts retain each run's own native convention.

For the current Desktop figures, use
[Electronic dipole autocorrelation/correlation_error_table.tex](Electronic%20dipole%20autocorrelation/correlation_error_table.tex).
The corresponding `correlation_error_table.json` records unrounded maximum/RMS
values, source revision, gate counts, normalization and input SHA-256 hashes.
The earlier table remains correct for its own earlier curves, and must not be
paired with the later Desktop figures.

From this PF folder, generate or check every table with standard Python:

```text
python reproduce_correlation_table.py --all
python reproduce_correlation_table.py --all --check
```

With no bundle option the script selects the current Desktop dataset. Use
`--bundle "FOLDER"` to choose one dataset explicitly. The script reads all
2001 complex correlation samples per m=9 state, subtracts complex curves
before taking magnitudes, and divides every error by that state's full-Gibbs
C_G(0). It checks the unrounded CSV and JSON metrics, the time grid, state
identity and curve-archive hash before generating LaTeX. `--check` fails when
either generated table file is missing or stale. No optimization is run.
