# Verified Desktop PF dipole correlations

These are the saved Desktop TEPID RESULTS curves from source
`c8835ed123d15da8f672cf04845dcb782984ca06`, D=32 production job 61060196.
Both m=9 states met their recorded rank-aware target; their native gate counts
are 457 at beta*Eh=2.3626493809961477 and 1003 at beta*Eh=4.436067926057149.
The saved matrices retain the complete 128-state sector and coherent initial
states. Original numerical exports and reference PDFs are preserved.

Use [correlation_error_table.tex](correlation_error_table.tex) with these
figures. Maximum/RMS percentages are 0.019636467724442/0.0100416573687913
for preparation at the warmer point, and
0.000150007928117869/0.0000881775432735613 at the colder point. Total maxima
are 0.398589863720248% and 0.00166790843263459%, respectively.

The older manuscript preparation maxima 0.045% and 0.00052% belong to a
different frozen source; do not copy them into this dataset's table or prose.
See [the PF source comparison](../README.md) and run from the PF folder:

```text
python reproduce_correlation_table.py --bundle "Electronic dipole autocorrelation" --check
```

`correlation_error_table.json` preserves full-precision values and input hashes.
The sibling table generator requires only standard Python. The original
`verify_exports.py` uses NumPy/SciPy to replay the frozen states and curves;
`plot_correlations.py` uses the adjacent exports to reproduce the figures.
