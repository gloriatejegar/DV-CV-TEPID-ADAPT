# Earlier manuscript PF dipole correlations

These frozen matrices and complex curves use source
`5e03da7b7241bddcca0d340a4075b25c3a6aafb2`, with saved m=9 native counts
510 and 1031 at beta*Eh=2.3626493809961477 and 4.436067926057149.
Their preparation maxima are 0.0454374853251112% and
0.000524527845574559%, matching the earlier manuscript table. Original
numerical exports and reference PDFs retain their saved source identities.

Use [correlation_error_table.tex](correlation_error_table.tex) only with these
earlier curves. The later Desktop curves are in the sibling
[Electronic dipole autocorrelation](../Electronic%20dipole%20autocorrelation/README.md); they require different preparation
and total entries. See [the PF source comparison](../README.md).

From the PF folder, generate or check this source-specific table:

```text
python reproduce_correlation_table.py --bundle "manuscript_correlations"
python reproduce_correlation_table.py --bundle "manuscript_correlations" --check
```

The generator checks all sampled complex errors against this dataset's own
unrounded metrics and records source/hash information beside the LaTeX table.
