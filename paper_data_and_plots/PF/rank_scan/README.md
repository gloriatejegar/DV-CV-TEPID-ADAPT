# Molecule-cavity rank scan

The saved scan has 78 selected states and 215 initialization candidates at
D=32, through rank 100. Figure 9 displays ranks 3, 5, 7, 10, 20, 40, 60,
80, and 100. Other intermediate ranks remain in the records.

`data/plotted_results.json` contains the selected states and configuration.
`data/candidate_comparison.json` contains the candidate circuits and metrics.
The CSV gives selected thermodynamics and gate counts. The PDFs are the
reference renderings.

The calculation uses reference updates and target
`max(0.1 * Delta F_rank, 1e-4 Eh)`. New runs use the same final PF backend
as the smaller-rank study, through its `--reference-updates` option.

From the repository root:

```bash
python jobs/reproduce.py verify
python jobs/reproduce.py plots
python jobs/run.py run pf_rank_scan --dry-run
```
