# Molecule-cavity rank scan

The saved scan contains 78 selected states and 215 initialization candidates
at D=32. Figure 9 shows ranks 3, 5, 7, 10, 20, 40, 60, 80, and 100.
The records also retain ranks 30, 50, 70, and 90.

The preparation target is `max(0.1 * Delta F_rank, 1e-4 Eh)`. Reference updates
select spin-adapted electronic/Fock configurations using diagonal branch-energy
expectations at the current circuit. These settings belong to this extension.

`data/plotted_results.json` contains the selected states and configuration.
`data/candidate_comparison.json` contains all candidate circuits and their
metrics. `data/completed_results.csv` gives the selected thermodynamics and
gate counts. The two PDFs are the upstream reference renderings.

From the repository root:

```bash
python jobs/reproduce.py verify
python jobs/reproduce.py plots
python jobs/run.py run pf_rank_scan --dry-run
```

The plot and thermodynamic audit scripts are unchanged upstream copies.
The repository tests audit the saved candidate choices without the original
optimizer restart files.
