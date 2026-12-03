# CV/hybrid resource-table reproduction

- Keep all paths relative and the reproduction script standard-library-only.
- Preserve the fourth-of-six inverse-temperature selection, maximum plotted ranks
  and CV/hybrid-only scope unless the user requests a different comparison.
- Preserve the original PF manuscript CR/displacement decomposition. Never
  substitute the later Section V CD_Z-native run or change its historical costs.
- Keep the selected snapshots, source hashes, Pauli-weight distributions,
  reference results and table synchronized. Refresh MANIFEST.json when editing.
- Run python reproduce_table.py --check-sources and the repository's
  python jobs/reproduce.py verify after changes. Write generated outputs to runs/
  in the repository, or an explicitly requested local output directory.
- Do not optimize states, submit jobs or access a cluster for reproduction.
