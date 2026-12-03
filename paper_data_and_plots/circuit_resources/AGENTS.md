# CV/hybrid resource-table reproduction

- Keep all paths relative and the reproduction script standard-library-only.
- Preserve the fourth-of-six inverse-temperature selection, maximum plotted ranks
  and CV/hybrid-only scope unless the user requests a different comparison.
- Preserve the original PF manuscript CR/displacement decomposition. Never
  substitute the later Section V CD_Z-native run or change its historical costs.
- Keep the selected snapshots, source hashes, Pauli-weight distributions,
  reference results and table synchronized. Refresh MANIFEST.json when editing.
- Preserve source_data/ as byte-identical copies of the seven source-manifest
  inputs. Keep the bundle identical across both repositories and Desktop;
  never replace an older sibling model dataset to make its hashes match.
- Run python reproduce_table.py --check-sources after changes. In the
  DV-CV-TEPID-ADAPT repository also run python jobs/reproduce.py verify.
  Write generated outputs to runs/ or an explicitly requested output directory.
- Do not optimize states, submit jobs or access a cluster for reproduction.
