# Repository instructions

## BKC+Kerr analytical reference construction

- The active BKC+Kerr default is `auxiliary_free`. Rank auxiliary free-ring
  levels with U=Delta=0, preserving the physical hopping and chemical potential.
  Include multiplicities, prefer smaller total number at energy ties, and
  choose unused site states by occupation balance then lexicographic order.
- Reference allocation must not diagonalize interacting fixed-number blocks
  or use exact target eigenvectors. The old `occupation_aware` configuration
  name is an alias for the new analytical selector, not an eigensolver path.
- Physical Hamiltonians, initial diagonal-Boltzmann probabilities, gates,
  variational objectives, rescue rules and benchmark targets keep their
  physical parameters. Benchmark diagonalization remains separate.
- At three periodic sites, mu/J=-3.5 and D=6, ranks3/5/7 use prefixes of
  000,011,101,110,112,002,020. The fixed-number benchmark allocation agrees
  for -1.5<U/J<0; do not extend that guarantee to other regimes without proof.
- Run `python src/check_bkc_references.py` after reference changes. It checks
  the analytical recipe, excludes eigensolver use in preparation, compares
  bounded fixed-number benchmarks and replays all saved BKC selected circuits.
  `python verify.py` additionally checks the full manuscript reproduction.
- Keep numerical records under data/ and supplied figures unchanged. Put
  generated validation outputs under ignored build/. Do not run new scans
  or change cluster jobs without an explicit request.
- Before pushing, fetch main, preserve colleagues' changes, and use a normal
  fast-forward push. Update these instructions alongside workflow changes.
