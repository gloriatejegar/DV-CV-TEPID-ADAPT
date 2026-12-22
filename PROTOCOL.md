# Numerical protocol

## Scans

[grid.json](config/grid.json) gives the six inverse temperatures, ranks,
Hamiltonian parameters, gate budgets and exact stopping references for each scan.
The budget array is indexed by rank then temperature. The reference array uses
temperature then rank. In a cell name, `b3` denotes the fourth temperature and
`m9` denotes rank nine.

| Scan names | System | Ranks |
| --- | --- | --- |
| `bh_lambda_m3`, `bh_lambda_m1`, `bh_lambda_p1`, `bh_lambda_p3` | Three periodic sites, nine bosons, Λ = -3, -1, +1, +3. The interaction is -U n(n-1)/2 with U/J = Λ/9. | 3, 5, 7, 9 |
| `bkc_kerr_um05`, `bkc_kerr_um10` | Three periodic sites, even parity, D = 6, Δ/J = 0.5, μ/J = -3.5, U/J = -0.5, -1 | 3, 5, 7 |
| `jch_j05_d0`, `jch_j15_d0`, `jch_j05_d2`, `jch_j15_d2` | Three sites, Q = 3, D = 4, J/g = 0.5 or 1.5, δ/g = 0 or 2 | 3, 5, 7, 9 |
| `pf_d16`, `pf_d32` | H₂/STO-3G at 0.74 Å, two electrons, Sz = 0, λ = 0.25, ω = 1, D = 16 or 32 | 3, 5, 7, 9 |
| `pf_high` | Same molecule, D = 32, adaptive references | 3, 5, 7, 10, 20, ..., 100 |

The [model builders](src/scripts/tepid_models/) fix the sectors, reference order,
gate pools and rescue blocks. The [molecular Hamiltonian](src/scripts/tepid_pauli_fierz.py)
uses the tabulated integrals, including nuclear repulsion. Both photon parities
and the triplet with Sz = 0 are retained.

## BKC+Kerr reference states

The BKC default `reference_selection="auxiliary_free"` allocates references
using an auxiliary number-conserving, noninteracting ring. Only this allocation
sets Delta=U=0. For the three-site periodic ring, the analytical dispersion is
`epsilon(q)=-mu-2 J cos(q)`, with `q=0,+/-2 pi/3`. At mu/J=-3.5, the mode
energies are (1.5,4.5,4.5) J. A best-first occupation heap generates the lowest
many-body levels, including multiplicities, without numerical diagonalization.
Energy ties prefer smaller total boson number. To stabilize analytical
degeneracies, ordering keys round energy divided by the largest free-mode
energy to twelve decimal places; physical energies and probabilities are
not rounded.

In even parity, the first seven auxiliary levels have energies
(0,3,6,6,6,9,9) J and particle numbers (0,2,2,2,4,2,2). Each entry draws the
next unused site Fock state from that number sector, ordered by increasing
sum(n_r^2) and then lexicographically: compare occupations from left to right
and prefer the smaller occupation at the first differing site. Both U/J=-0.5
and -1 use the ordered list

```text
000, 011, 101, 110, 112, 002, 020
```

Ranks 3 and 5 use the corresponding prefixes. These auxiliary levels are
allocation energies, not diagonal energies of the site configurations.
The physical Hamiltonian initializes weights and determines the optimization:
its Fock diagonal in units of J is `3.5 N + (-U/J) sum_r n_r(n_r-1)/2`.
Thus the 112 reference has diagonal energy 14.5 or 15 J, and 002/020 have
7.5 or 8 J, for U/J=-0.5 or -1 respectively.

For three sites, mu/J=-3.5, D=6 and ranks at most seven, a sufficient interval
of agreement with the fixed-number interacting benchmark is -1.5<U/J<0.
Writing u=-U/J, its first three N=2 levels are at most (6+u) J; the first
N=4 level is between (6+u) J and (6+2u) J < 9 J; the remaining N=2 levels
are between 9 J and (9+u) J. The next N=4 level is at least (9+u) J, and
N>=6 is bounded below by (3N/2+3u) J. Smaller-N tie breaking fixes the
boundaries. Outside this interval the analytical allocation is a heuristic,
not an asserted equality of interacting spectra or reference counts.

The simulator still builds its finite basis and physical Hamiltonian; this
change removes interacting-block diagonalization from reference allocation.
The analytical selector requires nonnegative free-mode energies and raises
an error otherwise, rather than silently reverting to diagonalization. An
explicit `diagonal_energy` diagnostic remains available. The former
`occupation_aware` setting is a compatibility alias for `auxiliary_free`.
Metadata records the effective selector, auxiliary energies and ordering rules.

`python src/check_bkc_references.py` checks the allocation, rank prefixes,
physical diagonal probabilities and all 36 saved selected BKC circuits.
Its bounded interacting-sector check is a validation benchmark only; the
preparation path is also exercised with eigensolver calls forbidden.

## Search and selection

1. Start with an empty circuit and diagonal Boltzmann probabilities. Where
   available, also start from the preceding temperature at fixed rank and the
   preceding rank at fixed temperature. Use the selected circuit at step ten.
   If it met the target earlier, extend a separate copy to step ten.
   Reweight at the new temperature or add branches with diagonal Boltzmann
   weights, then reoptimize.
2. Rank pool operations by gradient norm. Optimize each of the top five with
   the existing circuit and weights fixed. Use the identity and three random
   starts per proposal. Keep the lowest trial free energy. Jointly optimize
   the hyperspherical weight angles and the last ten operations. Run full
   BFGS every ten additions and at the final comparison. The limit is 500
   iterations per pass with gradient tolerance 1e-10. Seeds are set in
   [model.py](src/model.py).
3. Test the free-energy drops over consecutive five-operation windows. When
   both drops are below 0.01 in model energy units, reoptimize and repeat the
   test. Compare the structured replacement of the last ten operations with
   ordinary growth at equal pool length. Keep an improvement over the incumbent.
   The minimum interval starts at ten ordinary additions, doubles after an
   ordinary win up to forty, and resets to ten after a structured win.
4. The main target is `F - F_m <= max(0.01 (F_m - F_G), 1e-10)`. The extended
   PF scan uses `max(0.1 (F_m - F_G), 1e-4)` in Hartree and can update the
   reference set between chunks of at most ten additions using branch energies.
   The exact free energies enter the stopping test. The search uses no target eigenvectors.
5. Minimize the native gate count among successful circuits. Break ties by lower
   free energy.
   If none succeeds, report the lowest free energy with a failed target flag.
   The PF native counts include the decompositions in Table XIII. Pool lengths
   count each selected operation once.

The [candidate scores](data/checked_candidates.csv) cover 923 of 925
starts. Two temperature continuations already exceeded the successful lengths
when the data were collected. Their [lower bounds](data/selection_proof.json)
are 695 versus 652 gates for BH and 277 versus 274 for BKC+Kerr. Neither
could replace the selected circuit. All 276 main points and all 78 extended
points met their respective targets.

## Commands

```sh
python src/scan.py --help
python src/scan.py jch_j05_d0
python src/scan.py all
```

The driver runs candidates sequentially and reuses completed candidate files
in `build/scans/`. Different parameter sets can run independently. Use a new
`--out` directory after changing any numerical settings. An interrupted candidate
starts again. The candidate JSON separates the reported state (`final`) from
the warm start (`continuation`). Compare the resulting lengths, strategies and
gaps with [replay.csv](data/replay.csv). Small differences in gradients,
near-ties or BFGS trajectories can change subsequent gates.

After a complete rerun, rebuild the figure inputs in a separate directory.
These commands use the new circuits for the observables. The model metadata,
exact spectra and temperature grids come from the supplied data.

```sh
python src/replay.py build/new/replay.csv --runs build/scans
python src/endpoints.py build/new --runs build/scans
python src/correlations.py build/new --runs build/scans
python src/otoc.py build/new --runs build/scans
python src/cutoffs.py build/new
python src/screening.py build/new --optimize
python plot.py --data build/new --out build/new-figures
```

The thermal panels require successful circuits. Fig. 2 uses a fresh
BH run at Λ = +3, βJ = 0.24809158330540226 and m = 3 with a 180-gate
allowance. Screening reaches the target at 32 gates. The direct-gradient trace
ends at a saved boundary at 60 gates, before final BFGS. Running
`src/screening.py` without `--optimize` evaluates the recorded states.

For Fig. 15 the two m = 5 circuits were optimized at βJ = 0.8000441067 and
0.8787230439. Only their branch probabilities are reevaluated at βJ = 0.8.
The cutoff comparisons use D = 14 and 160 as references. The 1e-12 floor
applies only to the plotted differences.
