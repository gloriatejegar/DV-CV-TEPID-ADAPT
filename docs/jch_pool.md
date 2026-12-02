## JCH Kerr and cross-Kerr pool - 1 December 2026

Add one local n_i^2 Kerr generator per site and one n_i n_j cross-Kerr
generator per unordered mode pair. The three-site pool grows from 18 to
24 unit-cost, one-parameter operations, all exactly Q-preserving. Keep the
physical Hamiltonian, sector, computational references and 12-operation
Hamiltonian-aligned rescue unchanged. Advance capped/uncapped tournament
schemas and record the ordered pool and unit costs in each new identity;
historical results and old-pool checkpoints retain their original meaning.

Validate the diagonal generators against independent full-space operators,
all finite-generator exponentials and angle derivatives at production Q=3,D=4
and cutoff controls, full-space charge conservation and existing optimizer,
continuation, screening and rescue regressions. Launch four fresh standard
screened three-strategy cases with the historical 48-hour exclusive-node CPU
allocation, full parent memory, four 16-CPU workers and 48G per candidate.
These are new-pool calculations, not evidence of improved convergence.

The implemented generators are in code/core/tepid_jaynes_cummings.py.
The tournament identity is in code/models/jaynes_cummings_hubbard.py.
The supplied paper_data_and_plots/JCH bundle now contains the completed
December 2026 results with the 24-operation pool. Its saved metadata remain
distinct from new runs under the current v5 stopping policy.
