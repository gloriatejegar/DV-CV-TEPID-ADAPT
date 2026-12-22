# Adaptive thermal-state preparation with qubits and qumodes

Reproduction code for the Bose-Hubbard (BH), bosonic Kitaev chain with Kerr interactions
(BKC+Kerr), Jaynes-Cummings-Hubbard (JCH) and molecular Pauli-Fierz (PF) calculations.

## Installation

Use Python 3.12 in a virtual environment. From the repository root, run

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Reproduce the paper

| Command | Output |
| --- | --- |
| `python plot.py` | All 20 PDF files in `build/figures/`, using the published data |
| `python verify.py` | Replayed observables in `build/data/` and Tables I-XIII in `build/tables/` |
| `python plot.py --data build/data --out build/replayed` | Figures using the local numerical replay |
| `python src/tables.py` | Selection, gate counts, correlation errors and references |
| `python src/pauli.py` | Table X from the four-spin-orbital operators |

Run `verify.py` before plotting the local replay. It reconstructs the 354 selected
circuits, checks their energies, entropies, orthonormality and full Gibbs fidelities,
then evaluates the endpoint errors, correlations, OTOCs, cutoff curves and Fig. 2
trajectories. It also checks the selection among 923 completed candidates.
Table II gives the analytic loading costs. Table VII counts only qumode and hybrid
gates. The CSV files retain unrounded values.

## How the calculation works

[layout.py](src/layout.py) reads [grid.json](config/grid.json) and names each
point by model, parameters, temperature index and rank. In `bh_lambda_m3_b3_m9`,
`bh_lambda_m3` denotes the Bose-Hubbard model at $\Lambda=-3$, `b3` selects
the fourth temperature ($\beta J=0.27205645$) and `m9` sets the rank to nine.
Nine bosons on three sites give 55
Fock states. The [BH model](src/scripts/tepid_models/bh.py) builds the
Hamiltonian in this basis and takes the first nine states as references.

### Variational state

The circuit applies the same gates to every reference. In the BH example,
each gate multiplies a $55 \times 9$ matrix from the left. Its columns
$|\psi_i\rangle=U(\theta)|c_i\rangle$ remain orthonormal. The trial state is
$\rho=\sum_i\mu_i |\psi_i\rangle\langle\psi_i|$, so its entropy depends
only on the probabilities $\mu_i$. The
[optimizer](src/scripts/tepid_ho_optimization.py) minimizes

$$
F(\theta,\mu)=\sum_{i=1}^{m}\mu_i\langle\psi_i|H|\psi_i\rangle
+\frac{1}{\beta}\sum_{i=1}^{m}\mu_i\ln\mu_i .
$$

The [hyperspherical parametrization](src/scripts/tepid_ho_ansatz.py) uses $m-1$
angles to keep the probabilities nonnegative and normalized.

### Gate selection and stopping

[scan.py](src/scan.py) starts each point with an empty circuit and Boltzmann
weights from the diagonal reference energies. It also tries available
[warm starts](src/model.py) from the preceding temperature at fixed rank
and the preceding rank at fixed temperature.

For BKC+Kerr, [reference allocation](src/scripts/bkc_references.py) uses the
analytical spectrum of an auxiliary free ring, without diagonalizing
interacting number blocks. Both paper couplings use prefixes of
`000, 011, 101, 110, 112, 002, 020` for ranks 3, 5 and 7. Weights and circuit
optimization retain the full physical Hamiltonian. The
[protocol](PROTOCOL.md#bkckerr-reference-states) gives the allocation and
tie-breaking rules; `python src/check_bkc_references.py` verifies them and
replays the saved BKC circuits.

At each ADAPT step, JAX evaluates the free-energy gradients of eligible gates
at the identity. The optimizer tests the five gates with the largest gradient
norms. It varies each trial gate separately with the circuit and weights fixed,
then appends the gate that gives the lowest free energy. BFGS updates the
weights and the last ten operations, with a full optimization every ten additions.
If two consecutive five-operation windows show little progress, the code
tests a model-specific block against ordinary growth at equal pool length.

The stopping test compares the optimization error $F-F_m$ with the
truncation error $F_m-F_G$. Here $F_m$ uses the lowest $m$ eigenvalues of
$H$ and $F_G$ uses its full spectrum. The main scans allow 1% of the
truncation error, with a floor of $10^{-10}$. The driver selects the
successful circuit with the fewest native gates and breaks ties by lower
free energy. The [protocol](PROTOCOL.md) gives the rescue criteria and
the separate tolerance and reference updates for the extended PF scan.

### Replaying a circuit

[replay.py](src/replay.py) reads `final.refs` from each
[selected record](data/rescue_selected.jsonl). Each entry in `selected_gates`
specifies the gate, its modes and how many values to take from `theta_params`.
After applying the gates in order, `measure` uses `mu` to compute the energy
and entropy. It obtains the Gibbs fidelity from the singular values of the
probability-weighted overlaps between the circuit columns and the energy
eigenvectors.

To replay the BH example, run

```sh
python src/replay.py build/example.csv --sample bh_lambda_m3_b3_m9
```

The selected circuit has [22 gates](data/replay.csv) and
$F/J=-17.12942907$. The gap of $0.00212565\,J$ is below the stopping
threshold of $0.00401508\,J$.

### From circuits to figures

[correlations.py](src/correlations.py) evolves the observable in the energy
basis. It evaluates the same correlation function for the variational state,
the exact rank-$m$ Gibbs state and the full Gibbs state. Their pairwise differences
separate the optimization and truncation errors in Figs. 12 and 14.
For Fig. 15, [otoc.py](src/otoc.py) keeps the gates fixed and recomputes
the branch probabilities at $\beta J=0.8$. The cutoff curves in Figs. 16
and 17 use [exact diagonalization](src/cutoffs.py).

[plot.py](plot.py) reads the numerical results from `data/` by default.
Pass `--data build/data` to plot the values computed by [verify.py](verify.py).

## Figure index

| Figure | PDF | Inputs and calculation |
| --- | --- | --- |
| 1 | [Protocol](figures/cv_tepid_overview.pdf) | [TikZ](plots/diagrams/cv_tepid_overview.tex) |
| 2 | [Gate screening](figures/bh_screening_convergence_failure.pdf) | [Traces](data/screening.csv) and [boundary replay](src/screening.py) |
| 3, 4 | [Coherent loading](figures/loading_architecture.pdf), [sideband circuits](figures/loading_motifs.pdf) | [TikZ](plots/diagrams/) |
| 5, 6 | BH [thermodynamics](figures/bh_lambda_m3_four_panel.pdf), [accuracy](figures/bh_state_accuracy_lambda_m3_p3.pdf) | [Thermal data](data/thermal_panels.json) |
| 7 | BKC+Kerr [free energy](figures/bkc_kerr_um10_free_energy.pdf), [accuracy](figures/bkc_kerr_state_accuracy_um10.pdf) | [Cold endpoints](data/cold_accuracy.csv) |
| 8 | JCH [free energy](figures/jch_j05_d0_free_energy.pdf), [accuracy](figures/jch_state_accuracy_j05_d0.pdf) | [Endpoint calculation](src/endpoints.py) |
| 9 | PF [free energy](figures/pf_d32_free_energy.pdf), [accuracy](figures/pf_state_accuracy_d32.pdf) | [Thermal plots](plots/thermal.py) |
| 10 | [Extended PF scan](figures/pf_thermal_four_panel_high_ranks.pdf) | [All 13 ranks](data/replay.csv), nine displayed |
| 11, 12 | BH [correlations](figures/bh_thermal_correlation_real.pdf), [errors](figures/bh_thermal_correlation_complex_error.pdf) | [Spectral evolution](src/correlations.py) |
| 13, 14 | PF [dipole correlation](figures/pf_dipole_correlation_real.pdf), [errors](figures/pf_dipole_correlation_errors_beta_2p3626.pdf) | [Complex samples](data/correlations.npz) and [metrics](data/correlation_metrics.csv) |
| 15 | [Parity OTOCs](figures/bkc_kerr_otoc_comparison.pdf) | [Samples](data/otoc/bkc_kerr_parity_otoc.csv) and [reweighting](src/otoc.py) |
| 16, 17 | [BKC+Kerr](figures/bkc_thermal_cutoff_differences.pdf), [PF](figures/pf_photon_cutoff_differences.pdf) cutoff dependence | [Curves](data/cutoffs.npz) and [diagonalization](src/cutoffs.py) |

## Repeat the optimization

[Scan settings and commands](PROTOCOL.md) describe the gate budgets, continuation
states and stopping criteria. A short run through the first two BH points uses

```sh
python src/scan.py bh_lambda_m3 --through bh_lambda_m3_b0_m5
python src/replay.py build/test.csv --runs build/scans --sample bh_lambda_m3_b0_m3 bh_lambda_m3_b0_m5
```

A single candidate can take many CPU hours. Use `replay.py` to evaluate a
saved circuit without running the optimization.
