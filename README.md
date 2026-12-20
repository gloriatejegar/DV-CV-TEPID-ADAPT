# Adaptive thermal-state preparation with qubits and qumodes

Reproduction code for the Bose-Hubbard (BH), bosonic Kitaev chain with Kerr interactions
(BKC+Kerr), Jaynes-Cummings-Hubbard (JCH) and molecular Pauli-Fierz (PF) calculations.

The [figures](figures/) and [data](data/) cover 276 main scan points, 78 additional
molecular points and the separate gate-selection comparison in Fig. 2.
Each [selected circuit](data/rescue_selected.jsonl) includes its ordered operations, angles, reference indices
and thermal probabilities.

## Installation

Use Python 3.12 in a virtual environment. From the repository root, run

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\Activate.ps1`. The pinned versions were
tested on CPU with double precision. Plotting also requires TeX Live with `latex`,
`pdflatex`, `standalone`, TikZ, AMS math and Computer Modern fonts.
The numerical checks run without TeX.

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

For a single circuit, use

```sh
python src/replay.py build/example.csv --sample bh_lambda_m3_b3_m9
```

### Figure index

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

### Degenerate levels

Branch fidelities use the full eigenspace at the corresponding energy. If rank
`m` splits a degenerate multiplet, the projector onto the first `m` eigenvectors
can depend on the eigensolver. This affects the infidelity relative to the exact
rank-`m` ensemble. The published endpoint data include the projector fingerprints.
The source archive contains no projector matrices. The replay lists any differences at these
boundaries and checks the branch and full Gibbs results independently. The six
reference-sensitive entries in Figs. 6-8 are BH at Λ = ±3 and m = 5, 7, BKC+Kerr
at U/J = -1 and m = 3, and JCH at J/g = 0.5, δ/g = 0 and m = 5. Use
`python plot.py` for the published reference choices.

## Repeat the optimization

[Scan settings and commands](PROTOCOL.md) describe the gate budgets, continuation
states and stopping criteria. A short run through the first two BH points uses

```sh
python src/scan.py bh_lambda_m3 --through bh_lambda_m3_b0_m5
python src/replay.py build/test.csv --runs build/scans --sample bh_lambda_m3_b0_m3 bh_lambda_m3_b0_m5
```

The full search is computationally expensive. Individual candidates can take
many CPU hours. Replaying a saved circuit requires no optimization or cluster access.
