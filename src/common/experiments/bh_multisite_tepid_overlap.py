#!/usr/bin/env python3
"""Run three-site TEPID points across analytically predicted overlap windows.

The companion module ``bh_multisite_high_t_overlap.py`` identifies inverse-
temperature intervals in which both an even-order high-temperature expansion
and an exact rank-``m`` Gibbs state have less than one-percent composite error.
This runner places genuine independent TEPID-ADAPT optimizations below, inside,
and above those windows.  Every raw optimization is checkpointed immediately.

The default state-preparation protocol follows the qubit TEPID-ADAPT choice
used in the two-site benchmark: the branch weights and circuit angles are
optimized jointly, using spherical coordinates for the probabilities.  At
each temperature three independent seeds are run.  The plotted diamond is a
single genuine run: the middle run after sorting the three free energies.  It
is therefore not an artificial componentwise median state.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIRECTORY = REPOSITORY_ROOT / "scripts"
EXPERIMENTS_DIRECTORY = REPOSITORY_ROOT / "experiments"
for directory in (SCRIPTS_DIRECTORY, EXPERIMENTS_DIRECTORY):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from bh_multisite_high_t_overlap import (
    analytical_rows,
    bose_hubbard_spectrum,
    overlap_table,
    plot_observables,
    plot_overlap_summary,
)
from run_bh_high_temperature import exact_spectral_thermodynamics
from run_tepid_bh_plots import (
    add_bh_diagnostics,
    run_optimizer,
)
from tepid_sector import matrix_to_dense


SCHEMA_VERSION = "cv-tepid.bh-multisite-tepid-overlap.v1"
DEFAULT_SCHEDULES = {
    -2.0 / 3.0: [0.70, 1.00, 1.20, 1.50, 1.90, 2.40],
    -4.0: [0.40, 0.65, 0.80, 1.00, 1.15, 1.50],
}


def ensemble_uhlmann_fidelity(
    states_a: np.ndarray,
    probabilities_a: np.ndarray,
    states_b: np.ndarray,
    probabilities_b: np.ndarray,
) -> float:
    """Squared Uhlmann fidelity from two weighted pure-state ensembles.

    If ``A = Psi_a sqrt(p_a)`` and ``B = Psi_b sqrt(p_b)``, Uhlmann's
    theorem gives ``F(A A^dagger, B B^dagger)=||A^dagger B||_*^2``.  The
    singular-value calculation scales with the ensemble ranks rather than the
    full Hilbert-space matrix dimension, which is crucial for the 969-state
    high-filling sector.
    """
    left = np.asarray(states_a, dtype=np.complex128)
    right = np.asarray(states_b, dtype=np.complex128)
    p_left = np.asarray(probabilities_a, dtype=float).ravel()
    p_right = np.asarray(probabilities_b, dtype=float).ravel()
    if left.ndim != 2 or right.ndim != 2 or left.shape[0] != right.shape[0]:
        raise ValueError("State ensembles must be matrices in the same Hilbert space.")
    if left.shape[1] != p_left.size or right.shape[1] != p_right.size:
        raise ValueError("Each ensemble column needs one probability.")
    overlap = (
        np.sqrt(np.clip(p_left, 0.0, None))[:, None]
        * (np.conj(left.T) @ right)
        * np.sqrt(np.clip(p_right, 0.0, None))[None, :]
    )
    trace_norm = float(np.sum(np.linalg.svd(overlap, compute_uv=False)))
    return float(np.clip(trace_norm * trace_norm, 0.0, 1.0))


def csv_floats(text: str) -> list[float]:
    values = sorted({float(value.strip()) for value in text.split(",") if value.strip()})
    if not values or any(value <= 0.0 for value in values):
        raise ValueError("Expected positive comma-separated values.")
    return values


def csv_ints(text: str) -> list[int]:
    values = sorted({int(value.strip()) for value in text.split(",") if value.strip()})
    if not values:
        raise ValueError("Expected a nonempty comma-separated integer list.")
    return values


def interaction_lambda(interaction: float, num_bosons: int, hopping: float) -> float:
    """Convert ``U`` using ``Lambda_BH=N_B U/J``."""
    return float(interaction) * float(num_bosons) / float(hopping)


def optimizer_args(
    cli: argparse.Namespace,
    *,
    interaction: float,
    seed: int,
) -> SimpleNamespace:
    return SimpleNamespace(
        num_sites=int(cli.num_sites),
        num_bosons=int(cli.num_bosons),
        cutoff_N=int(cli.num_bosons),
        seed_strategy="sector_order",
        J=float(cli.J),
        lambda_bh=interaction_lambda(interaction, cli.num_bosons, cli.J),
        mu=0.0,
        bh_periodic=False,
        periodic_pool=False,
        hamiltonian_storage=cli.hamiltonian_storage,
        adapt_iters=int(cli.adapt_iters),
        grad_thr=float(cli.grad_thr),
        adapt_top_k=int(cli.adapt_top_k),
        candidate_maxiter=int(cli.candidate_maxiter),
        candidate_gtol=float(cli.candidate_gtol),
        candidate_improvement_thr=float(cli.candidate_improvement_thr),
        candidate_restarts=int(cli.candidate_restarts),
        candidate_init_amp=float(cli.candidate_init_amp),
        symmetry_trigger=float(cli.symmetry_trigger),
        bfgs_maxiter=int(cli.bfgs_maxiter),
        bfgs_gtol=float(cli.bfgs_gtol),
        seed=int(seed),
        weight_mode="joint_spherical",
        verbose_optimizer=False,
        degeneracy_tol=1e-8,
        fidelity_eig_tol=1e-14,
    )


def tepid_error_budget(row: dict, eigenvalues: np.ndarray) -> dict:
    exact = exact_spectral_thermodynamics(eigenvalues, float(row["beta"]))
    width = max(float(np.ptp(eigenvalues)), 1e-15)
    entropy_scale = max(float(np.log(eigenvalues.size)), 1e-15)
    errors = {
        "dimensionless_free_energy_error": abs(
            float(row["beta"]) * (float(row["free_energy"]) - exact["free_energy"])
        ),
        "energy_spectral_width_error": abs(
            float(row["energy"]) - exact["energy"]
        )
        / width,
        "entropy_log_dimension_error": abs(
            float(row["entropy"]) - exact["entropy"]
        )
        / entropy_scale,
        "gibbs_infidelity": float(row["full_gibbs_infidelity"]),
    }
    errors["composite_error"] = max(errors.values())
    return errors


def adapt_trajectory_diagnostics(optimizer, beta: float, rank: int) -> list[dict]:
    """Convert runtime ADAPT snapshots into full- and rank-Gibbs errors."""
    hamiltonian = np.asarray(matrix_to_dense(optimizer.H), dtype=np.complex128)
    eigenvalues, eigenvectors = np.linalg.eigh(hamiltonian)
    exact_full = exact_spectral_thermodynamics(eigenvalues, beta)
    exact_rank = exact_spectral_thermodynamics(eigenvalues[:rank], beta)
    full_probabilities = np.asarray(exact_full["probabilities"], dtype=float)
    rank_probabilities = np.asarray(exact_rank["probabilities"], dtype=float)
    final_gates = list(optimizer.selected_gates)
    trajectory: list[dict] = []
    try:
        for snapshot in optimizer.adapt_history:
            optimizer.selected_gates = list(snapshot["selected_gates"])
            weight_j = jnp.asarray(snapshot["weight_params"], dtype=jnp.float64)
            theta_j = jnp.asarray(snapshot["theta_params"], dtype=jnp.float64)
            states = np.asarray(
                optimizer.ritz_state_ensemble(theta_j)
                if optimizer.weight_mode == "ritz_profiled"
                else optimizer.state_ensemble(theta_j),
                dtype=np.complex128,
            )
            probabilities = np.asarray(
                optimizer.probabilities(weight_j, theta_j), dtype=float
            )
            full_fidelity = ensemble_uhlmann_fidelity(
                states,
                probabilities,
                eigenvectors,
                full_probabilities,
            )
            rank_fidelity = ensemble_uhlmann_fidelity(
                states,
                probabilities,
                eigenvectors[:, :rank],
                rank_probabilities,
            )
            trajectory.append(
                {
                    "adapt_iteration": int(snapshot["adapt_iteration"]),
                    "num_gates": int(snapshot["num_gates"]),
                    "energy": float(snapshot["energy"]),
                    "entropy": float(snapshot["entropy"]),
                    "free_energy": float(snapshot["free_energy"]),
                    "full_free_energy_gap": max(
                        0.0,
                        float(snapshot["free_energy"] - exact_full["free_energy"]),
                    ),
                    "rank_free_energy_gap": max(
                        0.0,
                        float(snapshot["free_energy"] - exact_rank["free_energy"]),
                    ),
                    "full_gibbs_infidelity": max(
                        0.0, 1.0 - min(1.0, float(full_fidelity))
                    ),
                    "rank_gibbs_infidelity": max(
                        0.0, 1.0 - min(1.0, float(rank_fidelity))
                    ),
                    "largest_candidate_gradient": snapshot[
                        "largest_candidate_gradient"
                    ],
                    "largest_gradient_gate": snapshot["largest_gradient_gate"],
                }
            )
    finally:
        optimizer.selected_gates = final_gates
    return trajectory


def checkpoint_metadata(cli: argparse.Namespace, schedules: dict[float, list[float]]) -> dict:
    return {
        "num_sites": int(cli.num_sites),
        "num_bosons": int(cli.num_bosons),
        "rank": int(cli.rank),
        "J": float(cli.J),
        "schedules": {str(key): value for key, value in schedules.items()},
        "seeds": int(cli.seeds),
        "base_seed": int(cli.seed),
        "weight_mode": "joint_spherical",
        "hamiltonian_storage": cli.hamiltonian_storage,
        "adapt_iters": int(cli.adapt_iters),
        "grad_thr": float(cli.grad_thr),
        "adapt_top_k": int(cli.adapt_top_k),
        "candidate_maxiter": int(cli.candidate_maxiter),
        "candidate_gtol": float(cli.candidate_gtol),
        "candidate_improvement_thr": float(cli.candidate_improvement_thr),
        "candidate_restarts": int(cli.candidate_restarts),
        "candidate_init_amp": float(cli.candidate_init_amp),
        "symmetry_trigger": float(cli.symmetry_trigger),
        "bfgs_maxiter": int(cli.bfgs_maxiter),
        "bfgs_gtol": float(cli.bfgs_gtol),
    }


def write_checkpoint(path: Path, metadata: dict, runs: list[dict]) -> None:
    path.write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "metadata": metadata,
                "runs": runs,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def load_checkpoint(path: Path, metadata: dict, no_resume: bool) -> list[dict]:
    if not path.exists() or no_resume:
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Existing checkpoint has an incompatible schema.")
    if payload.get("metadata") != metadata:
        raise ValueError(
            "Existing checkpoint parameters differ from this request. "
            "Use --no_resume or a different output directory."
        )
    return list(payload.get("runs", []))


def run_grid(
    cli: argparse.Namespace,
    schedules: dict[float, list[float]],
    spectra: dict[float, object],
    checkpoint: Path,
    metadata: dict,
) -> list[dict]:
    runs = load_checkpoint(checkpoint, metadata, cli.no_resume)
    completed = {
        (float(row["interaction_over_J"]), float(row["beta"]), int(row["seed"]))
        for row in runs
    }
    total_requested = sum(len(betas) * cli.seeds for betas in schedules.values())
    # Complete one seed across the full temperature grid before starting the
    # next seed.  This produces a temperature-resolved result early while the
    # later passes quantify stochastic robustness.
    for seed_index in range(cli.seeds):
        for interaction_index, (interaction, betas) in enumerate(schedules.items()):
            spectrum = spectra[interaction]
            lambda_bh = interaction_lambda(interaction, cli.num_bosons, cli.J)
            for beta_index, beta in enumerate(betas):
                seed = int(cli.seed + 10000 * interaction_index + 100 * beta_index + seed_index)
                key = (float(interaction), float(beta), seed)
                if key in completed:
                    continue
                args = optimizer_args(cli, interaction=interaction, seed=seed)
                optimizer, result = run_optimizer(
                    args,
                    beta=float(beta),
                    m=int(cli.rank),
                    lambda_bh=lambda_bh,
                    seed_offset=0,
                )
                row = add_bh_diagnostics(args, optimizer, result.to_dict())
                row.update(
                    {
                        "interaction_over_J": float(interaction),
                        "lambda_bh": float(lambda_bh),
                        "seed": seed,
                        "method": "joint_spherical",
                        "protocol": "independent",
                        "adapt_trajectory": adapt_trajectory_diagnostics(
                            optimizer, float(beta), int(cli.rank)
                        ),
                        **tepid_error_budget(row, spectrum.eigenvalues),
                    }
                )
                runs.append(row)
                completed.add(key)
                write_checkpoint(checkpoint, metadata, runs)
                print(
                    f"checkpoint {len(runs)}/{total_requested}: U/J={interaction:g}, "
                    f"beta*J={beta:g}, seed={seed}, "
                    f"epsilon_max={row['composite_error']:.3e}",
                    flush=True,
                )
    return runs


def aggregate_runs(
    runs: list[dict], schedules: dict[float, list[float]]
) -> dict[float, list[dict]]:
    points: dict[float, list[dict]] = {}
    fields = (
        "dimensionless_free_energy_error",
        "energy_spectral_width_error",
        "entropy_log_dimension_error",
        "gibbs_infidelity",
        "composite_error",
    )
    for interaction, betas in schedules.items():
        interaction_points: list[dict] = []
        for beta in betas:
            selected = [
                row
                for row in runs
                if np.isclose(row["interaction_over_J"], interaction)
                and np.isclose(row["beta"], beta)
            ]
            if not selected:
                continue
            representative = sorted(selected, key=lambda row: row["free_energy"])[
                len(selected) // 2
            ]
            point = {
                "interaction_over_J": float(interaction),
                "beta": float(beta),
                "seed": int(representative["seed"]),
                "num_seeds": len(selected),
                "num_adapt_gates": int(representative["num_adapt_gates"]),
                "free_energy": float(representative["free_energy"]),
                "energy": float(representative["energy"]),
                "entropy": float(representative["entropy"]),
                "gibbs_fidelity": 1.0 - float(representative["full_gibbs_infidelity"]),
                "truncated_gibbs_infidelity": float(
                    representative["truncated_gibbs_infidelity"]
                ),
                "maximum_state_infidelity": float(
                    max(representative["state_infidelities"])
                ),
            }
            for field in fields:
                values = np.asarray([row[field] for row in selected], dtype=float)
                point[field] = float(representative[field])
                point[f"{field}_minimum"] = float(np.min(values))
                point[f"{field}_maximum"] = float(np.max(values))
            interaction_points.append(point)
        points[interaction] = interaction_points
    return points


def write_summary_csv(path: Path, points: dict[float, list[dict]]) -> None:
    rows = [point for interaction_points in points.values() for point in interaction_points]
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run three-site TEPID points across high-T/rank overlap windows.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--num_sites", type=int, default=3)
    parser.add_argument("--num_bosons", type=int, default=3)
    parser.add_argument("--rank", type=int, default=6)
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--weak_betas", default="0.70,1.00,1.20,1.50,1.90,2.40")
    parser.add_argument("--strong_betas", default="0.40,0.65,0.80,1.00,1.15,1.50")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=8100)
    parser.add_argument("--adapt_iters", type=int, default=10)
    parser.add_argument("--grad_thr", type=float, default=1e-8)
    parser.add_argument("--adapt_top_k", type=int, default=6)
    parser.add_argument("--candidate_maxiter", type=int, default=30)
    parser.add_argument("--candidate_gtol", type=float, default=1e-6)
    parser.add_argument("--candidate_improvement_thr", type=float, default=1e-10)
    parser.add_argument("--candidate_restarts", type=int, default=5)
    parser.add_argument("--candidate_init_amp", type=float, default=0.05)
    parser.add_argument("--symmetry_trigger", type=float, default=1e-6)
    parser.add_argument("--bfgs_maxiter", type=int, default=500)
    parser.add_argument("--bfgs_gtol", type=float, default=1e-10)
    parser.add_argument(
        "--hamiltonian_storage", choices=["dense", "bcoo"], default="dense"
    )
    parser.add_argument(
        "--output_dir", default="output/bh_multisite_high_t_overlap"
    )
    parser.add_argument("--replot_only", action="store_true")
    parser.add_argument("--no_resume", action="store_true")
    parser.add_argument("--skip_weak", action="store_true")
    parser.add_argument("--skip_strong", action="store_true")
    return parser.parse_args()


def main() -> None:
    cli = parse_args()
    if cli.num_sites != 3 or cli.num_bosons != 3:
        raise ValueError("This first numerical comparison targets L=N_B=3.")
    if cli.rank != 6:
        raise ValueError("This first numerical comparison targets rank m=6.")
    if cli.seeds < 1 or cli.seeds % 2 == 0:
        raise ValueError("Use a positive odd number of seeds for a genuine middle run.")
    schedules = {}
    if not cli.skip_weak:
        schedules[2.0 / 3.0] = csv_floats(cli.weak_betas)
    if not cli.skip_strong:
        schedules[4.0] = csv_floats(cli.strong_betas)
    if not schedules:
        raise ValueError("At least one interaction case must be enabled.")
    output_dir = Path(cli.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "three_site_tepid_checkpoint.json"
    metadata = checkpoint_metadata(cli, schedules)

    spectra = {
        interaction: bose_hubbard_spectrum(
            num_sites=cli.num_sites,
            num_bosons=cli.num_bosons,
            hopping=cli.J,
            interaction=interaction,
            periodic=False,
        )
        for interaction in schedules
    }
    if cli.replot_only:
        runs = load_checkpoint(checkpoint, metadata, no_resume=False)
    else:
        runs = run_grid(cli, schedules, spectra, checkpoint, metadata)
    points = aggregate_runs(runs, schedules)
    write_summary_csv(output_dir / "three_site_tepid_summary.csv", points)

    dense_betas = np.geomspace(0.02, 5.0, 1201)
    orders = [16, 24, 32, 48, 64]
    ranks = [4, 6, 8, 9]
    cases = []
    overlaps = []
    for interaction, spectrum in spectra.items():
        rows = analytical_rows(spectrum, dense_betas, orders, ranks)
        cases.append((spectrum, rows))
        overlaps.extend(
            overlap_table(
                rows,
                interaction=interaction,
                orders=orders,
                ranks=ranks,
                tolerance=1e-2,
            )
        )
    plot_observables(
        cases,
        overlaps,
        display_orders=[32, 48, 64],
        display_ranks=[4, 6, 8],
        chosen_order=48,
        chosen_rank=6,
        output=output_dir / "figure_J_three_site_bh_tepid_observables.png",
        tepid_points_by_interaction=points,
    )
    plot_overlap_summary(
        cases,
        overlaps,
        display_orders=[32, 48, 64],
        display_ranks=[4, 6, 8],
        all_orders=orders,
        all_ranks=ranks,
        chosen_order=48,
        chosen_rank=6,
        tolerance=1e-2,
        output=output_dir / "figure_K_three_site_bh_tepid_overlap.png",
        tepid_points_by_interaction=points,
    )
    print(f"Wrote TEPID summary and figures to {output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
