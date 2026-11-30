#!/usr/bin/env python3
"""Finite-temperature BKC validation and weak-Kerr pilot.

This calculation is intentionally staged.  It first checks the quadratic
bosonic Kitaev chain against its analytic Bogoliubov spectrum and against
successively larger local Fock cutoffs.  It then prepares a finite-rank,
even-parity thermal ensemble using a common Gaussian CV circuit.  Finally the
same circuit is used as the warm start for a weak repulsive Kerr perturbation.

The variational gates use exponentials of the *truncated* anti-Hermitian
squeezing generators (``SU`` and ``S2U``).  They are exactly unitary in the
finite numerical space, so all retained TEPID branches remain orthonormal.
This does not remove the physical cutoff systematic: every reported result
also monitors convergence with the local dimension and the Gibbs probability
on the cutoff boundary.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext, redirect_stdout
import io
import json
from pathlib import Path
import sys
import time

import jax.numpy as jnp
import numpy as np


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
for directory in (REPOSITORY_ROOT / "scripts", REPOSITORY_ROOT / "experiments"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from bh_multisite_tepid_overlap import adapt_trajectory_diagnostics
from gate_pools import generate_gate_pool_BKC_all_to_all
from run_tepid_bh_plots import add_bh_diagnostics
from tepid_ho_ansatz import occupations_from_fock_index, pool_tuples_to_specs
from tepid_ho_hamiltonian import bosonic_kitaev_hamiltonian
from tepid_sector import select_bkc_reference_states
from tepid_ho_optimization import TEPIDGenericAdaptOptimizer


SCHEMA_VERSION = "cv-tepid.bkc-thermal-pilot.v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--stage", choices=("scan", "quadratic", "kerr", "all"), default="all"
    )
    parser.add_argument("--num_sites", type=int, default=3)
    parser.add_argument("--cutoff", type=int, default=6)
    parser.add_argument("--cutoff_scan", default="4,6,8")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--beta", type=float, default=2.0)
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--pairing", type=float, default=0.5)
    parser.add_argument("--mu", type=float, default=-3.1)
    parser.add_argument(
        "--weak_kerr",
        type=float,
        default=-0.2,
        help="Kerr U in H_BKC - U/2 sum n(n-1); negative U is repulsive.",
    )
    parser.add_argument("--quadratic_gates", type=int, default=30)
    parser.add_argument("--kerr_total_gates", type=int, default=60)
    parser.add_argument("--seed", type=int, default=31600)
    parser.add_argument("--bfgs_maxiter", type=int, default=500)
    parser.add_argument("--bfgs_gtol", type=float, default=1e-10)
    parser.add_argument("--grad_thr", type=float, default=1e-8)
    parser.add_argument(
        "--output_dir", default="output/bkc_thermal_pilot"
    )
    parser.add_argument(
        "--quadratic_checkpoint",
        help="Quadratic checkpoint to use for a standalone Kerr stage.",
    )
    parser.add_argument("--no_resume", action="store_true")
    parser.add_argument("--verbose_optimizer", action="store_true")
    return parser.parse_args()


def fock_basis(cutoff: int, num_sites: int) -> list[tuple[int, ...]]:
    return [
        occupations_from_fock_index(index, cutoff, num_sites)
        for index in range(cutoff**num_sites)
    ]


def parity_basis(cutoff: int, num_sites: int, parity: int = 0):
    states = [
        state
        for state in fock_basis(cutoff, num_sites)
        if sum(state) % 2 == int(parity)
    ]
    return states


def reduced_hamiltonian(
    *,
    cutoff: int,
    num_sites: int,
    hopping: float,
    pairing: float,
    chemical_potential: float,
    kerr_interaction: float,
) -> tuple[jnp.ndarray, list[tuple[int, ...]]]:
    basis = fock_basis(cutoff, num_sites)
    even_states = [state for state in basis if sum(state) % 2 == 0]
    position = {state: index for index, state in enumerate(basis)}
    even_indices = np.asarray([position[state] for state in even_states], dtype=int)
    full = np.asarray(
        bosonic_kitaev_hamiltonian(
            cutoff=cutoff,
            num_sites=num_sites,
            hopping=hopping,
            pairing=pairing,
            chemical_potential=chemical_potential,
            kerr_interaction=kerr_interaction,
            periodic=True,
        ),
        dtype=np.complex128,
    )
    reduced = full[np.ix_(even_indices, even_indices)]
    return jnp.asarray(reduced), even_states


def retained_seed_states(
    even_basis: list[tuple[int, ...]],
    rank: int,
    hamiltonian=None,
) -> list[tuple[int, ...]]:
    """Return occupation-aware BKC Fock references when H is available.

    The optional fallback preserves compatibility with old analysis files that
    stored only the basis.  New calculations always supply the Hamiltonian and
    therefore use the fixed-number proxy to choose low-energy occupations.
    """
    if hamiltonian is not None:
        return select_bkc_reference_states(
            hamiltonian,
            even_basis,
            rank,
        )
    ordered = sorted(even_basis, key=lambda state: (sum(state), state))
    if rank < 1 or rank > len(ordered):
        raise ValueError(f"rank must lie in [1,{len(ordered)}].")
    return ordered[:rank]


def bkc_gate_pool(num_sites: int, include_kerr: bool) -> list[tuple[str, list[int], int]]:
    """Compatibility wrapper for the shared paper-matched BKC pool."""
    return generate_gate_pool_BKC_all_to_all(
        num_sites,
        include_kerr=include_kerr,
    )


def quadratic_bdg_thermodynamics(
    *, num_sites: int, hopping: float, pairing: float, chemical_potential: float,
    beta: float,
) -> dict:
    momenta = 2.0 * np.pi * np.arange(num_sites) / num_sites
    xi = -2.0 * hopping * np.cos(momenta) - chemical_potential
    delta_k = 2.0 * pairing * np.cos(momenta)
    radicand = xi**2 - delta_k**2
    if np.any(xi <= 0.0) or np.any(radicand <= 0.0):
        raise ValueError("The requested quadratic BKC point is not dynamically stable.")
    frequencies = np.sqrt(radicand)
    ground_energy = 0.5 * float(np.sum(frequencies - xi))
    q = np.exp(-beta * frequencies)
    ordinary = float(np.prod(1.0 / (1.0 - q)))
    parity_twisted = float(np.prod(1.0 / (1.0 + q)))
    even_partition_without_ground = 0.5 * (ordinary + parity_twisted)
    free_energy = ground_energy - np.log(even_partition_without_ground) / beta
    ordinary_excitation_energy = float(
        np.sum(frequencies * q / (1.0 - q))
    )
    twisted_excitation_energy = float(
        -np.sum(frequencies * q / (1.0 + q))
    )
    energy = ground_energy + (
        ordinary * ordinary_excitation_energy
        + parity_twisted * twisted_excitation_energy
    ) / (ordinary + parity_twisted)
    return {
        "momenta": momenta.tolist(),
        "xi": xi.tolist(),
        "pairing_modes": delta_k.tolist(),
        "frequencies": frequencies.tolist(),
        "ground_energy": ground_energy,
        "free_energy_even_parity": float(free_energy),
        "energy_even_parity": float(energy),
        "entropy_even_parity": float(beta * (energy - free_energy)),
    }


def exact_cutoff_row(cli: argparse.Namespace, cutoff: int, kerr: float) -> dict:
    hamiltonian, basis = reduced_hamiltonian(
        cutoff=cutoff,
        num_sites=cli.num_sites,
        hopping=cli.J,
        pairing=cli.pairing,
        chemical_potential=cli.mu,
        kerr_interaction=kerr,
    )
    eigenvalues, eigenvectors = np.linalg.eigh(np.asarray(hamiltonian))
    shifted = eigenvalues - eigenvalues[0]
    probabilities = np.exp(-cli.beta * shifted)
    probabilities /= np.sum(probabilities)
    free_energy = float(
        eigenvalues[0] - np.log(np.sum(np.exp(-cli.beta * shifted))) / cli.beta
    )
    density_diagonal = (np.abs(eigenvectors) ** 2) @ probabilities
    boundary_probability = float(
        sum(
            probability
            for state, probability in zip(basis, density_diagonal)
            if max(state) == cutoff - 1
        )
    )
    mean_total_occupation = float(
        sum(
            probability * sum(state)
            for state, probability in zip(basis, density_diagonal)
        )
    )
    omitted = float(np.sum(probabilities[cli.rank :]))
    rank_free_energy = float(
        eigenvalues[0]
        - np.log(np.sum(np.exp(-cli.beta * shifted[: cli.rank]))) / cli.beta
    )
    return {
        "cutoff": int(cutoff),
        "local_maximum_occupation": int(cutoff - 1),
        "even_sector_dimension": int(len(basis)),
        "kerr_interaction": float(kerr),
        "ground_energy": float(eigenvalues[0]),
        "free_energy": free_energy,
        "energy": float(np.dot(probabilities, eigenvalues)),
        "entropy": float(
            -np.sum(probabilities * np.log(np.clip(probabilities, 1e-300, 1.0)))
        ),
        "mean_total_occupation": mean_total_occupation,
        "boundary_probability": boundary_probability,
        "rank": int(cli.rank),
        "omitted_thermal_probability": omitted,
        "rank_free_energy": rank_free_energy,
        "rank_free_energy_gap": rank_free_energy - free_energy,
    }


def diagnostic_args(cli: argparse.Namespace):
    return argparse.Namespace(degeneracy_tol=1e-8, fidelity_eig_tol=1e-14)


def run_variational_case(
    cli: argparse.Namespace,
    *,
    name: str,
    kerr: float,
    target_gates: int,
    initial_result: dict | None,
) -> tuple[dict, TEPIDGenericAdaptOptimizer]:
    hamiltonian, basis = reduced_hamiltonian(
        cutoff=cli.cutoff,
        num_sites=cli.num_sites,
        hopping=cli.J,
        pairing=cli.pairing,
        chemical_potential=cli.mu,
        kerr_interaction=kerr,
    )
    seeds = retained_seed_states(basis, cli.rank, hamiltonian)
    initial_gates = 0 if initial_result is None else len(initial_result["selected_gates"])
    if target_gates < initial_gates:
        raise ValueError("target_gates cannot be smaller than the warm start.")
    optimizer = TEPIDGenericAdaptOptimizer(
        cutoff_N=cli.cutoff - 1,
        beta=cli.beta,
        hamiltonian=hamiltonian,
        m=cli.rank,
        c_states=seeds,
        num_sites=cli.num_sites,
        gate_pool=bkc_gate_pool(cli.num_sites, include_kerr=(kerr != 0.0)),
        periodic_pool=True,
        adapt_iters=target_gates - initial_gates,
        grad_threshold=cli.grad_thr,
        lookahead_top_k=None,
        bfgs_maxiter=cli.bfgs_maxiter,
        bfgs_gtol=cli.bfgs_gtol,
        seed=cli.seed + (0 if kerr == 0.0 else 1000),
        exact_compare=True,
        simulation_basis_states=basis,
        weight_mode="ritz_profiled",
        adapt_objective="thermal",
    )
    started = time.perf_counter()
    output_context = (
        nullcontext() if cli.verbose_optimizer else redirect_stdout(io.StringIO())
    )
    with output_context:
        result = optimizer.run(
            initial_selected_gates=(
                None if initial_result is None else initial_result["selected_gates"]
            ),
            initial_theta_params=(
                None if initial_result is None else initial_result["theta_params"]
            ),
            initial_weight_params=(
                None if initial_result is None else initial_result.get("weight_params", [])
            ),
        )
    elapsed = time.perf_counter() - started
    row = add_bh_diagnostics(
        diagnostic_args(cli), optimizer, result.to_dict()
    )
    trajectory = adapt_trajectory_diagnostics(optimizer, cli.beta, cli.rank)
    theta = jnp.asarray(row["theta_params"], dtype=jnp.float64)
    states = np.asarray(optimizer.state_ensemble(theta), dtype=np.complex128)
    gram = np.conj(states.T) @ states
    density = np.asarray(
        optimizer.density_matrix(jnp.empty((0,), dtype=jnp.float64), theta),
        dtype=np.complex128,
    )
    diagonal = np.real(np.diag(density))
    boundary_probability = float(
        sum(
            probability
            for state, probability in zip(basis, diagonal)
            if max(state) == cli.cutoff - 1
        )
    )
    row.update(
        {
            "case": name,
            "model": "quadratic_bkc" if kerr == 0.0 else "bkc_plus_kerr",
            "kerr_interaction": float(kerr),
            "runtime_seconds": float(elapsed),
            "native_gate_count": int(row["num_adapt_gates"]),
            "adapt_trajectory": trajectory,
            "rank_free_energy_gap": float(
                row["free_energy"] - row["exact_truncated_free_energy"]
            ),
            "rank_gibbs_infidelity": float(row["truncated_gibbs_infidelity"]),
            "maximum_gram_error": float(
                np.max(np.abs(gram - np.eye(cli.rank)))
            ),
            "tepid_boundary_probability": boundary_probability,
            "gate_type_counts": {
                gate_name: sum(
                    selected[0] == gate_name for selected in row["selected_gates"]
                )
                for gate_name in sorted(
                    {selected[0] for selected in row["selected_gates"]}
                )
            },
        }
    )
    print(
        f"completed {name}: gates={row['num_adapt_gates']}, "
        f"rank_dF={row['rank_free_energy_gap']:.6e}, "
        f"rank_inf={row['rank_gibbs_infidelity']:.6e}, "
        f"runtime={elapsed:.1f}s",
        flush=True,
    )
    return row, optimizer


def write_payload(path: Path, metadata: dict, scan: list[dict], runs: list[dict]):
    path.write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "metadata": metadata,
                "cutoff_scan": scan,
                "runs": runs,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> None:
    cli = parse_args()
    if min(cli.num_sites, cli.cutoff, cli.rank) < 1:
        raise ValueError("num_sites, cutoff, and rank must be positive.")
    if cli.beta <= 0 or cli.J <= 0:
        raise ValueError("beta and J must be positive.")
    cutoff_values = [
        int(item.strip()) for item in cli.cutoff_scan.split(",") if item.strip()
    ]
    if not cutoff_values or min(cutoff_values) < 2:
        raise ValueError("cutoff_scan must contain local dimensions >= 2.")
    output_dir = Path(cli.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "checkpoint.json"
    metadata = {
        "num_sites": int(cli.num_sites),
        "cutoff": int(cli.cutoff),
        "cutoff_scan": cutoff_values,
        "rank": int(cli.rank),
        "beta": float(cli.beta),
        "J": float(cli.J),
        "pairing": float(cli.pairing),
        "chemical_potential": float(cli.mu),
        "weak_kerr": float(cli.weak_kerr),
        "quadratic_gates": int(cli.quadratic_gates),
        "kerr_total_gates": int(cli.kerr_total_gates),
        "seed": int(cli.seed),
        "bfgs_maxiter": int(cli.bfgs_maxiter),
        "bfgs_gtol": float(cli.bfgs_gtol),
        "grad_thr": float(cli.grad_thr),
        "construction_objective": "physical_beta_ritz_free_energy",
        "final_objective": "physical_beta_ritz_free_energy",
        "gate_cost_convention": "each one- or two-parameter CV gate counts once",
        "quadratic_warm_start_checkpoint": (
            None
            if cli.quadratic_checkpoint is None
            else str(Path(cli.quadratic_checkpoint).resolve())
        ),
    }
    scan: list[dict] = []
    runs: list[dict] = []
    if checkpoint.exists() and not cli.no_resume:
        payload = json.loads(checkpoint.read_text(encoding="utf-8"))
        if payload.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Checkpoint schema mismatch; use --no_resume.")
        if payload.get("metadata") != metadata:
            raise ValueError("Checkpoint metadata mismatch; use another directory.")
        scan = list(payload.get("cutoff_scan", []))
        runs = list(payload.get("runs", []))

    if cli.stage in {"scan", "all"} and not scan:
        analytic = quadratic_bdg_thermodynamics(
            num_sites=cli.num_sites,
            hopping=cli.J,
            pairing=cli.pairing,
            chemical_potential=cli.mu,
            beta=cli.beta,
        )
        scan.append({"family": "quadratic_analytic", **analytic})
        for kerr in (0.0, cli.weak_kerr):
            for cutoff in cutoff_values:
                scan.append(exact_cutoff_row(cli, cutoff, kerr))
        write_payload(checkpoint, metadata, scan, runs)

    quadratic_row = next(
        (row for row in runs if row.get("case") == "quadratic"), None
    )
    quadratic_optimizer = None
    if cli.stage in {"quadratic", "all"} and quadratic_row is None:
        quadratic_initial = None
        if cli.quadratic_checkpoint is not None:
            source = json.loads(Path(cli.quadratic_checkpoint).read_text())
            quadratic_initial = next(
                row for row in source["runs"] if row.get("case") == "quadratic"
            )
        quadratic_row, quadratic_optimizer = run_variational_case(
            cli,
            name="quadratic",
            kerr=0.0,
            target_gates=cli.quadratic_gates,
            initial_result=quadratic_initial,
        )
        runs.append(quadratic_row)
        write_payload(checkpoint, metadata, scan, runs)

    if cli.stage in {"kerr", "all"} and not any(
        row.get("case") == "weak_kerr" for row in runs
    ):
        if quadratic_row is None and cli.quadratic_checkpoint is not None:
            source = json.loads(Path(cli.quadratic_checkpoint).read_text())
            quadratic_row = next(
                row for row in source["runs"] if row.get("case") == "quadratic"
            )
        if quadratic_row is None:
            raise ValueError("The weak-Kerr stage requires a quadratic checkpoint.")
        weak_row, _ = run_variational_case(
            cli,
            name="weak_kerr",
            kerr=cli.weak_kerr,
            target_gates=cli.kerr_total_gates,
            initial_result=quadratic_row,
        )
        runs.append(weak_row)
        write_payload(checkpoint, metadata, scan, runs)

    print(f"Saved BKC thermal pilot to {checkpoint}")


if __name__ == "__main__":
    main()
