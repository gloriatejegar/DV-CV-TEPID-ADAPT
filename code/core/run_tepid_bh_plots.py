"""Generate paper-style TEPID-ADAPT plots for a two-site Bose-Hubbard model.

The figures mirror the coupled-oscillator plots in ``run_tepid_ho_plots.py``:

A. State, Gibbs-state, eigenenergy, and free-energy accuracy at ``beta0``.
B. Relative free-energy error versus beta, including fixed-unitary transfer.
C. Relative free-energy error versus Lambda_BH = N_B U_paper/J at ``beta0``.

The default model is the canonical two-site, two-boson sector with J=1 and
``Lambda_BH=-4`` in the earlier paper's convention, corresponding to
``U_code=+2`` in this repository.
The Hamiltonian is constructed directly in the fixed-particle-number basis and
may use dense JAX or ``jax.experimental.sparse.BCOO`` storage.
"""
from __future__ import annotations

import argparse
from tepid_budgets import optional_nonnegative_limit
from contextlib import nullcontext, redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile

import jax
import jax.numpy as jnp

# Keep Matplotlib/font discovery inside a writable cache on managed laptops and
# compute nodes. An explicitly configured user value still takes precedence.
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "cv_tepid_matplotlib_cache"),
)

import matplotlib.pyplot as plt
import numpy as np

from gate_pools import (
    generate_gate_pool_BH_canonical,
    generate_gate_pool_BH_canonical_plus_pairs,
    generate_gate_pool_BH_generalized,
)
from run_tepid_ho_plots import (
    automatic_log_limits,
    csv_floats,
    csv_ints,
    density_matrix_from_spectral_data,
    evaluate_fixed_unitary_at_beta,
    fidelity_with_degenerate_subspace,
    format_log_axis,
    plot_beta_transfer,
    plot_state_accuracy,
    positive_for_log,
    project_to_density_matrix,
    relative_error,
    save_json,
    truncated_exact_free_energy,
    uhlmann_fidelity,
)
from tepid_ho_hamiltonian import exact_thermal_from_matrix
from tepid_ho_optimization import (
    DEFAULT_MAX_ADAPT_GATES,
    LATTICE_SCAN_RANK_ERROR_FLOOR,
    LATTICE_SCAN_RANK_ERROR_RATIO,
    LATTICE_SCAN_WEIGHT_MODE,
    TEPIDGenericAdaptOptimizer,
    TEPIDResult,
    canonical_initial_weight_strategy,
)
from tepid_ho_ansatz import pool_tuples_to_specs
from tepid_sector import (
    bose_hubbard_sector_hamiltonian,
    matrix_to_dense,
)

jax.config.update("jax_enable_x64", True)

REFERENCE_SCHEMA_VERSION = "cv-tepid.bose-hubbard-plots.v1"


def compact_reference_payload(
    run_metadata: dict,
    beta0_results: dict,
    beta_payload: dict,
    interaction_payload: dict,
    *,
    provenance: dict | None = None,
) -> dict:
    """Return a compact, plot-complete, versioned scientific dataset."""
    figure_a_fields = (
        "m",
        "beta",
        "free_energy",
        "exact_free_energy",
        "exact_truncated_free_energy",
        "mu",
        "num_adapt_gates",
        "selected_gate_parameters",
        "state_infidelities",
        "state_energy_relative_errors",
        "truncated_gibbs_infidelity",
        "full_gibbs_infidelity",
        "truncated_free_energy_relative_error",
        "relative_free_energy_error",
    )

    compact_a = {}
    for rank, row in beta0_results.items():
        compact_a[str(rank)] = {
            field: row[field] for field in figure_a_fields if field in row
        }

    compact_b = {}
    for rank, row in beta_payload.items():
        compact_b[str(rank)] = {
            field: row[field]
            for field in (
                "vqa_beta",
                "vqa_relative_error",
                "transfer_beta",
                "transfer_relative_error",
            )
        }

    compact_c = {}
    for rank, row in interaction_payload.items():
        compact_c[str(rank)] = {
            "lambda_bh": row["lambda_bh"],
            "relative_free_energy_error": row["relative_free_energy_error"],
        }

    return {
        "schema_version": REFERENCE_SCHEMA_VERSION,
        "metadata": dict(run_metadata),
        "provenance": {} if provenance is None else dict(provenance),
        "figures": {
            "A": compact_a,
            "B": compact_b,
            "C": compact_c,
        },
    }


def load_reference_payload(path: Path) -> dict:
    """Load and minimally validate a versioned plot reference dataset."""
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("schema_version") != REFERENCE_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported reference-data schema {payload.get('schema_version')!r}; "
            f"expected {REFERENCE_SCHEMA_VERSION!r}."
        )
    figures = payload.get("figures")
    if not isinstance(figures, dict) or set(figures) != {"A", "B", "C"}:
        raise ValueError("Reference data must contain Figures A, B, and C.")
    converted = dict(payload)
    converted["figures"] = {
        figure: {int(rank): row for rank, row in rows.items()}
        for figure, rows in figures.items()
    }
    return converted


def regenerate_plots_from_reference(
    args: argparse.Namespace,
    payload: dict,
    output_dir: Path,
) -> None:
    """Regenerate all three paper figures without running an optimizer."""
    output_dir.mkdir(parents=True, exist_ok=True)
    args.beta0 = float(payload["metadata"]["beta0"])
    plot_state_accuracy(
        args,
        payload["figures"]["A"],
        output_dir / "figure_A_state_accuracy.png",
    )
    plot_beta_transfer(
        args,
        payload["figures"]["B"],
        output_dir / "figure_B_beta_transfer.png",
    )
    plot_interaction_scan(
        args,
        payload["figures"]["C"],
        output_dir / "figure_C_interaction_scan.png",
    )


def code_interaction_from_lambda(
    hopping: float,
    num_bosons: int,
    lambda_bh: float,
) -> float:
    """Return ``U`` for ``Lambda_BH=N_B U/J`` and ``-U n(n-1)/2``.

    Negative ``U`` and negative ``Lambda_BH`` denote repulsive interactions.
    """
    if hopping <= 0:
        raise ValueError("J must be positive when scanning Lambda_BH.")
    if num_bosons <= 0:
        raise ValueError("N_B must be positive when defining Lambda_BH.")
    return float(lambda_bh) * float(hopping) / float(num_bosons)


def ordered_sector_seeds(
    hamiltonian,
    basis: list[tuple[int, ...]],
) -> list[tuple[int, ...]]:
    """Order Fock seeds by the diagonal energy used for the warm start.

    Ties preserve the deterministic sector-basis order. This is the canonical
    Bose-Hubbard analogue of the oscillator script's energy-shell ordering.
    """
    dense = np.asarray(matrix_to_dense(hamiltonian), dtype=np.complex128)
    diagonal = np.real(np.diag(dense))
    order = sorted(range(len(basis)), key=lambda index: (diagonal[index], index))
    return [basis[index] for index in order]


def projected_free_energy_sector_seeds(
    hamiltonian,
    basis: list[tuple[int, ...]],
    *,
    beta: float,
    rank: int,
) -> list[tuple[int, ...]]:
    """Greedily select Fock references by their projected free energy.

    Starting from an empty reference space, add the unused Fock state that
    minimizes the exact Gibbs free energy of the Hamiltonian principal
    submatrix in the enlarged space.  This uses only classically accessible
    matrix elements between candidate reference states; it does not use the
    eigenvectors of the full Bose--Hubbard Hamiltonian.

    The selected ``rank`` states are returned first.  Remaining states follow
    in diagonal-energy order so callers can safely inspect a complete,
    deterministic ordering.
    """
    beta = float(beta)
    rank = int(rank)
    if beta <= 0.0:
        raise ValueError("beta must be positive for projected-free-energy seeds.")
    if rank < 1 or rank > len(basis):
        raise ValueError(
            f"rank must satisfy 1 <= rank <= {len(basis)}, received {rank}."
        )

    dense = np.asarray(matrix_to_dense(hamiltonian), dtype=np.complex128)

    def projected_free_energy(indices: list[int]) -> float:
        projected = dense[np.ix_(indices, indices)]
        eigenvalues = np.linalg.eigvalsh(projected).real
        scaled = -beta * eigenvalues
        maximum = float(np.max(scaled))
        log_partition = maximum + float(
            np.log(np.sum(np.exp(scaled - maximum)))
        )
        return -log_partition / beta

    selected: list[int] = []
    remaining = set(range(len(basis)))
    while len(selected) < rank:
        best_index = min(
            remaining,
            key=lambda index: (
                projected_free_energy(selected + [index]),
                index,
            ),
        )
        selected.append(best_index)
        remaining.remove(best_index)

    basis_indices = {state: index for index, state in enumerate(basis)}
    diagonal_order = [
        basis_indices[state] for state in ordered_sector_seeds(hamiltonian, basis)
    ]
    complete_order = selected + [
        index for index in diagonal_order if index in remaining
    ]
    return [basis[index] for index in complete_order]


def select_sector_seeds(
    hamiltonian,
    basis: list[tuple[int, ...]],
    strategy: str,
    *,
    beta: float | None = None,
    rank: int | None = None,
) -> list[tuple[int, ...]]:
    """Select a deterministic reference ordering for the rank-m mixture."""
    if strategy == "sector_order":
        return list(basis)
    if strategy == "diagonal_energy":
        return ordered_sector_seeds(hamiltonian, basis)
    if strategy == "projected_free_energy":
        if beta is None or rank is None:
            raise ValueError(
                "projected_free_energy requires explicit beta and rank."
            )
        return projected_free_energy_sector_seeds(
            hamiltonian,
            basis,
            beta=beta,
            rank=rank,
        )
    raise ValueError(f"Unknown seed strategy {strategy!r}.")


def open_chain_normal_mode_sector_seeds(
    basis: list[tuple[int, ...]],
    *,
    hopping: float,
) -> list[tuple[int, ...]]:
    """Order Fock labels by the noninteracting open-chain normal-mode energy.

    The returned tuples are still ordinary occupation labels.  In conjunction
    with :func:`open_chain_normal_mode_circuit`, position ``k`` is interpreted
    as occupation of the ``k``-th single-particle standing-wave mode.
    """
    if not basis:
        raise ValueError("basis must not be empty.")
    num_sites = len(basis[0])
    if any(len(state) != num_sites for state in basis):
        raise ValueError("All basis states must have the same number of sites.")
    mode = np.arange(1, num_sites + 1, dtype=float)
    energies = -2.0 * float(hopping) * np.cos(
        np.pi * mode / (num_sites + 1)
    )
    return sorted(
        basis,
        key=lambda state: (
            # Analytically degenerate standing-wave configurations can differ
            # by a few ulps when their sums are accumulated in another order.
            # Quantizing only the sorting key keeps the reference selection
            # reproducible across machines; the Hamiltonian itself is untouched.
            round(float(np.dot(np.asarray(state, dtype=float), energies)), 12),
            tuple(-int(number) for number in state),
        ),
    )


def open_chain_normal_mode_circuit(
    num_sites: int,
) -> tuple[list[tuple[str, list[int], int]], list[float]]:
    """Compile the open-chain standing-wave transform into adjacent BSY gates.

    A row-Givens elimination of the real sine-transform matrix produces the
    nearest-neighbor interferometer.  Diagonal signs left by the elimination
    only change reference-state phases and can therefore be omitted.
    """
    num_sites = int(num_sites)
    if num_sites < 1:
        raise ValueError("num_sites must be positive.")
    site = np.arange(1, num_sites + 1, dtype=float)[:, None]
    mode = np.arange(1, num_sites + 1, dtype=float)[None, :]
    transform = np.sqrt(2.0 / (num_sites + 1)) * np.sin(
        np.pi * site * mode / (num_sites + 1)
    )

    reduced = np.array(transform, dtype=float, copy=True)
    elimination: list[tuple[int, int, float]] = []
    for column in range(num_sites - 1):
        for row in range(num_sites - 1, column, -1):
            upper = row - 1
            x = float(reduced[upper, column])
            y = float(reduced[row, column])
            radius = float(np.hypot(x, y))
            if radius < 1e-14:
                continue
            cosine = x / radius
            sine = -y / radius
            rotation = np.eye(num_sites)
            rotation[np.ix_([upper, row], [upper, row])] = (
                (cosine, -sine),
                (sine, cosine),
            )
            reduced = rotation @ reduced
            elimination.append(
                (upper, row, float(np.arctan2(sine, cosine)))
            )

    off_diagonal = reduced - np.diag(np.diag(reduced))
    if np.linalg.norm(off_diagonal) > 1e-10:
        raise RuntimeError("Normal-mode Givens compilation failed.")
    gates = [
        ("BSY", [upper, lower], 1)
        for upper, lower, _ in reversed(elimination)
    ]
    parameters = [-angle for _, _, angle in reversed(elimination)]
    return gates, parameters


def build_sector(args: argparse.Namespace, lambda_bh: float):
    interaction = code_interaction_from_lambda(
        args.J,
        args.num_bosons,
        lambda_bh,
    )
    return bose_hubbard_sector_hamiltonian(
        num_bosons=args.num_bosons,
        num_sites=args.num_sites,
        cutoff=args.cutoff_N + 1,
        hopping=args.J,
        interaction=interaction,
        chemical_potential=args.mu,
        periodic=args.bh_periodic,
        storage=args.hamiltonian_storage,
    )


def build_bh_gate_pool(args: argparse.Namespace):
    """Build the requested canonical or generalized fixed-number pool."""
    strategy = getattr(args, "pool_strategy", "canonical")
    if strategy == "canonical":
        return generate_gate_pool_BH_canonical(
            args.num_sites,
            periodic=args.periodic_pool,
        )
    if strategy == "split_local":
        return generate_gate_pool_BH_generalized(
            args.num_sites,
            periodic=args.periodic_pool,
            all_to_all=False,
            include_pair_hopping=False,
        )
    if strategy == "canonical_plus_pairs":
        return generate_gate_pool_BH_canonical_plus_pairs(
            args.num_sites,
            periodic=args.periodic_pool,
        )
    if strategy in {"canonical_plus_pairs_agp1", "canonical_plus_pairs_agped"}:
        pool = generate_gate_pool_BH_canonical_plus_pairs(
            args.num_sites,
            periodic=args.periodic_pool,
        )
        macro_name = "AGP1" if strategy.endswith("agp1") else "AGPED"
        pool.append((macro_name, list(range(args.num_sites)), 1))
        return pool
    if strategy == "canonical_plus_doubles":
        from gate_pools import generate_gate_pool_BH_canonical_plus_doubles

        return generate_gate_pool_BH_canonical_plus_doubles(
            args.num_sites,
            periodic=args.periodic_pool,
        )
    if strategy == "canonical_all_to_all":
        from gate_pools import generate_gate_pool_BH_canonical_all_to_all

        return generate_gate_pool_BH_canonical_all_to_all(args.num_sites)
    if strategy == "canonical_all_to_all_plus_pairs":
        from gate_pools import (
            generate_gate_pool_BH_canonical_all_to_all_plus_pairs,
        )

        return generate_gate_pool_BH_canonical_all_to_all_plus_pairs(
            args.num_sites
        )
    if strategy == "generalized_local":
        return generate_gate_pool_BH_generalized(
            args.num_sites,
            periodic=args.periodic_pool,
            all_to_all=False,
            include_pair_hopping=True,
        )
    if strategy == "generalized_all_to_all":
        return generate_gate_pool_BH_generalized(
            args.num_sites,
            periodic=args.periodic_pool,
            all_to_all=True,
            include_pair_hopping=True,
        )
    raise ValueError(f"Unknown Bose-Hubbard pool strategy {strategy!r}.")


def run_optimizer(
    args: argparse.Namespace,
    *,
    beta: float,
    m: int,
    lambda_bh: float,
    seed_offset: int = 0,
    initial_result: dict | None = None,
    completed_result: dict | None = None,
) -> tuple[TEPIDGenericAdaptOptimizer, object]:
    hamiltonian, sector_basis = build_sector(args, lambda_bh)
    explicit_seed_states = getattr(args, "explicit_c_states", None)
    if explicit_seed_states is not None:
        seed_states = [tuple(int(number) for number in state) for state in explicit_seed_states]
        if len(seed_states) != int(m):
            raise ValueError("explicit_c_states must contain exactly m states.")
        if any(state not in sector_basis for state in seed_states):
            raise ValueError("explicit_c_states contains a state outside the sector basis.")
    elif args.seed_strategy == "normal_mode":
        if bool(args.bh_periodic):
            raise ValueError(
                "The current normal-mode initializer implements open chains only."
            )
        seed_states = open_chain_normal_mode_sector_seeds(
            sector_basis,
            hopping=float(args.J),
        )[: int(m)]
    else:
        seed_states = select_sector_seeds(
            hamiltonian,
            sector_basis,
            args.seed_strategy,
            beta=beta,
            rank=m,
        )[: int(m)]
    gate_pool = build_bh_gate_pool(args)

    optimizer = TEPIDGenericAdaptOptimizer(
        cutoff_N=args.cutoff_N,
        beta=float(beta),
        hamiltonian=hamiltonian,
        m=int(m),
        c_states=seed_states,
        hbar=1.0,
        omega=1.0,
        num_sites=args.num_sites,
        gate_pool=gate_pool,
        periodic_pool=args.periodic_pool,
        adapt_iters=args.adapt_iters,
        max_adapt_gates=getattr(args, "max_adapt_gates", DEFAULT_MAX_ADAPT_GATES),
        grad_threshold=args.grad_thr,
        lookahead_top_k=args.adapt_top_k,
        candidate_selection_policy=getattr(args, "candidate_selection_policy", "top_k_only"),
        lookahead_workers=getattr(args, "lookahead_workers", 4),
        candidate_restart_workers=(
            getattr(args, "candidate_restart_workers", None)
            or getattr(args, "lookahead_workers", 4)
        ),
        candidate_maxiter=args.candidate_maxiter,
        candidate_gtol=args.candidate_gtol,
        candidate_improvement_threshold=args.candidate_improvement_thr,
        bfgs_maxiter=args.bfgs_maxiter,
        bfgs_gtol=args.bfgs_gtol,
        routine_gate_window=getattr(args, "routine_gate_window", 10),
        full_reopt_gate_interval=getattr(args, "full_reopt_gate_interval", 10),
        adaptive_routine_gtol=getattr(args, "adaptive_routine_gtol", True),
        cache_routine_prefix=getattr(args, "cache_routine_prefix", True),
        near_rank_target_factor=getattr(args, "near_rank_target_factor", 0.0),
        seed=args.seed + int(seed_offset),
        exact_compare=bool(getattr(args, "exact_compare", True)),
        simulation_basis_states=sector_basis,
        weight_mode=args.weight_mode,
        initial_weight_strategy=getattr(
            args, "initial_weight_strategy", "diagonal_boltzmann"
        ),
        candidate_restarts=args.candidate_restarts,
        candidate_init_amp=args.candidate_init_amp,
        symmetry_trigger=args.symmetry_trigger,
        insertion_escape=getattr(args, "insertion_escape", False),
        insertion_top_k=getattr(args, "insertion_top_k", 8),
        insertion_cooldown=getattr(args, "insertion_cooldown", 5),
        insertion_recent_positions=getattr(args, "insertion_recent_positions", 10),
        selection_rule=getattr(args, "selection_rule", "raw_gradient"),
        disjoint_batch_size=getattr(args, "disjoint_batch_size", 1),
        adapt_objective=getattr(args, "adapt_objective", "thermal"),
        adapt_beta=getattr(args, "adapt_beta", None),
        global_gate_builders=getattr(args, "global_gate_builders", None),
        skip_redundant_diagonal_appends=bool(
            getattr(args, "skip_redundant_diagonal_appends", False)
        ),
        operator_evolution=getattr(args, "operator_evolution", "auto"),
        objective_compilation=getattr(
            args, "objective_compilation", "full_jit"
        ),
        rank_error_stop_ratio=getattr(args, "rank_error_stop_ratio", None),
        rank_error_stop_floor=getattr(args, "rank_error_stop_floor", 1e-10),
        rank_error_reference=getattr(args, "rank_error_reference", None),
        rank_error_stop_min_iterations=getattr(
            args, "rank_error_stop_min_iterations", 0
        ),
        screening_gradient_method=getattr(
            args, "screening_gradient_method", "autodiff"
        ),
        screening_finite_difference_step=getattr(
            args, "screening_finite_difference_step", 1e-6
        ),
        progress_callback=getattr(args, "progress_callback", None),
        shared_gate_cap_provider=getattr(
            args, "shared_gate_cap_provider", None
        ),
        shared_gate_cap_publisher=getattr(
            args, "shared_gate_cap_publisher", None
        ),
        shared_pool_operation_cap_provider=getattr(args, "shared_pool_operation_cap_provider", None),
        shared_pool_operation_cap_publisher=getattr(args, "shared_pool_operation_cap_publisher", None),
        nonlinear_block_fallback=getattr(
            args, "nonlinear_block_fallback", True
        ),
        fallback_block=getattr(args, "fallback_block", None),
        equal_gate_count_rescue=bool(
            getattr(args, "equal_gate_count_rescue", True)
        ),
        progress_rescue=bool(getattr(args, "progress_rescue", True)),
        progress_rescue_window=getattr(args, "progress_rescue_window", 3),
        progress_rescue_min_fraction=getattr(
            args, "progress_rescue_min_fraction", 0.01
        ),
        progress_rescue_cooldown=getattr(
            args, "progress_rescue_cooldown", 10
        ),
        progress_rescue_stall_patience=getattr(
            args, "progress_rescue_stall_patience", None
        ),
        progress_rescue_target_ratio=getattr(
            args,
            "progress_rescue_target_ratio",
            getattr(args, "rank_error_stop_ratio", None),
        ),
    )

    output_context = (
        nullcontext()
        if args.verbose_optimizer
        else redirect_stdout(io.StringIO())
    )
    resolved_initial_result = initial_result
    bh_initial_circuit = getattr(args, "bh_initial_circuit", "none")
    if bh_initial_circuit != "none":
        raise ValueError("bh_initial_circuit must be 'none' (raw initialization only).")
    if (
        resolved_initial_result is None
        and getattr(args, "normal_mode_initialization", False)
    ):
        if args.weight_mode != "ritz_profiled":
            raise ValueError(
                "The normal-mode pilot is currently defined for Ritz profiling."
            )
        initial_gates, initial_theta = open_chain_normal_mode_circuit(
            args.num_sites
        )
        resolved_initial_result = {
            "selected_gates": initial_gates,
            "theta_params": initial_theta,
            "weight_params": [],
        }

    if completed_result is not None:
        # Reconstruct diagnostics for a durably finished optimizer phase;
        # never rerun BFGS or modify a frozen Procedure-B reported result.
        result = TEPIDResult(**completed_result)
        if result.m != m or result.beta != beta or result.seed != args.seed + seed_offset:
            raise ValueError("Completed optimizer result does not match this task.")
        optimizer.selected_gates = pool_tuples_to_specs(result.selected_gates, args.num_sites)
        return optimizer, result

    with output_context:
        result = optimizer.run(
            initial_selected_gates=(
                None
                if resolved_initial_result is None
                else resolved_initial_result["selected_gates"]
            ),
            initial_theta_params=(
                None
                if resolved_initial_result is None
                else resolved_initial_result["theta_params"]
            ),
            initial_weight_params=(
                None
                if resolved_initial_result is None
                else resolved_initial_result["weight_params"]
            ),
            initial_adapt_steps_completed=(
                None
                if resolved_initial_result is None
                else resolved_initial_result.get("adapt_steps_completed")
            ),
            preoptimize_initial_circuit=bool(
                getattr(args, "preoptimize_initial_circuit", False)
            ),
            reweight_continuation_at_target_beta=bool(
                getattr(args, "reweight_continuation_at_target_beta", False)
            ),
            initial_optimizer_restart_state=(
                None if resolved_initial_result is None or not getattr(args, "resume_at_adapt_boundary", False)
                else resolved_initial_result.get("optimizer_restart_state")
            ),
            resume_at_adapt_boundary=bool(getattr(args, "resume_at_adapt_boundary", False)),
        )

    error_text = (
        "n/a"
        if result.abs_free_energy_error is None
        else f"{result.abs_free_energy_error:.3e}"
    )
    print(
        f"  m={m} beta={beta:g} Lambda_BH={lambda_bh:g} | "
        f"F={result.free_energy:.12e} | "
        f"|Delta F|={error_text} | "
        f"gates={result.num_adapt_gates}"
    )
    return optimizer, result


def add_bh_diagnostics(
    args: argparse.Namespace,
    optimizer: TEPIDGenericAdaptOptimizer,
    result_dict: dict,
) -> dict:
    """Add the state and mixed-state diagnostics required by Figure A."""
    hamiltonian = np.asarray(matrix_to_dense(optimizer.H), dtype=np.complex128)
    exact_evals, exact_evecs = np.linalg.eigh(hamiltonian)
    theta = jnp.asarray(result_dict["theta_params"], dtype=jnp.float64)
    # Ritz profiling changes the physical branch basis inside the prepared
    # rank-m subspace.  State-resolved diagnostics must therefore use the
    # Ritz-rotated branches, matching both ``density_matrix`` and the energies
    # reported by the optimizer.  The unrotated seed columns remain the
    # physical branches for every other weight mode.
    branch_ensemble = (
        optimizer.ritz_state_ensemble(theta)
        if optimizer.weight_mode == "ritz_profiled"
        else optimizer.state_ensemble(theta)
    )
    prepared_states = np.asarray(branch_ensemble, dtype=np.complex128)

    prepared_rows: list[tuple[float, float, np.ndarray]] = []
    for column in range(prepared_states.shape[1]):
        state = prepared_states[:, column]
        norm = np.linalg.norm(state)
        if norm == 0:
            raise RuntimeError(f"Prepared state column {column} has zero norm.")
        state = state / norm
        h_state = hamiltonian @ state
        energy = float(np.real(np.vdot(state, h_state)))
        variance = max(
            0.0,
            float(np.real(np.vdot(h_state, h_state))) - energy**2,
        )
        prepared_rows.append((energy, variance, state))
    prepared_rows.sort(key=lambda row: row[0])

    prepared_energies: list[float] = []
    prepared_variances: list[float] = []
    state_infidelities: list[float] = []
    state_energy_relative_errors: list[float] = []
    for k, (prepared_energy, variance, state) in enumerate(prepared_rows):
        exact_energy = float(exact_evals[k])
        fidelity = fidelity_with_degenerate_subspace(
            state,
            exact_evals,
            exact_evecs,
            exact_energy,
            args.degeneracy_tol,
        )
        prepared_energies.append(prepared_energy)
        prepared_variances.append(variance)
        state_infidelities.append(max(0.0, 1.0 - min(1.0, fidelity)))
        state_energy_relative_errors.append(
            relative_error(prepared_energy, exact_energy)
        )

    beta = float(result_dict["beta"])
    m = int(result_dict["m"])
    exact_full = exact_thermal_from_matrix(optimizer.H, beta)
    exact_truncated_f = truncated_exact_free_energy(exact_evals, beta, m)

    weight_params = result_dict.get("weight_params", result_dict.get("logits", []))
    tepid_rho = np.asarray(
        optimizer.density_matrix(
            jnp.asarray(weight_params, dtype=jnp.float64),
            theta,
        ),
        dtype=np.complex128,
    )
    tepid_rho = project_to_density_matrix(tepid_rho, tol=args.fidelity_eig_tol)
    exact_rho_m = density_matrix_from_spectral_data(
        exact_evals,
        exact_evecs,
        beta,
        m=m,
    )
    exact_rho = density_matrix_from_spectral_data(
        exact_evals,
        exact_evecs,
        beta,
        m=None,
    )
    fidelity_rho_m = uhlmann_fidelity(
        tepid_rho,
        exact_rho_m,
        tol=args.fidelity_eig_tol,
    )
    fidelity_rho = uhlmann_fidelity(
        tepid_rho,
        exact_rho,
        tol=args.fidelity_eig_tol,
    )

    enriched = dict(result_dict)
    enriched.update(
        {
            "prepared_state_energies": prepared_energies,
            "prepared_state_variances": prepared_variances,
            "mean_prepared_state_variance": float(np.mean(prepared_variances)),
            "max_prepared_state_variance": float(np.max(prepared_variances)),
            "exact_low_energy_eigenvalues": [
                float(value) for value in exact_evals[:m]
            ],
            "state_infidelities": state_infidelities,
            "mean_state_infidelity": float(np.mean(state_infidelities)),
            "max_state_infidelity": float(np.max(state_infidelities)),
            "state_energy_relative_errors": state_energy_relative_errors,
            "exact_truncated_free_energy": float(exact_truncated_f),
            "truncated_free_energy_relative_error": relative_error(
                result_dict["free_energy"], exact_truncated_f
            ),
            "relative_free_energy_error": relative_error(
                result_dict["free_energy"], exact_full["free_energy"]
            ),
            "truncated_gibbs_fidelity": float(fidelity_rho_m),
            "full_gibbs_fidelity": float(fidelity_rho),
            "truncated_gibbs_infidelity": max(
                0.0, 1.0 - float(fidelity_rho_m)
            ),
            "full_gibbs_infidelity": max(
                0.0, 1.0 - float(fidelity_rho)
            ),
        }
    )
    return enriched


def plot_interaction_scan(
    args: argparse.Namespace,
    interaction_payload: dict[int, dict],
    output: Path,
) -> None:
    """Bose-Hubbard counterpart of the oscillator coupling scan."""
    fig, ax = plt.subplots(figsize=(7.8, 5.6), constrained_layout=False)

    for m, data in sorted(interaction_payload.items()):
        ax.plot(
            data["lambda_bh"],
            positive_for_log(data["relative_free_energy_error"]),
            marker="o",
            label=fr"$m={m}$",
        )

    plot_values: list[float] = []
    for data in interaction_payload.values():
        plot_values.extend(data["relative_free_energy_error"])
    ymin, ymax = automatic_log_limits(
        positive_for_log(plot_values, floor=1e-16)
    )

    ax.set_yscale("log")
    ax.set_ylim(ymin, ymax)
    format_log_axis(ax, lower=ymin, upper=ymax, label_every=2)
    ax.tick_params(axis="both", which="major", length=5.5, width=1.1)
    ax.tick_params(axis="both", which="minor", length=3.0, width=0.8)
    ax.set_xlabel(r"Interaction strength $\Lambda_{\mathrm{BH}}$")
    ax.set_ylabel("Relative error")
    ax.grid(True, which="major", alpha=0.30, linewidth=0.8)
    ax.grid(True, which="minor", alpha=0.10, linewidth=0.5)
    ax.legend(loc="best", frameon=True)
    fig.subplots_adjust(left=0.17, right=0.97, bottom=0.18, top=0.97)
    fig.savefig(output, dpi=300, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate two-site Bose-Hubbard TEPID paper plots.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--num_sites", type=int, default=2)
    parser.add_argument("--num_bosons", "--N_B", dest="num_bosons", type=int, default=2)
    parser.add_argument(
        "--cutoff_N",
        type=int,
        default=2,
        help="Largest retained local occupation; must be at least N_B for the full sector.",
    )
    parser.add_argument("--m_values", type=str, default="1,2,3")
    parser.add_argument(
        "--pool_strategy",
        choices=[
            "canonical",
            "canonical_plus_pairs",
            "canonical_plus_doubles",
            "split_local",
            "generalized_local",
            "generalized_all_to_all",
        ],
        default="canonical",
        help="Number-conserving ADAPT operator pool used for all runs.",
    )
    parser.add_argument(
        "--seed_strategy",
        choices=["sector_order", "diagonal_energy", "projected_free_energy"],
        default="sector_order",
        help=(
            "Ordering of retained Fock seeds. sector_order begins with "
            "|N_B,0>; diagonal_energy mirrors a Fock-diagonal warm start but "
            "can require an explicit HVA warm-up in the repulsive regime; "
            "projected_free_energy greedily minimizes the free energy of the "
            "reference-space Hamiltonian before ADAPT optimization."
        ),
    )

    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument(
        "--lambda_bh",
        type=float,
        default=-4.0,
        help="Reference Lambda_BH=N_B*U_paper/J value from the earlier paper.",
    )
    parser.add_argument(
        "--lambda_values",
        type=str,
        default="-4,-2,0,2,4",
        help="Comma-separated Lambda_BH values for Figure C.",
    )
    parser.add_argument("--mu", type=float, default=0.0)
    parser.add_argument("--bh_periodic", action="store_true")
    parser.add_argument("--periodic_pool", action="store_true")

    parser.add_argument("--beta0", type=float, default=3.0)
    parser.add_argument("--beta_min", type=float, default=0.5)
    parser.add_argument("--beta_max", type=float, default=10.0)
    parser.add_argument("--beta_num", type=int, default=12)

    parser.add_argument("--adapt_iters", type=optional_nonnegative_limit, default=None)
    parser.add_argument("--grad_thr", type=float, default=1e-8)
    parser.add_argument(
        "--adapt_top_k",
        type=int,
        default=5,
        help="Leading finite-angle look-ahead candidates (default: five).",
    )
    parser.add_argument(
        "--lookahead_workers",
        type=int,
        default=4,
        help=(
            "Maximum concurrent workers for the identity and randomized "
            "starts of one sequentially screened candidate."
        ),
    )
    parser.add_argument(
        "--candidate_restart_workers",
        type=int,
        default=None,
        help=(
            "Concurrent workers for the identity and randomized starts of "
            "one candidate. Candidates themselves remain sequential."
        ),
    )
    parser.add_argument("--candidate_maxiter", type=int, default=500)
    parser.add_argument(
        "--candidate_gtol", type=float, default=1e-6,
        help="Deprecated compatibility value; direct scans use the fixed 1e-10 BFGS tolerance.",
    )
    parser.add_argument("--candidate_improvement_thr", type=float, default=1e-10)
    parser.add_argument(
        "--candidate_restarts",
        type=int,
        default=4,
        help=(
            "Total finite-angle starts per candidate, including the identity "
            "start. The default is identity plus three random starts."
        ),
    )
    parser.add_argument("--candidate_init_amp", type=float, default=0.05)
    parser.add_argument("--symmetry_trigger", type=float, default=1e-6)
    parser.add_argument(
        "--equal_gate_count_rescue",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "At a confirmed plateau, compare the BH structured block against "
            "ordinary ADAPT growth at equal physical gate count. Use --no-equal_gate_count_rescue "
            "only for an explicit diagnostic control."
        ),
    )
    parser.add_argument(
        "--progress_rescue",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use the standard two-window progress rescue; disable only for a diagnostic control.",
    )
    parser.add_argument("--bfgs_maxiter", type=int, default=500)
    parser.add_argument(
        "--bfgs_gtol", type=float, default=1e-10,
        help="Deprecated compatibility value; direct scans use the fixed 1e-10 BFGS tolerance.",
    )
    parser.add_argument("--routine_gate_window", type=int, default=10)
    parser.add_argument("--full_reopt_gate_interval", type=int, default=10)
    parser.add_argument("--near_rank_target_factor", type=float, default=0.0, help=argparse.SUPPRESS)
    parser.add_argument(
        "--rank_error_stop_ratio",
        type=float,
        default=LATTICE_SCAN_RANK_ERROR_RATIO,
        help=(
            "Exact-reference stopping ratio eta (lattice scan default 0.01): stop ADAPT when "
            "F_TEPID,m-F_exact,m <= max(eta*(F_exact,m-F_exact,full), floor)."
        ),
    )
    parser.add_argument(
        "--rank_error_stop_floor",
        type=float,
        default=LATTICE_SCAN_RANK_ERROR_FLOOR,
        help="Absolute floor for --rank_error_stop_ratio (default: 1e-10).",
    )
    parser.add_argument(
        "--weight_mode",
        choices=["joint_spherical", "joint_softmax"],
        default=LATTICE_SCAN_WEIGHT_MODE,
    )
    parser.add_argument(
        "--initial_weight_strategy",
        type=canonical_initial_weight_strategy,
        choices=["diagonal_boltzmann", "equal_probability"],
        default="diagonal_boltzmann",
        help=(
            "Initial joint thermal probabilities: diagonal Boltzmann weights "
            "or equal probabilities before the first ADAPT gradient."
        ),
    )
    parser.add_argument(
        "--hamiltonian_storage",
        choices=["dense", "bcoo"],
        default="bcoo",
    )
    parser.add_argument(
        "--operator_evolution",
        choices=["auto", "materialized", "matrix_free"],
        default="auto",
        help=(
            "Use sparse-generator exponential actions when matrix_free is "
            "selected; auto enables them for a BCOO Hamiltonian."
        ),
    )
    parser.add_argument(
        "--objective_compilation",
        choices=["full_jit", "segmented"],
        default="full_jit",
        help=(
            "Compile the complete value-and-gradient objective as one XLA "
            "module, or use segmented eager dispatch to avoid oversized "
            "LLVM modules for long sparse circuits."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--degeneracy_tol", type=float, default=1e-8)
    parser.add_argument("--fidelity_eig_tol", type=float, default=1e-14)
    parser.add_argument("--verbose_optimizer", action="store_true")
    parser.add_argument(
        "--plot_dir",
        type=str,
        default="output/bose_hubbard_plots",
    )
    parser.add_argument(
        "--reference_data",
        type=str,
        default=None,
        help="Regenerate all figures from this versioned JSON file without optimization.",
    )
    parser.add_argument(
        "--write_reference_data",
        type=str,
        default=None,
        help="After a full calculation, write a compact versioned JSON dataset here.",
    )
    return parser.parse_args()


def metadata(args: argparse.Namespace, sector_dim: int) -> dict:
    return {
        "model": "canonical_two_site_bose_hubbard",
        "hamiltonian": (
            "H=-J(a1^dagger a2+a2^dagger a1)"
            "-(U/2)sum_i n_i(n_i-1)-mu sum_i n_i"
        ),
        "num_sites": int(args.num_sites),
        "num_bosons": int(args.num_bosons),
        "sector_dimension": int(sector_dim),
        "cutoff_N": int(args.cutoff_N),
        "J": float(args.J),
        "reference_lambda_bh": float(args.lambda_bh),
        "interaction_sign_convention": (
            "-(U/2)sum_i n_i(n_i-1); U/J=Lambda_BH/N_B"
        ),
        "chemical_potential": float(args.mu),
        "beta0": float(args.beta0),
        "weight_mode": args.weight_mode,
        "hamiltonian_storage": args.hamiltonian_storage,
        "operator_evolution": getattr(args, "operator_evolution", "auto"),
        "objective_compilation": getattr(
            args, "objective_compilation", "full_jit"
        ),
        "state_representation": (
            "state_vector_ensemble_matrix_free"
            if getattr(args, "operator_evolution", "auto") == "matrix_free"
            or (
                getattr(args, "operator_evolution", "auto") == "auto"
                and args.hamiltonian_storage == "bcoo"
            )
            else "state_vector_ensemble"
        ),
        "seed_order": args.seed_strategy,
        "selection": "finite_angle_lookahead_with_nonlinear_block_fallback",
        "lookahead_top_k": int(args.adapt_top_k),
        "candidate_maxiter": int(args.candidate_maxiter),
        "bfgs_maxiter": int(args.bfgs_maxiter),
        "bfgs_gradient_tolerance_policy": "1e-10",
        "equal_gate_count_rescue": bool(
            getattr(args, "equal_gate_count_rescue", True)
        ),
        "progress_rescue": bool(getattr(args, "progress_rescue", True)),
        "progress_rescue_min_fraction": float(
            getattr(args, "progress_rescue_min_fraction", 0.01)
        ),
        "rescue_protocol": (
            "pool_derived_k_then_bs_two_order_drop_three_ordinary_unlimited_rescue_cycles_gradient_drop_relative_progress_v9_no_plateau_stop"
            if bool(getattr(args, "progress_rescue", True))
            and bool(getattr(args, "equal_gate_count_rescue", True))
            else "explicit_diagnostic_rescue_override"
        ),
    }


def main() -> None:
    args = parse_args()
    output_dir = Path(args.plot_dir)
    if args.reference_data is not None:
        payload = load_reference_payload(Path(args.reference_data))
        regenerate_plots_from_reference(args, payload, output_dir)
        print(f"Regenerated Figures A--C from {args.reference_data}")
        return

    if args.rank_error_stop_ratio != LATTICE_SCAN_RANK_ERROR_RATIO:
        raise ValueError("BH model scans require rank_error_stop_ratio=0.01.")
    if args.rank_error_stop_floor != LATTICE_SCAN_RANK_ERROR_FLOOR:
        raise ValueError("BH model scans require rank_error_stop_floor=1e-10.")

    if args.num_sites != 2:
        raise ValueError("This paper-style runner currently targets exactly two sites.")
    if args.num_bosons < 0:
        raise ValueError("N_B must be nonnegative.")
    if args.cutoff_N < args.num_bosons:
        raise ValueError(
            "cutoff_N must be at least N_B so the complete two-site sector is retained."
        )
    if args.J <= 0:
        raise ValueError("J must be positive.")
    if args.beta0 <= 0 or args.beta_min <= 0 or args.beta_max <= 0:
        raise ValueError("All beta values must be positive.")
    if args.beta_num < 2:
        raise ValueError("beta_num must be at least 2.")

    m_values = sorted(set(csv_ints(args.m_values)))
    lambda_values = sorted(set(csv_floats(args.lambda_values)))
    if not any(np.isclose(value, args.lambda_bh) for value in lambda_values):
        lambda_values = sorted(
            set(lambda_values + [float(args.lambda_bh)])
        )

    reference_h, sector_basis = build_sector(args, args.lambda_bh)
    sector_dim = len(sector_basis)
    if any(m < 1 or m > sector_dim for m in m_values):
        raise ValueError(
            f"Every m must satisfy 1 <= m <= sector dimension {sector_dim}."
        )

    beta_values = np.linspace(args.beta_min, args.beta_max, args.beta_num)
    if not np.any(np.isclose(beta_values, args.beta0)):
        beta_values = np.sort(np.unique(np.append(beta_values, args.beta0)))

    output_dir.mkdir(parents=True, exist_ok=True)
    run_metadata = metadata(args, sector_dim)
    run_metadata["sector_basis"] = [list(state) for state in sector_basis]
    run_metadata["reference_seed_order"] = [
        list(state)
        for state in select_sector_seeds(
            reference_h,
            sector_basis,
            args.seed_strategy,
            beta=args.beta0,
            rank=max(m_values),
        )
    ]

    print("\n### Figure A: fixed-temperature state and Gibbs accuracy")
    beta0_results: dict[int, dict] = {}
    beta0_optimizers: dict[int, TEPIDGenericAdaptOptimizer] = {}
    for index, m in enumerate(m_values):
        optimizer, result = run_optimizer(
            args,
            beta=args.beta0,
            m=m,
            lambda_bh=args.lambda_bh,
            seed_offset=1000 + index,
        )
        beta0_results[m] = add_bh_diagnostics(
            args,
            optimizer,
            result.to_dict(),
        )
        beta0_optimizers[m] = optimizer

    plot_state_accuracy(
        args,
        beta0_results,
        output_dir / "figure_A_state_accuracy.png",
    )
    save_json(
        output_dir / "figure_A_state_accuracy.json",
        {"metadata": run_metadata, "results": beta0_results},
    )

    print("\n### Figure B: temperature transfer")
    beta_payload: dict[int, dict] = {}
    for rank_index, m in enumerate(m_values):
        vqa_beta: list[float] = []
        vqa_error: list[float] = []
        vqa_rows: list[dict] = []
        for beta_index, beta in enumerate(beta_values):
            if beta <= args.beta0 + 1e-12:
                if np.isclose(beta, args.beta0):
                    result = beta0_results[m]
                else:
                    optimizer, raw_result = run_optimizer(
                        args,
                        beta=float(beta),
                        m=m,
                        lambda_bh=args.lambda_bh,
                        seed_offset=2000 + 100 * rank_index + beta_index,
                    )
                    result = add_bh_diagnostics(
                        args,
                        optimizer,
                        raw_result.to_dict(),
                    )
                vqa_beta.append(float(beta))
                vqa_error.append(float(result["relative_free_energy_error"]))
                vqa_rows.append(result)

        reference_optimizer = beta0_optimizers[m]
        prepared_energies = beta0_results[m]["prepared_state_energies"]
        transfer_rows = [
            evaluate_fixed_unitary_at_beta(
                reference_optimizer,
                prepared_energies,
                float(beta),
            )
            for beta in beta_values
            if beta >= args.beta0 - 1e-12
        ]
        beta_payload[m] = {
            "vqa_beta": vqa_beta,
            "vqa_relative_error": vqa_error,
            "vqa_results": vqa_rows,
            "transfer_beta": [row["beta"] for row in transfer_rows],
            "transfer_relative_error": [
                row["relative_free_energy_error"] for row in transfer_rows
            ],
            "transfer_rows": transfer_rows,
        }

    plot_beta_transfer(
        args,
        beta_payload,
        output_dir / "figure_B_beta_transfer.png",
    )
    save_json(
        output_dir / "figure_B_beta_transfer.json",
        {"metadata": run_metadata, "results": beta_payload},
    )

    print("\n### Figure C: interaction-strength scan")
    interaction_payload: dict[int, dict] = {}
    for rank_index, m in enumerate(m_values):
        lambda_scan: list[float] = []
        errors: list[float] = []
        rows: list[dict] = []
        for lambda_index, lambda_bh in enumerate(lambda_values):
            if np.isclose(lambda_bh, args.lambda_bh):
                result = beta0_results[m]
            else:
                optimizer, raw_result = run_optimizer(
                    args,
                    beta=args.beta0,
                    m=m,
                    lambda_bh=lambda_bh,
                    seed_offset=3000 + 100 * rank_index + lambda_index,
                )
                result = add_bh_diagnostics(
                    args,
                    optimizer,
                    raw_result.to_dict(),
                )
            lambda_scan.append(float(lambda_bh))
            errors.append(float(result["relative_free_energy_error"]))
            rows.append(result)

        order = np.argsort(lambda_scan)
        interaction_payload[m] = {
            "lambda_bh": [lambda_scan[index] for index in order],
            "relative_free_energy_error": [errors[index] for index in order],
            "results": [rows[index] for index in order],
        }

    plot_interaction_scan(
        args,
        interaction_payload,
        output_dir / "figure_C_interaction_scan.png",
    )
    save_json(
        output_dir / "figure_C_interaction_scan.json",
        {"metadata": run_metadata, "results": interaction_payload},
    )
    save_json(
        output_dir / "run_summary.json",
        {
            "metadata": run_metadata,
            "figures": {
                "A": "figure_A_state_accuracy",
                "B": "figure_B_beta_transfer",
                "C": "figure_C_interaction_scan",
            },
        },
    )
    if args.write_reference_data is not None:
        reference_payload = compact_reference_payload(
            run_metadata,
            beta0_results,
            beta_payload,
            interaction_payload,
            provenance={
                "generator": "scripts/run_tepid_bh_plots.py",
                "source_plot_directory": str(output_dir),
            },
        )
        save_json(Path(args.write_reference_data), reference_payload)

    print("\nSaved:")
    for path in sorted(output_dir.iterdir()):
        print(f"  {path}")


if __name__ == "__main__":
    main()
