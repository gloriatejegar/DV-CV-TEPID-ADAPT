#!/usr/bin/env python3
"""Three-strategy rank/temperature tournament for the quadratic BKC.

The benchmark uses the even-parity sector of a periodic three-site bosonic
Kitaev chain with local cutoff D=6.  Each grid cell compares every available
fresh-start, adaptive-temperature, and adaptive-rank candidate.  Continuation
states are inherited at ADAPT iteration ten (or the last available iteration),
then allowed to grow to the 250-gate ceiling or an earlier gate count published
by a converged concurrent candidate.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys
import tempfile
import time

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "cv_tepid_matplotlib_cache"),
)

import jax.numpy as jnp
from jax.experimental import sparse as jsparse
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT / "core", ROOT / "models"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from bh_adaptive_tournament_figure8 import (
    MARKERS,
    STRATEGIES,
    extend_rank_probabilities,
)
from bh_rank_convergence_figure8 import atomic_json
from bkc_initialization import (
    BKC_INITIAL_CIRCUIT_NONE,
    BKC_INITIAL_CIRCUIT_RESCUE_BLOCK,
    bkc_interaction_continuation_schedule,
    canonical_bkc_initial_circuit,
    make_bkc_initial_circuit,
)
from bkc_thermal_pilot import reduced_hamiltonian
from gate_pools import generate_gate_pool_BKC_all_to_all as bkc_gate_pool
from run_bh_high_temperature import apply_paper_style
from run_tepid_bh_plots import add_bh_diagnostics
from tepid_ho_ansatz import pool_tuples_to_specs, weight_parameters_from_mu
from tepid_continuation import (
    DEFAULT_CONTINUATION_CHECKPOINT_ITERATION,
    DEFAULT_CONTINUATION_SEED_PROCEDURE,
    json_adapt_snapshot,
    optimizer_initial_state,
    procedure_b_extension_required,
    reported_state_from_result,
    select_continuation_checkpoint,
)
from tepid_ho_optimization import (
    TEPIDGenericAdaptOptimizer,
    canonical_initial_weight_strategy,
)
from tepid_rescue_protocol import (
    ContinuationCheckpointUnavailable, reject_parent_plateau, require_parent_checkpoint,
    DEFAULT_SECOND_LEVEL_CHECKPOINT_ITERATIONS,
    checkpoint_predecessor,
    initial_three_strategy_round_stalled,
    is_algorithmic_stall,
)
from tepid_tournament_coordination import (
    WINNER_SELECTION_METRIC,
    publish_shared_gate_target,
    read_shared_gate_target,
    select_tournament_winner,
    shared_gate_target_path,
)
from tepid_temperature_schedule import full_ground_state_population_grid
from state_accuracy_plot import write_state_accuracy_plot
from tepid_sector import select_bkc_reference_states


NUM_SITES = 3
CUTOFF = 6
HOPPING = 1.0
PAIRING = 0.5
CHEMICAL_POTENTIAL = -3.1
KERR_INTERACTION = 0.0
PERIODIC = True
PARITY_SECTOR = "even"
RANKS = (2, 5, 8)
BETAS = (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.80, 1.00, 1.50, 2.00, 3.00)
MAX_ADAPT_GATES = None
MAX_ADDITIONAL_ITERATIONS = None
ADAPT_CHECKPOINT_ITERATION = DEFAULT_CONTINUATION_CHECKPOINT_ITERATION
ADAPT_TOP_K = 5
ADAPT_SCREENING_POLICY = "top_k_only"
LOOKAHEAD_WORKERS = int(os.environ.get("TEPID_LOOKAHEAD_WORKERS", "4"))
CANDIDATE_RESTART_WORKERS = int(
    os.environ.get("TEPID_CANDIDATE_RESTART_WORKERS", "4")
)
ROUTINE_GATE_WINDOW = 10
FULL_REOPT_GATE_INTERVAL = 10
ADAPTIVE_ROUTINE_GTOL = True
CACHE_ROUTINE_PREFIX = True
NEAR_RANK_TARGET_FACTOR = 0.0


def canonical_raw_bkc_initial_circuit(name: str | None) -> str:
    """Reject prefixed physical circuits in the active BKC scans."""
    selected = canonical_bkc_initial_circuit(name)
    if selected != BKC_INITIAL_CIRCUIT_NONE:
        raise ValueError("BKC_INITIAL_CIRCUIT must be none (raw Fock initialization).")
    return selected


BKC_INITIAL_CIRCUIT = canonical_raw_bkc_initial_circuit(
    os.environ.get("BKC_INITIAL_CIRCUIT", BKC_INITIAL_CIRCUIT_NONE)
)
BKC_SEED_KERR_ANGLE = float(os.environ.get("BKC_SEED_KERR_ANGLE", "0.05"))
BKC_SEED_CORRECTION_SCALE = float(
    os.environ.get("BKC_SEED_CORRECTION_SCALE", "0.02")
)
BKC_RESCUE_SEED_RESTARTS = int(
    os.environ.get("BKC_RESCUE_SEED_RESTARTS", "0")
)
if BKC_RESCUE_SEED_RESTARTS != 0:
    raise ValueError("BKC_RESCUE_SEED_RESTARTS must be 0 for raw initialization.")
BKC_RESCUE_SEED_PERTURBATION = float(
    os.environ.get("BKC_RESCUE_SEED_PERTURBATION", "0.01")
)
BKC_SEED_UNFREEZE_INTERVAL = int(
    os.environ.get("BKC_SEED_UNFREEZE_INTERVAL", "0")
)
BKC_INTERACTION_CONTINUATION = (
    os.environ.get("BKC_INTERACTION_CONTINUATION", "none")
    .strip()
    .lower()
)
BKC_REFERENCE_SELECTION = os.environ.get(
    "BKC_REFERENCE_SELECTION", "occupation_aware"
).strip().lower()
if BKC_REFERENCE_SELECTION not in {"occupation_aware", "diagonal_energy"}:
    raise ValueError(
        "BKC_REFERENCE_SELECTION must be occupation_aware or diagonal_energy."
    )
SCHEMA_VERSION = (
    "cv-tepid.bkc-quadratic-adaptive-tournament."
    f"references-{BKC_REFERENCE_SELECTION.replace('_', '-')}.ranks-m2-m5-m8.v27-unbounded-independent"
)
PROTOCOL = (
    "three_strategy_adaptive_continuation_tournament_"
    "paper_gate_pool_persistent_plateau_second_level_rescue_procedure_b_"
    "raw_fock_initialization_equal_gate_rescue_"
    f"sequential_candidates_parallel_restarts_{BKC_REFERENCE_SELECTION}_references_unbounded_independent_strategies_v1_ranks_2_5_8_"
    "top5_only_rewound_block_window10_full10_universal_bfgs500_fixed1em10_gtol_no_near_target_full_v1_"
    "post_comparison_rescue_rearm_backoff_two_five_pool_operation_windows_one_percent_best_equal_pool_operation_rate_v5_bfgs1em10_parent_plateau_guard_v1"
)
RANK_ERROR_STOP_RATIO = 0.01
_CONFIGURED_RANK_ERROR_STOP_RATIO = object()
RANK_ERROR_STOP_FLOOR = 1e-10
PROGRESS_RESCUE = True
PROGRESS_RESCUE_WINDOW = 5
PROGRESS_RESCUE_MIN_FRACTION = 0.01
PROGRESS_RESCUE_COOLDOWN = 10
PROGRESS_RESCUE_STALL_PATIENCE = 3
PROGRESS_RESCUE_TARGET_RATIO = RANK_ERROR_STOP_RATIO
SECOND_LEVEL_CHECKPOINT_ITERATIONS = (
    DEFAULT_SECOND_LEVEL_CHECKPOINT_ITERATIONS
)
BETA0 = None
EPSILON_OMIT = None
TEMPERATURE_GRID_SOURCE = "runtime_exact_full_rank_ground_state_population"
TEMPERATURE_GRID_COUNT = 12
GROUND_STATE_POPULATION_WINDOW = (0.05, 0.90)
INITIALIZATION = "diagonal_boltzmann"
COLORS = {2: "#56B4E9", 5: "#CC79A7", 8: "#E69F00"}
STRATEGY_LABELS = {
    "fresh_start": "TEPID fresh start",
    "adaptive_temperature_continuation": r"TEPID adaptive $\beta$ continuation",
    "adaptive_rank_continuation": "TEPID adaptive rank continuation",
}
PANELS = (
    ("free_energy", r"Free energy $F/J$"),
    ("energy", r"Energy $\langle H\rangle/J$"),
    ("entropy", r"Entropy $S$"),
    ("full_gibbs_fidelity", r"Gibbs-state fidelity $\mathcal{F}$"),
)


def model(
    kerr_interaction: float | None = None,
) -> tuple[jnp.ndarray, list[tuple[int, ...]]]:
    interaction = (
        KERR_INTERACTION
        if kerr_interaction is None
        else float(kerr_interaction)
    )
    return reduced_hamiltonian(
        cutoff=CUTOFF,
        num_sites=NUM_SITES,
        hopping=HOPPING,
        pairing=PAIRING,
        chemical_potential=CHEMICAL_POTENTIAL,
        kerr_interaction=interaction,
    )


def task(beta_index: int, rank_index: int) -> dict:
    return {
        "beta_index": int(beta_index),
        "rank_index": int(rank_index),
        "beta": float(BETAS[int(beta_index)]),
        "rank": int(RANKS[int(rank_index)]),
    }


def applicable_strategies(beta_index: int, rank_index: int) -> tuple[str, ...]:
    available = ["fresh_start"]
    if int(beta_index) > 0:
        available.append("adaptive_temperature_continuation")
    if int(rank_index) > 0:
        available.append("adaptive_rank_continuation")
    return tuple(available)


def beta_token(beta: float) -> str:
    return f"{float(beta):.2f}".replace(".", "p")


def cell_directory(output_dir: Path, item: dict) -> Path:
    return output_dir / "cells" / f"m{item['rank']}_beta{beta_token(item['beta'])}"


def candidate_stem(strategy: str, inherited_checkpoint_iteration: int = 10) -> str:
    iteration = int(inherited_checkpoint_iteration)
    if strategy == "fresh_start" or iteration == ADAPT_CHECKPOINT_ITERATION:
        return strategy
    return f"{strategy}_iter{iteration}"


def candidate_path(
    output_dir: Path,
    item: dict,
    strategy: str,
    inherited_checkpoint_iteration: int = ADAPT_CHECKPOINT_ITERATION,
) -> Path:
    return cell_directory(output_dir, item) / (
        f"{candidate_stem(strategy, inherited_checkpoint_iteration)}.json"
    )


def progress_path(
    output_dir: Path,
    item: dict,
    strategy: str,
    inherited_checkpoint_iteration: int = ADAPT_CHECKPOINT_ITERATION,
) -> Path:
    return cell_directory(output_dir, item) / (
        f"{candidate_stem(strategy, inherited_checkpoint_iteration)}.progress.json"
    )


def auxiliary_checkpoint_path(
    output_dir: Path, item: dict, checkpoint_iteration: int
) -> Path:
    return cell_directory(output_dir, item) / (
        f"continuation_checkpoint_iter{int(checkpoint_iteration)}.json"
    )


def winner_path(output_dir: Path, item: dict) -> Path:
    return cell_directory(output_dir, item) / "winner.json"


def exact_spectrum() -> tuple[np.ndarray, np.ndarray, list[tuple[int, ...]]]:
    hamiltonian, basis = model()
    dense = np.asarray(hamiltonian, dtype=np.complex128)
    return np.linalg.eigvalsh(dense), dense, basis


def stable_thermal_values(energies: np.ndarray, beta: float) -> dict[str, float]:
    values = np.asarray(energies, dtype=float)
    reference = float(values.min())
    weights = np.exp(-float(beta) * (values - reference))
    partition = float(weights.sum())
    energy = float(np.dot(weights, values) / partition)
    free_energy = float(reference - np.log(partition) / float(beta))
    return {
        "free_energy": free_energy,
        "energy": energy,
        "entropy": float(beta) * (energy - free_energy),
    }


def exact_row(eigenvalues: np.ndarray, beta: float, rank: int | None) -> dict:
    full = stable_thermal_values(eigenvalues, beta)
    selected = eigenvalues if rank is None else eigenvalues[: int(rank)]
    row = stable_thermal_values(selected, beta)
    if rank is None:
        fidelity = 1.0
    else:
        reference = float(eigenvalues.min())
        full_partition = float(np.exp(-beta * (eigenvalues - reference)).sum())
        rank_partition = float(np.exp(-beta * (selected - reference)).sum())
        fidelity = rank_partition / full_partition
    row["full_gibbs_fidelity"] = fidelity
    row["rank_truncation_gap"] = row["free_energy"] - full["free_energy"]
    return row


def exact_boundary_probability(
    hamiltonian: np.ndarray,
    basis: list[tuple[int, ...]],
    beta: float,
) -> float:
    eigenvalues, eigenvectors = np.linalg.eigh(hamiltonian)
    reference = float(eigenvalues.min())
    probabilities = np.exp(-beta * (eigenvalues - reference))
    probabilities /= probabilities.sum()
    diagonal = np.real((np.abs(eigenvectors) ** 2) @ probabilities)
    return float(
        sum(
            probability
            for state, probability in zip(basis, diagonal)
            if max(state) == CUTOFF - 1
        )
    )


def diagonal_boltzmann_probabilities(item: dict) -> np.ndarray:
    hamiltonian, basis = model()
    seeds = select_bkc_reference_states(
        hamiltonian,
        basis,
        int(item["rank"]),
        BKC_REFERENCE_SELECTION,
    )
    position = {state: index for index, state in enumerate(basis)}
    indices = np.asarray([position[state] for state in seeds], dtype=int)
    energies = np.real(np.diag(np.asarray(hamiltonian))[indices])
    factors = np.exp(-float(item["beta"]) * (energies - energies.min()))
    return factors / factors.sum()


def initialization_probabilities(item: dict) -> np.ndarray:
    """Weights used when introducing the retained states at a new rank."""
    rank = int(item["rank"])
    if INITIALIZATION == "equal_probability":
        return np.full(rank, 1.0 / rank, dtype=float)
    return diagonal_boltzmann_probabilities(item)


def periodic_bonds(num_sites: int) -> tuple[tuple[int, int], ...]:
    """Return each undirected nearest-neighbor PBC bond exactly once."""
    bonds: list[tuple[int, int]] = []
    for site in range(int(num_sites)):
        bond = tuple(sorted((site, (site + 1) % int(num_sites))))
        if bond not in bonds:
            bonds.append(bond)
    return tuple(bonds)


def bkc_hva_fallback_block(
    pool: list[tuple[str, list[int], int]],
    *,
    include_kerr: bool,
) -> list[tuple[str, list[int], int]]:
    """Construct the full Hamiltonian-aligned BKC HVA layer from the pool."""
    lookup = {
        (str(name), tuple(sorted(int(mode) for mode in modes))):
        (str(name), [int(mode) for mode in modes], int(num_params))
        for name, modes, num_params in pool
    }

    def gate(name: str, modes: tuple[int, ...]):
        key = (name, tuple(sorted(modes)))
        if key not in lookup:
            raise ValueError(f"The BKC pool is missing HVA gate {key}.")
        return lookup[key]

    bonds = periodic_bonds(NUM_SITES)
    block = [gate("S2U", bond) for bond in bonds]
    block.extend(gate("BSU", bond) for bond in bonds)
    if include_kerr:
        block.extend(gate("K", (site,)) for site in range(NUM_SITES))
    block.extend(gate("R", (site,)) for site in range(NUM_SITES))
    return block


def current_protocol_payload(
    row: dict,
    source_revision: str | None = None,
) -> bool:
    return (
        row.get("schema_version") == SCHEMA_VERSION
        and row.get("protocol") == PROTOCOL
        and row.get("bfgs_gradient_tolerance_policy") == "fixed_1e-10"
        and (
            source_revision is None
            or row.get("source_revision") == source_revision
        )
        and "max_adapt_gates" in row
        and row["max_adapt_gates"] == MAX_ADAPT_GATES
        and "max_additional_adapt_iterations" in row
        and row["max_additional_adapt_iterations"] == MAX_ADDITIONAL_ITERATIONS
        and float(row.get("rank_error_stop_ratio", np.nan))
        == RANK_ERROR_STOP_RATIO
        and float(row.get("rank_error_stop_floor", np.nan))
        == RANK_ERROR_STOP_FLOOR
        and int(row.get("rank_error_stop_min_iterations", -1)) == 0
        and row.get("adapt_screening_policy") == ADAPT_SCREENING_POLICY
        and bool(row.get("insertion_escape", True)) is False
        and bool(row.get("progress_rescue", False)) is PROGRESS_RESCUE
        and int(row.get("progress_rescue_window", -1))
        == PROGRESS_RESCUE_WINDOW
        and float(row.get("progress_rescue_min_fraction", np.nan))
        == PROGRESS_RESCUE_MIN_FRACTION
        and int(row.get("progress_rescue_cooldown", -1))
        == PROGRESS_RESCUE_COOLDOWN
        and int(row.get("progress_rescue_stall_patience", -1))
        == PROGRESS_RESCUE_STALL_PATIENCE
        and float(row.get("progress_rescue_target_ratio", np.nan))
        == PROGRESS_RESCUE_TARGET_RATIO
        and row.get("gate_synchronized_tournament") is False
        and row.get("architecture_growth_policy") == "unbounded_independent_strategies_v1"
        and row.get("winner_selection_metric") == WINNER_SELECTION_METRIC
        and row.get("temperature_grid_source") == TEMPERATURE_GRID_SOURCE
        and row.get("ground_state_population_window")
        == (
            None
            if GROUND_STATE_POPULATION_WINDOW is None
            else list(GROUND_STATE_POPULATION_WINDOW)
        )
        and tuple(row.get("second_level_checkpoint_iterations", ()))
        == SECOND_LEVEL_CHECKPOINT_ITERATIONS
        and bool(row.get("checkpoint_recovery", False))
        and row.get("continuation_seed_procedure")
        == DEFAULT_CONTINUATION_SEED_PROCEDURE
        and int(row.get("lookahead_workers", -1)) == LOOKAHEAD_WORKERS
        and int(row.get("candidate_restart_workers", -1))
        == CANDIDATE_RESTART_WORKERS
        and int(row.get("routine_gate_window", -1)) == ROUTINE_GATE_WINDOW
        and int(row.get("full_reopt_gate_interval", -1))
        == FULL_REOPT_GATE_INTERVAL
        and bool(row.get("adaptive_routine_gtol", False))
        is ADAPTIVE_ROUTINE_GTOL
        and row.get("routine_gtol_reference") == "fixed_1e-10"
        and bool(row.get("cache_routine_prefix", False))
        is CACHE_ROUTINE_PREFIX
        and float(row.get("near_rank_target_factor", np.nan))
        == NEAR_RANK_TARGET_FACTOR
        and int(row.get("seed_unfreeze_interval", -1))
        == BKC_SEED_UNFREEZE_INTERVAL
        and row.get("interaction_continuation_mode")
        == BKC_INTERACTION_CONTINUATION
        and bool(row.get("equal_gate_count_rescue", False))
        is (not np.isclose(KERR_INTERACTION, 0.0))
        and row.get("initial_circuit", {}).get("name")
        == BKC_INITIAL_CIRCUIT
        and int(row.get("rescue_seed_restarts", 0))
        == BKC_RESCUE_SEED_RESTARTS
        and float(row.get("rescue_seed_perturbation", 0.01))
        == BKC_RESCUE_SEED_PERTURBATION
    )


def configured_bogoliubov_parameter_count() -> int:
    circuit = make_bkc_initial_circuit(
        BKC_INITIAL_CIRCUIT,
        num_sites=NUM_SITES,
        hopping=HOPPING,
        pairing=PAIRING,
        chemical_potential=CHEMICAL_POTENTIAL,
        kerr_interaction=KERR_INTERACTION,
        periodic=PERIODIC,
        kerr_initial_angle=BKC_SEED_KERR_ANGLE,
        correction_scale=BKC_SEED_CORRECTION_SCALE,
    )
    return 0 if circuit is None else int(circuit.bogoliubov_parameter_count)


def parent_for_strategy(
    output_dir: Path,
    beta_index: int,
    rank_index: int,
    strategy: str,
    source_revision: str | None = None,
) -> dict | None:
    if strategy == "fresh_start":
        return None
    parent_item = parent_item_for_strategy(beta_index, rank_index, strategy)
    path = winner_path(output_dir, parent_item)
    if not path.exists():
        raise FileNotFoundError(f"Missing continuation parent: {path}")
    parent = json.loads(path.read_text(encoding="utf-8"))
    if not current_protocol_payload(parent, source_revision):
        raise ValueError(f"Continuation parent uses a stale protocol: {path}")
    return parent


def parent_item_for_strategy(
    beta_index: int, rank_index: int, strategy: str
) -> dict:
    if strategy == "adaptive_temperature_continuation":
        return task(beta_index - 1, rank_index)
    elif strategy == "adaptive_rank_continuation":
        return task(beta_index, rank_index - 1)
    else:
        raise ValueError(f"Unknown strategy {strategy!r}.")


def continuation_initial_result(
    item: dict,
    strategy: str,
    parent: dict,
    checkpoint: dict | None = None,
) -> dict:
    checkpoint = (
        parent["continuation_checkpoint"]
        if checkpoint is None
        else checkpoint
    )
    if strategy == "adaptive_temperature_continuation":
        weight_params = checkpoint["weight_params"]
    elif strategy == "adaptive_rank_continuation":
        probabilities = extend_rank_probabilities(
            checkpoint["mu"], initialization_probabilities(item)
        )
        weight_params = np.asarray(
            weight_parameters_from_mu(probabilities, "joint_spherical"), dtype=float
        ).tolist()
    else:
        raise ValueError("Only continuation strategies have an inherited state.")
    return {
        "selected_gates": checkpoint["selected_gates"],
        "theta_params": checkpoint["theta_params"],
        "weight_params": weight_params,
        # The inherited-parent depth is recorded separately.  Each child
        # continuation starts at the ordinary iteration-10 logical checkpoint
        # so it can itself provide a well-defined checkpoint to later cells.
        "adapt_steps_completed": ADAPT_CHECKPOINT_ITERATION,
    }


def ensure_parent_checkpoint(
    output_dir: Path,
    parent_item: dict,
    parent: dict,
    requested_iteration: int,
    source_revision: str,
) -> dict:
    """Return or lazily construct a parent checkpoint at the requested depth."""
    requested = int(requested_iteration)
    if requested == ADAPT_CHECKPOINT_ITERATION:
        return dict(parent["continuation_checkpoint"])
    if requested not in SECOND_LEVEL_CHECKPOINT_ITERATIONS:
        raise ValueError(f"Unsupported checkpoint iteration {requested}.")
    reject_parent_plateau(parent, requested)

    stored = parent.get("continuation_checkpoints", {}).get(str(requested))
    if stored is not None and int(stored["adapt_iteration"]) == requested:
        return dict(stored)
    destination = auxiliary_checkpoint_path(output_dir, parent_item, requested)
    cached_payload = (
        json.loads(destination.read_text(encoding="utf-8"))
        if destination.exists()
        else None
    )

    previous_requested = checkpoint_predecessor(
        requested, SECOND_LEVEL_CHECKPOINT_ITERATIONS
    )
    previous = ensure_parent_checkpoint(
        output_dir,
        parent_item,
        parent,
        previous_requested,
        source_revision,
    )
    previous_actual = int(previous["adapt_iteration"])
    if previous_actual >= requested:
        return dict(previous)

    seed = 910000 + 1000 * int(parent_item["beta_index"]) + (
        10 * int(parent_item["rank_index"])
    ) + requested
    restart_path = destination.with_suffix(".progress.json")
    starting_state = optimizer_initial_state(previous)
    if cached_payload is not None and (
        cached_payload.get("schema_version") == SCHEMA_VERSION
        and cached_payload.get("protocol") == PROTOCOL
        and cached_payload.get("source_revision") == source_revision
        and cached_payload.get("task") == parent_item
        and int(cached_payload.get("requested_adapt_iteration", -1))
        == requested
        and "max_adapt_gates" in cached_payload
        and cached_payload["max_adapt_gates"] == MAX_ADAPT_GATES
        and json.dumps(cached_payload.get("starting_state"), sort_keys=True)
        == json.dumps(starting_state, sort_keys=True)
    ):
        cached = require_parent_checkpoint(
            cached_payload["checkpoint"], requested,
            reason=cached_payload.get("extension_stopping_reason"),
        )
        if int(cached["adapt_iteration"]) <= int(
            cached_payload.get("starting_adapt_iteration", -1)
        ):
            raise ContinuationCheckpointUnavailable(
                "The cached parent continuation-only extension made no "
                "progress while constructing iteration "
                f"{requested}."
            )
        return cached
    latest = dict(previous)
    if restart_path.exists():
        saved = json.loads(restart_path.read_text(encoding="utf-8"))
        if (
            saved.get("schema_version") == SCHEMA_VERSION
            and saved.get("protocol") == PROTOCOL
            and saved.get("task") == parent_item
            and saved.get("source_revision") == source_revision
            and saved.get("requested_adapt_iteration") == requested
            and saved.get("max_adapt_gates") == MAX_ADAPT_GATES
            and json.dumps(saved.get("starting_state"), sort_keys=True)
            == json.dumps(starting_state, sort_keys=True)
        ):
            latest = saved["latest_state"]
            if not previous_actual <= int(latest["adapt_iteration"]) <= requested:
                raise ValueError("Parent extension checkpoint has invalid iteration.")

    def save_extension_progress(snapshot: dict) -> None:
        atomic_json(
            restart_path,
            {
                "schema_version": SCHEMA_VERSION,
                "protocol": PROTOCOL,
                "source_revision": source_revision,
                "task": parent_item,
                "phase": "continuation_extension",
                "requested_adapt_iteration": requested,
                "starting_adapt_iteration": previous_actual,
                "starting_state": starting_state,
                "max_adapt_gates": MAX_ADAPT_GATES,
                "latest_state": json_adapt_snapshot(snapshot),
                "restart_semantics": "deterministic_adapt_boundary_restart",
            },
        )

    save_extension_progress(latest)
    completed = int(latest["adapt_iteration"])
    optimizer = build_optimizer(
        parent_item,
        seed,
        progress_callback=save_extension_progress,
        adapt_iters=requested - completed,
        rank_error_stop_ratio=RANK_ERROR_STOP_RATIO,
        rank_error_stop_min_iterations=requested,
    )
    result = optimizer.run(
        initial_selected_gates=latest["selected_gates"],
        initial_theta_params=latest["theta_params"],
        initial_weight_params=latest["weight_params"],
        initial_adapt_steps_completed=completed,
        preoptimize_initial_circuit=True,
        frozen_theta_prefix=configured_bogoliubov_parameter_count(),
        seed_unfreeze_interval=BKC_SEED_UNFREEZE_INTERVAL,
        final_unfreeze_seed=True,
        initial_optimizer_restart_state=latest.get(
            "optimizer_restart_state"
        ),
    )
    checkpoint = select_continuation_checkpoint(
        [optimizer.adapt_history, [latest]], requested
    )
    checkpoint["mu"] = np.asarray(
        optimizer.probabilities(
            np.asarray(checkpoint["weight_params"], dtype=float),
            np.asarray(checkpoint["theta_params"], dtype=float),
        ),
        dtype=float,
    ).tolist()
    actual = int(checkpoint["adapt_iteration"])
    payload = {
        "schema_version": SCHEMA_VERSION,
        "protocol": PROTOCOL,
        "source_revision": source_revision,
        "task": parent_item,
        "requested_adapt_iteration": requested,
        "starting_adapt_iteration": previous_actual,
        "starting_state": starting_state,
        "max_adapt_gates": MAX_ADAPT_GATES,
        "checkpoint": checkpoint,
        "extension_stopping_reason": result.stopping_reason,
    }
    atomic_json(destination, payload)
    require_parent_checkpoint(checkpoint, requested, reason=result.stopping_reason)
    if actual <= previous_actual:
        raise ContinuationCheckpointUnavailable(
            "The parent continuation-only extension made no progress beyond "
            f"iteration {previous_actual} while constructing iteration {requested}."
        )
    return checkpoint


def build_optimizer(
    item: dict,
    seed: int,
    progress_callback=None,
    shared_gate_cap_provider=None,
    shared_gate_cap_publisher=None,
    *,
    adapt_iters: int | None = MAX_ADDITIONAL_ITERATIONS,
    rank_error_stop_ratio: float | None | object = _CONFIGURED_RANK_ERROR_STOP_RATIO,
    rank_error_stop_min_iterations: int = 0,
    kerr_interaction: float | None = None,
    c_states_override: list[tuple[int, ...]] | None = None,
) -> TEPIDGenericAdaptOptimizer:
    if rank_error_stop_ratio is _CONFIGURED_RANK_ERROR_STOP_RATIO:
        rank_error_stop_ratio = RANK_ERROR_STOP_RATIO
    stage_interaction = (
        KERR_INTERACTION
        if kerr_interaction is None
        else float(kerr_interaction)
    )
    hamiltonian, basis = model(stage_interaction)
    seeds = (
        list(c_states_override)
        if c_states_override is not None
        else select_bkc_reference_states(
            hamiltonian,
            basis,
            int(item["rank"]),
            BKC_REFERENCE_SELECTION,
        )
    )
    # Match Table I of arXiv:2606.05297v1.  The quadratic BKC pool is Gaussian:
    # all-to-all beam splitters and two-mode squeezers, plus one phase rotation
    # and one single-mode squeezer per site.  K and CK are admitted only for
    # BKC+Kerr.  The U-suffixed implementations exponentiate the hard-wall
    # anti-Hermitian generators and are therefore the unitary finite-cutoff
    # realizations of the paper's BS, S2, and S gates.
    include_kerr = not np.isclose(stage_interaction, 0.0)
    pool = bkc_gate_pool(NUM_SITES, include_kerr=include_kerr)
    fallback_block = bkc_hva_fallback_block(
        pool, include_kerr=include_kerr
    )
    storage = os.environ.get("BKC_HAMILTONIAN_STORAGE", "dense").strip().lower()
    if storage not in {"dense", "bcoo"}:
        raise ValueError("BKC_HAMILTONIAN_STORAGE must be 'dense' or 'bcoo'.")
    optimization_hamiltonian = (
        jsparse.BCOO.fromdense(hamiltonian)
        if storage == "bcoo"
        else hamiltonian
    )
    return TEPIDGenericAdaptOptimizer(
        cutoff_N=CUTOFF - 1,
        beta=float(item["beta"]),
        hamiltonian=optimization_hamiltonian,
        m=int(item["rank"]),
        c_states=seeds,
        num_sites=NUM_SITES,
        gate_pool=pool,
        periodic_pool=PERIODIC,
        adapt_iters=adapt_iters,
        max_adapt_gates=MAX_ADAPT_GATES,
        grad_threshold=1e-8,
        lookahead_top_k=ADAPT_TOP_K,
        lookahead_workers=LOOKAHEAD_WORKERS,
        candidate_restart_workers=CANDIDATE_RESTART_WORKERS,
        candidate_maxiter=500,
        candidate_improvement_threshold=1e-10,
        bfgs_maxiter=500,
        routine_gate_window=ROUTINE_GATE_WINDOW,
        full_reopt_gate_interval=FULL_REOPT_GATE_INTERVAL,
        adaptive_routine_gtol=ADAPTIVE_ROUTINE_GTOL,
        cache_routine_prefix=CACHE_ROUTINE_PREFIX,
        near_rank_target_factor=NEAR_RANK_TARGET_FACTOR,
        seed=int(seed),
        exact_compare=True,
        simulation_basis_states=basis,
        weight_mode="joint_spherical",
        initial_weight_strategy=INITIALIZATION,
        candidate_restarts=4,
        candidate_init_amp=0.05,
        symmetry_trigger=1e-6,
        insertion_escape=False,
        insertion_top_k=5,
        nonlinear_block_fallback=True,
        fallback_block=fallback_block,
        selection_rule="raw_gradient",
        adapt_objective="thermal",
        operator_evolution="materialized",
        rank_error_stop_ratio=rank_error_stop_ratio,
        rank_error_stop_floor=RANK_ERROR_STOP_FLOOR,
        rank_error_stop_min_iterations=rank_error_stop_min_iterations,
        progress_callback=progress_callback,
        shared_gate_cap_provider=shared_gate_cap_provider,
        shared_gate_cap_publisher=shared_gate_cap_publisher,
        progress_rescue=(
            PROGRESS_RESCUE and rank_error_stop_ratio is not None
        ),
        progress_rescue_window=PROGRESS_RESCUE_WINDOW,
        progress_rescue_min_fraction=PROGRESS_RESCUE_MIN_FRACTION,
        progress_rescue_cooldown=PROGRESS_RESCUE_COOLDOWN,
        progress_rescue_stall_patience=PROGRESS_RESCUE_STALL_PATIENCE,
        progress_rescue_target_ratio=PROGRESS_RESCUE_TARGET_RATIO,
        equal_gate_count_rescue=True,
    )


def interaction_continuation_enabled() -> bool:
    """Return whether the BKC+Kerr warm start follows an interaction path."""
    if BKC_INTERACTION_CONTINUATION not in {"auto", "none"}:
        raise ValueError(
            "BKC_INTERACTION_CONTINUATION must be 'auto' or 'none'."
        )
    return (
        BKC_INTERACTION_CONTINUATION == "auto"
        and BKC_INITIAL_CIRCUIT != BKC_INITIAL_CIRCUIT_NONE
        and not np.isclose(KERR_INTERACTION, 0.0)
    )


def prepare_interaction_continuation(
    *,
    item: dict,
    seed: int,
    target_optimizer: TEPIDGenericAdaptOptimizer,
    initial: dict,
    initial_circuit,
) -> tuple[dict, dict]:
    """Warm the shared seed through intermediate Kerr interactions.

    The final target interaction is optimized by the production run itself,
    so this helper evaluates every preceding point in the requested path.
    Only the final target result is reported as a grid candidate.
    """
    schedule = bkc_interaction_continuation_schedule(KERR_INTERACTION)
    diagnostics = {
        "enabled": interaction_continuation_enabled(),
        "schedule": list(schedule),
        "completed_stages": [],
    }
    if not diagnostics["enabled"]:
        return initial, diagnostics

    current = dict(initial)
    fixed_states = list(target_optimizer.c_states)
    frozen_prefix = int(initial_circuit.bogoliubov_parameter_count)
    for stage_index, stage_interaction in enumerate(schedule[:-1]):
        stage_optimizer = build_optimizer(
            item,
            seed + 70000 + stage_index,
            adapt_iters=0,
            rank_error_stop_ratio=None,
            kerr_interaction=float(stage_interaction),
            c_states_override=fixed_states,
        )
        stage_result = stage_optimizer.run(
            initial_selected_gates=current["selected_gates"],
            initial_theta_params=current["theta_params"],
            initial_weight_params=current["weight_params"],
            initial_adapt_steps_completed=0,
            preoptimize_initial_circuit=False,
            frozen_theta_prefix=frozen_prefix,
            seed_unfreeze_interval=0,
            final_unfreeze_seed=False,
        )
        current = {
            "selected_gates": stage_result.selected_gates,
            "theta_params": np.asarray(stage_result.theta_params, dtype=float),
            "weight_params": np.asarray(stage_result.weight_params, dtype=float),
            "adapt_steps_completed": 0,
        }
        diagnostics["completed_stages"].append(
            {
                "interaction": float(stage_interaction),
                "free_energy": float(stage_result.free_energy),
            }
        )
    return current, diagnostics


def rescue_seed_starts(
    theta: np.ndarray, *, seed: int, restarts: int, perturbation: float
) -> list[np.ndarray]:
    """Include the structured seed and reproducible nearby alternatives."""
    if restarts < 0:
        raise ValueError("BKC_RESCUE_SEED_RESTARTS must be nonnegative.")
    if not np.isfinite(perturbation) or perturbation < 0.0:
        raise ValueError("BKC_RESCUE_SEED_PERTURBATION must be finite and nonnegative.")
    baseline = np.asarray(theta, dtype=float)
    rng = np.random.default_rng(int(seed) + 910_000)
    return [baseline.copy()] + [
        baseline + rng.normal(0.0, perturbation, size=baseline.shape)
        for _ in range(restarts)
    ]


def run_candidate(
    output_dir: Path,
    beta_index: int,
    rank_index: int,
    strategy: str,
    source_revision: str,
    force: bool,
    inherited_checkpoint_iteration: int = ADAPT_CHECKPOINT_ITERATION,
) -> Path:
    invocation_started = time.perf_counter()
    canonical_raw_bkc_initial_circuit(BKC_INITIAL_CIRCUIT)
    if BKC_RESCUE_SEED_RESTARTS != 0:
        raise ValueError("BKC_RESCUE_SEED_RESTARTS must be 0 for raw initialization.")
    item = task(beta_index, rank_index)
    configured_initial_circuit = make_bkc_initial_circuit(
        BKC_INITIAL_CIRCUIT,
        num_sites=NUM_SITES,
        hopping=HOPPING,
        pairing=PAIRING,
        chemical_potential=CHEMICAL_POTENTIAL,
        kerr_interaction=KERR_INTERACTION,
        periodic=PERIODIC,
        kerr_initial_angle=BKC_SEED_KERR_ANGLE,
        correction_scale=BKC_SEED_CORRECTION_SCALE,
    )
    initial_circuit_metadata = (
        {"name": BKC_INITIAL_CIRCUIT_NONE, "num_gates": 0}
        if configured_initial_circuit is None
        else configured_initial_circuit.to_metadata()
    )
    if strategy not in applicable_strategies(beta_index, rank_index):
        raise ValueError(f"{strategy} is unavailable for {item}.")
    inherited_checkpoint_iteration = int(inherited_checkpoint_iteration)
    if strategy == "fresh_start" and (
        inherited_checkpoint_iteration != ADAPT_CHECKPOINT_ITERATION
    ):
        raise ValueError("Fresh starts do not use deeper inherited checkpoints.")
    destination = candidate_path(
        output_dir, item, strategy, inherited_checkpoint_iteration
    )
    if destination.exists() and not force:
        existing = json.loads(destination.read_text(encoding="utf-8"))
        if current_protocol_payload(existing, source_revision):
            print(f"already complete: {destination}", flush=True)
            return destination

    inherited_checkpoint_actual_iteration = None
    parent = parent_for_strategy(
        output_dir,
        beta_index,
        rank_index,
        strategy,
        source_revision,
    )
    if parent is None:
        initial = None
    else:
        parent_item = parent_item_for_strategy(
            beta_index, rank_index, strategy
        )
        inherited_checkpoint = ensure_parent_checkpoint(
            output_dir,
            parent_item,
            parent,
            inherited_checkpoint_iteration,
            source_revision,
        )
        inherited_checkpoint_actual_iteration = int(
            inherited_checkpoint["adapt_iteration"]
        )
        initial = continuation_initial_result(
            item, strategy, parent, inherited_checkpoint
        )
    restart_path = progress_path(
        output_dir, item, strategy, inherited_checkpoint_iteration
    )
    restart = None
    if restart_path.exists() and not force:
        restart = json.loads(restart_path.read_text(encoding="utf-8"))
        if (
            restart.get("schema_version") == SCHEMA_VERSION
            and restart.get("protocol") == PROTOCOL
            and restart.get("source_revision") == source_revision
            and restart.get("strategy") == strategy
            and restart.get("task") == item
            and int(restart.get("inherited_checkpoint_iteration", 10))
            == inherited_checkpoint_iteration
        ):
            latest = restart["latest_state"]
            initial = {
                "selected_gates": latest["selected_gates"],
                "theta_params": latest["theta_params"],
                "weight_params": latest["weight_params"],
                "adapt_steps_completed": int(latest["adapt_iteration"]),
                "optimizer_restart_state": latest.get(
                    "optimizer_restart_state"
                ),
            }
            print(
                "resuming checkpoint: "
                f"iteration={latest['adapt_iteration']} "
                f"gates={latest['num_gates']}",
                flush=True,
            )
        else:
            restart = None

    progress_state = {} if restart is None else dict(restart)
    runtime_before_invocation = float(
        progress_state.get("runtime_total_seconds", 0.0)
    )
    # Older progress files contain only the main circuit and have no phase.
    phase = progress_state.get("phase", "main")
    reported_result = progress_state.get("reported_result")
    if phase not in {"main", "continuation_extension", "finalizing"}:
        raise ValueError(f"Unknown candidate checkpoint phase: {phase!r}.")
    if phase != "main" and reported_result is None:
        raise ValueError("Continuation restart lacks its frozen reported result.")
    initial_circuit_metadata = progress_state.get(
        "initial_circuit", initial_circuit_metadata
    )
    interaction_continuation = progress_state.get(
        "interaction_continuation",
        {"enabled": False, "schedule": [], "completed_stages": []},
    )
    extension_performed = bool(progress_state.get("extension_performed", False))
    extension_stopping_reason = progress_state.get("extension_stopping_reason")

    def save_progress(snapshot: dict) -> None:
        latest = json_adapt_snapshot(snapshot)
        previous_latest = progress_state.get("latest_state", {})
        if (
            "optimizer_restart_state" not in latest
            and "optimizer_restart_state" in previous_latest
        ):
            latest["optimizer_restart_state"] = previous_latest[
                "optimizer_restart_state"
            ]
        saved_checkpoint = progress_state.get("continuation_checkpoint")
        if int(latest["adapt_iteration"]) <= ADAPT_CHECKPOINT_ITERATION:
            saved_checkpoint = dict(latest)
            saved_checkpoint["requested_adapt_iteration"] = (
                ADAPT_CHECKPOINT_ITERATION
            )
            saved_checkpoint["used_last_available_state"] = (
                int(latest["adapt_iteration"]) < ADAPT_CHECKPOINT_ITERATION
            )
        payload = {
            "schema_version": SCHEMA_VERSION,
            "protocol": PROTOCOL,
            "source_revision": source_revision,
            "task": item,
            "strategy": strategy,
            "phase": phase,
            "reported_result": reported_result,
            "extension_performed": extension_performed,
            "extension_stopping_reason": extension_stopping_reason,
            "restart_semantics": "deterministic_adapt_boundary_restart",
            "inherited_checkpoint_iteration": inherited_checkpoint_iteration,
            "inherited_checkpoint_actual_iteration": (
                inherited_checkpoint_actual_iteration
            ),
            "latest_state": latest,
            "continuation_checkpoint": saved_checkpoint,
            "initial_circuit": initial_circuit_metadata,
            "interaction_continuation": interaction_continuation,
            "runtime_total_seconds": float(
                runtime_before_invocation
                + time.perf_counter()
                - invocation_started
            ),
            "runtime_current_invocation_seconds": float(
                time.perf_counter() - invocation_started
            ),
        }
        atomic_json(restart_path, payload)
        progress_state.clear()
        progress_state.update(payload)

    seed = (
        310000
        + 1000 * beta_index
        + 10 * rank_index
        + STRATEGIES.index(strategy)
        + (
            0
            if inherited_checkpoint_iteration == ADAPT_CHECKPOINT_ITERATION
            else 10000 * inherited_checkpoint_iteration
        )
    )
    coordination_path = shared_gate_target_path(
        cell_directory(output_dir, item), source_revision
    )
    optimizer = build_optimizer(
        item,
        seed,
        progress_callback=save_progress,
        shared_gate_cap_provider=None,
        shared_gate_cap_publisher=None,
    )
    initial_circuit = None
    initial_seed_preoptimized = False
    if initial is None and BKC_INITIAL_CIRCUIT != BKC_INITIAL_CIRCUIT_NONE:
        initial_circuit = configured_initial_circuit
        optimizer.selected_gates = pool_tuples_to_specs(
            initial_circuit.gates, NUM_SITES
        )
        use_multistart = (
            BKC_INITIAL_CIRCUIT == BKC_INITIAL_CIRCUIT_RESCUE_BLOCK
            and BKC_RESCUE_SEED_RESTARTS > 0
        )
        starts = rescue_seed_starts(
            np.asarray(initial_circuit.theta_params, dtype=float),
            seed=seed,
            restarts=BKC_RESCUE_SEED_RESTARTS if use_multistart else 0,
            perturbation=BKC_RESCUE_SEED_PERTURBATION,
        )
        seed_scores = []
        selected_seed = None
        for start_index, initial_theta in enumerate(starts):
            branch_energies = np.asarray(
                optimizer.rotated_seed_energies(
                    jnp.asarray(initial_theta, dtype=jnp.float64)
                ),
                dtype=float,
            )
            shifted = -float(item["beta"]) * (
                branch_energies - float(branch_energies.min())
            )
            probabilities = np.exp(shifted)
            probabilities /= float(probabilities.sum())
            trial_initial = {
                "selected_gates": initial_circuit.gates,
                "theta_params": initial_theta,
                "weight_params": np.asarray(
                    weight_parameters_from_mu(
                        probabilities, optimizer.weight_mode
                    ),
                    dtype=float,
                ),
                "adapt_steps_completed": 0,
            }
            trial_initial, trial_continuation = prepare_interaction_continuation(
                item=item,
                seed=seed + 1000 * start_index,
                target_optimizer=optimizer,
                initial=trial_initial,
                initial_circuit=initial_circuit,
            )
            if use_multistart:
                trial_optimizer = build_optimizer(
                    item,
                    seed + 90_000 + start_index,
                    adapt_iters=0,
                    rank_error_stop_ratio=None,
                    c_states_override=list(optimizer.c_states),
                )
                trial_result = trial_optimizer.run(
                    initial_selected_gates=trial_initial["selected_gates"],
                    initial_theta_params=trial_initial["theta_params"],
                    initial_weight_params=trial_initial["weight_params"],
                    initial_adapt_steps_completed=0,
                    preoptimize_initial_circuit=False,
                    frozen_theta_prefix=0,
                    final_unfreeze_seed=True,
                )
                score = float(trial_result.free_energy)
                trial_initial = {
                    "selected_gates": trial_result.selected_gates,
                    "theta_params": np.asarray(trial_result.theta_params, dtype=float),
                    "weight_params": np.asarray(trial_result.weight_params, dtype=float),
                    "adapt_steps_completed": 0,
                }
                seed_scores.append(score if np.isfinite(score) else None)
            else:
                score = float("inf")
            if (not use_multistart or np.isfinite(score)) and (
                selected_seed is None or score < selected_seed[0]
            ):
                selected_seed = (score, start_index, trial_initial, trial_continuation)
        if selected_seed is None:
            raise RuntimeError("Every rescue-seed preoptimization was non-finite.")
        _, selected_start_index, initial, interaction_continuation = selected_seed
        if use_multistart:
            initial_seed_preoptimized = True
            initial_circuit_metadata["multistart"] = {
                "start_count": len(starts),
                "perturbation_std": BKC_RESCUE_SEED_PERTURBATION,
                "selected_start_index": selected_start_index,
                "optimized_free_energies": seed_scores,
            }
            print(
                "rescue-seed multistart: "
                f"selected {selected_start_index + 1}/{len(starts)} "
                f"with F={selected_seed[0]:.12e}",
                flush=True,
            )
    frozen_seed_parameters = (
        0
        if configured_initial_circuit is None
        else int(configured_initial_circuit.bogoliubov_parameter_count)
    )
    histories = []
    if phase == "main":
        result = optimizer.run(
            initial_selected_gates=None if initial is None else initial["selected_gates"],
            initial_theta_params=None if initial is None else initial["theta_params"],
            initial_weight_params=None if initial is None else initial["weight_params"],
            initial_adapt_steps_completed=(
                None if initial is None else initial["adapt_steps_completed"]
            ),
            preoptimize_initial_circuit=(
                initial is not None and not initial_seed_preoptimized
            ),
            reweight_continuation_at_target_beta=(
                initial is not None
                and strategy == "adaptive_temperature_continuation"
            ),
            frozen_theta_prefix=frozen_seed_parameters,
            seed_unfreeze_interval=BKC_SEED_UNFREEZE_INTERVAL,
            final_unfreeze_seed=True,
            initial_optimizer_restart_state=(
                None
                if initial is None
                else initial.get("optimizer_restart_state")
            ),
        )
        diagnostic_args = argparse.Namespace(degeneracy_tol=1e-8, fidelity_eig_tol=1e-14)
        reported_result = add_bh_diagnostics(
            diagnostic_args, optimizer, result.to_dict()
        )
        reported_result["initial_circuit"] = initial_circuit_metadata
        reported_result["interaction_continuation"] = interaction_continuation
        histories.append(optimizer.adapt_history)
        phase = (
            "continuation_extension"
            if procedure_b_extension_required(reported_result, ADAPT_CHECKPOINT_ITERATION)
            else "finalizing"
        )
        # Persist the reported solution before any continuation-only work.
        save_progress(reported_state_from_result(reported_result))

    row = dict(reported_result)
    reported_state = reported_state_from_result(row)
    # On resume, the new optimizer history may begin *after* iteration ten.
    histories.append([reported_state])
    saved_checkpoint = progress_state.get("continuation_checkpoint")
    if saved_checkpoint is not None:
        histories.append([saved_checkpoint])
    histories.append([progress_state["latest_state"]])
    # A resumed extension must not run/reoptimize the reported circuit again.
    optimizer.selected_gates = pool_tuples_to_specs(
        row["selected_gates"], NUM_SITES
    )
    continuation_optimizer = None
    if phase == "continuation_extension":
        extension_initial = progress_state["latest_state"]
        completed = int(extension_initial["adapt_iteration"])
        if completed > ADAPT_CHECKPOINT_ITERATION:
            raise ValueError("Procedure-B extension checkpoint exceeds its target.")
        extension_performed = True
        continuation_optimizer = build_optimizer(
            item,
            seed,
            progress_callback=save_progress,
            adapt_iters=ADAPT_CHECKPOINT_ITERATION - completed,
            rank_error_stop_ratio=None,
        )
        continuation_result = continuation_optimizer.run(
            initial_selected_gates=extension_initial["selected_gates"],
            initial_theta_params=extension_initial["theta_params"],
            initial_weight_params=extension_initial["weight_params"],
            initial_adapt_steps_completed=completed,
            preoptimize_initial_circuit=True,
            frozen_theta_prefix=frozen_seed_parameters,
            seed_unfreeze_interval=BKC_SEED_UNFREEZE_INTERVAL,
            final_unfreeze_seed=True,
            initial_optimizer_restart_state=extension_initial.get(
                "optimizer_restart_state"
            ),
        )
        histories.append(continuation_optimizer.adapt_history)
        extension_stopping_reason = continuation_result.stopping_reason
        phase = "finalizing"
        save_progress(reported_state_from_result(continuation_result.to_dict()))
    checkpoint = select_continuation_checkpoint(
        histories, ADAPT_CHECKPOINT_ITERATION
    )
    probability_optimizer = continuation_optimizer or optimizer
    checkpoint["mu"] = np.asarray(
        probability_optimizer.probabilities(
            np.asarray(checkpoint["weight_params"], dtype=float),
            np.asarray(checkpoint["theta_params"], dtype=float),
        ),
        dtype=float,
    ).tolist()
    continuation_checkpoints = {str(ADAPT_CHECKPOINT_ITERATION): checkpoint}
    for requested in SECOND_LEVEL_CHECKPOINT_ITERATIONS:
        try:
            deeper = select_continuation_checkpoint(histories, requested)
        except ValueError:
            continue
        if int(deeper["adapt_iteration"]) != int(requested):
            continue
        deeper["mu"] = np.asarray(
            probability_optimizer.probabilities(
                np.asarray(deeper["weight_params"], dtype=float),
                np.asarray(deeper["theta_params"], dtype=float),
            ),
            dtype=float,
        ).tolist()
        continuation_checkpoints[str(requested)] = deeper
    density = np.asarray(
        optimizer.density_matrix(
            jnp.asarray(row["weight_params"], dtype=jnp.float64),
            jnp.asarray(row["theta_params"], dtype=jnp.float64),
        ),
        dtype=np.complex128,
    )
    basis = model()[1]
    tepid_boundary = float(
        sum(
            probability
            for state, probability in zip(basis, np.real(np.diag(density)))
            if max(state) == CUTOFF - 1
        )
    )
    row.update(
        {
            "schema_version": SCHEMA_VERSION,
            "protocol": PROTOCOL,
            "model": (
                "quadratic_bkc" if np.isclose(KERR_INTERACTION, 0.0) else "bkc_kerr"
            ),
            "strategy": strategy,
            "inherited_checkpoint_iteration": inherited_checkpoint_iteration,
            "second_level_rescue_candidate": (
                inherited_checkpoint_iteration
                > ADAPT_CHECKPOINT_ITERATION
            ),
            "task": item,
            "beta_J": float(item["beta"]),
            "beta0": None if BETA0 is None else float(BETA0),
            "epsilon_omit": (
                None if EPSILON_OMIT is None else float(EPSILON_OMIT)
            ),
            "temperature_grid_source": TEMPERATURE_GRID_SOURCE,
            "ground_state_population_window": (
                None
                if GROUND_STATE_POPULATION_WINDOW is None
                else list(GROUND_STATE_POPULATION_WINDOW)
            ),
            "rank": int(item["rank"]),
            "source_revision": source_revision,
            "runtime_seconds": float(
                runtime_before_invocation
                + time.perf_counter()
                - invocation_started
            ),
            "runtime_current_invocation_seconds": float(
                time.perf_counter() - invocation_started
            ),
            "runtime_accumulated_before_invocation_seconds": float(
                runtime_before_invocation
            ),
            "runtime_scope": "checkpointed_cumulative_candidate_wall_clock",
            "runtime_includes": [
                "model_and_optimizer_setup", "seed_multistarts",
                "interaction_continuation", "parent_extensions",
                "optimization", "diagnostics", "procedure_b_extension",
                "earlier_checkpointed_invocations",
            ],
            "runtime_excludes": [
                "scheduler_queue_time",
                "discarded_work_after_the_last_durable_checkpoint",
            ],
            "runtime_is_total_method_cost": False,
            "runtime_is_checkpointed_cumulative_candidate_cost": True,
            "restart_semantics": "deterministic_adapt_boundary_restart",
            "num_sites": NUM_SITES,
            "cutoff": CUTOFF,
            "sector_dimension": len(basis),
            "parity_sector": PARITY_SECTOR,
            "periodic": PERIODIC,
            "J": HOPPING,
            "pairing": PAIRING,
            "chemical_potential": CHEMICAL_POTENTIAL,
            "kerr_interaction": KERR_INTERACTION,
            "requested_initial_weight_strategy": INITIALIZATION,
            "reference_selection": BKC_REFERENCE_SELECTION,
            "reference_states": [list(state) for state in optimizer.c_states],
            "diagonal_boltzmann_for_new_probability_components": (
                INITIALIZATION == "diagonal_boltzmann"
            ),
            "target_beta_reweighting": True,
            "adapt_top_k": ADAPT_TOP_K,
            "adapt_screening_policy": ADAPT_SCREENING_POLICY,
            "insertion_escape": False,
            "lookahead_workers": LOOKAHEAD_WORKERS,
            "candidate_restart_workers": CANDIDATE_RESTART_WORKERS,
            "routine_gate_window": ROUTINE_GATE_WINDOW,
            "full_reopt_gate_interval": FULL_REOPT_GATE_INTERVAL,
            "adaptive_routine_gtol": ADAPTIVE_ROUTINE_GTOL,
            "routine_gtol_reference": "fixed_1e-10",
            "bfgs_gradient_tolerance_policy": "fixed_1e-10",
            "cache_routine_prefix": CACHE_ROUTINE_PREFIX,
            "near_rank_target_factor": NEAR_RANK_TARGET_FACTOR,
            "rescue_seed_restarts": BKC_RESCUE_SEED_RESTARTS,
            "rescue_seed_perturbation": BKC_RESCUE_SEED_PERTURBATION,
            "seed_unfreeze_interval": BKC_SEED_UNFREEZE_INTERVAL,
            "equal_gate_count_rescue": not np.isclose(
                KERR_INTERACTION, 0.0
            ),
            "interaction_continuation_mode": BKC_INTERACTION_CONTINUATION,
            "max_adapt_gates": MAX_ADAPT_GATES,
            "max_additional_adapt_iterations": MAX_ADDITIONAL_ITERATIONS,
            "rank_error_stop_ratio": RANK_ERROR_STOP_RATIO,
            "rank_error_stop_floor": RANK_ERROR_STOP_FLOOR,
            "rank_error_stop_min_iterations": 0,
            "progress_rescue": PROGRESS_RESCUE,
            "progress_rescue_window": PROGRESS_RESCUE_WINDOW,
            "progress_rescue_min_fraction": PROGRESS_RESCUE_MIN_FRACTION,
            "progress_rescue_cooldown": PROGRESS_RESCUE_COOLDOWN,
            "progress_rescue_stall_patience": (
                PROGRESS_RESCUE_STALL_PATIENCE
            ),
            "progress_rescue_target_ratio": PROGRESS_RESCUE_TARGET_RATIO,
            "second_level_checkpoint_iterations": list(
                SECOND_LEVEL_CHECKPOINT_ITERATIONS
            ),
            "checkpoint_recovery": True,
            "continuation_seed_procedure": DEFAULT_CONTINUATION_SEED_PROCEDURE,
            "reported_state": reported_state,
            "continuation_extension_performed": extension_performed,
            "continuation_extension_stopping_reason": extension_stopping_reason,
            "continuation_extension_adapt_iteration": int(
                checkpoint["adapt_iteration"]
            ),
            "continuation_extension_num_gates": int(checkpoint["num_gates"]),
            "continuation_checkpoint": checkpoint,
            "continuation_checkpoints": continuation_checkpoints,
            "parent_beta_J": None if parent is None else float(parent["beta_J"]),
            "parent_rank": None if parent is None else int(parent["rank"]),
            "parent_winning_strategy": (
                None if parent is None else parent["winning_strategy"]
            ),
            "tepid_boundary_probability": tepid_boundary,
            "gate_synchronized_tournament": False,
            "shared_gate_target": None,
            "architecture_growth_policy": "unbounded_independent_strategies_v1",
            "winner_selection_metric": WINNER_SELECTION_METRIC,
            "operator_pool_source": "Table I of arXiv:2606.05297v1",
            "paper_gate_names": (
                ["BS", "R", "S2", "S", "K", "CK"]
                if not np.isclose(KERR_INTERACTION, 0.0)
                else ["BS", "R", "S2", "S"]
            ),
            "finite_cutoff_gate_realization": (
                ["BSU", "R", "S2U", "SU", "K", "CK"]
                if not np.isclose(KERR_INTERACTION, 0.0)
                else ["BSU", "R", "S2U", "SU"]
            ),
            "pool_connectivity": "all_to_all",
            "state_normalization_after_each_gate": True,
            "thermal_ensemble_orthogonality_required": True,
            "structured_block_fallback": (
                "full_bkc_kerr_hva_layer"
                if not np.isclose(KERR_INTERACTION, 0.0)
                else "full_quadratic_bkc_hva_layer"
            ),
            "fallback_block": [gate.as_tuple() for gate in optimizer.fallback_block],
        }
    )
    atomic_json(destination, row)
    print(
        f"candidate m={item['rank']} beta={item['beta']:g} strategy={strategy} "
        f"F={row['free_energy']:.12e} gates={row['num_adapt_gates']}",
        flush=True,
    )
    return destination


def finalize_cell(
    output_dir: Path,
    beta_index: int,
    rank_index: int,
    force: bool,
    source_revision: str = "unknown",
) -> Path:
    item = task(beta_index, rank_index)
    destination = winner_path(output_dir, item)
    if destination.exists() and not force:
        existing = json.loads(destination.read_text(encoding="utf-8"))
        if current_protocol_payload(existing, source_revision):
            print(f"already complete: {destination}", flush=True)
            return destination
    candidates = []
    for strategy in applicable_strategies(beta_index, rank_index):
        path = candidate_path(output_dir, item, strategy)
        if not path.exists():
            raise FileNotFoundError(f"Missing tournament candidate: {path}")
        candidate = json.loads(path.read_text(encoding="utf-8"))
        if not current_protocol_payload(candidate, source_revision):
            raise ValueError(f"Tournament candidate uses a stale protocol: {path}")
        candidates.append(candidate)
    initial_candidates = list(candidates)
    attempted_second_level_iterations: list[int] = []
    second_level_triggered = initial_three_strategy_round_stalled(
        initial_candidates
    )
    if second_level_triggered:
        print(
            "all three iteration-10 strategies stalled; starting lazy "
            "second-level continuation rescue",
            flush=True,
        )
        for checkpoint_iteration in SECOND_LEVEL_CHECKPOINT_ITERATIONS:
            attempted_second_level_iterations.append(checkpoint_iteration)
            rescue_round = []
            for strategy in (
                "adaptive_temperature_continuation",
                "adaptive_rank_continuation",
            ):
                try:
                    path = run_candidate(
                        output_dir,
                        beta_index,
                        rank_index,
                        strategy,
                        source_revision,
                        force,
                        inherited_checkpoint_iteration=checkpoint_iteration,
                    )
                except ContinuationCheckpointUnavailable as error:
                    print(
                        f"second-level {strategy} iteration-"
                        f"{checkpoint_iteration} unavailable: {error}",
                        flush=True,
                    )
                    continue
                rescue_round.append(
                    json.loads(path.read_text(encoding="utf-8"))
                )
            candidates.extend(rescue_round)
            if len(rescue_round) != 2 or not all(is_algorithmic_stall(row) for row in rescue_round):
                break
    selected = select_tournament_winner(candidates, STRATEGIES)
    winner = dict(selected)
    winner["winning_strategy"] = selected["strategy"]
    winner["winning_inherited_checkpoint_iteration"] = int(
        selected.get("inherited_checkpoint_iteration", 10)
    )
    winner["second_level_rescue_triggered"] = second_level_triggered
    winner["attempted_second_level_checkpoint_iterations"] = (
        attempted_second_level_iterations
    )
    winner["candidate_summaries"] = [
        {
            "strategy": row["strategy"],
            "inherited_checkpoint_iteration": int(
                row.get("inherited_checkpoint_iteration", 10)
            ),
            "inherited_checkpoint_actual_iteration": row.get(
                "inherited_checkpoint_actual_iteration"
            ),
            "free_energy": row["free_energy"],
            "circuit_optimization_gap": row["circuit_optimization_gap"],
            "rank_truncation_gap": row["rank_truncation_gap"],
            "num_adapt_gates": row["num_adapt_gates"],
            "stopping_reason": row["stopping_reason"],
        }
        for row in candidates
    ]
    atomic_json(destination, winner)
    print(
        f"winner m={item['rank']} beta={item['beta']:g}: "
        f"{winner['winning_strategy']} "
        "inherited_iter="
        f"{winner['winning_inherited_checkpoint_iteration']} "
        f"dF_m={winner['circuit_optimization_gap']:.6e}",
        flush=True,
    )
    return destination


def load_winners(output_dir: Path) -> tuple[list[dict], list[dict]]:
    complete, missing = [], []
    for beta_index in range(len(BETAS)):
        for rank_index in range(len(RANKS)):
            item = task(beta_index, rank_index)
            path = winner_path(output_dir, item)
            if path.exists():
                complete.append(json.loads(path.read_text(encoding="utf-8")))
            else:
                missing.append({"beta_J": item["beta"], "rank": item["rank"]})
    return complete, missing


def aggregate(output_dir: Path) -> tuple[Path, ...]:
    winners, missing = load_winners(output_dir)
    if missing:
        raise RuntimeError(f"Cannot aggregate; missing {len(missing)} cells.")
    eigenvalues, hamiltonian, basis = exact_spectrum()
    exact_betas = np.unique(
        np.concatenate((np.geomspace(min(BETAS), max(BETAS), 601), BETAS))
    )
    full = [exact_row(eigenvalues, beta, None) for beta in exact_betas]
    truncated = {
        rank: [exact_row(eigenvalues, beta, rank) for beta in exact_betas]
        for rank in RANKS
    }
    boundary = {
        f"{beta:.8g}": exact_boundary_probability(hamiltonian, basis, beta)
        for beta in BETAS
    }

    apply_paper_style()
    figure, axes = plt.subplots(2, 2, figsize=(12.8, 9.6), sharex=True)
    for panel_index, ((field, ylabel), axis) in enumerate(zip(PANELS, axes.ravel())):
        axis.plot(exact_betas, [row[field] for row in full], color="black", linewidth=2.6)
        for rank in RANKS:
            axis.plot(
                exact_betas,
                [row[field] for row in truncated[rank]],
                color=COLORS[rank],
                linestyle="--",
                linewidth=2.0,
            )
            for row in (entry for entry in winners if int(entry["rank"]) == rank):
                strategy = row["winning_strategy"]
                axis.scatter(
                    [row["beta_J"]],
                    [row[field]],
                    marker=MARKERS[strategy],
                    s=105 if strategy == "fresh_start" else 62,
                    color=COLORS[rank],
                    edgecolor="white",
                    linewidth=0.8,
                    zorder=4,
                )
        axis.set_xscale("log")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.22)
        axis.text(
            0.025,
            0.95,
            f"({chr(ord('a') + panel_index)})",
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=14,
            fontweight="bold",
        )
    axes[1, 0].set_xlabel(r"Inverse temperature $\beta J$")
    axes[1, 1].set_xlabel(r"Inverse temperature $\beta J$")
    axes[1, 1].set_ylim(-0.02, 1.02)
    model_title = (
        "Quadratic BKC"
        if np.isclose(KERR_INTERACTION, 0.0)
        else "BKC with on-site interaction"
    )
    figure.suptitle(
        rf"{model_title} rank convergence: $N_S={NUM_SITES}$, $D={CUTOFF}$, "
        rf"$\mu/J={CHEMICAL_POTENTIAL:g}$, $\Delta/J={PAIRING:g}$, "
        rf"$U/J={KERR_INTERACTION:g}$, PBC"
        "\nThree-strategy adaptive-continuation tournament",
        y=0.985,
    )
    handles = [
        Line2D(
            [0],
            [0],
            color="black",
            linewidth=2.6,
            label=f"exact even sector, d={len(eigenvalues)}",
        )
    ] + [
        Line2D(
            [0], [0], color=COLORS[rank], linestyle="--", linewidth=2.0,
            label=rf"exact rank $m={rank}$"
        )
        for rank in RANKS
    ] + [
        Line2D(
            [0], [0], marker=MARKERS[strategy], linestyle="none",
            markerfacecolor="#444444", markeredgecolor="white",
            markersize=11 if strategy == "fresh_start" else 8,
            label=STRATEGY_LABELS[strategy],
        )
        for strategy in STRATEGIES
    ]
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.92), ncol=4, frameon=False)
    figure.tight_layout(rect=(0.03, 0.03, 0.99, 0.82))
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = (
        "bkc_quadratic_adaptive_tournament"
        if np.isclose(KERR_INTERACTION, 0.0)
        else "bkc_kerr_adaptive_tournament"
    )
    figure_png_path = output_dir / f"{prefix}.png"
    figure_pdf_path = output_dir / f"{prefix}.pdf"
    figure.savefig(figure_png_path, dpi=300, bbox_inches="tight")
    figure.savefig(figure_pdf_path, bbox_inches="tight")
    plt.close(figure)

    csv_path = output_dir / f"{prefix}_summary.csv"
    fields = [
        "beta_J", "rank", "winning_strategy", "free_energy",
        "exact_rank_m_free_energy", "exact_full_free_energy",
        "circuit_optimization_gap", "rank_truncation_gap",
        "total_finite_space_gap", "num_adapt_gates", "stopping_reason",
        "exact_boundary_probability", "tepid_boundary_probability",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in sorted(winners, key=lambda entry: (entry["beta_J"], entry["rank"])):
            writer.writerow(
                {
                    "beta_J": row["beta_J"],
                    "rank": row["rank"],
                    "winning_strategy": row["winning_strategy"],
                    "free_energy": row["free_energy"],
                    "exact_rank_m_free_energy": row["exact_rank_m_free_energy"],
                    "exact_full_free_energy": row["exact_free_energy"],
                    "circuit_optimization_gap": row["circuit_optimization_gap"],
                    "rank_truncation_gap": row["rank_truncation_gap"],
                    "total_finite_space_gap": row["free_energy"] - row["exact_free_energy"],
                    "num_adapt_gates": row["num_adapt_gates"],
                    "stopping_reason": row["stopping_reason"],
                    "exact_boundary_probability": boundary[f"{float(row['beta_J']):.8g}"],
                    "tepid_boundary_probability": row["tepid_boundary_probability"],
                }
            )
    metadata_path = output_dir / f"{prefix}_metadata.json"
    atomic_json(
        metadata_path,
        {
            "schema_version": SCHEMA_VERSION,
            "protocol": PROTOCOL,
            "num_sites": NUM_SITES,
            "cutoff": CUTOFF,
            "sector_dimension": len(basis),
            "parity_sector": PARITY_SECTOR,
            "periodic": PERIODIC,
            "J": HOPPING,
            "pairing": PAIRING,
            "chemical_potential": CHEMICAL_POTENTIAL,
            "kerr_interaction": KERR_INTERACTION,
            "reference_selection": BKC_REFERENCE_SELECTION,
            "ranks": list(RANKS),
            "betas": list(BETAS),
            "exact_boundary_probability": boundary,
        },
    )
    accuracy_rows = [
        row
        for row in winners
        if np.isclose(float(row["beta_J"]), float(max(BETAS)))
    ]
    accuracy_pdf_path, accuracy_csv_path = write_state_accuracy_plot(
        accuracy_rows,
        output_dir,
        prefix=(
            "bkc_quadratic_state_accuracy"
            if np.isclose(KERR_INTERACTION, 0.0)
            else "bkc_kerr_state_accuracy"
        ),
        title="",
        colors=COLORS,
        full_rank_label=f"full rank ($d={len(eigenvalues)}$)",
    )
    return (
        figure_pdf_path,
        figure_png_path,
        csv_path,
        metadata_path,
        accuracy_pdf_path,
        accuracy_csv_path,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    candidate = subparsers.add_parser("run-candidate")
    candidate.add_argument("--output-dir", required=True)
    candidate.add_argument("--beta-index", type=int, choices=range(len(BETAS)), required=True)
    candidate.add_argument("--rank-index", type=int, choices=range(len(RANKS)), required=True)
    candidate.add_argument("--strategy", choices=STRATEGIES, required=True)
    candidate.add_argument("--source-revision", required=True)
    candidate.add_argument(
        "--inherited-checkpoint-iteration",
        type=int,
        choices=(ADAPT_CHECKPOINT_ITERATION, *SECOND_LEVEL_CHECKPOINT_ITERATIONS),
        default=ADAPT_CHECKPOINT_ITERATION,
    )
    candidate.add_argument("--force", action="store_true")
    finalize = subparsers.add_parser("finalize-cell")
    finalize.add_argument("--output-dir", required=True)
    finalize.add_argument("--beta-index", type=int, choices=range(len(BETAS)), required=True)
    finalize.add_argument("--rank-index", type=int, choices=range(len(RANKS)), required=True)
    finalize.add_argument("--source-revision", required=True)
    finalize.add_argument("--force", action="store_true")
    aggregate_parser = subparsers.add_parser("aggregate")
    aggregate_parser.add_argument("--output-dir", required=True)
    status = subparsers.add_parser("status")
    status.add_argument("--output-dir", required=True)
    return parser.parse_args()


def configure_runtime_temperature_grid() -> tuple[float, ...]:
    """Build the production beta grid from the exact parity-sector spectrum."""
    global BETAS
    if TEMPERATURE_GRID_SOURCE != (
        "runtime_exact_full_rank_ground_state_population"
    ):
        return tuple(float(beta) for beta in BETAS)
    eigenvalues, _, _ = exact_spectrum()
    BETAS = full_ground_state_population_grid(
        eigenvalues,
        lower_population=float(GROUND_STATE_POPULATION_WINDOW[0]),
        upper_population=float(GROUND_STATE_POPULATION_WINDOW[1]),
        count=TEMPERATURE_GRID_COUNT,
        energy_scale=HOPPING,
    )
    return BETAS


def main() -> None:
    configure_runtime_temperature_grid()
    cli = parse_args()
    output_dir = Path(cli.output_dir).expanduser().resolve()
    if cli.command == "run-candidate":
        run_candidate(
            output_dir, cli.beta_index, cli.rank_index, cli.strategy,
            cli.source_revision, cli.force,
            inherited_checkpoint_iteration=cli.inherited_checkpoint_iteration,
        )
    elif cli.command == "finalize-cell":
        finalize_cell(
            output_dir,
            cli.beta_index,
            cli.rank_index,
            cli.force,
            cli.source_revision,
        )
    elif cli.command == "aggregate":
        for path in aggregate(output_dir):
            print(path, flush=True)
    else:
        complete, missing = load_winners(output_dir)
        print(
            json.dumps(
                {
                    "schema_version": SCHEMA_VERSION,
                    "protocol": PROTOCOL,
                    "complete": len(complete),
                    "expected": len(BETAS) * len(RANKS),
                    "missing": missing,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
