#!/usr/bin/env python3
"""Three-strategy adaptive-continuation tournament for BH Figure 8.

Each grid point compares every available strategy: a fresh start, adaptive
temperature continuation from the preceding beta at fixed rank, and adaptive
rank continuation from the closest lower rank at fixed beta.  Continuations
inherit the winning parent's complete state at ADAPT iteration 10, or its last
available state if that run stalled earlier.  Every candidate may grow to a
their own accuracy or confirmed-plateau stop, without a fixed physical-gate
or additional-iteration ceiling and without a shared first-success gate cap.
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
from typing import Iterable

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "cv_tepid_matplotlib_cache"),
)

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT / "core", ROOT / "models"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import bh_rank_convergence_figure8 as base_grid_module
from bh_rank_convergence_figure8 import (
    BETAS,
    COLORS,
    HOPPING,
    INITIALIZATION_LABELS,
    LAMBDA_BH,
    NUM_BOSONS,
    NUM_SITES,
    PANELS,
    RANKS,
    SECTOR_DIMENSION,
    atomic_json,
    exact_spectral_row,
    optimizer_namespace as base_optimizer_namespace,
    task_table,
)
from run_bh_high_temperature import apply_paper_style
from run_tepid_bh_plots import (
    add_bh_diagnostics,
    build_sector,
    run_optimizer,
    select_sector_seeds,
)
from tepid_ho_ansatz import weight_parameters_from_mu
from tepid_continuation import (
    DEFAULT_CONTINUATION_CHECKPOINT_ITERATION,
    DEFAULT_CONTINUATION_SEED_PROCEDURE,
    optimizer_initial_state,
    procedure_b_extension_required,
    reported_state_from_result,
    select_continuation_checkpoint,
)
from tepid_checkpoint import run_checkpointed_optimizer
from tepid_sector import matrix_to_dense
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


SCHEMA_VERSION = "cv-tepid.bh-adaptive-tournament-figure8.v25-unbounded-independent"
PROTOCOL = (
    "three_strategy_adaptive_continuation_tournament_pbc_"
    "persistent_plateau_second_level_rescue_procedure_b_"
    "sequential_candidates_parallel_restarts_equal_gate_bh_rescue_k_then_bs_"
    "unbounded_independent_strategies_v1_"
    "top5_only_rewound_block_window10_full10_universal_bfgs500_fixed1em10_gtol_no_near_target_full_v1_"
    "post_comparison_rescue_rearm_backoff_two_five_pool_operation_windows_one_percent_best_equal_pool_operation_rate_v5_bfgs1em10_parent_plateau_guard_v1_"
    "raw_fresh_initialization_only"
)
INITIALIZATION = "diagonal_boltzmann"


def canonical_bh_initial_circuit(value: str | None) -> str:
    """Require a raw BH fresh start; plateau rescue remains separate."""
    mode = "none" if value is None else value.strip().lower()
    if mode != "none":
        raise ValueError("TEPID_BH_INITIAL_CIRCUIT must be none (raw initialization only).")
    return mode


BH_INITIAL_CIRCUIT = canonical_bh_initial_circuit(
    os.environ.get("TEPID_BH_INITIAL_CIRCUIT")
)


def canonical_strategy_profile(value: str | None) -> str:
    profile = "three_strategy" if value is None else value.strip().lower()
    if profile not in {"three_strategy", "fresh_only"}:
        raise ValueError("TEPID_BH_STRATEGY_PROFILE must be three_strategy or fresh_only.")
    return profile


STRATEGY_PROFILE = canonical_strategy_profile(os.environ.get("TEPID_BH_STRATEGY_PROFILE"))
CONTINUATION_SEED_PROCEDURE = (
    "disabled_fresh_only" if STRATEGY_PROFILE == "fresh_only"
    else DEFAULT_CONTINUATION_SEED_PROCEDURE
)


def strategy_protocol_identifiers(schema: str, protocol: str) -> tuple[str, str]:
    if STRATEGY_PROFILE == "fresh_only":
        schema += ".fresh-only.v1"
        protocol = protocol.replace("three_strategy", "fresh_only")
        protocol = protocol.replace("persistent_plateau_second_level_rescue_", "")
        protocol = protocol.replace("procedure_b", "no_continuation_seed_extension")
    return schema, protocol


SCHEMA_VERSION, PROTOCOL = strategy_protocol_identifiers(SCHEMA_VERSION, PROTOCOL)
ADAPT_CHECKPOINT_ITERATION = DEFAULT_CONTINUATION_CHECKPOINT_ITERATION
MAX_ADAPT_GATES = None
MAX_ADDITIONAL_ITERATIONS = None


def canonical_gate_selection(value: str | None) -> str:
    policy = "top_k_only" if value is None else value.strip().lower()
    if policy not in {"top_k_only", "gradient_only"}:
        raise ValueError("TEPID_BH_GATE_SELECTION must be top_k_only or gradient_only.")
    return policy


ADAPT_SCREENING_POLICY = canonical_gate_selection(os.environ.get("TEPID_BH_GATE_SELECTION"))
ADAPT_TOP_K = 1 if ADAPT_SCREENING_POLICY == "gradient_only" else 5
if ADAPT_SCREENING_POLICY == "gradient_only":
    SCHEMA_VERSION += ".gradient-only.v1"
    PROTOCOL = PROTOCOL.replace("top5_only", "gradient_only_no_local_trials")
RANK_ERROR_STOP_RATIO = 0.01
RANK_ERROR_STOP_FLOOR = 1e-10
PROGRESS_RESCUE = True
PROGRESS_RESCUE_WINDOW = 5
PROGRESS_RESCUE_MIN_FRACTION = 0.01
PROGRESS_RESCUE_COOLDOWN = 10
PROGRESS_RESCUE_STALL_PATIENCE = 3
PROGRESS_RESCUE_TARGET_RATIO = RANK_ERROR_STOP_RATIO
EQUAL_GATE_COUNT_RESCUE = True
SECOND_LEVEL_CHECKPOINT_ITERATIONS = (
    () if STRATEGY_PROFILE == "fresh_only" else DEFAULT_SECOND_LEVEL_CHECKPOINT_ITERATIONS
)
BETA0 = None
EPSILON_OMIT = None
TEMPERATURE_GRID_SOURCE = "runtime_exact_full_rank_ground_state_population"
GROUND_STATE_POPULATION_WINDOW = (0.05, 0.90)
STRATEGIES = ("fresh_start",) if STRATEGY_PROFILE == "fresh_only" else (
    "fresh_start",
    "adaptive_temperature_continuation",
    "adaptive_rank_continuation",
)
MARKERS = {
    "fresh_start": "*",
    "adaptive_temperature_continuation": "o",
    "adaptive_rank_continuation": "^",
}
STRATEGY_LABELS = {
    "fresh_start": "TEPID fresh start",
    "adaptive_temperature_continuation": (
        r"TEPID adaptive $\beta$ continuation"
    ),
    "adaptive_rank_continuation": "TEPID adaptive rank continuation",
}


def optimizer_namespace(
    task: dict,
    adapt_top_k: int,
    initialization: str = INITIALIZATION,
):
    """Return the dedicated three-site PBC configuration."""
    args = base_optimizer_namespace(task, adapt_top_k, initialization)
    args.candidate_selection_policy = ADAPT_SCREENING_POLICY
    args.bh_strategy_profile = STRATEGY_PROFILE
    args.max_adapt_gates = MAX_ADAPT_GATES
    args.adapt_iters = MAX_ADDITIONAL_ITERATIONS
    args.bh_periodic = True
    args.periodic_pool = True
    args.progress_rescue = PROGRESS_RESCUE
    args.progress_rescue_window = PROGRESS_RESCUE_WINDOW
    args.progress_rescue_min_fraction = PROGRESS_RESCUE_MIN_FRACTION
    args.progress_rescue_cooldown = PROGRESS_RESCUE_COOLDOWN
    args.progress_rescue_stall_patience = PROGRESS_RESCUE_STALL_PATIENCE
    args.progress_rescue_target_ratio = PROGRESS_RESCUE_TARGET_RATIO
    args.equal_gate_count_rescue = EQUAL_GATE_COUNT_RESCUE
    args.insertion_escape = False
    args.bh_initial_circuit = BH_INITIAL_CIRCUIT
    args.routine_gate_window = 10
    args.full_reopt_gate_interval = 10
    args.adaptive_routine_gtol = True
    args.cache_routine_prefix = True
    args.near_rank_target_factor = 0.0
    return args


def grid_task(beta_index: int, rank_index: int) -> dict:
    beta = float(BETAS[int(beta_index)])
    rank = int(RANKS[int(rank_index)])
    return next(
        task
        for task in task_table()
        if float(task["beta"]) == beta and int(task["rank"]) == rank
    )


def applicable_strategies(beta_index: int, rank_index: int) -> tuple[str, ...]:
    strategies = ["fresh_start"]
    if STRATEGY_PROFILE == "fresh_only":
        return tuple(strategies)
    if int(beta_index) > 0:
        strategies.append("adaptive_temperature_continuation")
    if int(rank_index) > 0:
        strategies.append("adaptive_rank_continuation")
    return tuple(strategies)


def beta_token(beta: float) -> str:
    return f"{float(beta):.2f}".replace(".", "p")


def cell_directory(output_dir: Path, task: dict) -> Path:
    return Path(output_dir) / "cells" / (
        f"m{int(task['rank'])}_beta{beta_token(float(task['beta']))}"
    )


def candidate_stem(strategy: str, inherited_checkpoint_iteration: int = 10) -> str:
    iteration = int(inherited_checkpoint_iteration)
    if strategy == "fresh_start" or iteration == ADAPT_CHECKPOINT_ITERATION:
        return strategy
    return f"{strategy}_iter{iteration}"


def candidate_path(
    output_dir: Path,
    task: dict,
    strategy: str,
    inherited_checkpoint_iteration: int = ADAPT_CHECKPOINT_ITERATION,
) -> Path:
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy {strategy!r}.")
    return cell_directory(output_dir, task) / (
        f"{candidate_stem(strategy, inherited_checkpoint_iteration)}.json"
    )


def auxiliary_checkpoint_path(
    output_dir: Path, task: dict, checkpoint_iteration: int
) -> Path:
    return cell_directory(output_dir, task) / (
        f"continuation_checkpoint_iter{int(checkpoint_iteration)}.json"
    )


def winner_path(output_dir: Path, task: dict) -> Path:
    return cell_directory(output_dir, task) / "winner.json"


def diagonal_boltzmann_probabilities(task: dict) -> np.ndarray:
    """Return diagonal-Boltzmann probabilities at the target rank."""
    args = optimizer_namespace(task, ADAPT_TOP_K, INITIALIZATION)
    hamiltonian, sector_basis = build_sector(args, LAMBDA_BH)
    seeds = select_sector_seeds(
        hamiltonian,
        sector_basis,
        args.seed_strategy,
        beta=float(task["beta"]),
        rank=int(task["rank"]),
    )[: int(task["rank"])]
    positions = {state: index for index, state in enumerate(sector_basis)}
    indices = np.asarray([positions[state] for state in seeds], dtype=int)
    dense = np.asarray(matrix_to_dense(hamiltonian), dtype=np.complex128)
    energies = np.real(np.diag(dense)[indices])
    shifted = -float(task["beta"]) * (energies - energies.min())
    probabilities = np.exp(shifted)
    return probabilities / probabilities.sum()


def extend_rank_probabilities(
    parent_mu: Iterable[float],
    diagonal_boltzmann_mu: Iterable[float],
) -> np.ndarray:
    """Preserve old ratios and use diagonal-Boltzmann new components."""
    old = np.asarray(tuple(parent_mu), dtype=float)
    target = np.asarray(tuple(diagonal_boltzmann_mu), dtype=float)
    if old.ndim != 1 or target.ndim != 1 or old.size == 0:
        raise ValueError("Probability vectors must be nonempty and one-dimensional.")
    if target.size <= old.size:
        raise ValueError(
            "The target diagonal-Boltzmann vector must have larger rank."
        )
    if np.any(old < 0.0) or np.any(target < 0.0):
        raise ValueError("Probabilities must be nonnegative.")
    if not np.all(np.isfinite(old)) or not np.all(np.isfinite(target)):
        raise ValueError("Probabilities must be finite.")
    old_total = float(old.sum())
    target_total = float(target.sum())
    if old_total <= 0.0 or target_total <= 0.0:
        raise ValueError("Probability vectors must have positive mass.")
    old = old / old_total
    target = target / target_total
    retained_mass = float(target[: old.size].sum())
    extended = np.concatenate([retained_mass * old, target[old.size :]])
    return extended / extended.sum()


def json_snapshot(snapshot: dict) -> dict:
    return {
        "adapt_iteration": int(snapshot["adapt_iteration"]),
        "num_gates": int(snapshot["num_gates"]),
        "energy": float(snapshot["energy"]),
        "entropy": float(snapshot["entropy"]),
        "free_energy": float(snapshot["free_energy"]),
        "largest_candidate_gradient": snapshot["largest_candidate_gradient"],
        "largest_gradient_gate": snapshot["largest_gradient_gate"],
        "weight_params": np.asarray(snapshot["weight_params"], dtype=float).tolist(),
        "theta_params": np.asarray(snapshot["theta_params"], dtype=float).tolist(),
        "selected_gates": [gate.as_tuple() for gate in snapshot["selected_gates"]],
    }


def continuation_checkpoint(history: Iterable[dict]) -> dict:
    rows = [json_snapshot(snapshot) for snapshot in history]
    if not rows:
        raise ValueError("The optimizer did not record an ADAPT trajectory.")
    eligible = [
        row
        for row in rows
        if int(row["adapt_iteration"]) <= ADAPT_CHECKPOINT_ITERATION
    ]
    if not eligible:
        raise ValueError("No state exists at or before the continuation iteration.")
    selected = max(
        eligible,
        key=lambda row: (int(row["adapt_iteration"]), int(row["num_gates"])),
    )
    selected = dict(selected)
    selected["requested_adapt_iteration"] = ADAPT_CHECKPOINT_ITERATION
    selected["used_last_available_state"] = (
        int(selected["adapt_iteration"]) < ADAPT_CHECKPOINT_ITERATION
    )
    return selected


def choose_winner(candidates: Iterable[dict]) -> dict:
    return select_tournament_winner(candidates, STRATEGIES)


def current_protocol_payload(row: dict) -> bool:
    """Return whether a checkpoint uses the current scientific protocol."""
    return (
        row.get("schema_version") == SCHEMA_VERSION
        and row.get("strategy_profile", "three_strategy") == STRATEGY_PROFILE
        and row.get("protocol") == PROTOCOL
        and row.get("bfgs_gradient_tolerance_policy") == "fixed_1e-10"
        and "max_adapt_gates" in row
        and row["max_adapt_gates"] == MAX_ADAPT_GATES
        and "max_additional_adapt_iterations" in row
        and row["max_additional_adapt_iterations"] == MAX_ADDITIONAL_ITERATIONS
        and float(row.get("rank_error_stop_ratio", np.nan))
        == RANK_ERROR_STOP_RATIO
        and float(row.get("rank_error_stop_floor", np.nan))
        == RANK_ERROR_STOP_FLOOR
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
        and bool(row.get("equal_gate_count_rescue", False))
        is EQUAL_GATE_COUNT_RESCUE
        and row.get("adapt_screening_policy") == ADAPT_SCREENING_POLICY
        and row.get("candidate_selection_policy", "top_k_only") == ADAPT_SCREENING_POLICY
        and bool(row.get("insertion_escape", True)) is False
        and row.get("bh_initial_circuit", "none") == BH_INITIAL_CIRCUIT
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
        and row.get("continuation_seed_procedure")
        == CONTINUATION_SEED_PROCEDURE
        and int(row.get("lookahead_workers", -1))
        == int(os.environ.get("TEPID_LOOKAHEAD_WORKERS", "4"))
        and int(
            row.get(
                "candidate_restart_workers",
                row.get("lookahead_workers", -1),
            )
        )
        == int(
            os.environ.get(
                "TEPID_CANDIDATE_RESTART_WORKERS",
                os.environ.get("TEPID_LOOKAHEAD_WORKERS", "4"),
            )
        )
        and bool(row.get("periodic", False))
    )


def _parent_for_strategy(
    output_dir: Path,
    beta_index: int,
    rank_index: int,
    strategy: str,
) -> dict | None:
    if strategy == "fresh_start":
        return None
    parent_task = parent_task_for_strategy(beta_index, rank_index, strategy)
    path = winner_path(output_dir, parent_task)
    if not path.exists():
        raise FileNotFoundError(f"Missing continuation parent winner: {path}")
    parent = json.loads(path.read_text(encoding="utf-8"))
    if not current_protocol_payload(parent):
        raise ValueError(f"Continuation parent uses a stale protocol: {path}")
    return parent


def parent_task_for_strategy(
    beta_index: int,
    rank_index: int,
    strategy: str,
) -> dict:
    if strategy == "adaptive_temperature_continuation":
        return grid_task(beta_index - 1, rank_index)
    elif strategy == "adaptive_rank_continuation":
        return grid_task(beta_index, rank_index - 1)
    else:
        raise ValueError(f"Unknown strategy {strategy!r}.")


def continuation_initial_result(
    task: dict,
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
        extended_mu = extend_rank_probabilities(
            checkpoint["mu"], diagonal_boltzmann_probabilities(task)
        )
        weight_params = np.asarray(
            weight_parameters_from_mu(extended_mu, "joint_spherical"),
            dtype=float,
        ).tolist()
    else:
        raise ValueError("Only continuation strategies have a parent state.")
    return {
        "selected_gates": checkpoint["selected_gates"],
        "theta_params": checkpoint["theta_params"],
        "weight_params": weight_params,
        "adapt_steps_completed": ADAPT_CHECKPOINT_ITERATION,
    }


def run_optimizer_phase(*, output_dir, task, strategy, source_revision, phase,
                        args, initial_result):
    """Opt-in durable execution; old immutable runs keep their original path."""
    kwargs = dict(beta=float(task["beta"]), m=int(task["rank"]), lambda_bh=LAMBDA_BH)
    if os.environ.get("TEPID_BH_CHECKPOINTS", "0") != "1":
        return run_optimizer(args, initial_result=initial_result, **kwargs)
    path = cell_directory(output_dir, task) / f"{strategy}.{phase}.restart.json"
    return run_checkpointed_optimizer(
        args, path=path,
        identity=dict(source_revision=source_revision, protocol=PROTOCOL,
                      task=task, strategy=strategy, phase=phase),
        runner=run_optimizer, initial_result=initial_result, **kwargs,
    )


def ensure_parent_checkpoint(
    output_dir: Path,
    parent_task: dict,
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
    destination = auxiliary_checkpoint_path(output_dir, parent_task, requested)
    if destination.exists():
        payload = json.loads(destination.read_text(encoding="utf-8"))
        if (
            payload.get("schema_version") == SCHEMA_VERSION
            and payload.get("protocol") == PROTOCOL
            and int(payload.get("requested_adapt_iteration", -1)) == requested
        ):
            cached = require_parent_checkpoint(
                payload["checkpoint"], requested,
                reason=payload.get("extension_stopping_reason"),
            )
            if int(cached["adapt_iteration"]) <= int(
                payload.get("starting_adapt_iteration", -1)
            ):
                raise ContinuationCheckpointUnavailable(
                    "The cached parent continuation-only extension made no "
                    "progress while constructing iteration "
                    f"{requested}."
                )
            return cached

    previous_requested = checkpoint_predecessor(
        requested, SECOND_LEVEL_CHECKPOINT_ITERATIONS
    )
    previous = ensure_parent_checkpoint(
        output_dir,
        parent_task,
        parent,
        previous_requested,
        source_revision,
    )
    previous_actual = int(previous["adapt_iteration"])
    if previous_actual >= requested:
        return dict(previous)
    extension_args = optimizer_namespace(parent_task, ADAPT_TOP_K, INITIALIZATION)
    extension_args.adapt_iters = requested - previous_actual
    extension_args.max_adapt_gates = MAX_ADAPT_GATES
    # Keep the rank reference for plateau diagnostics; defer only the accuracy
    # stop while constructing this finite, continuation-only milestone.
    extension_args.rank_error_stop_ratio = RANK_ERROR_STOP_RATIO
    extension_args.rank_error_stop_floor = RANK_ERROR_STOP_FLOOR
    extension_args.rank_error_stop_min_iterations = requested
    extension_args.progress_rescue = PROGRESS_RESCUE
    extension_args.preoptimize_initial_circuit = True
    optimizer, result = run_optimizer_phase(
        output_dir=output_dir, task=parent_task, strategy="parent_extension",
        source_revision=source_revision, phase=f"to_iter{requested}", args=extension_args,
        initial_result=optimizer_initial_state(previous),
    )
    checkpoint = select_continuation_checkpoint(
        [optimizer.adapt_history], requested
    )
    checkpoint["mu"] = np.asarray(
        optimizer.probabilities(
            np.asarray(checkpoint["weight_params"], dtype=float),
            np.asarray(checkpoint["theta_params"], dtype=float),
        ),
        dtype=float,
    ).tolist()
    payload = {
        "schema_version": SCHEMA_VERSION,
        "protocol": PROTOCOL,
        "source_revision": source_revision,
        "task": parent_task,
        "requested_adapt_iteration": requested,
        "starting_adapt_iteration": previous_actual,
        "checkpoint": checkpoint,
        "extension_stopping_reason": result.stopping_reason,
    }
    atomic_json(destination, payload)
    require_parent_checkpoint(checkpoint, requested, reason=result.stopping_reason)
    if int(checkpoint["adapt_iteration"]) <= previous_actual:
        raise ContinuationCheckpointUnavailable(
            "The parent continuation-only extension made no progress beyond "
            f"iteration {previous_actual} while constructing iteration {requested}."
        )
    return checkpoint


def run_candidate(
    *,
    output_dir: Path,
    beta_index: int,
    rank_index: int,
    strategy: str,
    source_revision: str,
    force: bool,
    inherited_checkpoint_iteration: int = ADAPT_CHECKPOINT_ITERATION,
) -> Path:
    task = grid_task(beta_index, rank_index)
    if strategy not in applicable_strategies(beta_index, rank_index):
        raise ValueError(
            f"{strategy} is unavailable at beta index {beta_index}, "
            f"rank index {rank_index}."
        )
    inherited_checkpoint_iteration = int(inherited_checkpoint_iteration)
    if strategy == "fresh_start" and (
        inherited_checkpoint_iteration != ADAPT_CHECKPOINT_ITERATION
    ):
        raise ValueError("Fresh starts do not use deeper inherited checkpoints.")
    destination = candidate_path(
        output_dir, task, strategy, inherited_checkpoint_iteration
    )
    if destination.exists() and not force:
        existing = json.loads(destination.read_text(encoding="utf-8"))
        if current_protocol_payload(existing):
            print(f"already complete: {destination}", flush=True)
            return destination
        print(f"recomputing stale candidate: {destination}", flush=True)

    inherited_checkpoint_actual_iteration = None
    parent = _parent_for_strategy(
        output_dir, beta_index, rank_index, strategy
    )
    if parent is None:
        initial_result = None
    else:
        parent_task = parent_task_for_strategy(
            beta_index, rank_index, strategy
        )
        inherited_checkpoint = ensure_parent_checkpoint(
            output_dir,
            parent_task,
            parent,
            inherited_checkpoint_iteration,
            source_revision,
        )
        inherited_checkpoint_actual_iteration = int(
            inherited_checkpoint["adapt_iteration"]
        )
        initial_result = continuation_initial_result(
            task, strategy, parent, inherited_checkpoint
        )
    args = optimizer_namespace(task, ADAPT_TOP_K, INITIALIZATION)
    args.adapt_iters = MAX_ADDITIONAL_ITERATIONS
    args.max_adapt_gates = MAX_ADAPT_GATES
    args.rank_error_stop_ratio = RANK_ERROR_STOP_RATIO
    args.rank_error_stop_floor = RANK_ERROR_STOP_FLOOR
    args.rank_error_stop_min_iterations = 0
    args.progress_rescue = PROGRESS_RESCUE
    coordination_path = shared_gate_target_path(
        cell_directory(output_dir, task),
        f"{source_revision}_{BH_INITIAL_CIRCUIT}",
    )
    args.shared_gate_cap_provider = None
    args.shared_gate_cap_publisher = None
    args.preoptimize_initial_circuit = (
        initial_result is not None or BH_INITIAL_CIRCUIT == "rescue_block"
    )
    args.reweight_continuation_at_target_beta = (
        initial_result is not None
        and strategy == "adaptive_temperature_continuation"
    )
    started = time.perf_counter()
    optimizer, result = run_optimizer_phase(
        output_dir=output_dir, task=task, strategy=strategy,
        source_revision=source_revision,
        phase=f"from_iter{inherited_checkpoint_iteration}.main", args=args,
        initial_result=initial_result,
    )
    row = add_bh_diagnostics(args, optimizer, result.to_dict())
    reported_state = reported_state_from_result(row)
    continuation_optimizer = None
    continuation_result = None
    histories = [optimizer.adapt_history]
    if STRATEGY_PROFILE != "fresh_only" and procedure_b_extension_required(row, ADAPT_CHECKPOINT_ITERATION):
        extension_args = optimizer_namespace(task, ADAPT_TOP_K, INITIALIZATION)
        extension_args.adapt_iters = (
            ADAPT_CHECKPOINT_ITERATION - int(row["adapt_steps_completed"])
        )
        extension_args.max_adapt_gates = MAX_ADAPT_GATES
        extension_args.rank_error_stop_ratio = None
        extension_args.rank_error_stop_floor = RANK_ERROR_STOP_FLOOR
        extension_args.rank_error_stop_min_iterations = 0
        extension_args.progress_rescue = False
        extension_args.preoptimize_initial_circuit = True
        continuation_optimizer, continuation_result = run_optimizer_phase(
            output_dir=output_dir, task=task, strategy=strategy,
            source_revision=source_revision,
            phase=f"from_iter{inherited_checkpoint_iteration}.procedure_b", args=extension_args,
            initial_result=optimizer_initial_state(reported_state),
        )
        histories.append(continuation_optimizer.adapt_history)
    checkpoint = None
    continuation_checkpoints = {}
    if STRATEGY_PROFILE != "fresh_only":
        checkpoint = select_continuation_checkpoint(histories, ADAPT_CHECKPOINT_ITERATION)
        probability_optimizer = continuation_optimizer or optimizer
        checkpoint["mu"] = np.asarray(
            probability_optimizer.probabilities(
                np.asarray(checkpoint["weight_params"], dtype=float),
                np.asarray(checkpoint["theta_params"], dtype=float),
            ), dtype=float,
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
                optimizer.probabilities(
                    np.asarray(deeper["weight_params"], dtype=float),
                    np.asarray(deeper["theta_params"], dtype=float),
                ), dtype=float,
            ).tolist()
            continuation_checkpoints[str(requested)] = deeper
    row.update(
        {
            "schema_version": SCHEMA_VERSION,
            "protocol": PROTOCOL,
            "strategy": strategy,
            "inherited_checkpoint_iteration": inherited_checkpoint_iteration,
            "inherited_checkpoint_actual_iteration": (
                inherited_checkpoint_actual_iteration
            ),
            "second_level_rescue_candidate": (
                inherited_checkpoint_iteration
                > ADAPT_CHECKPOINT_ITERATION
            ),
            "task": task,
            "beta_J": float(task["beta"]),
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
            "rank": int(task["rank"]),
            "source_revision": source_revision,
            "runtime_seconds": float(
                time.perf_counter() - started
                + sum(getattr(opt, "checkpoint_runtime_seconds", 0.0)
                      - getattr(opt, "checkpoint_current_invocation_seconds", 0.0)
                      for opt in (optimizer, continuation_optimizer) if opt is not None)
            ),
            "requested_initial_weight_strategy": INITIALIZATION,
            "periodic": True,
            "diagonal_boltzmann_for_new_probability_components": True,
            "target_beta_reweighting": True,
            "adapt_top_k": ADAPT_TOP_K,
            "candidate_maxiter": int(args.candidate_maxiter),
            "bfgs_maxiter": int(args.bfgs_maxiter),
            "bfgs_gradient_tolerance_policy": "fixed_1e-10",
            "adapt_screening_policy": ADAPT_SCREENING_POLICY,
            "insertion_escape": False,
            "routine_gate_window": optimizer.routine_gate_window,
            "full_reopt_gate_interval": optimizer.full_reopt_gate_interval,
            "adaptive_routine_gtol": optimizer.adaptive_routine_gtol,
            "cache_routine_prefix": optimizer.cache_routine_prefix,
            "near_rank_target_factor": optimizer.near_rank_target_factor,
            "lookahead_workers": int(args.lookahead_workers),
            "candidate_restart_workers": int(
                args.candidate_restart_workers
            ),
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
            "equal_gate_count_rescue": EQUAL_GATE_COUNT_RESCUE,
            "bh_initial_circuit": BH_INITIAL_CIRCUIT,
            "second_level_checkpoint_iterations": list(
                SECOND_LEVEL_CHECKPOINT_ITERATIONS
            ),
            "strategy_profile": STRATEGY_PROFILE,
            "continuation_seed_procedure": CONTINUATION_SEED_PROCEDURE,
            "reported_state": reported_state,
            "continuation_extension_performed": continuation_optimizer is not None,
            "continuation_extension_stopping_reason": (
                None
                if continuation_result is None
                else continuation_result.stopping_reason
            ),
            "continuation_extension_adapt_iteration": (
                None if checkpoint is None else int(checkpoint["adapt_iteration"])
            ),
            "continuation_extension_num_gates": (
                None if checkpoint is None else int(checkpoint["num_gates"])
            ),
            "continuation_checkpoint": checkpoint,
            "continuation_checkpoints": continuation_checkpoints,
            "parent_beta_J": None if parent is None else float(parent["beta_J"]),
            "parent_rank": None if parent is None else int(parent["rank"]),
            "parent_winning_strategy": (
                None if parent is None else parent["winning_strategy"]
            ),
            "gate_synchronized_tournament": False,
            "shared_gate_target": None,
            "architecture_growth_policy": "unbounded_independent_strategies_v1",
            "winner_selection_metric": WINNER_SELECTION_METRIC,
            "gate_count_convention": (
                "two-parameter beam splitter counts as one selected gate"
            ),
        }
    )
    atomic_json(destination, row)
    print(
        f"candidate m={task['rank']} beta={task['beta']:g} "
        f"strategy={strategy} F={float(row['free_energy']):.12e} "
        f"gates={int(row['num_adapt_gates'])} "
        f"checkpoint_iter={None if checkpoint is None else checkpoint['adapt_iteration']}",
        flush=True,
    )
    return destination


def finalize_cell(
    *,
    output_dir: Path,
    beta_index: int,
    rank_index: int,
    force: bool,
    source_revision: str = "unknown",
) -> Path:
    task = grid_task(beta_index, rank_index)
    destination = winner_path(output_dir, task)
    if destination.exists() and not force:
        existing = json.loads(destination.read_text(encoding="utf-8"))
        if current_protocol_payload(existing):
            print(f"already complete: {destination}", flush=True)
            return destination
        print(f"recomputing stale winner: {destination}", flush=True)
    candidates = []
    for strategy in applicable_strategies(beta_index, rank_index):
        path = candidate_path(output_dir, task, strategy)
        if not path.exists():
            raise FileNotFoundError(f"Missing tournament candidate: {path}")
        candidate = json.loads(path.read_text(encoding="utf-8"))
        if not current_protocol_payload(candidate):
            raise ValueError(f"Tournament candidate uses a stale protocol: {path}")
        candidates.append(candidate)
    initial_candidates = list(candidates)
    attempted_second_level_iterations: list[int] = []
    second_level_triggered = STRATEGY_PROFILE != "fresh_only" and initial_three_strategy_round_stalled(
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
                        output_dir=output_dir,
                        beta_index=beta_index,
                        rank_index=rank_index,
                        strategy=strategy,
                        source_revision=source_revision,
                        force=force,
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
    selected = choose_winner(candidates)
    winner = dict(selected)
    winner.update(
        {
            "schema_version": SCHEMA_VERSION,
            "protocol": PROTOCOL,
            "winning_strategy": selected["strategy"],
            "winning_inherited_checkpoint_iteration": int(
                selected.get("inherited_checkpoint_iteration", 10)
            ),
            "second_level_rescue_triggered": second_level_triggered,
            "attempted_second_level_checkpoint_iterations": (
                attempted_second_level_iterations
            ),
            "candidate_summaries": [
                {
                    "strategy": row["strategy"],
                    "inherited_checkpoint_iteration": int(
                        row.get("inherited_checkpoint_iteration", 10)
                    ),
                    "inherited_checkpoint_actual_iteration": row.get(
                        "inherited_checkpoint_actual_iteration"
                    ),
                    "free_energy": float(row["free_energy"]),
                    "circuit_optimization_gap": float(
                        row["circuit_optimization_gap"]
                    ),
                    "rank_truncation_gap": float(row["rank_truncation_gap"]),
                    "total_finite_space_gap": float(
                        row["free_energy"] - row["exact_free_energy"]
                    ),
                    "num_adapt_gates": int(row["num_adapt_gates"]),
                    "stopping_reason": row["stopping_reason"],
                }
                for row in candidates
            ],
        }
    )
    atomic_json(destination, winner)
    print(
        f"winner m={task['rank']} beta={task['beta']:g} "
        f"strategy={winner['winning_strategy']} "
        "inherited_iter="
        f"{winner['winning_inherited_checkpoint_iteration']} "
        f"dF_m={winner['circuit_optimization_gap']:.6e}",
        flush=True,
    )
    return destination


def load_winners(output_dir: Path) -> tuple[list[dict], list[dict]]:
    complete, missing = [], []
    for beta_index, _ in enumerate(BETAS):
        for rank_index, _ in enumerate(RANKS):
            task = grid_task(beta_index, rank_index)
            path = winner_path(output_dir, task)
            if path.exists():
                complete.append(json.loads(path.read_text(encoding="utf-8")))
            else:
                missing.append(
                    {"beta_J": float(task["beta"]), "rank": int(task["rank"])}
                )
    return complete, missing


def exact_curve_beta_grid(num_points: int = 601) -> np.ndarray:
    """Return a dense log grid that also contains every sampled TEPID beta."""
    if num_points < 2:
        raise ValueError("num_points must be at least 2")
    dense = np.geomspace(min(BETAS), max(BETAS), num_points)
    return np.unique(np.concatenate((dense, np.asarray(BETAS, dtype=float))))


def exact_rows() -> tuple[np.ndarray, list[dict], dict[int, list[dict]]]:
    task = grid_task(0, 0)
    args = optimizer_namespace(task, ADAPT_TOP_K, INITIALIZATION)
    hamiltonian, _ = build_sector(args, LAMBDA_BH)
    eigenvalues = np.linalg.eigvalsh(
        np.asarray(matrix_to_dense(hamiltonian), dtype=np.complex128)
    )
    exact_betas = exact_curve_beta_grid()
    full = [exact_spectral_row(eigenvalues, beta, None) for beta in exact_betas]
    truncated = {
        rank: [exact_spectral_row(eigenvalues, beta, rank) for beta in exact_betas]
        for rank in RANKS
    }
    return exact_betas, full, truncated


def aggregate(output_dir: Path) -> tuple[Path, ...]:
    winners, missing = load_winners(output_dir)
    if missing:
        raise RuntimeError(f"Cannot aggregate; missing {len(missing)} cells.")
    exact_betas, full, truncated = exact_rows()
    apply_paper_style()
    figure, axes = plt.subplots(2, 2, figsize=(12.8, 9.6), sharex=True)
    axes_flat = axes.ravel()
    for panel_index, ((field, ylabel), axis) in enumerate(zip(PANELS, axes_flat)):
        axis.plot(
            exact_betas,
            [row[field] for row in full],
            color="black",
            linewidth=2.6,
            zorder=2,
        )
        for rank in RANKS:
            axis.plot(
                exact_betas,
                [row[field] for row in truncated[rank]],
                linestyle="--",
                linewidth=2.0,
                color=COLORS[rank],
                zorder=1,
            )
            rank_rows = [row for row in winners if int(row["rank"]) == rank]
            for row in rank_rows:
                strategy = row["winning_strategy"]
                axis.scatter(
                    [float(row["beta_J"])],
                    [float(row[field])],
                    marker=MARKERS[strategy],
                    s=105 if strategy == "fresh_start" else 62,
                    color=COLORS[rank],
                    edgecolor="white",
                    linewidth=0.8,
                    zorder=4,
                )
        axis.set_xscale("log")
        axis.set_ylabel(ylabel)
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
        axis.grid(alpha=0.22)
    axes[1, 0].set_xlabel(r"Inverse temperature $\beta J$")
    axes[1, 1].set_xlabel(r"Inverse temperature $\beta J$")
    axes[1, 1].set_ylim(-0.02, 1.02)
    figure.suptitle(
        r"Three-site Bose--Hubbard rank convergence: "
        rf"$N_B=9$, $\Lambda_{{\rm BH}}={LAMBDA_BH:g}$, $J=1$, PBC"
        + ("\nIndependent fresh starts" if STRATEGY_PROFILE == "fresh_only" else
         "\nThree-strategy adaptive-continuation tournament")
        + " (diagonal-Boltzmann initialization)",
        y=0.985,
    )
    rank_handles = [
        Line2D([0], [0], color="black", linewidth=2.6, label="exact full rank, d=55")
    ] + [
        Line2D(
            [0], [0], color=COLORS[rank], linestyle="--", linewidth=2.0,
            label=rf"exact rank $m={rank}$"
        )
        for rank in RANKS
    ]
    strategy_handles = [
        Line2D(
            [0], [0], marker=MARKERS[strategy], linestyle="none",
            markerfacecolor="#444444", markeredgecolor="white",
            markersize=11 if strategy == "fresh_start" else 8,
            label=STRATEGY_LABELS[strategy],
        )
        for strategy in STRATEGIES
    ]
    figure.legend(
        handles=rank_handles + strategy_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.92),
        ncol=4,
        frameon=False,
    )
    figure.tight_layout(rect=(0.03, 0.03, 0.99, 0.82))
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_png_path = output_dir / "bh_adaptive_tournament_figure8.png"
    figure_pdf_path = output_dir / "bh_adaptive_tournament_figure8.pdf"
    figure.savefig(figure_png_path, dpi=300, bbox_inches="tight")
    figure.savefig(figure_pdf_path, bbox_inches="tight")
    plt.close(figure)

    csv_path = output_dir / "bh_adaptive_tournament_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        fields = [
            "beta_J", "rank", "winning_strategy", "free_energy",
            "exact_rank_m_free_energy", "exact_full_free_energy",
            "circuit_optimization_gap", "rank_truncation_gap",
            "total_finite_space_gap", "rank_error_stop_threshold",
            "num_adapt_gates",
            "stopping_reason", "checkpoint_iteration", "checkpoint_num_gates",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in sorted(winners, key=lambda item: (item["beta_J"], item["rank"])):
            checkpoint = row.get("continuation_checkpoint") or {}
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
                    "total_finite_space_gap": (
                        row["free_energy"] - row["exact_free_energy"]
                    ),
                    "rank_error_stop_threshold": row["rank_error_stop_threshold"],
                    "num_adapt_gates": row["num_adapt_gates"],
                    "stopping_reason": row["stopping_reason"],
                    "checkpoint_iteration": checkpoint.get("adapt_iteration"),
                    "checkpoint_num_gates": checkpoint.get("num_gates"),
                }
            )
    accuracy_rows = [
        row
        for row in winners
        if np.isclose(float(row["beta_J"]), float(max(BETAS)))
    ]
    accuracy_pdf_path, accuracy_csv_path = write_state_accuracy_plot(
        accuracy_rows,
        output_dir,
        prefix="bh_state_accuracy",
        title="",
        colors=COLORS,
        full_rank_label="full rank ($d=55$)",
    )
    return (
        figure_pdf_path,
        figure_png_path,
        csv_path,
        accuracy_pdf_path,
        accuracy_csv_path,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    candidate = subparsers.add_parser("run-candidate")
    candidate.add_argument("--output-dir", required=True)
    candidate.add_argument("--beta-index", type=int, required=True)
    candidate.add_argument("--rank-index", type=int, required=True)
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
    finalize.add_argument("--beta-index", type=int, required=True)
    finalize.add_argument("--rank-index", type=int, required=True)
    finalize.add_argument("--source-revision", required=True)
    finalize.add_argument("--force", action="store_true")
    aggregate_parser = subparsers.add_parser("aggregate")
    aggregate_parser.add_argument("--output-dir", required=True)
    status = subparsers.add_parser("status")
    status.add_argument("--output-dir", required=True)
    return parser.parse_args()


def configure_runtime_temperature_grid() -> tuple[float, ...]:
    """Build the production beta grid from the exact PBC full-sector spectrum."""
    global BETAS
    if TEMPERATURE_GRID_SOURCE != (
        "runtime_exact_full_rank_ground_state_population"
    ):
        return tuple(float(beta) for beta in BETAS)
    args = optimizer_namespace({"seed": base_grid_module.BASE_SEED}, ADAPT_TOP_K)
    hamiltonian, _ = build_sector(args, LAMBDA_BH)
    eigenvalues = np.linalg.eigvalsh(
        np.asarray(matrix_to_dense(hamiltonian), dtype=np.complex128)
    )
    BETAS = full_ground_state_population_grid(
        eigenvalues,
        lower_population=float(GROUND_STATE_POPULATION_WINDOW[0]),
        upper_population=float(GROUND_STATE_POPULATION_WINDOW[1]),
        count=len(BETAS),
        energy_scale=HOPPING,
    )
    base_grid_module.BETAS = BETAS
    return BETAS


def main() -> None:
    configure_runtime_temperature_grid()
    cli = parse_args()
    output_dir = Path(cli.output_dir).expanduser().resolve()
    if cli.command == "run-candidate":
        run_candidate(
            output_dir=output_dir,
            beta_index=cli.beta_index,
            rank_index=cli.rank_index,
            strategy=cli.strategy,
            source_revision=cli.source_revision,
            force=cli.force,
            inherited_checkpoint_iteration=cli.inherited_checkpoint_iteration,
        )
    elif cli.command == "finalize-cell":
        finalize_cell(
            output_dir=output_dir,
            beta_index=cli.beta_index,
            rank_index=cli.rank_index,
            force=cli.force,
            source_revision=cli.source_revision,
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
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
