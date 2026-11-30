#!/usr/bin/env python3
"""Complete Figure-8-style rank convergence for the three-site BH model.

The study compares the exact full Gibbs state, exact rank-truncated Gibbs
states, and independently optimized direct TEPID states.  It deliberately
contains no high-temperature expansion.  Each numerical point is an atomic,
restartable JSON file so NERSC workers can run independently.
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
from types import SimpleNamespace

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "cv_tepid_matplotlib_cache"),
)

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT / "scripts", ROOT / "experiments"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from run_bh_high_temperature import apply_paper_style
from run_tepid_bh_plots import add_bh_diagnostics, run_optimizer
from tepid_ho_optimization import canonical_initial_weight_strategy
from tepid_sector import bose_hubbard_sector_hamiltonian, matrix_to_dense


SCHEMA_VERSION = "cv-tepid.bh-rank-convergence-figure8.v5"
NUM_SITES = 3
NUM_BOSONS = 9
HOPPING = 1.0
LAMBDA_BH = -4.0
INTERACTION = LAMBDA_BH * HOPPING / NUM_BOSONS
SECTOR_DIMENSION = 55
RANKS = (5, 10, 20, 40)
BETAS = (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.80, 1.00, 1.50, 2.00, 3.00)
BASE_SEED = 93000
COLORS = {
    5: "#CC79A7",
    10: "#0072B2",
    20: "#E69F00",
    40: "#009E73",
}
PANELS = (
    ("free_energy", r"Free energy $F/J$"),
    ("energy", r"Energy $\langle H\rangle/J$"),
    ("entropy", r"Entropy $S$"),
    ("full_gibbs_fidelity", r"Gibbs-state fidelity $\mathcal{F}$"),
)
INITIALIZATION_LABELS = {
    "diagonal_boltzmann": "Diagonal-Boltzmann initialization",
    "equal_probability": "Equal-probability initialization",
}


def task_table() -> list[dict]:
    rows: list[dict] = []
    for rank_index, rank in enumerate(RANKS):
        for beta_index, beta in enumerate(BETAS):
            task_id = rank_index * len(BETAS) + beta_index
            rows.append(
                {
                    "task_id": task_id,
                    "rank": rank,
                    "beta": beta,
                    "seed": BASE_SEED + 100 * rank_index + beta_index,
                }
            )
    return rows


def task_for_id(task_id: int) -> dict:
    rows = task_table()
    if task_id < 0 or task_id >= len(rows):
        raise ValueError(f"task_id must lie in [0, {len(rows) - 1}].")
    return rows[task_id]


def beta_token(beta: float) -> str:
    return f"{float(beta):.2f}".replace(".", "p")


def point_path(output_dir: Path, task: dict, adapt_top_k: int) -> Path:
    return output_dir / "points" / (
        f"task_{task['task_id']:02d}_top{adapt_top_k}_m{task['rank']}_"
        f"beta{beta_token(task['beta'])}_seed{task['seed']}.json"
    )


def continuation_point_path(output_dir: Path, task: dict, adapt_top_k: int) -> Path:
    return output_dir / "continuation_points" / (
        f"task_{task['task_id']:02d}_top{adapt_top_k}_m{task['rank']}_"
        f"beta{beta_token(task['beta'])}_seed{task['seed']}.json"
    )


def adaptive_continuation_point_path(
    output_dir: Path, task: dict, adapt_top_k: int
) -> Path:
    return output_dir / "adaptive_continuation_points" / (
        f"task_{task['task_id']:02d}_top{adapt_top_k}_m{task['rank']}_"
        f"beta{beta_token(task['beta'])}_seed{task['seed']}.json"
    )


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def optimizer_namespace(
    task: dict,
    adapt_top_k: int,
    initialization: str = "diagonal_boltzmann",
) -> SimpleNamespace:
    initialization = canonical_initial_weight_strategy(initialization)
    if initialization not in INITIALIZATION_LABELS:
        raise ValueError(
            f"initialization must be one of {tuple(INITIALIZATION_LABELS)}."
        )
    return SimpleNamespace(
        num_sites=NUM_SITES,
        num_bosons=NUM_BOSONS,
        cutoff_N=NUM_BOSONS,
        seed_strategy="sector_order",
        J=HOPPING,
        lambda_bh=LAMBDA_BH,
        mu=0.0,
        bh_periodic=False,
        periodic_pool=False,
        hamiltonian_storage="dense",
        pool_strategy="canonical",
        adapt_iters=10,
        grad_thr=1e-8,
        adapt_top_k=int(adapt_top_k),
        lookahead_workers=int(
            os.environ.get("TEPID_LOOKAHEAD_WORKERS", "4")
        ),
        candidate_restart_workers=int(
            os.environ.get(
                "TEPID_CANDIDATE_RESTART_WORKERS",
                os.environ.get("TEPID_LOOKAHEAD_WORKERS", "4"),
            )
        ),
        candidate_maxiter=500,
        candidate_gtol=1e-6,
        candidate_improvement_thr=1e-10,
        candidate_restarts=4,
        candidate_init_amp=0.05,
        symmetry_trigger=1e-6,
        bfgs_maxiter=500,
        bfgs_gtol=1e-10,
        weight_mode="joint_spherical",
        initial_weight_strategy=initialization,
        insertion_escape=False,
        insertion_top_k=5,
        seed=int(task["seed"]),
        degeneracy_tol=1e-8,
        fidelity_eig_tol=1e-14,
        verbose_optimizer=False,
        exact_compare=True,
        operator_evolution="materialized",
    )


def run_point(
    task_id: int,
    output_dir: Path,
    source_revision: str,
    force: bool,
    adapt_top_k: int,
    initialization: str,
) -> Path:
    task = task_for_id(task_id)
    destination = point_path(output_dir, task, adapt_top_k)
    if destination.exists() and not force:
        print(f"already complete: {destination}", flush=True)
        return destination

    args = optimizer_namespace(task, adapt_top_k, initialization)
    started = time.perf_counter()
    optimizer, result = run_optimizer(
        args,
        beta=float(task["beta"]),
        m=int(task["rank"]),
        lambda_bh=LAMBDA_BH,
    )
    row = add_bh_diagnostics(args, optimizer, result.to_dict())
    row.update(
        {
            "schema_version": SCHEMA_VERSION,
            "task": task,
            "beta_J": float(task["beta"]),
            "rank": int(task["rank"]),
            "adapt_top_k": int(adapt_top_k),
            "runtime_seconds": float(time.perf_counter() - started),
            "source_revision": source_revision,
            "formulation": "direct_tepid_joint_spherical",
            "requested_initial_weight_strategy": initialization,
            "insertion_escape": False,
            "insertion_top_k": 5,
            "gate_count_convention": "two-parameter beam splitter counts as one native gate",
        }
    )
    atomic_json(destination, row)
    print(
        f"completed task={task_id} m={task['rank']} beta={task['beta']:g} "
        f"full_dF={row['free_energy'] - row['exact_free_energy']:.6e} "
        f"rank_dF={row['free_energy'] - row['exact_truncated_free_energy']:.6e} "
        f"runtime={row['runtime_seconds']:.1f}s",
        flush=True,
    )
    return destination


def run_continuation_rank(
    rank: int,
    output_dir: Path,
    source_revision: str,
    force: bool,
    adapt_top_k: int,
    initialization: str,
) -> list[Path]:
    """Warm-start one fixed fresh-start ansatz along increasing beta.

    The smallest-beta point is copied from the corresponding fresh-start
    calculation.  Subsequent points inherit its selected circuit through the
    preceding continuation result and jointly reoptimize all parameters.  No
    additional ADAPT gates are added, so this isolates temperature
    continuation from an increase in circuit resources.
    """
    if int(rank) not in RANKS:
        raise ValueError(f"rank must be one of {RANKS}, received {rank}.")

    rank_tasks = [task for task in task_table() if int(task["rank"]) == int(rank)]
    rank_tasks.sort(key=lambda task: float(task["beta"]))
    written: list[Path] = []
    previous: dict | None = None

    for beta_index, task in enumerate(rank_tasks):
        destination = continuation_point_path(output_dir, task, adapt_top_k)
        if destination.exists() and not force:
            previous = json.loads(destination.read_text(encoding="utf-8"))
            written.append(destination)
            print(f"already complete: {destination}", flush=True)
            continue

        if beta_index == 0:
            source = point_path(output_dir, task, adapt_top_k)
            if not source.exists():
                raise FileNotFoundError(
                    "The continuation anchor requires the corresponding fresh-start "
                    f"checkpoint: {source}"
                )
            row = json.loads(source.read_text(encoding="utf-8"))
            row.update(
                {
                    "protocol": "temperature_continuation",
                    "start_kind": "fresh_start_anchor",
                    "continuation_direction": "increasing_beta_from_high_temperature",
                    "continuation_source_beta_J": None,
                    "continuation_architecture": "fixed_from_anchor",
                    "requested_initial_weight_strategy": initialization,
                    "insertion_escape": False,
                    "insertion_top_k": 5,
                    "source_revision": source_revision,
                    "runtime_seconds": 0.0,
                }
            )
        else:
            if previous is None:
                raise RuntimeError("Continuation predecessor was not loaded.")
            args = optimizer_namespace(task, adapt_top_k, initialization)
            args.adapt_iters = 0
            initial_result = {
                "selected_gates": previous["selected_gates"],
                "theta_params": previous["theta_params"],
                "weight_params": previous["weight_params"],
            }
            started = time.perf_counter()
            optimizer, result = run_optimizer(
                args,
                beta=float(task["beta"]),
                m=int(task["rank"]),
                lambda_bh=LAMBDA_BH,
                initial_result=initial_result,
            )
            row = add_bh_diagnostics(args, optimizer, result.to_dict())
            row.update(
                {
                    "schema_version": SCHEMA_VERSION,
                    "task": task,
                    "beta_J": float(task["beta"]),
                    "rank": int(task["rank"]),
                    "adapt_top_k": int(adapt_top_k),
                    "runtime_seconds": float(time.perf_counter() - started),
                    "source_revision": source_revision,
                    "formulation": "direct_tepid_joint_spherical",
                    "requested_initial_weight_strategy": initialization,
                    "insertion_escape": False,
                    "insertion_top_k": 5,
                    "protocol": "temperature_continuation",
                    "start_kind": "previous_beta_continuation",
                    "continuation_direction": "increasing_beta_from_high_temperature",
                    "continuation_source_beta_J": float(previous["beta_J"]),
                    "continuation_architecture": "fixed_from_anchor",
                    "gate_count_convention": (
                        "two-parameter beam splitter counts as one native gate"
                    ),
                }
            )

        atomic_json(destination, row)
        previous = row
        written.append(destination)
        print(
            f"continuation m={rank} beta={task['beta']:g} "
            f"start={row['start_kind']} "
            f"full_dF={row['free_energy'] - row['exact_free_energy']:.6e} "
            f"rank_dF={row['free_energy'] - row['exact_truncated_free_energy']:.6e} "
            f"runtime={row['runtime_seconds']:.1f}s",
            flush=True,
        )
    return written


def run_adaptive_continuation_rank(
    rank: int,
    output_dir: Path,
    source_revision: str,
    force: bool,
    adapt_top_k: int,
    initialization: str,
) -> list[Path]:
    """Warm-start along increasing beta and resume ADAPT at every point.

    The smallest-beta point is copied from the corresponding fresh-start
    calculation.  Every subsequent point inherits the complete optimized
    state from the preceding beta, including its selected circuit, and is
    then allowed up to ``adapt_iters`` additional ADAPT iterations.  The
    circuit architecture can therefore grow as the temperature is lowered.
    """
    if int(rank) not in RANKS:
        raise ValueError(f"rank must be one of {RANKS}, received {rank}.")

    rank_tasks = [task for task in task_table() if int(task["rank"]) == int(rank)]
    rank_tasks.sort(key=lambda task: float(task["beta"]))
    written: list[Path] = []
    previous: dict | None = None

    for beta_index, task in enumerate(rank_tasks):
        destination = adaptive_continuation_point_path(
            output_dir, task, adapt_top_k
        )
        if destination.exists() and not force:
            previous = json.loads(destination.read_text(encoding="utf-8"))
            written.append(destination)
            print(f"already complete: {destination}", flush=True)
            continue

        if beta_index == 0:
            source = point_path(output_dir, task, adapt_top_k)
            if not source.exists():
                raise FileNotFoundError(
                    "The adaptive-continuation anchor requires the corresponding "
                    f"fresh-start checkpoint: {source}"
                )
            row = json.loads(source.read_text(encoding="utf-8"))
            row.update(
                {
                    "protocol": "adaptive_temperature_continuation",
                    "start_kind": "fresh_start_anchor",
                    "continuation_direction": "increasing_beta_from_high_temperature",
                    "continuation_source_beta_J": None,
                    "continuation_architecture": "adaptive_growth_at_each_beta",
                    "adapt_iterations_per_temperature": 10,
                    "starting_gate_count": 0,
                    "gates_added_this_temperature": int(row["num_adapt_gates"]),
                    "requested_initial_weight_strategy": initialization,
                    "insertion_escape": False,
                    "insertion_top_k": 5,
                    "source_revision": source_revision,
                    "runtime_seconds": 0.0,
                }
            )
        else:
            if previous is None:
                raise RuntimeError("Adaptive-continuation predecessor was not loaded.")
            args = optimizer_namespace(task, adapt_top_k, initialization)
            args.preoptimize_initial_circuit = True
            starting_gate_count = len(previous["selected_gates"])
            initial_result = {
                "selected_gates": previous["selected_gates"],
                "theta_params": previous["theta_params"],
                "weight_params": previous["weight_params"],
            }
            started = time.perf_counter()
            optimizer, result = run_optimizer(
                args,
                beta=float(task["beta"]),
                m=int(task["rank"]),
                lambda_bh=LAMBDA_BH,
                initial_result=initial_result,
            )
            row = add_bh_diagnostics(args, optimizer, result.to_dict())
            row.update(
                {
                    "schema_version": SCHEMA_VERSION,
                    "task": task,
                    "beta_J": float(task["beta"]),
                    "rank": int(task["rank"]),
                    "adapt_top_k": int(adapt_top_k),
                    "runtime_seconds": float(time.perf_counter() - started),
                    "source_revision": source_revision,
                    "formulation": "direct_tepid_joint_spherical",
                    "requested_initial_weight_strategy": initialization,
                    "insertion_escape": False,
                    "insertion_top_k": 5,
                    "protocol": "adaptive_temperature_continuation",
                    "start_kind": "previous_beta_adaptive_continuation",
                    "continuation_direction": "increasing_beta_from_high_temperature",
                    "continuation_source_beta_J": float(previous["beta_J"]),
                    "continuation_architecture": "adaptive_growth_at_each_beta",
                    "adapt_iterations_per_temperature": int(args.adapt_iters),
                    "pre_adapt_joint_reoptimization": True,
                    "starting_gate_count": int(starting_gate_count),
                    "gates_added_this_temperature": int(
                        row["num_adapt_gates"] - starting_gate_count
                    ),
                    "gate_count_convention": (
                        "two-parameter beam splitter counts as one native gate"
                    ),
                }
            )

        atomic_json(destination, row)
        previous = row
        written.append(destination)
        print(
            f"adaptive continuation m={rank} beta={task['beta']:g} "
            f"start={row['start_kind']} gates={row['num_adapt_gates']} "
            f"full_dF={row['free_energy'] - row['exact_free_energy']:.6e} "
            f"rank_dF={row['free_energy'] - row['exact_truncated_free_energy']:.6e} "
            f"runtime={row['runtime_seconds']:.1f}s",
            flush=True,
        )
    return written


def exact_spectral_row(
    eigenvalues: np.ndarray,
    beta: float,
    rank: int | None,
) -> dict:
    values = np.asarray(eigenvalues, dtype=float)
    retained = values if rank is None else values[: int(rank)]
    offset = float(retained[0])
    weights = np.exp(-float(beta) * (retained - offset))
    partition_shifted = float(np.sum(weights))
    probabilities = weights / partition_shifted
    energy = float(np.dot(probabilities, retained))
    entropy = float(-np.sum(probabilities * np.log(probabilities)))
    free_energy = float(offset - np.log(partition_shifted) / float(beta))

    full_offset = float(values[0])
    full_partition = float(
        np.sum(np.exp(-float(beta) * (values - full_offset)))
    )
    retained_partition = float(
        np.sum(np.exp(-float(beta) * (retained - full_offset)))
    )
    return {
        "beta": float(beta),
        "rank": len(retained),
        "free_energy": free_energy,
        "energy": energy,
        "entropy": entropy,
        # Squared Uhlmann fidelity for a normalized spectral truncation.
        "full_gibbs_fidelity": min(1.0, retained_partition / full_partition),
    }


def exact_spectrum() -> np.ndarray:
    hamiltonian, basis = bose_hubbard_sector_hamiltonian(
        num_bosons=NUM_BOSONS,
        num_sites=NUM_SITES,
        cutoff=NUM_BOSONS + 1,
        hopping=HOPPING,
        interaction=INTERACTION,
        chemical_potential=0.0,
        periodic=False,
        storage="dense",
    )
    if len(basis) != SECTOR_DIMENSION:
        raise RuntimeError(f"Expected sector dimension 55, got {len(basis)}.")
    return np.linalg.eigvalsh(np.asarray(matrix_to_dense(hamiltonian)))


def load_points(
    output_dir: Path,
    adapt_top_k: int,
    initialization: str,
) -> tuple[list[dict], list[dict]]:
    complete: list[dict] = []
    missing: list[dict] = []
    for task in task_table():
        path = point_path(output_dir, task, adapt_top_k)
        if path.exists():
            row = json.loads(path.read_text(encoding="utf-8"))
            if (
                row.get("schema_version") != SCHEMA_VERSION
                or row.get("task") != task
                or int(row.get("adapt_top_k", -1)) != int(adapt_top_k)
                or canonical_initial_weight_strategy(
                    row.get("requested_initial_weight_strategy", "")
                ) != canonical_initial_weight_strategy(initialization)
            ):
                raise ValueError(f"Checkpoint metadata mismatch in {path}.")
            complete.append(row)
        else:
            missing.append(task)
    complete.sort(key=lambda row: int(row["task"]["task_id"]))
    return complete, missing


def load_continuation_points(
    output_dir: Path, adapt_top_k: int, initialization: str
) -> tuple[list[dict], list[dict]]:
    complete: list[dict] = []
    missing: list[dict] = []
    for task in task_table():
        path = continuation_point_path(output_dir, task, adapt_top_k)
        if path.exists():
            row = json.loads(path.read_text(encoding="utf-8"))
            if (
                row.get("schema_version") != SCHEMA_VERSION
                or row.get("task") != task
                or int(row.get("adapt_top_k", -1)) != int(adapt_top_k)
                or row.get("protocol") != "temperature_continuation"
                or canonical_initial_weight_strategy(
                    row.get("requested_initial_weight_strategy", "")
                ) != canonical_initial_weight_strategy(initialization)
            ):
                raise ValueError(f"Continuation checkpoint metadata mismatch in {path}.")
            complete.append(row)
        else:
            missing.append(task)
    complete.sort(key=lambda row: int(row["task"]["task_id"]))
    return complete, missing


def load_adaptive_continuation_points(
    output_dir: Path, adapt_top_k: int, initialization: str
) -> tuple[list[dict], list[dict]]:
    complete: list[dict] = []
    missing: list[dict] = []
    for task in task_table():
        path = adaptive_continuation_point_path(output_dir, task, adapt_top_k)
        if path.exists():
            row = json.loads(path.read_text(encoding="utf-8"))
            if (
                row.get("schema_version") != SCHEMA_VERSION
                or row.get("task") != task
                or int(row.get("adapt_top_k", -1)) != int(adapt_top_k)
                or row.get("protocol") != "adaptive_temperature_continuation"
                or canonical_initial_weight_strategy(
                    row.get("requested_initial_weight_strategy", "")
                ) != canonical_initial_weight_strategy(initialization)
            ):
                raise ValueError(
                    f"Adaptive-continuation checkpoint metadata mismatch in {path}."
                )
            complete.append(row)
        else:
            missing.append(task)
    complete.sort(key=lambda row: int(row["task"]["task_id"]))
    return complete, missing


def progress_payload(
    output_dir: Path, adapt_top_k: int, initialization: str
) -> dict:
    complete, missing = load_points(output_dir, adapt_top_k, initialization)
    by_rank = {
        str(rank): sum(int(row["rank"]) == rank for row in complete)
        for rank in RANKS
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "completed": len(complete),
        "total": len(task_table()),
        "adapt_top_k": int(adapt_top_k),
        "initialization": initialization,
        "by_rank": by_rank,
        "missing_task_ids": [int(task["task_id"]) for task in missing],
    }


def continuation_progress_payload(
    output_dir: Path, adapt_top_k: int, initialization: str
) -> dict:
    complete, missing = load_continuation_points(
        output_dir, adapt_top_k, initialization
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "protocol": "temperature_continuation",
        "completed": len(complete),
        "total": len(task_table()),
        "adapt_top_k": int(adapt_top_k),
        "initialization": initialization,
        "by_rank": {
            str(rank): sum(int(row["rank"]) == rank for row in complete)
            for rank in RANKS
        },
        "missing_task_ids": [int(task["task_id"]) for task in missing],
    }


def adaptive_continuation_progress_payload(
    output_dir: Path, adapt_top_k: int, initialization: str
) -> dict:
    complete, missing = load_adaptive_continuation_points(
        output_dir, adapt_top_k, initialization
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "protocol": "adaptive_temperature_continuation",
        "completed": len(complete),
        "total": len(task_table()),
        "adapt_top_k": int(adapt_top_k),
        "initialization": initialization,
        "by_rank": {
            str(rank): sum(int(row["rank"]) == rank for row in complete)
            for rank in RANKS
        },
        "missing_task_ids": [int(task["task_id"]) for task in missing],
    }


def panel_label(axis, text: str) -> None:
    axis.text(
        0.025,
        0.95,
        text,
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontweight="bold",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 0.5},
    )


def plot_results(payload: dict, output_dir: Path) -> Path:
    exact = payload["exact"]
    points = payload["tepid_points"]
    continuation_points = payload.get("continuation_points", [])
    adaptive_continuation_points = payload.get(
        "adaptive_continuation_points", []
    )
    initialization = payload["metadata"]["initialization"]
    apply_paper_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.75), sharex=True)
    for index, (axis, (field, ylabel)) in enumerate(zip(axes.ravel(), PANELS)):
        axis.plot(
            [row["beta"] for row in exact["full"]],
            [row[field] for row in exact["full"]],
            color="black",
            linewidth=1.8,
            label="exact full rank, d=55",
            zorder=7,
        )
        for rank in RANKS:
            color = COLORS[rank]
            rank_exact = exact["ranks"][str(rank)]
            rank_points = sorted(
                (row for row in points if int(row["rank"]) == rank),
                key=lambda row: float(row["beta_J"]),
            )
            rank_continuation = sorted(
                (
                    row
                    for row in continuation_points
                    if int(row["rank"]) == rank
                ),
                key=lambda row: float(row["beta_J"]),
            )
            rank_adaptive_continuation = sorted(
                (
                    row
                    for row in adaptive_continuation_points
                    if int(row["rank"]) == rank
                ),
                key=lambda row: float(row["beta_J"]),
            )
            axis.plot(
                [row["beta"] for row in rank_exact],
                [row[field] for row in rank_exact],
                color=color,
                linewidth=1.25,
                linestyle="--",
                label=fr"exact rank $m={rank}$",
            )
            axis.plot(
                [row["beta_J"] for row in rank_points],
                [row[field] for row in rank_points],
                linestyle="none",
                marker="D",
                markersize=4.2,
                markerfacecolor="white",
                markeredgecolor=color,
                markeredgewidth=1.05,
                label="_nolegend_",
                zorder=9,
            )
            if rank_continuation:
                axis.plot(
                    [row["beta_J"] for row in rank_continuation],
                    [row[field] for row in rank_continuation],
                    linestyle="none",
                    marker="o",
                    markersize=3.9,
                    markerfacecolor=color,
                    markeredgecolor="white",
                    markeredgewidth=0.45,
                    label="_nolegend_",
                    zorder=10,
                )
            if rank_adaptive_continuation:
                axis.plot(
                    [row["beta_J"] for row in rank_adaptive_continuation],
                    [row[field] for row in rank_adaptive_continuation],
                    linestyle="none",
                    marker="^",
                    markersize=4.5,
                    markerfacecolor=color,
                    markeredgecolor="black",
                    markeredgewidth=0.45,
                    label="_nolegend_",
                    zorder=11,
                )
        axis.axvline(1.0, color="0.65", linestyle=":", linewidth=0.9, zorder=0)
        axis.set_xscale("log")
        axis.set_ylabel(ylabel)
        axis.grid(True, which="both", alpha=0.18)
        if field == "full_gibbs_fidelity":
            axis.set_ylim(-0.03, 1.03)
        panel_label(axis, f"({chr(ord('a') + index)})")
    for axis in axes[1]:
        axis.set_xlabel(r"Inverse temperature $\beta J$")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(
        Line2D(
            [],
            [],
            linestyle="none",
            marker="D",
            markersize=4.2,
            markerfacecolor="white",
            markeredgecolor="0.25",
        )
    )
    labels.append("TEPID fresh start")
    if continuation_points:
        handles.append(
            Line2D(
                [],
                [],
                linestyle="none",
                marker="o",
                markersize=4.0,
                markerfacecolor="0.25",
                markeredgecolor="white",
            )
        )
        labels.append(r"TEPID fixed-architecture $\beta$ continuation")
    if adaptive_continuation_points:
        handles.append(
            Line2D(
                [],
                [],
                linestyle="none",
                marker="^",
                markersize=4.5,
                markerfacecolor="0.25",
                markeredgecolor="black",
                markeredgewidth=0.45,
            )
        )
        labels.append(r"TEPID adaptive $\beta$ continuation")
    fig.legend(
        handles,
        labels,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.925),
        frameon=False,
        fontsize=6.5,
    )
    fig.suptitle(
        r"Three-site Bose--Hubbard rank convergence: "
        r"$N_B=9$, $\Lambda_{\rm BH}=-4$, $J=1$" + "\n" +
        INITIALIZATION_LABELS[initialization],
        y=0.993,
        fontsize=9.2,
    )
    fig.subplots_adjust(
        left=0.105,
        right=0.985,
        bottom=0.105,
        top=0.80,
        wspace=0.28,
        hspace=0.14,
    )
    suffix = "_adaptive_continuation" if adaptive_continuation_points else ""
    output = output_dir / (
        f"figure8_rank_convergence_{initialization}_top5_insertion{suffix}.png"
    )
    fig.savefig(output, dpi=320)
    plt.close(fig)
    return output


def aggregate(
    output_dir: Path,
    allow_incomplete: bool,
    adapt_top_k: int,
    initialization: str,
) -> Path:
    points, missing = load_points(output_dir, adapt_top_k, initialization)
    continuation_points, continuation_missing = load_continuation_points(
        output_dir, adapt_top_k, initialization
    )
    adaptive_continuation_points, adaptive_continuation_missing = (
        load_adaptive_continuation_points(
            output_dir, adapt_top_k, initialization
        )
    )
    if missing and not allow_incomplete:
        raise RuntimeError(
            f"Cannot aggregate: {len(missing)} of {len(task_table())} tasks are missing."
        )
    eigenvalues = exact_spectrum()
    dense_betas = np.geomspace(min(BETAS), max(BETAS), 241)
    exact = {
        "full": [exact_spectral_row(eigenvalues, beta, None) for beta in dense_betas],
        "ranks": {
            str(rank): [
                exact_spectral_row(eigenvalues, beta, rank) for beta in dense_betas
            ]
            for rank in RANKS
        },
    }
    payload = {
        "schema_version": SCHEMA_VERSION,
        "metadata": {
            "num_sites": NUM_SITES,
            "num_bosons": NUM_BOSONS,
            "sector_dimension": SECTOR_DIMENSION,
            "J": HOPPING,
            "U_over_J": INTERACTION / HOPPING,
            "lambda_bh": LAMBDA_BH,
            "ranks": list(RANKS),
            "betas": list(BETAS),
            "initializations_per_point": 1,
            "weight_mode": "joint_spherical",
            "adapt_iterations": 10,
            "adapt_top_k": int(adapt_top_k),
            "initialization": initialization,
            "insertion_escape": False,
            "insertion_top_k": 5,
            "hamiltonian_storage": "dense",
            "operator_evolution": "materialized",
            "high_temperature_expansion_included": False,
            "fresh_start_protocol": (
                f"empty circuit and {INITIALIZATION_LABELS[initialization]} "
                "independently at each beta"
            ),
            "continuation_protocol": (
                "fixed anchor ansatz jointly reoptimized along increasing beta"
            ),
            "adaptive_continuation_protocol": (
                "previous-beta ansatz jointly reoptimized and extended by up to "
                "ten additional ADAPT iterations at every beta"
            ),
        },
        "exact_eigenvalues": [float(value) for value in eigenvalues],
        "exact": exact,
        "tepid_points": points,
        "continuation_points": continuation_points,
        "adaptive_continuation_points": adaptive_continuation_points,
        "missing_tasks": missing,
        "missing_continuation_tasks": continuation_missing,
        "missing_adaptive_continuation_tasks": adaptive_continuation_missing,
    }
    destination = output_dir / "rank_convergence_results.json"
    atomic_json(destination, payload)

    summary_fields = (
        "task_id",
        "rank",
        "beta_J",
        "seed",
        "runtime_seconds",
        "num_adapt_gates",
        "free_energy",
        "exact_truncated_free_energy",
        "exact_free_energy",
        "energy",
        "exact_energy",
        "entropy",
        "exact_entropy",
        "truncated_gibbs_fidelity",
        "full_gibbs_fidelity",
        "stopping_reason",
    )
    with (output_dir / "rank_convergence_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        for row in points:
            flattened = dict(row)
            flattened.update(row["task"])
            writer.writerow({field: flattened.get(field) for field in summary_fields})
    with (output_dir / "adaptive_continuation_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        adaptive_summary_fields = summary_fields + (
            "starting_gate_count",
            "gates_added_this_temperature",
            "continuation_source_beta_J",
        )
        writer = csv.DictWriter(handle, fieldnames=adaptive_summary_fields)
        writer.writeheader()
        for row in adaptive_continuation_points:
            flattened = dict(row)
            flattened.update(row["task"])
            writer.writerow(
                {
                    field: flattened.get(field)
                    for field in adaptive_summary_fields
                }
            )
    if not missing:
        plot_results(payload, output_dir)
    return destination


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    point = subparsers.add_parser("run-point")
    point.add_argument("--task-id", type=int, required=True)
    point.add_argument("--output-dir", required=True)
    point.add_argument("--source-revision", default="unknown")
    point.add_argument("--adapt-top-k", type=int, default=6)
    point.add_argument(
        "--initialization",
        type=canonical_initial_weight_strategy,
        choices=tuple(INITIALIZATION_LABELS),
        default="diagonal_boltzmann",
    )
    point.add_argument("--force", action="store_true")
    continuation = subparsers.add_parser("run-continuation-rank")
    continuation.add_argument("--rank", type=int, required=True, choices=RANKS)
    continuation.add_argument("--output-dir", required=True)
    continuation.add_argument("--source-revision", default="unknown")
    continuation.add_argument("--adapt-top-k", type=int, default=6)
    continuation.add_argument(
        "--initialization",
        type=canonical_initial_weight_strategy,
        choices=tuple(INITIALIZATION_LABELS),
        default="diagonal_boltzmann",
    )
    continuation.add_argument("--force", action="store_true")
    adaptive_continuation = subparsers.add_parser(
        "run-adaptive-continuation-rank"
    )
    adaptive_continuation.add_argument(
        "--rank", type=int, required=True, choices=RANKS
    )
    adaptive_continuation.add_argument("--output-dir", required=True)
    adaptive_continuation.add_argument("--source-revision", default="unknown")
    adaptive_continuation.add_argument("--adapt-top-k", type=int, default=6)
    adaptive_continuation.add_argument(
        "--initialization",
        type=canonical_initial_weight_strategy,
        choices=tuple(INITIALIZATION_LABELS),
        default="diagonal_boltzmann",
    )
    adaptive_continuation.add_argument("--force", action="store_true")
    status = subparsers.add_parser("status")
    status.add_argument("--output-dir", required=True)
    status.add_argument("--adapt-top-k", type=int, default=6)
    status.add_argument(
        "--initialization",
        type=canonical_initial_weight_strategy,
        choices=tuple(INITIALIZATION_LABELS),
        default="diagonal_boltzmann",
    )
    continuation_status = subparsers.add_parser("continuation-status")
    continuation_status.add_argument("--output-dir", required=True)
    continuation_status.add_argument("--adapt-top-k", type=int, default=6)
    continuation_status.add_argument(
        "--initialization",
        type=canonical_initial_weight_strategy,
        choices=tuple(INITIALIZATION_LABELS),
        default="diagonal_boltzmann",
    )
    adaptive_continuation_status = subparsers.add_parser(
        "adaptive-continuation-status"
    )
    adaptive_continuation_status.add_argument("--output-dir", required=True)
    adaptive_continuation_status.add_argument("--adapt-top-k", type=int, default=6)
    adaptive_continuation_status.add_argument(
        "--initialization",
        type=canonical_initial_weight_strategy,
        choices=tuple(INITIALIZATION_LABELS),
        default="diagonal_boltzmann",
    )
    combine = subparsers.add_parser("aggregate")
    combine.add_argument("--output-dir", required=True)
    combine.add_argument("--adapt-top-k", type=int, default=6)
    combine.add_argument(
        "--initialization",
        type=canonical_initial_weight_strategy,
        choices=tuple(INITIALIZATION_LABELS),
        default="diagonal_boltzmann",
    )
    combine.add_argument("--allow-incomplete", action="store_true")
    return parser.parse_args()


def main() -> None:
    cli = parse_args()
    output_dir = Path(cli.output_dir)
    if cli.command == "run-point":
        run_point(
            cli.task_id,
            output_dir,
            cli.source_revision,
            cli.force,
            cli.adapt_top_k,
            cli.initialization,
        )
    elif cli.command == "run-continuation-rank":
        run_continuation_rank(
            cli.rank,
            output_dir,
            cli.source_revision,
            cli.force,
            cli.adapt_top_k,
            cli.initialization,
        )
    elif cli.command == "run-adaptive-continuation-rank":
        run_adaptive_continuation_rank(
            cli.rank,
            output_dir,
            cli.source_revision,
            cli.force,
            cli.adapt_top_k,
            cli.initialization,
        )
    elif cli.command == "status":
        print(
            json.dumps(
                progress_payload(output_dir, cli.adapt_top_k, cli.initialization),
                indent=2,
            )
        )
    elif cli.command == "continuation-status":
        print(
            json.dumps(
                continuation_progress_payload(
                    output_dir, cli.adapt_top_k, cli.initialization
                ),
                indent=2,
            )
        )
    elif cli.command == "adaptive-continuation-status":
        print(
            json.dumps(
                adaptive_continuation_progress_payload(
                    output_dir, cli.adapt_top_k, cli.initialization
                ),
                indent=2,
            )
        )
    else:
        destination = aggregate(
            output_dir,
            cli.allow_incomplete,
            cli.adapt_top_k,
            cli.initialization,
        )
        print(f"wrote {destination}")


if __name__ == "__main__":
    main()
