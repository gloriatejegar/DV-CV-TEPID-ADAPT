"""Shared checkpoint helpers for adaptive TEPID continuation protocols."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np


RANK_TARGET_STOPPING_REASON = "rank_error_below_truncation_budget"
DEFAULT_CONTINUATION_SEED_PROCEDURE = "procedure_b_separate_extension"
DEFAULT_CONTINUATION_CHECKPOINT_ITERATION = 10


def json_adapt_snapshot(snapshot: Mapping) -> dict:
    """Convert an optimizer snapshot to an atomic JSON-compatible record."""
    gates = [
        gate.as_tuple() if hasattr(gate, "as_tuple") else tuple(gate)
        for gate in snapshot["selected_gates"]
    ]
    record = {
        "adapt_iteration": int(snapshot["adapt_iteration"]),
        "num_gates": int(snapshot["num_gates"]),
        "num_pool_operators": len(gates),
        "energy": float(snapshot["energy"]),
        "entropy": float(snapshot["entropy"]),
        "free_energy": float(snapshot["free_energy"]),
        "largest_candidate_gradient": snapshot.get("largest_candidate_gradient"),
        "largest_gradient_gate": snapshot.get("largest_gradient_gate"),
        "weight_params": np.asarray(snapshot["weight_params"], dtype=float).tolist(),
        "theta_params": np.asarray(snapshot["theta_params"], dtype=float).tolist(),
        "selected_gates": gates,
    }
    restart_state = snapshot.get("optimizer_restart_state")
    if restart_state is not None:
        record["optimizer_restart_state"] = dict(restart_state)
    return record


def optimizer_initial_state(state: Mapping) -> dict:
    """Return the fields required to restart an optimizer from ``state``."""
    return {
        "selected_gates": list(state["selected_gates"]),
        "theta_params": list(state["theta_params"]),
        "weight_params": list(state["weight_params"]),
        "adapt_steps_completed": int(
            state.get("adapt_iteration", state.get("adapt_steps_completed", 0))
        ),
        "optimizer_restart_state": state.get("optimizer_restart_state"),
    }


def reported_state_from_result(result: Mapping) -> dict:
    """Freeze the resource-accounted state returned by the main optimization."""
    return {
        "adapt_iteration": int(result["adapt_steps_completed"]),
        "num_gates": int(result["num_adapt_gates"]),
        "num_pool_operators": len(result["selected_gates"]),
        "energy": float(result["energy"]),
        "entropy": float(result["entropy"]),
        "free_energy": float(result["free_energy"]),
        "largest_candidate_gradient": None,
        "largest_gradient_gate": None,
        "weight_params": list(result["weight_params"]),
        "theta_params": list(result["theta_params"]),
        "selected_gates": list(result["selected_gates"]),
    }


def procedure_b_extension_required(
    result: Mapping,
    checkpoint_iteration: int,
) -> bool:
    """Return whether a converged reported state needs a continuation-only tail."""
    return (
        str(result.get("stopping_reason")) == RANK_TARGET_STOPPING_REASON
        and int(result["adapt_steps_completed"]) < int(checkpoint_iteration)
    )


def select_continuation_checkpoint(
    histories: Iterable[Iterable[Mapping]],
    checkpoint_iteration: int,
) -> dict:
    """Select iteration ``checkpoint_iteration`` or the last earlier state."""
    rows = [
        json_adapt_snapshot(snapshot)
        for history in histories
        for snapshot in history
        if int(snapshot["adapt_iteration"]) <= int(checkpoint_iteration)
    ]
    if not rows:
        raise ValueError("No state exists at or before the continuation iteration.")
    selected = max(
        rows,
        key=lambda row: (int(row["adapt_iteration"]), int(row["num_gates"])),
    )
    selected = dict(selected)
    selected["requested_adapt_iteration"] = int(checkpoint_iteration)
    selected["used_last_available_state"] = (
        int(selected["adapt_iteration"]) < int(checkpoint_iteration)
    )
    return selected
