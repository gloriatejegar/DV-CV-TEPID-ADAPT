"""ADAPT boundary and reported-state records."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np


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
