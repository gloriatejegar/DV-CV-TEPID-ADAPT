"""Replay archived PF checkpoints under an explicitly revised stopping budget.

The archive is read-only. Recovered circuits retain their actual parent
lineage. New continuations use the winners selected under the revised budget.
No target vectors enter reference selection or optimization.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np


def first_qualifying(rows, exact_rank_free, threshold):
    """Return the first saved accepted state satisfying the new budget."""
    for row in rows:
        gap = row["free_energy"] - exact_rank_free
        if not np.isfinite(gap) or gap < -1e-8:
            raise ValueError("Invalid archived variational free-energy gap.")
        if gap <= threshold:
            return row
    return None


def verify_archive_identity(old, new):
    keys = ("coupling", "omega", "photon_cutoff", "ranks", "betas", "eta_rank",
            "weight_mode", "gate_native_costs", "upstream_revision", "runtime",
            "reference_selection")
    for key in keys:
        if old[key] != new[key]:
            raise ValueError(f"Recovery configuration mismatch: {key}")
    for key, value in old["source_file_hashes"].items():
        if key.startswith(("scripts/", "experiments/")):
            if new["source_file_hashes"].get(key) != value:
                raise ValueError(f"Recovery upstream source mismatch: {key}")


def replay(study, item, snapshot):
    """Reconstruct the saved physical ensemble without optimizing it."""
    from tepid_pauli_fierz import build_pf_optimizer, native_resource_counts
    from tepid_ho_ansatz import pool_tuples_to_specs
    restart = snapshot["optimizer_restart_state"]
    refs = restart["pf_reference_indices"]
    if len(refs) != item["rank"] or len(set(refs)) != len(refs):
        raise ValueError("Archived reference rank mismatch.")
    optimizer, metadata = build_pf_optimizer(study, item, c_states=[(i,) for i in refs],
        rank_error_stop_floor=study.identity("")["absolute_free_energy_floor_Eh"])
    optimizer.selected_gates = pool_tuples_to_specs(snapshot["selected_gates"], 1)
    theta = np.asarray(snapshot["theta_params"])
    mu = np.asarray(optimizer.probabilities(np.asarray(snapshot["weight_params"]), theta))
    states = np.asarray(optimizer.state_ensemble(theta))
    if np.max(np.abs(states.conj().T @ states-np.eye(len(refs)))) > 1e-9:
        raise ValueError("Recovered ensemble is not orthonormal.")
    branch = np.real(np.sum(states.conj() * (np.asarray(optimizer.H) @ states), axis=0))
    energy = float(mu @ branch)
    positive = mu > 0
    entropy = float(-np.sum(mu[positive]*np.log(mu[positive])))
    free = energy-entropy/item["beta"]
    residual = max(abs(snapshot[k]-v) for k, v in
                   (("energy", energy), ("entropy", entropy), ("free_energy", free)))
    if residual > 1e-8 or abs(mu.sum()-1) > 1e-10 or np.min(mu) < 0:
        raise ValueError(f"Saved-state thermodynamic replay failed: {residual}")
    count = sum(native_resource_counts(snapshot["selected_gates"]).values())
    if count != snapshot["num_gates"]:
        raise ValueError("Archived native gate count mismatch.")
    metadata.update(reference_indices=refs,
                    reference_selection="saved_variational_reference_identity")
    return optimizer, metadata, mu, energy, entropy, free, residual


def recover_candidate(study, output, archive, item, strategy, revision):
    """Import a validated early endpoint or a resumable in-progress state."""
    import jch_adaptive_tournament as tournament
    from tepid_continuation import reported_state_from_result
    started = time.perf_counter()
    destination = tournament.cell_path(output, item) / f"{strategy}.json"
    progress_path = destination.with_suffix(".progress.json")
    if destination.exists() or progress_path.exists():
        return
    source = tournament.cell_path(archive, item)
    old_progress = source / f"{strategy}.progress.json"
    if not old_progress.exists():
        return
    progress = json.loads(old_progress.read_text())
    identity = study.identity(revision)
    verify_archive_identity(progress["identity"], identity)
    # The JSONL stores all accepted boundaries, including gates and references.
    history_path = source / f"{strategy}.history.jsonl"
    rows = [json.loads(line) for line in history_path.read_text().splitlines()]
    if progress.get("current_state"):
        rows.append(progress["current_state"])
    if not rows:
        return
    e = np.linalg.eigvalsh(study.model()[0])
    beta, m = item["beta"], item["rank"]
    def free(n):
        return float(e[0]-np.log(np.exp(-beta*(e[:n]-e[0])).sum())/beta)
    f_rank, f_full = free(m), free(len(e))
    threshold = max(identity["absolute_free_energy_floor_Eh"], study.eta_rank*max(0, f_rank-f_full))
    selected = first_qualifying(rows, f_rank, threshold)
    recovery = dict(archive=str(source), strategy=strategy,
        original_source_revision=progress["identity"]["source_revision"],
        original_absolute_floor_Eh=1e-10,
        original_progress_sha256=hashlib.sha256(old_progress.read_bytes()).hexdigest(),
        history_sha256=hashlib.sha256(history_path.read_bytes()).hexdigest(),
        parent_lineage="original_strict_scan_parent_retained",
        historical_elapsed_seconds=progress["elapsed_seconds"],
        selection="first_saved_accepted_state_meeting_revised_budget")
    # A complete 10-step seed remains separate from the reported endpoint.
    seed_ready = any(r["adapt_iteration"] >= 10 for r in rows)
    if selected is None or not seed_ready:
        chosen = selected if selected is not None else rows[-1]
        *_, residual = replay(study, item, chosen)
        chosen = copy.deepcopy(chosen)
        saved = chosen["optimizer_restart_state"]
        # Cached completed results encode the old threshold. Resume the physical
        # parameters at the accepted boundary under the new stopping rule.
        saved.pop("pf_finished_chunk", None)
        saved["pf_resume_boundary"] = True
        histories = dict(main=[r for r in rows if r["adapt_iteration"] <= 10
                               or r["adapt_iteration"] in (20, 40)], extension=[])
        recovery.update(action="resume_saved_boundary", replay_max_residual=residual)
        payload = dict(identity=identity, phase="main", histories=histories,
            current_state=chosen, elapsed_seconds=0., reported_result=None,
            inherited_actual_iteration=progress.get("inherited_actual_iteration"),
            recovery=recovery)
        tournament.atomic_json(progress_path, payload)
        tournament.atomic_json(destination.with_suffix(".recovery.json"), recovery)
        return
    optimizer, metadata, mu, energy, entropy, physical_f, residual = replay(study, item, selected)
    if physical_f-f_rank > threshold:
        raise ValueError("Replayed early checkpoint misses the revised threshold.")
    checkpoint = tournament.available_continuation_checkpoint([rows], 10)
    def attach_mu(record):
        record = copy.deepcopy(record)
        record["mu"] = np.asarray(optimizer.probabilities(
            np.asarray(record["weight_params"]), np.asarray(record["theta_params"]))).tolist()
        return record
    checkpoint = attach_mu(checkpoint)
    checkpoints = {"10": checkpoint}
    for iteration in (20, 40):
        candidates = [r for r in rows if r["adapt_iteration"] == iteration]
        if candidates:
            checkpoints[str(iteration)] = attach_mu(candidates[-1])
    row = dict(m=m, beta=beta, cutoff=optimizer.cutoff, num_sites=1,
        c_indices=list(map(int, optimizer.c_indices)),
        c_states=[[int(i)] for i in optimizer.c_indices],
        num_adapt_gates=selected["num_gates"], num_pool_operators=len(selected["selected_gates"]),
        selected_gates=selected["selected_gates"], theta_params=selected["theta_params"],
        weight_params=selected["weight_params"], weight_mode="joint_spherical", mu=mu.tolist(),
        energy=energy, entropy=entropy, free_energy=physical_f,
        adapt_steps_completed=selected["adapt_iteration"],
        exact_rank_m_free_energy=f_rank, exact_free_energy=f_full,
        circuit_optimization_gap=physical_f-f_rank, rank_truncation_gap=f_rank-f_full,
        rank_error_stop_ratio=study.eta_rank,
        rank_error_stop_floor=identity["absolute_free_energy_floor_Eh"],
        rank_error_stop_threshold=threshold,
        stopping_reason="rank_error_below_truncation_budget")
    diagnostics = tournament.diagnostics(optimizer, row)
    from pf_adaptive_tournament import Study as OriginalStudy
    diagnostics.update(OriginalStudy.additional_diagnostics(study, optimizer, row))
    diagnostics.update(initial_loading_cost_in_native_count=False,
        reference_change_loading_cost_in_native_count=False,
        reference_updates=selected["optimizer_restart_state"].get("pf_reference_updates", []))
    recovery.update(action="replay_without_optimization", replay_max_residual=residual,
                    recovered_gates=row["num_adapt_gates"],
                    recovered_adapt_iteration=row["adapt_steps_completed"])
    row.update(identity=identity, task=item, strategy=strategy, model_metadata=metadata,
        diagnostics=diagnostics, continuation_checkpoint=checkpoint,
        continuation_checkpoints=checkpoints, reported_state=reported_state_from_result(row),
        inherited_checkpoint_iteration=10,
        inherited_checkpoint_actual_iteration=progress.get("inherited_actual_iteration"),
        runtime_seconds=time.perf_counter()-started, recovery=recovery,
        optimization_counters=selected["optimizer_restart_state"].get("optimization_counters", {}),
        winner_selection_metric=identity["winner_selection_metric"])
    tournament.atomic_json(destination, row)
    print(f"Recovered {source.name} {strategy}: Ng={row['num_adapt_gates']}, gap={physical_f-f_rank:.6g}", flush=True)
