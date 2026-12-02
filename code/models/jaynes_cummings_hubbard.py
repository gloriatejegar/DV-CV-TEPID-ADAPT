#!/usr/bin/env python3
"""Four-case fixed-Q JCH benchmark using the shared direct-TEPID procedure."""
from __future__ import annotations

from pathlib import Path
import sys
_CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_CODE / "core"), str(_CODE / "models")]


import argparse
import csv
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core"))
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "tepid_jch_mpl"))

import jax.numpy as jnp
import numpy as np

from run_tepid_jc import build_jch_optimizer
from tepid_continuation import (
    json_adapt_snapshot, optimizer_initial_state, reported_state_from_result,
    procedure_b_extension_required, select_continuation_checkpoint,
)
from tepid_ho_ansatz import apply_circuit_to_state_ensemble, weight_parameters_from_mu
from tepid_jaynes_cummings import jaynes_cummings_hubbard_hamiltonian, jch_gate_pool
from tepid_rescue_protocol import (
    ContinuationCheckpointUnavailable, reject_parent_plateau, require_parent_checkpoint,
    DEFAULT_SECOND_LEVEL_CHECKPOINT_ITERATIONS, initial_three_strategy_round_stalled,
    is_algorithmic_stall,
)
from tepid_temperature_schedule import full_ground_state_population_grid
from tepid_tournament_coordination import (
    WINNER_SELECTION_METRIC, publish_shared_gate_target, read_shared_gate_target,
    select_tournament_winner, shared_gate_target_path,
)

SCHEMA = "cv-tepid.jch-fixed-q-tournament.v7-kerr-cross-kerr"
CASES = ((0.5, 0.0), (1.5, 0.0), (0.5, 2.0), (1.5, 2.0))
DEFAULT_MAX_GATES = None
UNCAPPED_SCHEMA = "cv-tepid.jch-fixed-q-tournament.uncapped.v3-kerr-cross-kerr"
STRATEGIES = ("fresh_start", "adaptive_temperature_continuation", "adaptive_rank_continuation")
PROTOCOL = "raw_joint_spherical_top5_four_starts_windowed_universal_bfgs500_fixed1em10_gtol_procedure_b_equal_gate_two_five_pool_operation_windows_one_percent_best_equal_pool_operation_rate_v5_bfgs1em10_parent_plateau_guard_v1_kerr_cross_kerr_pool_v1"


@dataclass(frozen=True)
class Study:
    case: int = 0
    num_sites: int = 3
    total_excitation: int = 3
    boson_cutoff: int = 4
    allow_truncated_sector: bool = False
    ranks: tuple[int, ...] = (3, 5, 7, 9)
    beta_count: int = 6
    max_gates: int | None = DEFAULT_MAX_GATES
    eta_rank: float = 0.01
    restart_workers: int = 4
    routine_gate_window: int = 10
    full_reopt_gate_interval: int = 10
    adaptive_routine_gtol: bool = True
    cache_routine_prefix: bool = True
    near_rank_target_factor: float = 2.0
    candidate_selection_policy: str = "top_k_only"
    strategy_profile: str = "three_strategy"

    def __post_init__(self):
        if self.candidate_selection_policy not in ("top_k_only", "gradient_only"):
            raise ValueError("Invalid JCH candidate selection policy.")
        if self.strategy_profile not in ("three_strategy", "fresh_only"):
            raise ValueError("Invalid JCH strategy profile.")
        if (self.case not in range(4) or self.beta_count < 2
                or (self.max_gates is not None and self.max_gates < 0)):
            raise ValueError("Invalid case, beta count, or gate limit.")
        if self.num_sites < 1 or self.total_excitation < 1:
            raise ValueError("Require positive lattice size and Q.")
        if self.boson_cutoff < 1:
            raise ValueError("Require a positive boson cutoff D.")
        if self.boson_cutoff < self.total_excitation + 1 and not self.allow_truncated_sector:
            raise ValueError("D<Q+1 requires explicit allow_truncated_sector for a cutoff study.")
        if not self.ranks or any(m < 1 for m in self.ranks) or tuple(sorted(set(self.ranks))) != self.ranks:
            raise ValueError("Ranks must be positive, unique, and increasing.")
        if self.restart_workers < 1 or not 0 <= self.eta_rank <= 1:
            raise ValueError("Invalid restart-worker count or rank ratio.")
        if self.routine_gate_window < 0 or self.full_reopt_gate_interval < 0:
            raise ValueError("Window/full-pass interval cannot be negative.")
        if not np.isfinite(self.near_rank_target_factor) or self.near_rank_target_factor < 1:
            raise ValueError("Near-target factor must be finite and at least one.")
        if max(self.ranks) > len(self.model()[1]):
            raise ValueError("Rank exceeds the retained sector dimension.")

    @property
    def parameters(self):
        return CASES[self.case]

    @property
    def adapt_iteration_limit(self):
        # Additional ADAPT iterations are a separate bound from physical gates.
        # Keep the historical default, but do not undercut a larger explicit cap.
        return None

    @lru_cache(maxsize=32)
    def model(self):
        return jaynes_cummings_hubbard_hamiltonian(
            self.num_sites, self.total_excitation, self.boson_cutoff,
            hopping=self.parameters[0], detuning=self.parameters[1], coupling=1.0,
        )

    @lru_cache(maxsize=32)
    def betas(self):
        return full_ground_state_population_grid(
            np.linalg.eigvalsh(np.asarray(self.model()[0])),
            count=self.beta_count, lower_population=0.05, upper_population=0.90,
            energy_scale=1.0,
        )

    def identity(self, source_revision):
        data = asdict(self)
        data["ranks"] = list(self.ranks)
        optimization_protocol = (
            f"{PROTOCOL}_window_{self.routine_gate_window}"
            f"_full_every_{self.full_reopt_gate_interval}"
            f"_near_{self.near_rank_target_factor:g}"
            f"_cached_prefix_{int(self.cache_routine_prefix)}"
            "_unbounded_independent_strategies_v1"
        )
        if self.max_gates is None:
            optimization_protocol += "_no_fixed_gate_or_addition_cap"
        schema = SCHEMA if self.max_gates is not None else UNCAPPED_SCHEMA
        if self.candidate_selection_policy == "gradient_only":
            schema += ".gradient-only.v1"
            optimization_protocol = optimization_protocol.replace(
                "top5_four_starts", "gradient_only_identity_append_no_local_trials")
        if self.strategy_profile == "fresh_only":
            schema += ".fresh-only.v1"
            optimization_protocol = optimization_protocol.replace(
                "procedure_b", "no_continuation_seed_extension") + "_fresh_only"
        data.update(schema=schema,
                    gate_pool_version="fixed_q_kerr_cross_kerr_v1",
                    gate_pool=[gate[0] for gate in jch_gate_pool(
                        self.num_sites, self.total_excitation, self.boson_cutoff)],
                    gate_native_costs={gate[0]: 1 for gate in jch_gate_pool(
                        self.num_sites, self.total_excitation, self.boson_cutoff)},
                    protocol=optimization_protocol, source_revision=source_revision,
                    progress_rescue_min_fraction=0.01,
                    optimization_count_unit="pool_operations",
                    rescue_comparison_unit="pool_operations",
                    bfgs_gradient_tolerance_policy="fixed_1e-10",
                    bfgs_maxiter_per_invocation=500,
                    adaptive_routine_gtol_compatibility_only=True,
                    g=1.0, J_over_g=self.parameters[0], delta_over_g=self.parameters[1],
                    betas=list(self.betas()), initialization="raw",
                    energy_shift="subtract omega_c*Q", periodic=True,
                    population_window=[0.05, 0.9],
                    continuation_checkpoint_iteration=(None if self.strategy_profile == "fresh_only" else 10),
                    continuation_seed_procedure=("disabled_fresh_only" if self.strategy_profile == "fresh_only"
                                                 else "procedure_b_separate_extension"),
                    candidate_screening_scope=("none" if self.candidate_selection_policy == "gradient_only"
                                               else "new_gate_only"),
                    adapt_iteration_limit=self.adapt_iteration_limit,
                    winner_selection_metric=WINNER_SELECTION_METRIC)
        dimension = len(self.model()[1])
        complete_dimension = len(jaynes_cummings_hubbard_hamiltonian(
            self.num_sites, self.total_excitation, self.total_excitation + 1,
            hopping=self.parameters[0], detuning=self.parameters[1], coupling=1.0,
        )[1])
        data.update(sector_dimension=dimension, complete_sector_dimension=complete_dimension,
                    sector_complete=dimension == complete_dimension,
                    exact_reference_scope=("complete_fixed_q" if dimension == complete_dimension
                                           else "cutoff_projected_fixed_q"))
        return data


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def task(study, beta_index, rank_index):
    if not 0 <= beta_index < study.beta_count or not 0 <= rank_index < len(study.ranks):
        raise ValueError("Task indices are outside the configured grid.")
    return dict(beta_index=beta_index, rank_index=rank_index,
                beta=float(study.betas()[beta_index]), rank=study.ranks[rank_index])


def cell_path(output, item):
    # Avoid rounded-beta path collisions.
    return Path(output) / "cells" / f"b{item['beta_index']:02d}_m{item['rank']}"


def strategies(item, study=None):
    names = [STRATEGIES[0]]
    if getattr(study, 'strategy_profile', 'three_strategy') == 'fresh_only':
        return tuple(names)
    if item["beta_index"] > 0:
        names.append(STRATEGIES[1])
    if item["rank_index"] > 0:
        names.append(STRATEGIES[2])
    return tuple(names)


def checked_load(path, identity):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("identity") != identity:
        raise ValueError(f"Checkpoint model, source, or protocol mismatch: {path}")
    return data


def args_for(study, item):
    return argparse.Namespace(
        num_sites=study.num_sites, total_excitation=study.total_excitation,
        cutoff_N=study.boson_cutoff-1, J=study.parameters[0], delta=study.parameters[1],
        g=1.0, beta=item["beta"], m=item["rank"], seed=42,
        include_blue_sideband=False, include_carrier=False,
        adapt_iters=study.adapt_iteration_limit, max_adapt_gates=study.max_gates,
        adapt_top_k=1 if study.candidate_selection_policy == "gradient_only" else 5,
        candidate_maxiter=500, bfgs_maxiter=500,
        initial_weight_strategy="diagonal_boltzmann",
    )


def make_optimizer(study, item, **overrides):
    # Other symmetry-restricted models reuse this exact recovery/tournament
    # workflow through a model-owned factory, without changing JCH settings.
    if hasattr(study, "build_optimizer"):
        return study.build_optimizer(item, **overrides)
    settings = dict(candidate_restart_workers=study.restart_workers,
                    candidate_selection_policy=study.candidate_selection_policy,
                    routine_gate_window=study.routine_gate_window,
                    full_reopt_gate_interval=study.full_reopt_gate_interval,
                    adaptive_routine_gtol=study.adaptive_routine_gtol,
                    cache_routine_prefix=study.cache_routine_prefix,
                    near_rank_target_factor=study.near_rank_target_factor,
                    rank_error_stop_ratio=study.eta_rank,
                    progress_rescue_target_ratio=study.eta_rank)
    settings.update(overrides)
    optimizer, metadata = build_jch_optimizer(args_for(study, item), **settings)
    metadata.update(candidate_selection_policy=optimizer.candidate_selection_policy,
                    candidate_screening_scope=optimizer.candidate_screening_scope)
    return optimizer, metadata


def run_state(optimizer, state, *, reweight=False):
    if state is None:
        return optimizer.run().to_dict()
    initial = optimizer_initial_state(state)
    return optimizer.run(
        initial_selected_gates=initial["selected_gates"],
        initial_theta_params=initial["theta_params"],
        initial_weight_params=initial["weight_params"],
        initial_adapt_steps_completed=initial["adapt_steps_completed"],
        initial_optimizer_restart_state=initial["optimizer_restart_state"],
        preoptimize_initial_circuit=initial["optimizer_restart_state"] is None,
        reweight_continuation_at_target_beta=reweight,
    ).to_dict()


def extend_rank_weights(parent_mu, target_mu):
    old = np.array(parent_mu, dtype=float, copy=True)
    target = np.array(target_mu, dtype=float, copy=True)
    if target.size <= old.size or old.sum() <= 0 or target.sum() <= 0:
        raise ValueError("Rank continuation must increase rank with positive weights.")
    old /= old.sum()
    target /= target.sum()
    answer = np.r_[target[:old.size].sum()*old, target[old.size:]]
    return answer/answer.sum()


def parent_for(study, output, item, strategy, identity):
    if strategy == STRATEGIES[0]:
        return None
    bi = item["beta_index"] - int(strategy == STRATEGIES[1])
    ri = item["rank_index"] - int(strategy == STRATEGIES[2])
    return checked_load(cell_path(output, task(study, bi, ri))/"winner.json", identity)


def initial_from_parent(study, item, strategy, checkpoint):
    state = dict(checkpoint)
    # A new beta/rank starts a new RNG/rescue history. Identical interrupted
    # candidates, in contrast, restore their complete optimizer restart state.
    state.pop("optimizer_restart_state", None)
    if strategy == STRATEGIES[2]:
        optimizer, _ = make_optimizer(study, item)
        diagonal = np.real(np.diag(np.asarray(optimizer.H)))[np.asarray(optimizer.c_indices)]
        target = np.exp(-item["beta"]*(diagonal-diagonal.min()))
        probabilities = extend_rank_weights(checkpoint["mu"], target)
        state["weight_params"] = np.asarray(
            weight_parameters_from_mu(probabilities, "joint_spherical")).tolist()
    return state


def mixed_fidelity(states, probabilities, eigenvectors, target_probabilities):
    projected = eigenvectors.conj().T @ states
    weighted = np.sqrt(target_probabilities)[:, None]*projected
    sandwich = (weighted*probabilities) @ weighted.conj().T
    values = np.linalg.eigvalsh((sandwich+sandwich.conj().T)/2)
    return float(np.clip(np.sqrt(np.maximum(values, 0)).sum()**2, 0, 1))


def available_continuation_checkpoint(histories, requested):
    """Prefer an actual earlier state; never invent a pre-inheritance circuit."""
    histories = [list(history) for history in histories]
    try:
        return select_continuation_checkpoint(histories, requested)
    except ValueError:
        snapshots = [snapshot for history in histories for snapshot in history]
        if not snapshots:
            raise
        earliest = min(snapshots, key=lambda row: (row["adapt_iteration"], row["num_gates"]))
        record = json_adapt_snapshot(earliest)
        record.update(requested_adapt_iteration=requested, used_last_available_state=True,
                      checkpoint_selection="earliest_available_after_inherited_iteration")
        return record


def diagnostics(optimizer, result):
    initial = jnp.asarray(np.eye(optimizer.total_dim)[:, np.asarray(optimizer.c_indices)])
    states = np.asarray(apply_circuit_to_state_ensemble(
        initial, optimizer.selected_gates, jnp.asarray(result["theta_params"]),
        cutoff=optimizer.cutoff, num_sites=1,
        global_gate_builders=optimizer.global_gate_builders,
    ))
    gram_error = float(np.max(np.abs(states.conj().T @ states-np.eye(optimizer.m))))
    if gram_error > 1e-9:
        raise RuntimeError(f"Thermal branches lost orthogonality: {gram_error}")
    energies, eigenvectors = np.linalg.eigh(np.asarray(optimizer.H))
    probability = np.exp(-optimizer.beta*(energies-energies[0]))
    probability /= probability.sum()
    rank_probability = np.r_[probability[:optimizer.m]/probability[:optimizer.m].sum(),
                             np.zeros(len(probability)-optimizer.m)]
    gap = result["circuit_optimization_gap"]
    if gap < -1e-8:
        raise RuntimeError("Negative exact-rank variational gap in a unitary ensemble.")
    branch_energy = np.real(np.diag(states.conj().T @ np.asarray(optimizer.H) @ states))
    branch_order = np.argsort(branch_energy, kind="stable")
    # Exact eigenvectors are diagnostic only. At degeneracies use the whole
    # eigenspace, not the arbitrary orientation returned by a diagonalizer.
    overlaps = np.abs(eigenvectors.conj().T @ states[:, branch_order])**2
    state_fidelity = [float(overlaps[np.isclose(energies, energies[k], atol=1e-10, rtol=1e-10), k].sum())
                      for k in range(optimizer.m)]
    threshold = max(optimizer.rank_error_stop_ratio*max(0, result["rank_truncation_gap"]), 1e-10)
    return dict(
        gram_error=gram_error, met_rank_target=gap <= threshold,
        full_gibbs_fidelity=mixed_fidelity(states, np.asarray(result["mu"]), eigenvectors, probability),
        rank_gibbs_fidelity=mixed_fidelity(states, np.asarray(result["mu"]), eigenvectors, rank_probability),
        state_fidelities=state_fidelity,
        state_fidelity_convention="prepared_energy_order_exact_degenerate_eigenspace",
        branch_energies=branch_energy[branch_order].tolist(),
        unsorted_branch_energies=branch_energy.tolist(), branch_energy_order=branch_order.tolist(),
        exact_eigenvalues=energies.tolist(),
    )


def run_candidate(study, output, item, strategy, source_revision, inherited_iteration=10):
    started = time.perf_counter()
    continuation_enabled = getattr(study, 'strategy_profile', 'three_strategy') != 'fresh_only'
    if strategy not in strategies(item, study):
        raise ValueError("Unavailable continuation strategy.")
    identity = study.identity(source_revision)
    stem = strategy if inherited_iteration == 10 else f"{strategy}_iter{inherited_iteration}"
    destination = cell_path(output, item)/f"{stem}.json"
    if destination.exists():
        checked_load(destination, identity)
        return destination
    progress_file = destination.with_suffix(".progress.json")
    resumed = progress_file.exists()
    progress = checked_load(progress_file, identity) if resumed else dict(
        identity=identity, phase="main", histories=dict(main=[], extension=[]),
        current_state=None, elapsed_seconds=0.0, reported_result=None,
        inherited_actual_iteration=None,
    )
    if progress["phase"] not in {"main", "extension"}:
        raise ValueError("Unrecognized checkpoint phase.")
    elapsed_before = progress["elapsed_seconds"]
    parent = parent_for(study, output, item, strategy, identity)
    if progress["current_state"] is not None:
        state = progress["current_state"]
    elif parent is None:
        state = None
    else:
        checkpoint = ensure_parent_checkpoint(study, output, parent, inherited_iteration, source_revision)
        progress["inherited_actual_iteration"] = checkpoint["adapt_iteration"]
        state = initial_from_parent(study, item, strategy, checkpoint)
    target_file = shared_gate_target_path(cell_path(output, item), source_revision)

    def save_snapshot(snapshot):
        record = json_adapt_snapshot(snapshot)
        history = progress["histories"][progress["phase"]]
        iteration = record["adapt_iteration"]
        if continuation_enabled and (iteration <= 10 or iteration in DEFAULT_SECOND_LEVEL_CHECKPOINT_ITERATIONS):
            history[:] = [old for old in history if old["adapt_iteration"] != iteration]
            history.append(record)
        progress["current_state"] = record
        progress["elapsed_seconds"] = elapsed_before+time.perf_counter()-started
        atomic_json(progress_file, progress)

    optimizer, metadata = make_optimizer(study, item, progress_callback=save_snapshot,
        shared_gate_cap_provider=None, shared_gate_cap_publisher=None)
    if progress["phase"] == "main":
        result = run_state(optimizer, state, reweight=(
            state is not None and not resumed and strategy == STRATEGIES[1]))
        progress["diagnostics"] = diagnostics(optimizer, result)
        if hasattr(study, "additional_diagnostics"):
            progress["diagnostics"].update(study.additional_diagnostics(optimizer, result))
        progress["reported_result"] = result
        progress["current_state"] = reported_state_from_result(result)
        progress["current_state"]["optimizer_restart_state"] = optimizer.optimizer_restart_state()
        progress["phase"] = "extension"
        progress["elapsed_seconds"] = elapsed_before+time.perf_counter()-started
        atomic_json(progress_file, progress)
    result = progress["reported_result"]
    extension_result = progress.get("extension_result")
    if (continuation_enabled and procedure_b_extension_required(result, 10)
            and extension_result is None):
        last = progress["current_state"]
        extension, _ = make_optimizer(study, item,
            adapt_iters=max(0, 10-last["adapt_iteration"]),
            rank_error_stop_ratio=None, progress_rescue=False,
            progress_callback=save_snapshot,
        )
        extension_result = run_state(extension, last)
        progress["extension_result"] = extension_result
        progress["elapsed_seconds"] = elapsed_before+time.perf_counter()-started
        atomic_json(progress_file, progress)
    histories = list(progress["histories"].values())
    checkpoint, checkpoints = None, {}
    if continuation_enabled:
        checkpoint = available_continuation_checkpoint(histories, 10)
        checkpoint["mu"] = np.asarray(optimizer.probabilities(
            jnp.asarray(checkpoint["weight_params"]), jnp.asarray(checkpoint["theta_params"]))).tolist()
        checkpoints = {"10": checkpoint}
        for iteration in DEFAULT_SECOND_LEVEL_CHECKPOINT_ITERATIONS:
            saved = available_continuation_checkpoint(histories, iteration)
            if saved["adapt_iteration"] == iteration:
                saved["mu"] = np.asarray(optimizer.probabilities(
                    jnp.asarray(saved["weight_params"]), jnp.asarray(saved["theta_params"]))).tolist()
                checkpoints[str(iteration)] = saved
    row = dict(result)
    row.update(identity=identity, task=item, strategy=strategy, model_metadata=metadata,
               diagnostics=progress["diagnostics"], continuation_checkpoint=checkpoint,
               continuation_checkpoints=checkpoints, reported_state=reported_state_from_result(result),
               continuation_extension_result=extension_result,
               inherited_checkpoint_iteration=inherited_iteration if continuation_enabled else None,
               inherited_checkpoint_actual_iteration=progress["inherited_actual_iteration"],
               runtime_seconds=elapsed_before+time.perf_counter()-started,
               shared_gate_target=None,
               gate_synchronized_tournament=False,
               architecture_growth_policy="unbounded_independent_strategies_v1",
               winner_selection_metric=WINNER_SELECTION_METRIC)
    atomic_json(destination, row)
    print(f"{getattr(study, 'model_label', 'JCH')} m={item['rank']} beta={item['beta']:.8g} {strategy}: "
          f"F={row['free_energy']:.12g}, Ng={row['num_adapt_gates']}, "
          f"reason={row['stopping_reason']}", flush=True)
    return destination


def ensure_parent_checkpoint(study, output, parent, requested, source_revision):
    started = time.perf_counter()
    existing = parent["continuation_checkpoints"].get(str(requested))
    if existing is not None:
        return require_parent_checkpoint(existing, requested)
    if requested not in DEFAULT_SECOND_LEVEL_CHECKPOINT_ITERATIONS:
        raise ValueError("Unsupported deeper continuation checkpoint.")
    reject_parent_plateau(parent, requested)
    path = cell_path(output, parent["task"])/f"auxiliary_iter{requested}.json"
    identity = study.identity(source_revision)
    if path.exists():
        data = checked_load(path, identity)
        if data.get("complete"):
            return require_parent_checkpoint(data["checkpoint"], requested,
                reason=data.get("result", {}).get("stopping_reason"))
        initial = data["checkpoint"]
        elapsed_before = data.get("elapsed_seconds", 0.0)
    else:
        earlier = [state for key, state in parent["continuation_checkpoints"].items()
                   if int(key) < requested]
        for iteration in DEFAULT_SECOND_LEVEL_CHECKPOINT_ITERATIONS:
            if iteration >= requested:
                break
            auxiliary = cell_path(output, parent["task"])/f"auxiliary_iter{iteration}.json"
            if auxiliary.exists():
                saved = checked_load(auxiliary, identity)
                if saved.get("complete"):
                    earlier.append(require_parent_checkpoint(saved["checkpoint"], iteration,
                        reason=saved.get("result", {}).get("stopping_reason")))
        initial = max(earlier, key=lambda state: state["adapt_iteration"])
        elapsed_before = 0.0
    def save(snapshot):
        atomic_json(path, dict(identity=identity, complete=False,
                               elapsed_seconds=elapsed_before+time.perf_counter()-started,
                               checkpoint=json_adapt_snapshot(snapshot)))
    optimizer, _ = make_optimizer(study, parent["task"],
        adapt_iters=max(0, requested-initial["adapt_iteration"]),
        rank_error_stop_ratio=study.eta_rank, rank_error_stop_min_iterations=requested,
        progress_rescue=True, progress_callback=save)
    result = run_state(optimizer, initial)
    checkpoint = reported_state_from_result(result)
    checkpoint.update(mu=result["mu"], optimizer_restart_state=optimizer.optimizer_restart_state(),
                      requested_adapt_iteration=requested,
                      used_last_available_state=result["adapt_steps_completed"] != requested)
    atomic_json(path, dict(identity=identity, complete=True, checkpoint=checkpoint,
                           elapsed_seconds=elapsed_before+time.perf_counter()-started,
                           continuation_only=True, result=result))
    return require_parent_checkpoint(checkpoint, requested, reason=result["stopping_reason"])


def finalize_cell(study, output, item, source_revision):
    identity = study.identity(source_revision)
    path = cell_path(output, item)/"winner.json"
    if path.exists():
        return checked_load(path, identity)
    candidates = [checked_load(cell_path(output, item)/f"{name}.json", identity)
                  for name in strategies(item, study)]
    if (getattr(study, 'strategy_profile', 'three_strategy') != 'fresh_only'
            and initial_three_strategy_round_stalled(candidates)):
        for iteration in DEFAULT_SECOND_LEVEL_CHECKPOINT_ITERATIONS:
            added = []
            for strategy in strategies(item, study):
                if strategy == STRATEGIES[0]:
                    continue
                try:
                    candidate = run_candidate(study, output, item, strategy, source_revision, iteration)
                except ContinuationCheckpointUnavailable as error:
                    print(f"second-level {strategy} iteration-{iteration} unavailable: {error}",
                          flush=True)
                    continue
                added.append(checked_load(candidate, identity))
            candidates.extend(added)
            if len(added) != 2 or any(not is_algorithmic_stall(row) for row in added):
                break
    winner = dict(select_tournament_winner(candidates, STRATEGIES))
    winner["winning_strategy"] = winner["strategy"]
    winner["candidate_count"] = len(candidates)
    atomic_json(path, winner)
    return winner


def winners(study, output, source_revision):
    identity = study.identity(source_revision)
    rows = []
    for bi in range(study.beta_count):
        for ri in range(len(study.ranks)):
            path = cell_path(output, task(study, bi, ri))/"winner.json"
            if path.exists():
                rows.append(checked_load(path, identity))
    return rows


def thermal_values(energies, beta):
    energy = np.asarray(energies)
    weights = np.exp(-beta*(energy-energy[0]))
    probabilities = weights/weights.sum()
    average = float(probabilities @ energy)
    free = float(energy[0]-np.log(weights.sum())/beta)
    return free, average, float(beta*(average-free)), probabilities


def aggregate(study, output, source_revision, allow_partial=False):
    rows = winners(study, output, source_revision)
    if not allow_partial and len(rows) != study.beta_count*len(study.ranks):
        raise RuntimeError(f"Missing {study.beta_count*len(study.ranks)-len(rows)} finalized cells.")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    energies = np.linalg.eigvalsh(np.asarray(study.model()[0]))
    atomic_json(output/"analysis.json", dict(identity=study.identity(source_revision),
        eigenvalues=energies.tolist(), winners=rows, complete=len(rows)==study.beta_count*len(study.ranks)))
    with (output/"selected_results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        unit = getattr(study, "energy_unit", "g")
        writer.writerow(("beta_"+unit, "m", "delta_F_opt", "delta_F_trunc", "Ng", "strategy",
                         "met_target", "stopping_reason", "F_over_"+unit, "E_over_"+unit, "entropy",
                         "full_gibbs_fidelity", "rank_gibbs_fidelity", "runtime_seconds"))
        for row in rows:
            writer.writerow([row["beta"], row["m"], row["circuit_optimization_gap"],
                row["rank_truncation_gap"], row["num_adapt_gates"], row["winning_strategy"],
                row["diagnostics"]["met_rank_target"], row["stopping_reason"],
                row["free_energy"], row["energy"], row["entropy"],
                row["diagnostics"]["full_gibbs_fidelity"], row["diagnostics"]["rank_gibbs_fidelity"],
                row["runtime_seconds"]])
    from plot_jch_benchmark import write_plots
    write_plots(study, output, rows, energies)
    return output/"analysis.json"


def optional_gate_limit(value):
    """Accept an explicit null budget; zero remains a zero-gate control."""
    return None if str(value).strip().lower() == "none" else int(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run-candidate", "finalize-cell", "status", "aggregate"))
    parser.add_argument("--case", type=int, required=True, choices=range(4))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--total-excitation", type=int, default=3,
                        help="Conserved photon-plus-qubit excitation Q (default 3).")
    parser.add_argument("--boson-cutoff", type=int, default=4,
                        help="Local Fock dimension D (default 4); retains occupations 0,...,D-1.")
    parser.add_argument("--max-gates", type=optional_gate_limit, default=DEFAULT_MAX_GATES,
                        help="Physical gate cap (default: none); 'none' removes fixed gate and ADAPT-addition caps.")
    parser.add_argument("--allow-truncated-sector", action=argparse.BooleanOptionalAction,
                        default=False,
                        help="Explicitly permit D<Q+1 cutoff studies; the default requires a complete Q sector.")
    parser.add_argument("--beta-index", type=int)
    parser.add_argument("--rank-index", type=int)
    parser.add_argument("--strategy", choices=STRATEGIES)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--gate-selection", choices=("top_k_only", "gradient_only"),
                        default="top_k_only")
    parser.add_argument("--strategy-profile", choices=("three_strategy", "fresh_only"),
                        default="three_strategy")
    cli = parser.parse_args()
    study = Study(case=cli.case, total_excitation=cli.total_excitation,
                  boson_cutoff=cli.boson_cutoff,
                  max_gates=cli.max_gates,
                  candidate_selection_policy=cli.gate_selection,
                  strategy_profile=cli.strategy_profile,
                  allow_truncated_sector=cli.allow_truncated_sector,
                  restart_workers=int(os.environ.get("TEPID_CANDIDATE_RESTART_WORKERS", "4")))
    identity = study.identity(cli.source_revision)
    manifest = cli.output_dir/"run_manifest.json"
    if manifest.exists():
        checked_load(manifest, identity)
    else:
        atomic_json(manifest, dict(identity=identity))
    if cli.command == "status":
        rows = winners(study, cli.output_dir, cli.source_revision)
        print(json.dumps(dict(identity=identity, finalized_cells=len(rows),
                              total_cells=study.beta_count*len(study.ranks),
                              met_target=sum(row["diagnostics"]["met_rank_target"] for row in rows),
                              beta_g=list(study.betas())), indent=2))
    elif cli.command == "aggregate":
        print(aggregate(study, cli.output_dir, cli.source_revision, cli.allow_partial))
    else:
        if cli.beta_index is None or cli.rank_index is None:
            parser.error("Candidate/finalization commands require beta and rank indices.")
        item = task(study, cli.beta_index, cli.rank_index)
        if cli.command == "run-candidate":
            if cli.strategy is None:
                parser.error("run-candidate requires --strategy.")
            run_candidate(study, cli.output_dir, item, cli.strategy, cli.source_revision)
        else:
            finalize_cell(study, cli.output_dir, item, cli.source_revision)


if __name__ == "__main__":
    main()
