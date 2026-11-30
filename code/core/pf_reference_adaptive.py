"""Reference-adaptive wrapper around Gloria's unchanged direct PF optimizer.

Import after adding the frozen upstream scripts and experiments to sys.path.
The upstream candidate tournament, gate pool, native costs and BFGS settings
are reused. Reference changes are a new, explicitly identified protocol.
"""
from __future__ import annotations

import copy

import jax.numpy as jnp
import numpy as np

from pf_reference_selection import select_references
from tepid_pauli_fierz import build_pf_optimizer, reference_indices
from tepid_ho_ansatz import apply_circuit_to_state_ensemble, weight_parameters_from_mu
from tepid_ho_ansatz import pool_tuples_to_specs
from tepid_ho_optimization import TEPIDResult


class ReferenceAdaptiveOptimizer:
    def __init__(self, study, item, overrides):
        self.study, self.item = study, item
        self.overrides = dict(overrides)
        self.base, self.metadata = build_pf_optimizer(study, item, **overrides)
        self.reference_updates = []
        self.reference_checks = []
        self.last_restart_state = None

    def __getattr__(self, name):
        return getattr(self.base, name)

    def optimizer_restart_state(self):
        native = self.last_restart_state or self.base.optimizer_restart_state()
        native = {k: v for k, v in native.items() if not k.startswith("pf_")}
        return dict(native,
                    pf_reference_indices=list(map(int, self.base.c_indices)),
                    pf_reference_updates=copy.deepcopy(self.reference_updates),
                    pf_reference_checks=copy.deepcopy(self.reference_checks),
                    pf_resume_boundary=False)

    def run(self, **kwargs):
        state = copy.deepcopy(kwargs)
        restart = state.get("initial_optimizer_restart_state") or {}
        refs = list(restart.get("pf_reference_indices", map(int, self.base.c_indices)))
        self.reference_updates = copy.deepcopy(restart.get("pf_reference_updates", []))
        self.reference_checks = copy.deepcopy(restart.get("pf_reference_checks", []))
        # Parent continuations reset search history and request warm optimization.
        if restart.get("pf_parent_warm_start"):
            state["preoptimize_initial_circuit"] = True
        if restart.get("pf_resume_boundary"):
            state["resume_at_adapt_boundary"] = True
        remaining = self.overrides.get("adapt_iters", self.study.adapt_iteration_limit)
        user_callback = self.overrides.get("progress_callback")
        resume_chunk_end = restart.get("pf_chunk_end")
        completed_chunk = restart.get("pf_finished_chunk")
        while True:
            chunk = 10 if remaining is None else min(10, remaining)
            start_step = int(state.get("initial_adapt_steps_completed") or 0)
            if resume_chunk_end is not None:
                chunk = min(chunk, max(0, resume_chunk_end-start_step))
            chunk_end = start_step+chunk
            controls = dict(self.overrides, adapt_iters=chunk, c_states=[(i,) for i in refs])

            def callback(snapshot):
                if snapshot.get("restart_boundary") not in {"before_adapt_decision", "before_final_optimization"}:
                    return
                snapshot = dict(snapshot)
                snapshot["optimizer_restart_state"] = dict(
                    snapshot["optimizer_restart_state"],
                    pf_reference_indices=refs,
                    pf_reference_updates=copy.deepcopy(self.reference_updates),
                    pf_reference_checks=copy.deepcopy(self.reference_checks),
                    pf_chunk_end=chunk_end,
                    pf_resume_boundary=True)
                if user_callback is not None:
                    user_callback(snapshot)

            controls["progress_callback"] = callback
            self.base, _ = build_pf_optimizer(self.study, self.item, **controls)
            if completed_chunk is None:
                result = self.base.run(**state)
                self.last_restart_state = self.base.optimizer_restart_state()
            else:
                result = TEPIDResult(**completed_chunk)
                self.base.selected_gates = pool_tuples_to_specs(result.selected_gates, 1)
                self.last_restart_state = restart
            # Save the fully optimized chunk before measuring alternative branches.
            # A restart reuses it rather than repeating the final BFGS pass.
            if user_callback is not None:
                user_callback(dict(adapt_iteration=result.adapt_steps_completed,
                    num_gates=result.num_adapt_gates, energy=result.energy,
                    entropy=result.entropy, free_energy=result.free_energy,
                    selected_gates=self.base.selected_gates,
                    theta_params=result.theta_params, weight_params=result.weight_params,
                    optimizer_restart_state=dict(self.optimizer_restart_state(),
                        pf_finished_chunk=result.to_dict(), pf_chunk_end=chunk_end)))
            recovered_empty_chunk = resume_chunk_end is not None and chunk == 0
            resume_chunk_end = None
            completed_chunk = None
            used = result.adapt_steps_completed - start_step
            if remaining is not None:
                remaining = max(0, remaining - used)
            initial = jnp.eye(self.base.total_dim, dtype=jnp.complex128)
            frame = np.asarray(apply_circuit_to_state_ensemble(initial,
                self.base.selected_gates, jnp.asarray(result.theta_params),
                cutoff=self.base.cutoff, num_sites=1,
                global_gate_builders=self.base.global_gate_builders))
            h_frame = np.asarray(self.base.H) @ frame
            energies = np.real(np.sum(frame.conj()*h_frame, axis=0))
            if np.max(np.abs(frame.conj().T @ frame - np.eye(len(frame)))) > 1e-9:
                raise ValueError("Reference frame lost orthonormality.")
            if abs(np.asarray(result.mu) @ energies[refs] - result.energy) > 1e-9:
                raise ValueError("Reference energy replay failed.")
            decision = select_references(energies, refs, self.item["beta"])
            decision.update(adapt_iteration=result.adapt_steps_completed,
                            native_gates=result.num_adapt_gates,
                            references_before=refs.copy())
            self.reference_checks.append(decision)
            state = dict(initial_selected_gates=result.selected_gates,
                         initial_theta_params=result.theta_params,
                         initial_weight_params=result.weight_params,
                         initial_adapt_steps_completed=result.adapt_steps_completed,
                         initial_optimizer_restart_state=self.optimizer_restart_state(),
                         preoptimize_initial_circuit=False,
                         resume_at_adapt_boundary=False)
            if decision["accepted"]:
                if decision["accepted_profiled_free_energy"] > result.free_energy + 1e-9:
                    raise ValueError("Reference proposal raised physical free energy.")
                self.reference_updates.append(decision)
                refs = decision["references"]
                state.update(initial_weight_params=np.asarray(weight_parameters_from_mu(
                    decision["probabilities"], "joint_spherical")).tolist(),
                    initial_optimizer_restart_state=None,
                    preoptimize_initial_circuit=True)
                print(f"Reference update at Ng={result.num_adapt_gates}: "
                      f"{decision['removed']} -> {decision['added']}, "
                      f"DeltaF={decision['accepted_profiled_free_energy']-result.free_energy:.6g}",
                      flush=True)
                # With an exhausted continuation budget, optimize the changed
                # references at fixed architecture before returning the state.
                continue
            if remaining == 0 or result.stopping_reason != "maximum_adapt_iterations":
                return result
            if used == 0 and not recovered_empty_chunk:
                raise RuntimeError("Reference-adaptive loop made no progress.")


def parent_initial_state(study, item, strategy, checkpoint):
    """Gloria's continuation weights, with explicit reference identity retained."""
    from jaynes_cummings_hubbard import STRATEGIES, extend_rank_weights
    saved = checkpoint.get("optimizer_restart_state") or {}
    refs = list(saved["pf_reference_indices"])
    state = copy.deepcopy(checkpoint)
    state.pop("optimizer_restart_state", None)
    if strategy == STRATEGIES[2]:
        if item["rank"] <= len(refs):
            raise ValueError("Rank continuation must increase rank.")
        # Retain inherited branches and append unused configurations in the same
        # uncoupled diagonal order used by Gloria. No exact-level ordering enters.
        ordering = reference_indices(study.photon_cutoff, 4*study.photon_cutoff, study.omega)
        refs += [i for i in ordering if i not in refs][:item["rank"]-len(refs)]
        h = np.asarray(study.model()[0])
        diagonal = np.real(np.diag(h))[refs]
        target = np.exp(-item["beta"]*(diagonal-diagonal.min()))
        p = extend_rank_weights(checkpoint["mu"], target)
        state["weight_params"] = np.asarray(weight_parameters_from_mu(p, "joint_spherical")).tolist()
    if len(refs) != item["rank"]:
        raise ValueError("Continuation reference count does not match rank.")
    state["optimizer_restart_state"] = dict(pf_reference_indices=refs,
                                            pf_parent_warm_start=True)
    return state
