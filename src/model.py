"""Optimizer settings and warm starts for the main and extended scans."""

from layout import grid, root, strategies
import sys

sys.path.insert(0, str(root / "scripts"))
import numpy as np
import jax

jax.config.update("jax_enable_x64", True)
import tepid_ho_optimization as core
from tepid_models import build_components
from tepid_ho_ansatz import weight_parameters_from_mu
from tepid_pauli_fierz import pauli_fierz_model, reference_indices
from pf_reference_adaptive import ReferenceAdaptiveOptimizer


def forbidden(*args, **kwargs):
    raise RuntimeError("Exact target access from optimizer")


core.exact_thermal_from_matrix = core.rank_truncated_free_energy = forbidden


class PFStudy:
    restart_workers = 1
    coupling = 0.25
    omega = 1.0
    eta_rank = 0.1
    photon_cutoff = 32
    routine_gate_window = full_reopt_gate_interval = 10
    adaptive_routine_gtol = cache_routine_prefix = True
    near_rank_target_factor = 2.0
    adapt_iteration_limit = None

    def __init__(self, cap):
        self.max_gates = cap
        self._model = pauli_fierz_model(self.photon_cutoff, self.coupling, self.omega)

    def model(self):
        return self._model


def optimizer(t, strategy, save, tail=None):
    c = grid[t["name"]]
    common = dict(
        exact_compare=False,
        rank_error_reference=None if tail is not None else t["reference"],
        rank_error_stop_ratio=None if tail is not None else (0.1 if c["high"] else 0.01),
        rank_error_stop_floor=1e-4 if c["high"] else 1e-10,
        rank_error_stop_min_iterations=0,
        nonlinear_block_fallback=True,
        progress_rescue=True,
        equal_gate_count_rescue=True,
        measured_progress_tol=0.01,
        progress_rescue_window=5,
        progress_callback=save,
        max_adapt_gates=t["cap"],
        candidate_restart_workers=1,
        adapt_iters=tail,
    )
    if c["high"]:
        return ReferenceAdaptiveOptimizer(PFStudy(t["cap"]), t, common)
    model = c["model"]
    x = build_components(model, c["parameters"], t["rank"])
    seed = 42
    if model == "bh":
        seed = 93000 + 100 * t["ri"] + t["bi"]
    if model == "bkc_kerr":
        seed = 310000 + 1000 * t["bi"] + 10 * t["ri"] + strategies.index(strategy)
    return core.TEPIDGenericAdaptOptimizer(
        **common,
        cutoff_N=x.cutoff_N,
        beta=t["beta"],
        m=t["rank"],
        hamiltonian=x.hamiltonian,
        num_sites=x.num_sites,
        c_states=x.c_states,
        gate_pool=x.gate_pool,
        simulation_basis_states=x.simulation_basis_states,
        global_gate_builders=x.global_gate_builders,
        gate_native_costs=x.gate_native_costs,
        operator_evolution="materialized",
        lookahead_top_k=5,
        lookahead_workers=1,
        candidate_restarts=4,
        candidate_maxiter=500,
        bfgs_maxiter=500,
        grad_threshold=1e-8,
        routine_gate_window=10,
        full_reopt_gate_interval=10,
        adaptive_routine_gtol=True,
        cache_routine_prefix=True,
        seed=seed,
        weight_mode="joint_spherical",
        initial_weight_strategy="diagonal_boltzmann",
        insertion_escape=False,
        fallback_block=x.fallback_block,
    )


def mu(weights):
    p = np.sin(weights) ** 2
    return np.cumprod(np.r_[1.0, p]) * np.r_[np.cos(weights) ** 2, 1.0]


def start(opt, t, s, snap=None, resume=False):
    if snap is None:
        return {}
    weights = snap["weight_params"]
    restart = snap.get("optimizer_restart_state") if resume else None
    high = grid[t["name"]]["high"]
    if not resume:
        refs = list(map(int, opt.c_indices))
        if high:
            old = list(snap["refs"])
            order = reference_indices(32, 128, 1.0)
            refs = old + [int(i) for i in order if i not in old][: t["rank"] - len(old)]
            assert len(set(refs)) == len(refs) == t["rank"]
            restart = dict(pf_reference_indices=refs, pf_parent_warm_start=True)
        if s == strategies[2]:
            old = mu(weights)
            assert len(old) < len(refs)
            assert list(snap["refs"]) == refs[: len(old)], (s, t["cell"], snap["refs"], refs)
            diag = np.diag(np.asarray(opt.H)).real[refs]
            u = np.exp(-t["beta"] * (diag - diag.min()))
            u /= u.sum()
            prob = np.r_[u[: len(old)].sum() * old / old.sum(), u[len(old) :]]
            weights = np.asarray(weight_parameters_from_mu(prob, "joint_spherical")).tolist()
        else:
            assert list(snap["refs"]) == refs and s == strategies[1]
    return dict(
        initial_selected_gates=snap["selected_gates"],
        initial_theta_params=snap["theta_params"],
        initial_weight_params=weights,
        initial_adapt_steps_completed=snap["adapt_iteration"],
        initial_optimizer_restart_state=restart,
        preoptimize_initial_circuit=not resume,
        resume_at_adapt_boundary=resume and not (restart or {}).get("pf_finished_chunk"),
        reweight_continuation_at_target_beta=not resume and s == strategies[1],
    )
