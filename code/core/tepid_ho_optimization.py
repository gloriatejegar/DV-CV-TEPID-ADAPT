"""
tepid_ho_optimization.py

Global-rank TEPID-style state-ensemble ADAPT optimizer.

Reference state:

    rho_m = sum_{k=0}^{m-1} mu_k |c_k><c_k|,

with one independent global probability mu_k per retained computational basis
state |c_k>. This is not a product distribution over sites.

Cost:

    F(mu, theta) = Tr[V_A(theta) rho_m V_A(theta)^dagger H]
                   - beta^{-1} S(mu),

where S(mu) = -sum_k mu_k log(mu_k).

The numerical core evolves the retained state vectors rather than materializing
the density matrix. Thermal weights may be optimized jointly (softmax or the
original TEPID hyperspherical coordinates), eliminated conditionally through
their exact Boltzmann solution, or profiled together with a Ritz rotation that
diagonalizes the Hamiltonian inside the circuit-prepared rank-m subspace.
"""

from __future__ import annotations

import copy
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, asdict
from itertools import count
from typing import Callable, Mapping, Optional, Sequence

import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import minimize

from tepid_ho_ansatz import (
    GateSpec,
    MATRIX_FREE_GATE_NAMES,
    apply_circuit_to_state_ensemble,
    canonical_weight_mode,
    c_states_to_indices,
    default_c_states_energy_shells,
    default_c_states_first_mode,
    entropy_from_mu,
    initial_state_ensemble_from_indices,
    mu_from_weight_parameters,
    pool_tuples_to_specs,
    softmax_mu,
    zero_parameter_gate_tangents,
    weight_parameters_from_mu,
)
from gate_pools import generate_gate_pool
from tepid_ho_hamiltonian import (
    HarmonicOscillatorSpec,
    exact_thermal_from_matrix,
    harmonic_oscillator_hamiltonian,
    rank_truncated_free_energy,
)
from tepid_sector import matrix_storage_name

jax.config.update("jax_enable_x64", True)

DEFAULT_MAX_ADAPT_GATES = None
LATTICE_SCAN_WEIGHT_MODE = "joint_spherical"
LATTICE_SCAN_RANK_ERROR_RATIO = 0.01
LATTICE_SCAN_RANK_ERROR_FLOOR = 1e-10
OPTIMIZATION_COUNT_UNIT = "pool_operations"
PROGRESS_RESCUE_STOPPING_POLICY = "best_equal_pool_operation_rate_v3"
UNIVERSAL_BFGS_MAXITER = 500
UNIVERSAL_BFGS_GTOL = 1e-10


def canonical_initial_weight_strategy(strategy: str) -> str:
    """Return the canonical name for a thermal-probability initialization."""
    key = str(strategy).strip().lower().replace("-", "_")
    aliases = {
        "appendix_e": "diagonal_boltzmann",
        "appendix_e_diagonal_boltzmann": "diagonal_boltzmann",
        "equal": "equal_probability",
    }
    key = aliases.get(key, key)
    if key not in {"diagonal_boltzmann", "equal_probability"}:
        raise ValueError(
            "initial_weight_strategy must be 'diagonal_boltzmann' or "
            "'equal_probability'."
        )
    return key


def canonical_objective_compilation(mode: str) -> str:
    """Return the canonical objective-compilation strategy.

    ``full_jit`` compiles each complete value-and-gradient objective as one
    XLA executable.  ``segmented`` leaves the outer autodiff function eager so
    that JAX dispatches its lower-level primitives and matrix-free control-flow
    kernels separately.  The latter preserves the objective and derivatives
    while avoiding oversized LLVM modules for long sparse circuits.
    """
    key = str(mode).strip().lower().replace("-", "_")
    aliases = {
        "jit": "full_jit",
        "eager": "segmented",
        "unfused": "segmented",
    }
    key = aliases.get(key, key)
    if key not in {"full_jit", "segmented"}:
        raise ValueError(
            "objective_compilation must be 'full_jit' or 'segmented'."
        )
    return key


@dataclass
class TEPIDResult:
    seed: int
    stopping_reason: str
    cutoff_N: int
    cutoff: int
    m: int
    beta: float
    omega: float
    hbar: float
    num_sites: int
    total_dim: int
    c_state_strategy: str
    c_states: list
    c_indices: list
    pool: list
    num_adapt_gates: int
    num_pool_operators: int
    optimization_count_unit: str
    rescue_comparison_unit: str
    selected_gates: list
    selected_gate_parameters: list
    theta_params: list
    weight_mode: str
    weight_params: list
    logits: list
    mu: list
    state_representation: str
    hamiltonian_storage: str
    operator_evolution: str
    objective_compilation: str
    energy: float
    entropy: float
    free_energy: float
    grad_norm: float
    bfgs_nit: int
    initial_weight_strategy: str
    initial_mu: list
    initial_weight_free_energy: float
    exact_energy: float | None
    exact_entropy: float | None
    exact_free_energy: float | None
    abs_free_energy_error: float | None
    prepared_state_energies: list | None
    exact_low_energy_eigenvalues: list | None
    state_energy_abs_errors: list | None
    state_energy_relative_errors: list | None
    adapt_steps_completed: int
    max_adapt_gates: int | None
    exact_rank_m_free_energy: float | None
    circuit_optimization_gap: float | None
    rank_truncation_gap: float | None
    rank_error_stop_ratio: float | None
    rank_error_stop_floor: float
    rank_error_stop_min_iterations: int
    rank_error_stop_threshold: float | None
    rank_error_reference_source: str | None
    screening_gradient_method: str
    candidate_screening_scope: str
    candidate_selection_policy: str
    lookahead_workers: int
    candidate_restart_workers: int
    frozen_seed_parameter_count: int
    seed_unfreeze_interval: int
    final_seed_joint_optimization: bool
    equal_gate_count_rescue: bool
    progress_rescue: bool
    progress_rescue_window: int
    progress_rescue_min_fraction: float
    progress_rescue_cooldown: int
    progress_rescue_stall_patience: int
    progress_rescue_target_ratio: float
    progress_rescue_stopping_policy: str
    progress_rescue_history: list
    shared_gate_cap_observed: int | None
    optimization_counters: dict

    def to_dict(self) -> dict:
        return asdict(self)


class TEPIDGenericAdaptOptimizer:
    """Original-style global-rank TEPID optimizer for a finite-dimensional H."""

    def __init__(
        self,
        cutoff_N: int,
        beta: float,
        hamiltonian: Optional[jnp.ndarray] = None,
        hamiltonian_builder: Optional[Callable[..., jnp.ndarray]] = None,
        m: Optional[int] = None,
        c_states: Optional[Sequence[Sequence[int]]] = None,
        c_state_strategy: str = "energy_shells",
        hbar: float = 1.0,
        omega: float = 1.0,
        num_sites: int = 1,
        gate_pool: Optional[Sequence[tuple[str, Sequence[int], int]]] = None,
        periodic_pool: bool = True,
        adapt_iters: int | None = None,
        max_adapt_gates: int | None = DEFAULT_MAX_ADAPT_GATES,
        grad_threshold: float = 1e-10,
        lookahead_top_k: Optional[int] = None,
        lookahead_workers: int = 4,
        candidate_restart_workers: int = 4,
        candidate_maxiter: int = UNIVERSAL_BFGS_MAXITER,
        candidate_gtol: float = 1e-6,
        candidate_improvement_threshold: float = 1e-10,
        bfgs_maxiter: int = UNIVERSAL_BFGS_MAXITER,
        bfgs_gtol: float = 1e-10,
        routine_gate_window: int = 10,
        full_reopt_gate_interval: int = 10,
        adaptive_routine_gtol: bool = True,
        cache_routine_prefix: bool = True,
        near_rank_target_factor: float = 2.0,
        seed: int = 42,
        exact_compare: bool = True,
        exact_subspace_indices: Optional[Sequence[int]] = None,
        simulation_basis_states: Optional[Sequence[Sequence[int]]] = None,
        weight_mode: str = "joint_softmax",
        initial_weight_strategy: str = "diagonal_boltzmann",
        candidate_restarts: int = 4,
        candidate_init_amp: float = 0.05,
        symmetry_trigger: float = 1e-6,
        insertion_escape: bool = False,
        insertion_top_k: int = 8,
        insertion_cooldown: int = 5,
        insertion_recent_positions: int = 10,
        selection_rule: str = "raw_gradient",
        disjoint_batch_size: int = 1,
        adapt_objective: str = "thermal",
        adapt_beta: float | None = None,
        global_gate_builders: Optional[dict[str, Callable]] = None,
        gate_native_costs: Optional[Mapping[str, int]] = None,
        skip_redundant_diagonal_appends: bool = False,
        operator_evolution: str = "auto",
        objective_compilation: str = "full_jit",
        rank_error_stop_ratio: float | None = None,
        rank_error_stop_floor: float = 1e-10,
        rank_error_reference: Optional[dict[str, float | str]] = None,
        rank_error_stop_min_iterations: int = 0,
        screening_gradient_method: str = "autodiff",
        screening_finite_difference_step: float = 1e-6,
        progress_callback: Optional[Callable[[dict], None]] = None,
        shared_gate_cap_provider: Optional[Callable[[], int | None]] = None,
        shared_gate_cap_publisher: Optional[Callable[[int], None]] = None,
        nonlinear_block_fallback: bool = True,
        fallback_block: Optional[
            Sequence[GateSpec | tuple[str, Sequence[int], int]]
        ] = None,
        progress_rescue: bool = False,
        progress_rescue_window: int = 5,
        progress_rescue_min_fraction: float = 0.01,
        progress_rescue_cooldown: int = 10,
        progress_rescue_stall_patience: int = 3,
        progress_rescue_target_ratio: float | None = None,
        equal_gate_count_rescue: bool = False,
        candidate_selection_policy: str = "top_k_only",
    ):
        if beta <= 0:
            raise ValueError("beta must be > 0.")
        if cutoff_N < 0:
            raise ValueError("cutoff_N must be >= 0.")
        if num_sites < 1:
            raise ValueError("num_sites must be >= 1.")
        if omega <= 0 or hbar <= 0:
            raise ValueError("omega and hbar must be > 0.")

        self.spec = HarmonicOscillatorSpec(
            cutoff_N=cutoff_N,
            omega=omega,
            hbar=hbar,
            num_sites=num_sites,
        )
        self.cutoff = self.spec.cutoff
        self.num_sites = int(num_sites)
        self.total_dim = self.cutoff ** self.num_sites
        self.beta = float(beta)
        self.weight_mode = canonical_weight_mode(weight_mode)
        self.initial_weight_strategy_request = canonical_initial_weight_strategy(
            initial_weight_strategy
        )
        if (
            self.initial_weight_strategy_request == "equal_probability"
            and self.weight_mode in {"profiled", "ritz_profiled"}
        ):
            raise ValueError(
                "Equal initial probabilities require a joint weight mode; "
                "profiled modes determine probabilities from the energies."
            )

        if c_states is not None and m is not None and int(m) != len(c_states):
            raise ValueError("If both m and c_states are provided, m must equal len(c_states).")

        if c_states is None:
            # Default rank: keep one local ladder if m is omitted, but m is global.
            self.m = min(self.cutoff, self.total_dim) if m is None else int(m)
            if self.m < 1 or self.m > self.total_dim:
                raise ValueError(f"m must satisfy 1 <= m <= total_dim={self.total_dim}.")

            self.c_state_strategy = str(c_state_strategy)
            if self.c_state_strategy == "energy_shells":
                self.c_states = default_c_states_energy_shells(
                    m=self.m,
                    cutoff=self.cutoff,
                    num_sites=self.num_sites,
                )
            elif self.c_state_strategy == "first_mode":
                self.c_states = default_c_states_first_mode(
                    m=self.m,
                    cutoff=self.cutoff,
                    num_sites=self.num_sites,
                )
            else:
                raise ValueError(
                    "Unknown c_state_strategy. Use 'energy_shells' or 'first_mode', "
                    "or pass explicit c_states."
                )
        else:
            self.c_states = [tuple(int(x) for x in state) for state in c_states]
            self.m = len(self.c_states)
            self.c_state_strategy = "explicit"

        self.c_indices = c_states_to_indices(
            self.c_states,
            cutoff=self.cutoff,
            num_sites=self.num_sites,
        )

        if hamiltonian is not None and hamiltonian_builder is not None:
            raise ValueError("Pass either hamiltonian or hamiltonian_builder, not both.")
        if hamiltonian is not None:
            H = (
                hamiltonian
                if matrix_storage_name(hamiltonian) == "bcoo"
                else jnp.array(hamiltonian, dtype=jnp.complex128)
            )
        elif hamiltonian_builder is not None:
            H = hamiltonian_builder(
                cutoff=self.cutoff,
                num_sites=self.num_sites,
                omega=omega,
                hbar=hbar,
            )
        else:
            H = harmonic_oscillator_hamiltonian(
                self.cutoff,
                self.num_sites,
                omega=omega,
                hbar=hbar,
            )

        self.full_total_dim = self.total_dim
        self.simulation_subspace_indices: tuple[int, ...] | None = None
        self.exact_subspace_indices = None

        if simulation_basis_states is not None:
            if exact_subspace_indices is not None:
                raise ValueError(
                    "Pass simulation_basis_states for an already reduced H or "
                    "exact_subspace_indices for a full H, not both."
                )
            simulation_states = [
                tuple(int(number) for number in state)
                for state in simulation_basis_states
            ]
            simulation_full_indices = np.asarray(
                c_states_to_indices(
                    simulation_states,
                    cutoff=self.cutoff,
                    num_sites=self.num_sites,
                ),
                dtype=int,
            )
            if H.shape != (len(simulation_states), len(simulation_states)):
                raise ValueError(
                    f"Reduced Hamiltonian shape {H.shape} does not match "
                    f"simulation basis dimension {len(simulation_states)}."
                )
            self.simulation_subspace_indices = tuple(
                int(index) for index in simulation_full_indices
            )
            position = {
                int(full_index): subspace_position
                for subspace_position, full_index in enumerate(
                    simulation_full_indices
                )
            }
            original_c_indices = [int(index) for index in np.asarray(self.c_indices)]
            if any(index not in position for index in original_c_indices):
                raise ValueError(
                    "Every c_state must lie inside simulation_basis_states."
                )
            self.c_indices = jnp.asarray(
                [position[index] for index in original_c_indices],
                dtype=jnp.int32,
            )
            self.total_dim = len(simulation_states)
            self.H = H
        else:
            if H.shape != (self.total_dim, self.total_dim):
                raise ValueError(
                    f"Hamiltonian shape {H.shape} does not match total dimension "
                    f"{(self.total_dim, self.total_dim)}."
                )
            self.H = H

        if gate_pool is None:
            gate_pool = generate_gate_pool(num_modes=self.num_sites, periodic=periodic_pool)
        self.pool = pool_tuples_to_specs(gate_pool, num_sites=self.num_sites)
        self.gate_native_costs = {str(name).upper(): int(cost)
                                 for name, cost in (gate_native_costs or {}).items()}
        if any(int(cost) != cost or cost < 1 for cost in (gate_native_costs or {}).values()):
            raise ValueError("Native gate costs must be positive integers.")
        if set(self.gate_native_costs)-{g.name for g in self.pool}:
            raise ValueError("Native costs must name gates in the pool.")
        if not self.pool:
            raise ValueError("The generated gate_pool is empty. Edit gate_pools.py or check num_sites.")
        self.global_gate_builders = {
            str(name).upper(): builder
            for name, builder in (global_gate_builders or {}).items()
        }
        unknown_global = set(self.global_gate_builders) - {
            gate.name for gate in self.pool
        }
        if unknown_global:
            raise ValueError(
                "Global gate builders must correspond to pool entries; "
                f"unmatched={sorted(unknown_global)}."
            )

        self.selected_gates: list[GateSpec] = []
        # Runtime-only optimization trajectory.  Entries intentionally retain
        # the GateSpec objects and parameter arrays needed to reconstruct the
        # mixed state after each ADAPT step.  They are converted to a compact,
        # JSON-safe diagnostic by the experiment runner.
        self.adapt_history: list[dict] = []
        self._prior_progress_history: list[dict] = []
        self._prior_circuit_history: list[dict] = []
        self._screening_base_states_cache: jnp.ndarray | None = None
        self._run_last_progress_rescue_step = 0
        self._run_rescue_rearm_step = -1
        self._run_ordinary_additions_since_rescue = 0
        self._run_consecutive_ordinary_rescue_wins = 0
        self._run_consecutive_failed_progress_rescues = 0
        self._run_progress_rescue_history: list[dict] = []
        self._last_optimization_quality: dict | None = None
        self.adapt_iters = None if adapt_iters is None else int(adapt_iters)
        if self.adapt_iters is not None and self.adapt_iters < 0:
            raise ValueError("adapt_iters must be >= 0.")
        self.max_adapt_gates = (
            None if max_adapt_gates is None else int(max_adapt_gates)
        )
        if self.max_adapt_gates is not None and self.max_adapt_gates < 0:
            raise ValueError("max_adapt_gates must be >= 0 when supplied.")
        self.rank_error_stop_ratio = (
            None
            if rank_error_stop_ratio is None
            else float(rank_error_stop_ratio)
        )
        self.rank_error_stop_floor = float(rank_error_stop_floor)
        self.rank_error_stop_min_iterations = int(
            rank_error_stop_min_iterations
        )
        self.rank_error_reference = (
            None if rank_error_reference is None else dict(rank_error_reference)
        )
        if (
            self.rank_error_stop_ratio is not None
            and self.rank_error_stop_ratio < 0
        ):
            raise ValueError("rank_error_stop_ratio must be >= 0 when supplied.")
        if self.rank_error_stop_floor < 0:
            raise ValueError("rank_error_stop_floor must be >= 0.")
        if self.rank_error_stop_min_iterations < 0:
            raise ValueError(
                "rank_error_stop_min_iterations must be >= 0."
            )
        gradient_key = str(screening_gradient_method).strip().lower()
        if gradient_key not in {"autodiff", "analytic"}:
            raise ValueError(
                "screening_gradient_method must be 'autodiff' or 'analytic'."
            )
        self.screening_gradient_method = gradient_key
        self.screening_finite_difference_step = float(
            screening_finite_difference_step
        )
        if self.screening_finite_difference_step <= 0:
            raise ValueError("screening_finite_difference_step must be > 0.")
        self.progress_callback = progress_callback
        self.shared_gate_cap_provider = shared_gate_cap_provider
        self.shared_gate_cap_publisher = shared_gate_cap_publisher
        self.nonlinear_block_fallback = bool(nonlinear_block_fallback)
        self.equal_gate_count_rescue = bool(equal_gate_count_rescue)
        self.progress_rescue = bool(progress_rescue)
        self.progress_rescue_window = int(progress_rescue_window)
        self.progress_rescue_min_fraction = float(progress_rescue_min_fraction)
        self.progress_rescue_cooldown = int(progress_rescue_cooldown)
        self.progress_rescue_stall_patience = int(
            progress_rescue_stall_patience
        )
        self.progress_rescue_target_ratio = float(
            self.rank_error_stop_ratio
            if progress_rescue_target_ratio is None
            and self.rank_error_stop_ratio is not None
            else (
                0.1
                if progress_rescue_target_ratio is None
                else progress_rescue_target_ratio
            )
        )
        if self.progress_rescue_window < 1:
            raise ValueError("progress_rescue_window must be >= 1.")
        if not 0.0 < self.progress_rescue_min_fraction < 1.0:
            raise ValueError("progress_rescue_min_fraction must be in (0, 1).")
        if self.progress_rescue_cooldown < 0:
            raise ValueError("progress_rescue_cooldown must be >= 0.")
        if self.progress_rescue_stall_patience < 1:
            raise ValueError("progress_rescue_stall_patience must be >= 1.")
        if self.progress_rescue_target_ratio < 0.0:
            raise ValueError("progress_rescue_target_ratio must be >= 0.")
        if (
            self.progress_rescue
            and self.rank_error_stop_ratio is not None
            and not np.isclose(
                self.progress_rescue_target_ratio,
                self.rank_error_stop_ratio,
                rtol=0.0,
                atol=1e-15,
            )
        ):
            raise ValueError(
                "progress_rescue_target_ratio must match "
                "rank_error_stop_ratio so rescue and stopping use the same "
                "rank-aware target."
            )
        if fallback_block is None:
            self.fallback_block = None
        else:
            fallback_tuples = [
                gate.as_tuple() if isinstance(gate, GateSpec) else gate
                for gate in fallback_block
            ]
            self.fallback_block = pool_tuples_to_specs(
                fallback_tuples, self.num_sites
            )
            pool_entries = {
                (gate.name, tuple(gate.modes), gate.num_params)
                for gate in self.pool
            }
            missing_fallback_gates = [
                gate.as_tuple()
                for gate in self.fallback_block
                if (gate.name, tuple(gate.modes), gate.num_params)
                not in pool_entries
            ]
            if missing_fallback_gates:
                raise ValueError(
                    "Every fallback-block gate must belong to the operator "
                    f"pool; missing={missing_fallback_gates}."
                )
            if not self.fallback_block:
                raise ValueError("fallback_block must not be empty when supplied.")
        if self.rank_error_reference is not None:
            required = {"rank_m_free_energy", "full_free_energy", "source"}
            missing = required - set(self.rank_error_reference)
            if missing:
                raise ValueError(
                    "rank_error_reference is missing required entries: "
                    f"{sorted(missing)}."
                )
            rank_m_reference = float(
                self.rank_error_reference["rank_m_free_energy"]
            )
            full_reference = float(self.rank_error_reference["full_free_energy"])
            if not np.isfinite(rank_m_reference) or not np.isfinite(full_reference):
                raise ValueError("Rank-error reference free energies must be finite.")
            if rank_m_reference + 1e-10 < full_reference:
                raise ValueError(
                    "rank_m_free_energy must not be below full_free_energy."
                )
            self.rank_error_reference["rank_m_free_energy"] = rank_m_reference
            self.rank_error_reference["full_free_energy"] = full_reference
            self.rank_error_reference["source"] = str(
                self.rank_error_reference["source"]
            )
        self.grad_threshold = float(grad_threshold)
        self.lookahead_top_k = (
            None if lookahead_top_k is None else int(lookahead_top_k)
        )
        self.lookahead_workers = int(lookahead_workers)
        self.candidate_restart_workers = int(candidate_restart_workers)
        self.candidate_selection_policy = str(candidate_selection_policy).strip().lower()
        if self.candidate_selection_policy not in {"top_k_only", "gradient_only"}:
            raise ValueError("candidate_selection_policy must be top_k_only or gradient_only.")
        self.candidate_screening_scope = (
            "none" if self.candidate_selection_policy == "gradient_only" else "new_gate_only"
        )
        self.candidate_maxiter = int(candidate_maxiter)
        # Legacy gtol arguments remain accepted for callers that construct
        # this optimizer directly. Every BFGS invocation uses the same
        # fixed tolerance computed by _bfgs_gradient_tolerance instead.
        self.candidate_gtol = float(candidate_gtol)
        self.candidate_improvement_threshold = float(
            candidate_improvement_threshold
        )
        if self.lookahead_top_k is not None and self.lookahead_top_k < 1:
            raise ValueError("lookahead_top_k must be >= 1.")
        if self.lookahead_workers < 1:
            raise ValueError("lookahead_workers must be >= 1.")
        if self.candidate_restart_workers < 1:
            raise ValueError("candidate_restart_workers must be >= 1.")
        if self.candidate_maxiter < 1:
            raise ValueError("candidate_maxiter must be >= 1.")
        if self.candidate_gtol <= 0:
            raise ValueError("candidate_gtol must be > 0.")
        if self.candidate_improvement_threshold < 0:
            raise ValueError("candidate_improvement_threshold must be >= 0.")
        self.bfgs_maxiter = int(bfgs_maxiter)
        self.bfgs_gtol = float(bfgs_gtol)
        self.routine_gate_window = int(routine_gate_window)
        self.full_reopt_gate_interval = int(full_reopt_gate_interval)
        self.adaptive_routine_gtol = bool(adaptive_routine_gtol)
        self.cache_routine_prefix = bool(cache_routine_prefix)
        self.near_rank_target_factor = float(near_rank_target_factor)
        if self.routine_gate_window < 0 or self.full_reopt_gate_interval < 0:
            raise ValueError("Routine gate window and full interval must be nonnegative.")
        if not np.isfinite(self.near_rank_target_factor) or self.near_rank_target_factor < 1:
            raise ValueError("near_rank_target_factor must be finite and >= 1.")
        if self.bfgs_gtol <= 0 or not np.isfinite(self.bfgs_gtol):
            raise ValueError("bfgs_gtol must be finite and > 0.")
        self.seed = int(seed)
        self.candidate_restarts = int(candidate_restarts)
        self.candidate_init_amp = float(candidate_init_amp)
        self.symmetry_trigger = float(symmetry_trigger)
        self.insertion_escape = bool(insertion_escape)
        self.insertion_top_k = int(insertion_top_k)
        self.insertion_cooldown = int(insertion_cooldown)
        self.insertion_recent_positions = int(insertion_recent_positions)
        self.selection_rule = str(selection_rule).strip().lower().replace("-", "_")
        if self.selection_rule not in {"raw_gradient", "natural_gradient"}:
            raise ValueError(
                "selection_rule must be 'raw_gradient' or 'natural_gradient'."
            )
        self.skip_redundant_diagonal_appends = bool(
            skip_redundant_diagonal_appends
        )
        self.disjoint_batch_size = int(disjoint_batch_size)
        if self.disjoint_batch_size < 1:
            raise ValueError("disjoint_batch_size must be >= 1.")
        self.adapt_objective = (
            str(adapt_objective).strip().lower().replace("-", "_")
        )
        if self.adapt_objective not in {"thermal", "state_average"}:
            raise ValueError(
                "adapt_objective must be 'thermal' or 'state_average'."
            )
        if self.adapt_objective == "state_average" and adapt_beta is not None:
            raise ValueError(
                "adapt_beta is not used by the state_average objective."
            )
        self.adapt_beta = (
            self.beta if adapt_beta is None else float(adapt_beta)
        )
        if self.adapt_beta <= 0:
            raise ValueError("adapt_beta must be > 0.")
        self._candidate_rng = np.random.default_rng(self.seed + 104729)
        self.optimization_counters = {
            "pool_gradient_evaluations": 0,
            "candidate_value_gradient_evaluations": 0,
            "ordinary_gate_selection_nanoseconds": 0,
            "gradient_only_gate_selections": 0,
            "block_value_gradient_evaluations": 0,
            "insertion_gradient_evaluations": 0,
            "insertion_value_gradient_evaluations": 0,
            "insertion_acceptances": 0,
            "recoverable_insertion_runtime_failures": 0,
            "global_value_gradient_evaluations": 0,
            "routine_window_optimizations": 0,
            "periodic_full_optimizations": 0,
            "near_target_full_optimizations": 0,
            "cached_routine_prefix_optimizations": 0,
            "progress_rescue_triggers": 0,
            "progress_rescue_confirmation_full_optimizations": 0,
            "progress_rescue_block_acceptances": 0,
            "progress_rescue_insertion_acceptances": 0,
            "progress_rescue_no_improvement": 0,
            "progress_rescue_max_consecutive_failures": 0,
            "persistent_progress_plateau_stops": 0,
            "progress_rescue_rate_plateau_stops": 0,
            "progress_rescue_rate_accelerations": 0,
            "progress_rescue_inconclusive_comparisons": 0,
            "progress_rescue_branch_quality_retries": 0,
            "parallel_candidate_screening_batches": 0,
            "parallel_candidate_restart_batches": 0,
            "cached_candidate_base_state_uses": 0,
            "frozen_seed_global_optimizations": 0,
            "periodic_seed_unfreeze_optimizations": 0,
            "equal_gate_rescue_comparisons": 0,
            "equal_gate_rescue_block_wins": 0,
            "equal_gate_rescue_ordinary_wins": 0,
        }
        if self.candidate_restarts < 1:
            raise ValueError("candidate_restarts must be >= 1.")
        if self.candidate_init_amp <= 0 or self.symmetry_trigger <= 0:
            raise ValueError("candidate_init_amp and symmetry_trigger must be > 0.")
        if self.insertion_top_k < 1:
            raise ValueError("insertion_top_k must be >= 1.")
        if self.insertion_escape:
            raise ValueError(
                "Automatic insertion escape is not part of the top-k-plus-block "
                "protocol; use the explicit insertion diagnostic helper instead."
            )
        if self.insertion_cooldown < 1 or self.insertion_recent_positions < 1:
            raise ValueError("insertion cooldown and recent positions must be >= 1.")
        if self.progress_rescue:
            if self.lookahead_top_k is None:
                raise ValueError(
                    "progress_rescue requires finite-angle look-ahead screening."
                )
            if self.rank_error_stop_ratio is None:
                raise ValueError(
                    "progress_rescue requires rank-error stopping diagnostics."
                )
            if not self.nonlinear_block_fallback:
                raise ValueError(
                    "progress_rescue requires the structured block rescue."
                )
        self.exact_compare = bool(exact_compare)
        if (
            self.rank_error_stop_ratio is not None
            and not self.exact_compare
            and self.rank_error_reference is None
        ):
            raise ValueError(
                "rank-error stopping requires exact_compare=True or an external "
                "rank_error_reference."
            )
        if exact_subspace_indices is not None:
            exact_indices = np.asarray(exact_subspace_indices, dtype=int).ravel()
            if exact_indices.size == 0:
                raise ValueError("exact_subspace_indices cannot be empty.")
            if len(np.unique(exact_indices)) != exact_indices.size:
                raise ValueError("exact_subspace_indices contains duplicates.")
            if np.any(exact_indices < 0) or np.any(exact_indices >= self.total_dim):
                raise ValueError(
                    "exact_subspace_indices contains an index outside the full Hilbert space."
                )
            self.exact_subspace_indices = jnp.asarray(
                exact_indices,
                dtype=jnp.int32,
            )
            self.simulation_subspace_indices = tuple(
                int(index) for index in exact_indices
            )
            subspace_indexer = jnp.asarray(exact_indices, dtype=jnp.int32)
            self.H = self.H[jnp.ix_(subspace_indexer, subspace_indexer)]
            position = {
                int(full_index): subspace_position
                for subspace_position, full_index in enumerate(exact_indices)
            }
            original_c_indices = [int(index) for index in np.asarray(self.c_indices)]
            if any(index not in position for index in original_c_indices):
                raise ValueError("Every c_state must lie inside exact_subspace_indices.")
            self.c_indices = jnp.asarray(
                [position[index] for index in original_c_indices],
                dtype=jnp.int32,
            )
            self.total_dim = len(exact_indices)

        evolution_key = (
            str(operator_evolution).strip().lower().replace("-", "_")
        )
        if evolution_key not in {"auto", "materialized", "matrix_free"}:
            raise ValueError(
                "operator_evolution must be 'auto', 'materialized', or "
                "'matrix_free'."
            )
        unsupported_matrix_free = sorted(
            {
                gate.name
                for gate in self.pool
                if gate.name not in MATRIX_FREE_GATE_NAMES
                or gate.name in self.global_gate_builders
            }
        )
        if evolution_key == "matrix_free" and unsupported_matrix_free:
            raise ValueError(
                "Sparse matrix-free evolution is unavailable for pool gates "
                f"{unsupported_matrix_free}. Use operator_evolution='materialized'."
            )
        self.operator_evolution = (
            "matrix_free"
            if evolution_key == "auto"
            and matrix_storage_name(self.H) == "bcoo"
            and not unsupported_matrix_free
            else "materialized" if evolution_key == "auto" else evolution_key
        )
        self.objective_compilation = canonical_objective_compilation(
            objective_compilation
        )

    def _value_and_grad(self, objective: Callable) -> Callable:
        """Build the configured value-and-gradient evaluator.

        The segmented path intentionally omits only the *outer* ``jax.jit``.
        JAX still differentiates the same function and compiles individual
        primitives and internal ``lax`` loops.  This keeps large matrix-free
        circuits out of a single LLVM object without changing the numerical
        cost function or gradient definition.
        """
        transformed = jax.value_and_grad(objective)
        if getattr(self, "objective_compilation", "full_jit") == "full_jit":
            return jax.jit(transformed)
        return transformed

    def state_ensemble(self, theta_params: jnp.ndarray) -> jnp.ndarray:
        states0 = initial_state_ensemble_from_indices(
            self.c_indices, self.total_dim
        )
        return apply_circuit_to_state_ensemble(
            states0,
            self.selected_gates,
            theta_params,
            self.cutoff,
            self.num_sites,
            subspace_indices=self.simulation_subspace_indices,
            global_gate_builders=self.global_gate_builders,
            evolution_mode=self.operator_evolution,
        )

    def rotated_seed_energies(self, theta_params: jnp.ndarray) -> jnp.ndarray:
        states = self.state_ensemble(theta_params)
        h_states = self.H @ states
        return jnp.real(jnp.sum(jnp.conj(states) * h_states, axis=0))

    def projected_hamiltonian(self, theta_params: jnp.ndarray) -> jnp.ndarray:
        """Hamiltonian projected into the circuit-prepared rank-m subspace."""
        states = self.state_ensemble(theta_params)
        projected = jnp.conj(states.T) @ (self.H @ states)
        # Symmetrization suppresses roundoff-level anti-Hermitian components
        # before differentiable diagonalization.
        return 0.5 * (projected + jnp.conj(projected.T))

    def ritz_energies(self, theta_params: jnp.ndarray) -> jnp.ndarray:
        """Ordered Ritz values of the prepared subspace Hamiltonian."""
        return jnp.linalg.eigvalsh(self.projected_hamiltonian(theta_params))

    def ritz_state_ensemble(self, theta_params: jnp.ndarray) -> jnp.ndarray:
        """Correlated references rotated into projected-Hamiltonian eigenstates."""
        states = self.state_ensemble(theta_params)
        _, coefficients = jnp.linalg.eigh(
            self.projected_hamiltonian(theta_params)
        )
        return states @ coefficients

    def prepared_state_variances(
        self,
        theta_params: jnp.ndarray,
    ) -> jnp.ndarray:
        """Return one stable Schrodinger-residual norm per prepared branch.

        For a normalized branch |psi_k>, this evaluates

        ||(H-<H>_k)|psi_k>||^2 = <H^2>_k - <H>_k^2.

        The residual-norm form avoids subtracting two nearly equal floating
        point numbers in noiseless simulation. It is mathematically the same
        scalar energy variance that a quantum device can estimate from H^2
        and H expectation values. Ritz-profiled calculations use correlated
        Ritz branches; other weight modes use the directly rotated seeds.
        """
        states = (
            self.ritz_state_ensemble(theta_params)
            if self.weight_mode == "ritz_profiled"
            else self.state_ensemble(theta_params)
        )
        h_states = self.H @ states
        energies = jnp.real(jnp.sum(jnp.conj(states) * h_states, axis=0))
        residuals = h_states - states * energies[jnp.newaxis, :]
        return jnp.real(jnp.sum(jnp.conj(residuals) * residuals, axis=0))

    def weighted_prepared_variance(
        self,
        weight_params: jnp.ndarray,
        theta_params: jnp.ndarray,
    ) -> jnp.ndarray:
        """Thermally weighted sum of branch energy variances."""
        probabilities = self.probabilities(weight_params, theta_params)
        return jnp.sum(
            probabilities * self.prepared_state_variances(theta_params)
        )

    def probabilities(
        self,
        weight_params: jnp.ndarray,
        theta_params: jnp.ndarray,
    ) -> jnp.ndarray:
        if self.weight_mode == "profiled":
            seed_energies = self.rotated_seed_energies(theta_params)
            return jax.nn.softmax(-self.beta * seed_energies)
        if self.weight_mode == "ritz_profiled":
            return jax.nn.softmax(-self.beta * self.ritz_energies(theta_params))
        return mu_from_weight_parameters(weight_params, self.weight_mode)

    def density_matrix(
        self,
        weight_params: jnp.ndarray,
        theta_params: jnp.ndarray,
    ) -> jnp.ndarray:
        """Materialize rho only for diagnostics, never for optimization."""
        states = (
            self.ritz_state_ensemble(theta_params)
            if self.weight_mode == "ritz_profiled"
            else self.state_ensemble(theta_params)
        )
        mu = self.probabilities(weight_params, theta_params)
        return (states * mu[jnp.newaxis, :]) @ jnp.conj(states.T)

    def prepared_state_energies(self, theta_params: jnp.ndarray) -> np.ndarray:
        """Energy expectations of the retained states after the ADAPT circuit.

        The energies are sorted before comparison because a variational
        unitary may permute the retained computational reference states.
        """
        energies = (
            self.ritz_energies(theta_params)
            if self.weight_mode == "ritz_profiled"
            else self.rotated_seed_energies(theta_params)
        )
        return np.sort(np.asarray(energies, dtype=float))

    def energy_entropy_free_energy(
        self,
        weight_params: jnp.ndarray,
        theta_params: jnp.ndarray,
    ):
        energies = (
            self.ritz_energies(theta_params)
            if self.weight_mode == "ritz_profiled"
            else self.rotated_seed_energies(theta_params)
        )
        if self.weight_mode in {"profiled", "ritz_profiled"}:
            scaled = -self.beta * energies
            shift = jnp.max(scaled)
            log_partition = shift + jnp.log(jnp.sum(jnp.exp(scaled - shift)))
            mu = jax.nn.softmax(scaled)
            free_energy = -log_partition / self.beta
        else:
            mu = mu_from_weight_parameters(weight_params, self.weight_mode)
            free_energy = None
        energy = jnp.sum(mu * energies)
        entropy = entropy_from_mu(mu)
        if free_energy is None:
            free_energy = energy - entropy / self.beta
        return energy, entropy, free_energy

    def free_energy(
        self,
        weight_params: jnp.ndarray,
        theta_params: jnp.ndarray,
    ) -> jnp.ndarray:
        return self.energy_entropy_free_energy(weight_params, theta_params)[2]

    def adapt_probabilities(
        self,
        weight_params: jnp.ndarray,
        theta_params: jnp.ndarray,
    ) -> jnp.ndarray:
        """Branch weights used while constructing the adaptive circuit.

        The final variational optimization always uses the physical thermal
        probabilities.  A flatter construction distribution can nevertheless
        keep low-weight excited branches visible to the operator selector.
        """
        if self.adapt_objective == "state_average":
            return jnp.full((self.m,), 1.0 / self.m, dtype=jnp.float64)
        if self.adapt_beta == self.beta:
            return self.probabilities(weight_params, theta_params)
        energies = (
            self.ritz_energies(theta_params)
            if self.weight_mode == "ritz_profiled"
            else self.rotated_seed_energies(theta_params)
        )
        return jax.nn.softmax(-self.adapt_beta * energies)

    def adapt_objective_value(
        self,
        weight_params: jnp.ndarray,
        theta_params: jnp.ndarray,
    ) -> jnp.ndarray:
        """Objective used for ADAPT selection and circuit construction.

        ``thermal`` at the physical beta exactly reproduces the historical
        behavior.  A smaller ``adapt_beta`` gives a tempered projected free
        energy, while ``state_average`` minimizes the equal-weight mean branch
        energy (the Ky Fan/SSVQE-style subspace objective).
        """
        if self.adapt_objective == "thermal" and self.adapt_beta == self.beta:
            return self.free_energy(weight_params, theta_params)
        energies = (
            self.ritz_energies(theta_params)
            if self.weight_mode == "ritz_profiled"
            else self.rotated_seed_energies(theta_params)
        )
        if self.adapt_objective == "state_average":
            return jnp.mean(energies)
        scaled = -self.adapt_beta * energies
        shift = jnp.max(scaled)
        log_partition = shift + jnp.log(jnp.sum(jnp.exp(scaled - shift)))
        return -log_partition / self.adapt_beta

    def _adapt_objective_from_states(
        self,
        weight_params: jnp.ndarray,
        states: jnp.ndarray,
    ) -> jnp.ndarray:
        """Evaluate the ADAPT objective from an already evolved ensemble.

        Candidate screening freezes every existing gate.  Reusing the evolved
        ensemble is therefore mathematically identical to replaying the fixed
        circuit for every objective evaluation, while avoiding that repeated
        work.  The implementation mirrors :meth:`adapt_objective_value` for
        every supported weight mode and construction objective.
        """
        h_states = self.H @ states
        if self.weight_mode == "ritz_profiled":
            projected = jnp.conj(states.T) @ h_states
            projected = 0.5 * (projected + jnp.conj(projected.T))
            energies = jnp.linalg.eigvalsh(projected)
        else:
            energies = jnp.real(
                jnp.sum(jnp.conj(states) * h_states, axis=0)
            )

        if self.adapt_objective == "state_average":
            return jnp.mean(energies)
        if self.adapt_beta != self.beta:
            scaled = -self.adapt_beta * energies
            shift = jnp.max(scaled)
            log_partition = shift + jnp.log(
                jnp.sum(jnp.exp(scaled - shift))
            )
            return -log_partition / self.adapt_beta
        if self.weight_mode in {"profiled", "ritz_profiled"}:
            scaled = -self.beta * energies
            shift = jnp.max(scaled)
            log_partition = shift + jnp.log(
                jnp.sum(jnp.exp(scaled - shift))
            )
            return -log_partition / self.beta

        mu = mu_from_weight_parameters(weight_params, self.weight_mode)
        energy = jnp.sum(mu * energies)
        return energy - entropy_from_mu(mu) / self.beta

    @staticmethod
    def _gate_parameter_offset(
        gates: Sequence[GateSpec],
        position: int,
    ) -> int:
        """Flat-theta offset immediately before ``gates[position]``."""
        if position < 0 or position > len(gates):
            raise ValueError(
                f"Gate insertion position must lie in [0, {len(gates)}], "
                f"got {position}."
            )
        return int(sum(gate.num_params for gate in gates[:position]))

    @classmethod
    def _theta_with_inserted_gate(
        cls,
        theta_params: jnp.ndarray,
        old_gates: Sequence[GateSpec],
        candidate: GateSpec,
        position: int,
        new_params: jnp.ndarray,
    ) -> jnp.ndarray:
        """Insert one gate's parameters without disturbing existing gates."""
        offset = cls._gate_parameter_offset(old_gates, position)
        if int(new_params.size) != candidate.num_params:
            raise ValueError(
                f"Candidate {candidate.as_tuple()} requires "
                f"{candidate.num_params} parameter(s), got {int(new_params.size)}."
            )
        return jnp.concatenate(
            [theta_params[:offset], new_params, theta_params[offset:]]
        )

    def candidate_gradient(
        self,
        weight_params: jnp.ndarray,
        theta_params: jnp.ndarray,
        candidate: GateSpec,
        position: int | None = None,
        cached_base_states: jnp.ndarray | None = None,
    ) -> float:
        """Gradient norm for a zero-parameter candidate at one circuit position."""
        old_selected = self.selected_gates
        if cached_base_states is None and position is None:
            cached_base_states = self._screening_base_states_cache
        insertion_position = (
            len(old_selected) if position is None else int(position)
        )
        self._gate_parameter_offset(old_selected, insertion_position)
        if insertion_position == len(old_selected):
            self.optimization_counters["pool_gradient_evaluations"] += 1
        else:
            self.optimization_counters["insertion_gradient_evaluations"] += 1
        if (
            self.screening_gradient_method == "analytic"
            and insertion_position == len(old_selected)
            and candidate.name in MATRIX_FREE_GATE_NAMES
        ):
            states = (
                self.state_ensemble(theta_params)
                if cached_base_states is None
                else cached_base_states
            )
            tangents = zero_parameter_gate_tangents(
                states,
                candidate,
                self.cutoff,
                self.num_sites,
                subspace_indices=self.simulation_subspace_indices,
            )
            if self.weight_mode == "ritz_profiled":
                projected = 0.5 * (
                    jnp.conj(states.T) @ (self.H @ states)
                    + jnp.conj((self.H @ states).T) @ states
                )
                _, coefficients = jnp.linalg.eigh(projected)
                states = states @ coefficients
                tangents = jnp.einsum("drp,rk->dkp", tangents, coefficients)
            h_states = self.H @ states
            probabilities = self.adapt_probabilities(weight_params, theta_params)
            derivatives = 2.0 * jnp.real(
                jnp.einsum("dk,dkp->kp", jnp.conj(h_states), tangents)
            )
            gradient = jnp.sum(probabilities[:, jnp.newaxis] * derivatives, axis=0)
            return float(jnp.linalg.norm(gradient))

        self.selected_gates = (
            old_selected[:insertion_position]
            + [candidate]
            + old_selected[insertion_position:]
        )

        try:
            def loss_with_candidate(new_params):
                if (
                    cached_base_states is not None
                    and insertion_position == len(old_selected)
                ):
                    trial_states = apply_circuit_to_state_ensemble(
                        cached_base_states,
                        [candidate],
                        new_params,
                        self.cutoff,
                        self.num_sites,
                        subspace_indices=self.simulation_subspace_indices,
                        global_gate_builders=self.global_gate_builders,
                        evolution_mode=self.operator_evolution,
                    )
                    return self._adapt_objective_from_states(
                        weight_params, trial_states
                    )
                trial_theta = self._theta_with_inserted_gate(
                    theta_params,
                    old_selected,
                    candidate,
                    insertion_position,
                    new_params,
                )
                return self.adapt_objective_value(weight_params, trial_theta)

            new0 = jnp.zeros(candidate.num_params, dtype=jnp.float64)
            if self.screening_gradient_method == "autodiff":
                grad = jax.grad(loss_with_candidate)(new0)
            else:
                step = self.screening_finite_difference_step
                components = []
                for parameter in range(candidate.num_params):
                    displacement = np.zeros(candidate.num_params, dtype=float)
                    displacement[parameter] = step
                    forward = loss_with_candidate(jnp.asarray(displacement))
                    backward = loss_with_candidate(jnp.asarray(-displacement))
                    components.append((forward - backward) / (2.0 * step))
                grad = jnp.asarray(components, dtype=jnp.float64)
            return float(jnp.linalg.norm(grad))
        finally:
            self.selected_gates = old_selected

    def candidate_gradient_and_natural_score(
        self,
        weight_params: jnp.ndarray,
        theta_params: jnp.ndarray,
        candidate: GateSpec,
        cached_base_states: jnp.ndarray | None = None,
    ) -> tuple[float, float]:
        """Return raw and Fubini--Study-normalized append scores.

        A raw derivative changes if a generator is multiplied by an arbitrary
        constant.  The natural score ``sqrt(g^T G^+ g)`` removes that scale
        through the pullback Fubini--Study metric ``G`` of the candidate's
        tangent vectors.  For the Ritz objective, the metric is evaluated in
        the current Ritz basis and thermally weighted.  A pseudoinverse safely
        removes null parameters (for example the beam-splitter phase at zero
        mixing angle).
        """
        old_selected = self.selected_gates
        if cached_base_states is None:
            cached_base_states = self._screening_base_states_cache
        insertion_position = len(old_selected)
        self.optimization_counters["pool_gradient_evaluations"] += 1
        self.selected_gates = old_selected + [candidate]

        try:
            def loss_with_candidate(new_params):
                if cached_base_states is not None:
                    states = apply_circuit_to_state_ensemble(
                        cached_base_states,
                        [candidate],
                        new_params,
                        self.cutoff,
                        self.num_sites,
                        subspace_indices=self.simulation_subspace_indices,
                        global_gate_builders=self.global_gate_builders,
                        evolution_mode=self.operator_evolution,
                    )
                    return self._adapt_objective_from_states(
                        weight_params, states
                    )
                trial_theta = self._theta_with_inserted_gate(
                    theta_params,
                    old_selected,
                    candidate,
                    insertion_position,
                    new_params,
                )
                return self.adapt_objective_value(weight_params, trial_theta)

            def states_with_candidate(new_params):
                if cached_base_states is not None:
                    return apply_circuit_to_state_ensemble(
                        cached_base_states,
                        [candidate],
                        new_params,
                        self.cutoff,
                        self.num_sites,
                        subspace_indices=self.simulation_subspace_indices,
                        global_gate_builders=self.global_gate_builders,
                        evolution_mode=self.operator_evolution,
                    )
                trial_theta = self._theta_with_inserted_gate(
                    theta_params,
                    old_selected,
                    candidate,
                    insertion_position,
                    new_params,
                )
                return self.state_ensemble(trial_theta)

            new0 = jnp.zeros(candidate.num_params, dtype=jnp.float64)
            trial_theta0 = self._theta_with_inserted_gate(
                theta_params,
                old_selected,
                candidate,
                insertion_position,
                new0,
            )
            gradient = jax.grad(loss_with_candidate)(new0)
            seed_states = states_with_candidate(new0)
            state_jacobian = jax.jacfwd(states_with_candidate)(new0)

            if self.weight_mode == "ritz_profiled":
                if cached_base_states is None:
                    projected = self.projected_hamiltonian(trial_theta0)
                else:
                    projected = jnp.conj(seed_states.T) @ (
                        self.H @ seed_states
                    )
                    projected = 0.5 * (
                        projected + jnp.conj(projected.T)
                    )
                _, coefficients = jnp.linalg.eigh(projected)
            else:
                coefficients = jnp.eye(self.m, dtype=jnp.complex128)
            states = seed_states @ coefficients
            tangents = jnp.einsum(
                "dmp,mk->dkp", state_jacobian, coefficients
            )
            if self.adapt_objective == "state_average":
                probabilities = jnp.full(
                    (self.m,), 1.0 / self.m, dtype=jnp.float64
                )
            elif self.adapt_beta != self.beta:
                projected_states = seed_states @ coefficients
                projected_energies = jnp.real(
                    jnp.sum(
                        jnp.conj(projected_states)
                        * (self.H @ projected_states),
                        axis=0,
                    )
                )
                probabilities = jax.nn.softmax(
                    -self.adapt_beta * projected_energies
                )
            elif self.weight_mode in {"profiled", "ritz_profiled"}:
                projected_states = seed_states @ coefficients
                projected_energies = jnp.real(
                    jnp.sum(
                        jnp.conj(projected_states)
                        * (self.H @ projected_states),
                        axis=0,
                    )
                )
                probabilities = jax.nn.softmax(-self.beta * projected_energies)
            else:
                probabilities = mu_from_weight_parameters(
                    weight_params, self.weight_mode
                )

            first = jnp.einsum(
                "k,dka,dkb->ab",
                probabilities,
                jnp.conj(tangents),
                tangents,
            )
            overlaps = jnp.einsum(
                "dk,dka->ka", jnp.conj(states), tangents
            )
            gauge = jnp.einsum(
                "k,ka,kb->ab",
                probabilities,
                jnp.conj(overlaps),
                overlaps,
            )
            metric = np.asarray(jnp.real(first - gauge), dtype=float)
            metric = 0.5 * (metric + metric.T)
            eigenvalues, eigenvectors = np.linalg.eigh(metric)
            scale = max(1.0, float(np.max(np.abs(eigenvalues))))
            retained = eigenvalues > 1e-10 * scale
            inverse = np.zeros_like(eigenvalues)
            inverse[retained] = 1.0 / eigenvalues[retained]
            metric_pinv = (eigenvectors * inverse) @ eigenvectors.T
            gradient_np = np.asarray(gradient, dtype=float)
            natural_squared = float(gradient_np @ metric_pinv @ gradient_np)
            return (
                float(np.linalg.norm(gradient_np)),
                float(np.sqrt(max(0.0, natural_squared))),
            )
        finally:
            self.selected_gates = old_selected

    @staticmethod
    def _disjoint_batch_indices(
        pool: Sequence[GateSpec],
        scores: Sequence[float],
        first_index: int,
        batch_size: int,
        threshold: float,
    ) -> list[int]:
        """Greedily pack high-score gates whose mode supports do not overlap."""
        chosen = [int(first_index)]
        occupied = set(pool[int(first_index)].modes)
        for index in np.argsort(np.asarray(scores, dtype=float))[::-1]:
            index = int(index)
            if index == int(first_index) or len(chosen) >= int(batch_size):
                continue
            if float(scores[index]) < float(threshold):
                continue
            support = set(pool[index].modes)
            if occupied.isdisjoint(support):
                chosen.append(index)
                occupied.update(support)
        return chosen

    def _is_redundant_number_diagonal_append(self, candidate: GateSpec) -> bool:
        """Return whether an appended R/K/CK can be merged exactly.

        Number rotations, Kerr gates, and cross-Kerr gates all commute.  They
        also commute through operations on disjoint modes.  If an identical
        generator is not separated by an operation touching its support, an
        appended copy changes only the written parameterization: its angle can
        be added to the earlier copy.  Skipping it prevents unfinished
        classical reoptimization from making ADAPT pay repeatedly for the same
        physical gate.
        """
        if not self.skip_redundant_diagonal_appends:
            return False
        diagonal_names = {"R", "K", "CK"}
        if candidate.name not in diagonal_names:
            return False
        token = (candidate.name, tuple(candidate.modes))
        support = set(candidate.modes)
        for existing in reversed(self.selected_gates):
            if existing.name in diagonal_names:
                if (existing.name, tuple(existing.modes)) == token:
                    return True
                continue
            existing_support = set(existing.modes)
            if not existing_support or not support.isdisjoint(existing_support):
                break
        return False

    def locally_optimize_candidate(
        self,
        weight_params: jnp.ndarray,
        theta_params: jnp.ndarray,
        candidate: GateSpec,
        init_amplitude: float | None = None,
        position: int | None = None,
        restart_perturbations: Optional[Sequence[np.ndarray]] = None,
        cached_base_states: jnp.ndarray | None = None,
    ) -> tuple[np.ndarray, float, int]:
        """Optimize an appended candidate locally or screen an insertion globally.

        Joint weight parameters are held fixed during screening. Profiled
        weights (and the Ritz rotation, when requested) are recomputed at each
        trial point, so the screening objective is consistently the free energy.

        Ordinary look-ahead appends use ``position=None`` and vary only the new
        gate parameters; all existing circuit parameters remain fixed.  The
        alternative-position insertion rescue supplies an explicit position and
        retains its established full-circuit screening behavior.
        """
        old_selected = self.selected_gates
        if cached_base_states is None and position is None:
            cached_base_states = self._screening_base_states_cache
        insertion_position = (
            len(old_selected) if position is None else int(position)
        )
        self._gate_parameter_offset(old_selected, insertion_position)
        append_base_states = None
        if position is None:
            append_base_states = (
                self.state_ensemble(
                    jnp.asarray(theta_params, dtype=jnp.float64)
                )
                if cached_base_states is None
                else cached_base_states
            )
        self.selected_gates = (
            old_selected[:insertion_position]
            + [candidate]
            + old_selected[insertion_position:]
        )
        restart_amplitude = (
            self.candidate_init_amp
            if init_amplitude is None
            else float(init_amplitude)
        )

        optimize_existing = position is not None

        try:
            if optimize_existing:
                identity_start = np.asarray(
                    self._theta_with_inserted_gate(
                        theta_params,
                        old_selected,
                        candidate,
                        insertion_position,
                        jnp.zeros(candidate.num_params, dtype=jnp.float64),
                    ),
                    dtype=float,
                )

                def candidate_free_energy(screen_params):
                    return self.adapt_objective_value(weight_params, screen_params)

                def assemble_trial_theta(screen_params):
                    return np.asarray(screen_params, dtype=float)
            else:
                fixed_theta = jnp.asarray(theta_params, dtype=jnp.float64)
                base_states = append_base_states
                identity_start = np.zeros(candidate.num_params, dtype=float)

                def candidate_free_energy(screen_params):
                    trial_states = apply_circuit_to_state_ensemble(
                        base_states,
                        [candidate],
                        jnp.asarray(screen_params, dtype=jnp.float64),
                        self.cutoff,
                        self.num_sites,
                        subspace_indices=self.simulation_subspace_indices,
                        global_gate_builders=self.global_gate_builders,
                        evolution_mode=self.operator_evolution,
                    )
                    return self._adapt_objective_from_states(
                        weight_params, trial_states
                    )

                def assemble_trial_theta(screen_params):
                    return np.concatenate(
                        [
                            np.asarray(theta_params, dtype=float),
                            np.asarray(screen_params, dtype=float),
                        ]
                    )

            value_and_grad = self._value_and_grad(candidate_free_energy)

            evaluation_counter = (
                "candidate_value_gradient_evaluations"
                if insertion_position == len(old_selected)
                else "insertion_value_gradient_evaluations"
            )

            def evaluate_value_and_grad(x):
                value, grad = value_and_grad(jnp.asarray(x, dtype=jnp.float64))
                return float(value), np.asarray(grad, dtype=float)

            def fun_and_grad(x):
                self.optimization_counters[evaluation_counter] += 1
                return evaluate_value_and_grad(x)

            free_energy0, _ = fun_and_grad(identity_start)
            starts = [identity_start]
            if restart_perturbations is None:
                perturbations = [
                    self._candidate_rng.uniform(
                        -restart_amplitude,
                        restart_amplitude,
                        size=identity_start.size,
                    )
                    for _ in range(self.candidate_restarts - 1)
                ]
            else:
                perturbations = [
                    np.asarray(perturbation, dtype=float)
                    for perturbation in restart_perturbations
                ]
                if len(perturbations) != self.candidate_restarts - 1:
                    raise ValueError(
                        "restart_perturbations must contain exactly "
                        "candidate_restarts - 1 vectors."
                    )
                if any(
                    perturbation.shape != identity_start.shape
                    for perturbation in perturbations
                ):
                    raise ValueError(
                        "Every candidate restart perturbation must match the "
                        "candidate theta-vector shape."
                    )
            starts.extend(identity_start + perturbation for perturbation in perturbations)

            def minimize_from_start(start):
                local_evaluations = 0

                def local_fun_and_grad(x):
                    nonlocal local_evaluations
                    local_evaluations += 1
                    return evaluate_value_and_grad(x)

                result = minimize(
                    fun=local_fun_and_grad,
                    x0=start,
                    jac=True,
                    method="BFGS",
                    options={
                        "maxiter": self.candidate_maxiter,
                        "gtol": self._bfgs_gradient_tolerance(),
                        "disp": False,
                    },
                )
                return result, local_evaluations

            restart_workers = min(self.candidate_restart_workers, len(starts))
            parallel_restarts = not optimize_existing and restart_workers > 1
            if parallel_restarts:
                with ThreadPoolExecutor(
                    max_workers=restart_workers,
                    thread_name_prefix="tepid-candidate-restart",
                ) as executor:
                    restart_results = list(executor.map(minimize_from_start, starts))
                self.optimization_counters[
                    "parallel_candidate_restart_batches"
                ] += 1
            else:
                restart_results = [minimize_from_start(start) for start in starts]

            best_x = identity_start
            best_free_energy = float(free_energy0)
            total_nit = 0
            for result, local_evaluations in restart_results:
                self.optimization_counters[evaluation_counter] += int(
                    local_evaluations
                )
                total_nit += int(getattr(result, "nit", 0))
                if np.isfinite(result.fun) and float(result.fun) < best_free_energy:
                    best_x = np.asarray(result.x, dtype=float)
                    best_free_energy = float(result.fun)
            return assemble_trial_theta(best_x), best_free_energy, total_nit
        finally:
            self.selected_gates = old_selected

    def _screen_lookahead_candidates(
        self,
        weight_params: jnp.ndarray,
        theta_params: jnp.ndarray,
        candidate_indices: Sequence[int],
        *,
        init_amplitude: float,
        cached_base_states: jnp.ndarray | None = None,
    ) -> list[tuple[int, GateSpec, np.ndarray, float, int]]:
        """Locally optimize shortlisted candidates in deterministic order.

        The candidate gates are screened sequentially.  For each candidate,
        the identity start and randomized starts run concurrently up to
        ``candidate_restart_workers``.  Random perturbations are generated in
        deterministic candidate order before any worker is launched, so the
        worker count changes scheduling rather than the scientific inputs.
        """
        ordered_indices = [int(index) for index in candidate_indices]
        tasks = []
        for candidate_index in ordered_indices:
            candidate = self.pool[candidate_index]
            trial_size = int(candidate.num_params)
            perturbations = [
                self._candidate_rng.uniform(
                    -float(init_amplitude),
                    float(init_amplitude),
                    size=trial_size,
                )
                for _ in range(self.candidate_restarts - 1)
            ]
            tasks.append((candidate_index, candidate, perturbations))

        screened = []
        for candidate_index, candidate, perturbations in tasks:
            cache_kwargs = (
                {}
                if cached_base_states is None
                else {"cached_base_states": cached_base_states}
            )
            local_theta, local_free_energy, local_nit = (
                self.locally_optimize_candidate(
                    weight_params,
                    theta_params,
                    candidate,
                    init_amplitude=init_amplitude,
                    restart_perturbations=perturbations,
                    **cache_kwargs,
                )
            )
            screened.append(
                (
                    candidate_index,
                    candidate,
                    local_theta,
                    local_free_energy,
                    local_nit,
                )
            )
        return screened

    def locally_optimize_insertion_escape(
        self,
        weight_params: jnp.ndarray,
        theta_params: jnp.ndarray,
        init_amplitude: float | None = None,
        candidate_indices: Sequence[int] | None = None,
    ) -> tuple[int, GateSpec, np.ndarray, float, int, float] | None:
        """Screen gate insertions before existing gates to escape a trough.

        Appending at the end is excluded because ordinary look-ahead has
        already screened that case. Limit the search to recent positions and
        the largest ``insertion_top_k`` gate-position gradients.
        """
        if not self.selected_gates:
            return None

        scored: list[tuple[float, int, int, GateSpec]] = []
        first_position = max(0, len(self.selected_gates) - self.insertion_recent_positions)
        indices = (
            range(len(self.pool)) if candidate_indices is None
            else [int(index) for index in candidate_indices]
        )
        for position in range(first_position, len(self.selected_gates)):
            for pool_index in indices:
                candidate = self.pool[pool_index]
                try:
                    gradient = self.candidate_gradient(
                        weight_params,
                        theta_params,
                        candidate,
                        position=position,
                    )
                except jax.errors.JaxRuntimeError as error:
                    self.optimization_counters[
                        "recoverable_insertion_runtime_failures"
                    ] += 1
                    message = str(error).splitlines()[0]
                    print(
                        "  skipping alternative-position gradient after "
                        "recoverable JAX runtime failure: "
                        f"gate={candidate.as_tuple()} position={position} | "
                        f"{message}",
                        flush=True,
                    )
                    continue
                if not np.isfinite(gradient):
                    continue
                scored.append((gradient, position, pool_index, candidate))

        scored.sort(key=lambda row: row[0], reverse=True)
        screened: list[
            tuple[float, int, int, GateSpec, np.ndarray, int, float]
        ] = []
        for gradient, position, pool_index, candidate in scored[
            : min(self.insertion_top_k, len(scored))
        ]:
            try:
                trial_theta, free_energy, nit = self.locally_optimize_candidate(
                    weight_params,
                    theta_params,
                    candidate,
                    init_amplitude=init_amplitude,
                    position=position,
                )
            except jax.errors.JaxRuntimeError as error:
                self.optimization_counters[
                    "recoverable_insertion_runtime_failures"
                ] += 1
                message = str(error).splitlines()[0]
                print(
                    "  skipping alternative-position optimization after "
                    "recoverable JAX runtime failure: "
                    f"gate={candidate.as_tuple()} position={position} | "
                    f"{message}",
                    flush=True,
                )
                continue
            if not np.isfinite(free_energy):
                continue
            screened.append(
                (
                    free_energy,
                    position,
                    pool_index,
                    candidate,
                    trial_theta,
                    nit,
                    gradient,
                )
            )
        if not screened:
            return None
        (
            best_free_energy,
            best_position,
            _,
            best_candidate,
            best_theta,
            best_nit,
            best_gradient,
        ) = min(screened, key=lambda row: row[0])
        return (
            best_position,
            best_candidate,
            best_theta,
            best_free_energy,
            best_nit,
            best_gradient,
        )

    def physical_gate_count(self, gates=None) -> int:
        """Declared native cost; existing one-native-gate pools are unchanged."""
        gates = self.selected_gates if gates is None else gates
        return sum(getattr(self, "gate_native_costs", {}).get(
            gate.name if hasattr(gate, "name") else str(gate[0]).upper(), 1)
            for gate in gates)

    def pool_operation_count(self, gates=None) -> int:
        """Variational operations, independent of their native decompositions."""
        return len(self.selected_gates if gates is None else gates)

    def _history_pool_operation_count(self, row: Mapping) -> int:
        if "num_pool_operators" in row:
            return int(row["num_pool_operators"])
        if "selected_gates" in row:
            return len(row["selected_gates"])
        # Unit-cost diagnostic fixtures have an unambiguous equivalent count.
        if not getattr(self, "gate_native_costs", {}):
            return int(row["num_gates"])
        raise ValueError("Pool-operation count missing from multi-cost history.")

    def _select_ordinary_candidate_rows(
        self,
        weight_params: jnp.ndarray,
        theta_params: jnp.ndarray,
        scores: Sequence[float],
    ) -> list[tuple]:
        """Select an ordinary addition, including in temporary rescue branches.

        The gradient-only control appends the first finite maximum at identity.
        It performs no local objective optimization and consumes no restart RNG.
        Subsequent windowed/full optimization and plateau safeguards are shared.
        """
        started = time.perf_counter_ns()
        try:
            if self.candidate_selection_policy == "top_k_only":
                return self._screen_top_candidates(weight_params, theta_params, scores)
            score_array = np.asarray(scores, dtype=float)
            eligible = np.flatnonzero(np.isfinite(score_array))
            if not eligible.size:
                return []
            index = int(eligible[np.argmax(score_array[eligible])])
            gate = self.pool[index]
            theta = np.concatenate((np.asarray(theta_params, dtype=float),
                                    np.zeros(gate.num_params, dtype=float)))
            value = float(self.adapt_objective_value(weight_params, theta_params))
            self.optimization_counters["gradient_only_gate_selections"] += 1
            return [(index, gate, theta, value, 0)]
        finally:
            self.optimization_counters["ordinary_gate_selection_nanoseconds"] += (
                time.perf_counter_ns() - started
            )

    def _screen_top_candidates(
        self,
        weight_params: jnp.ndarray,
        theta_params: jnp.ndarray,
        scores: Sequence[float],
    ) -> list[tuple]:
        """Locally screen only the highest-scoring finite-gradient gates.

        The ordinary append screen never broadens to the rest of the pool.
        The independent progress-aware structured-block rescue remains the
        escape route after two confirmed weak five-gate windows.
        """
        score_array = np.asarray(scores, dtype=float)
        order = np.argsort(score_array)[::-1]
        order = order[np.isfinite(score_array[order])]
        top_k = min(self.lookahead_top_k or 5, len(order))
        return self._screen_lookahead_candidates(
            weight_params,
            theta_params,
            order[:top_k],
            init_amplitude=self.candidate_init_amp,
        )

    def _optimize_all_params(
        self,
        weight0: np.ndarray,
        theta0: np.ndarray,
        *,
        use_adapt_objective: bool = False,
        frozen_theta_prefix: int = 0,
        routine_pass: bool = False,
    ):
        objective = (
            self.adapt_objective_value
            if use_adapt_objective
            else self.free_energy
        )
        n_weight_params = int(weight0.size)
        frozen_theta_prefix = int(frozen_theta_prefix)
        theta0 = np.asarray(theta0, dtype=float).ravel()
        if frozen_theta_prefix < 0 or frozen_theta_prefix > theta0.size:
            raise ValueError(
                "frozen_theta_prefix must lie between zero and the theta "
                "parameter count."
            )
        fixed_theta = jnp.asarray(
            theta0[:frozen_theta_prefix], dtype=jnp.float64
        )
        cached_prefix_states = None
        suffix_gates = None
        if (
            routine_pass
            and self.cache_routine_prefix
            and frozen_theta_prefix > 0
            and self.weight_mode in {"joint_spherical", "joint_softmax"}
            and (
                not use_adapt_objective
                or (self.adapt_objective == "thermal" and self.adapt_beta == self.beta)
            )
        ):
            consumed = 0
            for gate_count, gate in enumerate(self.selected_gates, start=1):
                consumed += gate.num_params
                if consumed == frozen_theta_prefix:
                    states0 = initial_state_ensemble_from_indices(
                        self.c_indices, self.total_dim
                    )
                    cached_prefix_states = apply_circuit_to_state_ensemble(
                        states0,
                        self.selected_gates[:gate_count],
                        fixed_theta,
                        self.cutoff,
                        self.num_sites,
                        subspace_indices=self.simulation_subspace_indices,
                        global_gate_builders=self.global_gate_builders,
                        evolution_mode=self.operator_evolution,
                    )
                    suffix_gates = tuple(self.selected_gates[gate_count:])
                    self.optimization_counters[
                        "cached_routine_prefix_optimizations"
                    ] += 1
                    break
        x0 = np.concatenate(
            [
                np.asarray(weight0, dtype=float).ravel(),
                theta0[frozen_theta_prefix:],
            ]
        )

        # A profiled calculation before the first gate has no independent
        # variables. SciPy's BFGS assumes a nonempty gradient vector.
        if x0.size == 0:
            value = objective(
                jnp.asarray(weight0, dtype=jnp.float64),
                jnp.asarray(theta0, dtype=jnp.float64),
            )
            self._last_optimization_quality = {
                "gradient_inf_norm": 0.0,
                "gradient_tolerance": self._bfgs_gradient_tolerance(),
                "gradient_tolerance_met": True,
                "iterations": 0,
            }
            return (
                np.asarray(weight0, dtype=float),
                np.asarray(theta0, dtype=float),
                float(value),
                0.0,
                0,
            )

        def loss_from_flat(x):
            x_j = jnp.array(x, dtype=jnp.float64)
            weight_params = x_j[:n_weight_params]
            if cached_prefix_states is not None:
                states = apply_circuit_to_state_ensemble(
                    cached_prefix_states,
                    suffix_gates,
                    x_j[n_weight_params:],
                    self.cutoff,
                    self.num_sites,
                    subspace_indices=self.simulation_subspace_indices,
                    global_gate_builders=self.global_gate_builders,
                    evolution_mode=self.operator_evolution,
                )
                h_states = self.H @ states
                energies = jnp.real(
                    jnp.sum(jnp.conj(states) * h_states, axis=0)
                )
                mu = mu_from_weight_parameters(weight_params, self.weight_mode)
                return jnp.sum(mu * energies) - entropy_from_mu(mu) / self.beta
            theta = jnp.concatenate([fixed_theta, x_j[n_weight_params:]])
            return objective(weight_params, theta)

        vg = self._value_and_grad(loss_from_flat)

        def fun_and_grad(x):
            self.optimization_counters["global_value_gradient_evaluations"] += 1
            val, grad = vg(x)
            return float(val), np.asarray(grad, dtype=float)

        initial_value, initial_grad = fun_and_grad(x0)
        gtol = self._bfgs_gradient_tolerance()
        res = minimize(
            fun=fun_and_grad,
            x0=x0,
            jac=True,
            method="BFGS",
            options={
                "maxiter": self.bfgs_maxiter,
                "gtol": gtol,
                "disp": False,
            },
        )
        # BFGS occasionally reports precision loss after stepping uphill from
        # an already well-optimized continuation point.  The previous circuit
        # parameters are always a feasible member of the enlarged ansatz, so a
        # global reoptimization must never replace them by a worse point.
        if not np.isfinite(res.fun) or float(res.fun) > initial_value + 1e-12:
            selected_x = x0
            selected_value = initial_value
            final_grad = initial_grad
            selected_nit = 0
        else:
            selected_x = np.asarray(res.x, dtype=float)
            selected_value = float(res.fun)
            final_grad = fun_and_grad(selected_x)[1]
            selected_nit = int(res.nit)

        selected_theta = np.concatenate(
            [
                theta0[:frozen_theta_prefix],
                selected_x[n_weight_params:],
            ]
        )
        gradient_inf_norm = float(np.max(np.abs(final_grad)))
        self._last_optimization_quality = {
            "gradient_inf_norm": gradient_inf_norm,
            "gradient_tolerance": float(gtol),
            "gradient_tolerance_met": bool(
                np.isfinite(selected_value)
                and np.isfinite(gradient_inf_norm)
                and gradient_inf_norm <= gtol
            ),
            "iterations": selected_nit,
        }
        return (
            selected_x[:n_weight_params],
            selected_theta,
            selected_value,
            float(np.linalg.norm(final_grad)),
            selected_nit,
        )

    def _optimize_after_append(
        self,
        weight_params: np.ndarray,
        theta_params: np.ndarray,
        *,
        adapt_step: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Use a recent-gate pass, with periodic and near-target full polishes.

        This is the direct-model default. An explicit zero window retains the
        all-parameter-after-every-addition diagnostic control. The window
        counts complete pool operations, independently of native gate cost.
        """
        if self.routine_gate_window == 0:
            weight_params, theta_params, _, _, _ = self._optimize_all_params(
                weight_params,
                theta_params,
                use_adapt_objective=True,
                frozen_theta_prefix=self._frozen_seed_prefix_for_step(adapt_step),
            )
            self._run_last_full_pool_operation_count = self.pool_operation_count()
            return weight_params, theta_params

        gate_count = self.pool_operation_count()
        previous_full = getattr(self, "_run_last_full_pool_operation_count", gate_count)
        periodic_full = (
            self.full_reopt_gate_interval > 0
            and gate_count - previous_full >= self.full_reopt_gate_interval
        )
        if not periodic_full:
            suffix_start = len(self.selected_gates)
            span = 0
            while suffix_start > 0 and span < self.routine_gate_window:
                suffix_start -= 1
                span += 1
            window_prefix = sum(
                gate.num_params for gate in self.selected_gates[:suffix_start]
            )
            frozen_prefix = max(
                window_prefix,
                self._frozen_seed_prefix_for_step(adapt_step),
            )
            weight_params, theta_params, _, _, _ = self._optimize_all_params(
                weight_params,
                theta_params,
                use_adapt_objective=True,
                frozen_theta_prefix=frozen_prefix,
                routine_pass=True,
            )
            self.optimization_counters["routine_window_optimizations"] += 1
            physical_free_energy = float(
                self.free_energy(
                    jnp.asarray(weight_params, dtype=jnp.float64),
                    jnp.asarray(theta_params, dtype=jnp.float64),
                )
            )
            diagnostics = self._rank_error_diagnostics(
                physical_free_energy, getattr(self, "_run_exact_reference", None)
            )
            near_target = (
                diagnostics is not None
                and diagnostics["rank_error_stop_threshold"] is not None
                and diagnostics["circuit_optimization_gap"]
                <= self.near_rank_target_factor
                * diagnostics["rank_error_stop_threshold"]
            )
            if not near_target:
                return weight_params, theta_params
            self.optimization_counters["near_target_full_optimizations"] += 1
        else:
            self.optimization_counters["periodic_full_optimizations"] += 1

        weight_params, theta_params, _, _, _ = self._optimize_all_params(
            weight_params,
            theta_params,
            use_adapt_objective=True,
            frozen_theta_prefix=0,
        )
        self._run_last_full_pool_operation_count = gate_count
        return weight_params, theta_params

    def _frozen_seed_prefix_for_step(self, adapt_step: int) -> int:
        """Return the cached seed prefix for one global ADAPT optimization."""
        frozen = int(getattr(self, "_run_frozen_theta_prefix", 0))
        interval = int(getattr(self, "_run_seed_unfreeze_interval", 0))
        if frozen and interval > 0 and int(adapt_step) > 0:
            if int(adapt_step) % interval == 0:
                self.optimization_counters[
                    "periodic_seed_unfreeze_optimizations"
                ] += 1
                return 0
        if frozen:
            self.optimization_counters["frozen_seed_global_optimizations"] += 1
        return frozen

    def _initialize_diagonal_boltzmann_weights(
        self,
        weight_params: np.ndarray,
        theta_params: np.ndarray,
        *,
        preserve_supplied_parameters: bool,
    ) -> tuple[np.ndarray, str, np.ndarray, float]:
        """Initialize joint weights with the diagonal-Boltzmann distribution.

        Before ADAPT adds its first gate, the retained reference density
        matrix is diagonal in the computational basis.  Its probability-only
        free-energy minimum is therefore the Boltzmann distribution of the
        diagonal seed energies.  Computing that conditional optimum directly
        is both more accurate and less expensive than asking BFGS to rediscover
        Eq. (E2).  Explicit continuation parameters are never overwritten.
        """
        weights = np.asarray(weight_params, dtype=float)
        theta = np.asarray(theta_params, dtype=float)
        if preserve_supplied_parameters or self.selected_gates or theta.size:
            strategy = "supplied_or_continuation_parameters_preserved"
        elif self.weight_mode in {"profiled", "ritz_profiled"}:
            strategy = "profiled_by_definition"
        elif self.initial_weight_strategy_request == "equal_probability":
            probabilities = np.full(self.m, 1.0 / self.m, dtype=float)
            weights = np.asarray(
                weight_parameters_from_mu(probabilities, self.weight_mode),
                dtype=float,
            )
            strategy = "equal_probability"
        else:
            diagonal_energies = np.asarray(
                self.rotated_seed_energies(jnp.asarray(theta, dtype=jnp.float64)),
                dtype=float,
            )
            shifted = -self.beta * (diagonal_energies - diagonal_energies.min())
            probabilities = np.exp(shifted)
            probabilities /= probabilities.sum()
            weights = np.asarray(
                weight_parameters_from_mu(probabilities, self.weight_mode),
                dtype=float,
            )
            strategy = "diagonal_boltzmann"

        weight_j = jnp.asarray(weights, dtype=jnp.float64)
        theta_j = jnp.asarray(theta, dtype=jnp.float64)
        probabilities = np.asarray(
            self.probabilities(weight_j, theta_j), dtype=float
        )
        free_energy = float(self.free_energy(weight_j, theta_j))
        return weights, strategy, probabilities, free_energy

    def _symmetry_breaking_block(self) -> list[GateSpec]:
        """Return the configured structured escape block or the BH default."""
        if self.fallback_block is not None:
            return list(self.fallback_block)
        kerr_by_mode = {
            gate.modes[0]: gate for gate in self.pool
            if gate.name == "K" and len(gate.modes) == 1
        }
        beamsplitters = [
            gate for gate in self.pool if gate.name in {"BS", "BSY"}
        ]
        if len(kerr_by_mode) != self.num_sites or not beamsplitters:
            raise ValueError("The nonlinear escape block requires local K and BS gates.")
        # Preserve the historical BH comparison order. On an unmixed Fock
        # reference the leading Kerr layer contributes only a branch phase;
        # the following beam splitters can still mix occupations.
        return [kerr_by_mode[mode] for mode in range(self.num_sites)] + beamsplitters

    def locally_optimize_symmetry_block(
        self,
        weight_params: jnp.ndarray,
        theta_params: jnp.ndarray,
        init_amplitude: float | None = None,
    ) -> tuple[list[GateSpec], np.ndarray, float, int]:
        """Optimize a prospective structured fallback block from random starts."""
        block = self._symmetry_breaking_block()
        restart_amplitude = (
            self.candidate_init_amp
            if init_amplitude is None
            else float(init_amplitude)
        )
        old_selected = self.selected_gates
        self.selected_gates = old_selected + block
        try:
            new_parameter_count = sum(gate.num_params for gate in block)

            def block_free_energy(new_params):
                trial_theta = jnp.concatenate([theta_params, new_params])
                return self.adapt_objective_value(weight_params, trial_theta)

            value_and_grad = self._value_and_grad(block_free_energy)

            def fun_and_grad(params):
                self.optimization_counters[
                    "block_value_gradient_evaluations"
                ] += 1
                value, grad = value_and_grad(jnp.asarray(params, dtype=jnp.float64))
                return float(value), np.asarray(grad, dtype=float)

            zero = np.zeros(new_parameter_count, dtype=float)
            baseline, _ = fun_and_grad(zero)
            starts = [zero]
            for _ in range(self.candidate_restarts - 1):
                starts.append(
                    self._candidate_rng.uniform(
                        -restart_amplitude,
                        restart_amplitude,
                        size=new_parameter_count,
                    )
                )

            best_params = zero
            best_free_energy = float(baseline)
            total_nit = 0
            for start in starts:
                result = minimize(
                    fun=fun_and_grad,
                    x0=start,
                    jac=True,
                    method="BFGS",
                    options={
                        "maxiter": self.candidate_maxiter,
                        "gtol": self._bfgs_gradient_tolerance(),
                        "disp": False,
                    },
                )
                total_nit += int(getattr(result, "nit", 0))
                if np.isfinite(result.fun) and float(result.fun) < best_free_energy:
                    best_params = np.asarray(result.x, dtype=float)
                    best_free_energy = float(result.fun)
            return block, best_params, best_free_energy, total_nit
        finally:
            self.selected_gates = old_selected

    def _ordinary_equal_gate_branch(
        self,
        weight_params: np.ndarray,
        theta_params: np.ndarray,
        gate_count: int,
        *,
        starting_adapt_step: int,
        input_already_fully_optimized: bool = False,
        input_optimization_quality: Mapping | None = None,
    ) -> dict:
        """Grow by ``gate_count`` ordinary pool operations, respecting native caps.

        The pool gradients and top-k local screens are recomputed after every
        accepted gate.  Each local screen varies only the new gate, followed
        by the same windowed/full optimization as the main ADAPT path. The
        caller's selected circuit is restored before returning.
        """
        base_gates = list(self.selected_gates)
        # Grow on a private list.  The caller may retain the original list as
        # the incumbent circuit while comparing this temporary branch.
        self.selected_gates = list(base_gates)
        previous_full_gate_count = getattr(
            self, "_run_last_full_pool_operation_count", len(base_gates)
        )
        previous_screening_cache = self._screening_base_states_cache
        previous_optimization_quality = self._last_optimization_quality
        branch_weight = np.asarray(weight_params, dtype=float).copy()
        branch_theta = np.asarray(theta_params, dtype=float).copy()
        try:
            remaining = int(gate_count)
            offset = 0
            while remaining > 0:
                native_cap, _ = self._effective_gate_cap()
                native_count = self.physical_gate_count()
                weight_j = jnp.asarray(branch_weight, dtype=jnp.float64)
                theta_j = jnp.asarray(branch_theta, dtype=jnp.float64)
                # The temporary branch uses the same one-gate screening
                # objective as the main ADAPT path. Its parent ensemble is
                # unchanged throughout this screen, so evolve it only once.
                self._screening_base_states_cache = self.state_ensemble(theta_j)
                self.optimization_counters["cached_candidate_base_state_uses"] += 1
                redundant_indices = {
                    index
                    for index, candidate in enumerate(self.pool)
                    if (self._is_redundant_number_diagonal_append(candidate)
                        or (native_cap is not None
                            and native_count
                            + self.physical_gate_count([candidate])
                            > native_cap))
                }
                if self.selection_rule == "natural_gradient":
                    raw_and_scores = [
                        (
                            (0.0, -np.inf)
                            if index in redundant_indices
                            else self.candidate_gradient_and_natural_score(
                                weight_j, theta_j, candidate
                            )
                        )
                        for index, candidate in enumerate(self.pool)
                    ]
                    gradients = [row[0] for row in raw_and_scores]
                    scores = [row[1] for row in raw_and_scores]
                else:
                    gradients = [
                        (
                            0.0
                            if index in redundant_indices
                            else self.candidate_gradient(
                                weight_j, theta_j, candidate
                            )
                        )
                        for index, candidate in enumerate(self.pool)
                    ]
                    scores = [
                        -np.inf if index in redundant_indices else gradient
                        for index, gradient in enumerate(gradients)
                    ]
                if not np.isfinite(float(np.max(scores))):
                    return {"valid": False, "reason": "no_ordinary_candidate"}
                rows = self._select_ordinary_candidate_rows(weight_j, theta_j, scores)
                self._screening_base_states_cache = None
                if not rows:
                    return {"valid": False, "reason": "empty_ordinary_screen"}
                _, gate, local_theta, _, _ = min(rows, key=lambda row: row[3])
                self.selected_gates.append(gate)
                remaining -= 1
                branch_theta = np.asarray(local_theta, dtype=float)
                target_step = int(starting_adapt_step) + offset + 1
                branch_weight, branch_theta = self._optimize_after_append(
                    branch_weight,
                    branch_theta,
                    adapt_step=target_step,
                )
                offset += 1
            if gate_count or not input_already_fully_optimized:
                self._last_optimization_quality = None
                branch_weight, branch_theta, _, gradient_norm, nit = self._optimize_all_params(
                    branch_weight,
                    branch_theta,
                    use_adapt_objective=False,
                    frozen_theta_prefix=0,
                )
                quality = self._full_pass_quality(gradient_norm, nit)
            else:
                quality = (
                    None if input_optimization_quality is None
                    else copy.deepcopy(dict(input_optimization_quality))
                )
            physical_free_energy = float(
                self.free_energy(
                    jnp.asarray(branch_weight, dtype=jnp.float64),
                    jnp.asarray(branch_theta, dtype=jnp.float64),
                )
            )
            return {
                "valid": True,
                "kind": "ordinary",
                "gates": list(self.selected_gates),
                "num_pool_operators": self.pool_operation_count(),
                "num_native_gates": self.physical_gate_count(),
                "weight_params": np.asarray(branch_weight, dtype=float),
                "theta_params": np.asarray(branch_theta, dtype=float),
                "physical_free_energy": physical_free_energy,
                "optimization_quality": quality,
            }
        finally:
            self.selected_gates = base_gates
            self._run_last_full_pool_operation_count = previous_full_gate_count
            self._screening_base_states_cache = previous_screening_cache
            self._last_optimization_quality = previous_optimization_quality

    def _full_pass_quality(self, gradient_norm: float, nit: int) -> dict:
        """Keep full-pass quality without changing the legacy optimizer tuple.

        BFGS uses the infinity norm, not the returned Euclidean norm. A custom
        optimizer that supplies only the latter gets a conservative fallback.
        """
        if self._last_optimization_quality is not None:
            return copy.deepcopy(self._last_optimization_quality)
        gtol = self._bfgs_gradient_tolerance()
        return {
            "gradient_inf_norm": float(gradient_norm),
            "gradient_tolerance": gtol,
            "gradient_tolerance_met": bool(
                np.isfinite(gradient_norm) and gradient_norm <= gtol
            ),
            "iterations": int(nit),
        }

    def _rewound_rescue_comparison(
        self,
        ancestor: Mapping,
        weight_params: np.ndarray,
        theta_params: np.ndarray,
        *,
        current_adapt_step: int,
    ) -> dict:
        """Replace the two weak windows rather than append to their tail.

        The ordinary branch retains the optimized incumbent and grows only
        enough to match the structured branch's pool-operation count. The
        structured branch starts from the saved state before both windows.
        Both are fully polished at the same final operation count. Native
        costs may differ and remain subject to their independent caps. The incumbent
        itself remains a candidate, so rescue cannot worsen the cell.
        """
        current_gates = list(self.selected_gates)
        saved_full_count = self._run_last_full_pool_operation_count
        before_gates = pool_tuples_to_specs(
            [gate.as_tuple() if hasattr(gate, "as_tuple") else gate
             for gate in ancestor["selected_gates"]], self.num_sites
        )
        block = self._symmetry_breaking_block()
        distance = len(current_gates) - len(before_gates)
        target_additions = max(distance, len(block))
        cap, _ = self._effective_gate_cap()
        if distance < 2 * self.progress_rescue_window or not block:
            return {"valid": False, "reason": "no_complete_rewind_window_or_block"}
        if cap is not None and self.physical_gate_count(before_gates + block) > cap:
            return {"valid": False, "reason": "equal_gate_branches_exceed_gate_cap"}
        saved_rng = copy.deepcopy(self._candidate_rng.bit_generator.state)
        saved_optimization_quality = self._last_optimization_quality
        try:
            self.selected_gates = current_gates
            ordinary = self._ordinary_equal_gate_branch(
                weight_params, theta_params, target_additions - distance,
                starting_adapt_step=current_adapt_step,
            )
            self._candidate_rng.bit_generator.state = copy.deepcopy(saved_rng)
            self.selected_gates = before_gates
            ancestor_weight = np.asarray(ancestor["weight_params"], dtype=float)
            ancestor_theta = np.asarray(ancestor["theta_params"], dtype=float)
            block_gates, block_params, _, _ = self.locally_optimize_symmetry_block(
                jnp.asarray(ancestor_weight), jnp.asarray(ancestor_theta),
                init_amplitude=max(self.candidate_init_amp, np.pi),
            )
            self.selected_gates = before_gates + list(block_gates)
            block_theta = np.concatenate([ancestor_theta, block_params])
            self._last_optimization_quality = None
            block_weight, block_theta, _, block_gradient_norm, block_nit = self._optimize_all_params(
                ancestor_weight, block_theta, use_adapt_objective=False,
                frozen_theta_prefix=0,
            )
            block_quality = self._full_pass_quality(block_gradient_norm, block_nit)
            self._run_last_full_pool_operation_count = self.pool_operation_count()
            # The old second pass can still improve a block whose first BFGS
            # pass hit its iteration limit. Skip it only after the physical
            # gradient has actually reached the configured full-pass tolerance.
            block_fully_optimized = (
                np.isfinite(block_gradient_norm)
                and block_gradient_norm <= self._bfgs_gradient_tolerance()
            )
            rescue = self._ordinary_equal_gate_branch(
                block_weight, block_theta, target_additions - len(block_gates),
                starting_adapt_step=int(ancestor["adapt_iteration"]) + 1,
                input_already_fully_optimized=block_fully_optimized,
                input_optimization_quality=block_quality,
            )
            if rescue.get("valid"):
                rescue["kind"] = "rescue"
            branches = [row for row in (ordinary, rescue) if row.get("valid")]
            if not branches:
                return {"valid": False, "reason": "no_valid_rewound_branch"}
            winner = min(branches, key=lambda row: row["physical_free_energy"])
            return {
                "valid": True,
                "pool_operation_count": len(before_gates) + target_additions,
                "comparison_count_unit": OPTIMIZATION_COUNT_UNIT,
                "ordinary": ordinary,
                "rescue": rescue,
                "winner": winner,
            }
        finally:
            self.selected_gates = current_gates
            self._run_last_full_pool_operation_count = saved_full_count
            self._candidate_rng.bit_generator.state = saved_rng
            self._last_optimization_quality = saved_optimization_quality


    def gate_parameter_summary(self, theta_params: np.ndarray) -> list[dict]:
        """
        Return optimized parameters grouped by selected ADAPT gate.

        The flat theta vector is stored internally as

            [params for gate 0, params for gate 1, ...]

        where each gate consumes gate.num_params entries.
        """
        summary: list[dict] = []
        pos = 0

        for gate_index, gate in enumerate(self.selected_gates):
            params = np.asarray(theta_params[pos : pos + gate.num_params], dtype=float)
            summary.append(
                {
                    "index": int(gate_index),
                    "gate": gate.name,
                    "modes": [int(m) for m in gate.modes],
                    "num_params": int(gate.num_params),
                    "params": [float(x) for x in params],
                }
            )
            pos += gate.num_params

        if pos != len(theta_params):
            raise ValueError(
                f"Gate-parameter bookkeeping error: consumed {pos} parameters, "
                f"but theta_params has length {len(theta_params)}."
            )

        return summary

    def print_optimized_gate_parameters(self, theta_params: np.ndarray) -> None:
        """Print optimized gate parameters with their corresponding selected gate."""
        print("\nOptimized ADAPT gate parameters")
        if len(self.selected_gates) == 0:
            print("  No ADAPT gates were selected.")
            return

        for row in self.gate_parameter_summary(theta_params):
            print(
                f"  gate {row['index']:03d}: "
                f"{row['gate']} modes={row['modes']} "
                f"params={row['params']}"
            )

    def _print_adapt_step_thermodynamics(
        self,
        step: int,
        weight_params: np.ndarray,
        theta_params: np.ndarray,
        exact_free_energy: float | None = None,
    ) -> None:
        """Print thermodynamic quantities after an accepted, optimized ADAPT step."""
        energy, entropy, free_energy = self.energy_entropy_free_energy(
            jnp.asarray(weight_params, dtype=jnp.float64),
            jnp.asarray(theta_params, dtype=jnp.float64),
        )
        exact_error = (
            ""
            if exact_free_energy is None
            else f" | |Delta F|={abs(float(free_energy) - exact_free_energy):.12e}"
        )
        print(
            f"  ADAPT step {step:03d} | "
            f"<H>={float(energy): .12e} | "
            f"S={float(entropy): .12e} | "
            f"F={float(free_energy): .12e}"
            f"{exact_error}"
        )

    def _record_adapt_snapshot(
        self,
        *,
        adapt_iteration: int,
        weight_params: np.ndarray,
        theta_params: np.ndarray,
        largest_candidate_gradient: float | None,
        largest_gradient_gate: GateSpec | None,
    ) -> None:
        """Retain the state needed for gate-by-gate convergence diagnostics."""
        energy, entropy, free_energy = self.energy_entropy_free_energy(
            jnp.asarray(weight_params, dtype=jnp.float64),
            jnp.asarray(theta_params, dtype=jnp.float64),
        )
        snapshot = {
            "adapt_iteration": int(adapt_iteration),
            "num_gates": self.physical_gate_count(),
            "num_pool_operators": self.pool_operation_count(),
            "energy": float(energy),
            "entropy": float(entropy),
            "free_energy": float(free_energy),
            "largest_candidate_gradient": (
                None
                if largest_candidate_gradient is None
                else float(largest_candidate_gradient)
            ),
            "largest_gradient_gate": (
                None
                if largest_gradient_gate is None
                else largest_gradient_gate.as_tuple()
            ),
            "weight_params": np.asarray(weight_params, dtype=float).copy(),
            "theta_params": np.asarray(theta_params, dtype=float).copy(),
            "selected_gates": list(self.selected_gates),
        }
        if (
            self.adapt_history
            and self.adapt_history[-1]["num_gates"] == snapshot["num_gates"]
        ):
            # A final global reoptimization can improve the existing ansatz
            # without adding a gate.  Preserve its last candidate gradient but
            # replace the thermodynamic state by the final optimized one.
            if snapshot["largest_candidate_gradient"] is None:
                snapshot["largest_candidate_gradient"] = self.adapt_history[-1][
                    "largest_candidate_gradient"
                ]
                snapshot["largest_gradient_gate"] = self.adapt_history[-1][
                    "largest_gradient_gate"
                ]
            self.adapt_history[-1] = snapshot
        else:
            self.adapt_history.append(snapshot)
        snapshot["optimizer_restart_state"] = self.optimizer_restart_state()
        snapshot["restart_boundary"] = getattr(self, "_restart_boundary", None)
        if self.progress_callback is not None:
            self.progress_callback(snapshot)

    def optimizer_restart_state(self) -> dict:
        """Return deterministic search state needed after a circuit restart.

        SciPy's internal BFGS state is intentionally not serialized because a
        checkpoint is written only between ADAPT additions.  The next search
        decision does depend on the candidate-start RNG, accumulated counters,
        recent plateau history and rescue cooldown, so those values are kept.
        """
        required_points = max(1, 2 * self.progress_rescue_window + 1)
        combined_history = [
            *self._prior_progress_history,
            *self.adapt_history,
        ]
        recent = [
            {
                "adapt_iteration": int(row["adapt_iteration"]),
                "num_gates": int(row["num_gates"]),
                "num_pool_operators": self._history_pool_operation_count(row),
                "free_energy": float(row["free_energy"]),
            }
            for row in combined_history[-required_points:]
        ]
        circuit_history = [
            row for row in [*self._prior_circuit_history, *self.adapt_history]
            if all(key in row for key in (
                "selected_gates", "theta_params", "weight_params"
            ))
        ]
        recent_circuits = [
            {
                "adapt_iteration": int(row["adapt_iteration"]),
                "num_gates": int(row["num_gates"]),
                "num_pool_operators": self._history_pool_operation_count(row),
                "free_energy": float(row["free_energy"]),
                "selected_gates": [gate.as_tuple() if hasattr(gate, "as_tuple")
                                   else tuple(gate) for gate in row["selected_gates"]],
                "theta_params": np.asarray(row["theta_params"], dtype=float).tolist(),
                "weight_params": np.asarray(row["weight_params"], dtype=float).tolist(),
            }
            for row in circuit_history[-required_points:]
        ]
        return {
            "candidate_rng_state": copy.deepcopy(
                self._candidate_rng.bit_generator.state
            ),
            "optimization_counters": {
                str(key): int(value)
                for key, value in self.optimization_counters.items()
            },
            "last_full_pool_operation_count": int(getattr(
                self, "_run_last_full_pool_operation_count", self.pool_operation_count()
            )),
            "recent_progress_history": recent,
            "recent_circuit_history": recent_circuits,
            "last_progress_rescue_step": int(
                self._run_last_progress_rescue_step
            ),
            "rescue_rearm_step": int(self._run_rescue_rearm_step),
            "ordinary_additions_since_rescue": int(
                self._run_ordinary_additions_since_rescue
            ),
            "consecutive_ordinary_rescue_wins": int(
                self._run_consecutive_ordinary_rescue_wins
            ),
            "consecutive_failed_progress_rescues": int(
                self._run_consecutive_failed_progress_rescues
            ),
            "progress_rescue_stopping_policy": PROGRESS_RESCUE_STOPPING_POLICY,
            "optimization_count_unit": OPTIMIZATION_COUNT_UNIT,
            "progress_rescue_history": copy.deepcopy(self._run_progress_rescue_history),
            "initialization_record": copy.deepcopy(getattr(
                self, "_run_initialization_record", None
            )),
            "pending_stopping_reason": getattr(
                self, "_run_pending_stopping_reason", None
            ),
        }

    def _exact_thermal_reference(self) -> dict | None:
        """Return the exact Gibbs reference used for step and final comparisons."""
        if not self.exact_compare:
            return None
        return exact_thermal_from_matrix(self.H, self.beta)

    def _bfgs_gradient_tolerance(self) -> float:
        """Use the same fixed gradient tolerance for every BFGS pass."""
        return UNIVERSAL_BFGS_GTOL

    def _rank_error_diagnostics(
        self,
        free_energy: float,
        exact: dict | None,
    ) -> dict[str, float | bool | None] | None:
        """Return the reference error budget used by optional stopping.

        By default the reference comes from exact diagonalization.  Large
        sparse studies may instead supply externally evaluated rank-m and
        full-sector free energies.  This remains a validation/reference
        criterion, not a directly measurable hardware stopping rule.  The
        rank gap is clipped at zero only when constructing the tolerance so
        roundoff cannot create a negative stopping threshold.
        """
        if self.rank_error_reference is not None:
            exact_rank_m = float(
                self.rank_error_reference["rank_m_free_energy"]
            )
            exact_full = float(self.rank_error_reference["full_free_energy"])
        elif exact is not None:
            exact_full = float(exact["free_energy"])
            exact_rank_m = rank_truncated_free_energy(
                exact["eigenvalues"], self.beta, self.m
            )
        else:
            return None
        circuit_gap = float(free_energy) - exact_rank_m
        rank_gap = exact_rank_m - exact_full
        threshold = (
            None
            if self.rank_error_stop_ratio is None
            else max(
                self.rank_error_stop_ratio * max(0.0, rank_gap),
                self.rank_error_stop_floor,
            )
        )
        return {
            "exact_rank_m_free_energy": exact_rank_m,
            "circuit_optimization_gap": circuit_gap,
            "rank_truncation_gap": rank_gap,
            "rank_error_stop_threshold": threshold,
            "rank_error_target_reached": (
                False if threshold is None else circuit_gap <= threshold
            ),
        }

    def _rank_error_target_reached(
        self,
        weight_params: np.ndarray,
        theta_params: np.ndarray,
        exact: dict | None,
    ) -> tuple[bool, dict[str, float | bool | None] | None]:
        """Evaluate the optional rank-versus-optimization error criterion."""
        if self.rank_error_stop_ratio is None:
            return False, None
        free_energy = float(
            self.free_energy(
                jnp.asarray(weight_params, dtype=jnp.float64),
                jnp.asarray(theta_params, dtype=jnp.float64),
            )
        )
        diagnostics = self._rank_error_diagnostics(free_energy, exact)
        return bool(diagnostics["rank_error_target_reached"]), diagnostics

    def _shared_gate_cap(self) -> int | None:
        """Return the gate target published by a concurrent candidate."""
        if self.shared_gate_cap_provider is None:
            return None
        cap = self.shared_gate_cap_provider()
        if cap is None:
            return None
        cap = int(cap)
        if cap < 0:
            raise ValueError("A shared tournament gate cap must be nonnegative.")
        return cap

    def _effective_gate_cap(self) -> tuple[int | None, int | None]:
        """Return the active cap and the currently published shared target."""
        shared = self._shared_gate_cap()
        caps = [
            cap for cap in (self.max_adapt_gates, shared) if cap is not None
        ]
        return (min(caps) if caps else None), shared

    def _adapt_iteration_indices(self):
        """None removes only the fixed addition budget, not scientific stops."""
        return count() if self.adapt_iters is None else range(self.adapt_iters)

    def _publish_shared_gate_cap(self, gate_count: int) -> None:
        """Publish successful convergence to concurrent tournament workers."""
        if self.shared_gate_cap_publisher is not None:
            self.shared_gate_cap_publisher(int(gate_count))

    def _progress_rescue_diagnostics(
        self,
        exact: dict | None,
    ) -> dict[str, object] | None:
        """Detect two slow, consecutive pool-operation windows above target.

        Progress is the fractional reduction of the *excess* rank-m circuit
        gap over the stopping threshold. It does not depend on the remaining
        native budget. A window may span more than the requested operation count
        when disjoint-support batching is enabled, so its reduction is
        normalized back to ``progress_rescue_window`` pool operations.
        """
        if not self.progress_rescue:
            return None
        history = [*self._prior_progress_history, *self.adapt_history]
        if self._run_rescue_rearm_step >= 0:
            # A comparison is a new baseline, not evidence that the old
            # plateau persists. Require a full window of *new* optimized
            # ordinary additions before projecting another rescue.
            history = [
                row for row in history
                if int(row.get("adapt_iteration", -1))
                >= self._run_rescue_rearm_step
            ]
        if len(history) < 3:
            return None

        def window_start(end_index: int) -> int | None:
            end_gates = self._history_pool_operation_count(history[end_index])
            for index in range(end_index - 1, -1, -1):
                if end_gates - self._history_pool_operation_count(history[index]) >= self.progress_rescue_window:
                    return index
            return None

        last_index = len(history) - 1
        middle_index = window_start(last_index)
        if middle_index is None:
            return None
        first_index = window_start(middle_index)
        if first_index is None:
            return None
        first, middle, last = (
            history[first_index], history[middle_index], history[last_index]
        )
        gate_spans = (
            self._history_pool_operation_count(middle) - self._history_pool_operation_count(first),
            self._history_pool_operation_count(last) - self._history_pool_operation_count(middle),
        )

        diagnostics = [
            self._rank_error_diagnostics(float(row["free_energy"]), exact)
            for row in (first, middle, last)
        ]
        if any(row is None for row in diagnostics):
            return None
        threshold = diagnostics[-1]["rank_error_stop_threshold"]
        if threshold is None:
            return None
        threshold = float(threshold)
        gaps = [float(row["circuit_optimization_gap"]) for row in diagnostics]
        excesses = [max(0.0, gap - threshold) for gap in gaps]
        if excesses[0] <= 0.0 or excesses[1] <= 0.0:
            return None
        fractions = tuple(
            1.0 - (end_excess / start_excess) ** (
                self.progress_rescue_window / float(span)
            )
            for start_excess, end_excess, span in zip(
                excesses[:-1], excesses[1:], gate_spans
            )
        )
        return {
            "triggered": bool(
                excesses[-1] > 0.0
                and all(
                    fraction < self.progress_rescue_min_fraction
                    for fraction in fractions
                )
            ),
            "window_count": 2,
            "window_pool_operation_spans": gate_spans,
            "optimization_count_unit": OPTIMIZATION_COUNT_UNIT,
            "window_fractional_progress": fractions,
            "minimum_fractional_progress": self.progress_rescue_min_fraction,
            "current_circuit_gap": gaps[-1],
            "rank_error_stop_threshold": float(threshold),
            "remaining_excess": excesses[-1],
            "ancestor_iteration": int(first["adapt_iteration"]),
            "ancestor_gate_count": int(first["num_gates"]),
            "ancestor_pool_operation_count": self._history_pool_operation_count(first),
        }

    def _progress_rescue_retest_cooldown(self) -> int:
        """Back off costly comparisons after ordinary branches keep winning."""
        return self.progress_rescue_cooldown * (
            1 << min(self._run_consecutive_ordinary_rescue_wins, 2)
        )

    def _equal_gate_progress_diagnostics(
        self,
        ancestor: Mapping | None,
        comparison: Mapping,
        *,
        incumbent_free_energy: float,
        incumbent_pool_operation_count: int,
        exact: dict | None,
    ) -> dict:
        """Compare the best branch's rate with the two triggering windows.

        Both rates start at the saved pre-window checkpoint and are normalized
        to the same pool-operation span. An unavailable/underoptimized branch
        is not evidence that both escape paths are ineffective. The allowance
        is a propagated float64 subtraction-resolution estimate, not another
        arbitrary progress percentage or a conversion of BFGS gradient gtol.
        """
        report = {
            "policy": PROGRESS_RESCUE_STOPPING_POLICY,
            "decision": "inconclusive",
            "reason": comparison.get("reason", "comparison_unavailable"),
            "rate_stalled": False,
            "branches": {},
        }
        if ancestor is None or not comparison.get("valid"):
            return report
        baseline = float(ancestor["free_energy"])
        reference = self._rank_error_diagnostics(baseline, exact)
        if reference is None or reference["rank_error_stop_threshold"] is None:
            report["reason"] = "rank_reference_unavailable"
            return report
        threshold = float(reference["rank_error_stop_threshold"])
        exact_rank = float(reference["exact_rank_m_free_energy"])
        ancestor_count = self._history_pool_operation_count(ancestor)
        prior_span = int(incumbent_pool_operation_count) - ancestor_count
        branch_span = int(comparison["pool_operation_count"]) - ancestor_count
        report.update({
            "ancestor_pool_operation_count": ancestor_count,
            "prior_pool_operation_span": prior_span,
            "branch_pool_operation_span": branch_span,
            "optimization_count_unit": OPTIMIZATION_COUNT_UNIT,
            "baseline_free_energy": baseline,
            "incumbent_free_energy": float(incumbent_free_energy),
            "rank_error_stop_threshold": threshold,
            "normalization_pool_operation_span": self.progress_rescue_window,
            "minimum_fractional_progress": self.progress_rescue_min_fraction,
        })
        if prior_span <= 0 or branch_span < prior_span:
            report["reason"] = "invalid_pool_operation_spans"
            return report
        for kind in ("ordinary", "rescue"):
            branch = comparison.get(kind, {})
            if (
                not branch.get("valid")
                or len(branch.get("gates", [])) != int(comparison["pool_operation_count"])
                or not np.isfinite(branch.get("physical_free_energy", np.nan))
            ):
                report["reason"] = "both_equal_pool_operation_branches_required"
                return report
            value = float(branch["physical_free_energy"])
            report["branches"][kind] = {
                "physical_free_energy": value,
                "gain_from_ancestor": max(0.0, baseline - value),
                "num_pool_operators": len(branch["gates"]),
                "num_native_gates": self.physical_gate_count(branch["gates"]),
                "optimization_quality": copy.deepcopy(branch.get("optimization_quality")),
            }
        best_kind = min(
            report["branches"],
            key=lambda key: report["branches"][key]["physical_free_energy"],
        )
        best_value = report["branches"][best_kind]["physical_free_energy"]
        baseline_excess = max(0.0, baseline - exact_rank - threshold)
        prior_excess = max(0.0, float(incumbent_free_energy) - exact_rank - threshold)
        best_excess = max(0.0, best_value - exact_rank - threshold)
        report.update({
            "best_branch": best_kind,
            "best_free_energy": best_value,
            "baseline_excess": baseline_excess,
            "prior_excess": prior_excess,
            "best_excess": best_excess,
        })
        if not all(np.isfinite(x) for x in (
            baseline, incumbent_free_energy, exact_rank, threshold, baseline_excess,
        )):
            report["reason"] = "nonfinite_reference"
            return report
        if best_excess == 0.0 or prior_excess == 0.0:
            report.update(decision="target_reached", reason="rank_target_reached")
            return report
        energy_resolution = 64.0 * np.finfo(float).eps * max(
            1.0, abs(baseline), abs(float(incumbent_free_energy)),
            abs(exact_rank), abs(threshold),
            *(abs(row["physical_free_energy"]) for row in report["branches"].values()),
        )
        report["free_energy_resolution"] = float(energy_resolution)
        if baseline_excess <= energy_resolution or min(prior_excess, best_excess) <= energy_resolution:
            report["reason"] = "excess_below_numerical_resolution"
            return report

        def rate_and_resolution(end_excess: float, span: int) -> tuple[float, float]:
            power = self.progress_rescue_window / float(span)
            # log/expm1 retains small reductions close to a ratio of one.
            rate = float(-np.expm1(power * np.log(end_excess / baseline_excess)))
            lower = 1.0 - ((end_excess + energy_resolution) / (
                baseline_excess - energy_resolution
            )) ** power
            upper = 1.0 - (max(0.0, end_excess - energy_resolution) / (
                baseline_excess + energy_resolution
            )) ** power
            return rate, float(max(abs(rate - lower), abs(upper - rate)))

        prior_rate, prior_resolution = rate_and_resolution(prior_excess, prior_span)
        best_rate, best_resolution = rate_and_resolution(best_excess, branch_span)
        allowance = prior_resolution + best_resolution
        for row in report["branches"].values():
            excess = max(0.0, row["physical_free_energy"] - exact_rank - threshold)
            row["normalized_rate"] = rate_and_resolution(excess, branch_span)[0]
        report.update({
            "prior_normalized_rate": prior_rate,
            "best_normalized_rate": best_rate,
            "rate_comparison_allowance": allowance,
            "rate_stalled": bool(
                best_rate < self.progress_rescue_min_fraction
                and best_rate <= prior_rate + allowance
            ),
        })
        if best_rate > prior_rate + allowance or best_rate >= self.progress_rescue_min_fraction:
            report.update(decision="continue", reason="best_branch_accelerated_or_not_slow")
            return report
        if any(
            not row["optimization_quality"]
            or not row["optimization_quality"].get("gradient_tolerance_met", False)
            for row in report["branches"].values()
        ):
            report["reason"] = "branch_optimization_incomplete"
            return report
        if best_rate + best_resolution >= self.progress_rescue_min_fraction:
            report["reason"] = "rate_threshold_within_numerical_resolution"
            return report
        report.update(decision="rate_plateau", reason="best_branch_still_slow_without_acceleration")
        return report

    def _polish_incomplete_rescue_branches(self, comparison: dict) -> dict:
        """One bounded extra full pass, only before a possible plateau stop."""
        saved_gates = self.selected_gates
        saved_quality = self._last_optimization_quality
        try:
            for kind in ("ordinary", "rescue"):
                branch = comparison.get(kind, {})
                quality = branch.get("optimization_quality") or {}
                if not branch.get("valid") or quality.get("gradient_tolerance_met", False):
                    continue
                self.selected_gates = list(branch["gates"])
                self._last_optimization_quality = None
                weights, theta, _, norm, nit = self._optimize_all_params(
                    np.asarray(branch["weight_params"], dtype=float),
                    np.asarray(branch["theta_params"], dtype=float),
                    use_adapt_objective=False, frozen_theta_prefix=0,
                )
                value = float(self.free_energy(jnp.asarray(weights), jnp.asarray(theta)))
                self.optimization_counters["progress_rescue_branch_quality_retries"] += 1
                if np.isfinite(value) and value <= branch["physical_free_energy"]:
                    branch.update(
                        weight_params=np.asarray(weights), theta_params=np.asarray(theta),
                        physical_free_energy=value,
                        optimization_quality=self._full_pass_quality(norm, nit),
                    )
            comparison["winner"] = min(
                (comparison[kind] for kind in ("ordinary", "rescue")
                 if comparison.get(kind, {}).get("valid")),
                key=lambda row: row["physical_free_energy"],
            )
            return comparison
        finally:
            self.selected_gates = saved_gates
            self._last_optimization_quality = saved_quality

    def _finish_equal_gate_rescue_comparison(
        self, adapt_step: int, winner_kind: str | None
    ) -> None:
        """Re-arm only after ordinary additions following this comparison."""
        self._run_last_progress_rescue_step = int(adapt_step)
        self._run_rescue_rearm_step = int(adapt_step)
        self._run_ordinary_additions_since_rescue = 0
        if winner_kind == "ordinary":
            self._run_consecutive_ordinary_rescue_wins += 1
        elif winner_kind == "rescue":
            self._run_consecutive_ordinary_rescue_wins = 0

    def run(
        self,
        *,
        initial_selected_gates: Optional[
            Sequence[GateSpec | tuple[str, Sequence[int], int]]
        ] = None,
        initial_theta_params: Optional[Sequence[float]] = None,
        initial_weight_params: Optional[Sequence[float]] = None,
        initial_adapt_steps_completed: int | None = None,
        preoptimize_initial_circuit: bool = False,
        reweight_continuation_at_target_beta: bool = False,
        frozen_theta_prefix: int = 0,
        seed_unfreeze_interval: int = 0,
        final_unfreeze_seed: bool = True,
        initial_optimizer_restart_state: Mapping | None = None,
        resume_at_adapt_boundary: bool = False,
    ) -> TEPIDResult:
        """Run ADAPT, optionally continuing from a previously optimized circuit.

        ``frozen_theta_prefix`` identifies an analytic seed prefix that remains
        cached during routine ADAPT global optimizations.  A positive
        ``seed_unfreeze_interval`` temporarily unfreezes it after that many
        accepted gates; ``final_unfreeze_seed`` controls the final joint pass.
        """
        rng = np.random.default_rng(self.seed)
        initial_logits = rng.normal(loc=0.0, scale=1e-3, size=(self.m,))
        initial_mu = np.asarray(softmax_mu(jnp.asarray(initial_logits)))
        default_weight_params = np.asarray(
            weight_parameters_from_mu(initial_mu, self.weight_mode), dtype=float
        )
        weight_params = (
            default_weight_params
            if initial_weight_params is None
            else np.asarray(initial_weight_params, dtype=float)
        )
        if initial_selected_gates is None:
            self.selected_gates = []
        else:
            tuples = [
                gate.as_tuple() if isinstance(gate, GateSpec) else gate
                for gate in initial_selected_gates
            ]
            self.selected_gates = pool_tuples_to_specs(tuples, self.num_sites)
        theta_params = (
            np.array([], dtype=float)
            if initial_theta_params is None
            else np.asarray(initial_theta_params, dtype=float)
        )
        expected_theta = sum(gate.num_params for gate in self.selected_gates)
        if theta_params.size != expected_theta:
            raise ValueError(
                "Initial theta parameter count does not match the initial circuit: "
                f"expected {expected_theta}, received {theta_params.size}."
            )
        frozen_theta_prefix = int(frozen_theta_prefix)
        seed_unfreeze_interval = int(seed_unfreeze_interval)
        if frozen_theta_prefix < 0 or frozen_theta_prefix > theta_params.size:
            raise ValueError(
                "frozen_theta_prefix must lie between zero and the supplied "
                "theta parameter count."
            )
        if seed_unfreeze_interval < 0:
            raise ValueError("seed_unfreeze_interval must be >= 0.")
        self._run_frozen_theta_prefix = frozen_theta_prefix
        self._run_seed_unfreeze_interval = seed_unfreeze_interval
        self._run_final_unfreeze_seed = bool(final_unfreeze_seed)
        self._run_last_full_pool_operation_count = self.pool_operation_count()
        if (
            self.max_adapt_gates is not None
            and self.physical_gate_count() > self.max_adapt_gates
        ):
            raise ValueError(
                "Initial circuit exceeds max_adapt_gates: "
                f"{self.physical_gate_count()} > {self.max_adapt_gates}."
            )
        restart_state = (
            {}
            if initial_optimizer_restart_state is None
            else dict(initial_optimizer_restart_state)
        )
        if ("last_full_gate_count" in restart_state
                or restart_state.get("optimization_count_unit", OPTIMIZATION_COUNT_UNIT)
                != OPTIMIZATION_COUNT_UNIT):
            raise ValueError("Restart uses incompatible native-cost optimization counters.")
        self._restart_boundary = None
        self._run_pending_stopping_reason = (
            restart_state.get("pending_stopping_reason") if resume_at_adapt_boundary else None
        )
        saved_last_full = int(restart_state.get(
            "last_full_pool_operation_count", self.pool_operation_count()
        ))
        if not 0 <= saved_last_full <= self.pool_operation_count():
            raise ValueError(
                "Restart last_full_pool_operation_count is outside the circuit operation count."
            )
        self._run_last_full_pool_operation_count = saved_last_full
        candidate_rng_state = restart_state.get("candidate_rng_state")
        if candidate_rng_state is not None:
            self._candidate_rng.bit_generator.state = copy.deepcopy(
                candidate_rng_state
            )
        self.adapt_history = []
        self._prior_circuit_history = [
            {
                "adapt_iteration": int(row["adapt_iteration"]),
                "num_gates": int(row["num_gates"]),
                "num_pool_operators": self._history_pool_operation_count(row),
                "free_energy": float(row["free_energy"]),
                "selected_gates": pool_tuples_to_specs(
                    row["selected_gates"], self.num_sites
                ),
                "theta_params": np.asarray(row["theta_params"], dtype=float),
                "weight_params": np.asarray(row["weight_params"], dtype=float),
            }
            for row in restart_state.get("recent_circuit_history", [])
        ]
        self._prior_progress_history = [
            {
                "adapt_iteration": int(row["adapt_iteration"]),
                "num_gates": int(row["num_gates"]),
                "num_pool_operators": self._history_pool_operation_count(row),
                "free_energy": float(row["free_energy"]),
            }
            for row in restart_state.get("recent_progress_history", [])
        ]
        for counter in self.optimization_counters:
            self.optimization_counters[counter] = 0
        for counter, value in restart_state.get(
            "optimization_counters", {}
        ).items():
            if counter in self.optimization_counters:
                self.optimization_counters[counter] = int(value)
        initial_adapt_steps = (
            len(self.selected_gates)
            if initial_adapt_steps_completed is None
            else int(initial_adapt_steps_completed)
        )
        if initial_adapt_steps < 0:
            raise ValueError("initial_adapt_steps_completed must be >= 0.")
        if (
            self._prior_progress_history
            and int(self._prior_progress_history[-1]["adapt_iteration"])
            == initial_adapt_steps
            and int(self._prior_progress_history[-1]["num_gates"])
            == self.physical_gate_count()
        ):
            # ``run`` records the supplied boundary before the next pool scan.
            # Drop its saved duplicate so the rolling rescue window is exactly
            # the same as in an uninterrupted execution.
            self._prior_progress_history.pop()
        if (
            self._prior_circuit_history
            and int(self._prior_circuit_history[-1]["adapt_iteration"])
            == initial_adapt_steps
            and int(self._prior_circuit_history[-1]["num_gates"])
            == self.physical_gate_count()
        ):
            self._prior_circuit_history.pop()
        adapt_steps_completed = initial_adapt_steps
        self._run_last_progress_rescue_step = int(
            restart_state.get(
                "last_progress_rescue_step",
                -self.progress_rescue_cooldown,
            )
        )
        self._run_rescue_rearm_step = int(
            restart_state.get("rescue_rearm_step", -1)
        )
        self._run_ordinary_additions_since_rescue = int(
            restart_state.get(
                "ordinary_additions_since_rescue",
                self.progress_rescue_cooldown,
            )
        )
        self._run_consecutive_ordinary_rescue_wins = int(
            restart_state.get("consecutive_ordinary_rescue_wins", 0)
        )
        self._run_consecutive_failed_progress_rescues = int(
            restart_state.get("consecutive_failed_progress_rescues", 0)
        )
        declared_policy = restart_state.get("progress_rescue_stopping_policy")
        if declared_policy is not None and declared_policy != PROGRESS_RESCUE_STOPPING_POLICY:
            raise ValueError("Restart uses an incompatible progress-rescue stopping policy.")
        self._run_progress_rescue_history = copy.deepcopy(
            restart_state.get("progress_rescue_history", [])
        )
        stopping_reason = (
            "no_adapt_iterations_requested"
            if self.adapt_iters == 0
            else "maximum_adapt_iterations"
        )
        exact = self._exact_thermal_reference()
        self._run_exact_reference = exact
        exact_free_energy = None if exact is None else float(exact["free_energy"])
        (
            weight_params,
            initial_weight_strategy,
            initial_mu,
            initial_weight_free_energy,
        ) = self._initialize_diagonal_boltzmann_weights(
            weight_params,
            theta_params,
            preserve_supplied_parameters=(
                initial_weight_params is not None
                or initial_selected_gates is not None
                or initial_theta_params is not None
            ),
        )
        initialization_record = (
            restart_state.get("initialization_record") if resume_at_adapt_boundary else None
        )
        if initialization_record is not None:
            initial_weight_strategy = initialization_record["strategy"]
            initial_mu = np.asarray(initialization_record["mu"], dtype=float)
            initial_weight_free_energy = float(initialization_record["free_energy"])
        self._run_initialization_record = {
            "strategy": initial_weight_strategy,
            "mu": np.asarray(initial_mu, dtype=float).tolist(),
            "free_energy": float(initial_weight_free_energy),
        }

        if preoptimize_initial_circuit:
            if (
                initial_selected_gates is None
                and initial_theta_params is None
                and initial_weight_params is None
            ):
                raise ValueError(
                    "preoptimize_initial_circuit requires supplied restart "
                    "parameters."
                )
            if reweight_continuation_at_target_beta:
                # A circuit checkpoint is inherited from a warmer point, but
                # its thermal probabilities should describe the new target
                # temperature before the joint warm-start optimization.  The
                # branch energies are evaluated with the inherited circuit;
                # the subsequent BFGS still optimizes both weights and gates.
                branch_energies = np.asarray(
                    self.rotated_seed_energies(
                        jnp.asarray(theta_params, dtype=jnp.float64)
                    ),
                    dtype=float,
                )
                shifted = -self.beta * (
                    branch_energies - float(np.min(branch_energies))
                )
                target_probabilities = np.exp(shifted)
                target_probabilities /= float(target_probabilities.sum())
                weight_params = np.asarray(
                    weight_parameters_from_mu(
                        target_probabilities, self.weight_mode
                    ),
                    dtype=float,
                )
                initial_weight_strategy = (
                    "target_beta_diagonal_boltzmann_reweighting"
                )
                initial_weight_free_energy = float(
                    self.free_energy(
                        jnp.asarray(weight_params, dtype=jnp.float64),
                        jnp.asarray(theta_params, dtype=jnp.float64),
                    )
                )
            initial_frozen_prefix = self._frozen_seed_prefix_for_step(
                initial_adapt_steps
            )
            weight_params, theta_params, _, _, _ = self._optimize_all_params(
                weight_params,
                theta_params,
                use_adapt_objective=True,
                frozen_theta_prefix=initial_frozen_prefix,
            )
            if initial_frozen_prefix == 0:
                self._run_last_full_pool_operation_count = self.pool_operation_count()

        # Persist a restartable state before the first pool scan.  If screening
        # is interrupted, a rerun can resume from this exact optimized circuit
        # rather than repeating every completed ADAPT step.
        self._record_adapt_snapshot(
            adapt_iteration=adapt_steps_completed,
            weight_params=weight_params,
            theta_params=theta_params,
            largest_candidate_gradient=None,
            largest_gradient_gate=None,
        )

        print("\n----- Original-style Global-rank TEPID-ADAPT -----")
        print(
            f"cutoff N={self.spec.cutoff_N} cutoff={self.cutoff} total_dim={self.total_dim} "
            f"num_sites={self.num_sites} global m={self.m} beta={self.beta:g} "
            f"omega={self.spec.omega:g}"
        )
        print(f"c_state_strategy: {self.c_state_strategy}")
        print(
            "initial thermal weights: "
            f"{initial_weight_strategy} | F={initial_weight_free_energy:.12e}"
        )
        if preoptimize_initial_circuit:
            print(
                "initial-circuit warm start: optimized the supplied circuit "
                "before ADAPT selection"
            )
        if frozen_theta_prefix:
            print(
                "cached analytic seed prefix: "
                f"{frozen_theta_prefix} parameter(s) frozen during routine "
                "ADAPT optimization | periodic unfreeze interval="
                f"{seed_unfreeze_interval or 'final-only'}"
            )
        print(
            f"weight_mode: {self.weight_mode} | state representation: ensemble | "
            f"H storage: {matrix_storage_name(self.H)}"
        )
        print(f"operator selection rule: {self.selection_rule}")
        print(f"pool-screening gradient: {self.screening_gradient_method}")
        print(f"objective compilation: {self.objective_compilation}")
        if self.adapt_objective == "state_average":
            print(
                "ADAPT construction objective: equal-weight state-average "
                "energy; final optimization: physical free energy"
            )
        elif self.adapt_beta != self.beta:
            print(
                "ADAPT construction objective: tempered free energy at "
                f"beta={self.adapt_beta:g}; final optimization: physical "
                f"free energy at beta={self.beta:g}"
            )
        else:
            print(
                "ADAPT construction objective: physical free energy at "
                f"beta={self.beta:g}"
            )
        if self.disjoint_batch_size > 1:
            print(
                "disjoint-support batching: enabled | "
                f"maximum batch size={self.disjoint_batch_size}"
            )
        if self.skip_redundant_diagonal_appends:
            print(
                "exact compiler guard: skip duplicate R/K/CK generators until "
                "an intervening gate touches their support"
            )
        print("c_states:", self.c_states)
        print("Pool:", [g.as_tuple() for g in self.pool])
        if self.candidate_selection_policy == "gradient_only":
            print("ADAPT selection: gradient_only; identity append; no local candidate trials")
        elif self.lookahead_top_k is None:
            print("ADAPT selection: standard highest-gradient rule")
        else:
            print(
                "Look-ahead selection: "
                f"top_k={min(self.lookahead_top_k, len(self.pool))}, "
                "candidate_order=sequential, "
                "restart_workers="
                f"{min(self.candidate_restart_workers, self.candidate_restarts)}, "
                f"starts=identity+{self.candidate_restarts - 1}_random, "
                f"candidate_maxiter={self.candidate_maxiter}, "
                f"candidate_gtol={self._bfgs_gradient_tolerance():g}, "
                "expanded_full_pool_screen=disabled, "
                f"screening_scope={self.candidate_screening_scope}"
            )
            if self.progress_rescue:
                print(
                    "Progress-aware rescue: enabled | "
                    "two consecutive windows of at least "
                    f"{self.progress_rescue_window} ordinary pool operations | "
                    "minimum fractional excess reduction="
                    f"{self.progress_rescue_min_fraction:g} per window | "
                    f"cooldown={self.progress_rescue_cooldown} post-comparison "
                    "ordinary additions (backoff 1x/2x/4x) | "
                    "stopping policy="
                    f"{PROGRESS_RESCUE_STOPPING_POLICY} (failure counts are diagnostic only)"
                )
            if self.equal_gate_count_rescue:
                print(
                    "Rewound rescue comparison: model-specific structured "
                    "and ordinary branches use the same final physical gate count"
                )

        print(
            "BFGS policy: "
            f"maxiter(candidate/full)={self.candidate_maxiter}/{self.bfgs_maxiter}, "
            "gtol=1e-10 "
            f"(effective={self._bfgs_gradient_tolerance():g})"
        )

        if self.rank_error_stop_ratio is not None:
            initial_rank_diagnostics = self._rank_error_diagnostics(
                float(
                    self.free_energy(
                        jnp.asarray(weight_params, dtype=jnp.float64),
                        jnp.asarray(theta_params, dtype=jnp.float64),
                    )
                ),
                exact,
            )
            print(
                "reference-budget ADAPT stopping: "
                f"circuit gap <= max({self.rank_error_stop_ratio:g} * rank gap, "
                f"{self.rank_error_stop_floor:.3e}) | "
                f"threshold={initial_rank_diagnostics['rank_error_stop_threshold']:.3e} | "
                "enabled after "
                f"{self.rank_error_stop_min_iterations} completed ADAPT iteration(s)"
            )

        pending_stop = self._run_pending_stopping_reason
        if pending_stop is not None:
            stopping_reason = str(pending_stop)
        for local_it in (() if pending_stop is not None else self._adapt_iteration_indices()):
            # Only this boundary is replayable without repeating a partly
            # committed rescue/RNG decision. Existing diagnostic snapshots
            # below are deliberately not advertised as restart boundaries.
            self._restart_boundary = "before_adapt_decision"
            self._record_adapt_snapshot(
                adapt_iteration=adapt_steps_completed,
                weight_params=weight_params, theta_params=theta_params,
                largest_candidate_gradient=None, largest_gradient_gate=None,
            )
            self._restart_boundary = None
            rank_target_reached, rank_diagnostics = (
                self._rank_error_target_reached(
                    weight_params,
                    theta_params,
                    exact,
                )
            )
            if (
                rank_target_reached
                and adapt_steps_completed >= self.rank_error_stop_min_iterations
            ):
                print(
                    "Stopping ADAPT: circuit-optimization free-energy gap "
                    f"{rank_diagnostics['circuit_optimization_gap']:.12e} <= "
                    "rank-aware threshold "
                    f"{rank_diagnostics['rank_error_stop_threshold']:.12e}."
                )
                self._publish_shared_gate_cap(self.physical_gate_count())
                stopping_reason = "rank_error_below_truncation_budget"
                break
            effective_gate_cap, shared_gate_cap = self._effective_gate_cap()
            if (
                effective_gate_cap is not None
                and self.physical_gate_count() >= effective_gate_cap
            ):
                stopping_reason = (
                    "gate_synchronized_tournament_cap"
                    if shared_gate_cap is not None
                    and shared_gate_cap <= effective_gate_cap
                    else "maximum_adapt_gates"
                )
                break
            # Confirm a slow two-window trajectory before screening the next
            # gate. Doing this here keeps every screened candidate consistent
            # with the polished parent if the full pass moves older angles.
            progress_diagnostics = self._progress_rescue_diagnostics(exact)
            if (
                progress_diagnostics is not None
                and not bool(progress_diagnostics["triggered"])
            ):
                self._run_consecutive_failed_progress_rescues = 0
            progress_rescue_confirmed = bool(
                progress_diagnostics is not None
                and progress_diagnostics["triggered"]
                and self._run_ordinary_additions_since_rescue
                >= self._progress_rescue_retest_cooldown()
            )
            if progress_rescue_confirmed:
                self.optimization_counters[
                    "progress_rescue_confirmation_full_optimizations"
                ] += 1
                weight_params, theta_params, _, _, _ = self._optimize_all_params(
                    weight_params,
                    theta_params,
                    use_adapt_objective=True,
                    frozen_theta_prefix=0,
                )
                self._run_last_full_pool_operation_count = self.pool_operation_count()
                self._record_adapt_snapshot(
                    adapt_iteration=adapt_steps_completed,
                    weight_params=weight_params,
                    theta_params=theta_params,
                    largest_candidate_gradient=None,
                    largest_gradient_gate=None,
                )
                progress_diagnostics = self._progress_rescue_diagnostics(exact)
                rank_target_reached, _ = self._rank_error_target_reached(
                    weight_params, theta_params, exact
                )
                if (
                    rank_target_reached
                    and adapt_steps_completed >= self.rank_error_stop_min_iterations
                ):
                    self._publish_shared_gate_cap(self.physical_gate_count())
                    stopping_reason = "rank_error_below_truncation_budget"
                    print(
                        "Stopping ADAPT: the plateau-confirmation full pass "
                        "met the rank-aware target."
                    )
                    break
                progress_rescue_confirmed = bool(
                    not rank_target_reached
                    and progress_diagnostics is not None
                    and progress_diagnostics["triggered"]
                )
                if not progress_rescue_confirmed:
                    self._run_consecutive_failed_progress_rescues = 0
                    print(
                        "  full optimization removed the apparent progress "
                        "plateau; screening from the polished circuit"
                    )
                else:
                    print(
                        "  confirmed progress plateau: "
                        f"gap={progress_diagnostics['current_circuit_gap']:.6e}, "
                        f"target={progress_diagnostics['rank_error_stop_threshold']:.6e}, "
                        "fractional excess reductions="
                        f"{progress_diagnostics['window_fractional_progress']}, "
                        "minimum required="
                        f"{self.progress_rescue_min_fraction:.3f} per window"
                    )
            if progress_rescue_confirmed and self.equal_gate_count_rescue:
                ancestor = next(
                    (
                        row for row in reversed(
                            [*self._prior_circuit_history, *self.adapt_history]
                        )
                        if int(row["adapt_iteration"])
                        == int(progress_diagnostics["ancestor_iteration"])
                        and int(row["num_gates"])
                        == int(progress_diagnostics["ancestor_gate_count"])
                    ),
                    None,
                )
                comparison = (
                    {"valid": False, "reason": "rewind_checkpoint_unavailable"}
                    if ancestor is None
                    else self._rewound_rescue_comparison(
                        ancestor, weight_params, theta_params,
                        current_adapt_step=adapt_steps_completed,
                    )
                )
                self.optimization_counters["progress_rescue_triggers"] += 1
                self.optimization_counters["equal_gate_rescue_comparisons"] += 1
                current_free_energy = float(self.free_energy(
                    jnp.asarray(weight_params), jnp.asarray(theta_params)
                ))
                rate_diagnostics = self._equal_gate_progress_diagnostics(
                    ancestor, comparison,
                    incumbent_free_energy=current_free_energy,
                    incumbent_pool_operation_count=self.pool_operation_count(), exact=exact,
                )
                if (
                    rate_diagnostics["rate_stalled"]
                    and rate_diagnostics["reason"] == "branch_optimization_incomplete"
                ):
                    comparison = self._polish_incomplete_rescue_branches(comparison)
                    rate_diagnostics = self._equal_gate_progress_diagnostics(
                        ancestor, comparison,
                        incumbent_free_energy=current_free_energy,
                        incumbent_pool_operation_count=self.pool_operation_count(), exact=exact,
                    )
                accepted = False
                winner_kind = None
                if comparison.get("valid"):
                    winner = comparison["winner"]
                    print(
                        "  rewound equal-pool-operation comparison: "
                        f"operations={comparison['pool_operation_count']} | "
                        f"F_ordinary={comparison['ordinary'].get('physical_free_energy', np.inf):.12e} | "
                        f"F_structured={comparison['rescue'].get('physical_free_energy', np.inf):.12e} | "
                        f"F_incumbent={current_free_energy:.12e}",
                        flush=True,
                    )
                    if winner["physical_free_energy"] < current_free_energy:
                        winner_kind = winner["kind"]
                        self.selected_gates = list(winner["gates"])
                        weight_params = np.asarray(winner["weight_params"], dtype=float)
                        theta_params = np.asarray(winner["theta_params"], dtype=float)
                        self._run_last_full_pool_operation_count = self.pool_operation_count()
                        if winner_kind == "rescue":
                            added_events = 1 + len(winner["gates"]) - (
                                len(ancestor["selected_gates"])
                                + len(self._symmetry_breaking_block())
                            )
                        else:
                            added_events = max(
                                1, len(winner["gates"]) - len(
                                    self.adapt_history[-1]["selected_gates"]
                                )
                            )
                        adapt_steps_completed += int(added_events)
                        accepted = True
                        self.optimization_counters[
                            "equal_gate_rescue_block_wins" if winner_kind == "rescue"
                            else "equal_gate_rescue_ordinary_wins"
                        ] += 1
                        if winner_kind == "rescue":
                            self.optimization_counters["progress_rescue_block_acceptances"] += 1
                else:
                    print(f"  rewound comparison unavailable: {comparison['reason']}", flush=True)
                self._finish_equal_gate_rescue_comparison(
                    adapt_steps_completed, winner_kind
                )
                rate_diagnostics.update({
                    "adapt_iteration": adapt_steps_completed,
                    "accepted": accepted,
                    "retained_gate_count": self.physical_gate_count(),
                    "retained_pool_operation_count": self.pool_operation_count(),
                    "retained_free_energy": (
                        float(comparison["winner"]["physical_free_energy"])
                        if accepted else current_free_energy
                    ),
                })
                self._run_progress_rescue_history.append(rate_diagnostics)
                print(
                    "  best-branch progress decision: "
                    f"{rate_diagnostics['decision']} ({rate_diagnostics['reason']}) | "
                    f"prior rate={rate_diagnostics.get('prior_normalized_rate')} | "
                    f"best rate={rate_diagnostics.get('best_normalized_rate')}",
                    flush=True,
                )
                if accepted:
                    self._run_consecutive_failed_progress_rescues = 0
                else:
                    # Kept for work accounting and old clients, never for stopping.
                    self.optimization_counters["progress_rescue_no_improvement"] += 1
                    self._run_consecutive_failed_progress_rescues += 1
                    self.optimization_counters["progress_rescue_max_consecutive_failures"] = max(
                        self.optimization_counters["progress_rescue_max_consecutive_failures"],
                        self._run_consecutive_failed_progress_rescues,
                    )
                self._record_adapt_snapshot(
                    adapt_iteration=adapt_steps_completed,
                    weight_params=weight_params, theta_params=theta_params,
                    largest_candidate_gradient=None, largest_gradient_gate=None,
                )
                rank_target_reached, _ = self._rank_error_target_reached(
                    weight_params, theta_params, exact
                )
                if rank_target_reached and adapt_steps_completed >= self.rank_error_stop_min_iterations:
                    self._publish_shared_gate_cap(self.physical_gate_count())
                    stopping_reason = "rank_error_below_truncation_budget"
                    break
                if rate_diagnostics["decision"] == "rate_plateau":
                    self.optimization_counters["persistent_progress_plateau_stops"] += 1
                    self.optimization_counters["progress_rescue_rate_plateau_stops"] += 1
                    stopping_reason = "persistent_progress_rate_plateau"
                    break
                if rate_diagnostics["decision"] == "continue":
                    self.optimization_counters["progress_rescue_rate_accelerations"] += 1
                elif rate_diagnostics["decision"] == "inconclusive":
                    self.optimization_counters["progress_rescue_inconclusive_comparisons"] += 1
                if accepted:
                    continue
            it = adapt_steps_completed
            weight_j = jnp.asarray(weight_params, dtype=jnp.float64)
            theta_j = jnp.asarray(theta_params, dtype=jnp.float64)
            screening_base_states = self.state_ensemble(theta_j)
            self._screening_base_states_cache = screening_base_states
            self.optimization_counters["cached_candidate_base_state_uses"] += 1
            redundant_indices = {
                index
                for index, candidate in enumerate(self.pool)
                if (self._is_redundant_number_diagonal_append(candidate)
                    or (effective_gate_cap is not None
                        and self.physical_gate_count()+self.physical_gate_count([candidate])
                        > effective_gate_cap))
            }
            if effective_gate_cap is not None and all(
                    self.physical_gate_count()+self.physical_gate_count([g]) > effective_gate_cap
                                       for g in self.pool):
                stopping_reason = ("gate_synchronized_tournament_cap" if shared_gate_cap is not None
                                   else "maximum_adapt_gates")
                break
            if self.selection_rule == "natural_gradient":
                raw_and_scores = [
                    (
                        (0.0, -np.inf)
                        if index in redundant_indices
                        else self.candidate_gradient_and_natural_score(
                            weight_j,
                            theta_j,
                            candidate,
                        )
                    )
                    for index, candidate in enumerate(self.pool)
                ]
                grads = [row[0] for row in raw_and_scores]
                scores = [row[1] for row in raw_and_scores]
            else:
                grads = [
                    (
                        0.0
                        if index in redundant_indices
                        else self.candidate_gradient(
                            weight_j,
                            theta_j,
                            candidate,
                        )
                    )
                    for index, candidate in enumerate(self.pool)
                ]
                scores = [
                    -np.inf if index in redundant_indices else gradient
                    for index, gradient in enumerate(grads)
                ]
            gradient_best_idx = int(np.argmax(scores))
            best_grad = float(grads[gradient_best_idx])
            best_score = float(scores[gradient_best_idx])
            gradient_best_gate = self.pool[gradient_best_idx]

            self._record_adapt_snapshot(
                adapt_iteration=it,
                weight_params=weight_params,
                theta_params=theta_params,
                largest_candidate_gradient=best_grad,
                largest_gradient_gate=gradient_best_gate,
            )

            print(
                f"ADAPT iter {it:03d} | largest gradient "
                f"{gradient_best_gate.as_tuple()} "
                f"gradient norm = {best_grad:.6e} | "
                f"selection score = {best_score:.6e}"
            )

            if best_score < self.grad_threshold and self.lookahead_top_k is None:
                print("Stopping ADAPT: all candidate gradients are below threshold.")
                stopping_reason = "gradient_threshold"
                break

            if self.lookahead_top_k is None:
                # Standard ADAPT: select the largest-gradient gate and append
                # it at the identity (zero new parameters) before global BFGS.
                best_gate = gradient_best_gate
                initial_new_params = np.zeros(
                    best_gate.num_params,
                    dtype=float,
                )
                self._screening_base_states_cache = None
                print(
                    f"  selected by gradient: {best_gate.as_tuple()} | "
                    f"initial params={initial_new_params.tolist()}"
                )
            else:
                baseline_free_energy = float(
                    self.adapt_objective_value(weight_j, theta_j)
                )
                local_rows = self._select_ordinary_candidate_rows(
                    weight_j, theta_j, scores,
                )
                self._screening_base_states_cache = None
                if not local_rows:
                    stopping_reason = "no_valid_screened_candidate"
                    break
                screened = []
                for candidate_idx, candidate, local_theta, local_f, local_nit in local_rows:
                    improvement = baseline_free_energy - float(local_f)
                    screened.append(
                        (float(local_f), int(candidate_idx), candidate,
                         local_theta, int(local_nit), improvement)
                    )
                    print(
                        f"  {self.candidate_selection_policy} {candidate.as_tuple()} | "
                        f"F_local={local_f:.12e} | dF={improvement:.6e} | "
                        f"local iter={local_nit}"
                    )
                (
                    best_local_free_energy, best_idx, best_gate,
                    initial_trial_theta, _, best_improvement,
                ) = min(screened, key=lambda row: row[0])
                print(
                    f"  selected by {self.candidate_selection_policy}: {best_gate.as_tuple()} | "
                    f"pool index={best_idx} | F_local={best_local_free_energy:.12e} | "
                    f"initial new params={initial_trial_theta[-best_gate.num_params:].tolist()}"
                )

            batch_indices = self._disjoint_batch_indices(
                self.pool,
                scores,
                gradient_best_idx if self.lookahead_top_k is None else best_idx,
                self.disjoint_batch_size,
                self.grad_threshold,
            )
            batch_gates = [self.pool[index] for index in batch_indices]
            effective_gate_cap, shared_gate_cap = self._effective_gate_cap()
            if effective_gate_cap is not None:
                remaining_gate_slots = effective_gate_cap - self.physical_gate_count()
                if remaining_gate_slots < self.physical_gate_count([batch_gates[0]]):
                    # Another tournament worker can publish a tighter shared
                    # cap while this worker is screening its next candidate.
                    # Stop before copying ``initial_trial_theta``: that vector
                    # already contains the screened gate's parameters, whereas
                    # the gate itself has not yet been appended.  Keeping the
                    # vector would make the inherited checkpoint inconsistent.
                    stopping_reason = (
                        "gate_synchronized_tournament_cap"
                        if shared_gate_cap is not None
                        and shared_gate_cap <= effective_gate_cap
                        else "maximum_adapt_gates"
                    )
                    print(
                        "Stopping ADAPT: the gate cap tightened during "
                        "candidate screening; discarding the uncommitted "
                        "candidate and its parameters."
                    )
                    break
                fitting = []
                for gate in batch_gates:
                    cost = self.physical_gate_count([gate])
                    if cost > remaining_gate_slots:
                        break
                    fitting.append(gate)
                    remaining_gate_slots -= cost
                batch_gates = fitting
            # The first gate is already locally screened in look-ahead mode.
            # Additional disjoint gates start at the identity and are then
            # optimized together with the complete circuit.
            extra_gates = batch_gates[1:]
            self.selected_gates.extend(batch_gates)
            if self.lookahead_top_k is None:
                theta_params = np.concatenate(
                    [
                        theta_params,
                        initial_new_params,
                        *[
                            np.zeros(gate.num_params, dtype=float)
                            for gate in extra_gates
                        ],
                    ]
                )
            else:
                theta_params = np.concatenate(
                    [
                        np.asarray(initial_trial_theta, dtype=float),
                        *[
                            np.zeros(gate.num_params, dtype=float)
                            for gate in extra_gates
                        ],
                    ]
                )
            if extra_gates:
                print(
                    "  added disjoint-support partners: "
                    f"{[gate.as_tuple() for gate in extra_gates]}"
                )
            weight_params, theta_params = self._optimize_after_append(
                weight_params,
                theta_params,
                adapt_step=adapt_steps_completed + len(batch_gates),
            )
            adapt_steps_completed += len(batch_gates)
            self._run_ordinary_additions_since_rescue += len(batch_gates)
            self._print_adapt_step_thermodynamics(
                adapt_steps_completed,
                weight_params,
                theta_params,
                exact_free_energy,
            )
            self._record_adapt_snapshot(
                adapt_iteration=adapt_steps_completed,
                weight_params=weight_params,
                theta_params=theta_params,
                largest_candidate_gradient=None,
                largest_gradient_gate=None,
            )

        # Retain the terminal decision if interrupted during the final BFGS
        # pass. A restart must finish that pass, not grow past a plateau stop.
        self._run_pending_stopping_reason = stopping_reason
        self._restart_boundary = "before_final_optimization"
        self._record_adapt_snapshot(
            adapt_iteration=adapt_steps_completed,
            weight_params=weight_params, theta_params=theta_params,
            largest_candidate_gradient=None, largest_gradient_gate=None,
        )
        self._restart_boundary = None
        if len(self.selected_gates) == 0:
            if self.weight_mode in {"profiled", "ritz_profiled"}:
                print("No ADAPT gates added; there are no independent weight parameters.")
            else:
                print("No ADAPT gates added. Optimizing only thermal weights with BFGS.")
        else:
            print(
                f"Final BFGS over {weight_params.size} weight and "
                f"{theta_params.size} gate parameter(s)."
            )

        final_frozen_prefix = (
            0 if self._run_final_unfreeze_seed else frozen_theta_prefix
        )
        weight_params, theta_params, _, grad_norm, nit = self._optimize_all_params(
            weight_params,
            theta_params,
            frozen_theta_prefix=final_frozen_prefix,
        )
        if final_frozen_prefix == 0:
            self._run_last_full_pool_operation_count = self.pool_operation_count()

        weight_j = jnp.array(weight_params, dtype=jnp.float64)
        theta_j = jnp.array(theta_params, dtype=jnp.float64)
        energy, entropy, free_energy = self.energy_entropy_free_energy(
            weight_j, theta_j
        )
        final_rank_diagnostics = self._rank_error_diagnostics(
            float(free_energy), exact
        )
        if (
            self.rank_error_stop_ratio is not None
            and final_rank_diagnostics is not None
            and bool(final_rank_diagnostics["rank_error_target_reached"])
            and adapt_steps_completed >= self.rank_error_stop_min_iterations
        ):
            if stopping_reason != "rank_error_below_truncation_budget":
                self._publish_shared_gate_cap(self.physical_gate_count())
            stopping_reason = "rank_error_below_truncation_budget"
        _, final_shared_gate_cap = self._effective_gate_cap()
        self._record_adapt_snapshot(
            adapt_iteration=adapt_steps_completed,
            weight_params=weight_params,
            theta_params=theta_params,
            largest_candidate_gradient=None,
            largest_gradient_gate=None,
        )
        mu = np.asarray(self.probabilities(weight_j, theta_j))

        prepared_energies = None
        exact_low_energies = None
        state_energy_abs_errors = None
        state_energy_relative_errors = None
        if exact is not None:
            prepared_energies = self.prepared_state_energies(theta_j)
            exact_low_energies = np.asarray(
                exact["eigenvalues"][: len(prepared_energies)],
                dtype=float,
            )
            state_energy_abs_errors = np.abs(
                prepared_energies - exact_low_energies
            )
            state_energy_relative_errors = state_energy_abs_errors / np.maximum(
                np.abs(exact_low_energies),
                1e-15,
            )

        print("\nOptimized TEPID result")
        print(f"  <H>:             {float(energy): .12e}")
        print(f"  S:               {float(entropy): .12e}")
        print(f"  F:               {float(free_energy): .12e}")
        print(f"  BFGS grad norm:  {grad_norm:.6e}")
        mu_list = [float(x) for x in mu]
        print("  mu:", mu_list)
        
        if exact is not None:
            E0 = float(exact["eigenvalues"][0])
            reference_index = int(np.argmax(mu))
            mu_reference = mu_list[reference_index]
            eps = 1e-300

            energies = [
                E0
                - (1.0 / self.beta)
                * np.log(max(p, eps) / max(mu_reference, eps))
                for p in mu_list
            ]

            print(
                "  branch energies inferred from mu "
                f"(ground branch index {reference_index}):"
            )
            for k, Ek in enumerate(energies):
                print(f"    E[{k}] = {Ek:.12e}")

        gate_param_summary = self.gate_parameter_summary(theta_params)
        self.print_optimized_gate_parameters(theta_params)

        if exact is not None:
            exact_label = (
                "restricted sector"
                if self.simulation_subspace_indices is not None
                else "provided H"
            )
            print(f"\nExact finite-dimensional Gibbs result for {exact_label}")
            print(f"  <H>_exact:       {exact['energy']: .12e}")
            print(f"  S_exact:         {exact['entropy']: .12e}")
            print(f"  F_exact:         {exact['free_energy']: .12e}")
            print(f"  |Delta F|:       {abs(float(free_energy) - exact['free_energy']):.6e}")

            print("\nLow-energy state comparison (sorted by prepared energy)")
            print(
                f"  {'k':>3}  {'E_TEPID':>18}  {'E_exact':>18}  "
                f"{'|Delta E|':>12}  {'relative error':>14}"
            )
            for k, (
                prepared_energy,
                exact_energy,
                abs_error,
                rel_error,
            ) in enumerate(
                zip(
                    prepared_energies,
                    exact_low_energies,
                    state_energy_abs_errors,
                    state_energy_relative_errors,
                )
            ):
                print(
                    f"  {k:3d}  {prepared_energy:18.10e}  "
                    f"{exact_energy:18.10e}  {abs_error:12.4e}  "
                    f"{rel_error:14.4e}"
                )

        print("----- Original-style Global-rank TEPID-ADAPT Finished -----")

        return TEPIDResult(
            seed=self.seed,
            stopping_reason=stopping_reason,
            cutoff_N=self.spec.cutoff_N,
            cutoff=self.cutoff,
            m=self.m,
            beta=self.beta,
            omega=float(self.spec.omega),
            hbar=float(self.spec.hbar),
            num_sites=self.num_sites,
            total_dim=self.total_dim,
            c_state_strategy=self.c_state_strategy,
            c_states=[list(state) for state in self.c_states],
            c_indices=[int(x) for x in np.asarray(self.c_indices)],
            pool=[g.as_tuple() for g in self.pool],
            num_adapt_gates=self.physical_gate_count(),
            num_pool_operators=self.pool_operation_count(),
            optimization_count_unit=OPTIMIZATION_COUNT_UNIT,
            rescue_comparison_unit=OPTIMIZATION_COUNT_UNIT,
            selected_gates=[g.as_tuple() for g in self.selected_gates],
            selected_gate_parameters=gate_param_summary,
            theta_params=[float(x) for x in theta_params],
            weight_mode=self.weight_mode,
            weight_params=[float(x) for x in np.asarray(weight_params)],
            logits=(
                [float(x) for x in np.asarray(weight_params)]
                if self.weight_mode == "joint_softmax"
                else []
            ),
            mu=[float(x) for x in mu],
            state_representation=(
                "state_vector_ensemble_matrix_free"
                if self.operator_evolution == "matrix_free"
                else "state_vector_ensemble"
            ),
            hamiltonian_storage=matrix_storage_name(self.H),
            operator_evolution=self.operator_evolution,
            objective_compilation=self.objective_compilation,
            energy=float(energy),
            entropy=float(entropy),
            free_energy=float(free_energy),
            grad_norm=float(grad_norm),
            bfgs_nit=int(nit),
            initial_weight_strategy=initial_weight_strategy,
            initial_mu=[float(x) for x in initial_mu],
            initial_weight_free_energy=float(initial_weight_free_energy),
            exact_energy=None if exact is None else float(exact["energy"]),
            exact_entropy=None if exact is None else float(exact["entropy"]),
            exact_free_energy=None if exact is None else float(exact["free_energy"]),
            abs_free_energy_error=None if exact is None else abs(
                float(free_energy) - float(exact["free_energy"])
            ),
            prepared_state_energies=(
                None
                if prepared_energies is None
                else [float(x) for x in prepared_energies]
            ),
            exact_low_energy_eigenvalues=(
                None
                if exact_low_energies is None
                else [float(x) for x in exact_low_energies]
            ),
            state_energy_abs_errors=(
                None
                if state_energy_abs_errors is None
                else [float(x) for x in state_energy_abs_errors]
            ),
            state_energy_relative_errors=(
                None
                if state_energy_relative_errors is None
                else [float(x) for x in state_energy_relative_errors]
            ),
            adapt_steps_completed=adapt_steps_completed,
            max_adapt_gates=self.max_adapt_gates,
            exact_rank_m_free_energy=(
                None
                if final_rank_diagnostics is None
                else float(final_rank_diagnostics["exact_rank_m_free_energy"])
            ),
            circuit_optimization_gap=(
                None
                if final_rank_diagnostics is None
                else float(final_rank_diagnostics["circuit_optimization_gap"])
            ),
            rank_truncation_gap=(
                None
                if final_rank_diagnostics is None
                else float(final_rank_diagnostics["rank_truncation_gap"])
            ),
            rank_error_stop_ratio=self.rank_error_stop_ratio,
            rank_error_stop_floor=self.rank_error_stop_floor,
            rank_error_stop_min_iterations=self.rank_error_stop_min_iterations,
            rank_error_stop_threshold=(
                None
                if final_rank_diagnostics is None
                or final_rank_diagnostics["rank_error_stop_threshold"] is None
                else float(final_rank_diagnostics["rank_error_stop_threshold"])
            ),
            rank_error_reference_source=(
                str(self.rank_error_reference["source"])
                if self.rank_error_reference is not None
                else ("exact_diagonalization" if exact is not None else None)
            ),
            screening_gradient_method=self.screening_gradient_method,
            candidate_screening_scope=self.candidate_screening_scope,
            candidate_selection_policy=self.candidate_selection_policy,
            lookahead_workers=self.lookahead_workers,
            candidate_restart_workers=self.candidate_restart_workers,
            frozen_seed_parameter_count=frozen_theta_prefix,
            seed_unfreeze_interval=seed_unfreeze_interval,
            final_seed_joint_optimization=bool(final_unfreeze_seed),
            equal_gate_count_rescue=self.equal_gate_count_rescue,
            progress_rescue=self.progress_rescue,
            progress_rescue_window=self.progress_rescue_window,
            progress_rescue_min_fraction=self.progress_rescue_min_fraction,
            progress_rescue_cooldown=self.progress_rescue_cooldown,
            progress_rescue_stall_patience=(
                self.progress_rescue_stall_patience
            ),
            progress_rescue_target_ratio=self.progress_rescue_target_ratio,
            progress_rescue_stopping_policy=PROGRESS_RESCUE_STOPPING_POLICY,
            progress_rescue_history=copy.deepcopy(self._run_progress_rescue_history),
            shared_gate_cap_observed=final_shared_gate_cap,
            optimization_counters={
                key: int(value) for key, value in self.optimization_counters.items()
            },
        )


TEPIDHOAdaptOptimizer = TEPIDGenericAdaptOptimizer
