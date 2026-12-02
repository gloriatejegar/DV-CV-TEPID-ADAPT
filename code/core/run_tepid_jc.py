#!/usr/bin/env python3
"""Run finite-rank TEPID-ADAPT for one JC cavity or a fixed-Q JCH lattice.

The physical Hilbert space has dimension ``2*D`` for a bosonic Fock
dimension ``D=cutoff_N+1``.  It is presented to the generic optimizer as one
flattened computational register; all physical gates are supplied as exact
global hybrid-space builders.  This keeps the established TEPID free-energy
and joint-weight machinery unchanged while avoiding a fictitious second
bosonic mode.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import jax
import numpy as np

from tepid_ho_optimization import TEPIDGenericAdaptOptimizer
from tepid_budgets import optional_nonnegative_limit
from tepid_jaynes_cummings import (
    diagonal_energy_reference_indices,
    hybrid_basis,
    jaynes_cummings_gate_pool,
    jaynes_cummings_global_gate_builders,
    jaynes_cummings_hamiltonian,
    jaynes_cummings_hubbard_hamiltonian,
    jch_gate_pool,
    jch_global_gate_builders,
    jch_rescue_block,
)

jax.config.update("jax_enable_x64", True)

DEFAULT_ROUTINE_GATE_WINDOW = 10
DEFAULT_FULL_REOPT_GATE_INTERVAL = 10
DEFAULT_NEAR_RANK_TARGET_FACTOR = 2.0
DEFAULT_HYBRID_MAX_ADAPT_GATES = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TEPID-ADAPT for a JC cavity or fixed-Q JCH lattice.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--cutoff_N",
        type=int,
        default=4,
        help="Largest retained photon occupation; D=cutoff_N+1.",
    )
    parser.add_argument("--m", type=int, default=4, help="Retained thermal rank.")
    parser.add_argument("--model", choices=("jc", "jch"), default="jc")
    parser.add_argument("--num_sites", type=int, default=3, help="JCH lattice sites.")
    parser.add_argument("--total_excitation", type=int, default=4, help="JCH fixed Q.")
    parser.add_argument("--J", type=float, default=0.1, help="JCH hopping.")
    parser.add_argument("--delta", type=float, default=0.0, help="JCH omega_q-omega_c.")
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--omega_c", type=float, default=1.0)
    parser.add_argument("--omega_q", type=float, default=1.0)
    parser.add_argument("--g", type=float, default=0.2)
    parser.add_argument("--hbar", type=float, default=1.0)
    parser.add_argument("--adapt_iters", type=optional_nonnegative_limit, default=None)
    parser.add_argument(
        "--max_adapt_gates", type=optional_nonnegative_limit, default=None,
        help="Optional finite diagnostic gate budget; default: unbounded.",
    )
    parser.add_argument("--adapt_top_k", type=int, default=5)
    parser.add_argument("--candidate_maxiter", type=int, default=500)
    parser.add_argument("--bfgs_maxiter", type=int, default=500)
    parser.add_argument("--routine_gate_window", type=int, default=DEFAULT_ROUTINE_GATE_WINDOW,
                        help="Recent physical gates and thermal weights optimized after an addition.")
    parser.add_argument("--full_reopt_gate_interval", type=int,
                        default=DEFAULT_FULL_REOPT_GATE_INTERVAL,
                        help="Physical gates between full joint optimization passes.")
    parser.add_argument("--near_rank_target_factor", type=float,
                        default=DEFAULT_NEAR_RANK_TARGET_FACTOR,
                        help="Full polish when the rank-relative gap is within this factor of the target.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--include_blue_sideband",
        action="store_true",
        help=(
            "Add anti-Jaynes--Cummings quadratures. They are excluded from "
            "the symmetry-preserving standard-JC pool by default."
        ),
    )
    parser.add_argument(
        "--include_carrier",
        action="store_true",
        help="Add qubit X/Y carrier rotations for driven-model experiments.",
    )
    parser.add_argument(
        "--initial_weight_strategy",
        choices=("diagonal_boltzmann", "equal_probability"),
        default="diagonal_boltzmann",
    )
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.cutoff_N < 0:
        raise ValueError("--cutoff_N must be >= 0.")
    if args.beta <= 0:
        raise ValueError("--beta must be > 0.")
    if args.m < 1 or args.m > 2 * (args.cutoff_N + 1):
        raise ValueError("--m must lie between 1 and the hybrid dimension 2D.")
    if ((args.adapt_iters is not None and args.adapt_iters < 0)
            or (args.max_adapt_gates is not None and args.max_adapt_gates < 0)):
        raise ValueError("ADAPT iteration and gate limits must be nonnegative.")
    if (getattr(args, "routine_gate_window", DEFAULT_ROUTINE_GATE_WINDOW) < 0
            or getattr(args, "full_reopt_gate_interval", DEFAULT_FULL_REOPT_GATE_INTERVAL) < 0):
        raise ValueError("Window and full-pass intervals must be nonnegative.")
    near_factor = getattr(args, "near_rank_target_factor", DEFAULT_NEAR_RANK_TARGET_FACTOR)
    if not np.isfinite(near_factor) or near_factor < 1:
        raise ValueError("Near-target factor must be finite and at least one.")


def build_optimizer(
    args: argparse.Namespace,
) -> tuple[TEPIDGenericAdaptOptimizer, dict]:
    """Construct the optimizer and JSON-safe model metadata."""
    if getattr(args, "model", "jc") == "jch":
        return build_jch_optimizer(args)
    validate_args(args)
    boson_cutoff = int(args.cutoff_N) + 1
    hamiltonian = jaynes_cummings_hamiltonian(
        boson_cutoff=boson_cutoff,
        cavity_frequency=float(args.omega_c),
        qubit_frequency=float(args.omega_q),
        coupling=float(args.g),
        hbar=float(args.hbar),
    )
    reference_indices = diagonal_energy_reference_indices(hamiltonian, args.m)
    # The generic optimizer accepts explicit computational labels in a
    # uniform-radix register.  One flattened register of size 2D is an exact
    # encoding of the hybrid basis because every physical gate is global.
    flattened_references = [(index,) for index in reference_indices]
    hybrid_dimension = 2 * boson_cutoff
    gate_pool = jaynes_cummings_gate_pool(
        include_blue_sideband=bool(args.include_blue_sideband),
        include_carrier=bool(args.include_carrier),
    )
    builders = jaynes_cummings_global_gate_builders(boson_cutoff)
    active_builders = {
        name: builders[name]
        for name, _, _ in gate_pool
    }
    optimizer = TEPIDGenericAdaptOptimizer(
        cutoff_N=hybrid_dimension - 1,
        beta=float(args.beta),
        hamiltonian=hamiltonian,
        m=int(args.m),
        c_states=flattened_references,
        hbar=float(args.hbar),
        omega=float(args.omega_c),
        num_sites=1,
        gate_pool=gate_pool,
        periodic_pool=False,
        adapt_iters=args.adapt_iters,
        max_adapt_gates=args.max_adapt_gates,
        grad_threshold=1e-8,
        lookahead_top_k=int(args.adapt_top_k),
        candidate_maxiter=int(args.candidate_maxiter),
        bfgs_maxiter=int(args.bfgs_maxiter),
        routine_gate_window=int(getattr(args, "routine_gate_window", DEFAULT_ROUTINE_GATE_WINDOW)),
        full_reopt_gate_interval=int(getattr(args, "full_reopt_gate_interval", DEFAULT_FULL_REOPT_GATE_INTERVAL)),
        adaptive_routine_gtol=True,
        cache_routine_prefix=True,
        near_rank_target_factor=float(getattr(args, "near_rank_target_factor", DEFAULT_NEAR_RANK_TARGET_FACTOR)),
        seed=int(args.seed),
        exact_compare=True,
        weight_mode="joint_spherical",
        initial_weight_strategy=str(args.initial_weight_strategy),
        candidate_restarts=4,
        candidate_init_amp=0.05,
        insertion_escape=False,
        insertion_top_k=min(4, len(gate_pool)),
        nonlinear_block_fallback=True,
        fallback_block=[
            gate for gate in gate_pool if gate[0] in {"JCRX", "JCRY", "JCZ"}
        ],
        rank_error_stop_ratio=0.01,
        progress_rescue=True,
        progress_rescue_min_fraction=0.01,
        equal_gate_count_rescue=True,
        adapt_objective="thermal",
        global_gate_builders=active_builders,
        operator_evolution="materialized",
    )
    labels = hybrid_basis(boson_cutoff)
    metadata = {
        "model": "jaynes_cummings",
        "basis_order": "ground_ladder_then_excited_ladder",
        "boson_cutoff_N": int(args.cutoff_N),
        "boson_dimension": boson_cutoff,
        "hybrid_dimension": hybrid_dimension,
        "omega_c": float(args.omega_c),
        "omega_q": float(args.omega_q),
        "g": float(args.g),
        "hbar": float(args.hbar),
        "beta": float(args.beta),
        "rank": int(args.m),
        "max_adapt_gates": optimizer.max_adapt_gates,
        "reference_indices": list(reference_indices),
        "reference_labels": [list(labels[index]) for index in reference_indices],
        "gate_pool": [name for name, _, _ in gate_pool],
        "total_excitation_preserving_pool": not (
            args.include_blue_sideband or args.include_carrier
        ),
        "initial_weight_strategy": str(args.initial_weight_strategy),
        "rescue_block": ["JCRX", "JCRY", "JCZ"],
        "rank_error_stop_ratio": 0.01,
        "progress_rescue_min_fraction": 0.01,
        "lookahead_top_k": int(args.adapt_top_k),
        "candidate_maxiter": int(args.candidate_maxiter),
        "bfgs_maxiter": int(args.bfgs_maxiter),
        "bfgs_gradient_tolerance_policy": "1e-10",
        "routine_gate_window": optimizer.routine_gate_window,
        "full_reopt_gate_interval": optimizer.full_reopt_gate_interval,
        "adaptive_routine_gtol": optimizer.adaptive_routine_gtol,
        "cache_routine_prefix": optimizer.cache_routine_prefix,
        "near_rank_target_factor": optimizer.near_rank_target_factor,
        "rescue_protocol": "top5_only_rewound_block_two_five_pool_operation_windows_one_percent_best_equal_pool_operation_rate_v5_bfgs1em10",
    }
    return optimizer, metadata


def build_jch_optimizer(args: argparse.Namespace, **overrides):
    """Use the same direct optimizer for a complete fixed-Q JCH lattice.

    The production tournament explicitly chooses g=1 and a complete D=Q+1.
    """
    if args.include_blue_sideband or args.include_carrier:
        raise ValueError("Blue sidebands and carrier rotations break fixed Q.")
    hamiltonian, basis = jaynes_cummings_hubbard_hamiltonian(
        args.num_sites, args.total_excitation, args.cutoff_N + 1,
        args.J, args.delta, args.g,
    )
    references = diagonal_energy_reference_indices(hamiltonian, args.m)
    pool = jch_gate_pool(args.num_sites, args.total_excitation, args.cutoff_N + 1)
    block = jch_rescue_block(args.num_sites, args.total_excitation, args.cutoff_N + 1)
    settings = dict(
        cutoff_N=len(basis)-1, beta=args.beta, hamiltonian=hamiltonian,
        m=args.m, c_states=[(index,) for index in references], num_sites=1,
        gate_pool=pool, adapt_iters=args.adapt_iters,
        max_adapt_gates=args.max_adapt_gates, grad_threshold=1e-8,
        lookahead_top_k=args.adapt_top_k, lookahead_workers=1,
        candidate_restart_workers=int(os.environ.get("TEPID_CANDIDATE_RESTART_WORKERS", "4")),
        candidate_maxiter=args.candidate_maxiter,
        candidate_restarts=4, candidate_init_amp=0.05,
        bfgs_maxiter=args.bfgs_maxiter,
        routine_gate_window=int(getattr(args, "routine_gate_window", DEFAULT_ROUTINE_GATE_WINDOW)),
        full_reopt_gate_interval=int(getattr(args, "full_reopt_gate_interval", DEFAULT_FULL_REOPT_GATE_INTERVAL)),
        adaptive_routine_gtol=True, cache_routine_prefix=True,
        near_rank_target_factor=float(getattr(args, "near_rank_target_factor", DEFAULT_NEAR_RANK_TARGET_FACTOR)),
        seed=args.seed, weight_mode="joint_spherical",
        initial_weight_strategy=args.initial_weight_strategy,
        exact_compare=True, insertion_escape=False,
        nonlinear_block_fallback=True, fallback_block=block,
        rank_error_stop_ratio=0.01, progress_rescue=True,
        progress_rescue_min_fraction=0.01,
        progress_rescue_target_ratio=0.01, equal_gate_count_rescue=True,
        global_gate_builders=jch_global_gate_builders(
            args.num_sites, args.total_excitation, args.cutoff_N + 1),
        operator_evolution="materialized",
    )
    settings.update(overrides)
    optimizer = TEPIDGenericAdaptOptimizer(**settings)
    metadata = dict(
        model="jaynes_cummings_hubbard", num_sites=args.num_sites,
        max_adapt_gates=optimizer.max_adapt_gates,
        total_excitation=args.total_excitation, boson_dimension=args.cutoff_N+1,
        sector_dimension=len(basis), complete_sector=args.cutoff_N>=args.total_excitation,
        periodic=True, g=args.g, J=args.J, delta=args.delta,
        J_over_g=args.J/args.g, delta_over_g=args.delta/args.g,
        energy_unit="g", removed_energy_shift="omega_c*Q",
        reference_indices=list(references),
        reference_labels=[list(basis[index]) for index in references],
        reference_selection="diagonal_energy_balanced_product_ties",
        total_excitation_preserving_pool=True, gate_pool=pool, rescue_block=block,
        initialization="raw", initial_weight_strategy=args.initial_weight_strategy,
        lookahead_top_k=int(args.adapt_top_k),
        candidate_maxiter=int(args.candidate_maxiter),
        bfgs_maxiter=int(args.bfgs_maxiter),
        bfgs_gradient_tolerance_policy="1e-10",
        routine_gate_window=optimizer.routine_gate_window,
        full_reopt_gate_interval=optimizer.full_reopt_gate_interval,
        adaptive_routine_gtol=optimizer.adaptive_routine_gtol,
        cache_routine_prefix=optimizer.cache_routine_prefix,
        near_rank_target_factor=optimizer.near_rank_target_factor,
        rescue_protocol="top5_only_rewound_block_two_five_pool_operation_windows_one_percent_best_equal_pool_operation_rate_v5_bfgs1em10",
    )
    return optimizer, metadata


def main() -> None:
    args = parse_args()
    optimizer, metadata = build_optimizer(args)
    result = optimizer.run().to_dict()
    payload = {"metadata": metadata, "result": result}
    print(
        "Jaynes--Cummings TEPID complete: "
        f"F={result['free_energy']:.12g}, "
        f"gates={result['num_adapt_gates']}, "
        f"reason={result['stopping_reason']}"
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
