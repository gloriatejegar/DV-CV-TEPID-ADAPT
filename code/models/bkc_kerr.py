#!/usr/bin/env python3
"""BKC+Kerr production scan: three sites, D=6, ranks 3, 5, 7."""
from __future__ import annotations

from pathlib import Path
import sys
_CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_CODE / "core"), str(_CODE / "models")]


import os
import math
import numpy as np

import bkc_quadratic_adaptive_tournament as tournament


RANKS = (3, 5, 7)
SUPPORTED_INTERACTIONS = (-0.2, -0.5, -1.0)
DEFAULT_MAX_ADAPT_GATES = None
U = float(os.environ.get("BKC_KERR_U", "-0.2"))
CUTOFF = int(os.environ.get("BKC_KERR_CUTOFF", "6"))

# Rounded D=6 endpoints provide a placeholder before the driver starts. The
# exact spectrum replaces it for the selected cutoff and temperature count in
# ``configure_runtime_temperature_grid``.
ROUNDED_D6_BETAS_BY_U = {
    -0.2: (
        0.0756,
        0.0952,
        0.1199,
        0.1510,
        0.1901,
        0.2395,
        0.3016,
        0.3798,
        0.4783,
        0.6024,
        0.7587,
        0.9554,
    ),
    -0.5: (
        0.0688,
        0.0867,
        0.1093,
        0.1378,
        0.1737,
        0.2190,
        0.2760,
        0.3480,
        0.4386,
        0.5530,
        0.6971,
        0.8787,
    ),
    -1.0: (
        0.0601,
        0.0760,
        0.0962,
        0.1218,
        0.1541,
        0.1949,
        0.2467,
        0.3121,
        0.3949,
        0.4997,
        0.6323,
        0.8000,
    ),
}


def normalized_interaction(value: float) -> float:
    """Return a supported paper interaction without float-key ambiguity."""
    for supported in SUPPORTED_INTERACTIONS:
        if abs(float(value) - supported) < 1e-12:
            return supported
    raise ValueError("BKC_KERR_U must be -0.2, -0.5, or -1.0 for this profile.")


def _configure_model() -> None:
    """Install the paper model and CV-TEPID production controls."""
    global U, CUTOFF
    U = normalized_interaction(U)
    CUTOFF = int(CUTOFF)
    if CUTOFF < 2:
        raise ValueError("BKC_KERR_CUTOFF must be at least 2.")
    tournament.NUM_SITES = 3
    tournament.CUTOFF = CUTOFF
    tournament.HOPPING = 1.0
    tournament.PAIRING = 0.5
    tournament.CHEMICAL_POTENTIAL = -3.5
    tournament.KERR_INTERACTION = U
    tournament.PERIODIC = True
    tournament.PARITY_SECTOR = "even"
    beta_count = int(os.environ.get("BKC_KERR_BETA_COUNT", "6"))
    if beta_count < 2:
        raise ValueError("BKC_KERR_BETA_COUNT must be at least two.")
    tournament.RANKS = RANKS
    rounded = ROUNDED_D6_BETAS_BY_U[U]
    tournament.BETAS = tuple(
        float(beta) for beta in np.geomspace(rounded[0], rounded[-1], beta_count)
    )
    tournament.BETA0 = None
    tournament.EPSILON_OMIT = None
    tournament.INITIALIZATION = tournament.canonical_initial_weight_strategy(
        os.environ.get("TEPID_INITIAL_WEIGHT_STRATEGY", "diagonal_boltzmann")
    )
    tournament.COLORS = {5: "#CC79A7", 8: "#E69F00", 10: "#0072B2"}
    tournament.TEMPERATURE_GRID_SOURCE = (
        "runtime_exact_full_rank_ground_state_population"
    )
    tournament.GROUND_STATE_POPULATION_WINDOW = (0.05, 0.90)
    tournament.TEMPERATURE_GRID_COUNT = beta_count
    tournament.BKC_INITIAL_CIRCUIT = tournament.canonical_raw_bkc_initial_circuit(
        os.environ.get("BKC_INITIAL_CIRCUIT", "none")
    )
    tournament.BKC_RESCUE_SEED_RESTARTS = int(
        os.environ.get("BKC_RESCUE_SEED_RESTARTS", "0")
    )
    tournament.BKC_RESCUE_SEED_PERTURBATION = float(
        os.environ.get("BKC_RESCUE_SEED_PERTURBATION", "0.01")
    )
    if tournament.BKC_RESCUE_SEED_RESTARTS != 0:
        raise ValueError("BKC_RESCUE_SEED_RESTARTS must be 0 for raw initialization.")
    if (
        not math.isfinite(tournament.BKC_RESCUE_SEED_PERTURBATION)
        or tournament.BKC_RESCUE_SEED_PERTURBATION < 0.0
    ):
        raise ValueError("BKC_RESCUE_SEED_PERTURBATION must be finite and nonnegative.")
    eta_rank = float(os.environ.get("TEPID_RANK_ERROR_STOP_RATIO", "0.01"))
    if not math.isclose(eta_rank, 0.01, rel_tol=0.0, abs_tol=0.0):
        raise ValueError("BKC+Kerr model scans require TEPID_RANK_ERROR_STOP_RATIO=0.01.")
    tournament.RANK_ERROR_STOP_RATIO = eta_rank
    tournament.PROGRESS_RESCUE_TARGET_RATIO = eta_rank
    gate_cap_setting = os.environ.get(
        "TEPID_MAX_ADAPT_GATES", str(DEFAULT_MAX_ADAPT_GATES)
    ).strip().lower()
    max_adapt_gates = (
        None if gate_cap_setting == "none" else int(gate_cap_setting)
    )
    if max_adapt_gates is not None and max_adapt_gates < 1:
        raise ValueError("TEPID_MAX_ADAPT_GATES must be positive or 'none'.")
    tournament.MAX_ADAPT_GATES = max_adapt_gates
    tournament.LOOKAHEAD_WORKERS = int(
        os.environ.get("TEPID_LOOKAHEAD_WORKERS", "4")
    )
    if tournament.LOOKAHEAD_WORKERS < 1:
        raise ValueError("TEPID_LOOKAHEAD_WORKERS must be at least one.")
    tournament.CANDIDATE_RESTART_WORKERS = int(
        os.environ.get("TEPID_CANDIDATE_RESTART_WORKERS", "4")
    )
    if tournament.CANDIDATE_RESTART_WORKERS < 1:
        raise ValueError("TEPID_CANDIDATE_RESTART_WORKERS must be at least one.")
    tournament.ROUTINE_GATE_WINDOW = int(
        os.environ.get("TEPID_ROUTINE_GATE_WINDOW", "10")
    )
    tournament.FULL_REOPT_GATE_INTERVAL = int(
        os.environ.get("TEPID_FULL_REOPT_GATE_INTERVAL", "10")
    )
    tournament.ADAPTIVE_ROUTINE_GTOL = True
    tournament.CACHE_ROUTINE_PREFIX = True
    tournament.NEAR_RANK_TARGET_FACTOR = float(
        os.environ.get("TEPID_NEAR_RANK_TARGET_FACTOR", "0")
    )
    if tournament.ROUTINE_GATE_WINDOW < 0:
        raise ValueError("TEPID_ROUTINE_GATE_WINDOW must be nonnegative.")
    if tournament.FULL_REOPT_GATE_INTERVAL < 1:
        raise ValueError("TEPID_FULL_REOPT_GATE_INTERVAL must be positive.")
    if tournament.NEAR_RANK_TARGET_FACTOR != 0.0:
        raise ValueError("TEPID_NEAR_RANK_TARGET_FACTOR is retired; use 0 (disabled).")
    tournament.BKC_SEED_UNFREEZE_INTERVAL = int(
        os.environ.get("BKC_SEED_UNFREEZE_INTERVAL", "0")
    )
    tournament.BKC_INTERACTION_CONTINUATION = os.environ.get(
        "BKC_INTERACTION_CONTINUATION", "none"
    ).strip().lower()
    tournament.BKC_REFERENCE_SELECTION = os.environ.get(
        "BKC_REFERENCE_SELECTION", "occupation_aware"
    ).strip().lower()
    if tournament.BKC_REFERENCE_SELECTION not in {
        "occupation_aware", "diagonal_energy"
    }:
        raise ValueError(
            "BKC_REFERENCE_SELECTION must be occupation_aware or diagonal_energy."
        )
    token = str(U).replace("-", "m").replace(".", "p")
    seed_token = tournament.BKC_INITIAL_CIRCUIT.replace("_", "-")
    eta_token = f"{eta_rank:g}".replace(".", "p")
    perturbation_token = (
        f"{tournament.BKC_RESCUE_SEED_PERTURBATION:g}".replace(".", "p")
    )
    multistart_token = (
        f".ms{1 + tournament.BKC_RESCUE_SEED_RESTARTS}"
        f".sd{perturbation_token}"
        if tournament.BKC_RESCUE_SEED_RESTARTS else ""
    )
    weight_token = (
        ".weights-equal"
        if tournament.INITIALIZATION == "equal_probability" else ""
    )
    reference_token = tournament.BKC_REFERENCE_SELECTION.replace("_", "-")
    window_token = (
        f".window{tournament.ROUTINE_GATE_WINDOW}"
        f".full{tournament.FULL_REOPT_GATE_INTERVAL}"
        f".near{tournament.NEAR_RANK_TARGET_FACTOR:g}"
    )
    if max_adapt_gates is None:
        cap_token = ".maxg-none"
    elif max_adapt_gates != DEFAULT_MAX_ADAPT_GATES:
        cap_token = f".maxg{max_adapt_gates}"
    else:
        cap_token = ""
    beta_count_token = f".betas{beta_count}" if beta_count != 12 else ""
    tournament.SCHEMA_VERSION = (
        "cv-tepid.bkc-kerr-m5-m8-m10-adaptive-tournament."
        f"u{token}.d{CUTOFF}.5to90.{seed_token}.eta{eta_token}"
        f"{multistart_token}{weight_token}.references-{reference_token}"
        f"{window_token}{cap_token}{beta_count_token}.v19-unbounded-independent"
    )
    tournament.PROTOCOL = (
        "three_strategy_adaptive_continuation_tournament_"
        f"bkc_kerr_even_pbc_d{CUTOFF}_all_to_all_paper_pool_"
        f"u{token}_runtime_full_rank_5to90_seed_{seed_token}_"
        f"eta{eta_token}_"
        "raw_fock_initialization_"
        "equal_gate_rescue_sequential_candidates_parallel_restarts"
        + (
            f"_seed_multistart_{1 + tournament.BKC_RESCUE_SEED_RESTARTS}"
            if tournament.BKC_RESCUE_SEED_RESTARTS else ""
        )
        + (
            "_weights_equal_probability"
            if tournament.INITIALIZATION == "equal_probability" else ""
        )
        + f"_references_{tournament.BKC_REFERENCE_SELECTION}"
        + f"_window_{tournament.ROUTINE_GATE_WINDOW}"
        + f"_full_every_{tournament.FULL_REOPT_GATE_INTERVAL}"
        + f"_near_{tournament.NEAR_RANK_TARGET_FACTOR:g}"
        + (
            "_universal_bfgs500_fixed1em10_gtol_no_near_target_full_v1_no_fixed_gate_cap"
            if max_adapt_gates is None
            else "_universal_bfgs500_fixed1em10_gtol_no_near_target_full_v1_explicit_diagnostic_gate_cap"
        )
        + cap_token.replace(".", "_")
        + (f"_betas_{beta_count}" if beta_count != 12 else "")
        + "_two_order_drop_three_ordinary_one_percent_cycle_rescue"
        + "_top5_only_rewound_block"
        + "_gradient_drop_relative_progress_v8_two_order_drop_no_bfgs_veto_continuation_max10_no_deeper_v1_full_cadence_restart"
        + "_unbounded_independent_strategies_v1"
    )


def configure() -> None:
    _configure_model()
    tournament.COLORS = {3: "#CC79A7", 5: "#E69F00", 7: "#0072B2"}
    tournament.SCHEMA_VERSION = tournament.SCHEMA_VERSION.replace("m5-m8-m10", "m3-m5-m7")
    tournament.PROTOCOL += "_ranks_3_5_7"


def main() -> None:
    configure()
    tournament.main()


if __name__ == "__main__":
    main()
