#!/usr/bin/env python3
"""BH benchmark using a runtime 5%-90% full-rank beta grid."""
from __future__ import annotations

from pathlib import Path
import sys
_CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_CODE / "core"), str(_CODE / "models")]


import os

import bh_adaptive_tournament_figure8 as tournament
import bh_rank_convergence_figure8 as base_grid
import numpy as np

from run_tepid_bh_plots import build_sector
from tepid_sector import matrix_to_dense
from tepid_temperature_schedule import full_ground_state_population_grid


DEFAULT_RANKS = (3, 5, 7, 9)
LEGACY_RANKS = (5, 8, 10)
SUPPORTED_RANKS = (2, 3, 5, 7, 8, 9, 10, 11)
DEFAULT_BETA_COUNT = 6


def parse_beta_count(value: str | None) -> int:
    """Validate the number of geometric temperatures in the BH scan."""
    count = DEFAULT_BETA_COUNT if value is None else int(value)
    if count < 2:
        raise ValueError("TEPID_BH_BETA_COUNT must be at least two.")
    return count


def parse_retained_ranks(value: str | None) -> tuple[int, ...]:
    """Return a validated, strictly increasing BH production rank set."""
    if value is None or not value.strip():
        return DEFAULT_RANKS
    try:
        ranks = tuple(int(item.strip()) for item in value.split(","))
    except ValueError as error:
        raise ValueError(
            "TEPID_BH_RANKS must be a comma-separated list of integers."
        ) from error
    if not ranks:
        raise ValueError("TEPID_BH_RANKS must contain at least one rank.")
    if ranks != tuple(sorted(set(ranks))):
        raise ValueError(
            "TEPID_BH_RANKS must be strictly increasing without duplicates."
        )
    unsupported = [rank for rank in ranks if rank not in SUPPORTED_RANKS]
    if unsupported:
        raise ValueError(
            "TEPID_BH_RANKS supports only ranks 2, 3, 5, 7, 8, 9, 10, and 11; "
            f"received {unsupported}."
        )
    return ranks


RANKS = parse_retained_ranks(os.environ.get("TEPID_BH_RANKS"))
BETA_COUNT = parse_beta_count(os.environ.get("TEPID_BH_BETA_COUNT"))
BH_INITIAL_CIRCUIT = tournament.canonical_bh_initial_circuit(
    os.environ.get("TEPID_BH_INITIAL_CIRCUIT")
)
BETAS: tuple[float, ...] = ()
SUPPORTED_INTERACTIONS = (-4.0, -3.0, -1.0, 1.0, 3.0, 4.0)
LAMBDA_BH = float(os.environ.get("BH_LAMBDA_BH", "-4.0"))
BETA0 = None
EPSILON_OMIT = None
RANK_COLOR_PALETTE = {
    2: "#56B4E9",
    3: "#009E73",
    5: "#CC79A7",
    7: "#7F3C8D",
    8: "#E69F00",
    9: "#11A579",
    10: "#0072B2",
    11: "#D55E00",
}
COLORS = {rank: RANK_COLOR_PALETTE[rank] for rank in RANKS}


def normalized_interaction(value: float) -> float:
    """Return a supported manuscript interaction without float-key ambiguity."""
    for supported in SUPPORTED_INTERACTIONS:
        if abs(float(value) - supported) < 1e-12:
            return supported
    raise ValueError("BH_LAMBDA_BH must be one of -4, -3, -1, +1, +3, or +4.")


def interaction_token(value: float) -> str:
    """Return a filesystem-safe signed interaction token."""
    sign = "m" if float(value) < 0.0 else "p"
    return f"{sign}{abs(float(value)):g}".replace(".", "p")


def _screened_protocol_identifiers(value: float) -> tuple[str, str]:
    tournament.canonical_bh_initial_circuit(BH_INITIAL_CIRCUIT)
    token = interaction_token(value)
    beta_schema = f".betas{BETA_COUNT}" if BETA_COUNT != 12 else ""
    beta_protocol = f"_betas_{BETA_COUNT}" if BETA_COUNT != 12 else ""
    if RANKS == LEGACY_RANKS:
        return (
            f"cv-tepid.bh-lambda-{token}-5pct90-m5-m8-m10"
            f"{beta_schema}.raw-only.v22-unbounded-independent",
            "three_strategy_adaptive_continuation_tournament_pbc_"
            "diagonal_boltzmann_procedure_b_unbounded_independent_strategies_v1_runtime_five_to_ninety_grid_"
            f"lambda_{token}_parallel_screening_equal_gate_bh_rescue"
            f"{beta_protocol}_raw_fresh_initialization_only_k_then_bs_"
            "top5_only_rewound_block_window10_full10_universal_bfgs500_fixed1em10_gtol_no_near_target_full_v1_"
            "fixed_ten_ordinary_cooldown_two_order_drop_three_ordinary_one_percent_cycle_gradient_drop_relative_progress_v8_two_order_drop_no_bfgs_veto_continuation_max10_no_deeper_v1",
        )
    rank_token = "_".join(f"m{rank}" for rank in RANKS)
    return (
        f"cv-tepid.bh-lambda-{token}-5pct90-{rank_token}{beta_schema}.raw-only.v22-unbounded-independent",
        "three_strategy_adaptive_continuation_tournament_pbc_"
        "diagonal_boltzmann_procedure_b_unbounded_independent_strategies_v1_runtime_five_to_ninety_grid_"
        f"lambda_{token}_{rank_token}_parallel_screening_equal_gate_bh_rescue"
        f"{beta_protocol}_raw_fresh_initialization_only_k_then_bs_"
        "top5_only_rewound_block_window10_full10_universal_bfgs500_fixed1em10_gtol_no_near_target_full_v1_"
        "fixed_ten_ordinary_cooldown_two_order_drop_three_ordinary_one_percent_cycle_gradient_drop_relative_progress_v8_two_order_drop_no_bfgs_veto_continuation_max10_no_deeper_v1",
    )


def protocol_identifiers(value: float) -> tuple[str, str]:
    schema, protocol = _screened_protocol_identifiers(value)
    if tournament.ADAPT_SCREENING_POLICY == "gradient_only":
        schema += ".gradient-only.v1"
        protocol = protocol.replace("parallel_screening", "gradient_ranked_selection")
        protocol = protocol.replace("top5_only", "gradient_only_no_local_trials")
    return tournament.strategy_protocol_identifiers(schema, protocol)


SCHEMA_VERSION, PROTOCOL = protocol_identifiers(LAMBDA_BH)


def configure() -> None:
    global BETAS, BETA_COUNT, BH_INITIAL_CIRCUIT, LAMBDA_BH
    global SCHEMA_VERSION, PROTOCOL
    LAMBDA_BH = normalized_interaction(LAMBDA_BH)
    BETA_COUNT = parse_beta_count(os.environ.get("TEPID_BH_BETA_COUNT"))
    BH_INITIAL_CIRCUIT = tournament.canonical_bh_initial_circuit(
        os.environ.get("TEPID_BH_INITIAL_CIRCUIT")
    )
    SCHEMA_VERSION, PROTOCOL = protocol_identifiers(LAMBDA_BH)
    base_grid.LAMBDA_BH = LAMBDA_BH
    base_grid.INTERACTION = LAMBDA_BH * base_grid.HOPPING / base_grid.NUM_BOSONS
    probe = tournament.optimizer_namespace(
        {"seed": base_grid.BASE_SEED}, tournament.ADAPT_TOP_K
    )
    hamiltonian, _ = build_sector(probe, LAMBDA_BH)
    eigenvalues = np.linalg.eigvalsh(
        np.asarray(matrix_to_dense(hamiltonian), dtype=np.complex128)
    )
    BETAS = full_ground_state_population_grid(
        eigenvalues,
        lower_population=0.05,
        upper_population=0.90,
        count=BETA_COUNT,
        energy_scale=base_grid.HOPPING,
    )
    base_grid.RANKS = RANKS
    base_grid.BETAS = BETAS
    base_grid.COLORS = COLORS
    tournament.LAMBDA_BH = LAMBDA_BH
    tournament.BH_INITIAL_CIRCUIT = BH_INITIAL_CIRCUIT
    tournament.RANKS = RANKS
    tournament.BETAS = BETAS
    tournament.COLORS = COLORS
    tournament.BETA0 = BETA0
    tournament.EPSILON_OMIT = EPSILON_OMIT
    tournament.TEMPERATURE_GRID_SOURCE = (
        "runtime_exact_full_rank_ground_state_population"
    )
    tournament.GROUND_STATE_POPULATION_WINDOW = (0.05, 0.90)
    tournament.RANK_ERROR_STOP_RATIO = 0.01
    tournament.SCHEMA_VERSION = SCHEMA_VERSION
    tournament.PROTOCOL = PROTOCOL


def main() -> None:
    configure()
    tournament.main()


if __name__ == "__main__":
    main()
