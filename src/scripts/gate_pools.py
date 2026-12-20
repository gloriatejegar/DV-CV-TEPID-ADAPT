"""Ordered BH and BKC+Kerr pools. Each entry gives the gate, modes and parameter count."""

from __future__ import annotations

from typing import List, Tuple

Gate = Tuple[str, List[int], int]
GatePool = List[Gate]


GATE_NUM_PARAMS = {"R": 1, "K": 1, "CK": 1, "BS": 2, "SU": 2, "S2U": 2, "BSU": 2}


def nearest_neighbor_pairs(num_modes: int, periodic: bool = False) -> List[List[int]]:
    """List nearest-neighbor bonds and include the closing bond for periodic chains."""
    if num_modes < 1:
        raise ValueError("num_modes must be >= 1.")

    pairs: List[List[int]] = []

    for m in range(num_modes - 1):
        pairs.append([m, m + 1])

    # For two modes, [1, 0] is the same physical bond as [0, 1].
    if periodic and num_modes > 2:
        pairs.append([num_modes - 1, 0])

    return pairs


def all_to_all_pairs(num_modes: int) -> List[List[int]]:
    """List each unordered mode pair once."""
    if num_modes < 1:
        raise ValueError("num_modes must be >= 1.")

    return [[i, j] for i in range(num_modes) for j in range(i + 1, num_modes)]


def gate(name: str, targets: List[int]) -> Gate:
    """Return the gate name, target modes and number of parameters."""
    key = str(name).upper()

    if key not in GATE_NUM_PARAMS:
        raise ValueError(f"Unknown gate {name!r}. Add its parameter count to GATE_NUM_PARAMS.")

    return (key, list(targets), int(GATE_NUM_PARAMS[key]))


def generate_gate_pool_HO_number_conserving(
    num_modes: int,
    periodic: bool = False,
    all_to_all: bool = False,
    include_interactions: bool = True,
) -> GatePool:
    """Build the number-conserving pool of beam splitters, rotations and optional Kerr gates."""
    pairs = (
        all_to_all_pairs(num_modes)
        if all_to_all
        else nearest_neighbor_pairs(
            num_modes=num_modes,
            periodic=periodic,
        )
    )

    pool: GatePool = []

    for i, j in pairs:
        pool.append(gate("BS", [i, j]))

    for m in range(num_modes):
        pool.append(gate("R", [m]))

    if include_interactions:
        for m in range(num_modes):
            pool.append(gate("K", [m]))

        for i, j in pairs:
            pool.append(gate("CK", [i, j]))

    return pool


def generate_gate_pool_BH_canonical(
    num_modes: int,
    periodic: bool = False,
) -> GatePool:
    """Build the fixed-number Bose-Hubbard pool."""
    return generate_gate_pool_HO_number_conserving(
        num_modes=num_modes,
        periodic=periodic,
        all_to_all=False,
        include_interactions=True,
    )


def generate_gate_pool_BKC_all_to_all(
    num_modes: int,
    *,
    include_kerr: bool = False,
) -> GatePool:
    """Build the parity-preserving Kitaev pool on all mode pairs.

    BSU, S2U and SU are the finite-cutoff unitaries for BS, S2 and S.
    The interacting chain also uses local Kerr and cross-Kerr gates.
    """
    pool: GatePool = []
    pairs = all_to_all_pairs(num_modes)

    for i, j in pairs:
        pool.extend((gate("BSU", [i, j]), gate("S2U", [i, j])))
        if include_kerr:
            pool.append(gate("CK", [i, j]))

    for mode in range(num_modes):
        pool.extend((gate("R", [mode]), gate("SU", [mode])))
        if include_kerr:
            pool.append(gate("K", [mode]))

    return pool
