"""Ordered BH and BKC+Kerr pools. Each entry gives the gate, modes and parameter count."""

from __future__ import annotations

from typing import List, Tuple

Gate = Tuple[str, List[int], int]
GatePool = List[Gate]


GATE_NUM_PARAMS = {"R": 1, "K": 1, "CK": 1, "BS": 2, "SU": 2, "S2U": 2, "BSU": 2}


def nearest_neighbor_pairs(num_modes: int, periodic: bool = False) -> List[List[int]]:
    """
    Return nearest-neighbor mode pairs.

    Examples
    --------
    num_modes = 4, periodic = False:
        [[0, 1], [1, 2], [2, 3]]

    num_modes = 4, periodic = True:
        [[0, 1], [1, 2], [2, 3], [3, 0]]
    """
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
    """
    Return all unordered two-mode pairs.

    Example
    -------
    num_modes = 4:
        [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]
    """
    if num_modes < 1:
        raise ValueError("num_modes must be >= 1.")

    return [[i, j] for i in range(num_modes) for j in range(i + 1, num_modes)]


def gate(name: str, targets: List[int]) -> Gate:
    """
    Convenience helper that returns

        (gate_name, target_modes, num_params)

    using GATE_NUM_PARAMS.

    If you add a new gate to gates_opt.py and tepid_ho_ansatz.py, also add its
    default num_params to GATE_NUM_PARAMS above.
    """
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
    """
    Number-conserving HO/coupled-oscillator pool.

    Includes:
        BS on mode pairs
        R on each mode
        optionally K and CK interactions

    Excludes:
        D, S, S2 because they do not conserve excitation number.
    """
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
    """Number-conserving pool for fixed-N_B Bose--Hubbard TEPID.

    BS, R, K, and CK conserve total particle number. Displacement and
    squeezing gates are excluded because they connect different N_B sectors.
    """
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
    """Symmetry-preserving all-to-all pool for the bosonic Kitaev chain.

    The CV-ADAPT-VQE BKC pool contains beam splitters, two-mode squeezers,
    phase rotations, and single-mode squeezers.  The BKC model with an
    on-site Kerr interaction additionally uses local Kerr and cross-Kerr
    generators.  Every two-mode family is included on every unordered pair
    of modes, independently of the connectivity of the Hamiltonian.

    ``BSU``, ``S2U``, and ``SU`` are the exactly unitary, finite-cutoff
    realizations of the paper's ``BS``, ``S2``, and ``S`` gates.  All gates in
    this pool preserve global boson-number parity.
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
