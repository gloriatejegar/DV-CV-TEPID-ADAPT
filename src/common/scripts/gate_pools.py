"""
gate_pools.py

Gate-pool generation for generic TEPID-ADAPT on harmonic-oscillator
and coupled-oscillator systems.

IMPORTANT DESIGN POINT
----------------------
The optimizer does not hard-code which gates are in the pool. It only expects
a list of tuples

    (gate_name, [target_modes], num_params)

For example:

    [("R", [0], 1), ("BS", [0, 1], 2), ("CK", [0, 1], 1)]

The number of target modes is inferred from len(target_modes).
The number of variational parameters is explicitly given by num_params.

If you add ("BS", [i, j], 2) here, the optimizer knows how to apply the BS gate
through the gate registry in tepid_ho_ansatz.py. You should not need to modify
the optimizer/free-energy code when changing the pool, as long as the gate name
exists in the registry.
"""

from __future__ import annotations

from typing import List, Tuple

Gate = Tuple[str, List[int], int]
GatePool = List[Gate]


# Default number of real variational parameters for the gates currently
# implemented in gates_opt.py.
#
# R(theta)              -> 1 parameter
# K(kappa)              -> 1 parameter
# CK(kappa)             -> 1 parameter
# D(r, phi)             -> 2 parameters
# S(r, phi)             -> 2 parameters
# BS(theta, phi)        -> 2 parameters
# BSY(theta), BSX(theta)-> 1 parameter hopping quadratures
# PBY(theta), PBX(theta)-> 1 parameter pair-hopping quadratures
# DH0/1X/Y(theta)      -> 1 parameter density-assisted hopping
# S2(r, theta)          -> 2 parameters
# SU/S2U                -> 2 parameters, unitary hard-wall squeezing
# BSU                    -> 2 parameters, unitary hard-wall beam splitter
GATE_NUM_PARAMS = {
    "R": 1,
    "K": 1,
    "CK": 1,
    "D": 2,
    "S": 2,
    "BS": 2,
    "BSY": 1,
    "BSX": 1,
    "PBY": 1,
    "PBX": 1,
    "DH0Y": 1,
    "DH0X": 1,
    "DH1Y": 1,
    "DH1X": 1,
    "S2": 2,
    "SU": 2,
    "S2U": 2,
    "BSU": 2,
    "JCN": 1,
    "JCZ": 1,
    "JCRX": 1,
    "JCRY": 1,
    "JCBX": 1,
    "JCBY": 1,
    "JCQX": 1,
    "JCQY": 1,
}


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
        raise ValueError(
            f"Unknown gate {name!r}. Add its parameter count to GATE_NUM_PARAMS."
        )

    return (key, list(targets), int(GATE_NUM_PARAMS[key]))


def generate_gate_pool_HO_nearest_neighbor(
    num_modes: int,
    periodic: bool = False,
    include_R: bool = True,
    include_K: bool = True,
    include_S: bool = False,
    include_D: bool = False,
    include_BS: bool = True,
    include_CK: bool = True,
    include_S2: bool = False,
) -> GatePool:
    """
    Nearest-neighbor harmonic-oscillator / coupled-oscillator CV gate pool.

    Single-mode gates:
        R  : phase rotation
        K  : Kerr
        S  : single-mode squeezing
        D  : displacement

    Two-mode nearest-neighbor gates:
        BS : beamsplitter
        CK : cross-Kerr
        S2 : two-mode squeezing

    Notes
    -----
    This function only defines which candidate gates are available.
    The actual implementation of each gate is handled by the gate registry in
    tepid_ho_ansatz.py.
    """
    pool: GatePool = []
    pairs = nearest_neighbor_pairs(num_modes=num_modes, periodic=periodic)

    if include_BS:
        for i, j in pairs:
            pool.append(gate("BS", [i, j]))

    if include_S2:
        for i, j in pairs:
            pool.append(gate("S2", [i, j]))

    if include_CK:
        for i, j in pairs:
            pool.append(gate("CK", [i, j]))

    if include_R:
        for m in range(num_modes):
            pool.append(gate("R", [m]))

    if include_K:
        for m in range(num_modes):
            pool.append(gate("K", [m]))

    if include_S:
        for m in range(num_modes):
            pool.append(gate("S", [m]))

    if include_D:
        for m in range(num_modes):
            pool.append(gate("D", [m]))

    return pool


def generate_gate_pool_HO_all_to_all(
    num_modes: int,
    include_R: bool = True,
    include_K: bool = True,
    include_S: bool = False,
    include_D: bool = False,
    include_BS: bool = True,
    include_CK: bool = True,
    include_S2: bool = False,
) -> GatePool:
    """
    All-to-all harmonic-oscillator / coupled-oscillator CV gate pool.

    This is useful when the Hamiltonian has long-range mode couplings or when
    you want ADAPT to choose interactions between any pair of modes.
    """
    pool: GatePool = []
    pairs = all_to_all_pairs(num_modes)

    if include_BS:
        for i, j in pairs:
            pool.append(gate("BS", [i, j]))

    if include_S2:
        for i, j in pairs:
            pool.append(gate("S2", [i, j]))

    if include_CK:
        for i, j in pairs:
            pool.append(gate("CK", [i, j]))

    if include_R:
        for m in range(num_modes):
            pool.append(gate("R", [m]))

    if include_K:
        for m in range(num_modes):
            pool.append(gate("K", [m]))

    if include_S:
        for m in range(num_modes):
            pool.append(gate("S", [m]))

    if include_D:
        for m in range(num_modes):
            pool.append(gate("D", [m]))

    return pool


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
    pairs = all_to_all_pairs(num_modes) if all_to_all else nearest_neighbor_pairs(
        num_modes=num_modes,
        periodic=periodic,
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


def generate_gate_pool_BH_canonical_all_to_all(num_modes: int) -> GatePool:
    """Canonical number-conserving gates on every unordered mode pair."""
    return generate_gate_pool_HO_number_conserving(
        num_modes=num_modes,
        all_to_all=True,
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


def generate_gate_pool_BH_generalized(
    num_modes: int,
    periodic: bool = False,
    *,
    all_to_all: bool = False,
    include_pair_hopping: bool = True,
) -> GatePool:
    """Generalized number-conserving Bose--Hubbard ADAPT pool.

    Unlike the canonical two-parameter beam splitter, ``BSY`` and ``BSX``
    expose both one-body hopping quadratures as independent tangent directions
    at zero angle.  ``PBY`` and ``PBX`` add the corresponding two-boson
    transfer excitations.  These are the bosonic analogues of generalized
    one- and two-body excitation directions used in fermionic ADAPT.
    """
    pairs = all_to_all_pairs(num_modes) if all_to_all else nearest_neighbor_pairs(
        num_modes=num_modes,
        periodic=periodic,
    )
    pool: GatePool = []
    for i, j in pairs:
        pool.extend((gate("BSY", [i, j]), gate("BSX", [i, j])))
    if include_pair_hopping:
        for i, j in pairs:
            pool.extend((gate("PBY", [i, j]), gate("PBX", [i, j])))
    for mode in range(num_modes):
        pool.extend((gate("R", [mode]), gate("K", [mode])))
    for i, j in pairs:
        pool.append(gate("CK", [i, j]))
    return pool


def generate_gate_pool_BH_canonical_plus_pairs(
    num_modes: int,
    periodic: bool = False,
) -> GatePool:
    """Canonical Bose--Hubbard pool augmented only by pair transfers."""
    pool = generate_gate_pool_BH_canonical(num_modes, periodic=periodic)
    for i, j in nearest_neighbor_pairs(num_modes, periodic=periodic):
        pool.extend((gate("PBY", [i, j]), gate("PBX", [i, j])))
    return pool


def generate_gate_pool_BH_canonical_all_to_all_plus_pairs(
    num_modes: int,
) -> GatePool:
    """All-to-all canonical Bose--Hubbard pool plus pair transfers.

    This connectivity-matched extension is a diagnostic for trajectories that
    may be spending several nearest-neighbor gates synthesizing one long-range
    number-conserving excitation.
    """
    pool = generate_gate_pool_BH_canonical_all_to_all(num_modes)
    for i, j in all_to_all_pairs(num_modes):
        pool.extend((gate("PBY", [i, j]), gate("PBX", [i, j])))
    return pool


def generate_gate_pool_BH_canonical_plus_doubles(
    num_modes: int,
    periodic: bool = False,
) -> GatePool:
    """Canonical pool plus pair and density-assisted two-body excitations."""
    pool = generate_gate_pool_BH_canonical_plus_pairs(
        num_modes,
        periodic=periodic,
    )
    for i, j in nearest_neighbor_pairs(num_modes, periodic=periodic):
        for name in ("DH0Y", "DH0X", "DH1Y", "DH1X"):
            pool.append(gate(name, [i, j]))
    return pool


def generate_gate_pool(
    num_modes: int,
    periodic: bool = False,
) -> GatePool:
    """
    Default pool used by the generic TEPID runner.

    Edit this function when you want to change the candidate pool for a run.
    The rest of the TEPID code will automatically dispatch each gate by name.

    Default choice:
        nearest-neighbor HO/coupled-oscillator pool with BS, CK, R, and K.
    """
    return generate_gate_pool_HO_nearest_neighbor(
        num_modes=num_modes,
        periodic=periodic,
        include_R=True,
        include_K=True,
        include_S=False,
        include_D=False,
        include_BS=True,
        include_CK=True,
        include_S2=False,
    )
