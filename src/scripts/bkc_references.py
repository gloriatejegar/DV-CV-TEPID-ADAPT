"""Analytical free-ring allocation of BKC Fock references.

Only the allocation uses the auxiliary U=Delta=0 spectrum. The physical
Hamiltonian supplies the initial Boltzmann weights and variational objective.
"""

from __future__ import annotations

from collections import defaultdict
from heapq import heappop, heappush
from math import cos, fsum, isfinite, pi
from numbers import Integral
from typing import Sequence


REFERENCE_SELECTION = "auxiliary_free"
ENERGY_TIE_DIGITS = 12


def canonical_bkc_reference_selection(strategy: str) -> str:
    """The former occupation_aware name now selects the analytical recipe."""
    key = str(strategy).strip().lower()
    if key in {REFERENCE_SELECTION, "occupation_aware"}:
        return REFERENCE_SELECTION
    if key == "diagonal_energy":
        return key
    raise ValueError("BKC reference selection must be 'auxiliary_free' or 'diagonal_energy'.")


def bkc_free_mode_energies(
    num_sites: int, hopping: float, chemical_potential: float, *, periodic: bool = True
) -> tuple[float, ...]:
    """Free-ring dispersion, or the analytical standing waves of an open chain.

    As in the Hamiltonian builder, a two-site ring contains one bond, not two.
    """
    if isinstance(num_sites, bool) or not isinstance(num_sites, Integral) or num_sites < 1:
        raise ValueError("num_sites must be a positive integer.")
    hopping, chemical_potential = float(hopping), float(chemical_potential)
    if not isfinite(hopping) or not isfinite(chemical_potential):
        raise ValueError("The hopping and chemical potential must be finite.")
    if num_sites == 1:
        return (-chemical_potential,)
    momenta = (
        (2 * pi * q / num_sites for q in range(num_sites))
        if periodic and num_sites > 2
        else (pi * q / (num_sites + 1) for q in range(1, num_sites + 1))
    )
    return tuple(-chemical_potential - 2 * hopping * cos(q) for q in momenta)


def bkc_auxiliary_free_reference_states(
    basis: Sequence[tuple[int, ...]],
    rank: int,
    *,
    hopping: float,
    chemical_potential: float,
    periodic: bool = True,
) -> list[tuple[int, ...]]:
    """Take the lowest even/odd auxiliary levels and balanced unused site states.

    A best-first occupation heap includes multiplicities without diagonalizing
    or enumerating all many-body levels up front. Equal auxiliary energies
    prefer smaller particle number. Site-state ties prefer smaller sum(n^2),
    then lexicographic occupation order. The finite supplied basis determines
    available number sectors and their capacities, not a momentum-mode cutoff.

    Nonnegative auxiliary mode energies are required for monotone heap growth.
    This is a reference heuristic at other parameters, not an interacting
    spectrum or an exact finite-hard-wall many-body free spectrum.
    """
    if not basis:
        raise ValueError("basis must contain at least one Fock state.")
    if isinstance(rank, bool) or not isinstance(rank, Integral) or not 1 <= rank <= len(basis):
        raise ValueError(f"rank must be an integer in [1,{len(basis)}].")
    sites = len(basis[0])
    states = []
    for state in basis:
        if len(state) != sites or any(
            isinstance(n, bool) or not isinstance(n, Integral) or n < 0 for n in state
        ):
            raise ValueError("basis must contain equally sized nonnegative integer occupations.")
        states.append(tuple(int(n) for n in state))
    if len(set(states)) != len(states):
        raise ValueError("basis must contain distinct Fock states.")
    if len({sum(state) % 2 for state in states}) != 1:
        raise ValueError("basis must contain only one parity sector.")
    energies = bkc_free_mode_energies(sites, hopping, chemical_potential, periodic=periodic)
    if min(energies) < 0:
        raise ValueError("Auxiliary reference allocation requires nonnegative free-mode energies.")
    scale = max(energies) or 1.0
    by_number = defaultdict(list)
    for state in states:
        by_number[sum(state)].append(state)
    for candidates in by_number.values():
        candidates.sort(key=lambda state: (sum(n * n for n in state), state))
    counts = defaultdict(int)
    maximum_number = max(by_number)
    zero = (0,) * sites
    queue, seen, selected = [(0.0, 0, zero)], {zero}, []
    while queue and len(selected) < rank:
        _, number, occupation = heappop(queue)
        if number in by_number and counts[number] < len(by_number[number]):
            selected.append(by_number[number][counts[number]])
            counts[number] += 1
        if number >= maximum_number:
            continue
        for mode in range(sites):
            following = list(occupation)
            following[mode] += 1
            following = tuple(following)
            if following in seen:
                continue
            seen.add(following)
            energy = fsum(n * e for n, e in zip(following, energies))
            key = round(energy / scale, ENERGY_TIE_DIGITS)
            heappush(queue, (key, number + 1, following))
    if len(selected) != rank:
        raise ValueError("The auxiliary spectrum cannot supply the requested references.")
    return selected
