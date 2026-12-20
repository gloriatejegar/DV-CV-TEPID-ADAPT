"""Fixed-number Bose-Hubbard and fixed-parity Kitaev sectors.

The dense and sparse Bose-Hubbard matrices use the same basis order,
with the leftmost occupation in descending order.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import product
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import sparse as jsparse

jax.config.update("jax_enable_x64", True)


def fixed_parity_basis(
    cutoff: int,
    num_sites: int,
    parity: str | int = "even",
) -> list[tuple[int, ...]]:
    """List the parity sector in tensor-product order with cutoff levels per site."""
    if cutoff < 1:
        raise ValueError("cutoff must be >= 1.")
    if num_sites < 1:
        raise ValueError("num_sites must be >= 1.")
    if isinstance(parity, str):
        key = parity.strip().lower()
        if key not in {"even", "odd"}:
            raise ValueError("parity must be 'even', 'odd', 0, or 1.")
        parity_value = 0 if key == "even" else 1
    else:
        parity_value = int(parity)
        if parity_value not in {0, 1}:
            raise ValueError("parity must be 'even', 'odd', 0, or 1.")

    return [
        tuple(int(number) for number in state)
        for state in product(range(cutoff), repeat=num_sites)
        if sum(state) % 2 == parity_value
    ]


def fock_index(occupations: Sequence[int], cutoff: int) -> int:
    """Return the tensor-product index of one occupation tuple."""
    index = 0
    for occupation in occupations:
        number = int(occupation)
        if number < 0 or number >= cutoff:
            raise ValueError(f"Occupation {number} lies outside the local cutoff {cutoff}.")
        index = index * cutoff + number
    return index


def restrict_matrix_to_fock_basis(
    matrix,
    basis: Sequence[tuple[int, ...]],
    cutoff: int,
) -> jnp.ndarray:
    """Restrict a full tensor-product matrix to an ordered Fock basis."""
    if not basis:
        raise ValueError("basis must contain at least one state.")
    indices = jnp.asarray(
        [fock_index(state, cutoff) for state in basis],
        dtype=jnp.int32,
    )
    dense = matrix_to_dense(matrix)
    return dense[jnp.ix_(indices, indices)]


def diagonal_energy_ordered_states(
    hamiltonian,
    basis: Sequence[tuple[int, ...]],
    rank: int,
) -> list[tuple[int, ...]]:
    """Select computational reference states by diagonal Hamiltonian energy."""
    if rank < 1 or rank > len(basis):
        raise ValueError(f"rank must lie in [1,{len(basis)}].")
    diagonal = np.real(np.diag(np.asarray(matrix_to_dense(hamiltonian))))
    if diagonal.size != len(basis):
        raise ValueError("The Hamiltonian dimension must equal the number of basis states.")
    order = sorted(
        range(len(basis)),
        key=lambda index: (float(diagonal[index]), tuple(basis[index])),
    )
    return [tuple(basis[index]) for index in order[: int(rank)]]


def bkc_occupation_aware_reference_states(
    hamiltonian,
    basis: Sequence[tuple[int, ...]],
    rank: int,
) -> list[tuple[int, ...]]:
    """Allocate BKC references by the energies of the fixed-number blocks.

    Within each block, order Fock states by diagonal energy and break ties by
    occupation balance. Increasing the rank preserves the reference prefix.
    """
    if rank < 1 or rank > len(basis):
        raise ValueError(f"rank must lie in [1,{len(basis)}].")
    states = [tuple(int(number) for number in state) for state in basis]
    if len(set(states)) != len(states):
        raise ValueError("basis must contain distinct Fock states.")
    if len({sum(state) % 2 for state in states}) != 1:
        raise ValueError("basis must contain only one parity sector.")

    dense = np.asarray(matrix_to_dense(hamiltonian))
    if dense.shape != (len(states), len(states)):
        raise ValueError("The Hamiltonian dimension must equal the number of basis states.")
    diagonal = np.real(np.diag(dense))
    by_number: defaultdict[int, list[int]] = defaultdict(list)
    for index, state in enumerate(states):
        by_number[sum(state)].append(index)

    proxy_levels: list[tuple[float, int, int]] = []
    fock_candidates: dict[int, list[int]] = {}
    for number, indices in by_number.items():
        block = dense[np.ix_(indices, indices)]
        for level, energy in enumerate(np.linalg.eigvalsh(block)):
            proxy_levels.append((float(energy), number, level))
        fock_candidates[number] = sorted(
            indices,
            key=lambda index: (
                float(diagonal[index]),
                sum(occupation * occupation for occupation in states[index]),
                states[index],
            ),
        )

    # Quantization makes symmetry-enforced cross-sector degeneracies stable
    # against floating-point eigensolver noise.  Prefer lower occupation when
    # proxy energies coincide, without changing any physical energy value.
    proxy_levels.sort(key=lambda entry: (round(entry[0], 10), entry[1], entry[2]))
    selected_per_number: defaultdict[int, int] = defaultdict(int)
    selected: list[tuple[int, ...]] = []
    for _, number, _ in proxy_levels[:rank]:
        index = fock_candidates[number][selected_per_number[number]]
        selected.append(states[index])
        selected_per_number[number] += 1
    return selected


def select_bkc_reference_states(
    hamiltonian,
    basis: Sequence[tuple[int, ...]],
    rank: int,
    strategy: str = "occupation_aware",
) -> list[tuple[int, ...]]:
    """Select BKC Fock states by occupation or diagonal energy."""
    if strategy == "occupation_aware":
        return bkc_occupation_aware_reference_states(hamiltonian, basis, rank)
    if strategy == "diagonal_energy":
        return diagonal_energy_ordered_states(hamiltonian, basis, rank)
    raise ValueError("BKC reference selection must be 'occupation_aware' or 'diagonal_energy'.")


def fixed_number_basis(
    num_bosons: int,
    num_sites: int,
    cutoff: int | None = None,
) -> list[tuple[int, ...]]:
    """List occupations with the given particle number and optional local cutoff."""
    if num_bosons < 0:
        raise ValueError("num_bosons must be >= 0.")
    if num_sites < 1:
        raise ValueError("num_sites must be >= 1.")
    if cutoff is not None and cutoff < 1:
        raise ValueError("cutoff must be >= 1 when provided.")

    states: list[tuple[int, ...]] = []

    def visit(site: int, remaining: int, prefix: tuple[int, ...]) -> None:
        if site == num_sites - 1:
            occupation = remaining
            if cutoff is None or occupation < cutoff:
                states.append(prefix + (occupation,))
            return
        maximum = remaining if cutoff is None else min(remaining, cutoff - 1)
        for occupation in range(maximum, -1, -1):
            visit(site + 1, remaining - occupation, prefix + (occupation,))

    visit(0, int(num_bosons), ())
    if not states:
        raise ValueError(
            f"The N_B={num_bosons} sector is empty for num_sites={num_sites} and cutoff={cutoff}."
        )
    return states


def nearest_neighbor_bonds(
    num_sites: int,
    periodic: bool = False,
) -> list[tuple[int, int]]:
    if num_sites < 1:
        raise ValueError("num_sites must be >= 1.")
    bonds = [(site, site + 1) for site in range(num_sites - 1)]
    # Avoid counting the only two-site bond twice.
    if periodic and num_sites > 2:
        bonds.append((num_sites - 1, 0))
    return bonds


def _bose_hubbard_sector_entries(
    basis: Sequence[tuple[int, ...]],
    hopping: float,
    interaction: float,
    chemical_potential: float,
    periodic: bool,
) -> tuple[np.ndarray, np.ndarray]:
    position = {occupation: index for index, occupation in enumerate(basis)}
    num_sites = len(basis[0])
    entries: defaultdict[tuple[int, int], complex] = defaultdict(complex)

    for column, occupations_tuple in enumerate(basis):
        occupations = list(occupations_tuple)
        entries[(column, column)] += sum(
            -0.5 * interaction * number * (number - 1) - chemical_potential * number
            for number in occupations
        )
        if hopping == 0.0:
            continue

        for left, right in nearest_neighbor_bonds(num_sites, periodic=periodic):
            for target, source in ((left, right), (right, left)):
                if occupations[source] == 0:
                    continue
                moved = list(occupations)
                amplitude = math_sqrt((moved[target] + 1) * moved[source])
                moved[target] += 1
                moved[source] -= 1
                row = position.get(tuple(moved))
                if row is not None:
                    entries[(row, column)] -= hopping * amplitude

    # Keep explicit zeros out of the sparse structure.
    nonzero = [
        (row, column, value) for (row, column), value in sorted(entries.items()) if abs(value) > 0.0
    ]
    if not nonzero:
        return (
            np.empty((0,), dtype=np.complex128),
            np.empty((0, 2), dtype=np.int32),
        )
    data = np.asarray([value for _, _, value in nonzero], dtype=np.complex128)
    indices = np.asarray(
        [[row, column] for row, column, _ in nonzero],
        dtype=np.int32,
    )
    return data, indices


def math_sqrt(value: int | float) -> float:
    """Small scalar helper kept outside JAX tracing during matrix assembly."""
    return float(np.sqrt(float(value)))


def bose_hubbard_sector_hamiltonian(
    num_bosons: int,
    num_sites: int,
    cutoff: int | None = None,
    hopping: float = 1.0,
    interaction: float = 0.0,
    chemical_potential: float = 0.0,
    periodic: bool = False,
    storage: str = "dense",
) -> tuple[jnp.ndarray | jsparse.BCOO, list[tuple[int, ...]]]:
    """Build the Bose-Hubbard Hamiltonian in the fixed-number basis.

    H = -J sum_<ij> (a_i^dag a_j + a_j^dag a_i)
        - (U/2) sum_i n_i(n_i-1) - mu sum_i n_i.

    Negative U gives repulsion and positive U gives attraction.
    """
    storage_key = str(storage).lower().replace("-", "_")
    if storage_key not in {"dense", "bcoo", "sparse"}:
        raise ValueError("storage must be 'dense' or 'bcoo'.")

    basis = fixed_number_basis(num_bosons, num_sites, cutoff=cutoff)
    data_np, indices_np = _bose_hubbard_sector_entries(
        basis=basis,
        hopping=float(hopping),
        interaction=float(interaction),
        chemical_potential=float(chemical_potential),
        periodic=bool(periodic),
    )
    data = jnp.asarray(data_np, dtype=jnp.complex128)
    indices = jnp.asarray(indices_np, dtype=jnp.int32)
    shape = (len(basis), len(basis))

    if storage_key in {"bcoo", "sparse"}:
        matrix = jsparse.BCOO((data, indices), shape=shape)
        return matrix, basis

    rows = indices[:, 0]
    columns = indices[:, 1]
    matrix = jnp.zeros(shape, dtype=jnp.complex128).at[rows, columns].add(data)
    return matrix, basis


def matrix_to_dense(matrix) -> jnp.ndarray:
    """Return a dense JAX array for either a dense or JAX sparse matrix."""
    if isinstance(matrix, jsparse.JAXSparse):
        return matrix.todense()
    return jnp.asarray(matrix)


def matrix_storage_name(matrix) -> str:
    return "bcoo" if isinstance(matrix, jsparse.BCOO) else "dense"
