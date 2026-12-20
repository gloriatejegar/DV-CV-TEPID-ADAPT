"""Jaynes-Cummings-Hubbard dynamics in a fixed excitation sector."""

from __future__ import annotations

from functools import lru_cache
from itertools import combinations, product
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)


def diagonal_energy_reference_indices(
    hamiltonian: jnp.ndarray,
    rank: int,
) -> tuple[int, ...]:
    """Select the lowest diagonal-energy computational references."""
    diagonal = np.real(np.diag(np.asarray(hamiltonian, dtype=np.complex128)))
    rank_value = int(rank)
    if rank_value < 1 or rank_value > diagonal.size:
        raise ValueError(f"rank must satisfy 1 <= rank <= {diagonal.size}.")
    order = np.argsort(diagonal, kind="stable")
    return tuple(int(index) for index in order[:rank_value])


# Lattice JCH extends, rather than replaces, the single-cavity backend above.
# Labels are (n_0,...,n_{L-1}, e_0,...,e_{L-1}); e_r is 0 or 1.
@lru_cache(maxsize=32)
def jch_sector_basis(
    num_sites: int = 3,
    total_excitation: int = 4,
    boson_cutoff: int = 5,
) -> tuple[tuple[int, ...], ...]:
    """Complete finite-cutoff Q sector, with deterministic balanced tie order.

    For D>=Q+1 it is the complete, unregulated canonical sector. Reference
    order uses only product occupations, never exact target eigenvectors.
    """
    if num_sites < 1 or total_excitation < 0 or boson_cutoff < 1:
        raise ValueError("Require L>=1, Q>=0, D>=1.")
    states = [
        n + e
        for n in product(range(boson_cutoff), repeat=num_sites)
        for e in product((0, 1), repeat=num_sites)
        if sum(n) + sum(e) == total_excitation
    ]
    if not states:
        raise ValueError("The requested excitation sector is empty.")
    return tuple(
        sorted(
            states,
            key=lambda state: (
                sum((state[r] + state[num_sites + r]) ** 2 for r in range(num_sites)),
                state,
            ),
        )
    )


def jch_bonds(num_sites: int, periodic: bool = True) -> tuple[tuple[int, int], ...]:
    bonds = [(r, r + 1) for r in range(num_sites - 1)]
    if periodic and num_sites > 2:
        bonds.append((0, num_sites - 1))
    return tuple(bonds)


@lru_cache(maxsize=64)
def jch_pool_generators(
    num_sites: int = 3,
    total_excitation: int = 4,
    boson_cutoff: int = 5,
) -> dict[str, np.ndarray]:
    """Hermitian, exactly Q-preserving local, hopping and Kerr generators.

    X and Y are the two fixed optical-phase quadratures. Each exponential is
    one physical red-sideband or beam-splitter gate, not a multi-gate macro.
    """
    basis = jch_sector_basis(num_sites, total_excitation, boson_cutoff)
    position = {state: index for index, state in enumerate(basis)}
    dimension = len(basis)
    operators = {}
    for site in range(num_sites):
        number = np.asarray([state[site] for state in basis], dtype=float)
        excitation = np.asarray([state[num_sites + site] for state in basis], dtype=float)
        operators[f"JCHN_{site}"] = np.diag(number).astype(complex)
        operators[f"JCHK_{site}"] = np.diag(number**2).astype(complex)
        operators[f"JCHZ_{site}"] = np.diag(excitation - 0.5).astype(complex)
        transfer = np.zeros((dimension, dimension), dtype=complex)
        for column, state in enumerate(basis):
            if state[num_sites + site] == 0 and state[site] > 0:
                target = list(state)
                target[site] -= 1
                target[num_sites + site] = 1
                transfer[position[tuple(target)], column] = np.sqrt(state[site])
        operators[f"JCHRX_{site}"] = transfer + transfer.conj().T
        operators[f"JCHRY_{site}"] = -1j * (transfer - transfer.conj().T)
    for first, second in combinations(range(num_sites), 2):
        transfer = np.zeros((dimension, dimension), dtype=complex)
        for column, state in enumerate(basis):
            if state[second] > 0 and state[first] < boson_cutoff - 1:
                target = list(state)
                target[first] += 1
                target[second] -= 1
                transfer[position[tuple(target)], column] = np.sqrt(
                    (state[first] + 1) * state[second]
                )
        operators[f"JCHBSX_{first}_{second}"] = transfer + transfer.conj().T
        operators[f"JCHBSY_{first}_{second}"] = -1j * (transfer - transfer.conj().T)
        occupations = np.asarray([state[first] * state[second] for state in basis])
        operators[f"JCHCK_{first}_{second}"] = np.diag(occupations).astype(complex)
    for operator in operators.values():
        operator.flags.writeable = False
    return operators


def jaynes_cummings_hubbard_hamiltonian(
    num_sites: int = 3,
    total_excitation: int = 4,
    boson_cutoff: int = 5,
    hopping: float = 0.1,
    detuning: float = 0.0,
    coupling: float = 1.0,
    periodic: bool = True,
    cavity_frequency: float = 0.0,
) -> tuple[jnp.ndarray, tuple[tuple[int, ...], ...]]:
    """H=omega_c Q + delta sum e + g sum RX - J sum BSX.

    Qubit ground energy is zero, unlike the sigma_z/2 single-cavity convention.
    By default omega_c Q is subtracted; delta=omega_q-omega_c. No lower-
    polariton projection or boson-only parity restriction is performed.
    """
    if not all(np.isfinite(x) for x in (hopping, detuning, coupling, cavity_frequency)):
        raise ValueError("JCH parameters must be finite.")
    if coupling <= 0:
        raise ValueError("The reference coupling g must be positive.")
    basis = jch_sector_basis(num_sites, total_excitation, boson_cutoff)
    operators = jch_pool_generators(num_sites, total_excitation, boson_cutoff)
    matrix = np.eye(len(basis), dtype=complex) * cavity_frequency * total_excitation
    matrix += np.diag([detuning * sum(state[num_sites:]) for state in basis])
    for site in range(num_sites):
        matrix += coupling * operators[f"JCHRX_{site}"]
    for first, second in jch_bonds(num_sites, periodic):
        matrix -= hopping * operators[f"JCHBSX_{first}_{second}"]
    return jnp.asarray(matrix), basis


def jch_gate_pool(
    num_sites: int = 3,
    total_excitation: int = 4,
    boson_cutoff: int = 5,
) -> list[tuple[str, list[int], int]]:
    """All-to-all excitation-preserving pool on one encoded sector register.

    Physical sites are encoded in the names; [0] is the optimizer's single
    flattened register, not an assertion that gates act on physical site 0.
    """
    from tepid_ho_ansatz import GATE_REGISTRY

    names = jch_pool_generators(num_sites, total_excitation, boson_cutoff)
    for name in names:
        GATE_REGISTRY.setdefault(name, None)
    return [(name, [0], 1) for name in names]


@lru_cache(maxsize=64)
def jch_global_gate_builders(
    num_sites: int = 3,
    total_excitation: int = 4,
    boson_cutoff: int = 5,
) -> dict[str, Callable]:
    """Cache finite-generator spectra once; change only eigenvalue phases.

    These are exact hard-wall exponentials. Spectra belong to gate
    generators, not the target Hamiltonian or its eigenstates.
    """
    builders = {}
    for name, generator in jch_pool_generators(num_sites, total_excitation, boson_cutoff).items():
        eigenvalues, eigenvectors = np.linalg.eigh(generator)
        values, vectors = jnp.asarray(eigenvalues), jnp.asarray(eigenvectors)

        def build(params, values=values, vectors=vectors):
            return (vectors * jnp.exp(-1j * params[0] * values)) @ vectors.conj().T

        builders[name] = build
    return builders


def jch_rescue_block(
    num_sites: int = 3,
    total_excitation: int = 4,
    boson_cutoff: int = 5,
    periodic: bool = True,
) -> list[tuple[str, list[int], int]]:
    """Hamiltonian-aligned layer: BSX bonds -> RX -> Z -> N (12 gates at L=3).

    Kerr and cross-Kerr are individual ADAPT candidates; this Hamiltonian-
    aligned rescue layer is unchanged. Squeezing is excluded by fixed Q.
    """
    pool = {entry[0]: entry for entry in jch_gate_pool(num_sites, total_excitation, boson_cutoff)}
    names = [f"JCHBSX_{i}_{j}" for i, j in jch_bonds(num_sites, periodic)]
    names += [f"JCH{kind}_{r}" for kind in ("RX", "Z", "N") for r in range(num_sites)]
    return [pool[name] for name in names]
