"""Jaynes--Cummings Hamiltonians and hard-cutoff hybrid gates.

The hybrid basis is ordered as

``|g,0>, ..., |g,D-1>, |e,0>, ..., |e,D-1>``.

Here ``D`` is the bosonic Fock dimension.  Red- and blue-sideband gates are
assembled from their exact two-dimensional excitation-manifold rotations.
The ``sqrt(n+1)`` coupling in successive blocks is the Fock-basis recurrence
induced by the bosonic creation and annihilation operators.  Boundary states
that have no partner inside the cutoff remain unchanged, which makes every
returned gate exactly unitary in the finite numerical Hilbert space.
"""

from __future__ import annotations

from functools import lru_cache, partial
from itertools import combinations, product
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)


GROUND = 0
EXCITED = 1


def hybrid_index(qubit: int, occupation: int, boson_cutoff: int) -> int:
    """Return the flattened hybrid-basis index for ``|qubit, occupation>``."""
    qubit_value = int(qubit)
    occupation_value = int(occupation)
    cutoff_value = int(boson_cutoff)
    if qubit_value not in {GROUND, EXCITED}:
        raise ValueError("qubit must be GROUND=0 or EXCITED=1.")
    if cutoff_value < 1:
        raise ValueError("boson_cutoff must be >= 1.")
    if occupation_value < 0 or occupation_value >= cutoff_value:
        raise ValueError(
            f"occupation must satisfy 0 <= occupation < {cutoff_value}."
        )
    return qubit_value * cutoff_value + occupation_value


def hybrid_basis(boson_cutoff: int) -> tuple[tuple[int, int], ...]:
    """Return basis labels ``(qubit, occupation)`` in matrix order."""
    cutoff_value = int(boson_cutoff)
    if cutoff_value < 1:
        raise ValueError("boson_cutoff must be >= 1.")
    return tuple(
        (qubit, occupation)
        for qubit in (GROUND, EXCITED)
        for occupation in range(cutoff_value)
    )


def jaynes_cummings_hamiltonian(
    boson_cutoff: int,
    cavity_frequency: float = 1.0,
    qubit_frequency: float = 1.0,
    coupling: float = 0.1,
    hbar: float = 1.0,
) -> jnp.ndarray:
    r"""Return the finite-cutoff Jaynes--Cummings Hamiltonian.

    The convention is

    .. math::

       H = \hbar\omega_c a^\dagger a
           + \frac{\hbar\omega_q}{2}\sigma_z
           + \hbar g(a\sigma_+ + a^\dagger\sigma_-).
    """
    cutoff_value = int(boson_cutoff)
    if cutoff_value < 1:
        raise ValueError("boson_cutoff must be >= 1.")
    if cavity_frequency <= 0 or qubit_frequency <= 0 or hbar <= 0:
        raise ValueError("Frequencies and hbar must be positive.")
    if not np.isfinite(coupling):
        raise ValueError("coupling must be finite.")

    dimension = 2 * cutoff_value
    matrix = np.zeros((dimension, dimension), dtype=np.complex128)
    for occupation in range(cutoff_value):
        ground = hybrid_index(GROUND, occupation, cutoff_value)
        excited = hybrid_index(EXCITED, occupation, cutoff_value)
        matrix[ground, ground] = hbar * (
            cavity_frequency * occupation - 0.5 * qubit_frequency
        )
        matrix[excited, excited] = hbar * (
            cavity_frequency * occupation + 0.5 * qubit_frequency
        )

    for occupation in range(cutoff_value - 1):
        excited = hybrid_index(EXCITED, occupation, cutoff_value)
        ground_next = hybrid_index(GROUND, occupation + 1, cutoff_value)
        amplitude = hbar * coupling * np.sqrt(occupation + 1.0)
        matrix[excited, ground_next] = amplitude
        matrix[ground_next, excited] = amplitude

    return jnp.asarray(matrix, dtype=jnp.complex128)


def total_excitation_operator(boson_cutoff: int) -> jnp.ndarray:
    """Return ``a^dagger a + sigma_+ sigma_-`` in the hybrid basis."""
    diagonal = [
        occupation + qubit
        for qubit, occupation in hybrid_basis(boson_cutoff)
    ]
    return jnp.diag(jnp.asarray(diagonal, dtype=jnp.float64)).astype(
        jnp.complex128
    )


@partial(jax.jit, static_argnames=("boson_cutoff",))
def cavity_rotation(theta: float, boson_cutoff: int) -> jnp.ndarray:
    r"""Return ``exp(-i theta a^dagger a)`` on the hybrid space."""
    occupation = jnp.arange(boson_cutoff, dtype=jnp.float64)
    phases = jnp.exp(-1j * theta * occupation)
    return jnp.diag(jnp.concatenate((phases, phases))).astype(jnp.complex128)


@partial(jax.jit, static_argnames=("boson_cutoff",))
def qubit_z_rotation(theta: float, boson_cutoff: int) -> jnp.ndarray:
    r"""Return ``exp(-i theta sigma_z/2)`` on the hybrid space."""
    ground_phase = jnp.exp(0.5j * theta)
    excited_phase = jnp.exp(-0.5j * theta)
    diagonal = jnp.concatenate(
        (
            jnp.full((boson_cutoff,), ground_phase, dtype=jnp.complex128),
            jnp.full((boson_cutoff,), excited_phase, dtype=jnp.complex128),
        )
    )
    return jnp.diag(diagonal)


def _qubit_rotation(
    theta: float,
    boson_cutoff: int,
    axis: str,
) -> jnp.ndarray:
    """Return an exact carrier rotation on the two-level subsystem."""
    half = 0.5 * theta
    cosine = jnp.cos(half)
    sine = jnp.sin(half)
    if axis == "x":
        qubit_gate = jnp.asarray(
            [[cosine, -1j * sine], [-1j * sine, cosine]],
            dtype=jnp.complex128,
        )
    elif axis == "y":
        qubit_gate = jnp.asarray(
            [[cosine, -sine], [sine, cosine]],
            dtype=jnp.complex128,
        )
    else:
        raise ValueError("axis must be 'x' or 'y'.")
    return jnp.kron(qubit_gate, jnp.eye(boson_cutoff, dtype=jnp.complex128))


@partial(jax.jit, static_argnames=("boson_cutoff",))
def qubit_x_rotation(theta: float, boson_cutoff: int) -> jnp.ndarray:
    return _qubit_rotation(theta, boson_cutoff, "x")


@partial(jax.jit, static_argnames=("boson_cutoff",))
def qubit_y_rotation(theta: float, boson_cutoff: int) -> jnp.ndarray:
    return _qubit_rotation(theta, boson_cutoff, "y")


@partial(jax.jit, static_argnames=("boson_cutoff",))
def red_sideband(
    theta: float,
    phase: float,
    boson_cutoff: int,
) -> jnp.ndarray:
    r"""Return the hard-cutoff Jaynes--Cummings (red-sideband) gate.

    Each block rotates ``|e,n>`` and ``|g,n+1>`` by
    ``theta*sqrt(n+1)``.  The construction is exact and unitary at the cutoff.
    """
    dimension = 2 * boson_cutoff
    unitary = jnp.eye(dimension, dtype=jnp.complex128)

    def populate(occupation, matrix):
        rabi_angle = theta * jnp.sqrt(occupation + 1.0)
        cosine = jnp.cos(rabi_angle)
        sine = jnp.sin(rabi_angle)
        excited = boson_cutoff + occupation
        ground_next = occupation + 1
        matrix = matrix.at[excited, excited].set(cosine)
        matrix = matrix.at[ground_next, ground_next].set(cosine)
        matrix = matrix.at[excited, ground_next].set(
            -1j * jnp.exp(1j * phase) * sine
        )
        matrix = matrix.at[ground_next, excited].set(
            -1j * jnp.exp(-1j * phase) * sine
        )
        return matrix

    return jax.lax.fori_loop(0, max(0, boson_cutoff - 1), populate, unitary)


@partial(jax.jit, static_argnames=("boson_cutoff",))
def blue_sideband(
    theta: float,
    phase: float,
    boson_cutoff: int,
) -> jnp.ndarray:
    r"""Return the hard-cutoff anti-JC (blue-sideband) gate.

    Each block rotates ``|g,n>`` and ``|e,n+1>`` by
    ``theta*sqrt(n+1)``.  Boundary states remain exact spectators.
    """
    dimension = 2 * boson_cutoff
    unitary = jnp.eye(dimension, dtype=jnp.complex128)

    def populate(occupation, matrix):
        rabi_angle = theta * jnp.sqrt(occupation + 1.0)
        cosine = jnp.cos(rabi_angle)
        sine = jnp.sin(rabi_angle)
        ground = occupation
        excited_next = boson_cutoff + occupation + 1
        matrix = matrix.at[ground, ground].set(cosine)
        matrix = matrix.at[excited_next, excited_next].set(cosine)
        matrix = matrix.at[ground, excited_next].set(
            -1j * jnp.exp(-1j * phase) * sine
        )
        matrix = matrix.at[excited_next, ground].set(
            -1j * jnp.exp(1j * phase) * sine
        )
        return matrix

    return jax.lax.fori_loop(0, max(0, boson_cutoff - 1), populate, unitary)


def jaynes_cummings_gate_pool(
    *,
    include_blue_sideband: bool = False,
    include_carrier: bool = False,
) -> list[tuple[str, list[int], int]]:
    """Return the minimal Hamiltonian-aligned single-mode ADAPT pool."""
    pool = [
        ("JCN", [0], 1),
        ("JCZ", [0], 1),
        ("JCRX", [0], 1),
        ("JCRY", [0], 1),
    ]
    if include_blue_sideband:
        pool.extend((("JCBX", [0], 1), ("JCBY", [0], 1)))
    if include_carrier:
        pool.extend((("JCQX", [0], 1), ("JCQY", [0], 1)))
    return pool


def jaynes_cummings_global_gate_builders(
    boson_cutoff: int,
) -> dict[str, Callable[[jnp.ndarray], jnp.ndarray]]:
    """Return differentiable full-hybrid-space builders for the optimizer."""
    cutoff_value = int(boson_cutoff)
    if cutoff_value < 1:
        raise ValueError("boson_cutoff must be >= 1.")
    return {
        "JCN": lambda params: cavity_rotation(params[0], cutoff_value),
        "JCZ": lambda params: qubit_z_rotation(params[0], cutoff_value),
        "JCRX": lambda params: red_sideband(params[0], 0.0, cutoff_value),
        "JCRY": lambda params: red_sideband(
            params[0], 0.5 * jnp.pi, cutoff_value
        ),
        "JCBX": lambda params: blue_sideband(params[0], 0.0, cutoff_value),
        "JCBY": lambda params: blue_sideband(
            params[0], 0.5 * jnp.pi, cutoff_value
        ),
        "JCQX": lambda params: qubit_x_rotation(params[0], cutoff_value),
        "JCQY": lambda params: qubit_y_rotation(params[0], cutoff_value),
    }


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
    num_sites: int = 3, total_excitation: int = 4, boson_cutoff: int = 5,
) -> tuple[tuple[int, ...], ...]:
    """Complete finite-cutoff Q sector, with deterministic balanced tie order.

    For D>=Q+1 it is the complete, unregulated canonical sector. Reference
    order uses only product occupations, never exact target eigenvectors.
    """
    if num_sites < 1 or total_excitation < 0 or boson_cutoff < 1:
        raise ValueError("Require L>=1, Q>=0, D>=1.")
    states = [n + e for n in product(range(boson_cutoff), repeat=num_sites)
              for e in product((0, 1), repeat=num_sites)
              if sum(n) + sum(e) == total_excitation]
    if not states:
        raise ValueError("The requested excitation sector is empty.")
    return tuple(sorted(states, key=lambda state: (
        sum((state[r] + state[num_sites + r])**2 for r in range(num_sites)),
        state,
    )))


def jch_bonds(num_sites: int, periodic: bool = True) -> tuple[tuple[int, int], ...]:
    bonds = [(r, r + 1) for r in range(num_sites - 1)]
    if periodic and num_sites > 2:
        bonds.append((0, num_sites - 1))
    return tuple(bonds)


@lru_cache(maxsize=64)
def jch_pool_generators(
    num_sites: int = 3, total_excitation: int = 4, boson_cutoff: int = 5,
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
                    (state[first] + 1) * state[second])
        operators[f"JCHBSX_{first}_{second}"] = transfer + transfer.conj().T
        operators[f"JCHBSY_{first}_{second}"] = -1j * (transfer - transfer.conj().T)
        occupations = np.asarray([state[first] * state[second] for state in basis])
        operators[f"JCHCK_{first}_{second}"] = np.diag(occupations).astype(complex)
    for operator in operators.values():
        operator.flags.writeable = False
    return operators


def jaynes_cummings_hubbard_hamiltonian(
    num_sites: int = 3, total_excitation: int = 4, boson_cutoff: int = 5,
    hopping: float = 0.1, detuning: float = 0.0, coupling: float = 1.0,
    periodic: bool = True, cavity_frequency: float = 0.0,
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
    num_sites: int = 3, total_excitation: int = 4, boson_cutoff: int = 5,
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
    num_sites: int = 3, total_excitation: int = 4, boson_cutoff: int = 5,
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
    num_sites: int = 3, total_excitation: int = 4, boson_cutoff: int = 5,
    periodic: bool = True,
) -> list[tuple[str, list[int], int]]:
    """Hamiltonian-aligned layer: BSX bonds -> RX -> Z -> N (12 gates at L=3).

    Kerr and cross-Kerr are individual ADAPT candidates; this Hamiltonian-
    aligned rescue layer is unchanged. Squeezing is excluded by fixed Q.
    """
    pool = {entry[0]: entry for entry in jch_gate_pool(
        num_sites, total_excitation, boson_cutoff)}
    names = [f"JCHBSX_{i}_{j}" for i, j in jch_bonds(num_sites, periodic)]
    names += [f"JCH{kind}_{r}" for kind in ("RX", "Z", "N") for r in range(num_sites)]
    return [pool[name] for name in names]
