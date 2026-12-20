"""Finite basis dimensions and the interacting bosonic Kitaev chain."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True)
class HarmonicOscillatorSpec:
    cutoff_N: int
    omega: float = 1.0
    hbar: float = 1.0
    num_sites: int = 1

    @property
    def cutoff(self) -> int:
        return int(self.cutoff_N) + 1

    @property
    def dim(self) -> int:
        return self.cutoff

    @property
    def total_dim(self) -> int:
        return self.cutoff ** int(self.num_sites)


def nearest_neighbor_pairs(num_sites: int, periodic: bool = False) -> list[tuple[int, int]]:
    if num_sites < 1:
        raise ValueError("num_sites must be >= 1.")
    pairs = [(i, i + 1) for i in range(num_sites - 1)]
    # For two sites, do not add (1,0), otherwise the same coupling is double-counted.
    if periodic and num_sites > 2:
        pairs.append((num_sites - 1, 0))
    return pairs


def bosonic_kitaev_hamiltonian(
    cutoff: int,
    num_sites: int,
    hopping: float = 1.0,
    pairing: float = 0.5,
    chemical_potential: float = -3.1,
    kerr_interaction: float = 0.0,
    periodic: bool = True,
) -> jnp.ndarray:
    """Bosonic Kitaev chain with an optional onsite Kerr interaction.

    The convention follows the CV-ADAPT-VQE benchmark,

    ``H = -J sum_<ij> (a_i^dag a_j + h.c.)
          -Delta sum_<ij> (a_i a_j + h.c.)
          -mu sum_i n_i - (U/2) sum_i n_i(n_i-1)``.

    With this sign convention ``U < 0`` is repulsive.  Pairing changes total
    occupation by two, so the Hamiltonian preserves global number parity but
    not total particle number.  The returned matrix uses a rectangular local
    cutoff and therefore requires an explicit cutoff-convergence check.
    """
    if cutoff < 1:
        raise ValueError("cutoff must be >= 1.")
    if num_sites < 1:
        raise ValueError("num_sites must be >= 1.")

    dim = cutoff**num_sites
    matrix = np.zeros((dim, dim), dtype=np.complex128)
    bonds = nearest_neighbor_pairs(num_sites, periodic=periodic)

    for col in range(dim):
        occupations = []
        value = col
        for _ in range(num_sites):
            occupations.append(value % cutoff)
            value //= cutoff
        occupations.reverse()

        matrix[col, col] = sum(
            -chemical_potential * n - 0.5 * kerr_interaction * n * (n - 1) for n in occupations
        )

        for i, j in bonds:
            if hopping != 0.0:
                for target, source in ((i, j), (j, i)):
                    if occupations[source] == 0 or occupations[target] + 1 >= cutoff:
                        continue
                    moved = list(occupations)
                    amplitude = np.sqrt((moved[target] + 1) * moved[source])
                    moved[target] += 1
                    moved[source] -= 1
                    row = 0
                    for occupation in moved:
                        row = row * cutoff + occupation
                    matrix[row, col] -= hopping * amplitude

            if pairing != 0.0:
                # a_i a_j and its Hermitian conjugate.  The implementation
                # also handles the two-site open-chain case without double
                # counting the sole bond.
                if occupations[i] > 0 and occupations[j] > 0:
                    moved = list(occupations)
                    amplitude = np.sqrt(moved[i] * moved[j])
                    moved[i] -= 1
                    moved[j] -= 1
                    row = 0
                    for occupation in moved:
                        row = row * cutoff + occupation
                    matrix[row, col] -= pairing * amplitude
                if occupations[i] + 1 < cutoff and occupations[j] + 1 < cutoff:
                    moved = list(occupations)
                    amplitude = np.sqrt((moved[i] + 1) * (moved[j] + 1))
                    moved[i] += 1
                    moved[j] += 1
                    row = 0
                    for occupation in moved:
                        row = row * cutoff + occupation
                    matrix[row, col] -= pairing * amplitude

    return jnp.asarray(matrix, dtype=jnp.complex128)


def free_energy_from_eigenvalues(eigenvalues, beta: float) -> float:
    """Exact free energy of a finite spectrum, evaluated stably."""
    if beta <= 0:
        raise ValueError("beta must be > 0.")
    values = np.asarray(eigenvalues, dtype=float).ravel()
    if values.size < 1 or not np.all(np.isfinite(values)):
        raise ValueError("eigenvalues must be a nonempty finite array.")
    minimum = float(np.min(values))
    log_partition = -beta * minimum + float(np.log(np.sum(np.exp(-beta * (values - minimum)))))
    return -log_partition / beta


def rank_truncated_free_energy(eigenvalues, beta: float, m: int) -> float:
    """Free energy after retaining and renormalizing the lowest ``m`` levels."""
    values = np.sort(np.asarray(eigenvalues, dtype=float).ravel())
    if m < 1 or m > values.size:
        raise ValueError(f"m must satisfy 1 <= m <= {values.size}; got {m}.")
    return free_energy_from_eigenvalues(values[:m], beta)
