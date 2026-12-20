"""Fock-space gates. The beam-splitter recurrence follows Strawberry Fields."""

from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import eigh_tridiagonal

# Enable 64-bit precision for accurate matrix elements in Fock basis
jax.config.update("jax_enable_x64", True)


@lru_cache(maxsize=None)
def _hard_wall_spectral_blocks(
    gate: str, cutoff: int
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...]:
    """Diagonalize the parameter-independent hard-wall coupling chains once.

    In each symmetry block, a diagonal phase change turns the real
    skew-symmetric zero-phase generator into ``-1j`` times a real symmetric
    tridiagonal matrix.  The block eigenvectors are constants with respect to
    both variational gate parameters and can be reused by JAX differentiation.
    """
    if cutoff < 1:
        raise ValueError("cutoff must be positive")
    if gate == "SU":
        chains = [np.arange(parity, cutoff, 2) for parity in (0, 1)]
        chains = [chain for chain in chains if chain.size]
    elif gate == "BSU":
        chains = [
            np.asarray(
                [
                    first * cutoff + total - first
                    for first in range(
                        max(0, total - cutoff + 1),
                        min(cutoff - 1, total) + 1,
                    )
                ],
                dtype=np.int32,
            )
            for total in range(2 * cutoff - 1)
        ]
    elif gate == "S2U":
        chains = [
            np.asarray(
                [
                    first * cutoff + first - difference
                    for first in range(cutoff)
                    if 0 <= first - difference < cutoff
                ],
                dtype=np.int32,
            )
            for difference in range(1 - cutoff, cutoff)
        ]
    else:
        raise ValueError(f"unsupported hard-wall gate {gate!r}")

    blocks = []
    for indices in chains:
        if gate == "SU":
            occupations = indices[:-1].astype(np.float64)
            off_diagonal = 0.5 * np.sqrt((occupations + 1.0) * (occupations + 2.0))
        else:
            first = (indices[:-1] // cutoff).astype(np.float64)
            second = (indices[:-1] % cutoff).astype(np.float64)
            if gate == "BSU":
                off_diagonal = np.sqrt((first + 1.0) * second)
            else:
                off_diagonal = np.sqrt((first + 1.0) * (second + 1.0))

        if indices.size == 1:
            eigenvalues = np.zeros(1, dtype=np.float64)
            eigenvectors = np.ones((1, 1), dtype=np.float64)
        else:
            eigenvalues, eigenvectors = eigh_tridiagonal(
                np.zeros(indices.size, dtype=np.float64), off_diagonal
            )
        blocks.append((indices, eigenvalues, eigenvectors))
    return tuple(blocks)


def _hard_wall_unitary_from_blocks(
    amplitude: float, phase: float, cutoff: int, gate: str
) -> jnp.ndarray:
    """Reassemble an exact finite-cutoff unitary from cached spectral blocks."""
    dimension = cutoff if gate == "SU" else cutoff * cutoff
    result = jnp.zeros((dimension, dimension), dtype=jnp.complex128)
    # The lower off-diagonal of the original generator is positive for BSU
    # and negative for SU/S2U.  These gauges restore that sign and the gate's
    # optical phase after diagonalizing a positive real coupling chain.
    step_phase = phase + 0.5 * jnp.pi if gate == "BSU" else -phase - 0.5 * jnp.pi
    for indices, eigenvalues, eigenvectors in _hard_wall_spectral_blocks(gate, cutoff):
        vectors = jnp.asarray(eigenvectors, dtype=jnp.complex128)
        eigenphases = jnp.exp(-1j * amplitude * jnp.asarray(eigenvalues))
        block = (vectors * eigenphases[jnp.newaxis, :]) @ vectors.T
        gauge = jnp.exp(1j * step_phase * jnp.arange(indices.size, dtype=jnp.float64))
        block = gauge[:, jnp.newaxis] * block * jnp.conj(gauge)[jnp.newaxis, :]
        result = result.at[indices[:, None], indices[None, :]].set(block)
    return result


@partial(jax.jit, static_argnames=("cutoff",))
def rotation(theta: float, cutoff: int) -> jnp.ndarray:
    """
    Computes rotation gate R(theta) = exp(i * theta * n) in Fock basis.

    Diagonal operator: each Fock state |n> picks up a phase exp(i*theta*n).
    """
    n = jnp.arange(cutoff, dtype=jnp.float64)
    return jnp.diag(jnp.exp(1j * theta * n)).astype(jnp.complex128)


@partial(jax.jit, static_argnames=("cutoff",))
def kerr(kappa: float, cutoff: int) -> jnp.ndarray:
    """
    Single-mode Kerr nonlinearity: K(kappa) = exp(i * kappa * n^2)

    Diagonal operator applying nonlinear phase proportional to n^2.
    """
    n = jnp.arange(cutoff, dtype=jnp.float64)
    return jnp.diag(jnp.exp(1j * kappa * n**2)).astype(jnp.complex128)


@partial(jax.jit, static_argnames=("cutoff",))
def cross_kerr(kappa: float, cutoff: int) -> jnp.ndarray:
    """
    Two-mode cross-Kerr: CK(kappa) = exp(i * kappa * n1 * n2)

    Diagonal in the two-mode Fock basis, phases proportional to n1*n2.
    """
    n1 = jnp.arange(cutoff, dtype=jnp.float64)[None, :]
    n2 = jnp.arange(cutoff, dtype=jnp.float64)[:, None]

    n1n2 = jnp.ravel(n1 * n2)

    return jnp.diag(jnp.exp(1j * kappa * n1n2)).astype(jnp.complex128)


@partial(jax.jit, static_argnames=("cutoff",))
def squeezing_truncated_unitary(r: float, theta: float, cutoff: int) -> jnp.ndarray:
    """Hard-wall unitary squeezing using cached parity-block spectra."""
    return _hard_wall_unitary_from_blocks(r, theta, cutoff, "SU")


@partial(jax.jit, static_argnames=("cutoff",))
def beamsplitter(theta: float, phi: float, cutoff: int) -> jnp.ndarray:
    """
    Beamsplitter: BS(θ, φ) = exp( θ * ( e^{i φ} a† b - e^{-i φ} a b† ) )

    Two-mode beamsplitter operator in Fock basis.

    Uses a 4D tensor Z[cutoff, cutoff, cutoff, cutoff] and recurrence
    relations along ranks 3 and 4 to fill matrix elements.

    Physical mask ensures total photon number conservation.
    Returns flattened matrix of shape (cutoff^2, cutoff^2).
    """
    sqrt_n = jnp.sqrt(jnp.arange(cutoff, dtype=jnp.complex128))
    ct = jnp.cos(theta)
    st = jnp.sin(theta) * jnp.exp(1j * phi)

    R02 = ct
    R12 = st
    R03 = -jnp.conj(st)
    R13 = ct

    Z = jnp.zeros((cutoff, cutoff, cutoff, cutoff), dtype=jnp.complex128)
    Z = Z.at[0, 0, 0, 0].set(1.0)

    # Rank-3 and rank-4 recursions populate 4D tensor
    def loop_rank3(p, z_acc):
        prev_slice = z_acc[:, :, p - 1, 0]
        t1_slice = jnp.roll(prev_slice, 1, axis=0).at[0, :].set(0.0)
        t2_slice = jnp.roll(prev_slice, 1, axis=1).at[:, 0].set(0.0)
        sqrt_m_mat = sqrt_n.reshape(-1, 1)
        sqrt_n_mat = sqrt_n.reshape(1, -1)
        inv_sqrt_p = 1.0 / jnp.sqrt(p)
        new_slice = (
            R02 * sqrt_m_mat * inv_sqrt_p * t1_slice + R12 * sqrt_n_mat * inv_sqrt_p * t2_slice
        )
        m_grid, n_grid = jnp.meshgrid(jnp.arange(cutoff), jnp.arange(cutoff), indexing="ij")
        new_slice = jnp.where(m_grid + n_grid == p, new_slice, 0.0)
        z_acc = z_acc.at[:, :, p, 0].set(new_slice)
        return z_acc

    if cutoff > 1:
        Z = jax.lax.fori_loop(1, cutoff, loop_rank3, Z)

    def loop_rank4(q, z_acc):
        prev_slice = z_acc[:, :, :, q - 1]
        t1 = jnp.roll(prev_slice, 1, axis=0).at[0, :, :].set(0.0)
        t2 = jnp.roll(prev_slice, 1, axis=1).at[:, 0, :].set(0.0)
        inv_sqrt_q = 1.0 / jnp.sqrt(q)
        sqrt_m_tens = sqrt_n.reshape(-1, 1, 1)
        sqrt_n_tens = sqrt_n.reshape(1, -1, 1)
        new_slice = R03 * sqrt_m_tens * inv_sqrt_q * t1 + R13 * sqrt_n_tens * inv_sqrt_q * t2
        m_idx = jnp.arange(cutoff).reshape(-1, 1, 1)
        n_idx = jnp.arange(cutoff).reshape(1, -1, 1)
        p_idx = jnp.arange(cutoff).reshape(1, 1, -1)
        mask = m_idx + n_idx == p_idx + q
        new_slice = jnp.where(mask, new_slice, 0.0)
        z_acc = z_acc.at[:, :, :, q].set(new_slice)
        return z_acc

    if cutoff > 1:
        Z = jax.lax.fori_loop(1, cutoff, loop_rank4, Z)

    return Z.reshape(cutoff * cutoff, cutoff * cutoff)


@partial(jax.jit, static_argnames=("cutoff",))
def beamsplitter_truncated_unitary(theta: float, phi: float, cutoff: int) -> jnp.ndarray:
    """Hard-wall unitary beam splitter using cached total-number blocks."""
    return _hard_wall_unitary_from_blocks(theta, phi, cutoff, "BSU")


@partial(jax.jit, static_argnames=("cutoff",))
def two_mode_squeezing_truncated_unitary(r: float, theta: float, cutoff: int) -> jnp.ndarray:
    """Hard-wall unitary two-mode squeezing using cached difference blocks."""
    return _hard_wall_unitary_from_blocks(r, theta, cutoff, "S2U")
