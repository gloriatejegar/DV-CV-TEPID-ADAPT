"""
gates_opt.py

Optimized JAX-compatible implementations of continuous-variable (CV) and hybrid gates
using recurrence relations and cached finite-generator spectral blocks.

These implementations are based on Strawberry Fields' Fock backend and 
are designed for efficient computation with JAX.

Features:
- Supports displacement, rotation, Kerr, cross-Kerr, single-mode squeezing,
  beamsplitter, and two-mode squeezing gates.
- Uses recurrence relations for the original optical gates and cached
  symmetry-block eigensystems for hard-wall-unitary SU, BSU, and S2U.
- JIT-compiled with static Fock cutoff for speed.
"""

from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsp_linalg
import numpy as np
from scipy.linalg import eigh_tridiagonal

# Enable 64-bit precision for accurate matrix elements in Fock basis
jax.config.update("jax_enable_x64", True)


def _two_mode_ladder_operators(cutoff: int) -> tuple[jnp.ndarray, ...]:
    """Return truncated two-mode ladder operators in tensor-product order."""
    amplitudes = jnp.sqrt(jnp.arange(1, cutoff, dtype=jnp.float64))
    annihilation = jnp.diag(amplitudes, k=1).astype(jnp.complex128)
    creation = jnp.conj(annihilation.T)
    identity = jnp.eye(cutoff, dtype=jnp.complex128)
    a0 = jnp.kron(annihilation, identity)
    a1 = jnp.kron(identity, annihilation)
    adag0 = jnp.conj(a0.T)
    adag1 = jnp.conj(a1.T)
    return a0, a1, adag0, adag1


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
            off_diagonal = 0.5 * np.sqrt(
                (occupations + 1.0) * (occupations + 2.0)
            )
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
    step_phase = (
        phase + 0.5 * jnp.pi
        if gate == "BSU"
        else -phase - 0.5 * jnp.pi
    )
    for indices, eigenvalues, eigenvectors in _hard_wall_spectral_blocks(
        gate, cutoff
    ):
        vectors = jnp.asarray(eigenvectors, dtype=jnp.complex128)
        eigenphases = jnp.exp(-1j * amplitude * jnp.asarray(eigenvalues))
        block = (vectors * eigenphases[jnp.newaxis, :]) @ vectors.T
        gauge = jnp.exp(
            1j * step_phase * jnp.arange(indices.size, dtype=jnp.float64)
        )
        block = gauge[:, jnp.newaxis] * block * jnp.conj(gauge)[jnp.newaxis, :]
        result = result.at[indices[:, None], indices[None, :]].set(block)
    return result

# -----------------------------
# DISPLACEMENT GATE D(alpha)
# -----------------------------
@partial(jax.jit, static_argnames=("cutoff",))
def displacement(r: float, phi: float, cutoff: int) -> jnp.ndarray:
    """
    Computes the displacement gate D(alpha) = exp(alpha a^† - alpha* a)
    in the Fock basis using recurrence relations.

    Parameters
    ----------
    r : float
        Magnitude of the displacement
    phi : float
        Phase of the displacement
    cutoff : int
        Maximum Fock level (dimension of Fock space)

    Returns
    -------
    D : jnp.ndarray
        Fock-space matrix of the displacement operator
    """

    # Initial element D[0,0] = exp(-|alpha|^2 / 2)
    d00 = jnp.exp(-0.5 * r**2).astype(jnp.complex128)

    # Initialize Fock-space matrix
    D = jnp.zeros((cutoff, cutoff), dtype=jnp.complex128)
    D = D.at[0, 0].set(d00)  # set first element

    # Precompute sqrt(n) factors for recurrence
    sqrt_n = jnp.sqrt(jnp.arange(cutoff, dtype=jnp.complex128))

    # Complex amplitudes used in recurrence relations
    mu_0 = r * jnp.exp(1j * phi)     # forward recurrence
    mu_1 = -r * jnp.exp(-1j * phi)   # backward recurrence

    # --- Fill first column D[m,0] ---
    def scan_col(carry, m):
        prev_val = carry
        val = (mu_0 / sqrt_n[m]) * prev_val   # recurrence relation
        return val, val

    if cutoff > 1:
        # Apply recurrence for m=1..cutoff-1
        _, col_vals = jax.lax.scan(scan_col, d00, jnp.arange(1, cutoff))
        D = D.at[1:, 0].set(col_vals)

    # --- Fill remaining columns using recurrence ---
    def body_fun(d_mat, n):
        prev_col = d_mat[:, n-1]

        # Term1: contribution from previous column
        term1 = (mu_1 / sqrt_n[n]) * prev_col

        # Term2: contribution from shifted previous column (lower diagonal)
        shifted_prev = jnp.roll(prev_col, 1)
        shifted_prev = shifted_prev.at[0].set(0.0)
        term2 = (sqrt_n / sqrt_n[n]) * shifted_prev

        # Combine contributions
        new_col = term1 + term2

        # Update matrix column
        d_mat = d_mat.at[:, n].set(new_col)
        return d_mat, None

    if cutoff > 1:
        D, _ = jax.lax.scan(body_fun, D, jnp.arange(1, cutoff))

    return D


# -----------------------------
# ROTATION GATE R(theta)
# -----------------------------
@partial(jax.jit, static_argnames=("cutoff",))
def rotation(theta: float, cutoff: int) -> jnp.ndarray:
    """
    Computes rotation gate R(theta) = exp(i * theta * n) in Fock basis.
    
    Diagonal operator: each Fock state |n> picks up a phase exp(i*theta*n).
    """
    n = jnp.arange(cutoff, dtype=jnp.float64)
    return jnp.diag(jnp.exp(1j * theta * n)).astype(jnp.complex128)


@partial(jax.jit, static_argnames=("cutoff",))
def rotation_diag(theta: float, cutoff: int) -> jnp.ndarray:
    """Diagonal of the rotation gate: exp(i * theta * n) for n = 0..cutoff-1."""
    n = jnp.arange(cutoff, dtype=jnp.float64)
    return jnp.exp(1j * theta * n).astype(jnp.complex128)


# -----------------------------
# KERR GATE K(kappa)
# -----------------------------
@partial(jax.jit, static_argnames=("cutoff",))
def kerr(kappa: float, cutoff: int) -> jnp.ndarray:
    """
    Single-mode Kerr nonlinearity: K(kappa) = exp(i * kappa * n^2)
    
    Diagonal operator applying nonlinear phase proportional to n^2.
    """
    n = jnp.arange(cutoff, dtype=jnp.float64)
    return jnp.diag(jnp.exp(1j * kappa * n**2)).astype(jnp.complex128)


@partial(jax.jit, static_argnames=("cutoff",))
def kerr_diag(kappa: float, cutoff: int) -> jnp.ndarray:
    """Diagonal of the Kerr gate: exp(i * kappa * n^2) for n = 0..cutoff-1."""
    n = jnp.arange(cutoff, dtype=jnp.float64)
    return jnp.exp(1j * kappa * n**2).astype(jnp.complex128)


# -----------------------------
# CROSS-KERR GATE CK(kappa)
# -----------------------------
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
def cross_kerr_diag(kappa: float, cutoff: int) -> jnp.ndarray:
    """Diagonal of the cross-Kerr gate as a (cutoff, cutoff) phase matrix: exp(i * kappa * n1 * n2)."""
    n = jnp.arange(cutoff, dtype=jnp.float64)
    return jnp.exp(1j * kappa * jnp.outer(n, n)).astype(jnp.complex128)


# -----------------------------
# SINGLE-MODE SQUEEZING S(r e^{i theta})
# -----------------------------
@partial(jax.jit, static_argnames=("cutoff",))
def squeezing(r: float, theta: float, cutoff: int) -> jnp.ndarray:
    """
    Single-mode squeezing: S(r e^{i θ}) = exp( 0.5 * r * ( e^{i θ} a^2 - e^{-i θ} (a†)^2 ) )
    
    Single-mode squeezing operator in Fock basis.

    Recurrence relations used for parity-conserving transitions:
        Only matrix elements with (m+n) even are nonzero.
    """
    S = jnp.zeros((cutoff, cutoff), dtype=jnp.complex128)
    sqrt_n = jnp.sqrt(jnp.arange(cutoff, dtype=jnp.complex128))

    eitheta_tanhr = jnp.exp(1j * theta) * jnp.tanh(r)
    sechr = 1.0 / jnp.cosh(r)

    R00 = -eitheta_tanhr
    R11 = jnp.conj(eitheta_tanhr)
    R01 = sechr

    s00 = jnp.sqrt(sechr).astype(jnp.complex128)
    S = S.at[0, 0].set(s00)

    # --- Fill first column (even indices only) ---
    def scan_col1(carry, k):
        m = 2 * k
        prev_s = carry
        val = (sqrt_n[m-1] / sqrt_n[m]) * R00 * prev_s
        return val, val

    if cutoff > 2:
        num_steps = (cutoff - 1) // 2
        _, col_vals = jax.lax.scan(scan_col1, s00, jnp.arange(1, num_steps + 1))
        indices = jnp.arange(2, cutoff, 2)
        S = S.at[indices, 0].set(col_vals)

    # --- Fill remaining columns ---
    def body_fun(s_mat, n):
        prev_prev_col = jax.lax.dynamic_slice(s_mat, (0, n-2), (cutoff, 1)).reshape(-1)
        term1_vals = (sqrt_n[n-1] / sqrt_n[n]) * R11 * prev_prev_col
        term1 = jnp.where(n >= 2, term1_vals, 0.0)

        prev_col = jax.lax.dynamic_slice(s_mat, (0, n-1), (cutoff, 1)).reshape(-1)
        shifted_prev = jnp.roll(prev_col, 1)
        shifted_prev = shifted_prev.at[0].set(0.0)
        term2 = (sqrt_n / sqrt_n[n]) * R01 * shifted_prev

        new_col = term1 + term2

        # Apply parity mask: keep only elements with m+n even
        m_indices = jnp.arange(cutoff)
        mask = ((m_indices + n) % 2 == 0)
        new_col = jnp.where(mask, new_col, 0.0)

        s_mat = s_mat.at[:, n].set(new_col)
        return s_mat, None

    if cutoff > 1:
        S, _ = jax.lax.scan(body_fun, S, jnp.arange(1, cutoff))

    return S


@partial(jax.jit, static_argnames=("cutoff",))
def squeezing_truncated_unitary(
    r: float, theta: float, cutoff: int
) -> jnp.ndarray:
    """Hard-wall unitary squeezing using cached parity-block spectra."""
    return _hard_wall_unitary_from_blocks(r, theta, cutoff, "SU")


# -----------------------------
# BEAMSPLITTER BS(theta, phi)
# -----------------------------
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
        prev_slice = z_acc[:, :, p-1, 0]
        t1_slice = jnp.roll(prev_slice, 1, axis=0).at[0, :].set(0.0)
        t2_slice = jnp.roll(prev_slice, 1, axis=1).at[:, 0].set(0.0)
        sqrt_m_mat = sqrt_n.reshape(-1, 1)
        sqrt_n_mat = sqrt_n.reshape(1, -1)
        inv_sqrt_p = 1.0 / jnp.sqrt(p)
        new_slice = R02 * sqrt_m_mat * inv_sqrt_p * t1_slice + R12 * sqrt_n_mat * inv_sqrt_p * t2_slice
        m_grid, n_grid = jnp.meshgrid(jnp.arange(cutoff), jnp.arange(cutoff), indexing='ij')
        new_slice = jnp.where(m_grid + n_grid == p, new_slice, 0.0)
        z_acc = z_acc.at[:, :, p, 0].set(new_slice)
        return z_acc

    if cutoff > 1:
        Z = jax.lax.fori_loop(1, cutoff, loop_rank3, Z)

    def loop_rank4(q, z_acc):
        prev_slice = z_acc[:, :, :, q-1]
        t1 = jnp.roll(prev_slice, 1, axis=0).at[0, :, :].set(0.0)
        t2 = jnp.roll(prev_slice, 1, axis=1).at[:, 0, :].set(0.0)
        inv_sqrt_q = 1.0 / jnp.sqrt(q)
        sqrt_m_tens = sqrt_n.reshape(-1, 1, 1)
        sqrt_n_tens = sqrt_n.reshape(1, -1, 1)
        new_slice = R03 * sqrt_m_tens * inv_sqrt_q * t1 + R13 * sqrt_n_tens * inv_sqrt_q * t2
        m_idx = jnp.arange(cutoff).reshape(-1, 1, 1)
        n_idx = jnp.arange(cutoff).reshape(1, -1, 1)
        p_idx = jnp.arange(cutoff).reshape(1, 1, -1)
        mask = (m_idx + n_idx == p_idx + q)
        new_slice = jnp.where(mask, new_slice, 0.0)
        z_acc = z_acc.at[:, :, :, q].set(new_slice)
        return z_acc

    if cutoff > 1:
        Z = jax.lax.fori_loop(1, cutoff, loop_rank4, Z)

    return Z.reshape(cutoff*cutoff, cutoff*cutoff)


@partial(jax.jit, static_argnames=("cutoff",))
def beamsplitter_truncated_unitary(
    theta: float, phi: float, cutoff: int
) -> jnp.ndarray:
    """Hard-wall unitary beam splitter using cached total-number blocks."""
    return _hard_wall_unitary_from_blocks(theta, phi, cutoff, "BSU")


@partial(jax.jit, static_argnames=("cutoff",))
def beamsplitter_y(theta: float, cutoff: int) -> jnp.ndarray:
    """One-parameter hopping rotation with generator ``a0^dag a1-h.c.``."""
    return beamsplitter(theta, 0.0, cutoff)


@partial(jax.jit, static_argnames=("cutoff",))
def beamsplitter_x(theta: float, cutoff: int) -> jnp.ndarray:
    """Complementary hopping quadrature, explicit at the ADAPT identity."""
    return beamsplitter(theta, 0.5 * jnp.pi, cutoff)


@partial(jax.jit, static_argnames=("cutoff", "quadrature"))
def _pair_hopping(theta: float, cutoff: int, quadrature: str) -> jnp.ndarray:
    """Exponentiate a number-conserving two-boson transfer generator."""
    a0, a1, adag0, adag1 = _two_mode_ladder_operators(cutoff)
    forward = adag0 @ adag0 @ a1 @ a1
    backward = adag1 @ adag1 @ a0 @ a0
    generator = (
        forward - backward
        if quadrature == "y"
        else 1j * (forward + backward)
    )
    return jsp_linalg.expm(theta * generator)


@partial(jax.jit, static_argnames=("cutoff",))
def pair_hopping_y(theta: float, cutoff: int) -> jnp.ndarray:
    """Pair-transfer rotation generated by ``(a0^dag)^2 a1^2-h.c.``."""
    return _pair_hopping(theta, cutoff, "y")


@partial(jax.jit, static_argnames=("cutoff",))
def pair_hopping_x(theta: float, cutoff: int) -> jnp.ndarray:
    """Complementary pair-transfer quadrature."""
    return _pair_hopping(theta, cutoff, "x")


@partial(jax.jit, static_argnames=("cutoff", "repetitions"))
def pair_hopping_y_compiled(
    theta: float,
    cutoff: int,
    repetitions: int,
) -> jnp.ndarray:
    """Symmetric Kerr/beam-splitter product formula for ``PBY(theta)``.

    With Schwinger generators ``J_+ = a0^dag a1`` and
    ``J_- = a1^dag a0``, the pair-transfer generator obeys

    ``J_+^2-J_-^2 = 2 i (J_u^2-J_v^2)``.

    The two twisting axes are obtained by conjugating ``J_z^2`` with fixed
    50:50 beam splitters.  A ``J_z^2`` evolution is the native sequence
    ``K0 K1 CK``.  The returned matrix uses a symmetric second-order product
    formula and remains a one-parameter differentiable macro for joint
    variational reoptimization.  Resource accounting must charge the explicit
    beam-splitter/Kerr/cross-Kerr factors rather than one logical gate.
    """
    if repetitions < 1:
        raise ValueError("repetitions must be positive.")

    beam_u = beamsplitter(0.25 * jnp.pi, 0.25 * jnp.pi, cutoff)
    beam_v = beamsplitter(0.25 * jnp.pi, 0.75 * jnp.pi, cutoff)

    def twist(alpha, beam):
        onsite = jnp.kron(
            kerr(0.25 * alpha, cutoff),
            kerr(0.25 * alpha, cutoff),
        )
        diagonal = onsite @ cross_kerr(-0.5 * alpha, cutoff)
        return beam @ diagonal @ jnp.conj(beam.T)

    half_u = twist(theta / repetitions, beam_u)
    full_v = twist(-2.0 * theta / repetitions, beam_v)
    step = half_u @ full_v @ half_u
    return jnp.linalg.matrix_power(step, repetitions)


@partial(jax.jit, static_argnames=("cutoff", "assisted_mode", "quadrature"))
def _density_assisted_hopping(
    theta: float,
    cutoff: int,
    assisted_mode: int,
    quadrature: str,
) -> jnp.ndarray:
    """Exponentiate a number-conserving density-assisted transfer."""
    a0, a1, adag0, adag1 = _two_mode_ladder_operators(cutoff)
    number = (adag0 @ a0) if assisted_mode == 0 else (adag1 @ a1)
    forward = adag0 @ number @ a1
    backward = jnp.conj(forward.T)
    generator = (
        forward - backward
        if quadrature == "y"
        else 1j * (forward + backward)
    )
    return jsp_linalg.expm(theta * generator)


@partial(jax.jit, static_argnames=("cutoff",))
def density_hopping_0y(theta: float, cutoff: int) -> jnp.ndarray:
    return _density_assisted_hopping(theta, cutoff, 0, "y")


@partial(jax.jit, static_argnames=("cutoff",))
def density_hopping_0x(theta: float, cutoff: int) -> jnp.ndarray:
    return _density_assisted_hopping(theta, cutoff, 0, "x")


@partial(jax.jit, static_argnames=("cutoff",))
def density_hopping_1y(theta: float, cutoff: int) -> jnp.ndarray:
    return _density_assisted_hopping(theta, cutoff, 1, "y")


@partial(jax.jit, static_argnames=("cutoff",))
def density_hopping_1x(theta: float, cutoff: int) -> jnp.ndarray:
    return _density_assisted_hopping(theta, cutoff, 1, "x")


# --------------------------------------
# TWO-MODE SQUEEZING S2(r e^{i theta})
# --------------------------------------
@partial(jax.jit, static_argnames=("cutoff",))
def two_mode_squeezing(r: float, theta: float, cutoff: int) -> jnp.ndarray:
    """
    Two-mode squeezing: S_2(r e^{i θ}) = exp( r * ( e^{i θ} a b - e^{-i θ} a† b† ) )
    
    Two-mode squeezing operator in Fock basis using recurrence.

    Populates 4D tensor Z[m,n,p,q] with physical mask:
        m+n = p+q
    Returns flattened matrix of shape (cutoff^2, cutoff^2).
    """
    sqrt_n = jnp.sqrt(jnp.arange(cutoff, dtype=jnp.complex128))

    sc = 1.0 / jnp.cosh(r)
    eiptr = jnp.exp(-1j * theta) * jnp.tanh(r)

    R01 = jnp.conj(eiptr)
    R02 = sc
    R13 = sc
    R23 = -eiptr

    Z = jnp.zeros((cutoff, cutoff, cutoff, cutoff), dtype=jnp.complex128)
    Z = Z.at[0, 0, 0, 0].set(sc)

    # Rank-2 recurrence: |n,n> -> |n,n>
    def rank2_body(n, z_acc):
        val = R01 * z_acc[n-1, n-1, 0, 0]
        return z_acc.at[n, n, 0, 0].set(val)

    if cutoff > 1:
        Z = jax.lax.fori_loop(1, cutoff, rank2_body, Z)

    # Rank-3 recurrence
    def rank3_loop(p, z_acc):
        prev = z_acc[:, :, p-1, 0]
        rolled = jnp.roll(prev, 1, axis=0).at[0, :].set(0.0)
        inv_sqrt_p = 1.0 / sqrt_n[p]
        sqrt_m = sqrt_n.reshape(-1, 1)
        term = R02 * sqrt_m * inv_sqrt_p * rolled
        m_grid, n_grid = jnp.meshgrid(jnp.arange(cutoff), jnp.arange(cutoff), indexing="ij")
        term = jnp.where(m_grid - n_grid == p, term, 0.0)
        return z_acc.at[:, :, p, 0].set(term)

    if cutoff > 1:
        Z = jax.lax.fori_loop(1, cutoff, rank3_loop, Z)

    # Rank-4 recurrence
    def rank4_loop(q, z_acc):
        prev = z_acc[:, :, :, q-1]
        t1 = jnp.roll(prev, 1, axis=1).at[:, 0, :].set(0.0)
        t2 = jnp.roll(prev, 1, axis=2).at[:, :, 0].set(0.0)
        inv_sqrt_q = 1.0 / sqrt_n[q]
        sqrt_n_tens = sqrt_n.reshape(1, -1, 1)
        sqrt_p_tens = sqrt_n.reshape(1, 1, -1)
        new_slice = R13 * sqrt_n_tens * inv_sqrt_q * t1 + R23 * sqrt_p_tens * inv_sqrt_q * t2
        m_idx = jnp.arange(cutoff).reshape(-1, 1, 1)
        n_idx = jnp.arange(cutoff).reshape(1, -1, 1)
        p_idx = jnp.arange(cutoff).reshape(1, 1, -1)
        mask = (m_idx + n_idx == p_idx + q)
        new_slice = jnp.where(mask, new_slice, 0.0)
        return z_acc.at[:, :, :, q].set(new_slice)

    if cutoff > 1:
        Z = jax.lax.fori_loop(1, cutoff, rank4_loop, Z)

    return Z.reshape(cutoff*cutoff, cutoff*cutoff)


@partial(jax.jit, static_argnames=("cutoff",))
def two_mode_squeezing_truncated_unitary(
    r: float, theta: float, cutoff: int
) -> jnp.ndarray:
    """Hard-wall unitary two-mode squeezing using cached difference blocks."""
    return _hard_wall_unitary_from_blocks(r, theta, cutoff, "S2U")
