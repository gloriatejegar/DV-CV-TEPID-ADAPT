"""
tepid_ho_hamiltonian.py

Hamiltonians for original-style global-rank TEPID.

Models:
  ho:
    H = hbar*omega * sum_i (n_i + 1/2)

  coupled:
    H = hbar*omega * sum_i (n_i + 1/2)
        + hbar*g * sum_<i,j> (a_i^dag a_j + a_j^dag a_i)

  bose_hubbard:
    H = -J * sum_<i,j> (a_i^dag a_j + a_j^dag a_i)
        - (U/2) * sum_i n_i (n_i - 1)
        - mu * sum_i n_i

  bkc / bkc_kerr:
    H = -J * sum_<i,j> (a_i^dag a_j + a_j^dag a_i)
        - Delta * sum_<i,j> (a_i a_j + a_j^dag a_i^dag)
        - mu * sum_i n_i
        - (U/2) * sum_i n_i (n_i - 1)

For num_sites=2 and g>0, the first coupled eigenstates are
  |00>
  (|10>-|01>)/sqrt(2)
  (|10>+|01>)/sqrt(2)
  (|20>-sqrt(2)|11>+|02>)/2
  ...
"""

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

    def hamiltonian(self) -> jnp.ndarray:
        return harmonic_oscillator_hamiltonian(
            cutoff=self.cutoff,
            num_sites=self.num_sites,
            omega=self.omega,
            hbar=self.hbar,
        )


def number_operator(cutoff: int) -> jnp.ndarray:
    n = jnp.arange(cutoff, dtype=jnp.float64)
    return jnp.diag(n).astype(jnp.complex128)


def identity(cutoff: int) -> jnp.ndarray:
    return jnp.eye(cutoff, dtype=jnp.complex128)


def destroy(cutoff: int) -> jnp.ndarray:
    vals = jnp.sqrt(jnp.arange(1, cutoff, dtype=jnp.float64))
    return jnp.diag(vals, k=1).astype(jnp.complex128)


def create(cutoff: int) -> jnp.ndarray:
    return jnp.conj(destroy(cutoff).T)


def embed_one_site(op: jnp.ndarray, site: int, cutoff: int, num_sites: int) -> jnp.ndarray:
    out = None
    for i in range(num_sites):
        factor = op if i == site else identity(cutoff)
        out = factor if out is None else jnp.kron(out, factor)
    return out


def embed_two_site_product(
    op_left: jnp.ndarray,
    left_site: int,
    op_right: jnp.ndarray,
    right_site: int,
    cutoff: int,
    num_sites: int,
) -> jnp.ndarray:
    """Embed a product of operators on two distinct sites without dense matmul."""
    if left_site == right_site:
        raise ValueError("The two embedded sites must be distinct.")
    out = None
    for site in range(num_sites):
        if site == left_site:
            factor = op_left
        elif site == right_site:
            factor = op_right
        else:
            factor = identity(cutoff)
        out = factor if out is None else jnp.kron(out, factor)
    return out


def harmonic_oscillator_hamiltonian(
    cutoff: int,
    num_sites: int,
    omega: float = 1.0,
    hbar: float = 1.0,
) -> jnp.ndarray:
    """Independent harmonic oscillators."""
    dim = cutoff ** num_sites
    H = jnp.zeros((dim, dim), dtype=jnp.complex128)
    n_op = number_operator(cutoff)
    id_op = identity(cutoff)
    h_one = hbar * omega * (n_op + 0.5 * id_op)
    for site in range(num_sites):
        H = H + embed_one_site(h_one, site, cutoff, num_sites)
    return H


def nearest_neighbor_pairs(num_sites: int, periodic: bool = False) -> list[tuple[int, int]]:
    if num_sites < 1:
        raise ValueError("num_sites must be >= 1.")
    pairs = [(i, i + 1) for i in range(num_sites - 1)]
    # For two sites, do not add (1,0), otherwise the same coupling is double-counted.
    if periodic and num_sites > 2:
        pairs.append((num_sites - 1, 0))
    return pairs


def coupled_ho_number_hamiltonian(
    cutoff: int,
    num_sites: int,
    omega: float = 1.0,
    hbar: float = 1.0,
    coupling: float = 0.0,
    periodic: bool = False,
) -> jnp.ndarray:
    """
    Number-conserving coupled harmonic oscillator.

        H = hbar*omega * sum_i (n_i + 1/2)
            + hbar*g * sum_<i,j> (a_i^dag a_j + a_j^dag a_i)
    """
    H = harmonic_oscillator_hamiltonian(cutoff, num_sites, omega=omega, hbar=hbar)
    if coupling == 0.0 or num_sites < 2:
        return H

    a = destroy(cutoff)
    adag = create(cutoff)

    for i, j in nearest_neighbor_pairs(num_sites, periodic=periodic):
        hop_ij = embed_two_site_product(adag, i, a, j, cutoff, num_sites)
        hop_ji = embed_two_site_product(adag, j, a, i, cutoff, num_sites)
        H = H + hbar * coupling * (hop_ij + hop_ji)

    return H


def bose_hubbard_hamiltonian(
    cutoff: int,
    num_sites: int,
    hopping: float = 1.0,
    interaction: float = 0.0,
    chemical_potential: float = 0.0,
    periodic: bool = False,
) -> jnp.ndarray:
    """Bose--Hubbard Hamiltonian in the full truncated Fock space.

    The convention is

        H = -J sum_<i,j> (a_i^dag a_j + a_j^dag a_i)
            - (U/2) sum_i n_i (n_i - 1)
            - mu sum_i n_i,

    where ``J=hopping``, ``U=interaction``, and ``mu=chemical_potential``.
    Negative ``U`` therefore describes repulsive on-site interactions.

    The function retains the complete ``cutoff ** num_sites`` matrix so the
    CV ansatz can act in its native tensor-product space. Canonical TEPID runs
    restrict their reference states and exact Gibbs comparison to the chosen
    fixed-number block of this matrix.
    """
    if cutoff < 1:
        raise ValueError("cutoff must be >= 1.")
    if num_sites < 1:
        raise ValueError("num_sites must be >= 1.")

    dim = cutoff ** num_sites
    matrix = np.zeros((dim, dim), dtype=np.complex128)
    bonds = nearest_neighbor_pairs(num_sites, periodic=periodic)

    # Direct Fock-basis construction avoids compiling dense embedded-operator
    # products. It is exactly equivalent within the same local cutoff.
    for col in range(dim):
        occupations = []
        value = col
        for _ in range(num_sites):
            occupations.append(value % cutoff)
            value //= cutoff
        occupations.reverse()

        matrix[col, col] = sum(
            -0.5 * interaction * n * (n - 1) - chemical_potential * n
            for n in occupations
        )

        if hopping == 0.0:
            continue
        for i, j in bonds:
            for target, source in ((i, j), (j, i)):
                if occupations[source] == 0 or occupations[target] + 1 >= cutoff:
                    continue
                moved = list(occupations)
                amplitude = np.sqrt(
                    (moved[target] + 1) * moved[source]
                )
                moved[target] += 1
                moved[source] -= 1
                row = 0
                for occupation in moved:
                    row = row * cutoff + occupation
                matrix[row, col] -= hopping * amplitude

    return jnp.asarray(matrix, dtype=jnp.complex128)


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

    dim = cutoff ** num_sites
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
            -chemical_potential * n
            - 0.5 * kerr_interaction * n * (n - 1)
            for n in occupations
        )

        for i, j in bonds:
            if hopping != 0.0:
                for target, source in ((i, j), (j, i)):
                    if (
                        occupations[source] == 0
                        or occupations[target] + 1 >= cutoff
                    ):
                        continue
                    moved = list(occupations)
                    amplitude = np.sqrt(
                        (moved[target] + 1) * moved[source]
                    )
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


def load_hamiltonian_npy(path: str, cutoff: int, num_sites: int) -> jnp.ndarray:
    arr = np.load(path)
    dim = cutoff ** num_sites
    if arr.shape != (dim, dim):
        raise ValueError(f"Hamiltonian at {path!r} has shape {arr.shape}, expected {(dim, dim)}.")
    if not np.allclose(arr, np.conj(arr.T), atol=1e-9):
        raise ValueError("Hamiltonian must be Hermitian.")
    return jnp.array(arr, dtype=jnp.complex128)


def exact_thermal_from_matrix(H: jnp.ndarray, beta: float) -> dict:
    if beta <= 0:
        raise ValueError("beta must be > 0.")
    dense_hamiltonian = H.todense() if hasattr(H, "todense") else H
    evals = np.linalg.eigvalsh(
        np.asarray(dense_hamiltonian, dtype=np.complex128)
    ).real
    shifted = evals - np.min(evals)
    weights = np.exp(-beta * shifted)
    probs = weights / np.sum(weights)
    log_partition = -beta * float(np.min(evals)) + float(np.log(np.sum(weights)))
    energy = float(np.sum(probs * evals))
    entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-300, 1.0))))
    free_energy = -log_partition / beta
    return {
        "eigenvalues": evals,
        "probabilities_eigenbasis": probs,
        "log_partition": log_partition,
        "energy": energy,
        "entropy": entropy,
        "free_energy": free_energy,
    }


def free_energy_from_eigenvalues(eigenvalues, beta: float) -> float:
    """Exact free energy of a finite spectrum, evaluated stably."""
    if beta <= 0:
        raise ValueError("beta must be > 0.")
    values = np.asarray(eigenvalues, dtype=float).ravel()
    if values.size < 1 or not np.all(np.isfinite(values)):
        raise ValueError("eigenvalues must be a nonempty finite array.")
    minimum = float(np.min(values))
    log_partition = -beta * minimum + float(
        np.log(np.sum(np.exp(-beta * (values - minimum))))
    )
    return -log_partition / beta


def rank_truncated_free_energy(eigenvalues, beta: float, m: int) -> float:
    """Free energy after retaining and renormalizing the lowest ``m`` levels."""
    values = np.sort(np.asarray(eigenvalues, dtype=float).ravel())
    if m < 1 or m > values.size:
        raise ValueError(f"m must satisfy 1 <= m <= {values.size}; got {m}.")
    return free_energy_from_eigenvalues(values[:m], beta)


def free_energy_error_decomposition(
    variational_free_energy: float,
    eigenvalues,
    beta: float,
    m: int,
) -> dict[str, float]:
    """Separate a finite-space variational error into circuit and rank gaps.

    The identity is

        F_var - F_full = (F_var - F_m) + (F_m - F_full),

    where ``F_m`` is the exact Gibbs free energy restricted to the lowest
    ``m`` eigenstates. A regulator/cutoff error is deliberately not included:
    it requires a separate infinite-space or converged-cutoff reference.
    """
    full = free_energy_from_eigenvalues(eigenvalues, beta)
    rank_m = rank_truncated_free_energy(eigenvalues, beta, m)
    variational = float(variational_free_energy)
    return {
        "variational_free_energy": variational,
        "exact_rank_m_free_energy": rank_m,
        "exact_full_free_energy": full,
        "total_finite_space_gap": variational - full,
        "circuit_optimization_gap": variational - rank_m,
        "rank_truncation_gap": rank_m - full,
    }


def coupled_ho_infinite_free_energy(
    beta: float,
    omega: float = 1.0,
    coupling: float = 0.1,
    hbar: float = 1.0,
) -> float:
    """Infinite-dimensional free energy of the stable two-mode coupled HO."""
    if beta <= 0:
        raise ValueError("beta must be > 0.")
    if hbar <= 0 or omega <= 0:
        raise ValueError("hbar and omega must be > 0.")
    if abs(coupling) >= omega:
        raise ValueError("Stability requires abs(coupling) < omega.")

    frequencies = (omega - coupling, omega + coupling)
    thermal_log_terms = sum(
        float(np.log1p(-np.exp(-beta * hbar * frequency)))
        for frequency in frequencies
    )
    return float(hbar * omega + thermal_log_terms / beta)


def coupled_ho_normal_mode_cutoff_free_energy(
    cutoff: int,
    beta: float,
    omega: float = 1.0,
    coupling: float = 0.1,
    hbar: float = 1.0,
) -> float:
    """Two-mode free energy with ``0,...,cutoff-1`` kept per normal mode."""
    if cutoff < 1:
        raise ValueError("cutoff must be >= 1.")
    # Reuse the stability and thermodynamic-domain validation.
    coupled_ho_infinite_free_energy(beta, omega, coupling, hbar)
    log_partition = -beta * hbar * omega
    for frequency in (omega - coupling, omega + coupling):
        x = beta * hbar * frequency
        log_partition += float(np.log1p(-np.exp(-cutoff * x)))
        log_partition -= float(np.log1p(-np.exp(-x)))
    return float(-log_partition / beta)


def two_mode_coupled_site_cutoff_eigenvalues(
    cutoff: int,
    omega: float = 1.0,
    coupling: float = 0.1,
    hbar: float = 1.0,
) -> np.ndarray:
    """Spectrum of the rectangular site cutoff via total-number blocks.

    This is exactly equivalent to diagonalizing
    :func:`coupled_ho_number_hamiltonian` for two modes, but the largest block
    has dimension only ``cutoff`` instead of diagonalizing a
    ``cutoff**2``-dimensional dense matrix.
    """
    if cutoff < 1:
        raise ValueError("cutoff must be >= 1.")
    if hbar <= 0 or omega <= 0:
        raise ValueError("hbar and omega must be > 0.")
    if abs(coupling) >= omega:
        raise ValueError("Stability requires abs(coupling) < omega.")

    largest_occupation = cutoff - 1
    blocks: list[np.ndarray] = []
    for total in range(2 * largest_occupation + 1):
        n1_values = np.arange(
            max(0, total - largest_occupation),
            min(largest_occupation, total) + 1,
            dtype=int,
        )
        block = np.eye(n1_values.size, dtype=float) * hbar * omega * (total + 1)
        if n1_values.size > 1 and coupling != 0.0:
            n1_left = n1_values[:-1]
            off_diagonal = hbar * coupling * np.sqrt(
                (n1_left + 1) * (total - n1_left)
            )
            block += np.diag(off_diagonal, k=1)
            block += np.diag(off_diagonal, k=-1)
        blocks.append(np.linalg.eigvalsh(block))
    return np.sort(np.concatenate(blocks))


def low_energy_spectrum_from_matrix(H: jnp.ndarray, num_levels: int = 8) -> dict:
    dense_hamiltonian = H.todense() if hasattr(H, "todense") else H
    evals, evecs = np.linalg.eigh(
        np.asarray(dense_hamiltonian, dtype=np.complex128)
    )
    n = min(int(num_levels), len(evals))
    return {"eigenvalues": evals[:n], "eigenvectors": evecs[:, :n]}


def two_mode_coupled_analytic_states(
    omega: float = 1.0,
    coupling: float = 0.1,
    hbar: float = 1.0,
) -> list[dict]:
    w = float(omega)
    g = float(coupling)
    hb = float(hbar)
    return [
        {"label": "psi0", "state": "|00>", "energy": hb * w},
        {"label": "psi1", "state": "(|10> - |01>)/sqrt(2)", "energy": hb * (2*w - g)},
        {"label": "psi2", "state": "(|10> + |01>)/sqrt(2)", "energy": hb * (2*w + g)},
        {"label": "psi3", "state": "(|20> - sqrt(2)|11> + |02>)/2", "energy": hb * (3*w - 2*g)},
        {"label": "psi4", "state": "(|20> - |02>)/sqrt(2)", "energy": hb * (3*w)},
        {"label": "psi5", "state": "(|20> + sqrt(2)|11> + |02>)/2", "energy": hb * (3*w + 2*g)},
        {"label": "psi6", "state": "(|30> - sqrt(3)|21> + sqrt(3)|12> - |03>)/(2*sqrt(2))", "energy": hb * (4*w - 3*g)},
    ]
