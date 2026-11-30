"""Exact finite-dimensional two-time correlations for thermal-state audits.

The helpers in this module propagate the complete Hilbert space.  In
particular, ``correlation_from_ensemble`` retains coherences of a generic
initial density matrix in the Hamiltonian eigenbasis; it does not dephase the
state or project dynamics into the support of the initial ensemble.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _hermitian(matrix: np.ndarray, name: str, atol: float = 1e-11) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.complex128)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"{name} must be a square matrix")
    if not np.all(np.isfinite(matrix)) or not np.allclose(matrix, matrix.conj().T, atol=atol, rtol=0):
        raise ValueError(f"{name} must be Hermitian")
    return matrix


def _times(times: np.ndarray) -> np.ndarray:
    values = np.asarray(times, dtype=float)
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise ValueError("times must be a finite one-dimensional array")
    return values


@dataclass(frozen=True)
class ExactSpectralCorrelator:
    """One diagonalization reused for exact propagation under a fixed H."""

    energies: np.ndarray
    eigenvectors: np.ndarray
    observable_eigenbasis: np.ndarray

    @classmethod
    def from_matrices(cls, hamiltonian: np.ndarray, observable: np.ndarray):
        hamiltonian = _hermitian(hamiltonian, "hamiltonian")
        observable = _hermitian(observable, "observable")
        if hamiltonian.shape != observable.shape:
            raise ValueError("hamiltonian and observable dimensions differ")
        energies, eigenvectors = np.linalg.eigh(hamiltonian)
        transformed = eigenvectors.conj().T @ observable @ eigenvectors
        return cls(energies, eigenvectors, transformed)

    @property
    def dimension(self) -> int:
        return int(self.energies.size)

    def correlation_from_ensemble(
        self,
        states: np.ndarray,
        probabilities: np.ndarray,
        times: np.ndarray,
    ) -> np.ndarray:
        """Return Tr[rho A(t)A] for rho=sum_i p_i |psi_i><psi_i|.

        The columns may be a nonstationary orthonormal variational ensemble.
        Each ``A|psi_i>`` and ``|psi_i>`` is propagated in the full Hamiltonian
        eigenbasis before the final matrix element is formed.
        """
        states = np.asarray(states, dtype=np.complex128)
        probabilities = np.asarray(probabilities, dtype=float)
        times = _times(times)
        if states.ndim != 2 or states.shape[0] != self.dimension or not np.all(np.isfinite(states)):
            raise ValueError("state columns have the wrong dimension")
        if states.shape[1] == 0 or not np.allclose(np.sum(np.abs(states)**2, axis=0), 1, atol=1e-11, rtol=0):
            raise ValueError("state columns must be normalized")
        if probabilities.shape != (states.shape[1],):
            raise ValueError("one probability is required per state column")
        if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0) or not np.isclose(
            probabilities.sum(), 1.0, atol=1e-11, rtol=0
        ):
            raise ValueError("probabilities must be nonnegative and normalized")
        coefficients = self.eigenvectors.conj().T @ states
        observable_coefficients = self.observable_eigenbasis @ coefficients
        # W_jk=A_jk (A rho)_kj, with rho in the H eigenbasis.  Ordinary
        # transpose is essential: this retains the complex coherences.
        # Form W once instead of applying A to m columns at every time.
        a_rho = (observable_coefficients * probabilities[None, :]) @ coefficients.conj().T
        return self._sum_weights(self.observable_eigenbasis * a_rho.T, times)

    def _sum_weights(self, weights: np.ndarray, times: np.ndarray) -> np.ndarray:
        """Bounded-memory batched sum W_jk exp[i(E_j-E_k)t]."""
        result = np.empty(times.size, dtype=np.complex128)
        for start in range(0, times.size, 128):
            phases = np.exp(-1j * times[start:start+128, None] * self.energies[None, :])
            result[start:start+128] = np.sum((phases.conj() @ weights) * phases, axis=1)
        return result

    def correlation_from_density(self, density: np.ndarray, times: np.ndarray) -> np.ndarray:
        """Generic density-matrix interface, preserving its coherences."""
        density = _hermitian(density, "density")
        if density.shape != (self.dimension, self.dimension):
            raise ValueError("density has the wrong dimension")
        values, states = np.linalg.eigh(density)
        if values.min() < -1e-12 or not np.isclose(values.sum(), 1.0, atol=1e-10, rtol=0):
            raise ValueError("density must be positive semidefinite with unit trace")
        # Retain all positive eigenvalues, including very small populations.
        keep = values > 0
        probabilities = np.clip(values[keep], 0, None)
        probabilities /= probabilities.sum()
        return self.correlation_from_ensemble(states[:, keep], probabilities, times)

    def correlation_from_diagonal_probabilities(
        self, probabilities: np.ndarray, times: np.ndarray
    ) -> np.ndarray:
        """Spectral-sum formula for a state diagonal in the H eigenbasis."""
        probabilities = np.asarray(probabilities, dtype=float)
        times = _times(times)
        if probabilities.shape != (self.dimension,):
            raise ValueError("diagonal probabilities have the wrong dimension")
        if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0) or not np.isclose(
            probabilities.sum(), 1.0, atol=1e-11, rtol=0
        ):
            raise ValueError("probabilities must be nonnegative and normalized")
        strengths = np.abs(self.observable_eigenbasis) ** 2
        weighted = probabilities[:, None] * strengths
        return self._sum_weights(weighted, times)


def density_from_ensemble(states: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
    states = np.asarray(states, dtype=np.complex128)
    probabilities = np.asarray(probabilities, dtype=float)
    if states.ndim != 2 or probabilities.shape != (states.shape[1],):
        raise ValueError("incompatible state columns and probabilities")
    return (states * probabilities[None, :]) @ states.conj().T


def trace_norm_hermitian(matrix: np.ndarray) -> float:
    matrix = _hermitian(matrix, "matrix")
    return float(np.sum(np.abs(np.linalg.eigvalsh(matrix))))


def correlation_error_metrics(error: np.ndarray, scale: float) -> dict[str, float]:
    """Sampled max/RMS magnitudes in raw units and against one fixed scale."""
    error = np.asarray(error, dtype=np.complex128)
    if error.ndim != 1 or not error.size or not np.all(np.isfinite(error)):
        raise ValueError("error must be a finite complex vector")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("normalization scale must be positive and finite")
    magnitude = np.abs(error)
    maximum = float(np.max(magnitude))
    rms = float(np.sqrt(np.mean(magnitude**2)))
    return {
        "max_raw": maximum,
        "rms_raw": rms,
        "max_normalized": maximum / scale,
        "rms_normalized": rms / scale,
    }
