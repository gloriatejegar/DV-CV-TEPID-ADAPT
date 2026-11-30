"""Temperature schedules and target-beta thermal reweighting helpers.

The continuation endpoint is chosen from the first omitted spectral level.  If
``epsilon_omit`` is the tolerated relative Boltzmann weight of that level,
then ``beta0`` satisfies ``exp(-beta0 * (E[m]-E[0])) <= epsilon_omit``.
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np


# Fixed reference-temperature convention used by the original paper-style
# production scans. This is separate from the optional spectrum-derived
# omitted-state threshold implemented below.
TEPID_REFERENCE_BETA = 3.0
STANDARD_TEPID_BETAS = (
    0.05, 0.10, 0.20, 0.30, 0.40, 0.50,
    0.60, 0.80, 1.00, 1.50, 2.00, 3.00,
)


def beta0_for_rank(
    eigenvalues: Iterable[float],
    rank: int,
    *,
    epsilon_omit: float = 1.0e-2,
    energy_scale: float = 1.0,
) -> float:
    """Return the inverse-temperature threshold for a retained rank."""
    values = np.sort(np.asarray(tuple(eigenvalues), dtype=float))
    rank = int(rank)
    if rank < 1 or rank >= values.size:
        raise ValueError("rank must leave at least one omitted eigenvalue")
    if not (0.0 < float(epsilon_omit) < 1.0):
        raise ValueError("epsilon_omit must lie strictly between zero and one")
    scale = float(energy_scale)
    if scale <= 0.0 or not np.isfinite(scale):
        raise ValueError("energy_scale must be finite and positive")
    gap = float(values[rank] - values[0]) / scale
    if gap <= 0.0 or not np.isfinite(gap):
        raise ValueError("the first omitted level must lie above the ground level")
    return math.log(1.0 / float(epsilon_omit)) / gap


def common_beta0(
    eigenvalues: Iterable[float],
    ranks: Iterable[int],
    *,
    epsilon_omit: float = 1.0e-2,
    energy_scale: float = 1.0,
) -> float:
    """Return the conservative endpoint valid for all requested ranks."""
    return max(
        beta0_for_rank(
            eigenvalues,
            int(rank),
            epsilon_omit=epsilon_omit,
            energy_scale=energy_scale,
        )
        for rank in ranks
    )


def logarithmic_beta_grid(
    beta_min: float,
    beta_max: float,
    *,
    count: int = 12,
) -> tuple[float, ...]:
    """Return a strictly increasing logarithmic grid including both endpoints."""
    lo, hi = float(beta_min), float(beta_max)
    count = int(count)
    if lo <= 0.0 or hi < lo or count < 2:
        raise ValueError("require 0 < beta_min <= beta_max and count >= 2")
    return tuple(float(x) for x in np.geomspace(lo, hi, count))


def full_ground_state_population(
    eigenvalues: Iterable[float],
    beta_J: float,
    *,
    energy_scale: float = 1.0,
) -> float:
    """Return the exact full-sector population of the lowest eigenstate.

    ``beta_J`` is dimensionless.  Energies are divided by ``energy_scale``
    before the shifted Boltzmann factors are evaluated, so passing
    ``energy_scale=J`` gives the population at the requested value of
    :math:`\beta J`.
    """
    values = np.sort(np.asarray(tuple(eigenvalues), dtype=float))
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("eigenvalues must be a finite nonempty vector")
    beta_J = float(beta_J)
    scale = float(energy_scale)
    if beta_J < 0.0 or not np.isfinite(beta_J):
        raise ValueError("beta_J must be finite and nonnegative")
    if scale <= 0.0 or not np.isfinite(scale):
        raise ValueError("energy_scale must be finite and positive")
    gaps = (values - float(values[0])) / scale
    partition = float(np.exp(-beta_J * gaps).sum())
    return 1.0 / partition


def beta_for_full_ground_state_population(
    eigenvalues: Iterable[float],
    target_population: float,
    *,
    energy_scale: float = 1.0,
    beta_tolerance: float = 1.0e-12,
    population_tolerance: float = 1.0e-12,
    maximum_beta_J: float = 1.0e8,
) -> float:
    """Invert the exact full-sector ground-state population by bisection."""
    values = np.sort(np.asarray(tuple(eigenvalues), dtype=float))
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("eigenvalues must be a finite nonempty vector")
    target = float(target_population)
    if not (0.0 < target < 1.0):
        raise ValueError("target_population must lie strictly between zero and one")
    scale = float(energy_scale)
    if scale <= 0.0 or not np.isfinite(scale):
        raise ValueError("energy_scale must be finite and positive")
    beta_tolerance = float(beta_tolerance)
    population_tolerance = float(population_tolerance)
    if beta_tolerance <= 0.0 or population_tolerance <= 0.0:
        raise ValueError("solver tolerances must be positive")

    zero_population = 1.0 / float(values.size)
    if target < zero_population - population_tolerance:
        raise ValueError(
            "target_population is below the infinite-temperature population"
        )
    if abs(target - zero_population) <= population_tolerance:
        return 0.0

    ground_tolerance = (
        64.0
        * np.finfo(float).eps
        * max(1.0, float(np.max(np.abs(values))))
    )
    ground_degeneracy = int(
        np.count_nonzero(np.abs(values - float(values[0])) <= ground_tolerance)
    )
    limiting_population = 1.0 / float(ground_degeneracy)
    if target >= limiting_population - population_tolerance:
        raise ValueError(
            "target_population cannot be reached for the resolved ground-state "
            f"degeneracy ({ground_degeneracy})"
        )

    lower, upper = 0.0, 1.0
    while (
        full_ground_state_population(values, upper, energy_scale=scale)
        < target
    ):
        upper *= 2.0
        if upper > float(maximum_beta_J):
            raise ValueError("failed to bracket the requested ground-state population")

    for _ in range(256):
        midpoint = 0.5 * (lower + upper)
        population = full_ground_state_population(
            values, midpoint, energy_scale=scale
        )
        if abs(population - target) <= population_tolerance:
            return midpoint
        if population < target:
            lower = midpoint
        else:
            upper = midpoint
        if upper - lower <= beta_tolerance * max(1.0, upper):
            break
    return 0.5 * (lower + upper)


def full_ground_state_population_grid(
    eigenvalues: Iterable[float],
    *,
    lower_population: float = 0.05,
    upper_population: float = 0.90,
    count: int = 12,
    energy_scale: float = 1.0,
) -> tuple[float, ...]:
    """Return the geometric :math:`\beta J` grid for a population window."""
    lower_population = float(lower_population)
    upper_population = float(upper_population)
    if not (0.0 < lower_population < upper_population < 1.0):
        raise ValueError(
            "require 0 < lower_population < upper_population < 1"
        )
    lower = beta_for_full_ground_state_population(
        eigenvalues,
        lower_population,
        energy_scale=energy_scale,
    )
    upper = beta_for_full_ground_state_population(
        eigenvalues,
        upper_population,
        energy_scale=energy_scale,
    )
    if lower <= 0.0:
        raise ValueError(
            "the lower population endpoint produces beta_J=0, which is not "
            "compatible with a geometric grid"
        )
    return logarithmic_beta_grid(lower, upper, count=count)


def target_boltzmann_probabilities(
    branch_energies: Iterable[float],
    beta: float,
) -> np.ndarray:
    """Return normalized, shifted Boltzmann weights at a target beta."""
    energies = np.asarray(tuple(branch_energies), dtype=float)
    if energies.ndim != 1 or energies.size == 0 or not np.all(np.isfinite(energies)):
        raise ValueError("branch_energies must be a finite nonempty vector")
    beta = float(beta)
    if beta <= 0.0 or not np.isfinite(beta):
        raise ValueError("beta must be finite and positive")
    shifted = -beta * (energies - float(np.min(energies)))
    weights = np.exp(shifted)
    return weights / float(np.sum(weights))
