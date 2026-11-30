"""High-temperature expansion for canonical two-site Bose--Hubbard states.

For a finite fixed-particle-number sector, the exact partition function is

    Z(beta) = Tr exp(-beta H).

The thermodynamic expansion is organized through spectral cumulants, while the
Gibbs probabilities are expanded directly as a normalized power series.  The
latter makes loss of positivity explicit rather than hiding it behind a
projection onto the density-matrix cone.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from decimal import Decimal, localcontext
from math import comb, factorial
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "cv_tepid_matplotlib_cache"),
)

import matplotlib.pyplot as plt
import numpy as np

from tepid_sector import bose_hubbard_sector_hamiltonian, matrix_to_dense

SCHEMA_VERSION = "cv-tepid.bose-hubbard-high-temperature.v1"

ORDER_COLORS = {
    1: "#56B4E9",
    2: "#E69F00",
    4: "#009E73",
    6: "#D55E00",
    8: "#CC79A7",
}


def apply_paper_style() -> None:
    """Set compact, LaTeX-compatible manuscript typography."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.5,
            "axes.labelsize": 9.0,
            "axes.titlesize": 9.0,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.0,
            "axes.linewidth": 0.8,
            "lines.linewidth": 1.25,
            "lines.markersize": 4.2,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def add_panel_labels(axes) -> None:
    for label, axis in zip(
        ("(a)", "(b)", "(c)", "(d)", "(e)", "(f)"),
        np.atleast_1d(axes).ravel(),
    ):
        axis.text(
            0.025,
            0.955,
            label,
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontweight="bold",
            bbox={
                "facecolor": "white",
                "edgecolor": "none",
                "pad": 0.8,
                "alpha": 0.85,
            },
            zorder=10,
        )


@dataclass(frozen=True)
class BoseHubbardSpectrum:
    num_bosons: int
    hopping: float
    interaction: float
    lambda_bh: float
    eigenvalues: np.ndarray

    @property
    def dimension(self) -> int:
        return int(self.eigenvalues.size)

    @property
    def spectral_width(self) -> float:
        return float(np.max(self.eigenvalues) - np.min(self.eigenvalues))


def csv_ints(text: str) -> list[int]:
    values = [int(value.strip()) for value in text.split(",") if value.strip()]
    if not values:
        raise ValueError("Expected a nonempty comma-separated integer list.")
    return values


def code_interaction_from_lambda(
    hopping: float,
    num_bosons: int,
    lambda_bh: float,
) -> float:
    """Return ``U`` for ``Lambda_BH=N_B U/J`` and ``-U n(n-1)/2``."""
    if hopping <= 0:
        raise ValueError("hopping must be > 0.")
    if num_bosons <= 0:
        raise ValueError("num_bosons must be > 0.")
    return float(lambda_bh) * float(hopping) / float(num_bosons)


def two_site_bh_spectrum(
    num_bosons: int,
    hopping: float = 1.0,
    lambda_bh: float = -4.0,
) -> BoseHubbardSpectrum:
    interaction = code_interaction_from_lambda(
        hopping, num_bosons, lambda_bh
    )
    hamiltonian, _ = bose_hubbard_sector_hamiltonian(
        num_bosons=num_bosons,
        num_sites=2,
        cutoff=num_bosons + 1,
        hopping=hopping,
        interaction=interaction,
        chemical_potential=0.0,
        periodic=False,
        storage="dense",
    )
    eigenvalues = np.linalg.eigvalsh(
        np.asarray(matrix_to_dense(hamiltonian), dtype=np.complex128)
    ).real
    return BoseHubbardSpectrum(
        num_bosons=int(num_bosons),
        hopping=float(hopping),
        interaction=float(interaction),
        lambda_bh=float(lambda_bh),
        eigenvalues=eigenvalues,
    )


def exact_spectral_thermodynamics(eigenvalues, beta: float) -> dict:
    if beta <= 0:
        raise ValueError("beta must be > 0.")
    energies = np.asarray(eigenvalues, dtype=float).ravel()
    shifted = energies - float(np.min(energies))
    weights = np.exp(-beta * shifted)
    probabilities = weights / np.sum(weights)
    log_partition = -beta * float(np.min(energies)) + float(
        np.log(np.sum(weights))
    )
    energy = float(np.dot(probabilities, energies))
    entropy = float(
        -np.dot(probabilities, np.log(np.clip(probabilities, 1e-300, 1.0)))
    )
    return {
        "log_partition": log_partition,
        "free_energy": -log_partition / beta,
        "energy": energy,
        "entropy": entropy,
        "probabilities": probabilities,
    }


def load_tepid_temperature_points(
    path: Path | str,
    *,
    method: str = "joint_spherical",
    protocol: str = "independent",
) -> list[dict]:
    """Load median TEPID observables at each beta from the benchmark JSON."""
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    selected = [
        row
        for row in payload.get("runs", [])
        if row.get("method") == method and row.get("protocol") == protocol
    ]
    if not selected:
        raise ValueError(
            f"No TEPID rows found for method={method!r}, protocol={protocol!r}."
        )

    points: list[dict] = []
    for beta in sorted({float(row["beta"]) for row in selected}):
        beta_rows = [row for row in selected if np.isclose(row["beta"], beta)]
        point = {
            "beta": beta,
            "method": method,
            "protocol": protocol,
            "num_seeds": len(beta_rows),
        }
        for field in (
            "free_energy",
            "energy",
            "entropy",
            "full_gibbs_infidelity",
            "truncated_gibbs_infidelity",
            "excited_state_infidelity",
        ):
            point[field] = float(
                np.median([float(row[field]) for row in beta_rows])
            )
        points.append(point)
    return points


def tepid_full_reference_errors(point: dict, eigenvalues) -> dict:
    """Errors of a numerical TEPID point relative to the full exact Gibbs state."""
    energies = np.asarray(eigenvalues, dtype=float)
    exact = exact_spectral_thermodynamics(energies, float(point["beta"]))
    width = max(float(np.max(energies) - np.min(energies)), 1e-15)
    entropy_scale = max(float(np.log(energies.size)), 1e-15)
    errors = {
        "dimensionless_free_energy_error": abs(
            float(point["beta"])
            * (float(point["free_energy"]) - exact["free_energy"])
        ),
        "energy_spectral_width_error": abs(
            float(point["energy"]) - exact["energy"]
        )
        / width,
        "entropy_log_dimension_error": abs(
            float(point["entropy"]) - exact["entropy"]
        )
        / entropy_scale,
        # For the verified exact rank-two subspace in this benchmark, the
        # squared-Uhlmann infidelity equals the omitted-level trace distance.
        "gibbs_trace_distance": float(point["full_gibbs_infidelity"]),
    }
    errors["composite_error"] = max(errors.values())
    return errors


def exact_rank_truncation_errors(eigenvalues, beta: float, rank: int) -> dict:
    """Analytical thermodynamic/state error of the exact lowest-rank Gibbs state."""
    energies = np.asarray(eigenvalues, dtype=float)
    if rank < 1 or rank > energies.size:
        raise ValueError("rank must lie inside the supplied spectrum.")
    full = exact_spectral_thermodynamics(energies, beta)
    truncated = exact_spectral_thermodynamics(energies[:rank], beta)
    width = max(float(np.max(energies) - np.min(energies)), 1e-15)
    entropy_scale = max(float(np.log(energies.size)), 1e-15)
    omitted_probability = float(np.sum(full["probabilities"][rank:]))
    errors = {
        "dimensionless_free_energy_error": abs(
            beta * (truncated["free_energy"] - full["free_energy"])
        ),
        "energy_spectral_width_error": abs(
            truncated["energy"] - full["energy"]
        )
        / width,
        "entropy_log_dimension_error": abs(
            truncated["entropy"] - full["entropy"]
        )
        / entropy_scale,
        "gibbs_trace_distance": omitted_probability,
    }
    errors["composite_error"] = max(errors.values())
    return errors


def centered_spectral_cumulants(eigenvalues, max_order: int) -> dict:
    """Return the mean energy and centered cumulants through ``max_order``."""
    if max_order < 1:
        raise ValueError("max_order must be >= 1.")
    energies = np.asarray(eigenvalues, dtype=float).ravel()
    if energies.size < 1 or not np.all(np.isfinite(energies)):
        raise ValueError("eigenvalues must be a nonempty finite array.")
    mean = float(np.mean(energies))
    centered = energies - mean
    moments = np.zeros(max_order + 1, dtype=float)
    cumulants = np.zeros(max_order + 1, dtype=float)
    moments[0] = 1.0
    for order in range(1, max_order + 1):
        moments[order] = float(np.mean(centered ** order))
        cumulants[order] = moments[order] - sum(
            comb(order - 1, lower_order - 1)
            * cumulants[lower_order]
            * moments[order - lower_order]
            for lower_order in range(1, order)
        )
    return {
        "mean_energy": mean,
        "centered_moments": moments,
        "centered_cumulants": cumulants,
    }


def high_temperature_thermodynamics(
    eigenvalues,
    beta: float,
    order: int,
) -> dict:
    """Cumulant expansion of ``log Z``, ``F``, ``E``, and ``S``."""
    if beta <= 0:
        raise ValueError("beta must be > 0.")
    if order < 1:
        raise ValueError("order must be >= 1.")
    energies = np.asarray(eigenvalues, dtype=float).ravel()
    data = centered_spectral_cumulants(energies, order)
    mean = float(data["mean_energy"])
    cumulants = np.asarray(data["centered_cumulants"], dtype=float)
    log_partition = float(np.log(energies.size) - beta * mean)
    energy = mean
    for degree in range(2, order + 1):
        log_partition += (
            (-beta) ** degree * cumulants[degree] / factorial(degree)
        )
        energy += (
            (-1) ** (degree + 1)
            * beta ** (degree - 1)
            * cumulants[degree]
            / factorial(degree - 1)
        )
    free_energy = -log_partition / beta
    entropy = log_partition + beta * energy
    return {
        "log_partition": float(log_partition),
        "free_energy": float(free_energy),
        "energy": float(energy),
        "entropy": float(entropy),
    }


def gibbs_probability_series(eigenvalues, beta: float, order: int) -> np.ndarray:
    """Maclaurin expansion of the normalized Gibbs probabilities.

    The expansion has unit trace at every order but is not projected onto the
    probability simplex. Negative values therefore diagnose where a truncated
    high-temperature series no longer represents a physical density matrix.
    """
    if beta < 0:
        raise ValueError("beta must be >= 0.")
    if order < 0:
        raise ValueError("order must be >= 0.")
    energies = np.asarray(eigenvalues, dtype=float).ravel()
    centered = energies - float(np.mean(energies))
    numerator = np.empty((energies.size, order + 1), dtype=float)
    for degree in range(order + 1):
        numerator[:, degree] = (-centered) ** degree / factorial(degree)
    denominator = np.sum(numerator, axis=0)

    reciprocal = np.zeros(order + 1, dtype=float)
    reciprocal[0] = 1.0 / denominator[0]
    for degree in range(1, order + 1):
        reciprocal[degree] = -sum(
            denominator[inner] * reciprocal[degree - inner]
            for inner in range(1, degree + 1)
        ) / denominator[0]

    coefficient = np.zeros_like(numerator)
    for degree in range(order + 1):
        coefficient[:, degree] = sum(
            numerator[:, inner] * reciprocal[degree - inner]
            for inner in range(degree + 1)
        )
    powers = beta ** np.arange(order + 1, dtype=float)
    return coefficient @ powers


def even_taylor_gibbs_state(
    eigenvalues,
    beta: float,
    order: int,
) -> dict:
    """Physical even-order Taylor approximation to the Gibbs state.

    This approximation truncates the shifted Boltzmann operator itself,

    ``exp[-beta (H-E_min)] ~= sum_{k=0}^K [-beta(H-E_min)]^k/k!``,

    and normalizes afterwards.  For even ``K`` the scalar polynomial is
    strictly positive on the non-negative real axis, so the resulting
    spectral density matrix is positive and has unit trace.  Unlike the
    strict Maclaurin series of the already-normalized probabilities above,
    this form is a simple resummation and remains useful to larger ``beta``.
    """
    if beta < 0:
        raise ValueError("beta must be >= 0.")
    if order < 0 or order % 2:
        raise ValueError("order must be a non-negative even integer.")
    energies = np.asarray(eigenvalues, dtype=float).ravel()
    if energies.size < 1 or not np.all(np.isfinite(energies)):
        raise ValueError("eigenvalues must be a nonempty finite array.")

    arguments = beta * (energies - float(np.min(energies)))
    weights = np.ones_like(arguments)
    absolute_term_sum = np.ones_like(arguments)
    term = np.ones_like(arguments)
    for degree in range(1, order + 1):
        term *= -arguments / float(degree)
        weights += term
        absolute_term_sum += np.abs(term)

    # Wide many-site spectra at K ~ 70--100 can suffer catastrophic
    # cancellation in binary64 even though the even Taylor polynomial is
    # mathematically positive.  Re-evaluate only those numerically suspect
    # points with decimal arithmetic.  This is an analytical-reference path,
    # not part of the variational optimizer, so robustness is more important
    # than the small additional cost.
    cancellation_condition = np.max(
        absolute_term_sum / np.maximum(np.abs(weights), np.finfo(float).tiny)
    )
    if (
        np.min(weights) < -1e-12
        or not np.all(np.isfinite(weights))
        or cancellation_condition > 1e8
    ):
        decimal_precision = max(80, int(order) + 32)
        stable_weights = []
        with localcontext() as context:
            context.prec = decimal_precision
            for argument in arguments:
                x = Decimal.from_float(float(argument))
                decimal_term = Decimal(1)
                decimal_weight = Decimal(1)
                for degree in range(1, order + 1):
                    decimal_term *= -x / Decimal(degree)
                    decimal_weight += decimal_term
                stable_weights.append(float(decimal_weight))
        weights = np.asarray(stable_weights, dtype=float)
    # The even Taylor polynomial of exp(-x) is positive for x >= 0.  Keep a
    # narrow numerical guard so a roundoff-sized negative value cannot enter
    # the entropy logarithm on unusually wide spectra.
    if np.min(weights) < -1e-12:
        raise FloatingPointError(
            "Even Taylor Boltzmann weights lost positivity numerically."
        )
    weights = np.maximum(weights, 0.0)
    probabilities = weights / float(np.sum(weights))
    energy = float(np.dot(probabilities, energies))
    entropy = float(
        -np.dot(probabilities, np.log(np.clip(probabilities, 1e-300, 1.0)))
    )
    free_energy = energy if beta == 0 else energy - entropy / beta
    return {
        "free_energy": float(free_energy),
        "energy": energy,
        "entropy": entropy,
        "probabilities": probabilities,
        "minimum_weight": float(np.min(weights)),
    }


def thermodynamic_state_errors(
    approximation: dict,
    exact: dict,
    eigenvalues,
    beta: float,
) -> dict:
    """Common four-component error budget for two spectral Gibbs states."""
    energies = np.asarray(eigenvalues, dtype=float).ravel()
    approximate_probabilities = np.asarray(
        approximation["probabilities"], dtype=float
    )
    exact_probabilities = np.asarray(exact["probabilities"], dtype=float)
    if approximate_probabilities.shape != exact_probabilities.shape:
        raise ValueError("Approximate and exact probabilities must have equal shape.")
    width = max(float(np.max(energies) - np.min(energies)), 1e-15)
    entropy_scale = max(float(np.log(energies.size)), 1e-15)
    root_fidelity = float(
        np.sum(
            np.sqrt(
                np.clip(approximate_probabilities, 0.0, None)
                * np.clip(exact_probabilities, 0.0, None)
            )
        )
    )
    errors = {
        "dimensionless_free_energy_error": abs(
            beta * (float(approximation["free_energy"]) - exact["free_energy"])
        ),
        "energy_spectral_width_error": abs(
            float(approximation["energy"]) - exact["energy"]
        )
        / width,
        "entropy_log_dimension_error": abs(
            float(approximation["entropy"]) - exact["entropy"]
        )
        / entropy_scale,
        "gibbs_infidelity": max(0.0, 1.0 - min(1.0, root_fidelity**2)),
    }
    errors["composite_error"] = max(errors.values())
    return errors


def compute_rows(
    spectra: list[BoseHubbardSpectrum],
    betas,
    orders,
) -> list[dict]:
    rows: list[dict] = []
    for spectrum in spectra:
        entropy_scale = max(float(np.log(spectrum.dimension)), 1e-15)
        width_scale = max(spectrum.spectral_width, 1e-15)
        for beta in betas:
            exact = exact_spectral_thermodynamics(spectrum.eigenvalues, beta)
            for order in orders:
                approximation = high_temperature_thermodynamics(
                    spectrum.eigenvalues, beta, order
                )
                probabilities = gibbs_probability_series(
                    spectrum.eigenvalues, beta, order
                )
                trace_distance = 0.5 * float(
                    np.sum(np.abs(probabilities - exact["probabilities"]))
                )
                errors = {
                    "dimensionless_free_energy_error": abs(
                        beta
                        * (
                            approximation["free_energy"]
                            - exact["free_energy"]
                        )
                    ),
                    "energy_spectral_width_error": abs(
                        approximation["energy"] - exact["energy"]
                    )
                    / width_scale,
                    "entropy_log_dimension_error": abs(
                        approximation["entropy"] - exact["entropy"]
                    )
                    / entropy_scale,
                    "gibbs_trace_distance": trace_distance,
                }
                rows.append(
                    {
                        "num_bosons": spectrum.num_bosons,
                        "sector_dimension": spectrum.dimension,
                        "lambda_bh": spectrum.lambda_bh,
                        "interaction": spectrum.interaction,
                        "spectral_width": spectrum.spectral_width,
                        "beta": float(beta),
                        "order": int(order),
                        "exact_free_energy": exact["free_energy"],
                        "exact_energy": exact["energy"],
                        "exact_entropy": exact["entropy"],
                        "approx_free_energy": approximation["free_energy"],
                        "approx_energy": approximation["energy"],
                        "approx_entropy": approximation["entropy"],
                        **errors,
                        "composite_error": max(errors.values()),
                        "minimum_approx_probability": float(
                            np.min(probabilities)
                        ),
                        "state_is_positive": bool(
                            np.min(probabilities) >= -1e-12
                        ),
                        "probability_trace_error": abs(
                            float(np.sum(probabilities)) - 1.0
                        ),
                    }
                )
    return rows


def largest_valid_beta(
    rows: list[dict],
    num_bosons: int,
    order: int,
    tolerance: float,
) -> float | None:
    selected = sorted(
        (
            row
            for row in rows
            if row["num_bosons"] == num_bosons and row["order"] == order
        ),
        key=lambda row: row["beta"],
    )
    valid = [
        row["beta"]
        for row in selected
        if row["composite_error"] <= tolerance and row["state_is_positive"]
    ]
    return None if not valid else float(max(valid))


def summarize(rows: list[dict], spectra: list[BoseHubbardSpectrum], orders) -> dict:
    summary: dict[str, dict] = {}
    for spectrum in spectra:
        model_summary = {
            "sector_dimension": spectrum.dimension,
            "interaction": spectrum.interaction,
            "spectral_width": spectrum.spectral_width,
            "largest_beta_with_positive_state_and_composite_error_below": {},
        }
        for tolerance in (1e-2, 1e-3):
            model_summary[
                "largest_beta_with_positive_state_and_composite_error_below"
            ][str(tolerance)] = {
                str(order): largest_valid_beta(
                    rows, spectrum.num_bosons, order, tolerance
                )
                for order in orders
            }
        summary[str(spectrum.num_bosons)] = model_summary
    return summary


def _rows_for(rows, num_bosons: int, order: int) -> list[dict]:
    return sorted(
        (
            row
            for row in rows
            if row["num_bosons"] == num_bosons and row["order"] == order
        ),
        key=lambda row: row["beta"],
    )


def plot_nb2_observables(
    rows: list[dict],
    spectrum: BoseHubbardSpectrum,
    orders,
    output: Path,
    *,
    tepid_points: list[dict] | None = None,
) -> None:
    apply_paper_style()
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(7.15, 5.25),
        sharex=True,
        constrained_layout=True,
    )
    panels = (
        ("free_energy", r"Free energy $F$"),
        ("energy", r"Energy $\langle H\rangle$"),
        ("entropy", r"Entropy $S$"),
    )
    # This panel shows the regime where a high-temperature expansion is meant
    # to be used. Beyond beta J ~= 1 the higher Taylor polynomials diverge so
    # strongly that they obscure the exact thermodynamic curves; that breakdown
    # is displayed quantitatively in Figures B and C instead.
    reference = [
        row for row in _rows_for(rows, 2, min(orders)) if row["beta"] <= 1.0
    ]
    beta_values = np.asarray([row["beta"] for row in reference])
    rank_two = [
        exact_spectral_thermodynamics(spectrum.eigenvalues[:2], float(beta))
        for beta in beta_values
    ]
    plotted_tepid = [
        point
        for point in (tepid_points or [])
        if float(point["beta"]) <= 1.0 + 1e-12
    ]
    for ax, (field, label) in zip(axes.ravel()[:3], panels):
        ax.plot(
            beta_values,
            [row[f"exact_{field}"] for row in reference],
            color="black",
            linewidth=1.7,
            label=r"exact full rank",
            zorder=5,
        )
        ax.plot(
            beta_values,
            [row[field] for row in rank_two],
            color="0.35",
            linestyle="--",
            linewidth=1.35,
            label=r"exact rank-$2$",
            zorder=4,
        )
        for order in orders:
            selected = [
                row for row in _rows_for(rows, 2, order) if row["beta"] <= 1.0
            ]
            ax.plot(
                beta_values,
                [row[f"approx_{field}"] for row in selected],
                color=ORDER_COLORS.get(order),
                linewidth=1.05,
                label=fr"high-$T$, $K={order}$",
                zorder=2,
            )
        if plotted_tepid:
            ax.plot(
                [point["beta"] for point in plotted_tepid],
                [point[field] for point in plotted_tepid],
                linestyle="none",
                marker="D",
                markersize=4.6,
                markerfacecolor="white",
                markeredgecolor="black",
                markeredgewidth=1.0,
                label=r"TEPID $m=2$ (joint spherical)",
                zorder=7,
            )
        ax.set_xscale("log")
        ax.set_ylabel(label)
        ax.grid(True, which="major", alpha=0.24)
        ax.grid(True, which="minor", alpha=0.07)

    state_ax = axes.ravel()[3]
    for order in orders:
        selected = [
            row for row in _rows_for(rows, 2, order) if row["beta"] <= 1.0
        ]
        state_ax.loglog(
            beta_values,
            np.maximum(
                [row["gibbs_trace_distance"] for row in selected], 1e-18
            ),
            color=ORDER_COLORS.get(order),
            linewidth=1.05,
            label=fr"high-$T$, $K={order}$",
        )
    rank_two_state_error = [
        exact_rank_truncation_errors(spectrum.eigenvalues, float(beta), 2)[
            "gibbs_trace_distance"
        ]
        for beta in beta_values
    ]
    state_ax.loglog(
        beta_values,
        np.maximum(rank_two_state_error, 1e-18),
        color="0.35",
        linestyle="--",
        linewidth=1.35,
    )
    if plotted_tepid:
        state_ax.plot(
            [point["beta"] for point in plotted_tepid],
            np.maximum(
                [point["full_gibbs_infidelity"] for point in plotted_tepid],
                1e-18,
            ),
            linestyle="none",
            marker="D",
            markersize=4.6,
            markerfacecolor="white",
            markeredgecolor="black",
            markeredgewidth=1.0,
            zorder=7,
        )
    state_ax.set_ylabel(r"Gibbs-state trace distance")
    state_ax.grid(True, which="major", alpha=0.24)
    state_ax.grid(True, which="minor", alpha=0.07)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=4,
        loc="outside upper center",
        frameon=False,
    )
    fig.supxlabel(r"Inverse temperature $\beta J$")
    add_panel_labels(axes)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_nb2_errors(
    rows: list[dict],
    spectrum: BoseHubbardSpectrum,
    orders,
    output: Path,
    *,
    tepid_points: list[dict] | None = None,
) -> None:
    apply_paper_style()
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(7.15, 5.25),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    panels = (
        ("dimensionless_free_energy_error", r"$|\beta\Delta F|$"),
        ("energy_spectral_width_error", r"$|\Delta E|/(E_{\max}-E_{\min})$"),
        ("entropy_log_dimension_error", r"$|\Delta S|/\log d$"),
        ("gibbs_trace_distance", r"$D_{\rm tr}(\rho_K,\rho_G)$"),
    )
    for ax, (field, label) in zip(axes.ravel(), panels):
        for order in orders:
            selected = _rows_for(rows, 2, order)
            ax.loglog(
                [row["beta"] for row in selected],
                np.maximum([row[field] for row in selected], 1e-18),
                color=ORDER_COLORS.get(order),
                linewidth=1.05,
                label=fr"$K={order}$",
            )
        rank_two_errors = [
            (
                float(row["beta"]),
                exact_rank_truncation_errors(
                    spectrum.eigenvalues, float(row["beta"]), 2
                )[field],
            )
            for row in _rows_for(rows, 2, min(orders))
        ]
        ax.loglog(
            [row[0] for row in rank_two_errors],
            np.maximum([row[1] for row in rank_two_errors], 1e-18),
            color="0.35",
            linestyle="--",
            linewidth=1.35,
            label=r"exact rank-$2$",
        )
        if tepid_points:
            point_errors = [
                tepid_full_reference_errors(point, spectrum.eigenvalues)
                for point in tepid_points
            ]
            ax.plot(
                [point["beta"] for point in tepid_points],
                np.maximum([row[field] for row in point_errors], 1e-18),
                linestyle="none",
                marker="D",
                markersize=4.6,
                markerfacecolor="white",
                markeredgecolor="black",
                markeredgewidth=1.0,
                label=r"TEPID $m=2$",
                zorder=7,
            )
        ax.axvline(0.5, color="grey", linestyle=":", linewidth=1.1)
        ax.set_ylabel(label)
        ax.grid(True, which="major", alpha=0.24)
        ax.grid(True, which="minor", alpha=0.07)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=4,
        loc="outside upper center",
        frameon=False,
    )
    fig.supxlabel(r"Inverse temperature $\beta J$")
    add_panel_labels(axes)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_particle_number_comparison(
    rows: list[dict],
    spectra,
    orders,
    output: Path,
    *,
    tepid_points: list[dict] | None = None,
) -> None:
    # A vertical layout remains readable when inserted on a portrait manuscript
    # page; the previous 1x3 layout made tick and legend text too small.
    apply_paper_style()
    fig, axes = plt.subplots(
        len(spectra),
        1,
        figsize=(7.15, 6.6),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    axes = np.atleast_1d(axes)
    for ax, spectrum in zip(axes, spectra):
        for order in orders:
            selected = _rows_for(rows, spectrum.num_bosons, order)
            ax.loglog(
                [row["beta"] for row in selected],
                np.maximum([row["composite_error"] for row in selected], 1e-18),
                color=ORDER_COLORS.get(order),
                linewidth=1.05,
                label=fr"high-$T$, $K={order}$",
            )
        if spectrum.num_bosons == 2:
            reference = _rows_for(rows, spectrum.num_bosons, min(orders))
            rank_two = [
                exact_rank_truncation_errors(
                    spectrum.eigenvalues, float(row["beta"]), 2
                )["composite_error"]
                for row in reference
            ]
            ax.loglog(
                [row["beta"] for row in reference],
                np.maximum(rank_two, 1e-18),
                color="0.35",
                linestyle="--",
                linewidth=1.35,
                label=r"exact rank-$2$",
                zorder=5,
            )
            if tepid_points:
                point_errors = [
                    tepid_full_reference_errors(point, spectrum.eigenvalues)[
                        "composite_error"
                    ]
                    for point in tepid_points
                ]
                ax.plot(
                    [point["beta"] for point in tepid_points],
                    np.maximum(point_errors, 1e-18),
                    linestyle="none",
                    marker="D",
                    markersize=4.6,
                    markerfacecolor="white",
                    markeredgecolor="black",
                    markeredgewidth=1.0,
                    label=r"TEPID $m=2$ (joint spherical)",
                    zorder=7,
                )
        ax.axhline(1e-2, color="grey", linestyle=":", linewidth=1.0)
        ax.axhline(1e-3, color="grey", linestyle="--", linewidth=1.0)
        ax.set_title(
            fr"$N_B={spectrum.num_bosons}$, $d={spectrum.dimension}$"
        )
        ax.grid(True, which="major", alpha=0.24)
        ax.grid(True, which="minor", alpha=0.07)
    fig.supylabel("Largest normalized thermodynamic/state error")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=4,
        loc="outside upper center",
        frameon=False,
    )
    fig.supxlabel(r"Inverse temperature $\beta J$")
    for label, axis in zip(("(a)", "(b)", "(c)"), axes):
        axis.text(
            0.025,
            0.93,
            label,
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8, "alpha": 0.85},
            zorder=10,
        )
    fig.savefig(output, dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare exact and analytical high-T Bose-Hubbard states.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--num_bosons", default="2,4,6")
    parser.add_argument("--orders", default="1,2,4,6,8")
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--lambda_bh", type=float, default=-4.0)
    parser.add_argument("--beta_min", type=float, default=0.01)
    parser.add_argument("--beta_max", type=float, default=3.0)
    parser.add_argument("--beta_num", type=int, default=241)
    parser.add_argument(
        "--output_dir", default="output/bose_hubbard_high_temperature"
    )
    parser.add_argument(
        "--tepid_results",
        default="output/bh_temperature_optimization/temperature_resolved_results.json",
        help=(
            "Temperature-resolved TEPID JSON used for numerical markers. "
            "Pass an empty string to omit the markers."
        ),
    )
    parser.add_argument(
        "--tepid_method",
        choices=["joint_spherical", "joint_softmax", "profiled"],
        default="joint_spherical",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    boson_numbers = sorted(set(csv_ints(args.num_bosons)))
    orders = sorted(set(csv_ints(args.orders)))
    if any(number <= 0 for number in boson_numbers):
        raise ValueError("Every particle number must be > 0.")
    if any(order < 1 for order in orders):
        raise ValueError("Every expansion order must be >= 1.")
    if args.beta_min <= 0 or args.beta_max <= args.beta_min:
        raise ValueError("Require 0 < beta_min < beta_max.")
    if args.beta_num < 2:
        raise ValueError("beta_num must be >= 2.")

    betas = np.geomspace(args.beta_min, args.beta_max, args.beta_num)
    betas = np.sort(np.unique(np.append(betas, [0.5, 1.0, 3.0])))
    spectra = [
        two_site_bh_spectrum(number, args.J, args.lambda_bh)
        for number in boson_numbers
    ]
    tepid_points: list[dict] = []
    if args.tepid_results:
        tepid_path = Path(args.tepid_results)
        if tepid_path.exists():
            tepid_points = load_tepid_temperature_points(
                tepid_path,
                method=args.tepid_method,
                protocol="independent",
            )
        else:
            raise FileNotFoundError(
                f"Requested TEPID overlay data do not exist: {tepid_path}"
            )
    rows = compute_rows(spectra, betas, orders)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "metadata": {
            "model": "canonical_two_site_bose_hubbard",
            "hamiltonian": (
                "H=-J(a1^dagger a2+a2^dagger a1)"
                "-(U/2)sum_i n_i(n_i-1)"
            ),
            "J": args.J,
            "lambda_bh": args.lambda_bh,
            "interaction_mapping": "U/J=Lambda_BH/N_B",
            "num_bosons": boson_numbers,
            "orders": orders,
            "beta_min": args.beta_min,
            "beta_max": args.beta_max,
            "beta_num": int(len(betas)),
            "free_energy_error": "abs(beta*(F_K-F_exact))",
            "energy_error": "abs(E_K-E_exact)/(E_max-E_min)",
            "entropy_error": "abs(S_K-S_exact)/log(d)",
            "state_error": "0.5*sum_i abs(p_i^(K)-p_i)",
            "validity_rule": (
                "composite error below tolerance and every truncated-state "
                "eigenvalue >= -1e-12"
            ),
            "tepid_overlay": (
                None
                if not tepid_points
                else {
                    "path": str(args.tepid_results),
                    "method": args.tepid_method,
                    "protocol": "independent",
                    "points": len(tepid_points),
                }
            ),
        },
        "spectra": {
            str(spectrum.num_bosons): {
                "sector_dimension": spectrum.dimension,
                "interaction": spectrum.interaction,
                "spectral_width": spectrum.spectral_width,
                "eigenvalues": [float(value) for value in spectrum.eigenvalues],
            }
            for spectrum in spectra
        },
        "summary": summarize(rows, spectra, orders),
        "rows": rows,
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "high_temperature_results.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    with (output_dir / "high_temperature_results.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    if 2 in boson_numbers:
        nb2_spectrum = next(
            spectrum for spectrum in spectra if spectrum.num_bosons == 2
        )
        plot_nb2_observables(
            rows,
            nb2_spectrum,
            orders,
            output_dir / "figure_A_nb2_observables.png",
            tepid_points=tepid_points,
        )
        plot_nb2_errors(
            rows,
            nb2_spectrum,
            orders,
            output_dir / "figure_B_nb2_errors.png",
            tepid_points=tepid_points,
        )
    plot_particle_number_comparison(
        rows,
        spectra,
        orders,
        output_dir / "figure_C_particle_number_comparison.png",
        tepid_points=tepid_points,
    )
    print(json.dumps(payload["summary"], indent=2))
    print(f"Saved high-temperature Bose--Hubbard results to {output_dir}")


if __name__ == "__main__":
    main()
