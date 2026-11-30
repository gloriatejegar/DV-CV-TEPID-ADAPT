#!/usr/bin/env python3
"""Prescreen high-temperature/finite-rank overlap for a larger BH sector.

This calculation is the inexpensive analytical step that should precede a
three-site TEPID-ADAPT optimization.  It answers two questions using only the
exact spectrum of a small fixed-particle-number sector:

1. up to which inverse temperature is an even-order Taylor approximation to
   the Boltzmann operator accurate; and
2. above which inverse temperature is an exact rank-``m`` Gibbs state accurate?

Where both conditions hold, a rank-``m`` TEPID calculation and the analytical
high-temperature approximation can be compared without either reference
being intrinsically outside its range of validity.  The default calculation
uses an open three-site Bose--Hubbard chain at unit filling, ``L=N_B=3``.  Its
canonical Hilbert space has dimension ten, so the exact calculation remains
tiny while already being less special than the two-site benchmark.

The error definition is deliberately identical to the two-site study.  The
composite error is the maximum of

* ``|beta (F-F_G)|``;
* ``|E-E_G| / (E_max-E_min)``;
* ``|S-S_G| / log(d)``; and
* Gibbs-state infidelity.

Two repulsive interaction strengths are included by default: ``U/J=-2/3``, inherited
from the earlier ``lambda_BH=-4, N_B=6`` two-site convention, and ``U/J=-4``, a
more strongly interacting comparison. No local Fock cutoff approximation is
made: fixed total particle number bounds every local occupation by ``N_B``.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import tempfile

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "cv_tepid_matplotlib_cache"),
)

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIRECTORY = REPOSITORY_ROOT / "scripts"
if str(SCRIPTS_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIRECTORY))

from run_bh_high_temperature import (
    apply_paper_style,
    even_taylor_gibbs_state,
    exact_rank_truncation_errors,
    exact_spectral_thermodynamics,
    thermodynamic_state_errors,
)
from tepid_sector import bose_hubbard_sector_hamiltonian, matrix_to_dense


SCHEMA_VERSION = "cv-tepid.bh-multisite-high-temperature-overlap.v1"
HIGH_T_COLORS = {32: "#56B4E9", 48: "#009E73", 64: "#E69F00"}
RANK_COLORS = {4: "0.70", 6: "0.25", 8: "#CC79A7"}
RANK_LINESTYLES = {4: ":", 6: "--", 8: "-."}
OBSERVABLE_PANELS = (
    ("free_energy", r"Free energy $F/J$"),
    ("energy", r"Energy $\langle H\rangle/J$"),
    ("entropy", r"Entropy $S$"),
    ("gibbs_fidelity", r"Gibbs-state fidelity $\mathcal{F}$"),
)


@dataclass(frozen=True)
class SectorSpectrum:
    """Exact spectrum and metadata for one canonical Bose--Hubbard sector."""

    num_sites: int
    num_bosons: int
    hopping: float
    interaction: float
    periodic: bool
    basis: tuple[tuple[int, ...], ...]
    eigenvalues: np.ndarray

    @property
    def dimension(self) -> int:
        return int(self.eigenvalues.size)

    @property
    def spectral_width(self) -> float:
        return float(np.ptp(self.eigenvalues))


def csv_ints(text: str) -> list[int]:
    values = sorted({int(value.strip()) for value in text.split(",") if value.strip()})
    if not values:
        raise ValueError("Expected a nonempty comma-separated integer list.")
    return values


def csv_floats(text: str) -> list[float]:
    values = [float(value.strip()) for value in text.split(",") if value.strip()]
    if not values or any(not np.isfinite(value) for value in values):
        raise ValueError("Expected a nonempty comma-separated finite-number list.")
    return values


def bose_hubbard_spectrum(
    *,
    num_sites: int,
    num_bosons: int,
    hopping: float,
    interaction: float,
    periodic: bool,
) -> SectorSpectrum:
    """Build and diagonalize a fixed-``N_B`` Bose--Hubbard Hamiltonian."""
    hamiltonian, basis = bose_hubbard_sector_hamiltonian(
        num_bosons=num_bosons,
        num_sites=num_sites,
        # In a fixed-N sector no site can contain more than N particles.
        # cutoff=N+1 therefore retains the complete canonical Hilbert space.
        cutoff=num_bosons + 1,
        hopping=hopping,
        interaction=interaction,
        chemical_potential=0.0,
        periodic=periodic,
        storage="dense",
    )
    dense = np.asarray(matrix_to_dense(hamiltonian), dtype=np.complex128)
    if not np.allclose(dense, dense.conj().T, atol=1e-12, rtol=0.0):
        raise ValueError("Constructed Bose--Hubbard Hamiltonian is not Hermitian.")
    eigenvalues = np.linalg.eigvalsh(dense).real
    return SectorSpectrum(
        num_sites=int(num_sites),
        num_bosons=int(num_bosons),
        hopping=float(hopping),
        interaction=float(interaction),
        periodic=bool(periodic),
        basis=tuple(basis),
        eigenvalues=eigenvalues,
    )


def analytical_rows(
    spectrum: SectorSpectrum,
    betas: np.ndarray,
    orders: list[int],
    ranks: list[int],
) -> list[dict]:
    """Evaluate exact, high-T, and exact finite-rank thermal quantities."""
    rows: list[dict] = []
    for beta in betas:
        beta = float(beta)
        exact = exact_spectral_thermodynamics(spectrum.eigenvalues, beta)
        rows.append(
            {
                "family": "exact",
                "beta": beta,
                "free_energy": exact["free_energy"],
                "energy": exact["energy"],
                "entropy": exact["entropy"],
                "gibbs_fidelity": 1.0,
                "composite_error": 0.0,
            }
        )

        for order in orders:
            approximation = even_taylor_gibbs_state(
                spectrum.eigenvalues, beta, int(order)
            )
            errors = thermodynamic_state_errors(
                approximation,
                exact,
                spectrum.eigenvalues,
                beta,
            )
            rows.append(
                {
                    "family": "high_temperature",
                    "beta": beta,
                    "order": int(order),
                    "free_energy": approximation["free_energy"],
                    "energy": approximation["energy"],
                    "entropy": approximation["entropy"],
                    "gibbs_fidelity": 1.0 - errors["gibbs_infidelity"],
                    **errors,
                }
            )

        for rank in ranks:
            rank = int(rank)
            errors = exact_rank_truncation_errors(
                spectrum.eigenvalues, beta, rank
            )
            errors["gibbs_infidelity"] = errors.pop("gibbs_trace_distance")
            truncated = exact_spectral_thermodynamics(
                spectrum.eigenvalues[:rank], beta
            )
            rows.append(
                {
                    "family": "rank_truncation",
                    "beta": beta,
                    "rank": rank,
                    "free_energy": truncated["free_energy"],
                    "energy": truncated["energy"],
                    "entropy": truncated["entropy"],
                    "gibbs_fidelity": 1.0 - errors["gibbs_infidelity"],
                    **errors,
                }
            )
    return rows


def selected_rows(
    rows: list[dict], family: str, key: str | None = None, value: int | None = None
) -> list[dict]:
    selected = [row for row in rows if row["family"] == family]
    if key is not None:
        selected = [row for row in selected if row[key] == value]
    return sorted(selected, key=lambda row: row["beta"])


def contiguous_intervals(betas: np.ndarray, valid: np.ndarray) -> list[tuple[float, float]]:
    """Convert a Boolean mask on an ordered grid into closed grid intervals."""
    if betas.ndim != 1 or valid.shape != betas.shape:
        raise ValueError("betas and valid must be equal-length one-dimensional arrays.")
    intervals: list[tuple[float, float]] = []
    start: int | None = None
    for index, is_valid in enumerate(valid):
        if bool(is_valid) and start is None:
            start = index
        if start is not None and (not bool(is_valid) or index == valid.size - 1):
            stop = index if bool(is_valid) and index == valid.size - 1 else index - 1
            intervals.append((float(betas[start]), float(betas[stop])))
            start = None
    return intervals


def overlap_table(
    rows: list[dict],
    *,
    interaction: float,
    orders: list[int],
    ranks: list[int],
    tolerance: float,
) -> list[dict]:
    """Return the common-validity intervals for every ``(K,m)`` pair."""
    records: list[dict] = []
    for order in orders:
        high_t = selected_rows(rows, "high_temperature", "order", order)
        betas = np.asarray([row["beta"] for row in high_t], dtype=float)
        high_errors = np.asarray(
            [row["composite_error"] for row in high_t], dtype=float
        )
        high_valid = high_errors <= tolerance
        high_intervals = contiguous_intervals(betas, high_valid)
        for rank in ranks:
            rank_rows = selected_rows(rows, "rank_truncation", "rank", rank)
            if len(rank_rows) != len(high_t):
                raise ValueError("High-T and finite-rank curves use different grids.")
            rank_errors = np.asarray(
                [row["composite_error"] for row in rank_rows], dtype=float
            )
            rank_valid = rank_errors <= tolerance
            intervals = contiguous_intervals(betas, high_valid & rank_valid)
            if intervals:
                # The present curves are monotonic on the relevant grid and
                # yield one interval.  Storing one row per interval also keeps
                # the file correct if a future approximation is nonmonotonic.
                for interval_index, (lower, upper) in enumerate(intervals):
                    records.append(
                        {
                            "interaction_over_J": float(interaction),
                            "order": int(order),
                            "rank": int(rank),
                            "interval_index": interval_index,
                            "beta_J_lower": lower,
                            "beta_J_upper": upper,
                            "log_width": float(np.log(upper / lower)),
                            "tolerance": float(tolerance),
                            "high_t_beta_J_upper": (
                                float(high_intervals[-1][1])
                                if high_intervals
                                else np.nan
                            ),
                            "rank_beta_J_lower": float(
                                betas[np.flatnonzero(rank_valid)[0]]
                            ),
                        }
                    )
            else:
                records.append(
                    {
                        "interaction_over_J": float(interaction),
                        "order": int(order),
                        "rank": int(rank),
                        "interval_index": -1,
                        "beta_J_lower": np.nan,
                        "beta_J_upper": np.nan,
                        "log_width": 0.0,
                        "tolerance": float(tolerance),
                        "high_t_beta_J_upper": (
                            float(high_intervals[-1][1])
                            if high_intervals
                            else np.nan
                        ),
                        "rank_beta_J_lower": (
                            float(betas[np.flatnonzero(rank_valid)[0]])
                            if np.any(rank_valid)
                            else np.nan
                        ),
                    }
                )
    return records


def chosen_interval(
    overlap_records: list[dict], *, interaction: float, order: int, rank: int
) -> list[tuple[float, float]]:
    return [
        (float(row["beta_J_lower"]), float(row["beta_J_upper"]))
        for row in overlap_records
        if np.isclose(row["interaction_over_J"], interaction)
        and row["order"] == order
        and row["rank"] == rank
        and row["interval_index"] >= 0
    ]


def draw_overlap_bands(axis, intervals: list[tuple[float, float]]) -> None:
    for lower, upper in intervals:
        axis.axvspan(lower, upper, color="#009E73", alpha=0.10, linewidth=0, zorder=0)


def tepid_points_for_interaction(
    points_by_interaction: dict[float, list[dict]] | None,
    interaction: float,
) -> list[dict]:
    """Look up optional numerical points without relying on exact float keys."""
    if not points_by_interaction:
        return []
    for key, points in points_by_interaction.items():
        if np.isclose(float(key), float(interaction)):
            return sorted(points, key=lambda point: point["beta"])
    return []


def plot_observables(
    cases: list[tuple[SectorSpectrum, list[dict]]],
    overlap_records: list[dict],
    *,
    display_orders: list[int],
    display_ranks: list[int],
    chosen_order: int,
    chosen_rank: int,
    output: Path,
    tepid_points_by_interaction: dict[float, list[dict]] | None = None,
) -> None:
    """Paper-style absolute thermodynamics for both interaction strengths."""
    apply_paper_style()
    fig, axes = plt.subplots(
        len(cases),
        4,
        figsize=(7.15, 4.65),
        sharex=True,
        constrained_layout=False,
        squeeze=False,
    )
    for row_index, (spectrum, rows) in enumerate(cases):
        exact = selected_rows(rows, "exact")
        intervals = chosen_interval(
            overlap_records,
            interaction=spectrum.interaction / spectrum.hopping,
            order=chosen_order,
            rank=chosen_rank,
        )
        tepid_points = tepid_points_for_interaction(
            tepid_points_by_interaction,
            spectrum.interaction / spectrum.hopping,
        )
        for column_index, (field, ylabel) in enumerate(OBSERVABLE_PANELS):
            axis = axes[row_index, column_index]
            axis.plot(
                [row["beta"] for row in exact],
                [row[field] for row in exact],
                color="black",
                linewidth=1.8,
                label="exact full rank",
                zorder=5,
            )
            for order in display_orders:
                selected = selected_rows(rows, "high_temperature", "order", order)
                axis.plot(
                    [row["beta"] for row in selected],
                    [row[field] for row in selected],
                    color=HIGH_T_COLORS[order],
                    linewidth=1.45 if order == chosen_order else 0.95,
                    alpha=1.0 if order == chosen_order else 0.82,
                    label=fr"high-$T$ $K={order}$",
                    zorder=3,
                )
            for rank in display_ranks:
                selected = selected_rows(rows, "rank_truncation", "rank", rank)
                axis.plot(
                    [row["beta"] for row in selected],
                    [row[field] for row in selected],
                    color=RANK_COLORS[rank],
                    linestyle=RANK_LINESTYLES[rank],
                    linewidth=1.55 if rank == chosen_rank else 1.0,
                    label=fr"exact rank-$m={rank}$",
                    zorder=4,
                )
            if tepid_points:
                axis.plot(
                    [point["beta"] for point in tepid_points],
                    [point[field] for point in tepid_points],
                    linestyle="none",
                    marker="D",
                    markersize=4.5,
                    markerfacecolor="white",
                    markeredgecolor="#0072B2",
                    markeredgewidth=1.15,
                    label=fr"TEPID $m={chosen_rank}$",
                    zorder=8,
                )
            draw_overlap_bands(axis, intervals)
            axis.set_xscale("log")
            axis.grid(True, which="major", alpha=0.24)
            axis.grid(True, which="minor", alpha=0.07)
            if row_index == len(cases) - 1:
                axis.set_xlabel(r"Inverse temperature $\beta J$")
            if row_index == 0:
                axis.set_title(ylabel, pad=4.0)
            if column_index == 0:
                axis.set_ylabel(fr"$U/J={spectrum.interaction/spectrum.hopping:g}$")
            if field == "gibbs_fidelity":
                axis.set_ylim(-0.03, 1.03)

    for label, axis in zip(
        ("(a)", "(b)", "(c)", "(d)", "(e)", "(f)", "(g)", "(h)"),
        axes.ravel(),
    ):
        axis.text(
            0.035,
            0.95,
            label,
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6, "alpha": 0.82},
            zorder=10,
        )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    fig.legend(
        unique.values(),
        unique.keys(),
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        frameon=False,
        columnspacing=1.25,
        handlelength=2.8,
    )
    spectrum = cases[0][0]
    fig.suptitle(
        fr"Three-site Bose--Hubbard thermodynamics: $L=N_B={spectrum.num_sites}$, $d={spectrum.dimension}$",
        y=0.992,
        fontsize=9.5,
    )
    fig.subplots_adjust(left=0.075, right=0.992, bottom=0.105, top=0.79, wspace=0.23, hspace=0.18)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_overlap_summary(
    cases: list[tuple[SectorSpectrum, list[dict]]],
    overlap_records: list[dict],
    *,
    display_orders: list[int],
    display_ranks: list[int],
    all_orders: list[int],
    all_ranks: list[int],
    chosen_order: int,
    chosen_rank: int,
    tolerance: float,
    output: Path,
    tepid_points_by_interaction: dict[float, list[dict]] | None = None,
) -> None:
    """Plot composite errors and the full ``(K,m)`` overlap map."""
    apply_paper_style()
    fig, axes = plt.subplots(
        len(cases),
        2,
        figsize=(7.15, 5.05),
        constrained_layout=False,
        squeeze=False,
        gridspec_kw={"width_ratios": (1.35, 1.0)},
    )
    positive_widths = [
        row["log_width"] for row in overlap_records if row["log_width"] > 0.0
    ]
    width_norm = Normalize(vmin=0.0, vmax=max(positive_widths, default=1.0))
    image = None

    for row_index, (spectrum, rows) in enumerate(cases):
        interaction = spectrum.interaction / spectrum.hopping
        intervals = chosen_interval(
            overlap_records,
            interaction=interaction,
            order=chosen_order,
            rank=chosen_rank,
        )
        tepid_points = tepid_points_for_interaction(
            tepid_points_by_interaction,
            interaction,
        )
        error_axis = axes[row_index, 0]
        for order in display_orders:
            selected = selected_rows(rows, "high_temperature", "order", order)
            error_axis.loglog(
                [row["beta"] for row in selected],
                np.maximum([row["composite_error"] for row in selected], 1e-12),
                color=HIGH_T_COLORS[order],
                linewidth=1.5 if order == chosen_order else 1.0,
                label=fr"high-$T$ $K={order}$",
            )
        for rank in display_ranks:
            selected = selected_rows(rows, "rank_truncation", "rank", rank)
            error_axis.loglog(
                [row["beta"] for row in selected],
                np.maximum([row["composite_error"] for row in selected], 1e-12),
                color=RANK_COLORS[rank],
                linestyle=RANK_LINESTYLES[rank],
                linewidth=1.55 if rank == chosen_rank else 1.0,
                label=fr"exact rank-$m={rank}$",
            )
        if tepid_points:
            lower = [
                point.get("composite_error_minimum", point["composite_error"])
                for point in tepid_points
            ]
            upper = [
                point.get("composite_error_maximum", point["composite_error"])
                for point in tepid_points
            ]
            error_axis.vlines(
                [point["beta"] for point in tepid_points],
                np.maximum(lower, 1e-12),
                np.maximum(upper, 1e-12),
                color="#0072B2",
                alpha=0.55,
                linewidth=0.9,
                zorder=7,
            )
            error_axis.plot(
                [point["beta"] for point in tepid_points],
                np.maximum(
                    [point["composite_error"] for point in tepid_points],
                    1e-12,
                ),
                linestyle="none",
                marker="D",
                markersize=4.7,
                markerfacecolor="white",
                markeredgecolor="#0072B2",
                markeredgewidth=1.15,
                label=fr"TEPID $m={chosen_rank}$",
                zorder=8,
            )
        draw_overlap_bands(error_axis, intervals)
        error_axis.axhline(tolerance, color="0.5", linestyle=(0, (2, 2)), linewidth=0.8)
        error_axis.set_ylabel(
            fr"$U/J={interaction:g}$" + "\n" + r"Composite error $\epsilon_{\max}$"
        )
        error_axis.grid(True, which="major", alpha=0.24)
        error_axis.grid(True, which="minor", alpha=0.07)
        if row_index == len(cases) - 1:
            error_axis.set_xlabel(r"Inverse temperature $\beta J$")

        heat_axis = axes[row_index, 1]
        widths = np.zeros((len(all_ranks), len(all_orders)), dtype=float)
        labels = np.full(widths.shape, r"--", dtype=object)
        for rank_index, rank in enumerate(all_ranks):
            for order_index, order in enumerate(all_orders):
                matches = [
                    record
                    for record in overlap_records
                    if np.isclose(record["interaction_over_J"], interaction)
                    and record["rank"] == rank
                    and record["order"] == order
                    and record["interval_index"] >= 0
                ]
                if matches:
                    best = max(matches, key=lambda record: record["log_width"])
                    widths[rank_index, order_index] = best["log_width"]
                    labels[rank_index, order_index] = (
                        f"{best['beta_J_lower']:.2f}\n{best['beta_J_upper']:.2f}"
                    )
        image = heat_axis.imshow(
            widths,
            origin="lower",
            aspect="auto",
            cmap="YlGn",
            norm=width_norm,
        )
        heat_axis.set_xticks(np.arange(len(all_orders)), labels=all_orders)
        heat_axis.set_yticks(np.arange(len(all_ranks)), labels=all_ranks)
        heat_axis.set_ylabel(r"Rank $m$")
        if row_index == len(cases) - 1:
            heat_axis.set_xlabel(r"Taylor order $K$")
        for rank_index in range(len(all_ranks)):
            for order_index in range(len(all_orders)):
                color = "white" if width_norm(widths[rank_index, order_index]) > 0.56 else "black"
                heat_axis.text(
                    order_index,
                    rank_index,
                    labels[rank_index, order_index],
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color=color,
                )
        for spine in heat_axis.spines.values():
            spine.set_linewidth(0.8)

    for panel_index, (label, axis) in enumerate(
        zip(("(a)", "(b)", "(c)", "(d)"), axes.ravel())
    ):
        # Keep the heatmap labels away from the numerical interval printed in
        # the upper-left cell.
        is_heatmap = panel_index % 2 == 1
        axis.text(
            -0.13 if is_heatmap else 0.025,
            1.025 if is_heatmap else 0.95,
            label,
            transform=axis.transAxes,
            ha="left",
            va="bottom" if is_heatmap else "top",
            fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.7, "alpha": 0.84},
            zorder=10,
        )
    axes[0, 0].set_title(r"Accuracy crossover and common-validity window", pad=5.0)
    axes[0, 1].set_title(
        r"Common interval $[\beta_{\min}J,\beta_{\max}J]$", pad=5.0
    )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    fig.legend(
        unique.values(),
        unique.keys(),
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.936),
        frameon=False,
        columnspacing=1.35,
        handlelength=2.8,
    )
    if image is not None:
        colorbar = fig.colorbar(image, ax=axes[:, 1], fraction=0.045, pad=0.035)
        colorbar.set_label(r"Logarithmic interval width $\log(\beta_{\max}/\beta_{\min})$")
    fig.suptitle(
        fr"Three-site Bose--Hubbard high-$T$/rank prescreen: $\epsilon_{{\max}}\leq {100*tolerance:g}\%$",
        y=0.994,
        fontsize=9.5,
    )
    fig.subplots_adjust(left=0.102, right=0.895, bottom=0.09, top=0.79, wspace=0.31, hspace=0.23)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def write_rows_csv(path: Path, cases: list[tuple[SectorSpectrum, list[dict]]]) -> None:
    fields = [
        "interaction_over_J",
        "family",
        "beta",
        "order",
        "rank",
        "free_energy",
        "energy",
        "entropy",
        "gibbs_fidelity",
        "dimensionless_free_energy_error",
        "energy_spectral_width_error",
        "entropy_log_dimension_error",
        "gibbs_infidelity",
        "composite_error",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for spectrum, rows in cases:
            for row in rows:
                record = {field: row.get(field, "") for field in fields}
                record["interaction_over_J"] = spectrum.interaction / spectrum.hopping
                writer.writerow(record)


def write_overlap_csv(path: Path, records: list[dict]) -> None:
    if not records:
        raise ValueError("No overlap records to write.")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prescreen high-T and finite-rank overlap for multisite BH.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--num_sites", type=int, default=3)
    parser.add_argument("--num_bosons", type=int, default=3)
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--interactions", default="-0.6666666666666666,-4.0")
    parser.add_argument("--periodic", action="store_true")
    parser.add_argument("--orders", default="16,24,32,48,64")
    parser.add_argument("--ranks", default="4,6,8,9")
    parser.add_argument("--display_orders", default="32,48,64")
    parser.add_argument("--display_ranks", default="4,6,8")
    parser.add_argument("--chosen_order", type=int, default=48)
    parser.add_argument("--chosen_rank", type=int, default=6)
    parser.add_argument("--beta_min", type=float, default=0.02)
    parser.add_argument("--beta_max", type=float, default=5.0)
    parser.add_argument("--beta_num", type=int, default=1201)
    parser.add_argument("--tolerance", type=float, default=1e-2)
    parser.add_argument(
        "--output_dir", default="output/bh_multisite_high_t_overlap"
    )
    return parser.parse_args()


def main() -> None:
    cli = parse_args()
    interactions = csv_floats(cli.interactions)
    orders = csv_ints(cli.orders)
    ranks = csv_ints(cli.ranks)
    display_orders = csv_ints(cli.display_orders)
    display_ranks = csv_ints(cli.display_ranks)
    if cli.num_sites < 2 or cli.num_bosons < 1 or cli.J <= 0.0:
        raise ValueError("Require num_sites >= 2, num_bosons >= 1, and J > 0.")
    if cli.beta_min <= 0.0 or cli.beta_max <= cli.beta_min or cli.beta_num < 2:
        raise ValueError("Require 0 < beta_min < beta_max and beta_num >= 2.")
    if cli.tolerance <= 0.0:
        raise ValueError("tolerance must be > 0.")
    if any(order < 0 or order % 2 for order in orders):
        raise ValueError("Every Boltzmann Taylor order must be non-negative and even.")
    if not set(display_orders).issubset(orders):
        raise ValueError("display_orders must be a subset of orders.")
    if not set(display_ranks).issubset(ranks):
        raise ValueError("display_ranks must be a subset of ranks.")
    if cli.chosen_order not in orders or cli.chosen_rank not in ranks:
        raise ValueError("chosen_order and chosen_rank must be evaluated.")
    if not set(display_orders).issubset(HIGH_T_COLORS):
        raise ValueError("Add plotting colors for all display_orders.")
    if not set(display_ranks).issubset(RANK_COLORS):
        raise ValueError("Add plotting styles for all display_ranks.")

    betas = np.geomspace(cli.beta_min, cli.beta_max, cli.beta_num)
    cases: list[tuple[SectorSpectrum, list[dict]]] = []
    overlaps: list[dict] = []
    for interaction in interactions:
        spectrum = bose_hubbard_spectrum(
            num_sites=cli.num_sites,
            num_bosons=cli.num_bosons,
            hopping=cli.J,
            interaction=interaction,
            periodic=cli.periodic,
        )
        if any(rank < 1 or rank >= spectrum.dimension for rank in ranks):
            raise ValueError(
                f"Every rank must lie in [1, {spectrum.dimension - 1}] for this sector."
            )
        rows = analytical_rows(spectrum, betas, orders, ranks)
        cases.append((spectrum, rows))
        overlaps.extend(
            overlap_table(
                rows,
                interaction=interaction / cli.J,
                orders=orders,
                ranks=ranks,
                tolerance=cli.tolerance,
            )
        )

    output_dir = Path(cli.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_rows_csv(output_dir / "analytical_thermodynamics.csv", cases)
    write_overlap_csv(output_dir / "overlap_intervals.csv", overlaps)
    plot_observables(
        cases,
        overlaps,
        display_orders=display_orders,
        display_ranks=display_ranks,
        chosen_order=cli.chosen_order,
        chosen_rank=cli.chosen_rank,
        output=output_dir / "figure_H_three_site_bh_observables.png",
    )
    plot_overlap_summary(
        cases,
        overlaps,
        display_orders=display_orders,
        display_ranks=display_ranks,
        all_orders=orders,
        all_ranks=ranks,
        chosen_order=cli.chosen_order,
        chosen_rank=cli.chosen_rank,
        tolerance=cli.tolerance,
        output=output_dir / "figure_I_three_site_bh_overlap.png",
    )

    payload = {
        "schema_version": SCHEMA_VERSION,
        "metadata": {
            "num_sites": cli.num_sites,
            "num_bosons": cli.num_bosons,
            "sector_dimension": cases[0][0].dimension,
            "J": cli.J,
            "interactions": interactions,
            "periodic": cli.periodic,
            "orders": orders,
            "ranks": ranks,
            "chosen_order": cli.chosen_order,
            "chosen_rank": cli.chosen_rank,
            "beta_min": cli.beta_min,
            "beta_max": cli.beta_max,
            "beta_num": cli.beta_num,
            "tolerance": cli.tolerance,
            "composite_error_components": [
                "abs(beta * delta_free_energy)",
                "abs(delta_energy) / spectral_width",
                "abs(delta_entropy) / log(sector_dimension)",
                "gibbs_infidelity",
            ],
        },
        "spectra": [
            {
                "interaction_over_J": spectrum.interaction / spectrum.hopping,
                "basis": [list(state) for state in spectrum.basis],
                "eigenvalues_over_J": (
                    spectrum.eigenvalues / spectrum.hopping
                ).tolist(),
                "spectral_width_over_J": spectrum.spectral_width / spectrum.hopping,
            }
            for spectrum, _ in cases
        ],
        "overlap_intervals": overlaps,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    print(
        f"Canonical sector: L={cli.num_sites}, N_B={cli.num_bosons}, "
        f"d={cases[0][0].dimension}"
    )
    print(
        f"Common-validity criterion: composite error <= {100*cli.tolerance:g}%"
    )
    for spectrum, _ in cases:
        interaction = spectrum.interaction / spectrum.hopping
        intervals = chosen_interval(
            overlaps,
            interaction=interaction,
            order=cli.chosen_order,
            rank=cli.chosen_rank,
        )
        rendered = ", ".join(f"[{lower:.6f}, {upper:.6f}]" for lower, upper in intervals)
        print(
            f"U/J={interaction:g}: K={cli.chosen_order}, m={cli.chosen_rank} "
            f"overlap beta*J = {rendered or 'none'}"
        )
        print(
            "  spectrum/J = ["
            + ", ".join(f"{value/spectrum.hopping:.6f}" for value in spectrum.eigenvalues)
            + "]"
        )
    print(f"Wrote results to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
