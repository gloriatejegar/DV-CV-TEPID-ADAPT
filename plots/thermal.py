"""Thermodynamics and state accuracy (Figs. 5-10)."""

from __future__ import annotations

import json
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.ticker import LogLocator, NullFormatter, NullLocator
import numpy as np


COLORS = {3: "#009E73", 5: "#CC79A7", 7: "#E69F00", 9: "#0072B2"}
COLORS.update(zip(range(10, 101, 10), plt.cm.viridis(np.linspace(0.12, 0.85, 10))))
MARKERS = {
    "fresh_start": "*",
    "adaptive_temperature_continuation": "o",
    "adaptive_rank_continuation": "^",
}
SIZES = {"*": 65, "o": 29, "^": 36}
RANKS = (3, 5, 7, 9)
HIGH = (3, 5, 7, 10, 20, 40, 60, 80, 100)
KEYS = ("free_energy", "energy", "entropy", "full_gibbs_fidelity")
PANELS = {
    "bh_lambda_m3": ("J", (0.05, 0.07, 0.1, 0.2, 0.4, 0.8), r"$\Lambda_{\rm BH}=-3$"),
    "bh_lambda_p3": ("J", (), r"$\Lambda_{\rm BH}=+3$"),
    "bkc_kerr_um10": ("J", (0.06, 0.1, 0.2, 0.4, 0.8), r"$U/J=-1$"),
    "jch_j05_d0": ("g", (0.15, 0.2, 0.4, 0.8, 1.6), "$J/g=0.5$\n$\\delta/g=0$"),
    "pf_d32": ("E_h", (0.2, 0.5, 1, 2, 4), r"$D=32$"),
    "pf_high": ("E_h", (0.2, 0.5, 1, 2, 4), None),
}


def thermal(e, b, rank):
    weights = np.exp(-np.outer(b, e - e[0]))
    z = weights[:, :rank].sum(axis=1)
    energy = (weights[:, :rank] / z[:, None]) @ e[:rank]
    free = e[0] - np.log(z) / b
    return np.array([free, energy, b * (energy - free), z / weights.sum(axis=1)])


def validate(case):
    e, b = (np.asarray(case[k]) for k in ("eigenvalues", "betas"))
    ranks = case["ranks"]
    cells = {(row["rank"], row["beta"]): row for row in case["thermal"]}
    if len(cells) != len(case["thermal"]) or set(cells) != {(m, x) for m in ranks for x in b}:
        raise ValueError("Incomplete temperature grid")
    for m in ranks:
        exact = thermal(e, b, m)
        for j, beta in enumerate(b):
            row = cells[m, beta]
            f, energy, entropy, fidelity = (row[k] for k in KEYS)
            if not (
                abs(f - energy + entropy / beta) < 1e-9
                and abs(f - exact[0, j] - row["gap"]) < 1e-9
                and 0 <= fidelity <= exact[3, j] + 1e-9
                and row["gap"] <= row["threshold"]
                and row["strategy"] in MARKERS
                and abs(row["retained_weight"] - exact[3, j]) < 1e-9
            ):
                raise ValueError(row["cell"])
    for row in case["cold"]:
        m = row["rank"]
        if len(row["relative_error"]) != m + 2 or len(row["infidelity"]) != m + 2:
            raise ValueError("Incomplete endpoint data")
        np.testing.assert_allclose(
            row["infidelity"][-1], 1 - cells[m, b[-1]]["full_gibbs_fidelity"], atol=1e-10
        )
        np.testing.assert_allclose(
            row["relative_error"][:-2], abs(row["energies"] - e[:m]) / abs(e[:m]), atol=1e-11
        )


def label(ax, letter, high=False):
    ax.text(
        0,
        1.02 if high else 1.025,
        f"({letter})",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        clip_on=False,
    )


def thermal_axis(ax, name, case, k):
    high = name == "pf_high"
    unit, ticks, _ = PANELS[name]
    b, e = np.asarray(case["betas"]), np.asarray(case["eigenvalues"])
    ranks = HIGH if high else case["ranks"]
    x = np.unique(np.r_[np.geomspace(b[0], b[-1], 501 if high else 601), b])
    for m in (None, *ranks):
        ax.plot(
            x,
            thermal(e, x, m)[k],
            color="black" if m is None else COLORS[m],
            lw=(2.4 if high else 1.7) if m is None else (1.7 if high else 1.25),
            ls="-" if m is None else "--",
            zorder=2,
            label="Exact full rank" if m is None else rf"$m={m}$",
        )
    for row in case["thermal"]:
        if row["rank"] not in ranks:
            continue
        marker = MARKERS[row["strategy"]]
        size = (100 if marker == "*" else 42.25) if high else SIZES[marker]
        ax.scatter(
            row["beta"],
            row[KEYS[k]],
            s=size,
            marker=marker,
            color=COLORS[row["rank"]],
            edgecolor="white",
            linewidth=0.6 if high else 0.55,
            zorder=4,
        )
    ax.set_xscale("log")
    ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())
    if high:
        ax.grid(alpha=0.18)
        ax.set_ylim([(-19, 0.6), (-1.5, 5.1), (-0.1, 4.5), (-0.02, 1.08)][k])
    else:
        if name == "bh_lambda_m3":
            ax.set_xlim(b[0] * 0.88, b[-1] * 1.22)
        else:
            ax.set_xlim(b[0] * 0.90, b[-1] * 1.12)
        ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
        ax.tick_params(which="major", direction="in", length=3, width=0.7, pad=2)
        ax.tick_params(which="minor", direction="in", length=1.8, width=0.5)
        ax.grid(True, which="major", color=".8", alpha=0.35, lw=0.45)
        ax.margins(y=0.12)
        if k == 3:
            ax.set_ylim(-0.02, 1.08)
    axes = (
        rf"Free energy $F/{unit}$",
        rf"Energy $\langle H\rangle/{unit}$",
        r"Entropy $S/k_{\rm B}$",
        r"Full-Gibbs fidelity $\mathcal F$",
    )
    label(ax, "abcd"[k], high)
    ax.set_ylabel(axes[k], labelpad=4 if high else 2)
    if k == 0:
        if high:
            ax.legend(loc="lower right", ncol=2, framealpha=0.95)
        else:
            ax.legend(
                loc="lower right",
                fancybox=False,
                framealpha=0.97,
                edgecolor=".6",
                borderpad=0.35,
                labelspacing=0.25,
                handlelength=1.65,
            )


def state_axis(ax, name, case, side=None):
    right = ax.twinx()
    short = name == "bkc_kerr_um10"
    bh = side is not None
    xt = [7.7, 9.4] if short else ([9.7, 11.6] if bh else [9.7, 11.4])
    handles = []
    values = []
    for row in case["cold"]:
        m = row["rank"]
        x = [*range(m), *xt]
        c = COLORS[m]
        filled = ax.scatter(x, row["infidelity"], color=c, marker="s", s=11, zorder=3)
        ring = right.scatter(
            x,
            row["relative_error"],
            marker="o",
            s=14,
            facecolors="none",
            edgecolors=c,
            linewidth=0.7,
            zorder=4,
        )
        handles.append((filled, ring))
        values.extend(row["infidelity"] + row["relative_error"])
    bottom = 5e-11 if bh else (1e-10 if short else 1e-12)
    if min(values) < bottom or max(values) > 1.6:
        raise ValueError(f"Limits need adjustment for {name}")
    for axis in (ax, right):
        axis.set_yscale("log")
        axis.set_ylim(bottom, 1.6)
        axis.set_yticks([10.0**i for i in range(-10 if short or bh else -12, 1, 2)])
        axis.yaxis.set_minor_locator(NullLocator())
        axis.tick_params(which="major", direction="in", length=2.5, width=0.6, pad=2)
        for spine in axis.spines.values():
            spine.set_linewidth(0.6)
    ax.tick_params(axis="y", labelleft=side != 1)
    right.tick_params(axis="y", labelright=side != 0)
    right.grid(False)
    ax.grid(True, which="major", color=".75", alpha=0.28, lw=0.4)
    ax.axvline((case["ranks"][-1] - 1 + xt[0]) / 2, ls="--", lw=0.5, color=".45", zorder=1)
    ticks = list(range(0, case["ranks"][-1], 2 if bh else 1))
    ax.set_xticks(ticks + xt, [str(i) for i in ticks] + [r"$\hat\rho_m$", r"$\hat\rho_G$"])
    ax.set_xlim((-0.6, 12.2) if bh else ((-0.5, 10.0) if short else (-0.5, 12.0)))
    label(ax, "a" if side == 0 else "b")
    ax.text(
        0.035, 0.965, PANELS[name][2], transform=ax.transAxes, ha="left", va="top", linespacing=1.0
    )
    if side != 1:
        loc = "lower right" if bh else ("upper center" if name == "pf_d32" else "lower center")
        options = {"bbox_to_anchor": (0.56, 1.012)} if name == "pf_d32" else {}
        indices = [0, 1, 2, 3] if bh else ([0, 1, 2] if short else [0, 2, 1, 3])
        ax.legend(
            [handles[i] for i in indices],
            [rf"$m={case['ranks'][i]}$" for i in indices],
            handler_map={tuple: HandlerTuple(ndivide=None, pad=0.06)},
            fancybox=False,
            framealpha=0.97,
            edgecolor=".6",
            handlelength=0.95,
            loc=loc,
            ncol=2,
            borderpad=0.35,
            columnspacing=1.2,
            handletextpad=0.35,
            labelspacing=0.30,
            **options,
        )
    return right


def check_and_save(fig, path):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        legend = ax.get_legend()
        if legend is None:
            continue
        box = legend.get_window_extent(renderer)
        bounds = ax.get_window_extent(renderer)
        if not all(bounds.contains(*xy) for xy in box.get_points()):
            raise ValueError(f"Rank legend exceeds axes in {path}")
        for twin in fig.axes:
            if twin.get_position().bounds != ax.get_position().bounds:
                continue
            for coll in twin.collections:
                xy = coll.get_offset_transform().transform(coll.get_offsets())
                radius = (math.sqrt(float(max(coll.get_sizes()))) / 2 + 1) * fig.dpi / 72
                if any(
                    box.x0 - radius <= x <= box.x1 + radius
                    and box.y0 - radius <= y <= box.y1 + radius
                    for x, y in xy
                ):
                    raise ValueError(f"Legend obscures markers in {path}")
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)
    print(path, flush=True)


def draw(source, folder):
    data = json.loads((source / "thermal_panels.json").read_bytes())["scans"]
    for case in data.values():
        validate(case)
    plt.rcParams.update(
        {
            "text.usetex": True,
            "text.latex.preamble": r"\usepackage{amssymb}",
            "font.family": "serif",
            "font.serif": ["Computer Modern Roman"],
            "font.size": 9,
            "axes.labelsize": 9,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.linewidth": 0.75,
            "figure.dpi": 180,
            "savefig.facecolor": "white",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.75), sharex=True)
    fig.subplots_adjust(left=0.092, right=0.989, bottom=0.12, top=0.95, hspace=0.16, wspace=0.25)
    for k, ax in enumerate(axes.flat):
        thermal_axis(ax, "bh_lambda_m3", data["bh_lambda_m3"], k)
    fig.text(0.54, 0.027, r"Inverse temperature $\beta J$", ha="center")
    check_and_save(fig, folder / "bh_lambda_m3_four_panel.pdf")
    left_axis = r"Infidelity $1-\mathcal F$ ($\blacksquare$)"
    right_axis = r"Relative (free-)energy error ($\bigcirc$)"
    state_index = "State index / Gibbs state"
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.75))
    fig.subplots_adjust(left=0.10, right=0.90, bottom=0.22, top=0.91, wspace=0.08)
    for i, name in enumerate(("bh_lambda_m3", "bh_lambda_p3")):
        state_axis(axes[i], name, data[name], i)
    fig.text(0.028, 0.59, left_axis, rotation=90, ha="center", va="center")
    fig.text(0.978, 0.59, right_axis, rotation=90, ha="center", va="center")
    fig.text(0.5, 0.025, state_index, ha="center")
    check_and_save(fig, folder / "bh_state_accuracy_lambda_m3_p3.pdf")
    for name, image in (
        ("bkc_kerr_um10", "bkc_kerr_state_accuracy_um10"),
        ("jch_j05_d0", "jch_state_accuracy_j05_d0"),
        ("pf_d32", "pf_state_accuracy_d32"),
    ):
        fig = plt.figure(figsize=(3.55, 2.65))
        left = fig.add_axes([0.18, 0.22, 0.79, 0.69])
        thermal_axis(left, name, data[name], 0)
        fig.text(0.575, 0.025, rf"Inverse temperature $\beta {PANELS[name][0]}$", ha="center")
        check_and_save(fig, folder / f"{name}_free_energy.pdf")
        fig = plt.figure(figsize=(3.55, 2.65))
        right = fig.add_axes([0.19, 0.22, 0.62, 0.69])
        state_axis(right, name, data[name])
        fig.text(0.038, 0.58, left_axis, rotation=90, ha="center", va="center")
        fig.text(0.975, 0.58, right_axis, rotation=90, ha="center", va="center")
        fig.text(0.51, 0.025, state_index, ha="center")
        check_and_save(fig, folder / f"{image}.pdf")
    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.labelsize": 14,
            "legend.fontsize": 10,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "axes.linewidth": 0.8,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.95, bottom=0.11, wspace=0.28, hspace=0.18)
    for k, ax in enumerate(axes.flat):
        thermal_axis(ax, "pf_high", data["pf_high"], k)
    fig.supxlabel(r"Inverse temperature $\beta E_h$", y=0.02)
    check_and_save(fig, folder / "pf_thermal_four_panel_high_ranks.pdf")
