"""Exact Gibbs free energies relative to the largest cutoff (Figs. 16 and 17)."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, NullFormatter

FONT = 9
FLOOR = 1e-12


def style():
    plt.rcParams.update(
        {
            "text.usetex": True,
            "pgf.texsystem": "pdflatex",
            "pgf.rcfonts": False,
            "pgf.preamble": r"\usepackage{amsmath,amssymb}",
            "text.latex.preamble": r"\usepackage{amsmath,amssymb}",
            "font.family": "serif",
            "font.serif": ["Computer Modern Roman", "CMU Serif", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "font.size": FONT,
            "axes.labelsize": FONT,
            "legend.fontsize": FONT,
            "xtick.labelsize": FONT,
            "ytick.labelsize": FONT,
            "axes.linewidth": 0.7,
            "figure.dpi": 180,
        }
    )


def legend(ax, handles, **kwargs):
    return ax.legend(
        handles=handles,
        loc=kwargs.pop("loc", "upper right"),
        fancybox=False,
        framealpha=1,
        facecolor="white",
        edgecolor=".6",
        handlelength=1.6,
        labelspacing=0.25,
        borderpad=0.35,
        borderaxespad=0.5,
        **kwargs,
    )


def reserve(fig, axes, legends):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    limits = [ax.get_ylim() for ax in axes]
    for ax, key, (lo, hi) in zip(axes, legends, limits):
        if key is None:
            continue
        box = key.get_window_extent(renderer)
        overlap = any(
            box.padded(3).contains(*p)
            for line in ax.lines
            for p in ax.transData.transform(line.get_xydata())
            if np.isfinite(p).all()
        )
        overlap = overlap or any(
            box.overlaps(patch.get_window_extent(renderer)) for patch in ax.patches
        )
        if not overlap:
            continue
        fraction = (key.get_window_extent(renderer).height + 10) / ax.bbox.height
        transform = ax.yaxis.get_transform()
        low, high = transform.transform([lo, hi])
        ax.set_ylim(lo, transform.inverted().transform([low + (high - low) / (1 - fraction)])[0])
    fig.canvas.draw()


def differences(folder, arrays):
    """Use each case's largest saved cutoff as its common thermal reference."""
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.05))
    fig.subplots_adjust(left=0.10, right=0.987, bottom=0.19, top=0.93, wspace=0.28)
    colors = ("#CC79A7", "#E69F00", "#0072B2", "#009E73")
    for i, (ax, slug) in enumerate(zip(axes, ("um05", "um10"))):
        beta = arrays[f"{slug}__beta_J"]
        u = (-0.5, -1.0)[i]
        prefix = f"{slug}__D"
        cutoffs = sorted(
            int(key[len(prefix) : -2])
            for key in arrays
            if key.startswith(prefix) and key.endswith("_F") and key[len(prefix) : -2].isdigit()
        )
        reference = cutoffs[-1]
        for d, color in zip(cutoffs[:-1], colors, strict=True):
            values = np.abs(arrays[f"{slug}__D{d}_F"] - arrays[f"{slug}__D{reference}_F"])
            ax.plot(beta, np.maximum(values, 1e-12), color=color, lw=1.25, label=rf"$D={d}$")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(5e-13, None)
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_xlim(beta[0] * 0.9, beta[-1] * 1.12)
        ax.set_xticks([0.06, 0.1, 0.2, 0.4, 0.8])
        ax.set_xticklabels(["0.06", "0.1", "0.2", "0.4", "0.8"])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_ylabel(rf"$|F_{{G,D}}-F_{{G,{reference}}}|/J$", labelpad=2)
        ax.grid(True, which="major", color=".8", alpha=0.35, lw=0.45)
        ax.tick_params(which="both", direction="in", length=3, width=0.7, pad=2)
        ax.text(0, 1.025, f"({chr(97 + i)})", transform=ax.transAxes, va="bottom", clip_on=False)
        ax.text(0.96, 0.96, rf"$U/J={u:g}$", transform=ax.transAxes, ha="right", va="top")
    axes[1].legend(
        loc="lower left",
        fancybox=False,
        framealpha=1,
        facecolor="white",
        edgecolor=".6",
        labelspacing=0.25,
        borderpad=0.35,
        handlelength=1.6,
    )
    lo = min(ax.get_ylim()[0] for ax in axes)
    hi = max(ax.get_ylim()[1] for ax in axes)
    for ax in axes:
        ax.set_ylim(lo, hi)
    fig.text(0.54, 0.025, r"Inverse temperature $\beta J$", ha="center")
    fig.savefig(folder / "bkc_thermal_cutoff_differences.pdf")
    plt.close(fig)


def thermal_differences(folder, arrays):
    """Export the thermal cutoff comparison alone, with no panel letter."""
    fig, ax = plt.subplots(figsize=(3.55, 3.05))
    fig.subplots_adjust(left=0.21, right=0.987, bottom=0.19, top=0.95)
    beta = arrays["beta_Eh"]
    cutoffs = sorted(int(key[1:-2]) for key in arrays if key.startswith("D") and key.endswith("_F"))
    reference = cutoffs[-1]
    colors = ("#CC79A7", "#E69F00", "#0072B2", "#009E73", "#56B4E9", "#D55E00")
    for d, color in zip(cutoffs[:-1], colors, strict=True):
        delta = np.abs(arrays[f"D{d}_F"] - arrays[f"D{reference}_F"])
        ax.plot(beta, np.maximum(delta, FLOOR), color=color, lw=1.25, label=rf"$D={d}$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.16, 5.1)
    ax.set_xticks([0.2, 0.5, 1, 2, 4])
    ax.set_xticklabels(["0.2", "0.5", "1", "2", "4"])
    ax.set_ylim(FLOOR / 2, None)
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylabel(rf"$|F_{{G,D}}-F_{{G,{reference}}}|/E_h$", labelpad=2)
    ax.set_xlabel(r"Inverse temperature $\beta E_h$", labelpad=3)
    ax.grid(True, which="major", color=".8", alpha=0.35, lw=0.45, zorder=0)
    ax.tick_params(which="both", direction="in", length=3, width=0.7, pad=2)
    key = legend(
        ax,
        [
            Line2D([], [], color=c, lw=1.25, label=rf"$D={d}$")
            for d, c in zip(cutoffs[:-1], colors, strict=True)
        ],
    )
    reserve(fig, [ax], [key])
    ax.xaxis.set_minor_formatter(NullFormatter())
    fig.savefig(folder / "pf_photon_cutoff_differences.pdf")
    plt.close(fig)


def draw(source, folder):
    style()
    with np.load(source / "cutoffs.npz") as arrays:
        differences(folder, arrays)
        thermal_differences(folder, arrays)
