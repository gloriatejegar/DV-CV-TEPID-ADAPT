#!/usr/bin/env python3
"""Regenerate paper-style BH correlation figures from plot-complete NPZ/JSON.

Paper figures use NumPy, Matplotlib and LaTeX. Use --no-tex for a preview.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import os
import sys
import tempfile
sys.dont_write_bytecode = True
BASE = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "cv_tepid_bh_correlation_fonts"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np

SCHEMA = "cv-tepid.bh-thermal-correlations.v1"
FONT = 9
# Okabe-Ito blue and vermillion: color-vision-deficiency-friendly, with
# stronger contrast on white than the palette's lighter yellow-orange.
COLORS = {"lambda_m3": "#0072B2", "lambda_p3": "#D55E00"}
STYLES = {"full_exact": "-", "rank_exact": "--", "tepid": "None"}
LABELS = {"imbalance": r"A=n_0-n_1", "current": r"A=j_{01}"}
TEPID_MARKER = {"marker": "o", "markersize": 4.2, "markerfacecolor": "none",
                "markeredgewidth": 0.7}


def load_plot_data(data_dir: Path):
    meta = json.loads((data_dir / "correlations.json").read_text(encoding="utf-8"))
    if meta["schema"] != SCHEMA:
        raise ValueError("unsupported correlation data schema")
    array_path = data_dir / "correlations.npz"
    if hashlib.sha256(array_path.read_bytes()).hexdigest() != meta["arrays_sha256"]:
        raise ValueError("curve archive hash disagrees with audited metadata")
    with np.load(array_path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    if len(arrays["tau"]) != meta["time_points"] or not np.all(np.isfinite(arrays["tau"])):
        raise ValueError("time grid disagrees with metadata")
    for key in COLORS:
        for observable in LABELS:
            for curve in ("tepid", "rank_exact", "full_exact", "error_optimization", "error_truncation", "error_total"):
                value = arrays[f"{key}__{observable}__{curve}"]
                if value.shape != arrays["tau"].shape or not np.all(np.isfinite(value)):
                    raise ValueError("invalid or missing plot curve")
    return meta, arrays


def paper_style(font_size=FONT, *, use_tex=True):
    plt.rcParams.update({
        "text.usetex": use_tex, "text.latex.preamble": r"\usepackage{amsmath,amssymb}",
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "CMU Serif", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "font.size": font_size, "axes.labelsize": font_size, "xtick.labelsize": font_size,
        "ytick.labelsize": font_size, "legend.fontsize": font_size,
        "axes.linewidth": 0.7, "figure.dpi": 180, "savefig.facecolor": "white",
    })


def _case_label(row):
    dagger = r"^{\dagger}" if not row["met_target"] else ""
    return rf"$\Lambda_{{\rm BH}}={row['lambda_BH']:+g}{dagger}$"


def add_in_panel_legends(fig, axes, cases, kind):
    """Place boxed legends inside the axes, in measured curve-free space.

    Both linear and log plots reserve a top band. Its height is determined
    from the rendered legend rather than assuming a fixed number of rows.
    This changes only display limits, never the underlying curve arrays.
    """
    case_handles = [Line2D([], [], color=color, lw=1.4, label=_case_label(cases[key]))
                    for key, color in COLORS.items()]
    if kind == "complex_error":
        style_handles = [Line2D([], [], color="black", ls=style, lw=1.25, label=label)
                         for style, label in (("-", r"$|C_V-C_m|$"),
                                              ("--", r"$|C_m-C_G|$"), (":", r"$|C_V-C_G|$"))]
    else:
        style_handles = [Line2D([], [], color="black", lw=1.2, label=r"$\mathrm{Gibbs\ (ED)}$"),
                         Line2D([], [], color="black", ls="--", lw=1.2, label=r"$\mathrm{Exact}\ m=9$"),
                         Line2D([], [], color="black", ls="None",
                                label=r"$\mathrm{TEPID},\ m=9$", **TEPID_MARKER)]
    legends = [ax.legend(handles=handles, loc="upper right", frameon=True,
                         fancybox=False, facecolor="white", edgecolor="0.6",
                         framealpha=1, handlelength=1.9, borderpad=0.35,
                         labelspacing=0.25, borderaxespad=0.5)
               for ax, handles in zip(axes, (case_handles, style_handles))]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fractions = [(legend.get_window_extent(renderer).height + 10) / ax.bbox.height
                 for ax, legend in zip(axes, legends)]
    reserve = max(fractions)
    if reserve >= 0.65:
        raise ValueError("font/legend too large for this figure's panel height")
    for ax in axes:
        lo, hi = ax.get_ylim()
        transform = ax.yaxis.get_transform()
        low, high = transform.transform(np.array([lo, hi]))
        # Current upper limit already exceeds every sampled curve. Keep it
        # below the legend's lower edge by adding a measured top display band.
        new_high = low + (high - low) / (1 - reserve)
        ax.set_ylim(lo, transform.inverted().transform(np.array([new_high]))[0])
    fig.canvas.draw()
    return legends


def plot_figures(data_dir: Path, output_dir: Path, font_size=FONT, *, use_tex=True):
    meta, arrays = load_plot_data(data_dir)
    paper_style(font_size, use_tex=use_tex)
    output_dir.mkdir(parents=True, exist_ok=True)
    tau = arrays["tau"]
    outputs = []
    captions = []
    for kind in ("real", "imaginary", "complex_error"):
        fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.05))
        fig.subplots_adjust(left=0.10, right=0.987, bottom=0.18, top=0.93, wspace=0.30)
        fig.text(0.53, 0.025, r"$\tau=tJ/\hbar$", ha="center")
        for panel, (ax, observable) in enumerate(zip(axes, LABELS)):
            ax.grid(True, which="major", color="0.8", alpha=0.35, linewidth=0.45)
            ax.tick_params(which="both", direction="in", length=3, width=0.7, pad=2)
            ax.text(0, 1.025, f"({chr(97+panel)})", transform=ax.transAxes,
                    ha="left", va="bottom", fontsize=font_size, clip_on=False)
            for key, color in COLORS.items():
                row = meta["cases"][key]
                scale = row["observables"][observable]["equal_time_full_gibbs"]
                if kind == "complex_error":
                    for error, style in (("optimization", "-"), ("truncation", "--"), ("total", ":")):
                        values = np.abs(arrays[f"{key}__{observable}__error_{error}"]) / scale
                        # Zero errors are omitted on a logarithmic axis, never replaced in data.
                        ax.plot(tau, np.where(values > 0, values, np.nan), color=color, ls=style, lw=1.25)
                    ax.set_yscale("log")
                    ax.yaxis.set_minor_locator(NullLocator())
                    ax.set_ylabel(r"$|\delta C_A(\tau)|/C_G(0)$", labelpad=2)
                else:
                    for curve, style in STYLES.items():
                        value = arrays[f"{key}__{observable}__{curve}"] / scale
                        y = value.real if kind == "real" else value.imag
                        kwargs = {"color": color, "ls": style, "lw": 1.2}
                        if curve == "tepid":
                            kwargs.update(TEPID_MARKER, markevery=max(1, len(tau)//35))
                        ax.plot(tau, y, **kwargs)
                    part = r"\operatorname{Re}" if kind == "real" else r"\operatorname{Im}"
                    ax.set_ylabel(rf"${part}\,C_A(\tau)/C_G(0)$", labelpad=2)
                ax.set_xlim(tau[0], tau[-1])
                ax.set_xticks(np.linspace(tau[0], tau[-1], 5))
        add_in_panel_legends(fig, axes, meta["cases"], kind)
        if kind == "complex_error":
            lo = min(ax.get_ylim()[0] for ax in axes)
            hi = max(ax.get_ylim()[1] for ax in axes)
            for ax in axes: ax.set_ylim(lo, hi)
        stem = output_dir / ("bh_thermal_correlation_" + kind)
        for extension in ("pdf",):
            path = stem.with_suffix("." + extension)
            fig.savefig(path, facecolor="white")
            outputs.append(str(path))
        plt.close(fig)
        description = {"real": "Real parts", "imaginary": "Imaginary parts",
                       "complex_error": "Complex-magnitude preparation, truncation, and total errors"}[kind]
        case_text = '; '.join(
            f"Lambda_BH={row['lambda_BH']:+g}, beta*J={row['beta_J']:.8f}, "
            f"m={row['rank']}, Ng={row['num_physical_gates']}, met_target={row['met_target']}"
            for row in meta['cases'].values())
        captions.append(description + ' of complete-sector BH autocorrelations. '
                        + case_text + '. See correlations.tex for the manuscript caption.\n')
    # Caption snippets, not a standalone LaTeX document.
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=BASE / "data")
    parser.add_argument("--output-dir", type=Path, default=BASE / "pdf")
    parser.add_argument("--font-size", type=float, default=FONT)
    parser.add_argument("--no-tex", action="store_true", help="Use Matplotlib fonts for a preview.")
    args = parser.parse_args()
    print("\n".join(plot_figures(args.data_dir, args.output_dir, args.font_size,
                                 use_tex=not args.no_tex)))


if __name__ == "__main__":
    main()
