#!/usr/bin/env python3
"""Reproduce the two PF four-panel figures from adjacent JSON data.

Inputs (in ``data/``):
    pf_d16.json
    pf_d32.json

Each file contains the model, case, ranks, beta_grid_Eh,
exact_eigenvalues_Eh, and selected_cells.  A selected cell supplies beta_Eh,
rank, strategy, free_energy_Eh, energy_Eh, entropy_S_over_kB,
full_gibbs_fidelity, and met_target.  The exact curves are calculated from
the supplied full Ne=2, Sz=0 finite-cutoff eigenvalues; no optimizer is run.

Requirements: Python, NumPy, Matplotlib, and (for the default article fonts)
a LaTeX installation with amssymb.  Pass --no-tex if LaTeX is unavailable.

Run: python plot_four_panels.py (PDFs only by default, saved in pdf/).
Run python plot_state_accuracy.py for the endpoint-accuracy PDF and
python verify_bundle.py to validate the data and saved file hashes.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

# Isolate renderer caches between cases and between the two plotting scripts.
# Concurrent TeX cache construction can otherwise leave incomplete glyphs.
sys.dont_write_bytecode = True
BASE = Path(__file__).resolve().parent
CACHE_DIR = Path(tempfile.gettempdir()) / 'cv_tepid_pf_section_v_matplotlib'
cache_tag = (sys.argv[sys.argv.index('--case')+1] if '--case' in sys.argv
             else Path(sys.argv[0]).stem)
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR / cache_tag))

import numpy as np
import matplotlib

matplotlib.use("Agg" if "--no-tex" in sys.argv or "--png-preview" in sys.argv else "pgf")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter


INPUT_NAMES = (
    "pf_d16",
    "pf_d32",
)
DATA_DIR = BASE / "data"
PDF_DIR = BASE / "pdf"
COLOR_CYCLE = ("#009E73", "#CC79A7", "#E69F00", "#0072B2")
MARKERS = {
    "fresh_start": "*",
    "adaptive_beta_continuation": "o",
    "adaptive_temperature_continuation": "o",
    "adaptive_rank_continuation": "^",
}
MARKER_SIZES = {"*": 65, "o": 29, "^": 36}
FONT = 9


def configure_style(use_tex: bool) -> None:
    plt.rcParams.update(
        {
            "text.usetex": use_tex,
            "text.latex.preamble": r"\usepackage{amssymb}" if use_tex else "",
            "pgf.texsystem": "pdflatex",
            "pgf.rcfonts": False,
            "pgf.preamble": r"\usepackage{amssymb}",
            "font.family": "serif",
            "font.serif": ["Computer Modern Roman", "CMU Serif", "DejaVu Serif"],
            "font.size": FONT,
            "axes.labelsize": FONT,
            "axes.linewidth": 0.75,
            "xtick.labelsize": FONT,
            "ytick.labelsize": FONT,
            "legend.fontsize": FONT,
            "figure.dpi": 180,
            "savefig.facecolor": "white",
        }
    )


def exact_thermal(levels: np.ndarray, beta: float, rank: int | None) -> dict[str, float]:
    """Exact Gibbs observables in the supplied finite computational sector."""
    retained = levels if rank is None else levels[:rank]
    weights = np.exp(-beta * (retained - levels[0]))
    partition = float(weights.sum())
    probabilities = weights / partition
    positive = probabilities > 0
    energy = float(probabilities @ retained)
    entropy = float(-np.sum(probabilities[positive] * np.log(probabilities[positive])))
    full_partition = float(np.exp(-beta * (levels - levels[0])).sum())
    return {
        "free_energy_Eh": float(levels[0] - math.log(partition) / beta),
        "energy_Eh": energy,
        "entropy_S_over_kB": entropy,
        "full_gibbs_fidelity": partition / full_partition,
    }


def _number(value: object, description: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{description} is not a number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{description} is not finite")
    return result


def _target_flag(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.lower() in {"true", "false"}:
        return value.lower() == "true"
    raise ValueError("met_target must be a Boolean")


def load_and_validate(slug: str) -> dict:
    path = DATA_DIR / f"{slug}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    return validate_payload(payload, description=str(path))


def validate_payload(payload: dict, *, description: str = "PF data") -> dict:
    # Return parsed plotting values without mutating the portable JSON record.
    payload = dict(payload)
    path = description
    for field in ("model", "case", "ranks", "beta_grid_Eh", "exact_eigenvalues_Eh", "selected_cells"):
        if field not in payload:
            raise ValueError(f"{path}: missing {field}")

    model = str(payload["model"]).lower().replace("_", "").replace("-", "").replace("+", "")
    if model != "paulifierzH2".lower():
        raise ValueError(f"{path}: expected the PF H2 model")
    parameters = payload["case"]
    cutoff = parameters.get("photon_cutoff_D")
    if (cutoff not in (16, 32) or parameters.get("electron_number") != 2
            or parameters.get("Sz") != 0 or parameters.get("includes_triplet") is not True
            or parameters.get("includes_both_combined_parities") is not True
            or parameters.get("sector_dimension") != 4*cutoff
            or parameters.get("basis") != "STO-3G"
            or parameters.get("distance_angstrom") != .74
            or parameters.get("coupling_lambda") != .25
            or parameters.get("omega_Eh") != 1.):
        raise ValueError(f"{path}: unexpected PF sector or case parameters")
    ranks = tuple(int(rank) for rank in payload["ranks"])
    expected_ranks = (3, 5, 7, 9)
    if ranks != expected_ranks:
        raise ValueError(f"{path}: rank list {ranks} does not match {expected_ranks}")

    betas = tuple(_number(beta, "beta_grid_Eh") for beta in payload["beta_grid_Eh"])
    if len(betas) != 6 or any(beta <= 0 for beta in betas) or tuple(sorted(betas)) != betas:
        raise ValueError(f"{path}: need six strictly increasing positive beta values")
    if len(set(betas)) != len(betas):
        raise ValueError(f"{path}: duplicate beta values")
    if not np.allclose(np.diff(np.log(betas)), np.log(betas[1]/betas[0]), atol=1e-12):
        raise ValueError(f"{path}: temperature grid is not geometric")
    levels = np.asarray(payload["exact_eigenvalues_Eh"], dtype=float)
    expected_dimension = 4*cutoff
    if levels.ndim != 1 or len(levels) != expected_dimension or not np.isfinite(levels).all():
        raise ValueError(f"{path}: invalid {expected_dimension}-level exact spectrum")
    if np.any(np.diff(levels) < -1e-10):
        raise ValueError(f"{path}: exact eigenvalues must be sorted")
    for beta, endpoint in ((betas[0], .05), (betas[-1], .90)):
        population = 1 / float(np.exp(-beta * (levels - levels[0])).sum())
        if not math.isclose(population, endpoint, rel_tol=0, abs_tol=1e-6):
            raise ValueError(f"{path}: exact ground-state endpoint is {population}, not {endpoint}")

    cells = payload["selected_cells"]
    if not isinstance(cells, list) or len(cells) != len(betas) * len(ranks):
        raise ValueError(f"{path}: expected {len(betas) * len(ranks)} selected cells")
    parsed = []
    seen: set[tuple[int, int]] = set()
    for number, raw in enumerate(cells, 1):
        rank = int(raw["rank"])
        beta = _number(raw["beta_Eh"], f"cell {number} beta_Eh")
        beta_index = min(range(len(betas)), key=lambda index: abs(betas[index] - beta))
        if not math.isclose(beta, betas[beta_index], rel_tol=0, abs_tol=1e-10):
            raise ValueError(f"{path}: cell {number} beta is not on the six-point grid")
        key = (beta_index, rank)
        if rank not in ranks or key in seen:
            raise ValueError(f"{path}: duplicate or unexpected cell {key}")
        seen.add(key)
        strategy = str(raw["strategy"])
        if strategy not in MARKERS:
            raise ValueError(f"{path}: cell {number} has unknown strategy {strategy}")
        point = {
            **raw,
            "beta_Eh": betas[beta_index],
            "rank": rank,
            "strategy": strategy,
            "met_target": _target_flag(raw["met_target"]),
        }
        for field in ("free_energy_Eh", "energy_Eh", "entropy_S_over_kB", "full_gibbs_fidelity"):
            point[field] = _number(raw[field], f"cell {number} {field}")
        if not -.000000001 <= point["full_gibbs_fidelity"] <= 1.000000001:
            raise ValueError(f"{path}: cell {number} has invalid fidelity")
        thermodynamic_free_energy = point["energy_Eh"] - point["entropy_S_over_kB"] / beta
        if not math.isclose(point["free_energy_Eh"], thermodynamic_free_energy,
                            rel_tol=0, abs_tol=2e-12):
            raise ValueError(f"{path}: cell {number} violates F=E-S/beta")
        exact_rank = exact_thermal(levels, beta, rank)["free_energy_Eh"]
        exact_full = exact_thermal(levels, beta, None)["free_energy_Eh"]
        target = max(0.01 * max(0.0, exact_rank - exact_full), 1e-10)
        gap = point["free_energy_Eh"] - exact_rank
        calculated_met = gap <= target
        if calculated_met != point["met_target"]:
            raise ValueError(f"{path}: cell {number} target flag disagrees with exact spectrum")
        for field, calculated in (("delta_F_opt_Eh", gap),
                                   ("delta_F_trunc_Eh", exact_rank-exact_full),
                                   ("rank_target_Eh", target)):
            if not math.isclose(_number(point[field], field), calculated, rel_tol=0, abs_tol=2e-12):
                raise ValueError(f"{path}: cell {number} inconsistent {field}")
        count = point["num_native_gates"]
        if not isinstance(count, int) or count < 0:
            raise ValueError(f"{path}: invalid selected native gate count")
        parsed.append(point)
    if seen != {(i, rank) for i in range(len(betas)) for rank in ranks}:
        raise ValueError(f"{path}: selected cells do not cover the full rank-temperature grid")
    payload["ranks"] = ranks
    payload["beta_grid_Eh"] = betas
    payload["exact_eigenvalues_Eh"] = levels
    payload["selected_cells"] = sorted(parsed, key=lambda point: (point["beta_Eh"], point["rank"]))
    return payload


def _check_panel_labels(fig: plt.Figure, axes: np.ndarray, labels: list[tuple[plt.Axes, object]]) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax, label in labels:
        box = label.get_window_extent(renderer)
        frame = ax.get_window_extent(renderer)
        if not (box.y0 > frame.y1 and fig.bbox.x0 <= box.x0 < box.x1 <= fig.bbox.x1
                and fig.bbox.y0 <= box.y0 < box.y1 <= fig.bbox.y1):
            raise AssertionError("A panel label is not above its subplot inside the PDF")
        if any(box.overlaps(other.get_window_extent(renderer)) for other in axes.flat if other is not ax):
            raise AssertionError("A panel label overlaps another subplot")


def plot_case(slug: str, payload: dict, *, png_preview: bool, free_energy_only: bool = False) -> Path:
    betas = payload["beta_grid_Eh"]
    ranks = payload["ranks"]
    levels = payload["exact_eigenvalues_Eh"]
    points = payload["selected_cells"]
    colors = dict(zip(ranks, COLOR_CYCLE))
    curve_betas = np.unique(np.r_[np.geomspace(betas[0], betas[-1], 601), betas])
    curves = {
        rank: [exact_thermal(levels, float(beta), rank) for beta in curve_betas]
        for rank in (None, *ranks)
    }
    specifications = (
        ("free_energy_Eh", r"Free energy $F/E_h$"),
        ("energy_Eh", r"Energy $\langle H\rangle/E_h$"),
        ("entropy_S_over_kB", r"Entropy $S/k_{\rm B}$"),
        ("full_gibbs_fidelity", r"Full-Gibbs fidelity $\mathcal F$"),
    )
    if free_energy_only:
        specifications = specifications[:1]
        fig, axes = plt.subplots(1, 1, figsize=(3.55, 2.65), squeeze=False)
        fig.subplots_adjust(left=.18, right=.97, bottom=.22, top=.91)
    else:
        fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.75), sharex=True)
        fig.subplots_adjust(left=.092, right=.989, bottom=.12, top=.95,
                            hspace=.16, wspace=.25)
    labels = []
    for index, (ax, (field, ylabel)) in enumerate(zip(axes.flat, specifications)):
        for rank in (None, *ranks):
            ax.plot(
                curve_betas,
                [row[field] for row in curves[rank]],
                color="black" if rank is None else colors[rank],
                linewidth=1.7 if rank is None else 1.25,
                linestyle="-" if rank is None else "--",
                label="Exact full rank" if rank is None else rf"$m={rank}$",
                zorder=2,
            )
        for point in points:
            marker = MARKERS[point["strategy"]]
            ax.scatter(
                point["beta_Eh"], point[field], marker=marker,
                s=MARKER_SIZES[marker], color=colors[point["rank"]],
                edgecolor="white", linewidth=.55, zorder=4,
            )
        ax.set_xscale("log")
        ax.set_xlim(betas[0] * .9, betas[-1] * 1.12)
        ticks = [.2, .5, 1., 2., 4.]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(which="major", direction="in", length=3, width=.7)
        ax.tick_params(which="minor", direction="in", length=1.8, width=.5)
        ax.grid(True, which="major", color=".8", alpha=.35, linewidth=.45)
        ax.margins(y=.12)
        ax.set_ylabel(ylabel, labelpad=2)
        labels.append((ax, ax.text(
            0, 1.025, f"({'abcd'[index]})", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=FONT, clip_on=False,
        )))
        if index == 3:
            ax.set_ylim(-.02, 1.08)
    axes[0, 0].legend(loc="lower right", ncol=1, fancybox=False,
                      framealpha=.97, handlelength=1.65,
                      labelspacing=.25, borderpad=.35, edgecolor=".6")
    fig.text(.54, .027, r"Inverse temperature $\beta E_h$", ha="center", fontsize=FONT)
    _check_panel_labels(fig, axes, labels)

    PDF_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "free_energy" if free_energy_only else "four_panel"
    pdf = PDF_DIR / f"{slug}_{suffix}.pdf"
    # Let LaTeX embed the PDF text directly. This avoids missing-glyph
    # artifacts in some Matplotlib PDF/TeX font-subsetting combinations.
    fig.savefig(pdf, backend='pgf' if plt.rcParams['text.usetex'] else 'pdf')
    if png_preview:
        fig.savefig(pdf.with_suffix('.png'), dpi=400)
    plt.close(fig)
    return pdf


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=INPUT_NAMES,
                        help="Plot just one PF cutoff (default: both).")
    parser.add_argument("--png-preview", action="store_true",
                        help="Also save high-resolution PNGs for visual inspection.")
    parser.add_argument("--no-tex", action="store_true",
                        help="Use Matplotlib mathtext if LaTeX is unavailable.")
    parser.add_argument("--free-energy-only", action="store_true",
                        help="Export panel (a) as a standalone free-energy PDF.")
    args = parser.parse_args()
    if args.case is None:
        # Isolate renderer/font-subsetting state between PDF files. Some
        # Matplotlib/TeX versions otherwise lose glyphs in later exports.
        for slug in INPUT_NAMES:
            command = [sys.executable, str(Path(__file__).resolve()), '--case', slug]
            if args.png_preview:
                command.append('--png-preview')
            if args.no_tex:
                command.append('--no-tex')
            if args.free_energy_only:
                command.append('--free-energy-only')
            subprocess.run(command, check=True, env={**os.environ,
                'MPLCONFIGDIR': str(CACHE_DIR / slug)})
        return
    configure_style(not args.no_tex)
    for slug in (args.case,):
        payload = load_and_validate(slug)
        path = plot_case(slug, payload, png_preview=args.png_preview,
                         free_energy_only=args.free_energy_only)
        met = sum(point["met_target"] for point in payload["selected_cells"])
        print(f"Saved {path} ({met}/{len(payload['selected_cells'])} cells met target)")


if __name__ == "__main__":
    main()


