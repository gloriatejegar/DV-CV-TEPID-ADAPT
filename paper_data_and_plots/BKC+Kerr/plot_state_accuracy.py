#!/usr/bin/env python3
"""Reproduce the two-panel BKC+Kerr state-accuracy figure from local JSON.

The adjacent ``data/bkc_kerr_um05.json`` and ``data/bkc_kerr_um10.json``
files contain the final-temperature ``state_accuracy`` rows as well as the
selected-cell records. No original result files or optimization code are
needed. The output is ``pdf/bkc_kerr_state_accuracy_um05_um10.pdf``.

Requirements: Python and Matplotlib; an installation of LaTeX with amssymb
is needed for the default article typography. Use --no-tex otherwise.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
DATA_DIR = BASE / "data"
OUTPUT = BASE / "pdf" / "bkc_kerr_state_accuracy_um05_um10.pdf"
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(ROOT / "tmp" / "mplconfig"
        if (ROOT / "tmp" / "mplconfig").is_dir() else BASE / ".mplconfig"),
)

try:
    import matplotlib
except ModuleNotFoundError:
    dependencies = ROOT / "tmp" / "plotdeps"
    if not dependencies.is_dir():
        raise
    sys.path.insert(0, str(dependencies))
    import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.transforms import IdentityTransform


CASES = (("bkc_kerr_um05", -0.5, "a"), ("bkc_kerr_um10", -1.0, "b"))
RANKS = (3, 5, 7)
COLORS = {3: "#009E73", 5: "#CC79A7", 7: "#E69F00"}
FONT = 9



class _AccuracyAxisLabel(Text):
    """Draw an axis-label symbol with the legend's exact marker geometry."""

    def __init__(self, fig, x, prefix, marker):
        size = math.sqrt(11 if marker == 's' else 14)
        gap = (r'\hspace{' + f'{size + 3:.8f}' + 'pt}'
               if plt.rcParams['text.usetex'] else '   ')
        super().__init__(x=x, y=.59, text=prefix + gap + ')',
                         rotation=90, ha='center', va='center', fontsize=FONT,
                         transform=fig.transFigure)
        self._prefix = prefix
        self._symbol = Line2D([], [], linestyle='None', marker=marker,
                              markersize=size, color='black',
                              markerfacecolor='black' if marker == 's' else 'none',
                              markeredgewidth=1 if marker == 's' else .7,
                              transform=IdentityTransform(), clip_on=False)
        self._symbol.set_figure(fig)
        self.set_gid('accuracy-axis-label-' + marker)

    def draw(self, renderer):
        super().draw(renderer)
        # Measure with the current renderer so PDF, PGF and PNG use the same
        # point-sized marker, including when savefig changes the output DPI.
        widths = []
        for content in (self._prefix, ')'):
            measure = Text(text=content, fontsize=self.get_fontsize(),
                           fontproperties=self.get_fontproperties(),
                           usetex=self.get_usetex())
            measure.set_figure(self.figure)
            widths.append(measure.get_window_extent(renderer).width)
        box = self.get_window_extent(renderer)
        gap = box.height - sum(widths)
        center = (box.x0 + box.width/2, box.y0 + widths[0] + gap/2)
        self._symbol.set_data([center[0]], [center[1]])
        self._symbol.draw(renderer)


def accuracy_axis_labels(fig):
    """Match both y-axis label symbols to the paired rank-legend symbols."""
    fig.add_artist(_AccuracyAxisLabel(fig, .028, r'Infidelity $1-\mathcal F$ (', 's'))
    fig.add_artist(_AccuracyAxisLabel(fig, .978, 'Relative (free-)energy error (', 'o'))



def configure_style(use_tex: bool) -> None:
    plt.rcParams.update(
        {
            "text.usetex": use_tex,
            "text.latex.preamble": r"\usepackage{amssymb}" if use_tex else "",
            "font.family": "serif",
            "font.serif": ["Computer Modern Roman", "CMU Serif", "DejaVu Serif"],
            "font.size": FONT,
            "axes.labelsize": FONT,
            "xtick.labelsize": FONT,
            "ytick.labelsize": FONT,
            "legend.fontsize": FONT,
            "axes.linewidth": 0.75,
            "savefig.facecolor": "white",
        }
    )


def load_case(slug: str, interaction: float) -> tuple[list[dict], float]:
    path = DATA_DIR / f"{slug}.json"
    case = json.loads(path.read_text(encoding="utf-8"))
    parameters = case.get("case", {})
    if (
        case.get("model") != "bkc_kerr"
        or float(parameters.get("interaction_U_over_J", math.nan)) != interaction
        or int(parameters.get("local_cutoff_D", -1)) != 6
        or parameters.get("parity_sector") != "even"
        or tuple(case.get("ranks", ())) != RANKS
        or len(case.get("beta_grid_J", ())) != 6
    ):
        raise ValueError(f"{path}: unexpected case or scan configuration")

    final_beta = float(case["beta_grid_J"][-1])
    final_cells = [
        cell for cell in case.get("selected_cells", ())
        if math.isclose(float(cell["beta_J"]), final_beta, rel_tol=0, abs_tol=1e-10)
    ]
    if (
        len(final_cells) != len(RANKS)
        or {int(cell["rank"]) for cell in final_cells} != set(RANKS)
        or not all(cell["met_target"] is True for cell in final_cells)
    ):
        raise ValueError(f"{path}: incomplete or nonconverged final temperature")

    raw_rows = case.get("state_accuracy")
    if not isinstance(raw_rows, list) or len(raw_rows) != sum(RANKS) + 2 * len(RANKS):
        raise ValueError(f"{path}: incomplete state_accuracy array")
    rows: list[dict] = []
    for rank in RANKS:
        subset = [row for row in raw_rows if int(row["rank"]) == rank]
        expected = {*(f"state_{index}" for index in range(rank)), "rho_G_m", "rho_G"}
        if len(subset) != rank + 2 or {row["point"] for row in subset} != expected:
            raise ValueError(f"{path}: malformed rank-{rank} state_accuracy rows")
        for row in subset:
            point = str(row["point"])
            if point.startswith("state_"):
                index = int(point.removeprefix("state_"))
                if int(row["state_index"]) != index:
                    raise ValueError(f"{path}: state index disagrees with point name")
            else:
                index = None
            infidelity = float(row["infidelity"])
            relative_error = float(row["relative_energy_error"])
            if not all(math.isfinite(value) and value > 0
                       for value in (infidelity, relative_error)):
                raise ValueError(f"{path}: nonpositive or nonfinite accuracy value")
            rows.append(
                {
                    "rank": rank,
                    "point": point,
                    "state_index": index,
                    "infidelity": infidelity,
                    "relative_energy_error": relative_error,
                }
            )
    return rows, final_beta


def plot(*, single_panel: int | None = None) -> Path:
    indexed_cases = list(enumerate(CASES))
    if single_panel is not None:
        indexed_cases = [indexed_cases[single_panel]]
    fig, grid = plt.subplots(1, len(indexed_cases),
                             figsize=(3.55 if single_panel is not None else 7.1, 2.65),
                             sharex=True, squeeze=False)
    axes = grid[0]
    # Reserve the same physical strip above each panel as the four-panel
    # thermodynamics figures, so the panel letters never cover the data.
    if single_panel is None:
        fig.subplots_adjust(left=0.10, right=0.90, bottom=0.22, top=0.91, wspace=0.08)
    else:
        fig.subplots_adjust(left=0.19, right=0.81, bottom=0.22, top=0.91)
    ticks = [10.0 ** exponent for exponent in range(-10, 1, 2)]
    twin_axes = []
    case_betas = {}
    panel_labels = []

    for ax, (panel_number, (slug, interaction, label)) in zip(axes, indexed_cases):
        rows, beta = load_case(slug, interaction)
        case_betas[slug] = beta
        right = ax.twinx()
        twin_axes.append(right)
        for rank in RANKS:
            subset = [row for row in rows if row["rank"] == rank]
            x = [
                row["state_index"] if row["state_index"] is not None
                else 7.7 if row["point"] == "rho_G_m" else 9.4
                for row in subset
            ]
            ax.scatter(
                x, [row["infidelity"] for row in subset], marker="s", s=11,
                color=COLORS[rank], label=rf"$m={rank}$", zorder=3,
            )
            right.scatter(
                x, [row["relative_energy_error"] for row in subset],
                marker="o", s=14, facecolors="none", edgecolors=COLORS[rank],
                linewidth=0.7, zorder=4,
            )
        for axis in (ax, right):
            axis.set_yscale("log")
            axis.set_ylim(1e-10, 1.6)
            axis.set_yticks(ticks)
            axis.tick_params(which="major", direction="in", length=2.5, width=0.6, pad=2)
            axis.tick_params(which="minor", direction="in", length=1.3, width=0.4)
            for spine in axis.spines.values():
                spine.set_linewidth(0.6)
        ax.tick_params(axis="y", labelleft=single_panel is not None or panel_number == 0)
        right.tick_params(axis="y", labelright=single_panel is not None or panel_number == 1)
        right.grid(False)
        ax.grid(True, which="major", color=".75", alpha=0.28, linewidth=0.4)
        ax.set_xlim(-0.5, 10.0)
        ax.set_xticks([*range(7), 7.7, 9.4])
        ax.set_xticklabels([str(index) for index in range(7)]
                           + [r"$\hat\rho_m$", r"$\hat\rho_G$"])
        ax.axvline((max(RANKS)-1+7.7)/2, color=".5", linestyle="--", linewidth=0.6, zorder=1)
        panel_letter = "b" if single_panel is not None else label
        panel_labels.append((ax, ax.text(
            0, 1.025, f"({panel_letter})", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=FONT, clip_on=False,
        )))
        ax.text(0.035, 0.965, rf"$U/J={interaction:g}$",
                transform=ax.transAxes, ha="left", va="top", fontsize=FONT)
        if single_panel is not None or panel_number == 0:
            handles = []
            for rank in RANKS:
                square = Line2D([], [], linestyle="None", marker="s", markersize=math.sqrt(11),
                                color=COLORS[rank])
                circle = Line2D([], [], linestyle="None", marker="o", markersize=math.sqrt(14),
                                markerfacecolor="none", markeredgecolor=COLORS[rank], markeredgewidth=0.7)
                handles.append((square, circle))
            labels = [rf"$m={rank}$" for rank in RANKS]
            ax.legend(
                handles, labels, loc="lower center", ncol=2,
                handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, handlelength=1.15,
                fancybox=False, framealpha=0.97, handletextpad=0.4,
                columnspacing=1.3, labelspacing=0.3, borderaxespad=0.6,
                borderpad=0.35, edgecolor=".6",
            )

    accuracy_axis_labels(fig)
    fig.text(0.5, 0.025, "State index / Gibbs state", ha="center", fontsize=FONT)

    # The legend sits in the low-error band, clear of both data series.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax, label in panel_labels:
        box = label.get_window_extent(renderer)
        frame = ax.get_window_extent(renderer)
        if not (box.y0 > frame.y1 and
                fig.bbox.x0 <= box.x0 < box.x1 <= fig.bbox.x1 and
                fig.bbox.y0 <= box.y0 < box.y1 <= fig.bbox.y1):
            raise AssertionError("A panel letter is not above its subplot inside the PDF")
        if any(box.overlaps(other.get_window_extent(renderer))
               for other in axes if other is not ax):
            raise AssertionError("A panel letter overlaps another subplot")
    legend = axes[0].get_legend()
    if legend is None:
        raise AssertionError("Rank legend missing")
    box = legend.get_window_extent(renderer)
    for axis in (axes[0], twin_axes[0]):
        for collection in axis.collections:
            xy = collection.get_offset_transform().transform(collection.get_offsets())
            radius = (math.sqrt(float(max(collection.get_sizes()))) / 2 + 1) * fig.dpi / 72
            if any(box.x0-radius <= x <= box.x1+radius
                   and box.y0-radius <= y <= box.y1+radius for x, y in xy):
                raise AssertionError("Legend overlaps data")

    output = OUTPUT
    if single_panel is not None:
        output = OUTPUT.parent / f"bkc_kerr_state_accuracy_{slug.removeprefix('bkc_kerr_')}.pdf"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output,
        metadata={"Title": "BKC+Kerr final-temperature state accuracy",
                  "Subject": "Even-parity BKC+Kerr, U/J=-0.5 and -1.0"},
    )
    plt.close(fig)
    print(f"Saved {output}")
    for slug, beta in case_betas.items():
        print(f"{slug}: highest beta J={beta:.8f}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-tex", action="store_true",
                        help="Use Matplotlib mathtext if LaTeX is unavailable.")
    parser.add_argument("--single-panels", action="store_true",
                        help="Export each case with its own legend and a (b) label.")
    args = parser.parse_args()
    configure_style(not args.no_tex)
    if args.single_panels:
        for panel in range(len(CASES)):
            plot(single_panel=panel)
    else:
        plot()


if __name__ == "__main__":
    main()
