#!/usr/bin/env python3
"""Reproduce two final-temperature PF accuracy panels at D=16 and D=32.

No optimization, cluster access or original solver checkpoints are needed.
The default output is pdf/pf_state_accuracy_cutoffs.pdf. The two logarithmic
axes match in each panel and across panels; all text uses the BKC bundle style.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
from plot_four_panels import configure_style, load_and_validate, COLOR_CYCLE, FONT
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.transforms import IdentityTransform
from matplotlib.ticker import NullFormatter, NullLocator

BASE = Path(__file__).resolve().parent
CASES = (
    ('pf_d16', 16, 'a'), ('pf_d32', 32, 'b'),
)
RANKS = (3, 5, 7, 9)
COLORS = dict(zip(RANKS, COLOR_CYCLE))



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



def load_case(slug: str, cutoff: int) -> tuple[list[dict], float]:
    payload = load_and_validate(slug)
    case = payload['case']
    if case['photon_cutoff_D'] != cutoff:
        raise ValueError(f'{slug}: filename and physical case disagree')
    final_beta = payload['beta_grid_Eh'][-1]
    final_cells = [p for p in payload['selected_cells'] if p['beta_Eh'] == final_beta]
    if len(final_cells) != 4 or not all(p['met_target'] for p in final_cells):
        raise ValueError(f'{slug}: unexpected final-temperature cell grid')
    accuracy = payload.get('state_accuracy', [])
    if len(accuracy) != sum(m+2 for m in RANKS):
        raise ValueError(f'{slug}: incomplete final-temperature accuracy data')
    for rank in RANKS:
        subset = [p for p in accuracy if p['rank'] == rank]
        expected = {*(f'state_{i}' for i in range(rank)), 'rho_G_m', 'rho_G'}
        if len(subset) != rank+2 or {p['point'] for p in subset} != expected:
            raise ValueError(f'{slug}: duplicate or missing accuracy point for m={rank}')
        for p in subset:
            if p['beta_Eh'] != final_beta or p['met_target'] is not True:
                raise ValueError(f'{slug}: accuracy temperature or target mismatch')
            state_point = p['point'].startswith('state_')
            if state_point and p['state_index'] != int(p['point'].removeprefix('state_')):
                raise ValueError(f'{slug}: inconsistent state index')
            if not state_point and p['state_index'] is not None:
                raise ValueError(f'{slug}: Gibbs point has a state index')
            kind = 'relative_mean_energy_error' if state_point else 'relative_free_energy_error'
            if p['relative_error_kind'] != kind:
                raise ValueError(f'{slug}: relative error kind is not explicit/correct')
            if (not math.isfinite(p['infidelity']) or not 0 <= p['infidelity'] <= 1+1e-12
                    or not math.isfinite(p['relative_error'])
                    or p['relative_error'] < 0):
                raise ValueError(f'{slug}: invalid accuracy value')
    return accuracy, final_beta


def plot(*, png_preview: bool, single_panel: int | None = None) -> Path:
    loaded = [load_case(slug, cutoff) for slug, cutoff, _ in CASES]
    all_values = [p[key] for records, _ in loaded for p in records
                  for key in ('infidelity', 'relative_error')]
    positive = [v for v in all_values if v > 0]
    floor_power = min(-10, 2*math.floor(math.log10(min(positive))/2))
    floor = 10.**floor_power
    upper = max(1.6, 1.15*max(all_values))
    ticks = [10.**n for n in range(floor_power, math.ceil(math.log10(upper))+1, 2)]
    panel_data = list(zip(CASES, loaded))
    if single_panel is not None:
        panel_data = [panel_data[single_panel]]
    fig, grid = plt.subplots(1, len(panel_data),
                            figsize=(3.55 if single_panel is not None else 7.1, 2.65),
                            sharex=True, squeeze=False)
    axes = grid[0]
    if single_panel is None:
        fig.subplots_adjust(left=.10, right=.90, bottom=.22, top=.91, wspace=.10)
    else:
        fig.subplots_adjust(left=.19, right=.81, bottom=.22, top=.91)
    twins, panel_labels, above_labels = [], [], []
    for panel, (ax, (config, (records, beta))) in enumerate(zip(axes.flat, panel_data)):
        slug, cutoff, letter = config
        right = ax.twinx()
        twins.append(right)
        for rank in RANKS:
            subset = [p for p in records if p['rank'] == rank]
            positions = [p['state_index'] if p['state_index'] is not None else
                         9.7 if p['point'] == 'rho_G_m' else 11.4 for p in subset]
            ax.scatter(positions, [max(p['infidelity'], floor) for p in subset],
                       marker='s', s=11, color=COLORS[rank], label=rf'$m={rank}$', zorder=3)
            right.scatter(positions, [max(p['relative_error'], floor) for p in subset],
                          marker='o', s=14, facecolors='none', edgecolors=COLORS[rank],
                          linewidth=.7, zorder=4)
        for axis in (ax, right):
            axis.set_yscale('log')
            axis.set_ylim(floor, upper)
            axis.set_yticks(ticks)
            axis.yaxis.set_minor_locator(NullLocator())
            axis.yaxis.set_minor_formatter(NullFormatter())
            axis.tick_params(which='major', direction='in', length=2.5, width=.6, pad=2)
            for spine in axis.spines.values():
                spine.set_linewidth(.6)
        ax.tick_params(axis='y', labelleft=single_panel is not None or panel%2 == 0)
        right.tick_params(axis='y', labelright=single_panel is not None or panel%2 == 1)
        right.grid(False)
        ax.grid(True, which='major', color='.75', alpha=.28, linewidth=.4)
        ax.set_xlim(-.5, 12.)
        ax.set_xticks([*range(9), 9.7, 11.4])
        ax.set_xticklabels([str(i) for i in range(9)]+[r'$\hat\rho_m$', r'$\hat\rho_G$'])
        ax.axvline((max(RANKS)-1+9.7)/2, color='.5', linestyle='--', linewidth=.6, zorder=1)
        panel_letter = 'b' if single_panel is not None else letter
        above_labels.append((ax, ax.text(0, 1.025, f'({panel_letter})', transform=ax.transAxes,
            ha='left', va='bottom', fontsize=FONT, clip_on=False)))
        panel_labels.append((ax, right, ax.text(.035, .965,
            rf'$D={cutoff}$',
            transform=ax.transAxes, ha='left', va='top', fontsize=FONT)))
        if panel == 0:
            # The upper central band is clear of PF data. The low-error
            # JCH legend position would obscure the accurate state-5 point.
            handles = []
            for rank in RANKS:
                square = Line2D([], [], linestyle='None', marker='s', markersize=math.sqrt(11),
                                color=COLORS[rank])
                circle = Line2D([], [], linestyle='None', marker='o', markersize=math.sqrt(14),
                                markerfacecolor='none', markeredgecolor=COLORS[rank], markeredgewidth=.7)
                handles.append((square, circle))
            labels = [rf'$m={rank}$' for rank in RANKS]
            order = (0, 2, 1, 3)  # Row-major reading: 3,5 then 7,9.
            ax.legend([handles[i] for i in order], [labels[i] for i in order],
                loc='upper center', bbox_to_anchor=(.56, 1.02), ncol=2,
                fancybox=False, framealpha=.97,
                handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, handlelength=1.15,
                handletextpad=.4, columnspacing=1.3, labelspacing=.3,
                borderaxespad=.6, borderpad=.35, edgecolor='.6')
        print(f'{slug}: final beta*Eh={beta:.8f}')
    accuracy_axis_labels(fig)
    fig.text(.5, .025, 'State index / Gibbs state', ha='center', fontsize=FONT)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax, label in above_labels:
        box = label.get_window_extent(renderer)
        frame = ax.get_window_extent(renderer)
        if not (box.y0 > frame.y1 and fig.bbox.x0 <= box.x0 < box.x1 <= fig.bbox.x1
                and fig.bbox.y0 <= box.y0 < box.y1 <= fig.bbox.y1):
            raise AssertionError('Panel letter is not above its subplot inside the PDF')
    for ax, right, label in panel_labels:
        box = label.get_window_extent(renderer)
        frame = ax.get_window_extent(renderer)
        if not (frame.x0 <= box.x0 < box.x1 <= frame.x1
                and frame.y0 <= box.y0 < box.y1 <= frame.y1):
            raise AssertionError('Parameter annotation is not inside its subplot')
        for axis in (ax, right):
            for collection in axis.collections:
                xy = collection.get_offset_transform().transform(collection.get_offsets())
                radius = (math.sqrt(float(max(collection.get_sizes())))/2+1)*fig.dpi/72
                if any(box.x0-radius <= x <= box.x1+radius
                       and box.y0-radius <= y <= box.y1+radius for x, y in xy):
                    raise AssertionError('Parameter annotation overlaps accuracy data')
    legend = axes[0].get_legend()
    box = legend.get_window_extent(renderer)
    frame = axes[0].get_window_extent(renderer)
    if not (frame.x0 <= box.x0 < box.x1 <= frame.x1
            and frame.y0 <= box.y0 < box.y1 <= frame.y1):
        raise AssertionError('Rank legend is not inside its accuracy panel')
    if any(box.overlaps(label.get_window_extent(renderer)) for _, _, label in panel_labels):
        raise AssertionError('Rank legend overlaps a cutoff label')
    for axis in (axes[0], twins[0]):
        for collection in axis.collections:
            xy = collection.get_offset_transform().transform(collection.get_offsets())
            radius = (math.sqrt(float(max(collection.get_sizes())))/2+1)*fig.dpi/72
            collisions = [(x, y) for x, y in xy if box.x0-radius <= x <= box.x1+radius
                          and box.y0-radius <= y <= box.y1+radius]
            if collisions:
                raise AssertionError(f'Rank legend overlaps accuracy data: {collisions}; box={box.bounds}')
    output = BASE/'pdf/pf_state_accuracy_cutoffs.pdf'
    if single_panel is not None:
        output = BASE/'pdf'/f"pf_state_accuracy_{slug.removeprefix('pf_')}.pdf"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, backend='pgf' if plt.rcParams['text.usetex'] else 'pdf')
    if png_preview:
        fig.savefig(output.with_suffix('.png'), dpi=400)
    plt.close(fig)
    print(f'Saved {output}; shared accuracy range {floor:g} to {upper:g}')
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-tex', action='store_true', help='Use mathtext instead of LaTeX.')
    parser.add_argument('--png-preview', action='store_true', help='Also save a PNG preview.')
    parser.add_argument('--single-panels', action='store_true',
                        help='Export each case with its own legend and a (b) label.')
    args = parser.parse_args()
    configure_style(not args.no_tex)
    if args.single_panels:
        for panel in range(len(CASES)):
            plot(png_preview=args.png_preview, single_panel=panel)
    else:
        plot(png_preview=args.png_preview)


if __name__ == '__main__':
    main()
