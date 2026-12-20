"""Regularized parity OTOCs (Fig. 15)."""

import matplotlib

matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def draw(source, dest):
    series = np.genfromtxt(source / "otoc/bkc_kerr_parity_otoc.csv", delimiter=",", names=True)
    use_tex = True
    colors = {-1.0: "#0072B2", -0.5: "#D55E00"}
    plt.rcParams.update(
        {
            "text.usetex": use_tex,
            "font.family": "serif",
            "font.serif": ["Computer Modern Roman"] if use_tex else ["DejaVu Serif"],
            "mathtext.fontset": "cm",
            "font.size": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.linewidth": 1.0,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    width, height = 254.910991, 219.6
    fig, ax = plt.subplots(figsize=(width / 72, height / 72))
    fig.subplots_adjust(
        left=51.12 / width,
        right=1 - 6.6456 / width,
        bottom=39.528 / height,
        top=1 - 15.372 / height,
    )

    case_handles = []
    times = series["tau"]
    for interaction, tag in [(-1.0, "Um1"), (-0.5, "Um0p5")]:
        exact = series[tag + "_exact_even_gibbs_real"]
        tepid = series[tag + "_tepid_rank5_real"]
        scale = exact[0]
        marker_indices = np.unique(np.linspace(0, len(times) - 1, 36, dtype=int))
        color = colors[interaction]
        ax.plot(times, exact.real / scale, color=color, lw=1.2)
        ax.plot(
            times[marker_indices],
            tepid.real[marker_indices] / scale,
            color=color,
            ls="None",
            marker="o",
            markersize=4.0,
            markerfacecolor="none",
            markeredgewidth=0.9,
        )
        label = rf"$U/J={interaction:g}$"
        case_handles.append(Line2D([], [], color=color, lw=1.2, label=label))

    ax.set_xlabel(r"$\tau=tJ/\hbar$", labelpad=17)
    ax.set_ylabel(r"$\mathrm{Re}\,F_{\beta}(\tau)/F_{\beta,G,+}(0)$", labelpad=9)
    ax.set_xlim(0, 20)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.grid(True, color="0.8", alpha=0.35, linewidth=0.45)
    legend_options = dict(
        frameon=True,
        fancybox=False,
        facecolor="white",
        edgecolor="0.6",
        framealpha=1,
        handlelength=1.6,
        labelspacing=0.25,
        borderpad=0.3,
        borderaxespad=0.5,
        handletextpad=0.5,
    )
    left = ax.legend(handles=case_handles, loc="upper left", **legend_options)
    ax.add_artist(left)
    right = ax.legend(
        handles=[
            Line2D([], [], color="black", lw=1.2, label="Gibbs (even, ED)"),
            Line2D(
                [],
                [],
                color="black",
                ls="None",
                marker="o",
                markersize=4.0,
                markerfacecolor="none",
                markeredgewidth=0.9,
                label=r"TEPID, $m=5$",
            ),
        ],
        loc="upper right",
        **legend_options,
    )
    for legend in [left, right]:
        legend.get_frame().set_linewidth(1.0)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [legend.get_window_extent(renderer) for legend in [left, right]]
    if boxes[0].x1 + 2 >= boxes[1].x0:
        raise ValueError("The two boxed legends overlap")
    # Reserve an empty upper band for both legends, above the data.
    fraction = (max(box.height for box in boxes) + 10) / ax.bbox.height
    _, hi = ax.get_ylim()
    ax.set_ylim(0.4, hi / (1 - fraction))
    fig.savefig(dest / "bkc_kerr_otoc_comparison.pdf", dpi=300, facecolor="white")
    plt.close(fig)
