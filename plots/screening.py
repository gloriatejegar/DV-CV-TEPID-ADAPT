"""Matched BH gate-selection trajectories (Fig. 2)."""

import csv
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, MaxNLocator


def draw(source, folder):
    with (source / "screening.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    (target,) = {float(row["rank_target"]) for row in rows}
    ends = []
    plt.rcParams.update(
        {
            "text.usetex": True,
            "font.family": "serif",
            "font.size": 9,
            "axes.labelsize": 10,
            "legend.fontsize": 8.3,
        }
    )
    fig, ax = plt.subplots(figsize=(3.55, 3.15))
    fig.subplots_adjust(left=0.18, right=0.955, bottom=0.17, top=0.94)
    for policy, color, style, label in [
        ("top_k_only", "#0072B2", "-", "Five-gate screening"),
        ("gradient_only", "#D55E00", "--", "Direct gradient"),
    ]:
        values = [r for r in rows if r["policy"] == policy]
        x = [int(r["gates"]) for r in values]
        y = [float(r["delta_F_opt"]) for r in values]
        ends.append((x[-1], y[-1]))
        assert all(v > 0 for v in y)
        ax.plot(x, y, color=color, ls=style, lw=1.5, label=label)
        ax.plot(x[-1], y[-1], "o", ms=4, mec="white", mew=0.5, color=color, clip_on=False)
    ax.axhline(target, color="k", ls=":", lw=1.2, label="Rank target")
    ns, ng = ends[0][0], ends[1][0]
    es, eg = ends[0][1], ends[1][1]
    ax.annotate(
        f"{ns} gates",
        xy=(ns, es),
        xytext=(ns + 8, es * 1.8),
        fontsize=8,
        color="#0072B2",
        arrowprops=dict(arrowstyle="-", lw=0.7, color="#0072B2"),
    )
    if eg <= target:
        ax.annotate(
            f"{ng} gates",
            xy=(ng, eg),
            xytext=(ng - 18, eg * 0.55),
            fontsize=8,
            color="#D55E00",
            arrowprops=dict(arrowstyle="-", lw=0.7, color="#D55E00"),
        )
    else:
        ax.annotate(
            "Target not reached",
            xy=(ng, eg),
            xytext=(ng - 3, eg * 2.15),
            ha="right",
            fontsize=8,
            color="#D55E00",
            arrowprops=dict(arrowstyle="-", lw=0.7, color="#D55E00"),
        )
    ax.set(
        yscale="log",
        xlim=(0, max(ns, ng) + 4),
        ylim=(min(es, target) * 0.38, 30),
        xlabel=r"Number of gates $N_g$",
        ylabel=r"$\Delta F_{\rm opt}/J$",
    )
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.yaxis.set_major_locator(LogLocator(numticks=6))
    ax.tick_params(which="both", direction="in")
    ax.grid(alpha=0.19)
    ax.legend(loc="upper right", framealpha=1, fancybox=False, borderpad=0.38)
    fig.savefig(folder / "bh_screening_convergence_failure.pdf")
    plt.close(fig)
