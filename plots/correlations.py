"""Real autocorrelations and complex errors (Figs. 11-14)."""

import hashlib
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, LogLocator
import numpy as np


BH = ("bh_lambda_m3_b4_m9", "bh_lambda_p3_b3_m9")
PF = ("pf_d32_b4_m9", "pf_d32_b5_m9")
COLORS = ("#0072B2", "#D55E00", "#009E73")
POINT = dict(marker="o", ms=4.2, mfc="none", mew=0.7, ls="none")
LEGEND = dict(
    loc="upper right",
    framealpha=1,
    fancybox=False,
    facecolor="white",
    edgecolor=".6",
    handlelength=1.9,
    labelspacing=0.25,
    borderpad=0.35,
    borderaxespad=0.5,
    columnspacing=1,
)
KEYS = ("optimization", "truncation", "total")
LINES = ("-", "--", ":")


def case(data, rows, name, obs):
    row = rows[name, obs]
    g, m, v = [data[f"{name}__{obs}__{k}"] / row["equal_time"] for k in ("G", "m", "V")]
    np.testing.assert_allclose(g[0], 1.0, atol=1e-12, rtol=0)
    errors = [np.abs(z) for z in (v - m, m - g, v - g)]
    for key, y in zip(KEYS, errors):
        np.testing.assert_allclose(
            [np.max(y) * 100, np.sqrt(np.mean(y * y)) * 100],
            [row[key + "_max_pct"], row[key + "_rms_pct"]],
            atol=1e-11,
            rtol=0,
        )
    return [g.real, m.real, v.real], errors


def panel(ax, tau, symbol, errors):
    ax.set_xlim(0, 20)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.grid(True, which="major", color=".8", alpha=0.35, lw=0.45)
    ax.tick_params(which="both", direction="in", length=3, width=0.7, pad=2)
    if errors:
        ax.set_yscale("log")
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=15))
        sub = "_s"
        num = rf"|\delta C{sub}^{{({symbol})}}(\tau)|"
    else:
        num = rf"\operatorname{{Re}}\,C^{{({symbol})}}(\tau)"
    ax.set_ylabel("$" + num + rf"/C_G^{{({symbol})}}(0)$", labelpad=2)
    if tau.size != 2001 or tau[-1] != 20.0:
        raise ValueError("Unexpected time grid")


def draw_series(ax, tau, values, color, errors, molecular=False):
    if errors:
        for k, (y, ls) in enumerate(zip(values, LINES)):
            ax.plot(
                tau,
                np.where(y > 0, y, np.nan),
                color=COLORS[k] if molecular else color,
                ls=ls,
                lw=1.25,
            )
    else:
        ax.plot(tau, values[0], lw=1.2, color=color)
        ax.plot(tau, values[1], lw=1.2, color=color, ls="--")
        ax.plot(tau, values[2], color=color, markevery=50 if molecular else 57, zorder=4, **POINT)


def styles(errors, molecular):
    if errors:
        symbol = "d" if molecular else "O"
        labels = [
            rf"$|\delta C^{{({symbol})}}_{{\mathrm{{{s}}}}}|$" for s in ("opt", "rank", "total")
        ]
        return [
            Line2D([], [], color=COLORS[k] if molecular else "black", lw=1.25, ls=ls, label=label)
            for k, (ls, label) in enumerate(zip(LINES, labels))
        ]
    labels = [r"$C_G$ (Gibbs, ED)", r"$C_m$ (exact $m=9$)", r"$C_V$ (TEPID, $m=9$)"]
    return [
        Line2D([], [], color="black", label=t, **style)
        for t, style in zip(labels, [dict(lw=1.2), dict(lw=1.2, ls="--"), POINT])
    ]


def export(fig, path):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        bbox = ax.get_legend().get_window_extent(renderer)
        if not ax.bbox.contains(*bbox.min) or not ax.bbox.contains(*bbox.max):
            raise ValueError(f"Legend leaves frame in {path}")
        for line in ax.lines:
            xy = ax.transData.transform(line.get_xydata())
            if np.nanmin(xy[:, 1]) < ax.bbox.ymin or np.nanmax(xy[:, 1]) > ax.bbox.ymax:
                raise ValueError(f"Clipped curve in {path}")
            if any(bbox.contains(*point) for point in xy):
                raise ValueError(f"Legend overlaps data in {path}")
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def render(folder, data, rows, errors):
    tau = data["tau"]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.05))
    fig.subplots_adjust(left=0.10, right=0.987, bottom=0.18, top=0.93, wspace=0.30)
    for i, (ax, obs, symbol) in enumerate(
        zip(axes, ("imbalance", "current"), (r"\mathrm{imb}", "j"))
    ):
        panel(ax, tau, symbol, errors)
        ax.text(
            0, 1.025, f"({'ab'[i]})", transform=ax.transAxes, ha="left", va="bottom", clip_on=False
        )
        for name, color in zip(BH, COLORS):
            draw_series(ax, tau, case(data, rows, name, obs)[errors], color, errors)
        if errors:
            ax.set_ylim(3.48e-6, 19.35)
        else:
            ax.set_ylim((-1.082, 1.839) if i == 0 else (-1.042, 1.823))
    handles = [
        Line2D([], [], color=c, lw=1.4, label=rf"$\Lambda_{{\mathrm{{BH}}}}={s}$")
        for s, c in zip(("-3", "+3"), COLORS)
    ]
    axes[0].legend(handles=handles, **LEGEND)
    axes[1].legend(handles=styles(errors, False), **LEGEND)
    fig.text(0.53, 0.025, r"$\tau=tJ/\hbar$", ha="center")
    export(
        fig,
        folder
        / (
            "bh_thermal_correlation_complex_error.pdf"
            if errors
            else "bh_thermal_correlation_real.pdf"
        ),
    )

    fig = plt.figure(figsize=(3.55, 3.4))
    ax = fig.add_axes([0.185, 0.18, 0.775, 0.75])
    panel(ax, tau, "d", errors)
    handles = []
    for name, color in zip(PF, COLORS):
        draw_series(ax, tau, case(data, rows, name, "dipole")[errors], color, errors, True)
        beta = rows[name, "dipole"]["beta"]
        label = rf"$\beta E_h={beta:.4f}$"
        if errors:
            break
        handles.append(Line2D([], [], color=color, lw=1.4, label=label))
    if errors:
        ax.set_ylim(6.53e-9, 8.95)
        ax.legend(handles=styles(True, True), title=label, title_fontsize=9, **LEGEND)
    else:
        ax.set_ylim(-0.9526, 2.2253)
        ax.legend(handles=handles + styles(False, True), ncol=1, **LEGEND)
    fig.text(0.5725, 0.035, r"$\tau=tE_h/\hbar$", ha="center")
    export(
        fig,
        folder
        / (
            "pf_dipole_correlation_errors_beta_2p3626.pdf"
            if errors
            else "pf_dipole_correlation_real.pdf"
        ),
    )


def draw(source, folder):
    plt.rcParams.update(
        {
            "text.usetex": True,
            "text.latex.preamble": r"\usepackage{amsmath,amssymb}",
            "font.family": "serif",
            "font.size": 9,
            "axes.linewidth": 0.7,
            "figure.dpi": 180,
        }
    )
    meta = json.loads((source / "correlation_audit.json").read_bytes())
    path = source / "correlations.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta["arrays_sha256"]:
        raise ValueError("Unexpected correlation archive")
    rows = {(r["cell"], r["observable"]): r for r in meta["records"]}
    with np.load(path, allow_pickle=False) as data:
        for errors in (False, True):
            render(folder, data, rows, errors)
