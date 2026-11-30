"""Reproducible, title-free JCH thermodynamics plots and LaTeX tables."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def write_plots(study, output: Path, rows, energies):
    from jaynes_cummings_hubbard import thermal_values
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
    energies = np.asarray(energies, dtype=float)
    unit = getattr(study, "energy_unit", "g")
    prefix = getattr(study, "plot_prefix", "jch")

    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["cmr10"],
        "mathtext.fontset": "cm", "font.size": 12,
        "axes.formatter.use_mathtext": True,
    })
    colors = ("#009e73", "#cc79a7", "#e69f00", "#0072b2")
    markers = {
        "fresh_start": "*", "adaptive_temperature_continuation": "o",
        "adaptive_rank_continuation": "^",
    }
    symbols = {
        "fresh_start": r"\star", "adaptive_temperature_continuation": r"\bullet",
        "adaptive_rank_continuation": r"\blacktriangle",
    }
    betas = np.geomspace(study.betas()[0], study.betas()[-1], 401)
    curves = []
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    axes = axes.ravel()
    full = [thermal_values(energies, beta) for beta in betas]
    for bi, beta in enumerate(betas):
        f, e, s, _ = full[bi]
        curves.append({"beta_"+unit:beta, "m":len(energies), "F_over_"+unit:f,
                       "energy_over_"+unit:e, "entropy_over_kB":s, "fidelity_full":1.0})
    for ax, values in zip(axes, (
        [x[0] for x in full], [x[1] for x in full], [x[2] for x in full],
        np.ones(len(betas)),
    )):
        ax.plot(betas, values, color="black", linewidth=2)
    handles = [Line2D([], [], color="black", linewidth=2, label="Exact full rank")]
    for m, color in zip(study.ranks, colors):
        rank = [thermal_values(energies[:m], beta) for beta in betas]
        fidelity = [float(np.exp(-beta * (energies[:m] - energies[0])).sum()
                          / np.exp(-beta * (energies - energies[0])).sum())
                    for beta in betas]
        for bi, beta in enumerate(betas):
            f, e, s, _ = rank[bi]
            curves.append({"beta_"+unit:beta, "m":m, "F_over_"+unit:f,
                           "energy_over_"+unit:e, "entropy_over_kB":s, "fidelity_full":fidelity[bi]})
        for ax, values in zip(axes, (
            [x[0] for x in rank], [x[1] for x in rank], [x[2] for x in rank], fidelity,
        )):
            ax.plot(betas, values, color=color, linestyle="--", linewidth=2)
        handles.append(Line2D([], [], color=color, linestyle="--",
                              label=rf"Exact rank $m={m}$"))
        selected = [row for row in rows if row["m"] == m]
        for row in selected:
            vals = (row["free_energy"], row["energy"], row["entropy"],
                    row["diagnostics"]["full_gibbs_fidelity"])
            for ax, value in zip(axes, vals):
                ax.scatter(row["beta"], value, color=color,
                           marker=markers[row["strategy"]],
                           s=130 if row["strategy"] == "fresh_start" else 65,
                           edgecolors="white", linewidths=0.5, zorder=5)
                if not row["diagnostics"]["met_rank_target"]:
                    ax.annotate(r"$\dagger$", (row["beta"], value),
                                xytext=(5, 4), textcoords="offset points", color=color)
    handles.extend([
        Line2D([], [], linestyle="none", color="#555555", marker=marker,
               markersize=12 if marker == "*" else 8, label=label)
        for marker, label in (
            ("*", "TEPID: fresh"), ("o", "TEPID: temperature continuation"),
            ("^", "TEPID: rank continuation"),
        )
    ])
    labels = ((r"Free energy $F/E_h$", r"Energy $\langle H\rangle/E_h$") if unit == "Eh" else
              (r"Free energy $F/g$", r"Energy $\langle H-\omega_cQ\rangle/g$")) + (
              r"Entropy $S/k_B$", r"Gibbs-state fidelity $\mathcal{F}$")
    for panel, ax, label in zip("abcd", axes, labels):
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator(study.betas()))
        ax.xaxis.set_major_formatter(FixedFormatter(["$"+f"{b:.2g}"+"$" for b in study.betas()]))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_ylabel(label)
        ax.grid(alpha=0.2)
        ax.text(0.04 if panel == "d" else 0.96, 0.94, "(" + panel + ")",
                transform=ax.transAxes, va="top", ha="left" if panel == "d" else "right")
    for ax in axes[2:]:
        ax.set_xlabel(r"Inverse temperature $\beta E_h$" if unit == "Eh" else r"Inverse temperature $\beta g$")
    axes[3].set_ylim(0, 1.03)
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    fig.savefig(output / (prefix+"_four_panel.png"), dpi=220)
    fig.savefig(output / (prefix+"_four_panel.pdf"))
    plt.close(fig)
    with (output / "exact_curves.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(curves[0]))
        writer.writeheader()
        writer.writerows(curves)
    lines = [
        r"\begin{tabular}{|c|c|c|c|c|c|}", r"\hline",
        (r"$\beta E_h$ & $m$ & $\Delta F_{\rm opt}/E_h$ & $\Delta F_{\rm trunc}/E_h$ & $N_g$ & Strategy \\" if unit == "Eh" else
         r"$\beta g$ & $m$ & $\Delta F_{\rm opt}/g$ & $\Delta F_{\rm trunc}/g$ & $N_g$ & Strategy \\"),
        r"\hline",
    ]
    for row in rows:
        symbol = symbols[row["strategy"]] + (
            r"^\dagger" if not row["diagnostics"]["met_rank_target"] else "")
        lines.append(
            f'{row["beta"]:.4f} & {row["m"]} & {row["circuit_optimization_gap"]:.2g} & '
            f'{row["rank_truncation_gap"]:.2g} & {row["num_adapt_gates"]} & '
            + "$" + symbol + "$" + r" \\ \hline"
        )
    lines.append(r"\end{tabular}")
    (output / "table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if rows and all("state_fidelities" in row["diagnostics"] for row in rows):
        final_beta = max(row["beta"] for row in rows)
        selected = [row for row in rows if row["beta"] == final_beta]
        write_state_accuracy(output, selected, dict(zip(study.ranks, colors)), prefix=prefix, unit=unit)


def write_state_accuracy(output, rows, colors, *, prefix="jch", unit="g"):
    from matplotlib.ticker import LogLocator, NullLocator

    maximum_rank = max(row["m"] for row in rows)
    endpoints = [maximum_rank+1, maximum_rank+2]
    fig, left = plt.subplots(figsize=(10, 5))
    right = left.twinx()
    records, all_values = [], []
    for row in rows:
        m = row["m"]
        diagnostics = row["diagnostics"]
        eigenvalues = np.asarray(diagnostics["exact_eigenvalues"][:m])
        state_errors = np.abs(np.asarray(diagnostics["branch_energies"])-eigenvalues)
        state_errors /= np.maximum(np.abs(eigenvalues), 1e-12)
        infidelities = 1-np.asarray(diagnostics["state_fidelities"])
        rank_error = abs(row["circuit_optimization_gap"])/max(
            abs(row["exact_rank_m_free_energy"]), 1e-12)
        full_error = abs(row["free_energy"]-row["exact_free_energy"])/max(
            abs(row["exact_free_energy"]), 1e-12)
        points = list(range(m)) + endpoints
        infidelities = np.r_[infidelities, 1-diagnostics["rank_gibbs_fidelity"],
                            1-diagnostics["full_gibbs_fidelity"]]
        errors = np.r_[state_errors, rank_error, full_error]
        left.scatter(points, np.maximum(infidelities, 1e-16), color=colors[m],
                     marker="s", s=65)
        right.scatter(points, np.maximum(errors, 1e-16), edgecolors=colors[m],
                      facecolors="none", marker="o", s=65, linewidths=1.5)
        all_values.extend(np.r_[infidelities, errors].tolist())
        for point, infidelity, error in zip(points, infidelities, errors):
            records.append(dict({"beta_"+unit: row["beta"]}, m=m,
                point=(str(point) if point < maximum_rank else
                       "rho_G_m" if point == endpoints[0] else "rho_G"),
                infidelity=float(infidelity), relative_error=float(error),
                met_target=diagnostics["met_rank_target"]))
    positive = np.maximum(np.asarray(all_values), 1e-16)
    lower = 10.0**np.floor(np.log10(positive.min()))
    upper = 1.15*max(1.0, 10.0**np.ceil(np.log10(positive.max())))
    for ax in (left, right):
        ax.set_yscale("log")
        ax.set_ylim(lower, upper)
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=9))
        ax.yaxis.set_minor_locator(NullLocator())
    left.set_xticks(list(range(maximum_rank))+endpoints)
    left.set_xticklabels([str(i) for i in range(maximum_rank)]
                         + [r"$\rho_G^{(m)}$", r"$\rho_G$"])
    left.set_xlabel("State index / Gibbs state")
    left.set_ylabel(r"Infidelity $1-\mathcal{F}\ (\blacksquare)$")
    right.set_ylabel(r"Relative energy/free-energy error $(\circ)$")
    left.grid(alpha=0.2)
    fig.legend(handles=[Line2D([], [], marker="s", linestyle="none", color=colors[row["m"]],
                               label=rf"$m={row['m']}$") for row in rows],
               loc="upper center", ncol=len(rows), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(output/(prefix+"_state_accuracy.png"), dpi=220)
    fig.savefig(output/(prefix+"_state_accuracy.pdf"))
    plt.close(fig)
    with (output/"state_accuracy.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
