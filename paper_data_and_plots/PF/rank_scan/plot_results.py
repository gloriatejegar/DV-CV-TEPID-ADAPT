"""Plot finalized PF tournament records with rank references and gate counts."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "tmp/pf_plot_cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter


def thermodynamics(e, beta, rank):
    weights = np.exp(-np.outer(beta, e-e[0]))
    z = weights.sum(axis=1)
    zm = weights[:, :rank].sum(axis=1)
    p = weights[:, :rank]/zm[:, None]
    energy = p @ e[:rank]
    free = e[0]-np.log(zm)/beta
    return np.array([free, energy, beta*(energy-free), zm/z])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--output", type=Path, default=ROOT / "output/pdf/pf_rank_scan_floor_20261113")
    p.add_argument("--plot-ranks", type=int, nargs="+",
                   default=[3, 5, 7, 10, 20, 40, 60, 80, 100],
                   help="Ranks shown in the thermal figure. Gate tables retain all ranks.")
    args = p.parse_args()
    data = json.loads(args.input.read_text())
    rows = data["winners"]
    identity = data["identity"]
    ranks, betas = identity["ranks"], identity["betas"]
    plot_ranks = args.plot_ranks
    if len(set(plot_ranks)) != len(plot_ranks) or not set(plot_ranks).issubset(ranks):
        p.error("Plot ranks must be distinct ranks present in the input.")
    plot_rows = [row for row in rows if row["m"] in plot_ranks]
    e = np.asarray(data["eigenvalues"])
    assert len(e) == 128 and identity["photon_cutoff"] == 32
    assert identity["eta_rank"] == .1
    floor = identity.get("absolute_free_energy_floor_Eh", 1e-10)
    assert len({(r["m"], r["beta"]) for r in rows}) == len(rows)
    for r in rows:
        assert len(set(r["c_indices"])) == r["m"]
        assert r["diagnostics"]["gram_error"] < 1e-9
        assert abs(r["entropy"]-r["beta"]*(r["energy"]-r["free_energy"])) < 1e-8
        target = thermodynamics(e, np.array([r["beta"]]), r["m"])[0, 0]
        assert abs(r["free_energy"]-target-r["circuit_optimization_gap"]) < 1e-9
        assert r["num_adapt_gates"] == sum(r["diagnostics"]["native_resource_counts"].values())
        threshold = max(floor, identity["eta_rank"]*max(0, r["rank_truncation_gap"]))
        assert abs(r["rank_error_stop_threshold"]-threshold) < 1e-10
        assert r["diagnostics"]["met_rank_target"] == (r["circuit_optimization_gap"] <= threshold)
        assert 0 <= r["diagnostics"]["full_gibbs_fidelity"] <= 1+1e-8
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "plotted_results.json").write_text(args.input.read_text())
    plt.rcParams.update({"text.usetex": True, "font.family": "serif",
                         "font.size": 12, "axes.labelsize": 14, "legend.fontsize": 10})
    colors = {3: "#009E73", 5: "#CC79A7", 7: "#E69F00"}
    colors.update(dict(zip(range(10, 101, 10), plt.cm.viridis(np.linspace(.12, .85, 10)))))
    markers = {"fresh_start": "*", "adaptive_temperature_continuation": "o",
               "adaptive_rank_continuation": "^"}
    grid = np.geomspace(betas[0], betas[-1], 501)
    full = thermodynamics(e, grid, len(e))
    labels = [r"Free energy $F/E_h$", r"Energy $\langle H\rangle/E_h$",
              r"Entropy $S/k_{\mathrm B}$", r"Full-Gibbs fidelity $\mathcal F$"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for k, ax in enumerate(axes.flat):
        ax.plot(grid, full[k], color="black", lw=2.4, label="Exact full rank")
        for m in plot_ranks:
            ax.plot(grid, thermodynamics(e, grid, m)[k], "--", lw=1.7,
                    color=colors[m], label=f"$m={m}$")
        for r in plot_rows:
            values = [r["free_energy"], r["energy"], r["entropy"], r["diagnostics"]["full_gibbs_fidelity"]]
            marker = markers[r["winning_strategy"]]
            ax.plot(r["beta"], values[k], ls="none", marker=marker,
                    ms=10 if marker == "*" else 6.5, mec="white", mew=.6,
                    color=colors[r["m"]], zorder=10)
        ax.set_xscale("log")
        ax.set_xticks([.2, .5, 1, 2, 4], ["0.2", "0.5", "1", "2", "4"])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_ylabel(labels[k])
        ax.text(0, 1.02, f"({'abcd'[k]})", transform=ax.transAxes, va="bottom")
        ax.grid(alpha=.18)
        ax.set_ylim([(-19, .6), (-1.5, 5.1), (-.1, 4.5), (-.02, 1.08)][k])
    axes[0, 0].legend(loc="lower right", ncol=2, framealpha=.95)
    fig.supxlabel(r"Inverse temperature $\beta E_h$", y=.02)
    fig.subplots_adjust(left=.1, right=.98, top=.95, bottom=.11, wspace=.28, hspace=.18)
    fig.savefig(args.output / "thermal_four_panel.pdf")
    fig.savefig(args.output / "thermal_four_panel.png", dpi=180)
    plt.close(fig)

    counts = np.full((len(ranks), len(betas)), np.nan)
    for r in rows:
        counts[ranks.index(r["m"]), r["task"]["beta_index"]] = r["num_adapt_gates"]
    cmap = plt.colormaps["Blues"].copy()
    cmap.set_bad("#e7e7e7")
    fig, ax = plt.subplots(figsize=(8.5, 6.3))
    maximum = max(1, np.nanmax(counts))
    im = ax.imshow(counts, cmap=cmap, vmin=0, vmax=maximum, aspect="auto")
    ax.set_xticks(range(len(betas)), [f"${b:.3f}$" for b in betas])
    ax.set_yticks(range(len(ranks)), [f"${m}$" for m in ranks])
    ax.set_xlabel(r"Inverse temperature $\beta E_h$")
    ax.set_ylabel(r"Rank $m$")
    ax.set_xticks(np.arange(-.5, len(betas), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(ranks), 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.5)
    ax.tick_params(which="minor", length=0)
    for r in rows:
        i, j = ranks.index(r["m"]), r["task"]["beta_index"]
        ink = "white" if counts[i, j] > .55*maximum else "black"
        ax.text(j-.05, i, str(r["num_adapt_gates"]), ha="center", va="center", color=ink, fontsize=11)
        ax.plot(j+.32, i-.15, marker=markers[r["winning_strategy"]], ms=5.5, color=ink, ls="none")
    fig.colorbar(im, ax=ax, pad=.025, label=r"ADAPT native gates $N_g$")
    fig.subplots_adjust(left=.1, right=.91, bottom=.13, top=.97)
    fig.savefig(args.output / "gate_counts.pdf")
    fig.savefig(args.output / "gate_counts.png", dpi=180)
    plt.close(fig)
    fields = ["rank", "beta_Eh", "native_gates", "strategy", "candidate_count", "delta_F_opt_Eh", "delta_F_rank_Eh", "full_gibbs_fidelity", "met_target", "threshold_Eh", "electronic_gates", "qumode_gates", "qubit_qumode_CDZ_gates", "recovered_checkpoint"]
    with (args.output / "completed_results.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for r in sorted(rows, key=lambda r: (r["m"], r["beta"])):
            resources = r["diagnostics"]["native_resource_counts"]
            modes = sum(v for k, v in resources.items() if k.startswith("mode_"))
            hybrid = resources.get("qubit_mode_CD_Z", 0)
            electronic = r["num_adapt_gates"]-modes-hybrid
            writer.writerow(dict(zip(fields, [r["m"], r["beta"], r["num_adapt_gates"],
                r["winning_strategy"], r["candidate_count"], r["circuit_optimization_gap"],
                r["rank_truncation_gap"], r["diagnostics"]["full_gibbs_fidelity"],
                r["diagnostics"]["met_rank_target"], r["rank_error_stop_threshold"],
                electronic, modes, hybrid, r.get("recovery", {}).get("action", "new_run")])))
    record = dict(completed=len(rows), total=len(ranks)*len(betas),
                  target_met=sum(r["diagnostics"]["met_rank_target"] for r in rows),
                  input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
                  marker_convention=markers, gate_counts_exclude_reference_and_weight_loading=True,
                  thermal_plot_ranks=plot_ranks, thermal_plot_marker_legend=False,
                  winner_rule=identity["winner_selection_metric"], eta_rank=identity["eta_rank"],
                  absolute_free_energy_floor_Eh=floor)
    (args.output / "plot_record.json").write_text(json.dumps(record, indent=2)+"\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
