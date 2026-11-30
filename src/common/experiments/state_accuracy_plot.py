"""Paper-style single-panel state-accuracy diagnostic.

The plot compares state-resolved infidelities and relative energy errors for
the retained branches, followed by the truncated and full Gibbs states.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np


def write_state_accuracy_plot(
    rows: Sequence[dict],
    output_dir: Path,
    *,
    prefix: str,
    title: str,
    colors: dict[int, str],
    full_rank_label: str = "full rank",
) -> tuple[Path, Path]:
    """Write a dual-axis state-accuracy figure and its editable CSV.

    ``rows`` should contain one winning row per retained rank at a common
    beta.  State infidelities are plotted on the left axis and relative
    energy errors on the right axis.  The last two x positions represent the
    truncated and full Gibbs states, respectively.
    """
    selected = sorted(rows, key=lambda row: int(row["rank"]))
    if not selected:
        raise ValueError("At least one state-accuracy row is required.")
    max_rank = max(int(row["rank"]) for row in selected)
    endpoint_x = [max_rank + 1, max_rank + 2]
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{prefix}.csv"
    records: list[dict[str, float | int | str]] = []

    fig, left = plt.subplots(figsize=(7.2, 4.9))
    right = left.twinx()
    for row in selected:
        rank = int(row["rank"])
        color = colors[rank]
        infidelities = list(row.get("state_infidelities", []))
        relative_errors = list(row.get("state_energy_relative_errors", []))
        count = min(rank, len(infidelities), len(relative_errors))
        x = np.arange(count, dtype=float)
        left.scatter(x, np.maximum(np.asarray(infidelities[:count], float), 1e-16),
                     marker="s", s=42, color=color, zorder=4)
        right.scatter(x, np.maximum(np.asarray(relative_errors[:count], float), 1e-16),
                      marker="o", s=34, facecolors="none", edgecolors=color,
                      linewidths=1.2, zorder=5)
        for index in range(count):
            records.append({
                "rank": rank,
                "point": f"state_{index}",
                "state_index": index,
                "infidelity": float(infidelities[index]),
                "relative_energy_error": float(relative_errors[index]),
            })

        mixed_infidelity = float(row.get("truncated_gibbs_infidelity", np.nan))
        full_infidelity = float(row.get("full_gibbs_infidelity", np.nan))
        mixed_error = float(row.get("truncated_free_energy_relative_error", np.nan))
        full_error = float(row.get("relative_free_energy_error", np.nan))
        left.scatter(endpoint_x, np.maximum([mixed_infidelity, full_infidelity], 1e-16),
                     marker="s", s=42, color=color, zorder=4)
        right.scatter(endpoint_x, np.maximum([mixed_error, full_error], 1e-16),
                      marker="o", s=34, facecolors="none", edgecolors=color,
                      linewidths=1.2, zorder=5)
        records.extend([
            {"rank": rank, "point": "rho_G_m", "state_index": "",
             "infidelity": mixed_infidelity, "relative_energy_error": mixed_error},
            {"rank": rank, "point": "rho_G", "state_index": "",
             "infidelity": full_infidelity, "relative_energy_error": full_error},
        ])

    left.set_yscale("log")
    right.set_yscale("log")
    left.set_xlim(-0.35, max_rank + 2.35)
    left.set_xticks([*range(max_rank), *endpoint_x])
    left.set_xticklabels([str(index) for index in range(max_rank)] +
                         [r"$\rho_G^{(m)}$", r"$\rho_G$"])
    left.set_xlabel("State index")
    left.set_ylabel(r"$1-\mathcal{F}(\rho)$")
    right.set_ylabel("Relative error")
    left.grid(True, which="both", alpha=0.22)
    left.set_title(title)
    handles = [
        plt.Line2D([0], [0], marker="s", linestyle="none", color=colors[int(row["rank"])],
                   label=rf"$m={int(row['rank'])}$") for row in selected
    ]
    handles.append(plt.Line2D([0], [0], marker="s", linestyle="none", color="black",
                              label=full_rank_label))
    left.legend(handles=handles, loc="upper left", frameon=True, ncol=3)
    fig.tight_layout()
    figure_path = output_dir / f"{prefix}.pdf"
    fig.savefig(figure_path, bbox_inches="tight")
    fig.savefig(output_dir / f"{prefix}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "rank", "point", "state_index", "infidelity", "relative_energy_error"
        ])
        writer.writeheader()
        writer.writerows(records)
    return figure_path, csv_path
