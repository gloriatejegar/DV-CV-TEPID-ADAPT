#!/usr/bin/env python3
"""Export validated, portable BKC+Kerr plotting data from saved results.

This does not run an optimization. The BKC exports are derived from saved
metadata/summary/observable files, not original per-cell winner.json files.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path


BUNDLE = Path(__file__).resolve().parent
ROOT = BUNDLE.parents[2]
DATA = BUNDLE / "data"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def source_record(path: Path) -> dict:
    return {
        "path_from_workspace": path.relative_to(ROOT).as_posix(),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def save(name: str, data: dict) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / name
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{path}: {len(data['selected_cells'])} validated cells")


def base_record(model: str, case: dict, job_id: int, ranks: list[int],
                betas: list[float], eigenvalues: list[float],
                cells: list[dict], sources: list[Path], **extra) -> dict:
    expected = {(beta, rank) for beta in betas for rank in ranks}
    actual = {(cell["beta_J"], cell["rank"]) for cell in cells}
    if len(cells) != len(expected) or actual != expected:
        raise ValueError(f"{case}: incomplete or duplicate rank-temperature grid")
    if not all(cell["met_target"] for cell in cells):
        raise ValueError(f"{case}: one or more selected cells did not meet the target")
    if len(eigenvalues) < max(ranks) or any(b < a for a, b in zip(eigenvalues, eigenvalues[1:])):
        raise ValueError(f"{case}: invalid exact eigenvalue spectrum")
    return {
        "schema_version": "cv-tepid-four-panel-plot-data-v1",
        "data_kind": "validated derived plotting export (not solver checkpoint)",
        "model": model,
        "case": case,
        "job_id": job_id,
        "ranks": ranks,
        "beta_grid_J": betas,
        "exact_eigenvalues_J": eigenvalues,
        "selected_cells": sorted(cells, key=lambda p: (p["beta_J"], p["rank"])),
        "source_files": [source_record(path) for path in sources],
        **extra,
    }


def export_bkc(slug: str, job_id: int) -> None:
    package = ROOT / "BKC_Kerr_Results_Overleaf"
    module_path = package / "build_bkc_figures.py"
    spec = importlib.util.spec_from_file_location("bkc_figures_for_bundle", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load BKC exact-spectrum validator")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    case = module.load_case(slug)
    points = module.load_observables_csv(case)
    folder = case["directory"]
    metadata = case["metadata"]
    sources = [
        folder / "bkc_kerr_adaptive_tournament_metadata.json",
        folder / "bkc_kerr_adaptive_tournament_summary.csv",
        folder / "plot_observables.csv",
        folder / "bkc_kerr_state_accuracy.csv",
    ]
    raw_accuracy = read_csv(sources[-1])
    expected_accuracy = {(rank, f"state_{index}") for rank in (3, 5, 7) for index in range(rank)}
    expected_accuracy |= {(rank, point) for rank in (3, 5, 7) for point in ("rho_G_m", "rho_G")}
    if {(int(row["rank"]), row["point"]) for row in raw_accuracy} != expected_accuracy or len(raw_accuracy) != len(expected_accuracy):
        raise ValueError(f"{sources[-1]}: incomplete or duplicate state-accuracy data")
    state_accuracy = []
    for row in raw_accuracy:
        point = row["point"]
        state_index = int(row["state_index"]) if point.startswith("state_") else None
        if state_index is not None and point != f"state_{state_index}":
            raise ValueError(f"{sources[-1]}: state-index mismatch")
        infidelity = float(row["infidelity"])
        relative_energy_error = float(row["relative_energy_error"])
        if not all(math.isfinite(value) and 0 < value <= 1 for value in (infidelity, relative_energy_error)):
            raise ValueError(f"{sources[-1]}: invalid state-accuracy value")
        state_accuracy.append({
            "rank": int(row["rank"]),
            "point": point,
            "state_index": state_index,
            "infidelity": infidelity,
            "relative_energy_error": relative_energy_error,
        })
    cells = []
    for point in points:
        beta = float(point["beta_J"])
        rank = int(point["rank"])
        beta_idx = min(range(len(case["betas"])), key=lambda i: abs(case["betas"][i] - beta))
        row = case["summary"][(beta_idx, rank)]
        cells.append({
            "beta_J": beta,
            "rank": rank,
            "strategy": point["strategy"],
            "free_energy_J": float(point["free_energy"]),
            "energy_J": float(point["energy"]),
            "entropy_S_over_kB": float(point["entropy"]),
            "full_gibbs_fidelity": float(point["full_gibbs_fidelity"]),
            "met_target": bool(point["met_target"]),
            "num_physical_gates": int(row["num_adapt_gates"]),
            "delta_F_opt_J": float(row["circuit_optimization_gap"]),
            "delta_F_trunc_J": float(row["rank_truncation_gap"]),
            "rank_target_J": max(0.01 * max(0.0, float(row["rank_truncation_gap"])), 1e-10),
            "stopping_reason": row["stopping_reason"],
        })
    record = base_record(
        "bkc_kerr",
        {
            "interaction_U_over_J": float(metadata["kerr_interaction"]),
            "num_sites": int(metadata["num_sites"]),
            "local_cutoff_D": int(metadata["cutoff"]),
            "parity_sector": metadata["parity_sector"],
            "periodic": bool(metadata["periodic"]),
            "pairing_Delta_over_J": float(metadata["pairing"]),
            "chemical_potential_mu_over_J": float(metadata["chemical_potential"]),
        },
        job_id, [int(rank) for rank in metadata["ranks"]],
        [float(beta) for beta in case["betas"]],
        [float(level) for level in case["eigenvalues"]],
        cells, sources,
        protocol=metadata["protocol"],
        initialization="none (raw)",
        state_accuracy=state_accuracy,
        observable_precision="E, S, fidelity rounded to nine decimals in source CSV; F unrounded from summary CSV",
        exact_spectrum_provenance="reconstructed from finite-D even-parity Hamiltonian and validated against every saved exact free energy",
    )
    save(f"bkc_kerr_{slug}.json", record)


def main() -> None:
    # The local bundled runtime may provide NumPy and Matplotlib separately.
    deps = ROOT / "tmp" / "plotdeps"
    if deps.exists():
        sys.path.insert(0, str(deps))
    export_bkc("um05", 2264193)
    export_bkc("um10", 2264194)


if __name__ == "__main__":
    main()
