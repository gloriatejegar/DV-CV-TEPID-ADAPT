"""Resolve cold branch energies and ensemble fidelities (Figs. 5-10)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import replay
from replay import DATA


from layout import grid

COLD = tuple(name for name, spec in grid.items() if not spec["high"])
SCANS = (*COLD, "pf_high")
EXPECT = {"bh": 55, "bkc_kerr": 108, "jch": 38, "pf": 128}


def checked(condition, detail):
    if not condition:
        raise ValueError(detail)


def cold_metrics(record, row, vectors, H, eig, U):
    """Use energy order and project each branch onto its complete exact level."""
    m = record["rank"]
    beta = record["beta"]
    mu = np.asarray(record["final"]["mu"])
    key = record["cell"]
    info = replay.measure(record, vectors, H, eig, U)
    for field in ("energy", "free_energy", "entropy", "full_gibbs_fidelity"):
        replay.check(info[field], float(row[field]), f"{key} {field}", 2e-10)
    branch_energy = np.diag(vectors.conj().T @ H @ vectors).real
    order = np.argsort(branch_energy, kind="stable")
    projection = U.conj().T @ vectors
    np.testing.assert_allclose(branch_energy, eig @ np.abs(projection) ** 2, atol=1e-12, rtol=1e-12)
    nrg = branch_energy[order]
    inf, rel, mult = [], [], []
    atol = 1e-8 if record["model"] == "bh" else 1e-10
    for i, branch in enumerate(order):
        mask = np.isclose(eig, eig[i], atol=atol, rtol=0)
        # The residual is better conditioned than subtracting a fidelity close to one.
        residual = np.sum(np.abs(projection[~mask, branch]) ** 2)
        replay.check(
            residual, 1 - np.sum(np.abs(projection[mask, branch]) ** 2), f"{key} branch {i}", 1e-10
        )
        inf.append(float(residual))
        rel.append(float(abs(nrg[i] - eig[i]) / abs(eig[i])))
        mult.append(int(mask.sum()))
    for r in (m, len(H)):
        weights, free = replay.thermal(eig[:r], beta)
        amps = np.sqrt(weights[:, None] * mu[None, :]) * projection[:r, :]
        fidelity = float(np.linalg.svd(amps, compute_uv=False).sum() ** 2)
        # Independent evaluation on the small prepared-state support.
        X = amps.conj().T @ amps
        alternative = float(np.sqrt(np.maximum(np.linalg.eigvalsh(X), 0)).sum() ** 2)
        replay.check(fidelity, alternative, f"{key} rank {r} fidelity", 2e-8)
        if r == len(H):
            replay.check(fidelity, info["full_gibbs_fidelity"], key, 1e-11)
        inf.append(1 - fidelity)
        rel.append(float(abs(info["free_energy"] - free) / abs(free)))
    checked(min(inf) > 0 and max(inf) <= 1.0 and min(rel) > 0, key)
    return dict(
        rank=m,
        branch_order=order.tolist(),
        energies=nrg.tolist(),
        eigenspace_dimensions=mult,
        infidelity=inf,
        relative_error=rel,
        split_multiplet=bool(np.isclose(eig[m - 1], eig[m], atol=atol, rtol=0)),
        exact_rank_projector_sha256=replay.digest(
            np.ascontiguousarray(U[:, :m] @ U[:, :m].conj().T).tobytes()
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--runs", type=Path)
    args = p.parse_args()
    circuit_rows, config = replay.replay_inputs(args.runs)
    thermal_csv = (args.out if args.runs else DATA) / "replay.csv"
    records = {r["cell"]: r for r in circuit_rows}
    with thermal_csv.open(newline="") as f:
        rows = list(csv.DictReader(f))
    table = {r["cell"]: r for r in rows}
    spectra = json.loads((DATA / "spectra.json").read_bytes())
    checked(
        len(records) == len(circuit_rows) == len(rows) == 354 and records.keys() == table.keys(),
        "incomplete grid",
    )
    data = {}
    for name in SCANS:
        spec = config["grid"][name]
        spectrum = np.asarray(spectra[name])
        dim = (
            4 * spec["parameters"]["photon_cutoff"]
            if spec["model"] == "pf"
            else EXPECT[spec["model"]]
        )
        checked(len(spectrum) == dim, name)
        b = spec["betas"]
        params = records[f"{name}_b0_m3"]["parameters"]
        checked(spec["parameters"].items() <= params.items(), name)
        n = len(b)
        checked(n == 6, name)
        ground = replay.thermal(spectrum, b[-1])[0][0]
        replay.check(ground, 0.9, name, 1e-8)
        if name in COLD:
            H, reconstruct = replay.prepare_replay(spec["model"], spec["parameters"])
            # The archived optimizer converts the Hamiltonian to complex128.
            H = np.asarray(H, dtype=np.complex128)
            eig, U = np.linalg.eigh(H)
            np.testing.assert_allclose(eig, spectrum, atol=1e-11, rtol=1e-11)
        metrics, points = [], []
        for i, beta in enumerate(b):
            for m in spec["ranks"]:
                key = f"{name}_b{i}_m{m}"
                r, row = records[key], table[key]
                checked(
                    r["arm"] == "rescue"
                    and r["source"] == config["source"]
                    and r["scan"] == name
                    and r["parameters"] == params
                    and r["rank"] == m
                    and r["beta"] == beta
                    and row["strategy"] == r["strategy"]
                    and int(row["native"]) == r["final"]["cost"]
                    and r["passed"]
                    and int(row["passed"])
                    and r["gap"] <= r["threshold"]
                    and r["final_sha256"]
                    == row["final_sha256"]
                    == replay.digest(replay.encode(r["final"])),
                    key,
                )
                points.append(
                    dict(
                        cell=key,
                        beta=beta,
                        rank=m,
                        strategy=r["strategy"],
                        native=int(row["native"]),
                        final_sha256=r["final_sha256"],
                        **{
                            k: float(row[k])
                            for k in (
                                "free_energy",
                                "energy",
                                "entropy",
                                "full_gibbs_fidelity",
                                "retained_weight",
                                "gap",
                                "threshold",
                            )
                        },
                    )
                )
                if i == n - 1 and name in COLD:
                    metrics.append(cold_metrics(r, row, reconstruct(r["final"]), H, eig, U))
                    met = metrics[-1]
                    print(
                        key,
                        "min",
                        min(met["infidelity"] + met["relative_error"]),
                        "rank and full",
                        met["infidelity"][-2:],
                        "floor",
                        1 - float(row["retained_weight"]),
                        flush=True,
                    )
        data[name] = dict(
            model=spec["model"],
            parameters=params,
            ranks=spec["ranks"],
            betas=b,
            eigenvalues=spectrum.tolist(),
            thermal=points,
            cold=metrics,
        )
    args.out.mkdir(exist_ok=True, parents=True)
    files = [thermal_csv, DATA / "spectra.json"]
    archive = dict(
        source=config["source"],
        inputs={f.name: replay.digest(f.read_bytes()) for f in files},
        rank_reference="first m columns of numpy.linalg.eigh on complex128 H",
        branch_reference="energy order and complete degenerate eigenspace",
        scans=data,
    )
    (args.out / "thermal_panels.json").write_text(
        json.dumps(archive, indent=2, allow_nan=False) + "\n"
    )
    with (args.out / "cold_accuracy.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "case",
                "beta",
                "rank",
                "label",
                "infidelity",
                "relative_energy_or_free_energy_error",
                "prepared_energy",
                "exact_energy",
                "degeneracy",
                "split_rank_boundary",
                "rank_reference_projector_sha256",
            )
        )
        for name in COLD:
            case = data[name]
            for row in case["cold"]:
                m = row["rank"]
                for j, label in enumerate([*range(m), "rho_m", "rho_G"]):
                    extra = (
                        [
                            row["energies"][j],
                            case["eigenvalues"][j],
                            row["eigenspace_dimensions"][j],
                        ]
                        if j < m
                        else [""] * 3
                    )
                    writer.writerow(
                        (
                            name,
                            case["betas"][-1],
                            m,
                            label,
                            row["infidelity"][j],
                            row["relative_error"][j],
                            *extra,
                            int(row["split_multiplet"]),
                            row["exact_rank_projector_sha256"],
                        )
                    )


if __name__ == "__main__":
    main()
