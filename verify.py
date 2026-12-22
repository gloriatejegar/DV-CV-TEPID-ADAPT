"""Recompute observables from the selected circuits and check the figure data."""

import csv
import json
from pathlib import Path
import subprocess
import sys
import numpy as np


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "build/data"


def run(script, *args):
    subprocess.run([sys.executable, ROOT / "src" / (script + ".py"), *args], check=True)


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def compare(file, keys, fields, atol=1e-9):
    def keyed(path):
        values = rows(path)
        result = {tuple(row[k] for k in keys.split()): row for row in values}
        if len(result) != len(values):
            raise ValueError(f"Duplicate rows in {path}")
        return result

    expected = keyed(DATA / file)
    actual = keyed(OUT / file)
    if actual.keys() != expected.keys():
        raise ValueError(f"Different keys in {file}")
    for field in fields.split():
        np.testing.assert_allclose(
            [float(actual[k][field]) for k in expected],
            [float(expected[k][field]) for k in expected],
            atol=atol,
            rtol=1e-10,
            err_msg=f"{file} {field}",
        )


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    OUT.mkdir(parents=True, exist_ok=True)
    run("check_bkc_references")
    run("tables", "--out", ROOT / "build/tables")
    run("pauli", "--out", ROOT / "build/tables")
    run("replay", OUT / "replay.csv")
    compare(
        "replay.csv", "cell", "free_energy energy entropy full_gibbs_fidelity retained_weight gap"
    )
    run("endpoints", OUT)
    expected = {(a["case"], a["rank"], a["label"]): a for a in rows(DATA / "cold_accuracy.csv")}
    panels = json.loads((DATA / "thermal_panels.json").read_bytes())["scans"]
    replayed = {p["cell"]: p for p in rows(OUT / "replay.csv")}
    for name, panel in panels.items():
        for point in panel["thermal"]:
            measured = replayed[point["cell"]]
            for field in ("energy", "free_energy", "entropy", "full_gibbs_fidelity"):
                np.testing.assert_allclose(
                    point[field], float(measured[field]), atol=1e-10, rtol=1e-10
                )
        for point in panel["cold"]:
            m = point["rank"]
            for j, label in enumerate([*range(m), "rho_m", "rho_G"]):
                ref = expected[name, str(m), str(label)]
                assert float(ref["infidelity"]) == point["infidelity"][j]
                assert (
                    float(ref["relative_energy_or_free_energy_error"]) == point["relative_error"][j]
                )
                assert (
                    ref["rank_reference_projector_sha256"] == point["exact_rank_projector_sha256"]
                )
    assert len(rows(OUT / "cold_accuracy.csv")) == len(expected) == 362
    splits = []
    for row in rows(OUT / "cold_accuracy.csv"):
        key = row["case"], row["rank"], row["label"]
        ref = expected[key]
        np.testing.assert_allclose(
            float(row["relative_energy_or_free_energy_error"]),
            float(ref["relative_energy_or_free_energy_error"]),
            atol=1e-9,
        )
        difference = abs(float(row["infidelity"]) - float(ref["infidelity"]))
        assert row["split_rank_boundary"] == ref["split_rank_boundary"]
        if row["label"] == "rho_m" and int(row["split_rank_boundary"]):
            if difference > 1e-9:
                assert (
                    row["rank_reference_projector_sha256"] != ref["rank_reference_projector_sha256"]
                )
                splits.append(key)
        elif not difference <= 1e-9:
            raise ValueError(f"Infidelity mismatch at {key}")
    print("Different rank projectors at split multiplets:", splits)
    run("correlations", OUT)
    compare(
        "correlation_metrics.csv",
        "cell observable",
        "equal_time optimization_max_pct optimization_rms_pct truncation_max_pct truncation_rms_pct total_max_pct total_rms_pct",
    )
    with (
        np.load(DATA / "correlations.npz") as expected,
        np.load(OUT / "correlations.npz") as actual,
    ):
        assert set(actual) == set(expected)
        for key in expected:
            np.testing.assert_allclose(
                actual[key], expected[key], atol=1e-9, rtol=1e-10, err_msg=key
            )
    run("otoc", OUT)
    name = "otoc/bkc_kerr_parity_otoc.csv"
    a, b = rows(DATA / name), rows(OUT / name)
    for field in a[0]:
        np.testing.assert_allclose(
            [float(v[field]) for v in a],
            [float(v[field]) for v in b],
            atol=1e-10,
            rtol=1e-10,
            err_msg=field,
        )
    run("cutoffs", OUT)
    run("screening", OUT)
    a, b = rows(DATA / "screening.csv"), rows(OUT / "screening.csv")
    assert len(a) == len(b) == 98
    for x, y in zip(a, b):
        assert (x["policy"], x["gates"]) == (y["policy"], y["gates"])
        for field in ("free_energy", "delta_F_opt", "rank_target"):
            np.testing.assert_allclose(float(x[field]), float(y[field]), rtol=0, atol=1e-10)
    print("Replayed all 354 circuits and checked the figure data.")


if __name__ == "__main__":
    main()
