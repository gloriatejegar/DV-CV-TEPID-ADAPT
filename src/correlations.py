"""Replay the ten saved cells behind Figs. 11 to 14 and Tables VIII and IX.

Run from the project root with the same JAX environment as replay.py.
The separate plot builder needs only the exported NPZ, JSON, NumPy, Matplotlib and LaTeX.
"""

import argparse
import csv
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm
from replay import DATA, digest, encode, measure, prepare_replay, replay_inputs, thermal


def close(a, b, tol=1e-10):
    diff = float(np.max(np.abs(np.asarray(a) - b)))
    if not np.isfinite(diff) or diff > tol:
        raise ValueError(f"Maximum residual {diff} exceeds {tol}")
    return diff


def observables(model, params):
    from tepid_models import build_components
    from tepid_pauli_fierz import electronic_operators

    if model == "pf":
        return {
            "dipole": np.kron(electronic_operators()["dipole"], np.eye(params["photon_cutoff"]))
        }
    basis = [tuple(s) for s in build_components(model, params, 1).simulation_basis_states]
    lookup = {s: i for i, s in enumerate(basis)}
    hop = np.zeros((len(basis), len(basis)))
    for j, (a, b, c) in enumerate(basis):
        if b:
            hop[lookup[(a + 1, b - 1, c)], j] = np.sqrt((a + 1) * b)
    return {"imbalance": np.diag([s[0] - s[1] for s in basis]), "current": 1j * (hop - hop.T)}


def analyze(H, X, states, mu, beta, tau):
    from thermal_correlations import ExactSpectralCorrelator

    corr = ExactSpectralCorrelator.from_matrices(H, X)
    eig, U = corr.energies, corr.eigenvectors
    m = len(mu)
    if eig[m] - eig[m - 1] < 1e-8:
        raise ValueError("Rank boundary cuts a multiplet")
    p = thermal(eig, beta)[0]
    pm = np.zeros_like(p)
    pm[:m] = p[:m] / p[:m].sum()
    curves = {
        "G": corr.correlation_from_diagonal_probabilities(p, tau),
        "m": corr.correlation_from_diagonal_probabilities(pm, tau),
        "V": corr.correlation_from_ensemble(states, mu, tau),
    }
    rho = {
        "V": (states * mu) @ states.conj().T,
        "G": (U * p) @ U.conj().T,
        "m": (U * pm) @ U.conj().T,
    }
    residual = 0.0
    for j in (0, 761, len(tau) - 1):
        W = expm(-1j * tau[j] * H)
        product = W.conj().T @ X @ W @ X
        for tag, r in rho.items():
            residual = max(residual, close(np.einsum("ij,ji->", product, r), curves[tag][j]))
    scale = float(curves["G"][0].real)
    if not scale > 0:
        raise ValueError("Full Gibbs normalization must be positive")
    diffs = {
        "optimization": curves["V"] - curves["m"],
        "truncation": curves["m"] - curves["G"],
        "total": curves["V"] - curves["G"],
    }
    close(diffs["total"], diffs["optimization"] + diffs["truncation"], 1e-13)
    stats = dict(equal_time=scale, population=float(p[0]), direct_trace_residual=residual)
    for key, d in diffs.items():
        y = 100.0 * np.abs(d) / scale
        stats[key + "_max_pct"] = float(y.max())
        stats[key + "_rms_pct"] = float(np.sqrt(np.mean(y**2)))
    return curves, stats


@lru_cache(None)
def lifted_spectra(D):
    from tepid_pauli_fierz import pf_generators

    return {k: np.linalg.eigh(1j * g) for k, g in pf_generators(D).items()}


def lifted_states(final, D):
    refs = [(i // 32) * D + i % 32 for i in final["refs"]]
    v = np.eye(4 * D, dtype=complex)[:, refs]
    for (name, modes, count), angle in zip(
        final["selected_gates"], final["theta_params"], strict=True
    ):
        if modes != [0] or count != 1:
            raise ValueError(name)
        eig, u = lifted_spectra(D)[name]
        v = u @ (np.exp(-1j * eig * angle)[:, None] * (u.conj().T @ v))
    close(v.conj().T @ v, np.eye(len(refs)))
    return v


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--runs", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    selected, config = replay_inputs(args.runs)
    spectra = json.loads((DATA / "spectra.json").read_bytes())
    cells = ["bh_lambda_m3_b4_m9", "bh_lambda_p3_b3_m9"]
    cells += [f"pf_d32_b{i}_m{m}" for i in (4, 5) for m in (3, 5, 7, 9)]
    records = {r["cell"]: r for r in selected}
    tau = np.linspace(0, 20, 2001)
    data = dict(tau=tau)
    rows = []
    cutoff = {}
    cache = {}
    for key in cells:
        row = records[key]
        final = row["final"]
        model, scan, beta = row["model"], row["scan"], row["beta"]
        spec = config["grid"][scan]
        bi, m = map(int, key.replace(scan, "").replace("_b", "").split("_m"))
        if not (
            row["source"] == config["source"]
            and row["arm"] == "rescue"
            and row["passed"]
            and row["rank"] == m
            and spec["betas"][bi] == beta
            and m in spec["ranks"]
            and model == spec["model"]
            and digest(encode(final)) == row["final_sha256"]
        ):
            raise ValueError(key)
        params = spec["parameters"]
        if scan not in cache:
            H, replay = prepare_replay(model, params)
            E, U = np.linalg.eigh(H)
            close(E, spectra[scan])
            cache[scan] = H, replay, E, U, observables(model, params)
        H, replay, E, U, obs = cache[scan]
        states = replay(final)
        base = measure(row, states, H, E, U)
        mu = np.asarray(final["mu"])
        for name, op in obs.items():
            curves, metrics = analyze(H, op, states, mu, beta, tau)
            label = f"{key}__{name}"
            for tag, z in curves.items():
                data[f"{label}__{tag}"] = z
            rows.append(
                dict(
                    cell=key,
                    observable=name,
                    beta=beta,
                    rank=m,
                    strategy=row["strategy"],
                    native=final["cost"],
                    **metrics,
                    gram_residual=base["gram_residual"],
                    energy_residual=base["energy_residual"],
                    final_sha256=row["final_sha256"],
                )
            )
            if model == "pf" and m == 9:
                from tepid_pauli_fierz import pauli_fierz_model

                close(lifted_states(final, 32), states)
                H64, _ = pauli_fierz_model(
                    64, row["parameters"]["coupling"], row["parameters"]["omega"]
                )
                X64 = observables(model, dict(params, photon_cutoff=64))["dipole"]
                lifted, lifted_metrics = analyze(H64, X64, lifted_states(final, 64), mu, beta, tau)
                cutoff[key] = {
                    t: float(np.max(np.abs(z - lifted[t])) / metrics["equal_time"])
                    for t, z in curves.items()
                }
                cutoff[key]["direct_trace_residual"] = lifted_metrics["direct_trace_residual"]
            print(
                key,
                name,
                "max and RMS (%)",
                *("%g" % v for k, v in metrics.items() if k.endswith("_pct")),
                flush=True,
            )
    dest = args.output
    np.savez_compressed(dest / "correlations.npz", **data)
    with (dest / "correlation_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = dict(
        source=config["source"],
        arrays_sha256=digest((dest / "correlations.npz").read_bytes()),
        samples=len(tau),
        time_start=0,
        time_end=20,
        delta_tau=0.01,
        tables="VIII and IX",
        normalization="Full Gibbs equal-time autocorrelation for each operator and temperature",
        error_units="percent",
        propagation="Full sector including variational coherences",
        cutoff_check="D=64 compared with D=32 at fixed circuit angles and weights, in units of C_G,D32(0)",
        cutoff_changes=cutoff,
        records=rows,
    )
    (dest / "correlation_audit.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(cutoff)


if __name__ == "__main__":
    main()
