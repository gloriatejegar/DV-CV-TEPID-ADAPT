"""Reconstruct the two BKC+Kerr examples for Fig. 15 from saved circuits."""

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm


def digest(final):
    return hashlib.sha256(
        json.dumps(final, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def weights(energy, beta):
    p = np.exp(-beta * (energy - min(energy)))
    return p / p.sum()


def build(record):
    """Three physical modes with a finite Fock space and even total parity."""
    p, d = record["parameters"], record["D"]
    assert p["periodic"] and p["num_sites"] == 3 and p["parity"] == "even"
    assert d == 6 and p["J"] == 1 and p["pairing"] == 0.5 and p["mu"] == -3.5
    basis = np.array([x for x in itertools.product(range(d), repeat=3) if sum(x) % 2 == 0])
    sector = np.ravel_multi_index(basis.T, (d,) * 3)
    a = np.diag(np.sqrt(np.arange(1.0, d)), k=1)
    eye = np.eye(d)
    ops = [
        np.kron(np.kron(a if i == 0 else eye, a if i == 1 else eye), a if i == 2 else eye)
        for i in range(3)
    ]
    h = np.diag((-p["mu"] * basis - p["kerr_interaction"] * basis * (basis - 1) / 2).sum(axis=1))
    for i, j in [(0, 1), (1, 2), (2, 0)]:
        term = p["J"] * ops[i].T @ ops[j] + p["pairing"] * ops[i] @ ops[j]
        h -= (term + term.T)[np.ix_(sector, sector)]
    return h, basis, a, sector


def local_gate(name, params, a):
    """Exponentiate finite ladder matrices in the original order of the modes."""
    t = params[0]
    n = np.arange(len(a))
    if name in ("R", "K", "CK"):
        q = {"R": n, "K": n**2, "CK": np.kron(n, n)}[name]
        return np.diag(np.exp(1j * t * q))
    p = np.exp(1j * params[1])
    if name == "BSU":
        x = p * np.kron(a.T, a)
    elif name == "S2U":
        x = p * np.kron(a, a)
    elif name == "SU":
        x = p * (a @ a) / 2
    else:
        raise ValueError(name)
    return expm(t * (x - x.conj().T))


def replay(record, basis, a, sector):
    f = record["final"]
    assert digest(f) == record["final_sha256"]
    np.testing.assert_array_equal(basis[f["refs"]], f["labels"])
    d, m = len(a), record["rank"]
    psi = np.zeros((d**3, m), complex)
    psi[sector[f["refs"]], np.arange(m)] = 1
    start = 0
    for name, sites, size in f["selected_gates"]:
        g = local_gate(name, f["theta_params"][start : start + size], a)
        start += size
        axes = sites + [i for i in range(3) if i not in sites] + [3]
        v = psi.reshape(d, d, d, m).transpose(axes)
        psi = (
            (g @ v.reshape(g.shape[1], -1))
            .reshape(v.shape)
            .transpose(np.argsort(axes))
            .reshape(-1, m)
        )
    assert start == len(f["theta_params"]) and len(f["selected_gates"]) == f["cost"]
    assert np.max(abs(np.delete(psi, sector, axis=0))) < 1e-10
    psi = psi[sector]
    np.testing.assert_allclose(psi.conj().T @ psi, np.eye(m), atol=1e-10, rtol=0)
    return psi


def evaluate(record, times, beta, folder):
    h, basis, a, sector = build(record)
    f, m = record["final"], record["rank"]
    psi = replay(record, basis, a, sector)
    e = np.einsum("ij,ij->j", psi.conj(), h @ psi).real
    original = np.array(f["mu"])
    np.testing.assert_allclose(original.sum(), 1.0, atol=1e-10, rtol=0)
    np.testing.assert_allclose(original @ e, f["energy"], atol=2e-9, rtol=0)
    np.testing.assert_allclose(
        original @ e - f["entropy"] / record["beta"], f["F"], atol=2e-9, rtol=0
    )
    # Eq. (34) keeps the circuit and the order of the branches fixed.
    prob = weights(e, beta)
    # Use first-quadrant angles for these probabilities.
    angles = np.array(
        [np.arctan2(np.sqrt(prob[i + 1 :].sum()), np.sqrt(prob[i])) for i in range(m - 1)]
    )
    rebuilt = np.cumprod(np.r_[1.0, np.sin(angles) ** 2]) * np.r_[np.cos(angles) ** 2, 1.0]
    np.testing.assert_allclose(rebuilt, prob, rtol=0.0, atol=1.0e-14)
    probabilities = dict(
        cell=record["cell"],
        branch_energies_J=e.tolist(),
        source_beta_J=record["beta"],
        source_probabilities=original.tolist(),
        source_weight_params=f["weight_params"],
        target_beta_J=beta,
        target_probabilities=prob.tolist(),
        target_weight_params=angles.tolist(),
        target_amplitudes=np.sqrt(prob).tolist(),
        reference_indices=f["refs"],
        fock_states=f["labels"],
        circuit_sha256=record["final_sha256"],
    )
    (folder / (record["cell"] + "_weights.json")).write_text(
        json.dumps(probabilities, indent=2) + "\n"
    )
    w, v = ((-1.0) ** basis[:, i] for i in (0, 1))
    root = (psi * np.sqrt(prob)) @ psi.conj().T
    np.testing.assert_allclose(root @ root, (psi * prob) @ psi.conj().T, atol=2e-11, rtol=0)
    np.savez_compressed(
        folder / (record["cell"] + ".npz"),
        H=h,
        basis=basis,
        W_diag=w,
        V_diag=v,
        branch_states=psi,
        branch_energies=e,
        source_beta=record["beta"],
        source_probabilities=original,
        target_beta=beta,
        target_probabilities=prob,
        source_weight_params=f["weight_params"],
        target_weight_params=angles,
        sqrt_rho_target=root,
        refs=f["refs"],
    )
    energy, u = np.linalg.eigh(h)
    full, rank = np.sqrt(weights(energy, beta)), np.sqrt(weights(energy[:m], beta))
    # Work in the energy basis for dynamics only. The rank-five state remains coherent.
    W = u.T @ (w[:, None] * u)
    V = u.T @ (v[:, None] * u)
    B = u.T @ psi
    out = np.empty((len(times), 3), complex)
    for j, t in enumerate(times):
        phase = np.exp(1j * t * energy)
        vt = phase[:, None] * V * phase.conj()[None, :]
        left = W @ vt.conj().T @ W
        out[j, 0] = np.sum((full[:, None] * left * full[None, :]) * vt.T)
        out[j, 1] = np.sum((rank[:, None] * left[:m, :m] * rank[None, :]) * vt[:m, :m].T)
        out[j, 2] = np.sum(
            (np.sqrt(prob[:, None] * prob[None, :]) * (B.conj().T @ left @ B))
            * (B.conj().T @ vt @ B).T
        )
        if j in (0, len(times) // 3, len(times) - 1):
            # Direct Fock-basis trace independent of the low-rank contraction.
            evolution = expm(-1j * t * h)
            op = evolution.conj().T @ (v[:, None] * evolution)
            for col, r in enumerate(((u * full) @ u.T, (u[:, :m] * rank) @ u[:, :m].T, root)):
                val = np.trace(r @ (w[:, None] * op.conj().T * w[None, :]) @ r @ op)
                np.testing.assert_allclose(val, out[j, col], atol=3e-10, rtol=0)
    assert np.max(abs(out.imag)) < 2e-10 and np.min(out[0].real) > 0
    return out.real


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=Path("."))
    parser.add_argument("--points", type=int, default=1001)
    parser.add_argument("--runs", type=Path)
    args = parser.parse_args()
    folder = args.directory / "otoc"
    folder.mkdir(exist_ok=True, parents=True)
    from replay import replay_inputs

    records, _ = replay_inputs(args.runs)
    selected = {r["cell"]: r for r in records}
    columns = {"tau": np.linspace(0.0, 20.0, args.points)}
    times = np.linspace(0.0, 20.0, args.points)

    for label in ("um10", "um05"):
        cell = "bkc_kerr_" + label + "_b5_m5"
        record = selected[cell]
        assert record["cell"] == cell and record["passed"] and record["rank"] == 5
        assert record["arm"] == "rescue" and record["model"] == "bkc_kerr"
        values = evaluate(record, times, 0.8, folder)
        normalized = values / values[0, 0]
        summary = dict(
            source_beta=record["beta"],
            gates=record["final"]["cost"],
            U=record["parameters"]["kerr_interaction"],
            target_beta=0.8,
            equal_time=values[0].tolist(),
        )
        for key, err in [
            ("total", normalized[:, 2] - normalized[:, 0]),
            ("rank", normalized[:, 1] - normalized[:, 0]),
            ("preparation", normalized[:, 2] - normalized[:, 1]),
        ]:
            summary[key] = dict(max_abs=float(max(abs(err))), rms=float(np.sqrt(np.mean(err**2))))
        print(cell, summary)
        tag = "Um1" if label == "um10" else "Um0p5"
        for j, name in enumerate(("exact_even_gibbs", "exact_rank5", "tepid_rank5")):
            columns[f"{tag}_{name}_real"] = values[:, j]
            columns[f"{tag}_{name}_real_normalized"] = normalized[:, j]
    with (folder / "bkc_kerr_parity_otoc.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values()))


if __name__ == "__main__":
    main()
