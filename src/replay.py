"""Reconstruct selected states and check their thermodynamic observables."""

import argparse
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)


def check(value, target, name, tol=2e-8):
    if not np.isfinite(value) or abs(value - target) > tol:
        raise ValueError(f"{name} gave {value}, expected {target}")


def thermal(energies, beta):
    w = np.exp(-beta * (energies - energies[0]))
    return w / w.sum(), energies[0] - np.log(w.sum()) / beta


def prepare_replay(model, parameters):
    from tepid_models import build_components
    from tepid_ho_ansatz import GateSpec, embedded_gate_matrix, fock_index_from_occupations

    # The saved column indices fully specify the inputs, also for the PF scan.
    obj = build_components(model, parameters, 1)
    H = np.asarray(obj.hamiltonian)
    cutoff = obj.cutoff_N + 1
    subset = None
    if obj.simulation_basis_states is not None:
        subset = tuple(fock_index_from_occupations(s, cutoff) for s in obj.simulation_basis_states)
    gate_pool = {(g, tuple(modes), n) for g, modes, n in obj.gate_pool}

    @lru_cache(None)
    def matrix(name, modes, count):
        if (name, modes, count) not in gate_pool:
            raise ValueError(f"Unknown operation {name} {modes}")
        spec = GateSpec(name, modes, count)
        return jax.jit(
            lambda a: embedded_gate_matrix(
                spec, a, cutoff, obj.num_sites, subset, obj.global_gate_builders
            )
        )

    def reconstruct(final):
        states = np.eye(len(H), dtype=complex)[:, final["refs"]]
        theta = np.asarray(final["theta_params"], dtype=float)
        i = 0
        for name, modes, n in final["selected_gates"]:
            u = matrix(name, tuple(modes), n)(jnp.asarray(theta[i : i + n]))
            states = np.asarray(u) @ states
            i += n
        if i != len(theta):
            raise ValueError("Unused gate parameters")
        return states

    return H, reconstruct


def measure(record, states, H, spectrum, vectors):
    key, final = record["cell"], record["final"]
    beta, m = record["beta"], record["rank"]
    mu = np.asarray(final["mu"])
    if len(mu) != m or np.min(mu) < 0:
        raise ValueError(f"Invalid probabilities in {key}")
    check(mu.sum(), 1.0, key, 1e-10)
    gram = np.max(np.abs(states.conj().T @ states - np.eye(m)))
    check(gram, 0.0, key + " Gram matrix", 2e-9)
    E = float(np.real(np.sum(states.conj() * (H @ states), axis=0)) @ mu)
    nz = mu[mu > 0]
    S = -float(nz @ np.log(nz))
    F = E - S / beta
    for quantity, value in (("energy", E), ("entropy", S), ("F", F)):
        check(value, final[quantity], key + " " + quantity)
    p, full_F = thermal(spectrum, beta)
    _, rank_F = thermal(spectrum[:m], beta)
    check(rank_F, record["Fm"], key + " rank optimum")
    check(F - rank_F, record["gap"], key + " gap")
    # The nuclear norm avoids square roots of spurious null eigenvalues.
    weighted = np.sqrt(p[:, None] * mu[None, :]) * (vectors.conj().T @ states)
    fidelity = float(np.linalg.svd(weighted, compute_uv=False).sum() ** 2)
    if not 0.0 <= fidelity <= p[:m].sum() + 2e-9:
        raise ValueError(f"Fidelity exceeds the rank bound at {key}")
    return dict(
        cell=key,
        scan=record["scan"],
        beta=beta,
        rank=m,
        D=record["D"],
        strategy=record["strategy"],
        native=final["cost"],
        passed=int(record["passed"]),
        threshold=record["threshold"],
        gap=record["gap"],
        truncation=rank_F - full_F,
        free_energy=F,
        energy=E,
        entropy=S,
        full_gibbs_fidelity=fidelity,
        retained_weight=p[:m].sum(),
        gram_residual=gram,
        energy_residual=abs(E - final["energy"]),
        final_sha256=record["final_sha256"],
    )


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def new_record(folder, record):
    """Attach a rerun to the same grid point, keeping the model and basis conventions."""
    key = record["cell"]
    path = folder / record["scan"] / key / "selected.json"
    if not path.exists():
        return None
    row = json.loads(path.read_bytes())
    if row["cell"] != key:
        raise ValueError(f"Unexpected result at {path}")
    final = dict(row["final"], mu=row["mu"])
    final.update(F=final["free_energy"], cost=final["num_gates"])
    if record["model"] == "bkc_kerr":
        if final["refs"] != record["final"]["refs"]:
            raise ValueError(f"Unexpected BKC reference order at {key}")
        final["labels"] = record["final"]["labels"]
    gap = final["F"] - record["Fm"]
    check(gap, row["gap"], key)
    check(record["threshold"], row["threshold"], key)
    return dict(
        {
            k: record[k]
            for k in (
                "arm",
                "cell",
                "beta",
                "rank",
                "parameters",
                "scan",
                "model",
                "D",
                "cap",
                "threshold",
                "Fm",
            )
        },
        final=final,
        final_sha256=digest(encode(final)),
        strategy=row["strategy"],
        source="rerun",
        passed=gap <= record["threshold"],
        gap=gap,
    )


def replay_inputs(runs=None):
    sys.path.insert(0, str(ROOT / "src/scripts"))
    grid = json.loads((ROOT / "config/grid.json").read_bytes())
    path = DATA / "rescue_selected.jsonl"
    rows = list(map(json.loads, path.read_text().splitlines()))
    source = "c2b858b18570146a0b170e3f550fb749a9eccc3bec94a170330530e3acc3598f"
    if runs is not None:
        source = "rerun"
        rows = [row for r in rows if (row := new_record(runs, r)) is not None]
        if not rows:
            raise ValueError(f"No selected circuits under {runs}")
    return rows, dict(grid=grid, source=source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--sample", nargs="+", help="Check these few selected cells only")
    parser.add_argument("--runs", type=Path)
    args = parser.parse_args()
    records, config = replay_inputs(args.runs)
    fp, specs = config["source"], config["grid"]
    grid = {
        f"{name}_b{i}_m{m}": dict(name=name, beta=b, rank=m, cap=spec["budgets"][j][i])
        for name, spec in specs.items()
        for i, b in enumerate(spec["betas"])
        for j, m in enumerate(spec["ranks"])
    }
    spectra = json.loads((DATA / "spectra.json").read_bytes())
    index = {r["cell"]: r for r in records}
    if len(index) != len(records) or not index.keys() <= grid.keys():
        raise ValueError("Duplicate or unknown records")
    if not args.sample and (index.keys() != grid.keys() or len(grid) != 354):
        raise ValueError("The full rescue grid is incomplete")
    rows = []
    cache = {}
    for cell in args.sample or sorted(index):
        r = index[cell]
        t = grid[cell]
        if (
            r["source"] != fp
            or r["arm"] != "rescue"
            or r["scan"] != t["name"]
            or r["rank"] != t["rank"]
            or r["beta"] != t["beta"]
            or r["cap"] != t["cap"]
            or r["model"] != specs[t["name"]]["model"]
            or digest(encode(r["final"])) != r["final_sha256"]
        ):
            raise ValueError(f"Source or circuit mismatch at {cell}")
        name = r["scan"]
        if name not in cache:
            spec = specs[name]
            H, replay = prepare_replay(spec["model"], spec["parameters"])
            es, V = np.linalg.eigh(H)
            np.testing.assert_allclose(es, spectra[name], rtol=1e-11, atol=1e-11)
            cache[name] = H, replay, es, V, r["parameters"]
        H, replay, es, V, params = cache[name]
        if params != r["parameters"]:
            raise ValueError(f"Inconsistent Hamiltonian at {cell}")
        rows.append(measure(r, replay(r["final"]), H, es, V))
    dest = args.out
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(".csv.tmp")
    with temp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(dest)
    print(
        len(rows),
        "circuits checked, max residuals",
        {field: max(row[field] for row in rows) for field in ("gram_residual", "energy_residual")},
    )


if __name__ == "__main__":
    main()
