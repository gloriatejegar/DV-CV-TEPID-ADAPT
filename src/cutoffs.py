"""Diagonalize the even BKC sector and the complete molecular sector."""

from itertools import product
from pathlib import Path
import argparse
import numpy as np
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/scripts"))
from tepid_pauli_fierz import pauli_fierz_model


def hamiltonian(d, u):
    basis = [n for n in product(range(d), repeat=3) if sum(n) % 2 == 0]
    index = {n: i for i, n in enumerate(basis)}
    h = np.zeros((len(basis), len(basis)))
    for col, n in enumerate(basis):
        h[col, col] = 3.5 * sum(n) - 0.5 * u * sum(k * (k - 1) for k in n)
        for r, s in ((0, 1), (1, 2), (2, 0)):
            if n[s] > 0 and n[r] + 1 < d:
                target = list(n)
                target[r] += 1
                target[s] -= 1
                row = index[tuple(target)]
                value = -np.sqrt((n[r] + 1) * n[s])
                h[row, col] += value
                h[col, row] += value
            if n[r] + 1 < d and n[s] + 1 < d:
                target = list(n)
                target[r] += 1
                target[s] += 1
                row = index[tuple(target)]
                value = -0.5 * np.sqrt((n[r] + 1) * (n[s] + 1))
                h[row, col] += value
                h[col, row] += value
    assert h.shape == (d**3 // 2, d**3 // 2) and np.array_equal(h, h.T)
    return h


def free(h, beta):
    e = np.linalg.eigvalsh(h)
    return e[0] - np.log(np.exp(-np.outer(beta, e - e[0])).sum(axis=1)) / beta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    folder = parser.parse_args().out
    folder.mkdir(exist_ok=True, parents=True)
    with np.load(ROOT / "data/cutoffs.npz") as ref:
        data = {k: ref[k] for k in ref.files if "beta" in k}
        for slug, u in [("um05", -0.5), ("um10", -1.0)]:
            for d in (6, 8, 10, 12, 14):
                data[f"{slug}__D{d}_F"] = free(hamiltonian(d, u), data[f"{slug}__beta_J"])
        for d in (16, 32, 48, 64, 96, 128, 160):
            data[f"D{d}_F"] = free(pauli_fierz_model(d, 0.25, 1.0)[0], data["beta_Eh"])
        for k, v in data.items():
            np.testing.assert_allclose(v, ref[k], atol=2e-11, rtol=1e-12, err_msg=k)
    np.savez_compressed(folder / "cutoffs.npz", **data)
    print("Checked 17 Gibbs free-energy curves.")


if __name__ == "__main__":
    main()
