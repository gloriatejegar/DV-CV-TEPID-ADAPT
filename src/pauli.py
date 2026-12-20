"""Four-spin-orbital coefficients of H_e and the finite-basis dipole square (Table X)."""

import argparse
import csv
from itertools import product
from functools import reduce
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
from tepid_pauli_fierz import electronic_matrices

PAULI = {
    "I": np.eye(2),
    "X": np.array([[0, 1], [1, 0]]),
    "Y": np.array([[0, -1j], [1j, 0]]),
    "Z": np.diag([1, -1]),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("build/tables"))
    out = parser.parse_args().out
    out.mkdir(exist_ok=True, parents=True)
    h, d = electronic_matrices()
    with (out / "X.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Pauli", "h_Eh", "dipole_squared"])
        for word in product(PAULI, repeat=4):
            p = reduce(np.kron, [PAULI[c] for c in word])
            values = [np.vdot(p, a).real / 16 for a in (h, d @ d)]
            if max(map(abs, values)) > 1.0e-12:
                writer.writerow(["".join(word), *values])


if __name__ == "__main__":
    main()
