"""Bounded checks of analytical BKC references and the saved manuscript circuits.

Interacting diagonalization in this file is an independent validation benchmark,
never a preparation dependency. No variational optimization is run.
"""

from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack
from itertools import product
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/scripts"))

import numpy as np
import scipy.linalg
import jax.numpy as jnp

from bkc_references import bkc_auxiliary_free_reference_states, bkc_free_mode_energies
from tepid_models import build_components
from tepid_sector import fixed_parity_basis, select_bkc_reference_states
import replay


EXPECTED = [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0), (1, 1, 2), (0, 0, 2), (0, 2, 0)]


def forbidden(*args, **kwargs):
    raise AssertionError("An eigensolver was called during reference preparation")


def benchmark_references(H, basis, rank):
    """Independent, small fixed-number spectral check of the agreement range."""
    groups = defaultdict(list)
    for i, state in enumerate(basis):
        groups[sum(state)].append(i)
    levels, candidates = [], {}
    for number, indices in groups.items():
        energies = np.linalg.eigvalsh(H[np.ix_(indices, indices)])
        levels.extend((round(float(e), 10), number, i) for i, e in enumerate(energies))
        candidates[number] = sorted(
            indices, key=lambda i: (float(H[i, i].real), sum(n * n for n in basis[i]), basis[i])
        )
    used = defaultdict(int)
    answer = []
    for _, number, _ in sorted(levels)[:rank]:
        answer.append(basis[candidates[number][used[number]]])
        used[number] += 1
    return answer


def exhaustive_auxiliary(basis, rank, hopping=1.0, chemical_potential=-3.5, periodic=True):
    """Small exhaustive oracle checks the lazy heap and finite-sector capacities."""
    number_max = max(map(sum, basis))
    energies = bkc_free_mode_energies(len(basis[0]), hopping, chemical_potential, periodic=periodic)
    scale = max(energies) or 1.0
    levels = []
    for occupation in product(range(number_max + 1), repeat=len(energies)):
        if sum(occupation) <= number_max:
            energy = sum(n * e for n, e in zip(occupation, energies))
            levels.append((round(energy / scale, 12), sum(occupation), occupation))
    candidates = defaultdict(list)
    for state in basis:
        candidates[sum(state)].append(state)
    for group in candidates.values():
        group.sort(key=lambda s: (sum(n * n for n in s), s))
    used, answer = defaultdict(int), []
    for _, number, _ in sorted(levels):
        if used[number] < len(candidates[number]):
            answer.append(candidates[number][used[number]])
            used[number] += 1
        if len(answer) == rank:
            return answer
    raise AssertionError("Incomplete exhaustive auxiliary oracle")


def main():
    np.testing.assert_allclose(bkc_free_mode_energies(3, 1.0, -3.5), [1.5, 4.5, 4.5], atol=2e-15)
    np.testing.assert_allclose(bkc_free_mode_energies(2, 1.0, -3.5), [2.5, 4.5], atol=2e-15)
    basis = fixed_parity_basis(6, 3, "even")
    for rank in (1, 3, 5, 7):
        result = bkc_auxiliary_free_reference_states(
            basis, rank, hopping=1.0, chemical_potential=-3.5
        )
        assert result == EXPECTED[:rank]
        assert bkc_auxiliary_free_reference_states(
            basis, rank, hopping=7.0, chemical_potential=-24.5
        ) == result
    for sites, cutoff, parity, periodic in ((3, 2, "even", True), (3, 3, "odd", True), (2, 3, "even", True), (3, 3, "even", False)):
        small = fixed_parity_basis(cutoff, sites, parity)
        actual = bkc_auxiliary_free_reference_states(
            small, len(small), hopping=1.0, chemical_potential=-3.5, periodic=periodic
        )
        assert actual == exhaustive_auxiliary(small, len(small), periodic=periodic)
        assert set(actual) == set(small)
    for bad_basis, rank, hopping, mu in (
        ([], 1, 1.0, -3.5),
        ([(0, 0, 0), (0, 0, 0)], 1, 1.0, -3.5),
        ([(0, 0, 0), (0, 0, 1)], 1, 1.0, -3.5),
        (basis, True, 1.0, -3.5),
        (basis, 1, 1.0, 0.0),
        (basis, 1, float("nan"), -3.5),
    ):
        try:
            bkc_auxiliary_free_reference_states(bad_basis, rank, hopping=hopping, chemical_potential=mu)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid auxiliary input was accepted")

    # These are bounded mathematical checks, not a selector fallback.
    benchmark_interactions = [-0.01, -0.2, -0.5, -1.0, -1.49]
    for interaction in benchmark_interactions:
        obj = build_components("bkc_kerr", dict(kerr_interaction=interaction), 7)
        assert benchmark_references(np.asarray(obj.hamiltonian), list(obj.simulation_basis_states), 7) == EXPECTED

    import model
    from layout import tasks, strategies

    checks = {}
    with ExitStack() as stack:
        for module, name in ((np.linalg, "eigvalsh"), (np.linalg, "eigh"),
                             (scipy.linalg, "eigvalsh"), (scipy.linalg, "eigh"),
                             (scipy.linalg, "eigh_tridiagonal"),
                             (jnp.linalg, "eigvalsh"), (jnp.linalg, "eigh")):
            stack.enter_context(patch.object(module, name, forbidden))
        # A sentinel instead of H proves the free selector does not inspect it.
        for strategy in ("auxiliary_free", "occupation_aware"):
            assert select_bkc_reference_states(
                object(), basis, 7, strategy, hopping=1.0, chemical_potential=-3.5
            ) == EXPECTED
        for interaction in (-0.5, -1.0):
            obj = build_components("bkc_kerr", dict(kerr_interaction=interaction), 7)
            assert list(obj.c_states) == EXPECTED
            assert obj.metadata["reference_selection"] == "auxiliary_free"
            task = next(t for t in tasks().values()
                        if t["rank"] == 7 and t["name"] == ("bkc_kerr_um05" if interaction == -0.5 else "bkc_kerr_um10"))
            opt = model.optimizer(task, strategies[0], lambda state: None)
            _, weight_strategy, probabilities, _ = opt._initialize_diagonal_boltzmann_weights(
                np.zeros(6), np.empty(0), preserve_supplied_parameters=False
            )
            diagonal = np.diag(np.asarray(opt.H)).real[np.asarray(opt.c_indices)]
            u = -interaction
            np.testing.assert_allclose(diagonal, [0, 7, 7, 7, 14 + u, 7 + u, 7 + u], atol=1e-14)
            expected = np.exp(-task["beta"] * diagonal)
            expected /= expected.sum()
            np.testing.assert_allclose(probabilities, expected, rtol=2e-14, atol=1e-15)
            assert weight_strategy == "diagonal_boltzmann"
            checks[str(interaction)] = dict(diagonal_energies=diagonal.tolist(),
                beta=task["beta"], probabilities=probabilities.tolist())
    print("Analytical allocation and physical probabilities checked with eigensolvers forbidden.", flush=True)

    records, config = replay.replay_inputs()
    records = [r for r in records if r["model"] == "bkc_kerr"]
    assert len(records) == 36
    cache, residuals = {}, []
    for record in records:
        name, rank = record["scan"], record["rank"]
        if name not in cache:
            params = config["grid"][name]["parameters"]
            obj = build_components("bkc_kerr", params, 7)
            positions = {tuple(s): i for i, s in enumerate(obj.simulation_basis_states)}
            refs = [positions[tuple(s)] for s in obj.c_states]
            H, reconstruct = replay.prepare_replay("bkc_kerr", params)
            energies, vectors = np.linalg.eigh(H)
            cache[name] = refs, H, reconstruct, energies, vectors
        refs, H, reconstruct, energies, vectors = cache[name]
        assert refs[:rank] == record["final"]["refs"], record["cell"]
        final = dict(record["final"], refs=refs[:rank])
        state = reconstruct(final)
        measured = replay.measure(record, state, H, energies, vectors)
        residuals.append(abs(measured["free_energy"] - final["F"]))
    report = dict(reference_selection="auxiliary_free", references=EXPECTED,
        benchmark_interactions=benchmark_interactions,
        eigensolvers_forbidden_during_preparation=True, physical_initialization=checks,
        replayed_selected_circuits=len(records), maximum_free_energy_residual=max(residuals))
    out = ROOT / "build/checks/bkc_references.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print("Replayed all 36 selected BKC circuits; maximum |delta F| = {:.3e}.".format(max(residuals)), flush=True)


if __name__ == "__main__":
    main()
