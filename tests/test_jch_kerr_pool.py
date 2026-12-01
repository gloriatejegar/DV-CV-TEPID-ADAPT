"""Independent full-space checks for the fixed-charge JCH implementation."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'code/core'), str(ROOT/'code/models')]

from types import SimpleNamespace
from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm

from run_tepid_jc import build_jch_optimizer
from tepid_jaynes_cummings import (
    jch_sector_basis, jch_pool_generators, jch_gate_pool, jch_global_gate_builders,
    jch_rescue_block, jaynes_cummings_hubbard_hamiltonian,
)

jax.config.update("jax_enable_x64", True)


def args(**overrides):
    values = dict(model="jch", num_sites=1, total_excitation=1, cutoff_N=1,
                  J=0.1, delta=2.0, g=1.0, m=1, beta=1.0, seed=42,
                  max_adapt_gates=2, adapt_iters=2, adapt_top_k=5,
                  candidate_maxiter=30, bfgs_maxiter=100, initial_weight_strategy="diagonal_boltzmann",
                  include_blue_sideband=False, include_carrier=False)
    values.update(overrides)
    return SimpleNamespace(**values)


def full_model(D=3, hopping=0.1, detuning=2.0):
    a = np.diag(np.sqrt(np.arange(1, D)), 1)
    raising = np.array([[0.0, 0.0], [1.0, 0.0]])
    identity = (np.eye(D), np.eye(D), np.eye(2), np.eye(2))
    def embed(op, site):
        factors = list(identity)
        factors[site] = op
        result = factors[0]
        for factor in factors[1:]:
            result = np.kron(result, factor)
        return result
    photons = [embed(a, i) for i in range(2)]
    spins = [embed(raising, i + 2) for i in range(2)]
    numbers = [x.T @ x for x in photons]
    excited = [x @ x.T for x in spins]
    charge = sum(numbers) + sum(excited)
    exchanges = [photons[i] @ spins[i] for i in range(2)]
    H = detuning * sum(excited) + sum(x + x.T for x in exchanges)
    H -= hopping * (photons[0].T @ photons[1] + photons[1].T @ photons[0])
    basis = tuple(product(range(D), range(D), range(2), range(2)))
    return H, charge, basis, numbers, exchanges


def test_complete_sector_and_nested_references():
    basis = jch_sector_basis(3, 4, 5)
    assert len(basis) == len(set(basis)) == 66
    assert basis == jch_sector_basis(3, 4, 6)
    assert all(sum(label) == 4 for label in basis)
    for detuning in (0, 2):
        _, small = build_jch_optimizer(args(num_sites=3, total_excitation=4, cutoff_N=4,
                                             m=5, delta=detuning))
        _, large = build_jch_optimizer(args(num_sites=3, total_excitation=4, cutoff_N=4,
                                             m=9, delta=detuning))
        assert small["reference_indices"] == large["reference_indices"][:5]
        assert small["max_adapt_gates"] == 2


@pytest.mark.parametrize("hopping,detuning", [(0.1, 0), (1.5, 0), (0.1, 2), (1.5, 2)])
def test_independent_hamiltonian_and_conservation(hopping, detuning):
    H, Q, full_basis, numbers, exchanges = full_model(hopping=hopping, detuning=detuning)
    reduced, basis = jaynes_cummings_hubbard_hamiltonian(
        2, 2, 3, hopping=hopping, detuning=detuning)
    indices = [full_basis.index(label) for label in basis]
    assert np.allclose(H @ Q, Q @ H, atol=1e-13)
    assert np.allclose(reduced, H[np.ix_(indices, indices)], atol=1e-13)
    shifted, _ = jaynes_cummings_hubbard_hamiltonian(
        2, 2, 3, hopping=hopping, detuning=detuning, cavity_frequency=10)
    assert np.allclose(shifted - reduced, 20 * np.eye(len(basis)))
    parity = np.diag((-1.0) ** np.rint(np.diag(sum(numbers))))
    red = exchanges[0] + exchanges[0].T
    assert np.linalg.norm(red @ parity - parity @ red) > 0.5


@pytest.mark.parametrize("cutoff,charge,dimension", ((4, 3, 38), (4, 4, 63), (5, 4, 66)))
def test_pool_gates_and_derivatives_match_exponentials(cutoff, charge, dimension):
    generators = jch_pool_generators(3, charge, cutoff)
    builders = jch_global_gate_builders(3, charge, cutoff)
    pool = jch_gate_pool(3, charge, cutoff)
    assert len(pool) == 24
    block = jch_rescue_block(3, charge, cutoff)
    assert len(block) == 12
    assert {entry[0] for entry in block} <= {entry[0] for entry in pool}
    assert [x[0] for x in block[:3]] == ["JCHBSX_0_1", "JCHBSX_1_2", "JCHBSX_0_2"]
    for name, generator in generators.items():
        unitary, derivative = jax.jvp(builders[name], (jnp.array([0.137]),),
                                      (jnp.array([1.0]),))
        assert np.allclose(unitary, expm(-1j * 0.137 * generator), atol=2e-12)
        assert np.allclose(unitary.conj().T @ unitary, np.eye(dimension), atol=2e-12)
        assert np.allclose(derivative, -1j * generator @ unitary, atol=2e-12)


def test_kerr_generators_match_independent_full_space_operators():
    _, _, full_basis, numbers, _ = full_model()
    basis = jch_sector_basis(2, 2, 3)
    indices = [full_basis.index(label) for label in basis]
    operators = jch_pool_generators(2, 2, 3)
    for site in range(2):
        expected = numbers[site] @ numbers[site]
        assert np.allclose(operators[f"JCHK_{site}"], expected[np.ix_(indices, indices)])
    expected = numbers[0] @ numbers[1]
    assert np.allclose(operators["JCHCK_0_1"], expected[np.ix_(indices, indices)])
    assert all(entry[2] == 1 for entry in jch_gate_pool(2, 2, 3))


def test_d4_is_hard_wall_projection_of_complete_q4_sector():
    complete, full_basis = jaynes_cummings_hubbard_hamiltonian(3, 4, 5)
    truncated, basis = jaynes_cummings_hubbard_hamiltonian(3, 4, 4)
    assert len(basis) == 63
    omitted = set(full_basis) - set(basis)
    assert omitted == {(4, 0, 0, 0, 0, 0), (0, 4, 0, 0, 0, 0), (0, 0, 4, 0, 0, 0)}
    indices = [full_basis.index(label) for label in basis]
    assert np.allclose(truncated, np.asarray(complete)[np.ix_(indices, indices)])
    assert all(sum(label) == 4 and max(label[:3]) < 4 for label in basis)


def test_all_pool_operators_conserve_charge_in_full_space():
    _, Q, basis, _, _ = full_model()
    names = jch_pool_generators(2, 2, 3).keys()
    for name in names:
        operator = np.zeros_like(Q, dtype=complex)
        for q in range(7):
            block_basis = jch_sector_basis(2, q, 3)
            indices = [basis.index(label) for label in block_basis]
            operator[np.ix_(indices, indices)] = jch_pool_generators(2, q, 3)[name]
        assert np.allclose(operator @ Q, Q @ operator, atol=1e-13)
        unitary = expm(-1j * 0.137 * operator)
        assert np.allclose(unitary @ Q, Q @ unitary, atol=1e-13)


def test_serial_and_parallel_starts_have_same_optimization():
    results = []
    for workers in (1, 4):
        optimizer, _ = build_jch_optimizer(
            args(), candidate_restart_workers=workers, progress_rescue=False)
        results.append(optimizer.run())
    assert results[0].selected_gates == results[1].selected_gates
    assert results[0].free_energy == pytest.approx(results[1].free_energy, abs=1e-10)
    assert results[0].free_energy == pytest.approx(1 - np.sqrt(2), abs=1e-8)


def test_symmetry_breaking_options_are_rejected():
    with pytest.raises(ValueError):
        build_jch_optimizer(args(include_blue_sideband=True))


@pytest.mark.parametrize("case", range(4))
def test_new_pool_identity_is_explicit(case):
    from jaynes_cummings_hubbard import Study, UNCAPPED_SCHEMA
    identity = Study(case=case).identity("test-revision")
    assert identity["schema"] == UNCAPPED_SCHEMA
    assert identity["gate_pool_version"] == "fixed_q_kerr_cross_kerr_v1"
    assert len(identity["gate_pool"]) == 24
    assert {f"JCHK_{i}" for i in range(3)} <= set(identity["gate_pool"])
    assert {"JCHCK_0_1", "JCHCK_0_2", "JCHCK_1_2"} <= set(identity["gate_pool"])
    assert set(identity["gate_native_costs"].values()) == {1}
