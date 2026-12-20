"""Spin- and inversion-symmetric H2/STO-3G Pauli--Fierz production backend.

Atomic units; photon occupations 0,...,D-1. The four electronic coordinates
are analytically prepared g2, open singlet, open triplet, u2, not interacting
target eigenvectors. The full Ne=2,Sz=0 sector is retained, including both
combined inversion/photon parities and the Sz=0 triplet.
"""

from functools import lru_cache
from itertools import product

import jax.numpy as jnp
import numpy as np

from tepid_ho_ansatz import GATE_REGISTRY
from tepid_ho_optimization import TEPIDGenericAdaptOptimizer

# Phase-fixed integrals at R=0.74 Angstrom, Appendix B.
H1 = np.diag([-1.253309786646, -0.475068848772])
ENUC = 0.715104339081
DIPOLE = np.array([[0.0, 0.930556331349], [0.930556331349, 0.0]])


def fermion_annihilators():
    answer = []
    for mode in range(4):
        op = np.zeros((16, 16))
        mask = 1 << (3 - mode)
        for col in range(16):
            if col & mask:
                op[col ^ mask, col] = (-1.0) ** (col >> (4 - mode)).bit_count()
        answer.append(op)
    return answer


def electronic_matrices():
    a = fermion_annihilators()
    eri = np.zeros((2, 2, 2, 2))
    eri[0, 0, 0, 0], eri[1, 1, 1, 1] = 0.674755926814, 0.697651504490
    eri[0, 0, 1, 1] = eri[1, 1, 0, 0] = 0.663711401351
    for p, q, r, s in product(range(2), repeat=4):
        if p != q and r != s:
            eri[p, q, r, s] = 0.181210462015
    excitations = [
        [sum(a[2 * p + i].T @ a[2 * q + i] for i in range(2)) for q in range(2)] for p in range(2)
    ]
    h = ENUC * np.eye(16)
    d = np.zeros((16, 16))
    for p, q in product(range(2), repeat=2):
        h += H1[p, q] * excitations[p][q]
        d += DIPOLE[p, q] * excitations[p][q]
    for p, q, r, s, spin, tau in product(range(2), repeat=6):
        h += (
            0.5
            * eri[p, q, r, s]
            * (a[2 * p + spin].T @ a[2 * r + tau].T @ a[2 * s + tau] @ a[2 * q + spin])
        )
    return h, d


@lru_cache(maxsize=1)
def electronic_operators():
    a = fermion_annihilators()
    e = np.eye(16)
    basis = np.column_stack(
        (e[:, 12], (e[:, 9] - e[:, 6]) / np.sqrt(2), (e[:, 9] + e[:, 6]) / np.sqrt(2), e[:, 3])
    )
    h, d = electronic_matrices()
    t = sum(a[2 + i].T @ a[i] for i in range(2))
    pair = a[2].T @ a[3].T @ a[1] @ a[0]
    nu = sum(a[i].T @ a[i] for i in (2, 3))
    return dict(
        embedding=basis,
        electronic=basis.T @ h @ basis,
        dipole=basis.T @ d @ basis,
        dipole_square=basis.T @ (d @ d) @ basis,
        T=basis.T @ t @ basis,
        P=basis.T @ pair @ basis,
        Nu=basis.T @ nu @ basis,
        s2=np.diag([0.0, 0.0, 2.0, 0.0]),
        inversion=np.diag([1.0, -1.0, -1.0, 1.0]),
    )


@lru_cache(maxsize=16)
def pauli_fierz_model(cutoff=16, coupling=0.25, omega=1.0):
    if int(cutoff) != cutoff or cutoff < 3 or omega <= 0 or not np.isfinite(coupling + omega):
        raise ValueError("Require finite coupling, positive omega and integer D>=3.")
    op = electronic_operators()
    photon = np.diag(np.sqrt(np.arange(1, cutoff)), 1)
    h = (
        np.kron(op["electronic"] + 0.5 * coupling**2 * op["dipole_square"], np.eye(cutoff))
        + omega * np.kron(np.eye(4), np.diag(np.arange(cutoff)))
        - coupling * np.sqrt(omega / 2) * np.kron(op["dipole"], photon + photon.T)
    )
    labels = tuple(
        (name, n) for name in ("g2", "open_singlet", "open_triplet", "u2") for n in range(cutoff)
    )
    return h, labels


def symmetry_operators(cutoff):
    op = electronic_operators()
    return dict(
        Ne=2 * np.eye(4 * cutoff),
        Sz=np.zeros((4 * cutoff, 4 * cutoff)),
        S2=np.kron(op["s2"], np.eye(cutoff)),
        parity=np.kron(op["inversion"], np.diag((-1.0) ** np.arange(cutoff))),
    )


@lru_cache(maxsize=16)
def pf_generators(cutoff):
    op = electronic_operators()
    t, p, nu = op["T"], op["P"], op["Nu"]
    a = np.diag(np.sqrt(np.arange(1, cutoff)), 1)
    n = np.diag(np.arange(cutoff))
    return dict(
        PFPY=np.kron(p - p.T, np.eye(cutoff)),
        PFPX=-1j * np.kron(p + p.T, np.eye(cutoff)),
        PFNU=-1j * np.kron(nu, np.eye(cutoff)),
        PFN=-1j * np.kron(np.eye(4), n),
        PFK=-1j * np.kron(np.eye(4), n @ n),
        PFSY=0.5 * np.kron(np.eye(4), a @ a - a.T @ a.T),
        PFBQ=np.kron(t + t.T, a.T - a),
        PFAQ=np.kron(t - t.T, a + a.T),
    )


# Declared native set: fermionic Givens/double-excitation rotations, qubit Z,
# mode D/R/S/K and Z-conditioned mode displacements CD_Z. Not CNOT counts.
# BQ: 4 orbital Givens + 4 native CD_Z = 8. AQ adds 4 orbital Z phases
# and 2 mode phases, totaling 14. See docs/pf_benchmark.md.
PF_NATIVE_COST_CONVENTION = "declared_native_fermionic_rotations_CDZ_mode_gates_not_CNOT_counts_v2"
PF_GATE_COSTS = dict(PFPY=1, PFPX=1, PFNU=2, PFN=1, PFK=1, PFSY=1, PFBQ=8, PFAQ=14)
PF_RESCUE_NAMES = ("PFBQ", "PFPY", "PFAQ", "PFN", "PFNU", "PFSY")
PF_NATIVE_BREAKDOWN = {
    "PFPY": {"fermionic_double_excitation": 1},
    "PFPX": {"fermionic_double_excitation": 1},
    "PFNU": {"qubit_Z": 2},
    "PFN": {"mode_R": 1},
    "PFK": {"mode_K": 1},
    "PFSY": {"mode_S": 1},
    "PFBQ": {"fermionic_Givens": 4, "qubit_mode_CD_Z": 4},
    "PFAQ": {"fermionic_Givens": 4, "qubit_mode_CD_Z": 4, "qubit_Z": 4, "mode_R": 2},
}


def native_resource_counts(gates):
    counts = {}
    for gate in gates:
        name = gate.name if hasattr(gate, "name") else gate[0]
        for kind, number in PF_NATIVE_BREAKDOWN[name].items():
            counts[kind] = counts.get(kind, 0) + number
    return counts


def pf_gate_pool():
    for name in PF_GATE_COSTS:
        GATE_REGISTRY.setdefault(name, None)
    return [(name, [0], 1) for name in PF_GATE_COSTS]


def pf_rescue_block():
    pf_gate_pool()
    return [(name, [0], 1) for name in PF_RESCUE_NAMES]


@lru_cache(maxsize=16)
def pf_global_gate_builders(cutoff):
    builders = {}
    for name, generator in pf_generators(cutoff).items():
        values, vectors = np.linalg.eigh(1j * generator)
        values, vectors = jnp.asarray(values), jnp.asarray(vectors)

        def builder(theta, values=values, vectors=vectors):
            return (vectors * jnp.exp(-1j * theta[0] * values)[None, :]) @ vectors.conj().T

        builders[name] = builder
    return builders


def native_compilation(name, theta, cutoff):
    """Constructive declared-native decomposition in application order.

    Each Z-conditioned displacement is one hard-wall-unitary native operation.
    Intermediate rotations need not conserve total spin/inversion; the complete
    pool operation does. Fermionic Givens/double-excitation are native resource
    classes here, not a claim of one CNOT or a hardware-independent count.
    """
    from scipy.linalg import expm

    if name not in ("PFBQ", "PFAQ", "PFNU"):
        return [expm(theta * pf_generators(cutoff)[name])]
    full_a = fermion_annihilators()
    u = electronic_operators()["embedding"]
    z = [u.T @ (np.eye(16) - 2 * a.T @ a) @ u for a in full_a]
    ip = np.eye(cutoff)
    if name == "PFNU":
        # exp(-i theta Nu)=global phase times these two Z rotations;
        # retain the global phase on the first matrix for exact comparison.
        return [
            np.exp(-1j * theta) * np.kron(expm(0.5j * theta * z[2]), ip),
            np.kron(expm(0.5j * theta * z[3]), ip),
        ]
    orbital = [
        u.T @ (full_a[2 + i].T @ full_a[i] - full_a[i].T @ full_a[2 + i]) @ u for i in range(2)
    ]
    r_before = [np.kron(expm(-np.pi / 4 * g), ip) for g in orbital]
    r_after = [np.kron(expm(np.pi / 4 * g), ip) for g in orbital]
    a = np.diag(np.sqrt(np.arange(1, cutoff)), 1)
    n = np.diag(np.arange(cutoff))
    middle = []
    for ze, coefficient in zip(z, (-0.5, -0.5, 0.5, 0.5)):
        # CD_Z(alpha)=exp(alpha Z (a^dagger-a)); do not charge its
        # optional controlled-parity/displacement decomposition as native work.
        middle.append(expm(theta * coefficient * np.kron(ze, a.T - a)))
    if name == "PFBQ":
        return r_before + middle + r_after
    v_before = [np.kron(expm(-0.25j * np.pi * z[i]), ip) for i in (2, 3)]
    v_after = [np.kron(expm(0.25j * np.pi * z[i]), ip) for i in (2, 3)]
    w = np.kron(np.eye(4), expm(0.5j * np.pi * n))
    return v_before + r_before + [w.conj().T] + middle + r_after + v_after + [w]


def reference_indices(cutoff, rank, omega=1.0):
    # Diagonal uncoupled energies, without interacting target vectors/ordering.
    diagonal = np.repeat(np.diag(electronic_operators()["electronic"]), cutoff)
    diagonal = diagonal + omega * np.tile(np.arange(cutoff), 4)
    return tuple(sorted(range(4 * cutoff), key=lambda i: (diagonal[i], i))[:rank])


def build_pf_optimizer(study, item, **overrides):
    h, labels = study.model()
    selection_policy = getattr(study, "candidate_selection_policy", "top_k_only")
    refs = reference_indices(study.photon_cutoff, item["rank"], study.omega)
    settings = dict(
        cutoff_N=len(labels) - 1,
        num_sites=1,
        beta=item["beta"],
        hamiltonian=h,
        m=item["rank"],
        c_states=[(i,) for i in refs],
        gate_pool=pf_gate_pool(),
        global_gate_builders=pf_global_gate_builders(study.photon_cutoff),
        gate_native_costs=PF_GATE_COSTS,
        adapt_iters=study.adapt_iteration_limit,
        max_adapt_gates=study.max_gates,
        grad_threshold=1e-8,
        lookahead_top_k=1 if selection_policy == "gradient_only" else 5,
        candidate_selection_policy=selection_policy,
        lookahead_workers=1,
        candidate_restart_workers=study.restart_workers,
        candidate_maxiter=500,
        candidate_restarts=4,
        candidate_init_amp=0.05,
        bfgs_maxiter=500,
        routine_gate_window=study.routine_gate_window,
        full_reopt_gate_interval=study.full_reopt_gate_interval,
        adaptive_routine_gtol=study.adaptive_routine_gtol,
        cache_routine_prefix=study.cache_routine_prefix,
        near_rank_target_factor=study.near_rank_target_factor,
        seed=42,
        weight_mode="joint_spherical",
        initial_weight_strategy="diagonal_boltzmann",
        exact_compare=True,
        insertion_escape=False,
        nonlinear_block_fallback=True,
        fallback_block=pf_rescue_block(),
        rank_error_stop_ratio=study.eta_rank,
        progress_rescue=True,
        progress_rescue_min_fraction=0.01,
        progress_rescue_target_ratio=study.eta_rank,
        equal_gate_count_rescue=True,
        operator_evolution="materialized",
    )
    settings.update(overrides)
    optimizer = TEPIDGenericAdaptOptimizer(**settings)
    return optimizer, dict(
        model="pauli_fierz_h2",
        distance_angstrom=0.74,
        basis="STO-3G",
        coupling=study.coupling,
        omega=study.omega,
        photon_cutoff=study.photon_cutoff,
        electron_number=2,
        Sz=0,
        includes_triplet=True,
        sector_dimension=len(labels),
        symmetries=["Ne", "Sz", "S2", "combined_electronic_inversion_photon_parity"],
        dipole_self_energy="square_of_finite_orbital_projected_dipole",
        reference_indices=list(refs),
        reference_labels=[labels[i] for i in refs],
        reference_selection="analytic_spin_adapted_uncoupled_diagonal_energy",
        gate_pool=pf_gate_pool(),
        rescue_block=pf_rescue_block(),
        gate_native_costs=PF_GATE_COSTS,
        rescue_native_cost=sum(PF_GATE_COSTS[n] for n in PF_RESCUE_NAMES),
        native_cost_convention=PF_NATIVE_COST_CONVENTION,
        native_resource_breakdown=PF_NATIVE_BREAKDOWN,
        initialization="raw",
        initial_weight_strategy="diagonal_boltzmann",
        routine_gate_window=optimizer.routine_gate_window,
        full_reopt_gate_interval=optimizer.full_reopt_gate_interval,
        adaptive_routine_gtol=optimizer.adaptive_routine_gtol,
        cache_routine_prefix=optimizer.cache_routine_prefix,
        near_rank_target_factor=optimizer.near_rank_target_factor,
        candidate_selection_policy=optimizer.candidate_selection_policy,
        candidate_screening_scope=optimizer.candidate_screening_scope,
    )
