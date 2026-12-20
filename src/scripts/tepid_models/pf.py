"""Spin/parity-preserving H2 Pauli--Fierz finite-photon components."""

from __future__ import annotations

from tepid_pauli_fierz import (
    PF_GATE_COSTS,
    PF_NATIVE_COST_CONVENTION,
    pauli_fierz_model,
    pf_gate_pool,
    pf_global_gate_builders,
    pf_rescue_block,
    reference_indices,
)

from .base import ModelComponents, checked_rank


DEFAULTS = dict(rank=3, beta=1.0, photon_cutoff=16, coupling=0.25, omega=1.0)


def build(params: dict, rank: int) -> ModelComponents:
    cutoff = int(params["photon_cutoff"])
    if cutoff < 1:
        raise ValueError("PF photon cutoff must be positive.")
    hamiltonian, labels = pauli_fierz_model(
        cutoff, coupling=params["coupling"], omega=params["omega"]
    )
    rank = checked_rank(rank, len(labels))
    references = reference_indices(cutoff, rank, params["omega"])
    pool = pf_gate_pool()
    block = pf_rescue_block()
    return ModelComponents(
        name="pf",
        family="hybrid",
        default_max_gates=None,
        hamiltonian=hamiltonian,
        cutoff_N=len(labels) - 1,
        num_sites=1,
        c_states=[(index,) for index in references],
        gate_pool=pool,
        fallback_block=block,
        global_gate_builders=pf_global_gate_builders(cutoff),
        gate_native_costs=PF_GATE_COSTS,
        metadata=dict(
            model="pf",
            photon_cutoff=cutoff,
            distance_angstrom=0.74,
            electronic_basis="STO-3G",
            coupling=params["coupling"],
            omega=params["omega"],
            sector_dimension=len(labels),
            electron_number=2,
            Sz=0,
            includes_triplet=True,
            reference_indices=list(references),
            reference_labels=[labels[index] for index in references],
            reference_selection="analytic_spin_adapted_uncoupled_diagonal_energy",
            native_cost_convention=PF_NATIVE_COST_CONVENTION,
        ),
    )
