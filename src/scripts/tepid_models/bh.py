"""Canonical Bose--Hubbard components in the complete fixed-number sector."""

from __future__ import annotations

from gate_pools import generate_gate_pool_BH_canonical
from tepid_sector import bose_hubbard_sector_hamiltonian

from .base import ModelComponents, checked_rank


DEFAULTS = dict(
    rank=3,
    beta=1.0,
    num_sites=3,
    num_bosons=9,
    J=1.0,
    U=-4.0 / 9.0,
    mu=0.0,
    periodic=True,
    hamiltonian_storage="dense",
)


def build_hamiltonian(params: dict):
    """Return the exact fixed-``N_B`` Hamiltonian and canonical basis."""
    sites, bosons = int(params["num_sites"]), int(params["num_bosons"])
    if sites < 1 or bosons < 0:
        raise ValueError("BH requires a positive site count and nonnegative N_B.")
    return bose_hubbard_sector_hamiltonian(
        bosons,
        sites,
        cutoff=bosons + 1,
        hopping=params["J"],
        interaction=params["U"],
        chemical_potential=params["mu"],
        periodic=bool(params["periodic"]),
        storage=params["hamiltonian_storage"],
    )


def build_gate_pool(params: dict):
    return generate_gate_pool_BH_canonical(
        int(params["num_sites"]), periodic=bool(params["periodic"])
    )


def build_rescue_block(params: dict, pool=None):
    """Kerr per site followed by beam splitting on Hamiltonian bonds."""
    if pool is None:
        pool = build_gate_pool(params)
    block = [gate for gate in pool if gate[0] == "K"] + [gate for gate in pool if gate[0] == "BS"]
    return block if len(block) > 1 else None


def build(params: dict, rank: int) -> ModelComponents:
    sites, bosons = int(params["num_sites"]), int(params["num_bosons"])
    periodic = bool(params["periodic"])
    hamiltonian, basis = build_hamiltonian(params)
    rank = checked_rank(rank, len(basis))
    pool = build_gate_pool(params)
    block = build_rescue_block(params, pool)
    return ModelComponents(
        name="bh",
        family="bosonic",
        default_max_gates=None,
        hamiltonian=hamiltonian,
        cutoff_N=bosons,
        num_sites=sites,
        c_states=basis[:rank],
        simulation_basis_states=basis,
        gate_pool=pool,
        fallback_block=block,
        metadata=dict(
            model="bh",
            num_sites=sites,
            num_bosons=bosons,
            sector_dimension=len(basis),
            complete_fixed_number_sector=True,
            J=params["J"],
            U=params["U"],
            mu=params["mu"],
            Lambda_BH=(bosons * params["U"] / params["J"] if params["J"] != 0 else None),
            periodic=periodic,
            hamiltonian_storage=params["hamiltonian_storage"],
            reference_selection="canonical_sector_prefix",
        ),
    )
