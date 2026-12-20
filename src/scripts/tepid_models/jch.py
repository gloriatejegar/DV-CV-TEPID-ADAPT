"""Fixed-charge Jaynes--Cummings--Hubbard lattice components."""

from __future__ import annotations

from tepid_jaynes_cummings import (
    diagonal_energy_reference_indices,
    jaynes_cummings_hubbard_hamiltonian,
    jch_gate_pool,
    jch_global_gate_builders,
    jch_rescue_block,
)

from .base import ModelComponents, checked_rank


DEFAULTS = dict(
    rank=3,
    beta=1.0,
    num_sites=3,
    total_excitation=3,
    boson_cutoff=4,
    J=0.5,
    delta=0.0,
    g=1.0,
    allow_truncated_sector=False,
)


def build(params: dict, rank: int) -> ModelComponents:
    sites = int(params["num_sites"])
    charge = int(params["total_excitation"])
    cutoff = int(params["boson_cutoff"])
    if sites < 1 or charge < 1 or cutoff < 1:
        raise ValueError("JCH requires positive sites, total excitation and cutoff.")
    if cutoff < charge + 1 and not params["allow_truncated_sector"]:
        raise ValueError("D<Q+1 requires allow_truncated_sector=True for a cutoff control.")
    hamiltonian, basis = jaynes_cummings_hubbard_hamiltonian(
        sites,
        charge,
        cutoff,
        hopping=params["J"],
        detuning=params["delta"],
        coupling=params["g"],
    )
    rank = checked_rank(rank, len(basis))
    references = diagonal_energy_reference_indices(hamiltonian, rank)
    pool = jch_gate_pool(sites, charge, cutoff)
    block = jch_rescue_block(sites, charge, cutoff)
    complete = cutoff >= charge + 1
    return ModelComponents(
        name="jch",
        family="hybrid",
        default_max_gates=None,
        hamiltonian=hamiltonian,
        cutoff_N=len(basis) - 1,
        num_sites=1,
        c_states=[(index,) for index in references],
        gate_pool=pool,
        fallback_block=block,
        global_gate_builders=jch_global_gate_builders(sites, charge, cutoff),
        metadata=dict(
            model="jch",
            num_sites=sites,
            total_excitation=charge,
            boson_cutoff=cutoff,
            sector_dimension=len(basis),
            complete_sector=complete,
            J=params["J"],
            delta=params["delta"],
            g=params["g"],
            periodic=True,
            energy_shift="subtract omega_c*Q",
            reference_indices=list(references),
            reference_labels=[list(basis[index]) for index in references],
            reference_selection="diagonal_energy_balanced_product_ties",
        ),
    )
