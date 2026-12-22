"""Even-parity bosonic Kitaev chain with on-site Kerr interaction."""

from __future__ import annotations

from bkc_references import (
    ENERGY_TIE_DIGITS,
    bkc_free_mode_energies,
    canonical_bkc_reference_selection,
)
from gate_pools import generate_gate_pool_BKC_all_to_all, nearest_neighbor_pairs
from tepid_ho_hamiltonian import bosonic_kitaev_hamiltonian
from tepid_sector import (
    fixed_parity_basis,
    restrict_matrix_to_fock_basis,
    select_bkc_reference_states,
)

from .base import ModelComponents, checked_rank


DEFAULTS = dict(
    rank=3,
    beta=1.0,
    num_sites=3,
    cutoff_N=5,
    J=1.0,
    pairing=0.5,
    mu=-3.5,
    kerr_interaction=-0.5,
    periodic=True,
    parity="even",
    reference_selection="auxiliary_free",
)


def build_hamiltonian(params: dict):
    """Return the hard-wall Hamiltonian restricted to the requested parity."""
    sites, cutoff = int(params["num_sites"]), int(params["cutoff_N"]) + 1
    if sites < 2 or cutoff < 1:
        raise ValueError("BKC requires at least two sites and a positive cutoff.")
    parity = params["parity"]
    if parity not in {"even", "odd"}:
        raise ValueError("parity must be 'even' or 'odd'.")
    periodic = bool(params["periodic"])
    basis = fixed_parity_basis(cutoff, sites, parity=parity)
    full = bosonic_kitaev_hamiltonian(
        cutoff,
        sites,
        hopping=params["J"],
        pairing=params["pairing"],
        chemical_potential=params["mu"],
        kerr_interaction=params["kerr_interaction"],
        periodic=periodic,
    )
    hamiltonian = restrict_matrix_to_fock_basis(full, basis, cutoff)
    return hamiltonian, basis


def build_gate_pool(params: dict):
    return generate_gate_pool_BKC_all_to_all(int(params["num_sites"]), include_kerr=True)


def build_rescue_block(params: dict, pool=None):
    """Nearest-neighbor S2U and BSU gates followed by local Kerr and phase gates."""
    if pool is None:
        pool = build_gate_pool(params)
    sites = int(params["num_sites"])
    periodic = bool(params["periodic"])
    lookup = {(name, tuple(sorted(targets))): gate for gate in pool for name, targets, _ in [gate]}
    bonds = nearest_neighbor_pairs(sites, periodic=periodic)
    block = [lookup[("S2U", tuple(sorted(pair)))] for pair in bonds]
    block.extend(lookup[("BSU", tuple(sorted(pair)))] for pair in bonds)
    block.extend(lookup[("K", (site,))] for site in range(sites))
    block.extend(lookup[("R", (site,))] for site in range(sites))
    return block


def build(params: dict, rank: int) -> ModelComponents:
    sites, cutoff = int(params["num_sites"]), int(params["cutoff_N"]) + 1
    parity = params["parity"]
    periodic = bool(params["periodic"])
    hamiltonian, basis = build_hamiltonian(params)
    rank = checked_rank(rank, len(basis))
    reference_selection = canonical_bkc_reference_selection(params["reference_selection"])
    references = select_bkc_reference_states(
        hamiltonian, basis, rank, reference_selection,
        hopping=params["J"], chemical_potential=params["mu"], periodic=periodic,
    )
    pool = build_gate_pool(params)
    block = build_rescue_block(params, pool)
    name = "bkc_kerr"
    return ModelComponents(
        name=name,
        family="bosonic",
        default_max_gates=None,
        hamiltonian=hamiltonian,
        cutoff_N=cutoff - 1,
        num_sites=sites,
        c_states=references,
        simulation_basis_states=basis,
        gate_pool=pool,
        fallback_block=block,
        metadata=dict(
            model=name,
            num_sites=sites,
            local_cutoff=cutoff,
            sector_dimension=len(basis),
            global_number_parity=parity,
            J=params["J"],
            pairing=params["pairing"],
            mu=params["mu"],
            kerr_interaction=(params["kerr_interaction"]),
            periodic=periodic,
            reference_selection=reference_selection,
            reference_allocation=(
                dict(
                    auxiliary_pairing=0.0,
                    auxiliary_kerr_interaction=0.0,
                    mode_energies=bkc_free_mode_energies(
                        sites, params["J"], params["mu"], periodic=periodic
                    ),
                    energy_tie_scaled_decimals=ENERGY_TIE_DIGITS,
                    level_tie_break="smaller_total_number",
                    fock_order="sum_squared_occupations_then_lexicographic",
                    selected_particle_numbers=[sum(state) for state in references],
                    initial_weights="physical_hamiltonian_diagonal_boltzmann",
                )
                if reference_selection == "auxiliary_free" else None
            ),
        ),
    )
