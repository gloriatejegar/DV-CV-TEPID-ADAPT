"""Discrete reference selection using measured branch energies only."""
from __future__ import annotations

import numpy as np


def thermal_weights_and_free_energy(energies, beta):
    energies = np.asarray(energies, dtype=float)
    if energies.ndim != 1 or not energies.size or not np.all(np.isfinite(energies)):
        raise ValueError("Require a nonempty finite energy vector.")
    if not np.isfinite(beta) or beta <= 0:
        raise ValueError("Require positive finite beta.")
    shifted = np.exp(-beta * (energies - energies.min()))
    z = shifted.sum()
    return shifted / z, float(energies.min() - np.log(z) / beta)


def select_references(branch_energies, references, beta, *, tolerance=1e-12):
    """Propose the optimal size-m subset at fixed U, without spectral targets.

    Input energies are <c|U^dagger H U|c>, one per candidate configuration.
    Keep surviving references in their existing branch slots. Replace only
    removed branches. Reject numerical ties, including degenerate boundaries.
    """
    energies = np.asarray(branch_energies, dtype=float)
    thermal_weights_and_free_energy(energies, beta)
    refs = tuple(int(i) for i in references)
    if not refs or len(set(refs)) != len(refs) or min(refs) < 0 or max(refs) >= len(energies):
        raise ValueError("References must be nonempty, unique valid indices.")
    if tolerance < 0 or not np.isfinite(tolerance):
        raise ValueError("Invalid selection tolerance.")
    old_weights, old_f = thermal_weights_and_free_energy(energies[list(refs)], beta)
    # Prefer incumbent branches at exactly tied energies.
    incumbent = set(refs)
    ranked = sorted(range(len(energies)), key=lambda i: (energies[i], i not in incumbent, i))
    selected = set(ranked[:len(refs)])
    additions = iter(i for i in ranked[:len(refs)] if i not in incumbent)
    proposed = tuple(i if i in selected else next(additions) for i in refs)
    weights, new_f = thermal_weights_and_free_energy(energies[list(proposed)], beta)
    accepted = set(proposed) != incumbent and new_f < old_f - tolerance
    return dict(references=list(proposed if accepted else refs),
                probabilities=(weights if accepted else old_weights).tolist(),
                accepted=accepted, old_profiled_free_energy=old_f,
                proposed_profiled_free_energy=new_f,
                accepted_profiled_free_energy=new_f if accepted else old_f,
                removed=sorted(incumbent-selected) if accepted else [],
                added=sorted(selected-incumbent) if accepted else [],
                measured_branch_count=len(energies),
                criterion="physical_free_energy_from_diagonal_branch_expectations")
