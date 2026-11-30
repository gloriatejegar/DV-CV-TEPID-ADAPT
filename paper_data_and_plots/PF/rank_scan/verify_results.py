"""Validate compact molecular scan records and export the stopping audit."""
import argparse
import json
from pathlib import Path

import numpy as np


def audit(data):
    identity, rows = data["identity"], data["winners"]
    assert identity["absolute_free_energy_floor_Eh"] == 1e-4
    assert identity["eta_rank"] == .1
    assert identity["ranks"] == [3, 5, 7, *range(10, 101, 10)]
    assert identity["photon_cutoff"] == 32
    e = np.asarray(data["eigenvalues"])
    seen, errors = set(), []
    for row in rows:
        key = row["task"]["beta_index"], row["task"]["rank_index"]
        assert key not in seen
        seen.add(key)
        beta, m = row["beta"], row["m"]
        assert beta == identity["betas"][key[0]]
        assert m == identity["ranks"][key[1]]
        assert row["identity"] == identity
        mu = np.asarray(row["mu"])
        branches = np.asarray(row["diagnostics"]["unsorted_branch_energies"])
        assert len(mu) == len(branches) == m
        assert abs(mu.sum()-1) < 1e-10 and np.min(mu) >= 0
        p = np.exp(-beta*(e-e[0]))
        fm = e[0]-np.log(p[:m].sum())/beta
        fg = e[0]-np.log(p.sum())/beta
        rank_p = p[:m]/p[:m].sum()
        em = rank_p @ e[:m]
        sm = beta*(em-fm)
        energy = mu @ branches
        entropy = -np.sum(mu[mu > 0]*np.log(mu[mu > 0]))
        residual = max(abs(energy-row["energy"]), abs(entropy-row["entropy"]),
                       abs(energy-entropy/beta-row["free_energy"]))
        assert residual < 1e-8
        gap = row["free_energy"]-fm
        threshold = max(1e-4, .1*max(0., fm-fg))
        assert gap >= -1e-8
        assert abs(gap-row["circuit_optimization_gap"]) < 1e-9
        assert abs(threshold-row["rank_error_stop_threshold"]) < 1e-9
        assert row["diagnostics"]["met_rank_target"] == (gap <= threshold)
        counts = row["diagnostics"]["native_resource_counts"]
        assert sum(counts.values()) == row["num_adapt_gates"]
        declared = sum(identity["gate_native_costs"][g[0]] for g in row["selected_gates"])
        assert declared == row["num_adapt_gates"]
        assert row["diagnostics"]["gram_error"] < 1e-9
        assert max(row["diagnostics"]["symmetry_leakage_norms"].values()) < 1e-8
        fidelity = row["diagnostics"]["full_gibbs_fidelity"]
        assert 0 <= fidelity <= p[:m].sum()/p.sum()+1e-7
        assert fidelity >= np.exp(-beta*(row["free_energy"]-fg))-1e-7
        errors.append(dict(rank=m, beta_Eh=beta, gates=row["num_adapt_gates"],
            energy_error_to_rank_Eh=float(energy-em), entropy_error_to_rank=float(entropy-sm),
            preparation_free_energy_error_Eh=float(gap), stopping_threshold_Eh=float(threshold),
            thermodynamic_replay_residual=float(residual),
            full_gibbs_fidelity=fidelity,
            rank_gibbs_fidelity=row["diagnostics"]["rank_gibbs_fidelity"]))
    expected = len(identity["ranks"])*len(identity["betas"])
    assert data["complete"] == (len(rows) == expected)
    return dict(finalized=len(rows), expected=expected, complete=data["complete"],
        targets_met=sum(r["diagnostics"]["met_rank_target"] for r in rows),
        max_gate_count=max((r["num_adapt_gates"] for r in rows), default=0),
        replayed_early_endpoints=sum(r.get("recovery", {}).get("action")=="replay_without_optimization" for r in rows),
        max_thermodynamic_residual=max((r["thermodynamic_replay_residual"] for r in errors), default=0),
        rows=errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = audit(json.loads(args.input.read_text()))
    args.output.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}))
