"""Compare five-gate screening with direct gradient selection (Fig. 2)."""

import argparse
import csv
from pathlib import Path

from layout import tasks
from model import optimizer


class ObservationComplete(Exception):
    """Stop at a saved boundary before the final BFGS pass."""


def trajectory(policy):
    task = dict(tasks()["bh_lambda_p3_b2_m3"], cap=180)
    ref = task["reference"]
    fm = ref["rank_m_free_energy"]
    target = 0.01 * (fm - ref["full_free_energy"])
    rows = []

    def save(state):
        if state.get("restart_boundary") not in {
            "before_adapt_decision",
            "before_final_optimization",
        }:
            return
        n = state["num_gates"]
        f = state["free_energy"]
        rows.append((policy, n, f, f - fm, target))
        if policy == "gradient_only" and n >= 60:
            raise ObservationComplete

    opt = optimizer(task, "fresh_start", save)
    opt.adapt_iters = 180
    if policy == "gradient_only":
        opt.candidate_selection_policy = policy
        opt.candidate_screening_scope = "none"
        opt.lookahead_top_k = 1
    try:
        result = opt.run()
        rows.append(
            (policy, result.num_adapt_gates, result.free_energy, result.free_energy - fm, target)
        )
    except ObservationComplete:
        rows.append(rows[-1])
    return rows


def replay_trace(policy):
    """Evaluate every saved gate boundary, retaining repeated lengths after a rescue."""
    import numpy as np
    import json
    from replay import DATA, prepare_replay, thermal
    from layout import grid
    from model import mu

    spec = grid["bh_lambda_p3"]
    beta = spec["betas"][2]
    h, build = prepare_replay(spec["model"], spec["parameters"])
    e = np.linalg.eigvalsh(h)
    fm = thermal(e[:3], beta)[1]
    threshold = 0.01 * (fm - thermal(e, beta)[1])
    traces = json.loads((DATA / "screening_states.json").read_bytes())
    for state in traces[policy]:
        states = build(dict(state, refs=[0, 1, 2]))
        np.testing.assert_allclose(states.conj().T @ states, np.eye(3), atol=1e-10, rtol=0)
        weights = mu(np.asarray(state["weight_params"]))
        energy = np.sum(states.conj() * (h @ states), axis=0).real @ weights
        p = weights[weights > 0]
        free = energy + (p @ np.log(p)) / beta
        yield policy, len(state["selected_gates"]), free, free - fm, threshold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--optimize", action="store_true", help="Repeat both searches from empty circuits"
    )
    args = parser.parse_args()
    folder = args.out
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / "screening.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["policy", "gates", "free_energy", "delta_F_opt", "rank_target"])
        for policy in ("top_k_only", "gradient_only"):
            rows = trajectory(policy) if args.optimize else list(replay_trace(policy))
            writer.writerows(rows)
            print(rows[-1], flush=True)


if __name__ == "__main__":
    main()
