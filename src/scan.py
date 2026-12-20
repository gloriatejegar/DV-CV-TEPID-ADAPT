"""Run one parameter grid in dependency order, saving each completed candidate."""

import argparse
import json
from pathlib import Path

from layout import grid, tasks
from model import optimizer, start
from tepid_continuation import reported_state_from_result, json_adapt_snapshot


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, default=lambda x: x.tolist(), allow_nan=False) + "\n")
    tmp.replace(path)


def run_candidate(task, strategy, parent):
    seed = None

    def save(state):
        nonlocal seed
        if state.get("restart_boundary") not in {
            "before_adapt_decision",
            "before_final_optimization",
        }:
            return
        step = state["adapt_iteration"]
        if step > 10 or (seed is not None and seed["adapt_iteration"] >= step):
            return
        seed = json_adapt_snapshot(state)
        restart = seed.pop("optimizer_restart_state", {})
        seed["refs"] = list(map(int, restart.get("pf_reference_indices", opt.c_indices)))

    opt = optimizer(task, strategy, save)
    result = opt.run(**start(opt, task, strategy, parent)).to_dict()
    final = reported_state_from_result(result)
    final["refs"] = list(map(int, result["c_indices"]))
    gap = result["free_energy"] - task["reference"]["rank_m_free_energy"]
    threshold = result["rank_error_stop_threshold"]
    passed = gap <= threshold
    if final["adapt_iteration"] < 10:
        # Extend a separate copy. The reported variational state stays frozen.
        seed = final.copy()
        if passed:
            restart = opt.optimizer_restart_state()
            restart.pop("pending_stopping_reason", None)
            snapshot = dict(final, optimizer_restart_state=restart)
            opt = optimizer(task, strategy, save, tail=10 - final["adapt_iteration"])
            opt.run(**start(opt, task, strategy, snapshot, resume=True))
    if seed is None:
        raise ValueError(f"No continuation checkpoint for {task['cell']}")
    return dict(
        cell=task["cell"],
        task=task,
        strategy=strategy,
        passed=passed,
        gap=gap,
        threshold=threshold,
        stop=result["stopping_reason"],
        final=final,
        continuation=seed,
        mu=result["mu"],
        rescue=result["progress_rescue_history"],
    )


def select(rows):
    passed = [a for a in rows if a["passed"]]
    if passed:
        return min(passed, key=lambda a: (a["final"]["num_gates"], a["final"]["free_energy"]))
    return min(rows, key=lambda a: a["final"]["free_energy"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scan", choices=[*grid, "all"])
    parser.add_argument("--out", type=Path, default=Path("build/scans"))
    parser.add_argument("--through", help="Stop after this cell, e.g. bh_lambda_m3_b0_m5")
    args = parser.parse_args()
    work = [t for t in tasks().values() if args.scan in ("all", t["name"])]
    if args.through and args.through not in {t["cell"] for t in work}:
        parser.error("--through must belong to this scan")
    winners = {}
    for task in work:
        key = task["cell"]
        folder = args.out / task["name"] / key
        folder.mkdir(parents=True, exist_ok=True)
        rows = []
        for strategy, parent in task["parents"].items():
            path = folder / (strategy + ".json")
            if not path.exists():
                source = winners[parent]["continuation"] if parent else None
                row = run_candidate(task, strategy, source)
                write(path, row)
            row = json.loads(path.read_bytes())
            if row["task"] != task or row["strategy"] != strategy:
                raise ValueError(
                    f"Different scan settings in {path}. Choose a new --out directory."
                )
            rows.append(row)
        winner = winners[key] = select(rows)
        write(folder / "selected.json", winner)
        print(key, winner["strategy"], winner["final"]["num_gates"], winner["gap"], flush=True)
        if key == args.through:
            break


if __name__ == "__main__":
    main()
