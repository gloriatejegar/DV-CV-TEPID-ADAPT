#!/usr/bin/env python3
"""Gloria's three-strategy PF tournament with variational reference updates."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import socket
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run-candidate", "finalize-cell", "aggregate", "status"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ranks", type=int, nargs="+", default=[3, 5, 7, *range(10, 101, 10)])
    parser.add_argument("--cutoff", type=int, default=32)
    parser.add_argument("--eta-rank", type=float, default=.1)
    parser.add_argument("--absolute-floor", type=float, default=1e-4)
    parser.add_argument("--recover-from", type=Path)
    parser.add_argument("--beta-index", type=int)
    parser.add_argument("--rank-index", type=int)
    parser.add_argument("--strategy")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not 0 < args.absolute_floor < float("inf"):
        parser.error("The absolute free-energy floor must be positive and finite.")
    if args.command in ("run-candidate", "finalize-cell") and not args.smoke:
        if not os.environ.get("SLURM_JOB_ID") or not socket.gethostname().startswith("nid"):
            parser.error("Run variational calculations on a NERSC compute node.")
    if args.smoke and (args.cutoff > 4 or max(args.ranks) > 6):
        parser.error("Local smoke requires D<=4 and ranks<=6.")
    source = args.source.resolve()
    sys.path[:0] = [str(source / "scripts"), str(source / "experiments"), str(ROOT / "scripts")]
    import jch_adaptive_tournament as tournament
    from pf_adaptive_tournament import Study as OriginalStudy
    from pf_reference_adaptive import ReferenceAdaptiveOptimizer, parent_initial_state
    from pf_checkpoint_recovery import recover_candidate
    from tepid_checkpoint import cooperative_stop, CheckpointYield, exclusive_checkpoint
    import numpy as np

    hashes = {}
    for folder in ("scripts", "experiments"):
        for p in sorted((source / folder).glob("*.py")):
            hashes[str(p.relative_to(source))] = hashlib.sha256(p.read_bytes()).hexdigest()
    for p in (Path(__file__).resolve(), ROOT / "scripts/pf_reference_adaptive.py",
              ROOT / "scripts/pf_reference_selection.py", ROOT / "scripts/pf_checkpoint_recovery.py"):
        hashes[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    revision = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()

    @dataclass(frozen=True)
    class Study(OriginalStudy):
        def betas(self):
            return (.5, 1.) if args.smoke else super().betas()

        def build_optimizer(self, item, **overrides):
            overrides.setdefault("rank_error_stop_floor", args.absolute_floor)
            if args.smoke:
                overrides.update(candidate_restarts=1, lookahead_top_k=1,
                                 candidate_maxiter=5, bfgs_maxiter=5,
                                 progress_rescue=False)
            # The candidate callback saves accepted states. It is also the safe
            # point for cooperative allocation expiry, after its atomic write.
            original_callback = overrides.get("progress_callback")
            if original_callback is not None:
                def save_then_yield(snapshot):
                    original_callback(snapshot)
                    row = tournament.json_adapt_snapshot(snapshot)
                    progress_dir = tournament.cell_path(args.output, item)
                    progress_dir.mkdir(parents=True, exist_ok=True)
                    with (progress_dir / f"{args.strategy or 'finalize'}.history.jsonl").open("a") as stream:
                        stream.write(json.dumps(dict(task=item, strategy=args.strategy, **row)) + "\n")
                    if stop_requested():
                        raise CheckpointYield(str(args.output))
                overrides["progress_callback"] = save_then_yield
            optimizer = ReferenceAdaptiveOptimizer(self, item, overrides)
            return optimizer, optimizer.metadata

        def identity(self, revision):
            data = super().identity(revision)
            data.update(schema="cv-tepid.pf-reference-tournament.v2-floor",
                        absolute_free_energy_floor_Eh=args.absolute_floor,
                        recovery_archive=str(args.recover_from.resolve()) if args.recover_from else None,
                        source_file_hashes=hashes, upstream_revision="c8835ed123d15da8f672cf04845dcb782984ca06",
                        protocol=data["protocol"] + "_variational_reference_updates_every_ten_decisions",
                        reference_selection="all_computational_diagonal_branch_expectations",
                        runtime={name: importlib.metadata.version(name) for name in ("jax", "jaxlib", "numpy", "scipy")},
                        smoke=args.smoke, reference_selection_tolerance=1e-12)
            return data

        def additional_diagnostics(self, optimizer, result):
            data = super().additional_diagnostics(optimizer, result)
            data.update(reference_updates=optimizer.reference_updates,
                        reference_checks=optimizer.reference_checks,
                        reference_energy_evaluations=sum(d["measured_branch_count"] for d in optimizer.reference_checks),
                        initial_loading_cost_in_native_count=False,
                        reference_change_loading_cost_in_native_count=False)
            return data

    study = Study(photon_cutoff=args.cutoff, ranks=tuple(args.ranks),
                  eta_rank=args.eta_rank,
                  beta_count=2 if args.smoke else 6,
                  restart_workers=1 if args.smoke else 4,
                  max_gates=30 if args.smoke else None)
    tournament.initial_from_parent = parent_initial_state
    original_diagnostics = tournament.diagnostics
    def floor_diagnostics(optimizer, result):
        data = original_diagnostics(optimizer, result)
        threshold = max(args.absolute_floor, study.eta_rank*max(0., result["rank_truncation_gap"]))
        data.update(met_rank_target=result["circuit_optimization_gap"] <= threshold,
                    stopping_threshold_Eh=threshold)
        return data
    tournament.diagnostics = floor_diagnostics
    args.output.mkdir(parents=True, exist_ok=True)
    identity = study.identity(revision)
    manifest = args.output / "run_manifest.json"
    if manifest.exists():
        tournament.checked_load(manifest, identity)
    else:
        tournament.atomic_json(manifest, dict(identity=identity))
    with cooperative_stop() as stop_requested:
        if args.command == "status":
            rows = tournament.winners(study, args.output, revision)
            print(json.dumps(dict(finalized=len(rows), total=len(study.ranks)*study.beta_count,
                                  met_target=sum(r["diagnostics"]["met_rank_target"] for r in rows))))
        elif args.command == "aggregate":
            rows = tournament.winners(study, args.output, revision)
            tournament.atomic_json(args.output / "analysis.json", dict(identity=identity,
                eigenvalues=np.linalg.eigvalsh(study.model()[0]).tolist(), winners=rows,
                complete=len(rows)==len(study.ranks)*study.beta_count))
        else:
            item = tournament.task(study, args.beta_index, args.rank_index)
            name = args.strategy if args.command == "run-candidate" else "finalize"
            with exclusive_checkpoint(tournament.cell_path(args.output, item) / name):
                if args.command == "run-candidate":
                    if args.recover_from is not None:
                        recover_candidate(study, args.output, args.recover_from,
                                          item, args.strategy, revision)
                    tournament.run_candidate(study, args.output, item, args.strategy, revision)
                    candidate = tournament.cell_path(args.output, item) / f"{args.strategy}.json"
                    provenance = candidate.with_suffix(".recovery.json")
                    if provenance.exists():
                        row = tournament.checked_load(candidate, identity)
                        row["recovery"] = json.loads(provenance.read_text())
                        tournament.atomic_json(candidate, row)
                else:
                    tournament.finalize_cell(study, args.output, item, revision)


if __name__ == "__main__":
    main()
