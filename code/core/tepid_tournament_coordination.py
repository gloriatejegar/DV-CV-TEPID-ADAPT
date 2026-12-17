"""Shared coordination rules for parallel continuation tournaments."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import tempfile
from typing import Iterable, Sequence


CONVERGED_STOPPING_REASON = "rank_error_below_truncation_budget"
GATE_SYNCHRONIZED_STOPPING_REASON = "gate_synchronized_tournament_cap"
WINNER_SELECTION_METRIC = (
    "converged_then_minimum_gate_count_then_physical_free_energy"
)
POOL_TOURNAMENT_POLICY = "first_converged_pool_plus50_parallel_v1"
POOL_TOURNAMENT_MARGIN = 50
POOL_SYNCHRONIZED_STOPPING_REASON = "pool_synchronized_tournament_cap"


def shared_pool_target_path(cell_directory: Path, source_revision: str) -> Path:
    return Path(cell_directory) / f"shared_pool_target_{coordination_run_token(source_revision)}.json"


def read_shared_pool_target(path: Path) -> int | None:
    """Only a complete atomic publication can establish the first-winner budget."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    count = data["first_converged_pool_operations"]
    if (data.get("policy") != POOL_TOURNAMENT_POLICY
            or data.get("count_unit") != "pool_operations"
            or type(count) is not int or count < 0
            or data.get("pool_operation_limit") != count + POOL_TOURNAMENT_MARGIN):
        raise ValueError(f"Invalid pool tournament publication: {path}")
    return count + POOL_TOURNAMENT_MARGIN


def publish_shared_pool_target(path: Path, pool_count: int, *, strategy: str) -> int:
    """Freeze G+50 from the first atomic successful publication, never a later one."""
    if type(pool_count) is not int or pool_count < 0:
        raise ValueError("The converged pool-operation count must be a nonnegative integer.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(policy=POOL_TOURNAMENT_POLICY, count_unit="pool_operations",
                   first_converged_pool_operations=pool_count,
                   pool_operation_limit=pool_count+POOL_TOURNAMENT_MARGIN,
                   strategy=strategy, publisher_pid=os.getpid())
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".pool-target-", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            # Atomic no-replace link: readers never observe partially written JSON.
            os.link(temporary, path)
        except FileExistsError:
            pass
        return read_shared_pool_target(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def publish_converged_pool_result(path: Path, result: dict, *, strategy: str) -> None:
    """Re-establish coordination when a completed candidate is reused on resume."""
    if candidate_converged(result):
        count = result.get("num_pool_operators")
        if count is None:
            count = len(result["selected_gates"])
        publish_shared_pool_target(path, int(count), strategy=strategy)


def candidate_converged(candidate: dict) -> bool:
    """Return whether a tournament candidate met the rank-aware target."""
    return candidate.get("stopping_reason") == CONVERGED_STOPPING_REASON


def select_tournament_winner(
    candidates: Iterable[dict],
    strategy_priority: Sequence[str],
) -> dict:
    """Select a winner using convergence, gate count, energy, then priority."""
    rows = list(candidates)
    if not rows:
        raise ValueError("At least one candidate is required.")
    priority = {
        str(strategy): index
        for index, strategy in enumerate(strategy_priority)
    }
    converged = [row for row in rows if candidate_converged(row)]
    if converged:
        return min(
            converged,
            key=lambda row: (
                int(row["num_adapt_gates"]),
                float(row["free_energy"]),
                priority[str(row["strategy"])],
            ),
        )
    return min(
        rows,
        key=lambda row: (
            float(row["free_energy"]),
            priority[str(row["strategy"])],
        ),
    )


def coordination_run_token(source_revision: str) -> str:
    """Return a token shared by workers belonging to the same scheduler job."""
    raw = (
        os.environ.get("CV_TEPID_TOURNAMENT_RUN_ID")
        or os.environ.get("SLURM_JOB_ID")
        or str(source_revision)
    )
    token = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("._")
    return token or "unknown"


def shared_gate_target_path(
    cell_directory: Path,
    source_revision: str,
) -> Path:
    """Return the per-cell coordination file for the current scheduler run."""
    token = coordination_run_token(source_revision)
    return Path(cell_directory) / f"shared_gate_target_{token}.json"


def read_shared_gate_target(path: Path) -> int | None:
    """Read a published gate target, tolerating an in-progress atomic create."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        gate_count = int(payload["gate_count"])
    except (FileNotFoundError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None
    return gate_count if gate_count >= 0 else None


def publish_shared_gate_target(
    path: Path,
    gate_count: int,
    *,
    strategy: str,
) -> int:
    """Publish the first converged gate count with an exclusive file create."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    gate_count = int(gate_count)
    if gate_count < 0:
        raise ValueError("gate_count must be nonnegative")
    payload = {
        "gate_count": gate_count,
        "strategy": str(strategy),
        "publisher_pid": os.getpid(),
    }
    try:
        descriptor = os.open(
            destination,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o644,
        )
    except FileExistsError:
        existing = read_shared_gate_target(destination)
        return gate_count if existing is None else existing
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return gate_count
