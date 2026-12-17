"""Source-bound, atomic BH phase checkpoints at replayable ADAPT boundaries.

No SciPy/XLA executable or mid-BFGS Hessian is serialized. An interrupted
decision is replayed from its preceding boundary with the same RNG state.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import signal
import sys
import platform
import tempfile
import time

from tepid_continuation import json_adapt_snapshot, optimizer_initial_state

SCHEMA = "cv-tepid.adapt-phase-restart.v1"
CHECKPOINT_EXIT_CODE = 75


class CheckpointYield(SystemExit):
    """A saved safe boundary is ready for a later scheduler allocation."""

    def __init__(self, path):
        self.checkpoint_path = str(path)
        super().__init__(CHECKPOINT_EXIT_CODE)


def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Not a checkpoint JSON value: {type(value)}")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      allow_nan=False, default=_json_default)


def atomic_checkpoint(path: Path, payload: dict) -> None:
    """Flush a checksummed new generation before atomically publishing it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    envelope = {"sha256": hashlib.sha256(canonical(payload).encode()).hexdigest(),
                "payload": payload}
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=path.name + ".", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(canonical(envelope) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
        if os.name != "nt":
            fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_checkpoint(path: Path, identity: dict) -> dict | None:
    if not path.exists():
        return None
    envelope = json.loads(path.read_text(encoding="utf-8"))
    payload = envelope["payload"]
    expected = hashlib.sha256(canonical(payload).encode()).hexdigest()
    if envelope.get("sha256") != expected:
        raise ValueError(f"Checkpoint checksum mismatch: {path}")
    if payload.get("schema") != SCHEMA or canonical(payload.get("identity")) != canonical(identity):
        raise ValueError(f"Checkpoint source/configuration/parent mismatch: {path}")
    if payload.get("status") not in {"running", "complete"}:
        raise ValueError(f"Invalid checkpoint status: {path}")
    return payload


@contextmanager
def exclusive_checkpoint(path: Path):
    """OS-owned advisory lock, automatically released even after SIGKILL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(path.suffix + ".lock").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            handle.write(b"0")
            handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            if os.name == "nt":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)


@contextmanager
def cooperative_stop():
    """Signals request a stop; they never interrupt an optimizer transaction."""
    seconds = float(os.environ.get("TEPID_CHECKPOINT_SLICE_SECONDS", "inf"))
    deadline = float(os.environ.get("TEPID_CHECKPOINT_DEADLINE_UNIX", "inf"))
    if seconds <= 0 or math.isnan(seconds):
        raise ValueError("TEPID_CHECKPOINT_SLICE_SECONDS must be positive.")
    if deadline <= 0 or math.isnan(deadline):
        raise ValueError("TEPID_CHECKPOINT_DEADLINE_UNIX must be positive.")
    requested = [False]
    def request_stop(signum, frame):
        requested[0] = True
    old = {}
    for sig in (getattr(signal, "SIGUSR1", None), signal.SIGTERM):
        if sig is not None:
            old[sig] = signal.signal(sig, request_stop)
    started = time.monotonic()
    try:
        yield lambda: (requested[0] or time.monotonic() - started >= seconds
                       or time.time() >= deadline)
    finally:
        for sig, handler in old.items():
            signal.signal(sig, handler)


def run_checkpointed_optimizer(args, *, path: Path, identity: dict, runner,
                               initial_result=None, **run_kwargs):
    """Run/cache one main or continuation phase, without changing its policy."""
    ignored = {"progress_callback", "shared_gate_cap_provider", "shared_gate_cap_publisher",
               "shared_pool_operation_cap_provider", "shared_pool_operation_cap_publisher"}
    configuration = {key: value for key, value in vars(args).items() if key not in ignored}
    runtime = {name: importlib.metadata.version(name) for name in ("jax", "jaxlib", "numpy", "scipy")}
    runtime["python"] = platform.python_version()
    bound_identity = json.loads(canonical(dict(identity, configuration=configuration,
        run_kwargs=run_kwargs, parent_initial_state=initial_result, runtime=runtime)))
    with exclusive_checkpoint(path), cooperative_stop() as stop_requested:
        payload = load_checkpoint(path, bound_identity) or {
            "schema": SCHEMA, "identity": bound_identity, "status": "running",
            "runtime_seconds": 0.0, "milestones": {}, "resume_count": 0,
        }
        elapsed_before = float(payload["runtime_seconds"])
        started = time.perf_counter()
        if payload["status"] == "complete":
            optimizer, result = runner(args, initial_result=initial_result,
                                       completed_result=payload["result"], **run_kwargs)
            optimizer.adapt_history = payload["history"]
            optimizer.checkpoint_runtime_seconds = elapsed_before
            optimizer.checkpoint_current_invocation_seconds = time.perf_counter() - started
            return optimizer, result
        resumed = "latest_state" in payload
        effective_initial = initial_result
        effective_args = copy.copy(args)
        if resumed:
            effective_initial = optimizer_initial_state(payload["latest_state"])
            effective_args.preoptimize_initial_circuit = False
            effective_args.reweight_continuation_at_target_beta = False
            effective_args.resume_at_adapt_boundary = True
            if args.adapt_iters is not None:
                parent_step = (initial_result or {}).get("adapt_steps_completed", 0)
                used = effective_initial["adapt_steps_completed"] - parent_step
                effective_args.adapt_iters = max(0, int(args.adapt_iters) - used)
            payload["resume_count"] += 1

        def save(snapshot):
            # Intermediate pool scans / half-finished rescue comparisons are
            # diagnostic only. Replaying them could consume RNG twice.
            if snapshot.get("restart_boundary") not in {
                "before_adapt_decision", "before_final_optimization"
            }:
                return
            latest = json_adapt_snapshot(snapshot)
            if "optimizer_restart_state" not in latest:
                raise ValueError("Restart boundary lacks optimizer search state.")
            payload["latest_state"] = latest
            for requested in (10, 20, 40, 80, 150):
                if latest["adapt_iteration"] <= requested:
                    payload["milestones"][str(requested)] = latest
            payload["runtime_seconds"] = elapsed_before + time.perf_counter() - started
            payload["updated_unix_seconds"] = time.time()
            atomic_checkpoint(path, payload)
            print(f"checkpoint iter={latest['adapt_iteration']} Ng={latest['num_gates']} "
                  f"F={latest['free_energy']:.12e} path={path}", file=sys.stderr, flush=True)
            if stop_requested():
                raise CheckpointYield(str(path))

        effective_args.progress_callback = save
        optimizer, result = runner(effective_args, initial_result=effective_initial, **run_kwargs)
        # Keep Procedure-B milestones even when this process resumed after 10.
        history = [*payload["milestones"].values(), *optimizer.adapt_history]
        by_iteration = {int(row["adapt_iteration"]): json_adapt_snapshot(row) for row in history}
        optimizer.adapt_history = [by_iteration[key] for key in sorted(by_iteration)]
        payload.update(status="complete", result=result.to_dict(), history=optimizer.adapt_history,
                       runtime_seconds=elapsed_before + time.perf_counter() - started)
        atomic_checkpoint(path, payload)
        optimizer.checkpoint_runtime_seconds = payload["runtime_seconds"]
        optimizer.checkpoint_current_invocation_seconds = time.perf_counter() - started
        return optimizer, result
