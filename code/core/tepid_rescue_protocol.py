"""Shared policy helpers for target-aware and second-level ADAPT rescue."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import copy


DEFAULT_SECOND_LEVEL_CHECKPOINT_ITERATIONS = ()
PARENT_CHECKPOINT_POLICY = "continuation_max10_no_deeper_v1"


def bounded_continuation_checkpoint(checkpoint: Mapping) -> dict:
    """Use a genuine iteration-ten or earlier state, never a deeper cache."""
    iteration = int(checkpoint["adapt_iteration"])
    if not 0 <= iteration <= 10:
        raise ValueError("Continuation depth is limited to iteration ten.")
    return copy.deepcopy(dict(checkpoint))


class ContinuationCheckpointUnavailable(RuntimeError):
    """A deeper seed cannot be constructed without passing a scientific stop."""


def require_parent_checkpoint(checkpoint: Mapping, requested: int, *, reason=None) -> dict:
    """Never label a shorter, stopped extension as the requested deeper seed."""
    actual = int(checkpoint["adapt_iteration"])
    if actual < int(requested):
        raise ContinuationCheckpointUnavailable(
            f"Parent stopped at iteration {actual}; checkpoint {requested} "
            f"is unavailable (reason={reason or 'requested_depth_not_reached'})."
        )
    return dict(checkpoint)


def reject_parent_plateau(parent: Mapping, requested: int) -> None:
    """Do not restart a completed parent's confirmed plateau to pad its depth."""
    reason = str(parent.get("stopping_reason"))
    actual = parent.get("adapt_steps_completed")
    if (reason in {"persistent_progress_plateau", "persistent_progress_rate_plateau",
                   "insufficient relative progress after five rescue cycles"}
            and actual is not None and int(actual) < int(requested)):
        raise ContinuationCheckpointUnavailable(
            f"Parent has a confirmed plateau at iteration {actual}; "
            f"checkpoint {requested} is unavailable."
        )

ALGORITHMIC_STALL_REASONS = frozenset(
    {
        "gradient_threshold",
        "no_meaningful_candidate_or_block",
        "no_meaningful_candidate_block_or_insertion",
        "persistent_progress_plateau",
        "persistent_progress_rate_plateau",
        "insufficient relative progress after five rescue cycles",
    }
)


def is_algorithmic_stall(result: Mapping) -> bool:
    """Return whether a completed attempt ended in an ADAPT plateau."""
    return str(result.get("stopping_reason")) in ALGORITHMIC_STALL_REASONS


def initial_three_strategy_round_stalled(
    candidates: Iterable[Mapping],
) -> bool:
    """Require one stalled base attempt from each of the three strategies."""
    rows = list(candidates)
    expected = {
        "fresh_start",
        "adaptive_temperature_continuation",
        "adaptive_rank_continuation",
    }
    return (
        {str(row.get("strategy")) for row in rows} == expected
        and len(rows) == len(expected)
        and all(is_algorithmic_stall(row) for row in rows)
        and all(
            int(row.get("inherited_checkpoint_iteration", 10)) == 10
            for row in rows
        )
    )


def checkpoint_predecessor(
    requested_iteration: int,
    ladder: tuple[int, ...] = DEFAULT_SECOND_LEVEL_CHECKPOINT_ITERATIONS,
) -> int:
    """Return the preceding checkpoint in the 10,20,40,80,150 ladder."""
    requested = int(requested_iteration)
    sequence = (10, *tuple(int(value) for value in ladder))
    if requested not in sequence[1:]:
        raise ValueError(
            f"Checkpoint {requested} is not a second-level rescue checkpoint."
        )
    return sequence[sequence.index(requested) - 1]
