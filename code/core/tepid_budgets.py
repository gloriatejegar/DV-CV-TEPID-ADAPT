"""Unbounded architecture growth defaults, with explicit finite diagnostics.

ADAPT outer-loop and physical/native-gate budgets are distinct from the
iterations within each BFGS call and finite Procedure-B seed preparation.
"""

ARCHITECTURE_GROWTH_POLICY = "unbounded_independent_strategies_v1"


def optional_nonnegative_limit(value):
    """Parse a finite diagnostic budget or an explicit unlimited value."""
    if value is None or str(value).strip().lower() in {"none", "null", "unlimited"}:
        return None
    if isinstance(value, bool):
        raise ValueError("A budget must be a nonnegative integer or none.")
    number = int(value)
    if number < 0 or (not isinstance(value, str) and number != value):
        raise ValueError("A budget must be a nonnegative integer or none.")
    return number
