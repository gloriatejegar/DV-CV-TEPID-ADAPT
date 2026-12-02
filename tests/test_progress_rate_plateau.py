"""Rate comparisons are scientific decisions, not failed-rescue counters."""
from __future__ import annotations

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code/core"))

import jax.numpy as jnp
import numpy as np
import pytest

from tepid_ho_ansatz import GateSpec, weight_parameters_from_mu
from tepid_ho_optimization import (
    PROGRESS_RESCUE_STOPPING_POLICY,
    TEPIDGenericAdaptOptimizer,
)
from tepid_rescue_protocol import is_algorithmic_stall


def optimizer() -> TEPIDGenericAdaptOptimizer:
    return TEPIDGenericAdaptOptimizer(
        cutoff_N=2, beta=0.7, hamiltonian=jnp.diag(jnp.arange(3.0)),
        c_states=[(0,), (1,)], gate_pool=[("K", (0,), 1)],
        weight_mode="joint_spherical", adapt_iters=0, exact_compare=False,
        lookahead_top_k=1,
        progress_rescue=True, equal_gate_count_rescue=True,
        rank_error_stop_ratio=0.01,
        rank_error_reference={
            "rank_m_free_energy": 0.0, "full_free_energy": -1.0,
            "source": "unit_test_rate_reference",
        },
    )


@pytest.mark.parametrize(
    ("span", "first_rate", "second_rate", "triggered"),
    [
        (5, 0.009, 0.009, True),
        (10, 0.009, 0.009, True),
        (5, 0.011, 0.009, False),
        (10, 0.009, 0.011, False),
    ],
)
def test_two_windows_use_one_percent_per_five_gate_costs(
    span, first_rate, second_rate, triggered,
):
    opt = optimizer()
    assert opt.progress_rescue_min_fraction == 0.01
    excess = [
        1.0,
        (1.0 - first_rate) ** (span / 5.0),
        (1.0 - first_rate) ** (span / 5.0)
        * (1.0 - second_rate) ** (span / 5.0),
    ]
    opt.adapt_history = [
        {
            "adapt_iteration": index * span,
            "num_gates": index * span,
            "free_energy": 0.01 + value,
        }
        for index, value in enumerate(excess)
    ]
    diagnostics = opt._progress_rescue_diagnostics(exact=None)
    assert diagnostics["triggered"] is triggered
    assert diagnostics["window_pool_operation_spans"] == (span, span)
    assert diagnostics["window_fractional_progress"] == pytest.approx(
        (first_rate, second_rate)
    )


def branch(value: float, gate_count: int, kind: str = "ordinary") -> dict:
    return {
        "valid": True, "kind": kind,
        "gates": [GateSpec("K", (0,), 1)] * gate_count,
        "weight_params": np.zeros(1), "theta_params": np.zeros(gate_count),
        "physical_free_energy": value,
        "optimization_quality": {
            "gradient_inf_norm": 0.0, "gradient_tolerance": 1e-10,
            "gradient_tolerance_met": True, "iterations": 1,
        },
    }


def assess(best_rate: float, *, branch_span: int = 10, prior_rate: float = 0.005,
           winner: str = "ordinary", other_rate: float | None = None) -> tuple[dict, dict]:
    opt = optimizer()
    prior_span = 10
    ancestor = {"free_energy": 1.01, "num_gates": 0}
    best_value = 0.01 + (1.0 - best_rate) ** (branch_span / 5.0)
    other = best_rate - 0.005 if other_rate is None else other_rate
    other_value = 0.01 + (1.0 - other) ** (branch_span / 5.0)
    comparison = {
        "valid": True, "pool_operation_count": branch_span,
        "ordinary": branch(best_value if winner == "ordinary" else other_value,
                           branch_span, "ordinary"),
        "rescue": branch(best_value if winner == "rescue" else other_value,
                         branch_span, "rescue"),
    }
    result = opt._equal_gate_progress_diagnostics(
        ancestor, comparison,
        incumbent_free_energy=0.01 + (1.0 - prior_rate) ** (prior_span / 5.0),
        incumbent_pool_operation_count=prior_span, exact=None,
    )
    return result, comparison


@pytest.mark.parametrize("winner", ["ordinary", "rescue"])
@pytest.mark.parametrize("span", [10, 12, 15])
def test_same_rate_is_a_plateau_at_equal_physical_cost(winner, span):
    result, _ = assess(0.005, branch_span=span, winner=winner)
    assert result["decision"] == "rate_plateau"
    assert result["best_branch"] == winner
    assert result["prior_normalized_rate"] == pytest.approx(0.005)
    assert result["best_normalized_rate"] == pytest.approx(0.005)
    assert result["branch_pool_operation_span"] == span


@pytest.mark.parametrize("rate", [0.006, 0.008, 0.012])
def test_acceleration_continues_even_below_one_percent(rate):
    result, _ = assess(rate, winner="rescue")
    assert result["decision"] == "continue"
    assert result["best_normalized_rate"] > result["prior_normalized_rate"]


def test_best_branch_at_or_above_one_percent_is_not_a_rate_plateau():
    result, _ = assess(0.012, prior_rate=0.012)
    assert result["decision"] == "continue"
    assert not result["rate_stalled"]


def test_lower_raw_free_energy_does_not_fake_acceleration_with_more_gates():
    result, _ = assess(0.005, branch_span=12)
    assert result["best_free_energy"] < result["incumbent_free_energy"]
    assert result["decision"] == "rate_plateau"


def test_target_overrides_rate_plateau():
    result, _ = assess(1.0)
    assert result["decision"] == "target_reached"


@pytest.mark.parametrize("invalid", ["ordinary", "rescue"])
def test_unavailable_branch_is_not_plateau_evidence(invalid):
    _, comparison = assess(0.005)
    comparison[invalid] = {"valid": False, "reason": "screen_failed"}
    result = optimizer()._equal_gate_progress_diagnostics(
        {"free_energy": 1.01, "num_gates": 0}, comparison,
        incumbent_free_energy=0.01 + (1.0 - 0.005) ** 2,
        incumbent_pool_operation_count=10, exact=None,
    )
    assert result["decision"] == "inconclusive"


@pytest.mark.parametrize("quality", [None, {}, {
    "gradient_inf_norm": 4.0454062322226036e-10,
    "gradient_tolerance": 1e-10, "gradient_tolerance_met": False, "iterations": 0,
}, {
    "gradient_inf_norm": 1e-3,
    "gradient_tolerance": 1e-10, "gradient_tolerance_met": False, "iterations": 500,
}])
@pytest.mark.parametrize("kind", ["ordinary", "rescue", "both"])
def test_both_branches_must_meet_gradient_tolerance_before_rate_plateau(quality, kind):
    _, comparison = assess(0.005)
    for name in ("ordinary", "rescue"):
        if kind in (name, "both"):
            comparison[name]["optimization_quality"] = quality
    result = optimizer()._equal_gate_progress_diagnostics(
        {"free_energy": 1.01, "num_gates": 0}, comparison,
        incumbent_free_energy=0.01 + (1.0 - 0.005) ** 2,
        incumbent_pool_operation_count=10, exact=None,
    )
    assert result["decision"] == "inconclusive"
    assert result["reason"] == "branch_optimization_incomplete"
    assert result["rate_stalled"]


def test_flat_temperature_candidate_continues_with_four_times_gradient_tolerance():
    opt = optimizer()
    flat_f = -28.87039861907067
    exact_rank = -29.239821662132318
    opt.rank_error_reference.update(
        rank_m_free_energy=exact_rank,
        full_free_energy=exact_rank - 10.70779053749727,
    )
    comparison = {"valid": True, "pool_operation_count": 20}
    for kind in ("ordinary", "rescue"):
        comparison[kind] = branch(flat_f, 20, kind)
        comparison[kind]["optimization_quality"].update(
            gradient_inf_norm=4.0454062322226036e-10,
            gradient_tolerance_met=False, iterations=0,
        )
    result = opt._equal_gate_progress_diagnostics(
        {"free_energy": flat_f, "num_gates": 10, "num_pool_operators": 10},
        comparison, incumbent_free_energy=flat_f,
        incumbent_pool_operation_count=20, exact=None,
    )
    assert result["decision"] == "inconclusive"
    assert result["reason"] == "branch_optimization_incomplete"
    assert result["best_normalized_rate"] == pytest.approx(0.0)
    assert result["rank_error_stop_threshold"] == pytest.approx(0.1070779053749727)
    assert not result["branches"]["ordinary"]["optimization_quality"]["gradient_tolerance_met"]


@pytest.mark.parametrize("gradient,expected", [
    (0.0, "rate_plateau"),
    (1e-10, "rate_plateau"),
    (np.nextafter(1e-10, np.inf), "inconclusive"),
    (4e-10, "inconclusive"),
    (np.nan, "inconclusive"),
    (np.inf, "inconclusive"),
    (None, "inconclusive"),
])
def test_plateau_requires_fixed_finite_one_em10_gradient_even_with_a_looser_solver_flag(
    gradient, expected,
):
    _, comparison = assess(0.005)
    comparison["rescue"]["optimization_quality"].update(
        gradient_inf_norm=gradient, gradient_tolerance=1e-6,
        gradient_tolerance_met=True,
    )
    result = optimizer()._equal_gate_progress_diagnostics(
        {"free_energy": 1.01, "num_gates": 0}, comparison,
        incumbent_free_energy=0.01 + (1.0 - 0.005) ** 2,
        incumbent_pool_operation_count=10, exact=None,
    )
    assert result["decision"] == expected
    assert result["plateau_bfgs_gradient_tolerance"] == 1e-10


@pytest.mark.parametrize("rate,expected", [(1.0, "target_reached"), (.008, "continue")])
def test_target_or_acceleration_takes_priority_over_incomplete_branch_quality(rate, expected):
    _, comparison = assess(rate)
    for kind in ("ordinary", "rescue"):
        comparison[kind]["optimization_quality"] = None
    result = optimizer()._equal_gate_progress_diagnostics(
        {"free_energy": 1.01, "num_gates": 0}, comparison,
        incumbent_free_energy=0.01 + (1.0 - 0.005) ** 2,
        incumbent_pool_operation_count=10, exact=None,
    )
    assert result["decision"] == expected


def test_roundoff_sized_rate_change_does_not_fake_acceleration():
    result, _ = assess(0.005 + 1e-15)
    assert result["decision"] == "rate_plateau"
    assert result["rate_comparison_allowance"] > 1e-15


def test_multicost_windows_wait_for_ten_pool_operations():
    opt = optimizer()
    opt.gate_native_costs = {"K": 22}
    opt.adapt_history = [dict(adapt_iteration=i, num_gates=22*i,
        num_pool_operators=i, free_energy=1.01-.0001*i) for i in range(4)]
    assert opt._progress_rescue_diagnostics(None) is None
    opt.adapt_history = [dict(adapt_iteration=i, num_gates=22*i,
        num_pool_operators=i, free_energy=1.01-.0001*i) for i in range(11)]
    result = opt._progress_rescue_diagnostics(None)
    assert result['triggered']
    assert result['window_pool_operation_spans'] == (5,5)
    assert result['ancestor_gate_count'] == result['ancestor_pool_operation_count'] == 0


def test_equal_operation_rates_allow_different_native_costs():
    opt = optimizer()
    opt.gate_native_costs = {'K': 22, 'R': 1}
    _, comparison = assess(.005)
    comparison['rescue']['gates'] = [GateSpec('R',(0,),1)]*10
    result = opt._equal_gate_progress_diagnostics(
        dict(free_energy=1.01,num_gates=0,num_pool_operators=0), comparison,
        incumbent_free_energy=.01+(1-.005)**2,
        incumbent_pool_operation_count=10, exact=None)
    assert result['decision'] == 'rate_plateau'
    assert result['branches']['ordinary']['num_native_gates'] == 220
    assert result['branches']['rescue']['num_native_gates'] == 10


@pytest.mark.parametrize('state', [
    {'last_full_gate_count': 0},
    {'optimization_count_unit': 'native_gates'},
    {'progress_rescue_stopping_policy': 'best_equal_gate_rate_v2'},
])
def test_old_native_count_restart_is_rejected(state):
    with pytest.raises(ValueError, match='incompatible'):
        optimizer().run(initial_optimizer_restart_state=state)


def test_rate_history_is_json_safe_and_restored_at_restart():
    import json

    opt = optimizer()
    record, _ = assess(0.008)
    opt._run_progress_rescue_history = [record]
    state = json.loads(json.dumps(opt.optimizer_restart_state()))
    restarted = optimizer()
    restarted.run(initial_optimizer_restart_state=state)
    assert restarted._run_progress_rescue_history == [record]
    assert state["progress_rescue_stopping_policy"] == PROGRESS_RESCUE_STOPPING_POLICY


@pytest.mark.parametrize("old_policy", [
    "old_failed_counter", "best_equal_gate_rate_v1",
    "best_equal_pool_operation_rate_v3", "best_equal_pool_operation_rate_v4",
])
def test_incompatible_declared_policy_is_rejected(old_policy):
    with pytest.raises(ValueError, match="incompatible progress-rescue"):
        optimizer().run(initial_optimizer_restart_state={
            "progress_rescue_stopping_policy": old_policy,
        })


def test_new_reason_remains_an_algorithmic_stall_for_tournament_recovery():
    assert is_algorithmic_stall({"stopping_reason": "persistent_progress_rate_plateau"})


@pytest.mark.parametrize("decision", ["rate_plateau", "continue", "inconclusive"])
@pytest.mark.parametrize("legacy_patience", [1, 99])
def test_run_keeps_winner_before_rate_decision_without_using_patience(
    monkeypatch, decision, legacy_patience,
):
    opt = optimizer()
    opt.adapt_iters = 1
    opt.rank_error_reference.update(rank_m_free_energy=-100.0, full_free_energy=-101.0)
    opt.progress_rescue_cooldown = 0
    opt.progress_rescue_stall_patience = legacy_patience
    winner_weights = np.asarray(weight_parameters_from_mu([0.65, 0.35], "joint_spherical"))
    gate = opt.pool[0]
    calls = []

    monkeypatch.setattr(opt, "_symmetry_breaking_block", lambda: [gate])
    monkeypatch.setattr(opt, "_progress_rescue_diagnostics", lambda *_: {
        "triggered": True, "ancestor_iteration": 0, "ancestor_gate_count": 0,
        "current_circuit_gap": 100.0, "rank_error_stop_threshold": 0.01,
        "window_fractional_progress": (0.01, 0.01),
    })

    def full_pass(weights, theta, **_kwargs):
        return weights, theta, float(opt.free_energy(weights, theta)), 0.0, 0

    def comparison(_ancestor, weights, theta, **_kwargs):
        calls.append(True)
        value = float(opt.free_energy(winner_weights, np.empty(0)))
        rescue = branch(value, 1, "rescue")
        rescue["weight_params"] = winner_weights.copy()
        ordinary = branch(float(opt.free_energy(weights, theta)), 1)
        return {
            "valid": True, "pool_operation_count": 1, "ordinary": ordinary,
            "rescue": rescue, "winner": rescue,
        }

    monkeypatch.setattr(opt, "_optimize_all_params", full_pass)
    monkeypatch.setattr(opt, "_rewound_rescue_comparison", comparison)
    monkeypatch.setattr(opt, "_equal_gate_progress_diagnostics", lambda *a, **k: {
        "policy": PROGRESS_RESCUE_STOPPING_POLICY, "decision": decision,
        "reason": "unit_test_rate", "rate_stalled": decision == "rate_plateau",
    })
    result = opt.run(initial_weight_params=np.asarray([np.pi / 4]))
    assert len(calls) == 1
    assert result.num_adapt_gates == 1
    np.testing.assert_allclose(result.weight_params, winner_weights)
    assert result.progress_rescue_history[-1]["accepted"]
    assert result.stopping_reason == (
        "persistent_progress_rate_plateau" if decision == "rate_plateau"
        else "maximum_adapt_iterations"
    )
    assert result.optimization_counters["progress_rescue_rate_plateau_stops"] == int(
        decision == "rate_plateau"
    )


def test_branch_quality_uses_bfgs_infinity_norm_not_euclidean_norm():
    opt = optimizer()
    weights = np.asarray(weight_parameters_from_mu([0.5, 0.5], "joint_spherical"))
    opt._optimize_all_params(weights, np.empty(0), use_adapt_objective=False)
    quality = opt._last_optimization_quality
    assert quality["gradient_tolerance_met"] == (
        quality["gradient_inf_norm"] <= quality["gradient_tolerance"]
    )
