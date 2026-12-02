"""A confirmed parent plateau cannot be bypassed to manufacture deeper seeds."""
from __future__ import annotations

import copy
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / "code/core").exists():
    sys.path[:0] = [str(ROOT / "code/core"), str(ROOT / "code/models")]
    JCH_MODULE = "jaynes_cummings_hubbard"
else:
    JCH_MODULE = "jch_adaptive_tournament"

import bh_adaptive_tournament_figure8 as bh
import bkc_quadratic_adaptive_tournament as bkc
from tepid_rescue_protocol import (
    ContinuationCheckpointUnavailable, PARENT_CHECKPOINT_POLICY,
    reject_parent_plateau, require_parent_checkpoint,
)

jch = importlib.import_module(JCH_MODULE)
PLATEAU = "persistent_progress_rate_plateau"


def snapshot(iteration):
    return dict(adapt_iteration=iteration, num_gates=iteration, energy=1.,
                entropy=0., free_energy=1., weight_params=[],
                theta_params=[0.] * iteration,
                selected_gates=[["R", [0], 1]] * iteration, mu=[1.])


def parent():
    return dict(task=dict(rank=1, beta=.1, beta_index=0, rank_index=0, seed=42),
                continuation_checkpoint=snapshot(10),
                continuation_checkpoints={"10": snapshot(10)})


@pytest.mark.parametrize("driver", [bh, bkc])
def test_known_parent_plateau_is_not_restarted(driver, tmp_path, monkeypatch):
    record = parent()
    record.update(stopping_reason=PLATEAU, adapt_steps_completed=20)
    monkeypatch.setattr(driver, "run_optimizer_phase" if driver is bh else "build_optimizer",
                        lambda *a, **kw: pytest.fail("Plateaued parent was extended"))
    with pytest.raises(ContinuationCheckpointUnavailable, match="confirmed plateau"):
        driver.ensure_parent_checkpoint(tmp_path, record["task"], record, 40, "source")


@pytest.mark.parametrize("driver", [bh, bkc])
def test_short_plateau_extension_is_saved_but_never_used_as_a_deeper_seed(
        driver, tmp_path, monkeypatch):
    record = parent()
    original = copy.deepcopy(record)
    calls = []
    opt = SimpleNamespace(adapt_history=[snapshot(10), snapshot(15)],
                          probabilities=lambda *a: np.ones(1))
    result = SimpleNamespace(stopping_reason=PLATEAU)
    if driver is bh:
        def phase(**kw):
            calls.append(vars(kw["args"]))
            return opt, result
        monkeypatch.setattr(driver, "run_optimizer_phase", phase)
    else:
        def build(*a, **kw):
            calls.append(kw)
            opt.run = lambda **kwargs: result
            return opt
        monkeypatch.setattr(driver, "build_optimizer", build)
    for requested in (20, 20, 40):
        with pytest.raises(ContinuationCheckpointUnavailable, match="iteration 15"):
            driver.ensure_parent_checkpoint(tmp_path, record["task"], record, requested, "source")
    assert len(calls) == 1
    assert calls[0]["rank_error_stop_ratio"] == .01
    assert calls[0]["rank_error_stop_min_iterations"] == 20
    if driver is bh:
        assert calls[0]["progress_rescue"]
    saved = json.loads(driver.auxiliary_checkpoint_path(tmp_path, record["task"], 20).read_text())
    assert saved["extension_stopping_reason"] == PLATEAU
    assert saved["checkpoint"]["adapt_iteration"] == 15
    assert record == original


@pytest.mark.parametrize("label", ["JCH", "PF"])
def test_shared_hybrid_parent_extension_keeps_plateau_and_reuses_terminal_record(
        label, tmp_path, monkeypatch):
    study = SimpleNamespace(eta_rank=.01, identity=lambda rev: {"policy": PARENT_CHECKPOINT_POLICY},
                            model_label=label)
    record = parent()
    original = copy.deepcopy(record)
    calls = []
    result = {**snapshot(15), "adapt_steps_completed": 15,
              "num_adapt_gates": 15, "stopping_reason": PLATEAU}
    opt = SimpleNamespace(optimizer_restart_state=lambda: {"pending_stopping_reason": PLATEAU})
    def build(*a, **kw):
        calls.append(kw)
        return opt, {}
    monkeypatch.setattr(jch, "make_optimizer", build)
    monkeypatch.setattr(jch, "run_state", lambda *a: result)
    for requested in (20, 20, 40):
        with pytest.raises(ContinuationCheckpointUnavailable, match="iteration 15"):
            jch.ensure_parent_checkpoint(study, tmp_path, record, requested, "source")
    assert len(calls) == 1
    assert calls[0]["progress_rescue"]
    assert calls[0]["rank_error_stop_ratio"] == .01
    assert calls[0]["rank_error_stop_min_iterations"] == 20
    assert record == original


def test_short_in_memory_checkpoint_is_unavailable(tmp_path):
    record = parent()
    record["continuation_checkpoints"]["20"] = snapshot(15)
    with pytest.raises(ContinuationCheckpointUnavailable):
        jch.ensure_parent_checkpoint(SimpleNamespace(), tmp_path, record, 20, "source")


@pytest.mark.parametrize("available", [False, True])
def test_shared_finalizer_skips_unavailable_deeper_restarts(tmp_path, monkeypatch, available):
    item = parent()["task"]
    study = SimpleNamespace(identity=lambda rev: {}, strategy_profile="three_strategy")
    records = {f"{s}.json": dict(strategy=s, stopping_reason=PLATEAU,
                 inherited_checkpoint_iteration=10) for s in jch.STRATEGIES}
    monkeypatch.setattr(jch, "strategies", lambda *a: jch.STRATEGIES)
    monkeypatch.setattr(jch, "checked_load", lambda path, identity: records[path.name])
    calls = []
    def unavailable(*args):
        calls.append((args[3], args[5]))
        if available and args[3] == jch.STRATEGIES[1]:
            records["deeper.json"] = dict(strategy=args[3], stopping_reason="rank_error_below_truncation_budget")
            return tmp_path / "deeper.json"
        raise ContinuationCheckpointUnavailable("Parent plateau")
    monkeypatch.setattr(jch, "run_candidate", unavailable)
    monkeypatch.setattr(jch, "select_tournament_winner", lambda rows, *a: rows[-1])
    result = jch.finalize_cell(study, tmp_path, item, "source")
    assert calls == [(jch.STRATEGIES[1], 20), (jch.STRATEGIES[2], 20)]
    assert result["candidate_count"] == (4 if available else 3)
    if available:
        assert result["stopping_reason"] == "rank_error_below_truncation_budget"


@pytest.mark.parametrize("driver", [bh, bkc])
def test_bosonic_finalizer_keeps_valid_branch_when_other_parent_is_unavailable(
        driver, tmp_path, monkeypatch):
    item = parent()["task"]
    monkeypatch.setattr(driver, "grid_task" if driver is bh else "task", lambda *a: item)
    monkeypatch.setattr(driver, "applicable_strategies", lambda *a: driver.STRATEGIES)
    monkeypatch.setattr(driver, "current_protocol_payload", lambda *a: True)
    def path(output, task, strategy, inherited_checkpoint_iteration=10):
        return tmp_path / f"{strategy}_{inherited_checkpoint_iteration}.json"
    monkeypatch.setattr(driver, "candidate_path", path)
    def record(strategy, reason=PLATEAU, iteration=10):
        return dict(strategy=strategy, stopping_reason=reason,
                    inherited_checkpoint_iteration=iteration,
                    circuit_optimization_gap=1. if reason == PLATEAU else 0.,
                    rank_truncation_gap=1., free_energy=0., exact_free_energy=-2.,
                    num_adapt_gates=20)
    for strategy in driver.STRATEGIES:
        path(tmp_path, item, strategy).write_text(json.dumps(record(strategy)))
    calls = []
    def run(*args, **kw):
        strategy = kw.get("strategy", args[3] if args else None)
        depth = kw["inherited_checkpoint_iteration"]
        calls.append(depth)
        if strategy == driver.STRATEGIES[2]:
            raise ContinuationCheckpointUnavailable("Parent plateau")
        destination = path(tmp_path, item, strategy, depth)
        destination.write_text(json.dumps(record(strategy, "rank_error_below_truncation_budget", depth)))
        return destination
    monkeypatch.setattr(driver, "run_candidate", run)
    destination = driver.finalize_cell(output_dir=tmp_path, beta_index=1, rank_index=1,
                                       force=False, source_revision="source")
    winner = json.loads(destination.read_text())
    assert calls == [20, 20]
    assert winner["winning_strategy"] == driver.STRATEGIES[1]
    assert winner["winning_inherited_checkpoint_iteration"] == 20
    assert len(winner["candidate_summaries"]) == 4


def test_existing_checkpoint_before_plateau_remains_available():
    reject_parent_plateau(dict(stopping_reason=PLATEAU, adapt_steps_completed=20), 20)
    assert require_parent_checkpoint(snapshot(20), 20)["adapt_iteration"] == 20


def test_parent_guard_has_distinct_tournament_protocols():
    assert PARENT_CHECKPOINT_POLICY in bh.PROTOCOL
    assert PARENT_CHECKPOINT_POLICY in bkc.PROTOCOL
    assert PARENT_CHECKPOINT_POLICY in jch.PROTOCOL


def test_real_flat_parent_stops_before_requested_checkpoint():
    """Exercise actual gradients, joint BFGS and equal-operation rescue."""
    import jax.numpy as jnp
    from tepid_ho_optimization import TEPIDGenericAdaptOptimizer

    opt = TEPIDGenericAdaptOptimizer(
        cutoff_N=2, beta=.7, hamiltonian=jnp.diag(jnp.arange(3.)),
        m=1, c_states=[(1,)], num_sites=1, gate_pool=[("K", (0,), 1)],
        fallback_block=[("K", (0,), 1)], adapt_iters=150, max_adapt_gates=None,
        weight_mode="joint_spherical", lookahead_top_k=1,
        candidate_selection_policy="gradient_only", candidate_restarts=1,
        lookahead_workers=1, candidate_restart_workers=1,
        rank_error_stop_ratio=.01, rank_error_stop_min_iterations=150,
        rank_error_reference={"rank_m_free_energy": 0., "full_free_energy": -1.,
                              "source": "flat_parent_control"},
        exact_compare=False, progress_rescue=True, equal_gate_count_rescue=True,
    )
    result = opt.run()
    assert result.stopping_reason == PLATEAU
    assert result.adapt_steps_completed < 150
    assert opt._run_progress_rescue_history[-1]["decision"] == "rate_plateau"
