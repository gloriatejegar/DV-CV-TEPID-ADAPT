"""Gradient-drop rescue control without an exact-spectrum input."""
from __future__ import annotations

import copy
import math
import sys

GRADIENT_RESCUE_POLICY = "gradient_drop_relative_progress_v6_bfgs1em10"
GRADIENT_RESCUE_PLATEAU_REASON = "insufficient relative progress after five rescue cycles"
GRADIENT_DROP_ORDERS = 3


class GradientRescueController:
    """Count accepted ordinary observations and confirmed cycle failures.

    Each observation is the maximum eligible zero-angle pool-gradient norm
    at an ordinary ADAPT decision. The reference is the largest such maximum
    seen in this candidate; comparison trials never update it. A cycle starts
    at the preceding retained comparison state, or the first low-gradient
    ordinary decision for the first cycle. Free energies use a fixed energy
    convention; their absolute baseline supplies the relative denominator.
    """

    def __init__(self, *, persistence=3, min_fraction=.01, failure_limit=5, state=None):
        self.persistence = int(persistence)
        self.min_fraction = float(min_fraction)
        self.failure_limit = int(failure_limit)
        self.reference = 0.0
        self.low_count = 0
        self.ancestor = None
        self.cycle_baseline = None
        self.failures = 0
        if self.persistence < 1 or self.failure_limit < 1 or not 0 < self.min_fraction < 1:
            raise ValueError("Invalid gradient-rescue settings.")
        if state is not None:
            if state.get("policy") != GRADIENT_RESCUE_POLICY:
                raise ValueError("Incompatible gradient-rescue restart policy.")
            if state.get("settings") != self.settings():
                raise ValueError("Incompatible gradient-rescue restart settings.")
            for name in ("reference", "low_count", "ancestor", "cycle_baseline", "failures"):
                setattr(self, name, copy.deepcopy(state[name]))
            if (not math.isfinite(self.reference) or self.reference < 0 or
                    self.low_count < 0 or self.failures < 0):
                raise ValueError("Invalid gradient-rescue restart counters.")

    def settings(self):
        return dict(drop_orders=GRADIENT_DROP_ORDERS, persistence=self.persistence,
                    min_fraction=self.min_fraction, failure_limit=self.failure_limit)

    def state(self):
        return dict(policy=GRADIENT_RESCUE_POLICY, settings=self.settings(),
                    reference=self.reference, low_count=self.low_count,
                    ancestor=copy.deepcopy(self.ancestor), cycle_baseline=self.cycle_baseline,
                    failures=self.failures)

    def observe_ordinary(self, maximum_gradient, before_addition):
        """Call once only after the ordinary addition has been accepted."""
        value = float(maximum_gradient)
        if not math.isfinite(value) or value < 0:
            self.low_count = 0
            self.ancestor = None
            return
        self.reference = max(self.reference, value)
        if self.reference > 0 and value <= self.reference * 10.0 ** (-GRADIENT_DROP_ORDERS):
            if self.low_count == 0:
                self.ancestor = copy.deepcopy(before_addition)
            self.low_count += 1
        else:
            self.low_count = 0
            self.ancestor = None

    def confirm_current_gradient(self, maximum_gradient):
        """A full-pass rescan can cancel a trigger but cannot add evidence."""
        value = float(maximum_gradient)
        if (not math.isfinite(value) or self.reference <= 0 or
                value > self.reference * 10.0 ** (-GRADIENT_DROP_ORDERS)):
            self.low_count = 0
            self.ancestor = None

    def diagnostics(self):
        report = dict(policy=GRADIENT_RESCUE_POLICY,
                      triggered=self.low_count >= self.persistence and self.ancestor is not None,
                      gradient_reference=self.reference, gradient_drop_orders=GRADIENT_DROP_ORDERS,
                      low_gradient_ordinary_additions=self.low_count,
                      gradient_persistence=self.persistence, consecutive_confirmed_failures=self.failures)
        if self.ancestor is not None:
            report.update(ancestor_iteration=int(self.ancestor["adapt_iteration"]),
                          ancestor_gate_count=int(self.ancestor["num_gates"]),
                          ancestor_pool_operation_count=int(self.ancestor["num_pool_operators"]))
        return report

    def evaluate_cycle(self, comparison, *, incumbent_free_energy):
        """Keep any physical improvement; count failure only with valid quality."""
        report = dict(policy=GRADIENT_RESCUE_POLICY, decision="inconclusive",
                      reason=comparison.get("reason", "comparison_unavailable"), branches={},
                      minimum_fractional_progress=self.min_fraction,
                      plateau_bfgs_gradient_tolerance=1e-10)
        if self.ancestor is None or not comparison.get("valid"):
            return report
        baseline = (float(self.ancestor["free_energy"]) if self.cycle_baseline is None
                    else float(self.cycle_baseline))
        incumbent = float(incumbent_free_energy)
        count = comparison.get("pool_operation_count")
        for kind in ("ordinary", "rescue"):
            branch = comparison.get(kind, {})
            try:
                value = float(branch.get("physical_free_energy", math.nan))
            except (TypeError, ValueError):
                report["reason"] = "both_equal_pool_operation_branches_required"
                return report
            if not branch.get("valid") or len(branch.get("gates", ())) != count or not math.isfinite(value):
                report["reason"] = "both_equal_pool_operation_branches_required"
                return report
            report["branches"][kind] = dict(physical_free_energy=value,
                optimization_quality=copy.deepcopy(branch.get("optimization_quality")))
        retained = min(incumbent, *(b["physical_free_energy"] for b in report["branches"].values()))
        report.update(baseline_free_energy=baseline, incumbent_free_energy=incumbent,
                      best_free_energy=retained, relative_progress_denominator=abs(baseline))
        if not math.isfinite(baseline) or not math.isfinite(incumbent) or baseline == 0:
            report["reason"] = "relative_free_energy_baseline_unavailable"
            return report
        relative = (baseline - retained) / abs(baseline)
        resolution = 64 * sys.float_info.epsilon * max(abs(baseline), abs(retained)) / abs(baseline)
        report.update(relative_progress=relative, relative_progress_resolution=resolution)
        if relative >= self.min_fraction:
            report.update(decision="success", reason="relative_progress_at_least_one_percent")
            return report
        for row in report["branches"].values():
            quality = row["optimization_quality"] or {}
            try:
                gradient = float(quality.get("gradient_inf_norm", math.inf))
            except (TypeError, ValueError):
                gradient = math.inf
            if (not quality.get("gradient_tolerance_met", False) or
                    not math.isfinite(gradient) or gradient > 1e-10):
                report["reason"] = "branch_optimization_incomplete"
                return report
        if relative + resolution >= self.min_fraction:
            report["reason"] = "relative_progress_threshold_within_numerical_resolution"
            return report
        report.update(decision="unsuccessful", reason="confirmed_relative_progress_below_one_percent")
        return report

    def finish_cycle(self, report, *, retained_free_energy):
        if report["decision"] == "success":
            self.failures = 0
        elif report["decision"] == "unsuccessful":
            self.failures += 1
        self.low_count = 0
        self.ancestor = None
        self.cycle_baseline = float(retained_free_energy)
        report.update(consecutive_confirmed_failures=self.failures, failure_limit=self.failure_limit)
        if report["decision"] == "unsuccessful" and self.failures >= self.failure_limit:
            report.update(decision="plateau", reason=GRADIENT_RESCUE_PLATEAU_REASON)
        return report
