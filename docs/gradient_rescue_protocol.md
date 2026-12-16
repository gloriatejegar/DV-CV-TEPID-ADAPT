# Gradient-drop rescue protocol

New calculations use `gradient_drop_relative_progress_v7_no_bfgs_veto` and
`continuation_max10_no_deeper_v1`. Historical results retain their original
policies. This protocol changes rescue decisions, not the Hamiltonians,
reference states, operator pools or native gate costs.

At ordinary ADAPT iteration k, let G_k be the maximum eligible zero-angle
pool-selection gradient norm. The reference is the largest earlier G_k in
that candidate. Retain this reference across comparisons. A drop to at most
1e-3 of that reference must persist through three accepted ordinary additions.
Each accepted ordinary decision supplies one observation; local starts,
discarded gates and comparison trials supply none. An initially zero sequence
without an earlier positive reference does not establish a gradient drop.

Before a comparison, fully optimize the incumbent and rescan its eligible
pool. If the drop disappears, resume ordinary screening. Otherwise rewind to
the checkpoint preceding the persistent low-gradient additions. Compare the
model's unchanged structured block with ordinary ADAPT at equal final pool-
operation count, padding the shorter branch with ordinary additions. Fully
optimize both branches and retain the lowest physical free energy, including
the incumbent. Any improvement is retained, even below one percent. Native
gate counts remain separate from pool-operation counts.

After every comparison, require exactly ten new ordinary pool additions before
another comparison. There is no 20/40-addition backoff. Structured-block gates,
comparison padding and discarded trial gates do not advance this cooldown.
New ordinary decisions must establish the three-observation persistence again.

For cycle i, use

```math
r_i = (F_{i-1}-F_i)/|F_{i-1}|.
```

F_i is the best retained physical free energy after the comparison. F_{i-1}
is the retained state after the preceding comparison, so progress includes
the intervening cooldown and the new comparison. The first cycle uses the
state before its low-gradient ordinary additions. This uses the fixed model
energy convention; a zero/nonfinite baseline makes the decision inconclusive.
Neither this ratio nor the gradient trigger uses exact eigenvalues, an exact
rank free energy, or a truncation error.

A cycle with r_i >= 0.01 resets the consecutive-failure counter. A smaller
improvement counts as a confirmed failure when both branches are valid,
finite and operation-matched. Branch BFGS convergence is diagnostic only:
false or missing gradient-tolerance flags and loose/nonfinite gradient
diagnostics cannot veto an otherwise valid comparison. Full optimization
attempts and their fixed BFGS tolerance remain unchanged. A threshold
unresolved at floating-point precision, invalid branch or zero/nonfinite
baseline remains inconclusive and cannot increment or reset the counter.
Tiny accepted improvements
do not reset it. Five consecutive confirmed unsuccessful cycles stop with
`insufficient relative progress after five rescue cycles`, retaining the best
circuit. This is a consecutive-failure limit, not a lifetime rescue budget.
The separate benchmark rank-accuracy stop takes priority when attained.

Same-candidate checkpoints preserve the gradient reference, streak, rewind
circuit, cycle baseline, cooldown, failure count, RNG and comparison history.
A new temperature/rank candidate starts its own rescue history. New protocols reject older optimizer/record identities by default. The
authorized December 16 deployment explicitly migrates copies of active v6
checkpoints and completed cells, recording their old source and policy.
Circuit data, RNG, counters and historical comparisons are preserved; the
new failure rule applies prospectively after resume.

Temperature and rank continuation use the winning parent's genuine iteration-
ten state, or its last available earlier state. A reported state that reaches
the accuracy target earlier may still prepare a separate Procedure-B copy up
to ten; its reported circuit remains frozen. No deeper-parent retry is made
when a candidate misses the target, and explicit/cached deeper requests are
rejected. Main physical-gate and ADAPT-addition budgets remain null. Routine
recent-ten updates, ten-operation periodic full passes, explicit comparison/
reporting passes, and BFGS500/gtol1e-10 remain. Target proximity does not
schedule another full pass.

`parallel_paper_grid.py` schedules independent candidates within dependency
waves, bounds simultaneous Slurm steps and serializes finalizers. It never
submits an allocation. Source-bound outputs and safe candidate checkpoints
remain resumable; scheduler walltime is separate from scientific convergence.
