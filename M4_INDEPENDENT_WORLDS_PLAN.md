# M4 Amendment 1 — independent worlds at fixed compute

Frozen on commit, 2026-12-18, before sealed access. This is the operative Tier 2
registration. It incorporates `M4_SEALED_MOTIF_CYCLE_PLAN.md` at 52cbefe except
where amended here. Retire the unrun 10 x 3 design. Do not run both versions.
The PI delegated the sampling decision on 2026-12-18. No M4 outcomes informed it.

# Sample and estimand

Use all 30 previously allocated sealed worlds 1130 through 1159 in ascending
order, each with stream 0 only. No replacements or tuning. No reserve within
this band for a successor. The independent unit is a world with its prescribed
order, examples, replay and wake seeds. This samples across worlds under the
stream-0 construction. It cannot measure variability across orders within a
world. The M3 w87_s0 gate is outside all counts. Dry gates remain development
w99_s0 and w99_s1, scale 16.

The original three streams share the teacher, motifs, programs, task IDs and
examples (`motif_stream.build_stream_with_deep`). The original sizing assumed
independence. In `reports/m4_sealed_design/dependence.json` a hypothetical
within-world correlation of .05 for the FCYC work indicator yields .05207
false fire under the .80 null. At .25 it yields .08564 with .78101 detection
at .95. These are sensitivity calculations, not estimates of the correlation.
`python -m row.experiments.audit_m4_dependence` convolves ten independent
beta-binomial triples and integrates the conditional task and harm counts.
One observation per world removes this source of dependence at the same cost.

# Necessity

Keep the original difficulty band and all arms. M3's `run_cell` runs unchanged
on 364 tasks, including 48 depth-9 targets. The paired refuser INC uses
primitive descent and polish after the common short re-route. Its refusal cost
at this scale was 0/864 deep tasks solved across M2 and M3 against at least
46/48 on every M3 FCYC stream. WAKE is recorded. The plain CYC impostor
already passed 9/9 M3 streams. Retain it for harm and rescue diagnostics.
The comparison licenses the full pipeline contrast only.

# Opportunity gate

The M2 plain cycle failed three streams, and M3 supplied no rescues.
Formation, mining, repair and performance on held-out query examples can all
fail. No learner sees teacher assignments. Preserve common wake, fitted
reservoir, replay, search budgets, sleep and paired evaluation from M3.

# Decision rule and stops

Use the original six labels, priority, strict NMSE cutoffs and futility rules.
Each denominator of 30 now counts worlds. A solve needs at least 39/48 deep
tasks below .20. Use integer counts for FCYC minus INC >=24 tasks. A formed
world has FCYC median over 192 shallow tasks below .05. Confirmation requires
an exact development anchor, all 30 worlds, >=28 formed, >=28 FCYC solves,
>=28 paired gains, <28 INC solves and <2 harms. These are separate marginal
counts. Report their intersection descriptively. No joint 28-world claim.

Stop before sealed submission on anchor mismatch. Stop new submissions on
three unformed, three FCYC misses, three gain misses, two harms or 28 INC
solves. Drain active jobs, validate every result, record all applicable
reasons, and apply original priority to observed cells only. Recheck on
resume. Neither a stop nor a missing cell can give a positive result.

# Discriminating power

The original rule and all ten independent null and effect samplers apply
unchanged to 30 independent world draws. Seed 2713, 20,000 replicates each,
`python -m row.experiments.m4_sealed_motif_cycle --discrimination`.
`reports/m4_sealed_design/discrimination_v2.json` reproduces every original
label frequency. False-fire rates at .50, 2/3 and .80 are 0, .00030 and
.04510. Detection is .81130 at .95, .41315 at .90 and 1 at sizing.
The design meets the 5% and 80% targets at .80 and .95 respectively.
This does not cover other joint distributions, order sensitivity, systematic
implementation errors or transfer to other generators. Only the positive
event is invariant to stopping.

# Execution and acceptance

Use the original runner and scorer module names at the new protected commit.
Version 2 uses `artifacts/m4_sealed_motif_cycle_v2`, its sibling with suffix
`_dry`, `reports/m4_sealed_motif_cycle_v2.json`, its sibling with suffix
`_score.json` replacing .json, and `reports/m4_sealed_motif_cycle_v2_20261218/`.
Never mix versions or commits. Fingerprint both plans, the M3 inputs, runner
and scorer. Require clean code, tests and all original checks. Run
`--dry-run --stop-after 1` (one worker, exit 3), then `--dry-run` (exit 0).
Verify byte reuse and both dry references. The optional `--anchor-only`
command can only submit w87_s0. A full launch independently rechecks the dry
evidence and compares the serial anchor before sealed submission. Restart
with the same commit and paths. Require the original exit, independent
scoring, archive, validity, preregistration and adequacy checks. Include
durable cells in the archive so the scorer can compare the full aggregate.

Performance pass uses the M3 parent log in `reports/m3_fork_cycle_20261029/`.
Nine cells took 02:04:59 to 05:36:54 UTC on three workers. The first finished
at 03:20:53. Allow roughly twelve hours for 30 cells at that throughput plus
gates. One thread per worker, pool 3 or 2 as memory allows, 2 GiB minimum.
Shared work and evaluation stay fixed. Skipping an identical no-fork branch
would change M3 execution and eliminate a live check, so keep it. Bound
submissions to pool width to avoid work beyond futility.
