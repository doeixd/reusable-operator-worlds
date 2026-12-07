# M4: sealed confirmation of the repaired end-of-stream motif cycle (Tier 2, rotated family)

Status: FROZEN on commit, 2026-12-07; no sealed world has been generated, inspected or summarized. PI decision 25 (2026-12-07)
approved option (a), a sealed test of M3's repaired motif cycle on a new band. Runner
`row.experiments.m4_sealed_motif_cycle`; independent scorer `row.experiments.score_m4_sealed_motif_cycle`; tests
`tests/test_m4_sealed_motif_cycle.py`. Output `reports/m4_sealed_motif_cycle.json`, score
`reports/m4_sealed_motif_cycle_score.json`, run records `reports/m4_sealed_motif_cycle_20261207/`.

# Question

On untouched worlds, does M3's full repaired pipeline (wake, short-task exhaustive re-route, learner-side slot FORK,
3-grams mined from the learner's own shallow routes, deep macro re-route, sleep) solve in-stream depth-9 motif tasks
reliably where the paired primitive-level incumbent does not? The confirmand is the FULL PIPELINE contrast, not the
fork's rescue value: M3 had `rescue` 0/9, and this plan does not claim to repair that missing estimand.

# Sealed band and construction

- New sealed band: worlds 1130-1159. A tracked-source search on 2026-12-07 found no world/SeedSequence use of these
  integers. Only worlds 1130-1139 enter M4; 1140-1159 remain sealed for a successor. Reserved band 960-989 is not
  touched, and development world 99 is used only for the dry run.
- Ten worlds x streams 0, 1, 2 = 30 sealed cells. Each cell calls M3's committed `m3_fork_cycle.run_cell` unchanged.
  Its stream is `motif_stream.build_stream_with_deep(w, s, 48)`: 364 tasks (60 length-1 and 64 length-2 anchors,
  192 shallow motif tasks of depth 3-5, 48 depth-9 tasks), with M3's order, wake, reservoir and replay seeds.
- After the common exhaustive re-route of tasks of length <= 5, three paired branches from the same model:
  `INC` (SY1 descent + one/two-position polish), `CYC` (M2's mined-macro cycle), and `FCYC` (M3's FORK then the same
  cycle). `WAKE` is recorded only. Constants are M3's exactly: `TAU` 0.5, at most 3 forks, 600 slot-fit steps at
  lr 0.01; mining count >= 3, at most 12 grams; 2,000 incumbent optimization steps; polish cap 30,000; O3's 8,192
  sleep updates and 64 retained examples per task.
- Routes and forks fit on reservoir examples only. Every endpoint is terminal-model query NMSE on each task's 256
  held-out evaluation examples. No learner arm reads teacher programs or primitive identities. Teacher-side motif
  images remain diagnostics only.
- Instrument gate: before submitting ANY sealed cell, rerun M3's development cell w87_s0 (a cell in which FORK fired)
  at scale 1. Every field must reproduce `reports/m3_fork_cycle.json` exactly except the three wall-clock fields
  `seconds`, `wake_seconds`, `search_seconds`. Failure gives `UNINTERPRETABLE` and no sealed world is generated.
  This anchor is not part of the 30-stream denominator or any effect estimate.

# Decision rule

Per stream, using only completed sealed cells:
- deep solved fraction = share of 48 deep tasks with terminal query NMSE < 0.20;
- `formed` = `FCYC` median shallow query NMSE < 0.05;
- `incumbent solves` = `INC` solved fraction >= 0.8;
- `repaired solves` = `FCYC` solved fraction >= 0.8;
- `paired gain` = `FCYC` minus `INC` solved fraction >= 0.5;
- `harm` = `CYC` >= 0.8 and `FCYC` < 0.8; `rescue` is the reverse pattern, recorded beside the rule.

Labels, in order (exhaustive and exclusive):
1. `UNINTERPRETABLE`: the development anchor does not reproduce;
2. `FORMATION_BROKEN`: three completed streams are unformed, or all 30 complete with fewer than 28 formed;
3. `NO_NECESSITY`: incumbent solves in at least 28 of 30;
4. `REPAIR_HARMS`: harm in at least 2 of 30;
5. `SEALED_REPAIRED_CYCLE_SOLVES`: ALL 30 cells complete, repaired solves >= 28 AND paired gain >= 28;
6. `PARTIAL` otherwise.

An unexecuted cell is not evidence of formation failure or any other mechanism. No positive label is possible with a
missing sealed cell. Record beside the rule: per-world and per-stream outcomes, every per-task value, `CYC` solves,
rescue, forks and their rounds, anchor misfit, alphabets and motif images, search seconds and prequential cost.
The fork's rescue value is not confirmed unless a future design actually supplies formation failures.

# Baselines and sample size

- M2 (registered development): plain `CYC` solved 6/9 streams; incumbent 0/9. M3 (registered development): `FCYC`
  solved 9/9 (1.00 x8, 0.96), `CYC` also 9/9, `INC` 0/9, harm 0, rescue 0; FORK fired in two streams. Across M2+M3,
  the incumbent solved 0/864 deep tasks. Fork sizing rescued M2's three failed streams but was designed on them and
  is not evidence.
- Thresholds remain M3's measured ones: solved 0.20 sits above successful deep scores (M3 worst successful stream
  0.96 solved fraction) and far below the incumbent's ~1.5 NMSE; formed 0.05 is the same shallow-formation bar.
  Per-stream 0.8 and paired-gain 0.5 separate the measured ~1.0 and 0 outcomes.
- The 28/30 bar was sized by the exact binomial tail before any sealed world existed: under streams working
  independently with probability 0.80, P(successes >= 28) = 0.04418; at 0.95 it is 0.81218. At 2/3 and 0.90 the
  corresponding tails are 0.00065 and 0.41135. Thus the design meets false-fire <= 5% at an 80% null and detection
  >= 80% at a 95% effect; it is deliberately underpowered at 90%, which will not be described as confirmation.
- M3's completed cells took 3,262-5,056 seconds; 30 cells at pool 3 are approximately 9-14 hours plus the ~1.5-hour
  serial anchor. Durable artifacts are about 0.014 GiB/cell at M3's measured size, under 0.5 GiB total. Performance
  pass: M3's wake dominates; its common short re-route is shared, all branches use the same reservoir and sleep
  budget, and CYC already costs less search than INC. No bitwise-identical hot-path change is introduced. Pool size
  does not affect results; no jobs beyond the serial anchor run concurrently with it.

# Necessity

The behaviour is FORK + mining + macro re-routing before sleep. The paired refuser is `INC`, the strongest measured
primitive-level incumbent, with the same wake, common short re-route, retained examples and sleep. Its measured
refusal cost on the scale of all 48 deep tasks per stream is total loss in M2+M3 (0/864 tasks) against nearly all
solved by the cycle. `CYC` additionally separates the plain cycle from the repaired cycle for harm/rescue diagnostics.
Cheaper impostors are wake routes (recorded), exhaustive depth-9 search (12^9 routes, priced rather than run), random
alphabets (M0/M1 sizing ~1.4), and more sleep without macro re-routing (already inside INC). Search budgets are not
stacked in FCYC's favour: M2/M3 measured CYC search below INC. The difficulty band is fixed at depth 9, above the
primitive incumbent's measured depth-7 failure region; shallow tasks stay within exact enumeration's range.

# Opportunity gate

FCYC can fail through formation, missing or aliased motifs, lack of a free compatible slot, a fork that does not
generalize into compositions, macro routes that sleep cannot repair, or world-level failures. INC can succeed if a
fresh library makes depth-9 routes findable. FORK can harm a previously working CYC stream, which is why CYC remains
paired. The result is not definitional: no arm reads the teacher, mining uses learner routes only, and evaluation
examples are never fit. The ten sealed worlds were not used to select TAU, the alphabet rule, thresholds or sample size.

# Discriminating power

The registered label rule is applied to 20,000 synthetic 30-stream sets per scenario (seed 2713). Independent
Bernoulli task successes are sampled by their exact binomial counts (distribution-identical to generating every task,
without per-task dictionary overhead). Each stream is formed with probability p_f; FCYC works with probability p_w
and then solves each deep task with rate q_w; INC solves
with rate q_i; CYC works with probability p_c when FCYC works and p_h otherwise (a harmed stream). Futility stops
preserve whether `SEALED_REPAIRED_CYCLE_SOLVES` is reachable, so complete-set simulation gives exact false-fire and
detection rates for that confirmand. A primary stop can truncate later evidence about negative mechanism labels;
other-label probabilities below are complete-set references, and a stopped run reports only mechanisms determined
by its observed cells. Artifact: `reports/m4_sealed_design/discrimination.json`, generated by
`python -m row.experiments.m4_sealed_motif_cycle --discrimination`.

| sampler (p_f, p_w, q_w, q_i, p_c, p_h) | `SEALED_REPAIRED_CYCLE_SOLVES` | other labels |
|---|---|---|
| null: half of streams (1, .5, .97, 0, .7, 0) | 0.00000 | PARTIAL 1.00000 |
| null: two thirds (1, 2/3, .97, 0, .7, 0) | 0.00030 | PARTIAL 0.99970 |
| null: 80% of streams (1, .8, .97, 0, .7, 0) | 0.04510 | PARTIAL 0.95490 |
| null: incumbent also (1, 1, .97, .9, 1, 0) | 0.00000 | NO_NECESSITY 0.98265, PARTIAL 0.01735 |
| null: formation 80%, deep always works (.8, 1, .97, 0, .7, 0) | 0.04445 | FORMATION_BROKEN 0.95555 |
| null: harm 30% (1, .7, .97, 0, .7, 1) | 0.00065 | REPAIR_HARMS 0.99935 |
| effect: sizing (1, 1, 1, 0, .7, 0) | 1.00000 | |
| effect: 95% of streams (1, .95, .97, 0, .7, 0) | 0.81130 | PARTIAL 0.18870 |
| effect: 90% of streams (1, .9, .97, 0, .7, 0) | 0.41315 | PARTIAL 0.58685 |
| effect: 90% of tasks (1, 1, .9, 0, .7, 0) | 0.93910 | REPAIR_HARMS 0.05675, PARTIAL 0.00415 |

Measured false-fire is 4.51% at the registered 80% null and 0.03% at two thirds; detection is 81.13% at 95%,
1.0 at sizing and 93.91% at 90% per-task success. It is only 41.32% at 90% of streams, as the exact tail predicted.
The independent formation null confirms in 4.445% of draws because formation and deep success are independent in
that sampler and the claim requires both; it is not evidence about their real dependence. Harm is detected in 99.935%
of its 30%-harm null draws. The 90%-of-tasks row also shows why harm remains a separate label rather than being
hidden inside a high aggregate success rate.

The simulation does not cover dependence among three streams of one world, which share motifs and anchors; per-world
results will be reported and one world can remove three streams together. It also does not detect implementation or
instrument errors: those are addressed by the exact development anchor, M3's cell validation, independent scoring,
held-out evaluation and protocol fingerprints. The independent formation/deep-success sampler is a design model
only; it is not evidence that the real mechanisms are independent.

# Restartability, early stops and acceptance

Each (world, stream) cell is durable and atomic with a protocol fingerprint covering the M4 and M3 plans, config,
committed M3 report, tracked M3 dry-reference cells, launch commit, constants, worlds, streams and all implementation
hashes. Relaunching the exact
command validates and reuses complete cells and refuses any mismatch. Parent-written append-only `run.log`, atomic
`status.json`, `run.pid`, `exit.json` and durable `error.json` are required. Launch detached with pool 3 (2 if memory
requires) and a 2.0 GiB free-memory precondition; operational records are copied into the report directory.

Registered early stops are FUTILITY ONLY:
- anchor mismatch: stop before sealed submission, `UNINTERPRETABLE`;
- three unformed streams: `FORMATION_BROKEN` determined;
- two harms: `REPAIR_HARMS` determined;
- 28 incumbent-solve streams: `NO_NECESSITY` determined;
- three FCYC-solve or paired-gain failures: confirmation impossible, stop; final label follows the rule above.
Pending cells are cancelled; running cells finish and are validated. There is no early positive stop. The dry run
uses development world 99, streams 0 and 1 at scale 16, and must reproduce both committed M3 dry records in
`reports/m3_fork_cycle_20261029/dry_cells/` under the same non-timing comparison. Interrupt after one cell, kill any orphan workers of the interrupted parent, relaunch,
and require byte-identical cell reuse before launch.

Pre-freeze validation: M4's 10 targeted tests pass. The full suite ran 770 tests; 764 completed without error and
six historical O2/O3/O4 artifact-loading tests errored on terminals deleted during the earlier PI-approved artifact
cleanup (`reports/m4_sealed_design/full_tests_20261207.txt`). Those unrelated tests were not rewritten during M4
preparation. Accept a verdict only after exit 0; the exact anchor passes; all non-stopped cells validate; the independent scorer
recomputes every count, stop and label and agrees; finite per-task metrics and cell counts pass; and
`check_prereg.py`, `check_adequacy.py` and `check_invalid.py` pass. A stopped negative run is complete as an
experiment but has `complete: false` to mark the stopped protocol; any missing cells are disclosed.

# What it licenses, and limits

`SEALED_REPAIRED_CYCLE_SOLVES` confirms on this generator that the full repaired end-of-stream motif cycle solves
in-stream deep motif tasks in at least 28/30 streams where primitive-level re-routing fails. It does NOT confirm the
fork's rescue necessity, mid-stream operation, export to unseen motif distributions, synthesis, or generality beyond
this rotated motif family. `PARTIAL` and negative labels are results; per-world and per-stream failure modes are
reported before any successor is designed. Terminology remains route optimization over mined macros plus slot repair,
not program synthesis.
