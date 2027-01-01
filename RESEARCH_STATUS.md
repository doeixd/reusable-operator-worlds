# ROW research status: what is live, blocked, pending, closed

This is an INDEX, rewritten in place whenever a line of research changes state,
and committed with the change that caused it. The scientific record lives
elsewhere and is append-only: verdicts, hypotheses and corrections in
`PREDICTIONS.md`; completed steps in `PROGRESS.md`; results in `reports/`. If
this file disagrees with those, they win and this file is stale.

# Light guidance for the synthesis line (PI steering, 2026-12-28)

Keep the forest in view while running exploratory diagnostics.

- **State the bet each session.** Before starting, write one line: what the
  test would show, and the result that would change direction. Drop an
  experiment whose outcome cannot change a decision.
- **Stop rule for the composite-only line.** The next test compares pooled and
  individual nonlinear pair fits on fresh intermediate states. Clear
  improvement (fresh state NMSE well below the current .35 median, moving
  toward the .05 task target) is the only reason to continue this line. If
  pooled fits do not clearly improve fresh states, do not add a third fitting
  variant: stop and leave the PI a decision separating data/sample size,
  parameterization, optimizer and identifiability.
- **Graduation.** This line stays Tier 0 exploratory on development worlds,
  with no sealed seeds, until a frozen-map fresh-task pass exists. If a
  positive appears, replicate it on a second development world before scaling.
- **Periodic forest check.** After a negative at the level of the approach,
  step back to the unifying question: can experience let a learner solve
  harder new tasks for the same budget? Name which assumption binds before
  choosing the next experiment.

# Saved suffix optimization, 2027-01-01

Exploratory, reports/context71_20261231/curvature.txt. All four
single-block maps still admit training loss descent. Three also
have negative curvature, including both world 72 failures. The
fourth transfers well despite a large gradient. Training diagnostics
alone cannot certify fresh programs. Pause fitting and scaling for
the PI choice below. If testing evidence allocation, compare fresh
execution and residual optimization error together at fixed coverage
and compute. No active run. M4 closed.

# Frozen suffix diagnostic, 2026-12-31

Tier 0, reports/context71_20261231. Both world 72 one-block maps
fail on fresh familiar states. All four singletons across 71 and 72
miss attainable training losses even on the actual estimated prefix
states. The present fitting procedure leaves error before transfer.
This does not settle identification from sparse examples. One world
also lacks coverage. The PI choice below remains open. If testing
evidence allocation, distinguish attainable training loss from fresh
execution at fixed coverage. No fitting or scaling pending. M4 closed.

# Matched recurrence, 2026-12-30

Tier 0 exploratory, reports/pair71_20261228/README.md and balanced
reports. The Dec 28 pooled state test and fresh replication passed.
Matching pair and triple repetition with independent inputs preserved
exact linear length ranking given counts. Frozen execution below .05
fell to 13/24 and 1/24 on new panels, versus repeat alone 1 and 0.
Exhaustive selection could rescue none. Oracle swaps on unchanged
routes implicate weak single-block suffix functions. One world also
lacked a represented final operation. No batch pending. M4 closed.

Pause scaling and fitting changes. The PI choice is whether to change
the training evidence or the assumptions used to estimate functions.
A discriminating data test would redistribute a fixed example budget
over independent prefix contexts, holding coverage and the fits fixed
in design, then check fresh execution against repeated contexts. A
benefit would support diversity as a lever. Failure would weaken that
explanation. No third fitting variant or sealed work proposed.

# Mixed training lengths, 2026-12-29

Tier 0 exploratory, reports/pair71_20261228/mixed71.json and
mixed72.json. The pooled state gate and second-world replication
above are complete. Without explicit training lengths both worlds
reproduced the previous frozen maps exactly, solving 24/24 each
from one example versus whole 8/24. Task boundaries, two-stage
prefix model, six suffix groups, family and search remain supplied.
Only pairs repeat by design. Cross-fitted linear error also separates
all pairs and triples given counts. No batch pending. M4 stays closed.

Next test whether recurrence is acting as a length label. First
audit a matched development split with repeated triples as well as
pairs, independent input draws and enough usable prefixes. Compare
recurrence against linear error ranking and given lengths on common
fresh tasks at the same search cap. If a simple cue still suffices,
do not credit general structure inference. No sealed allocation.

# Frozen composite-only transfer, 2026-12-28

Exploratory, reports/pair71_20261228/. Pooling cleared the state gate.
The first .35 cutoff failed 0/24. A post-hoc rule retaining the lower
cluster across the largest training residual gap passed on a disjoint
panel and repeated unchanged on development world 72. Worlds 71 and
72 each solved 24/24 from one example below .05, including all 16
untileable by the exact whole-task dictionary. No isolated operators
shown. Supplied training lengths, task boundaries, tanh family, six
groups, grammar and exhaustive search. No learned writer or lifetime
cost claim. No batch pending. M4 and G1V remain closed.

Next test dependence on supplied training lengths. First check whether
repeated composites alone distinguish usable prefixes in the mixed
pool without labels. Compare frozen fresh execution against the
length-given method and whole-task search under the same cap. Stay
exploratory. No scaling or sealed allocation implied.

# Frozen suffix execution, 2026-12-27

Exploratory world 71, reports/compose71_20261227/. Zero of 24 fresh
tasks passed .20 even with perfect selection over 2,800 programs.
Output means alone matched 53/64 peers. Correctly selected linear
prefixes still produced median .354 state error. No active batch.
Next test whether pooling recurrent pairs identified from examples
and fitting nonlinear pair functions can improve fresh state prediction
before repeating suffix fits. Compare individual and pooled fits on
the same new inputs. Keep labels evaluation-only. M4 and G1V closed.

# Shared final operations, 2026-12-26

Exploratory world 71, reports/suffix71_20261226/. Both mutual prediction
methods matched the last operation on 64/64 peer links. Combined links
split six operations into seven groups. Prefix identification remains
partial (42/53 available with random features). No active batch.
Next compare output covariance alone against peer matching on identical
training rows. Then test frozen inferred maps on fresh untileable and
tileable tasks against whole-task search with matched budgets. Time a
single BLAS-limited block before further grid work. M4 and G1V closed.

# Composite-only prefix screen, 2026-12-25

Exploratory world 71, reports/composite71_20261225/. Exact whole
composites covered only 8/24 prior targets. Random features identified
23/53 available prefixes but low residual did not reliably flag correct
matches. No running experiment. Next test whether candidate suffix maps
agree across independent triples on common inputs, against shifted
outputs and simple residual ranking. Select with training pairs alone.
Only then test a frozen inferred library on new untileable programs
and matched tileable controls under equal search budgets. M4 and G1V
remain closed.

# Nonlinear anchor baseline, 2026-12-23

Exploratory, reports/anchor71_20261223/. Offline single-step fits
solved 24/24 fresh mixed-length tasks below .05 from one example on
world 71. Repaired slots solved none at .05 under identical search.
A post-hoc screen based on linear fit recovered all single-step groups
without length labels in five worlds. Using it directly solved 96/96
additional tasks on worlds 72–75. Task boundaries, six groups, tanh
family, grammar, cap and exhaustive search are supplied. No active run.

Next test composition without isolated examples. First count targets
that cannot be tiled by observed complete shorter programs, and check
whether the available composite examples constrain a usable basis.
Keep a matched whole-task search control. G1V and M4 remain closed.

# Fresh nonlinear composition, 2026-12-21

Exploratory world 71, reports/g1v71_transfer_20261221/. After exact G1V
reconstruction, exhaustive search from two examples solved 24/24 unseen
four-step programs at query NMSE below .20. Wake had zero passing routes
even with perfect selection. No selected program cleared .05. G1V stays
FAILS. No running batch. Next test a simpler nonlinear library fitted to
single-step examples on fresh mixed lengths with matched search. This
remains investigator-designed search with a supplied cap and grammar.

# Fresh-task synthesis after M4, 2026-12-20

**Exploratory.** On M1 world 83 a library of affine maps fitted to single-step
tasks solved 24/24 held-out depth-nine tasks from one pair each, searching
lengths 1–9 without motifs. Whole-task fits also sufficed with boundaries.
On 24 more pairs, both solved the fresh motif triples. With the same
primitive counts but all motifs excluded, single steps still solved 24/24
and whole triples 0/24. None of the available 216 whole triples passed on
any shifted task. Search and setup costs differ. See
`reports/m1_affine_20261220/README.md` and
`reports/m1_transfer_20261220/README.md`, and the latest ledger entries
for the M1 correction and M3 route and exposure audits.

The next decision is whether nonlinear operators support **fresh** programs
where the affine alternative cannot execute. On G1V's trained tasks a fixed
affine program cannot reach .20, while the archived neural terminal cleared
that descriptive bar on 319/320. G1V remains closed at its failed .05 rule.
For a separate exploratory design, first verify a development terminal
reconstruction and exclude trained and probed programs. Compare execution,
ordinary search and simpler estimators before investing in a learned writer.
No successor is registered or running. Keep the V1 lifetime ledger separate.

# M4 closed, 2026-12-20 Eastern

**SEALED_REPAIRED_CYCLE_SOLVES** at 343a0f2. Amendment 1, stream 0 only,
1130–1159 spent. All 30 worlds formed, solved and gained. INC passed 0,
plain CYC 22. Eight rescues and zero harms at world level are diagnostics.
The supervisor finished scoring, independent review passed and no resume
is pending. Do not rerun the sealed band. See PREDICTIONS.md and
`reports/m4_sealed_motif_cycle_v2_20261218/README.md`.

M4 tested repair on tasks already in the stream. The next question is
which executable programs the learner can infer for fresh tasks under
matched budgets. Decision 18 remains deferred.

# Earlier work through 2026-12-07

The `tanh` line stopped at G1V (`FAILS`, 2026-10-18). SY0 (Tier 0, re-analysis of E5.1's per-task cache): `OPPORTUNITY` - ~40% of depth-7-10 tasks are never brought within 0.15 log units of the oracle route by route optimization at <= 2000 steps; this corrects the 'search does not degrade' reading of E5.1 (world geometric means hid a bimodal per-task outcome). E1 discrete libraries rebuilt from committed code (gate R0 reproduces all 192 E5.1 cells). SY1 (Tier 0): `SEARCH_FAILURE_NOT_LOCALLY_REPAIRABLE` - all 40 deep hard tasks are search failures (the oracle route fits the support better), and a single-position polish repairs 26/40, taking depth 7-10 from 55/96 to 82/96 solved; the incumbent is now OPT + polish and the residual is ~15%. Residual sizing: a two-position polish solves the rest, so descent + polish solves 96/96 at depths 7-10 on the canonical family; no straight-line synthesis opportunity there. CF0 (Tier 0, loops, rotated teacher ops): `SEARCH_BINDS` as registered, but a straight-line control fails worse with the same searcher (weak incumbent). CF1 sizing (exploratory): on the rotated family, relaxed descent + polish solves 0/6 straight 7-step programs under every setting; exhaustive search stays exact at ~6x cost per step (13.5 s at depth 7). Decision 23 (motif generator) approved 2026-10-27 ("continue research", recommended default). M0 (Tier 0, teacher operators, worlds 80-82): `MOTIF_OPPORTUNITY` - depth-9 programs of three recurring 3-step motifs: CF1 incumbent 0/36, macros mined from 48 solved shallow tasks per world 36/36 (all motifs recovered), random macros 0/36, uniform-null mining 0/36; mining was near-guaranteed on teacher operators, so the learner-side question is open. M1 sizing (exploratory, world 83 x2): the confirmed pipeline forms a library on the motif stream; macros mined from learner routes reach mapped-route quality on 48/48 held-out depth-9 tasks (~0.04), random macros and the incumbent ~1.4. M2 sizing (exploratory, world 83 s0, deep tasks inside the stream): mined-macro re-route before sleep (CYC) 48/48 below 0.08, wake routes and incumbent re-route 0/48. M2 (Tier 1, `M2_MOTIF_CYCLE_PLAN.md`, worlds 84-86 x 3 streams, 4 labels, CYCLE_SOLVES needs 8/9) FROZEN 2026-10-27, ran 2026-10-27: `PARTIAL` - mined-macro cycle solves deep tasks in 6/9 streams (>= 0.98 in each), bar 8/9; incumbent pipeline 0/9 (0/432 deep tasks per branch); paired gain 8/9; failures are formation failures (w86_s2 anchor-slot collapse, w86_s0 unformed, w85_s2 one aliased primitive). "Cycle solves wherever the library forms" is post-hoc. Decision 24 (a) approved 2026-10-28: slot census of M2 wake terminals (exploratory) - each failed stream has a primitive whose anchors fit no slot (NMSE 1.0-1.7) and 4-6 anchor-free slots exist; fork-repair sizing on the same streams (exploratory, designed on them) rescued 3/3 (0.77/0.52/0.02 -> 1.00/0.96/1.00), no harm 2/2, no-op reproduced M2 exactly. M3 (Tier 1, `M3_FORK_CYCLE_PLAN.md`, worlds 87-89 x 3, INC/CYC/FCYC, REPAIRED_CYCLE_SOLVES needs 8/9 and harm < 2) FROZEN 2026-10-29, ran 2026-10-29: `REPAIRED_CYCLE_SOLVES` - repaired cycle 9/9 streams (1.00 x8, 0.96), incumbent 0/9 (0/864 deep tasks across M2+M3), harm 0, rescue 0: the plain cycle also solved 9/9 on these worlds, so the repair is shown harmless (and library-improving where it fired, 2 streams) but its rescue value rests on the exploratory sizing only. Decision 25 (a) approved 2026-12-07: prepare M4, a sealed test of the repaired motif cycle on new band 1130-1159. The original 10-world plan was superseded before launch.
**Read `GENERALITY_PROGRAM.md` (current direction), then `SUCCESSOR_LADDER.md` and
`ONLINE_FORMATION_SYNTHESIS.md`.**

**Decision 19 (2026-10-13): generality program.** Every result so far comes from one world family
(six rotated-residual operators, d = 16); recent rungs mostly return "no opportunity on this generator".
Two concurrent tracks (`GENERALITY_PROGRAM.md`): **C-seal**, a sealed confirmation of online control
flow (B2-hard v2 construction, sealed band 1100-1129); **Track G**, a harder generator (G0 design +
Tier 0 census with a bitwise switch to the current world, G1 formation with the confirmed pipeline,
G2 carry the confirmed mechanisms, G3 re-run the necessity censuses that closed rungs). Development
band 6: seeds 70-99. Tracks S and M continue at lower priority.

**C-seal (Tier 2, sealed worlds 1100-1114, 2026-10-13): `CONFIRMED` with `ROOTS_PREVENTED`.** The B2-hard v2
construction on sealed worlds: anchor reproduced bitwise, `GIVEN` 15/15; `ONESTEP` formation 30/30, wake AUC 1.000,
recall 0.995, specificity 1.000, loops below 0.38 in 30/30; rooted cells 0/30 against `ZERO` 3/15 (development 7/9).
Discovery costs ~4% on loops against being told. First sealed confirmation of online control flow, on this generator
only. `PREDICTIONS.md`, `reports/b2_sealed.json`.

**G0 generator census (Tier 0, worlds 70-72, 2026-10-13): `NO_CANDIDATE`.** 39 variants of the rotated generator
(alpha to 1.5, hidden gain to 4, 6-12 primitives, a shared rotation component `m`). Linear predictability of a computed
state from the input never drops below 0.958 (bar 0.90): the family itself is near-orthogonal. Route inference becomes
non-trivial only with shared rotations (`m >= 4`), which also destroy depth-1 clustering on an untrained library (ARI
0.03-0.04, bar 0.30).

**G1 formation probe (Tier 1, EXPLORATORY, worlds 70-72, 2026-10-13): `FORMS`.** The confirmed fully online pipeline
(O11) passes on the `m = 4` worlds G0 refused, in 3 of 3 worlds (terminal 0.010-0.030; `m = 0` anchor 0.009-0.012),
and the formed vocabulary recovers operation identity (ARI 0.97-0.98) although an untrained library clusters at
0.03-0.04. Anchors stay necessary (no-anchor 0.54-0.57) and sleep matters more (wake alone fails 2 of 3). Route
inference on the FORMED vocabulary stays close: the best wrong program is within 2-5% NMSE (`m = 0`: 74-153%),
margin 0.7-3.9x against 79-148x, yet exhaustive search on 128 examples still picks programs that generalize (61-64
of 64). One stream per world. `PREDICTIONS.md`, `reports/g1_formation_probe.json`.

**G3a inference census (Tier 0, 2026-10-13): `NO_HEADROOM`.** On the six formed vocabularies (G1's, rebuilt bitwise),
SG0's regret is above its bootstrap floor for 1 of 192 `m = 4` programs at support 128, 0 at 8 and 1 at 2 (`m = 0`: 0
everywhere); identifiability does not fall from 128 examples to 2. Targets are noiseless, so a small runner-up margin
is not data-limited ambiguity: two examples exclude every wrong route that is not a near tie. Learned inference has no
opportunity on `m = 4`. `PREDICTIONS.md`, `reports/g3a_inference_census.json`.

**G3b noise census (Tier 0, 2026-10-14): `HIGH_NOISE_ONLY`.** Adding observation noise to the support of the same six
vocabularies makes route choice bind on `m = 4` only with 2 examples and noise at least 30% of the signal (bind
fraction 0.130 at `v = 0.3`, 0.385 at 1.0; `m = 0` 0.057 at 1.0 only); with 8 examples it stays below 0.021 at every
level. Decision 21 closed: the learned-inference line is closed in this program as unmeasurable on this family, not
refuted. `PREDICTIONS.md`, `reports/g3b_noise_census.json`.

**G0F operator-form census (Tier 0, 2026-10-13): `SELECTED` `tanh2`.** Dropping the identity skip (`tanh` form) or
gating multiplicatively moves linear predictability of a computed state from 0.978 to 0.80-0.89 while keeping
untrained same-form clustering and single-operator learnability; folds barely move it. Modest: `tanh2` is 0.023 below
the 0.90 bar. No form makes inference harder (S2 1.7-2.1). `PREDICTIONS.md`, `reports/g0f_form_census.json`.

**G1T tanh-form formation probe (Tier 1, EXPLORATORY, worlds 70-72, 2026-10-14): `FAILS`.** Teacher and a same-form
learner (`c Q tanh(A z + b)`), O11's four mechanism arms plus the curriculum and no-anchor arms, at the rotated form's
hyperparameters: 0/3 in every arm (confirmed pipeline 0.39-0.42; curriculum 0.49-0.58; rotated on the same worlds
0.009-0.012). Identity forms (`d1_ari` 0.98-1.00); fit does not: depth-1 tasks sit at 0.13-0.16 after sleep and the
error compounds with depth. Interventions keep their rotated ordering; sleep alone matches the full pipeline here.
Next, by the plan's FAILS branch: learner-side sizing (learning rate, initial gain) on one world. `PREDICTIONS.md`,
`reports/g1t_tanh_formation.json`.

**G1S tanh sizing (Tier 1, EXPLORATORY, world 70, 2026-10-15): `IMPROVES`.** Learning rate x initial gain, wake then
sleep. At lr 0.003, gain 1 slept depth-1 error falls from 0.131 to 0.025 (identity intact) and depth 3 from 0.405 to
0.184; lr 0.01 collapses (~1.0); gain 2 is worse everywhere. The gain came from sleep, not wake. Error still compounds
(x2.7 per step). Next: sleep length, then wake updates, at the chosen setting. The run directory was deleted before
recording; scored from the report's embedded records (disclosed). `PREDICTIONS.md`, `reports/g1s_tanh_sizing.json`.

**G1S2 tanh budget (Tier 1, EXPLORATORY, world 70, 2026-10-17): `IMPROVES`.** Sleep 8k -> 65k at wake u = 1 takes the
slept terminal 0.184 -> 0.092 with diminishing returns; two wake updates per example breaks wake (1.075). Post hoc the
depth-3 failure is bimodal: 20 of 64 tasks at 0.71-1.06, the rest 0.06-0.11, depth 1 / 2 at 0.017 / 0.045. The collapsed
block looks like stale routes, which neither sizing rung re-routed. `PREDICTIONS.md`, `reports/g1s2_tanh_budget.json`.

**G1R tanh re-route census (Tier 0, world 70, 2026-10-17): `STALE_ONLY`.** On G1S2's saved wake terminals, re-routing
rescues all 54 collapsed depth-3 tasks, and re-route-then-sleep reaches 0.066 (u1) / 0.054 (u2) at 65k sleep updates,
depth 1 / 2 / 3 at 0.010 / 0.027 / 0.054 at best. The collapse was stale routes, as on the rotated form; the remaining
gap to 0.05 is accuracy. Decision 22 pending. `PREDICTIONS.md`, `reports/g1r_tanh_reroute.json`.

**G1V tanh formation probe (Tier 1, worlds 71-75, 2026-10-18): `FAILS`, and the `tanh` line stops.** The full pipeline
lands all five fresh worlds at 0.054-0.067 (depth 1 / 2 / 3 about 0.012 / 0.029 / 0.058), with ARI 1.00 and no
collapsed task. Structurally formed, but just short on accuracy, consistently. `PREDICTIONS.md`, `reports/g1v_tanh_probe.json`.

**Successor ladder opened (2026-10-05, issues #2-#5):** `SUCCESSOR_LADDER.md`.
Baseline learner = anchors + wake + re-routing + sleep. Tracks: control flow
(#3) first, self-curriculum (#4), procedural memory (#5). Two Tier 0 censuses:
- **C0:** a repeated learned operator drifts about linearly (0.030 at 8
  applications, 0.19 at 32); execution is clean to about 8.
- **A1:** sleep absorbs random route error up to about half the tasks one
  position off, but not stale routes (coherent error): approximate re-routing is
  enough.

**Terminology (PI, 2026-10-05):** routing is program selection, not control
flow; the ladder now separates straight-line rungs (C0-C3) from control-flow
rungs (B0-B3). **B0:** branch tasks need state-conditional routing (no single
route below 1.0 median, oracle branch 0.006-0.011); the branch decision is
learnable from ~512 support examples (B0b, post hoc). **B1 (Tier 1, offline): LEARNABLE, 178/192.** Branch structure and decision are
both recoverable from support data on a formed vocabulary; the residual is
decisions on intermediate states (MID 83/96). **B1g (Tier 1, offline): GRADIENT_FINDS, 173/192.** **B1-online (Tier 1,
worlds 44-46): ONLINE_BRANCHES, 9/9 paired, formation 9/9.** A learner forms the
vocabulary and learns branch decisions online (branch 0.23 against 1.02 under
refusal; canonical 0.0111, as without branches); forcing branches into one route
triples straight-line error. Post-hoc gate check: ~89% correct. **Design critique
(PI, "Too easy?"):** the paired clause was near-guaranteed and branch identity was
given. **B1-hard (Tier 1, worlds 44-46, 2026-10-10): `DISCOVERS`.** With a gate
and a usage cost on EVERY task and no branch identity, wake puts state-dependent
gates on the branch tasks (gate-norm AUC median 0.973, every cell >= 0.953);
formation 9/9; branch 0.235, the same as with identity given (0.233); a
capacity-matched constant-mix control equals refusal (branch 1.01). Recall and
specificity were near-guaranteed by the end-of-stream data test (registered
before data). Still 0/432 branch tasks below 0.05 at 128 examples (decision
boundary, not discovery). **B1-mid Tier 0 (2026-10-10): necessity FAILS.**
A linear decision on any computed state is ~97-98% linear in the input on this
substrate (prefix depth 1-8), and an input-gate impostor ties the mid-state gate
(0.194 vs 0.198 at 128 examples; 0.088 vs 0.097 at 512). B1-mid is not run.
**B2 Tier 0 (2026-10-10): iteration NECESSARY, opportunity yes.** On rebuilt
final B1-online libraries (exact reproduction gate), a `while w.z > 0: z = P(z)`
loop (K = 6) with a learned linear halting predicate reaches 0.126 at 128 support
(0.071 at 512) against 0.49 (0.26) for an input-gated unrolled impostor and 1.02
for one route; loop wins 108/108; true-predicate ceiling 0.041. Body and loop form are identifiable from support (12/12, no false loops in 24
straight tasks), so B2 offline is skipped as near-guaranteed. **B2-online (Tier 1, worlds 44-46, 2026-10-10): `FORMATION_BROKEN`,** k_formation 4/9 (controls 9/9). Wake learns state-dependent halting (n_wake 9/9, wake loop 0.52 vs 1.44 for the constant-count control), but the end-of-stream loop re-fit + sleep leaves the vocabulary at 0.065 (controls 0.013-0.016) and the loops at 0.33; LOOP's vocabulary was no worse after wake (0.084 vs 0.110/0.235). **Localization (Tier 0, 2026-10-10):** the damage is gradient through the state-reading halting predicate into the library during sleep: detaching the predicate's input restores formation 9/9 (0.014) and improves loops (0.26 vs 0.33); freezing the halting parameters does not. **B2-online v2 (Tier 1, band 5 worlds 50-52, 2026-10-11): `LOOPS_ONLINE` with `DETACH_PROTECTS`,** all four clauses 9/9: with the predicate reading the detached state in wake and sleep the vocabulary forms 9/9 (0.011; v1's construction as paired control 2/9, 0.068), wake loops beat the constant-count control 9/9 (0.54 vs 1.47), terminal loops 0.255 (bar 0.38, near-guaranteed; 64-support loop form 0.214; no loop task below 0.05). Exploratory, loop identity given. **B2-hard (Tier 1, band 5 worlds 53-55, 2026-10-11): `FORMATION_BROKEN`,** k_formation 6/9; the discovery clauses would have passed (wake AUC 0.983, recall 0.905, specificity 1.000, n_control 9/9). The damage is not state reading: ALLCOUNT (same iteration machinery on all 108 candidates, no state access) also forms 6/9, and both candidate arms' wake vocabulary is broken (1.91 / 1.87 against GIVEN 0.046, which forms 9/9). The common factor is iteration machinery on the 60 anchors, which starts as a 50/50 continue mixture. Exploratory. **Root census (Tier 0, post hoc, 2026-10-12, `reports/b2h_root_census.json`):** every failing cell's library holds a ROOT slot (anchors of 1-3 operations fit only by L = 2-3 iterations), and depth-3 tasks using a rooted operation fail; restricting count forms to one step at end of stream repairs 3 of 6 failing cells (ALLLOOP 8/9, ALLCOUNT 7/9), breaks none, and cannot fix deep or multiple roots, so the fix belongs in wake. **Wake census (2026-10-12, `reports/b2h_wake_census.json`):** a rooted operation at the end of wake marks exactly the 6 failing cells (0 of 12 passing, 0 of 9 GIVEN); the rest of the candidate arms' broken wake vocabulary (1.9) is stale routes that re-routing alone repairs (~0.07). **B2-hard v2 (Tier 1, band 5 worlds 57-59, 2026-10-12): `DISCOVERS` with `ROOTS_PREVENTED`,** all clauses passing: with every candidate starting at the one-step form (`halt_init=4`), formation 9/9, wake AUC 1.000, recall 0.986, specificity 1.000, n_terminal 9/9; rooted cells ONESTEP 0/9 against ZERO (zero start, same end of stream) 7/9, which formed 5/9 with every failure rooted (4/4); cost of discovery against GIVEN about 6% on loops (0.293 vs 0.276), none on the vocabulary (0.0158 vs 0.0147). Exploratory. **B2-depth2 census (Tier 0, 2026-10-12, `reports/b2d2_necessity_census.json`):** on the rebuilt B2-hard v2 final libraries (gates 3/3), a two-step-body loop beats one route, the input-picked count and the best one-slot loop in 108/108 tasks (0.164 vs 1.02 / 0.51 / 1.69 at n = 128); the body is found by search 108/108 (margin ~52x, too easy); execution drift binds (oracle 0.083, 0.07 at one body application to 0.42 at four; 8/108 oracle loops below 0.05). **B2-depth2 sizing (Tier 1, world 60, 2026-10-12, `reports/b2d2_sizing.json`):** one cell per arm; with two-step-body loops in the stream both arms form (canonical 0.018 not told, 0.011 told), wake AUC 0.979, 43/48 loops kept, 64/64 straight kept straight, no roots; discovery costs more than at depth 1 (loops 0.368 vs 0.286; wake vocabulary 0.24 vs 0.027, mostly stale routes). **B2-depth2 (Tier 1, band 5 worlds 61-63, 2026-10-12): `DISCOVERS`,** all clauses passing: formation 9/9 (canonical 0.0143; told 0.0144), wake AUC 0.990, recall 0.970, specificity 1.000, loops below 0.5 in 9/9 (0.321; told 0.309). The registered cost prediction [1.1, 1.6] FAILED: paired ratio 1.02, as at depth 1. Exploratory. **Next (Claude):** see SUCCESSOR_LADDER.md; the branch gates' plain start has no opportunity (B1-hard already formed 9/9 at no measurable discovery cost), and **B3 (Tier 0, 2026-10-12, `reports/b3_opportunity/census.json`) is not run:** no repeated pattern recurs enough to repay a loop abstraction under E6's alphabet tax (best 6-8 uses against H* 16.8), and a fixed-count REPEAT executes exactly what the tied unrolled route does (definitional). The control-flow track pauses; next is Track S's SC0 census. **C-seal (sealed 1100-1114, 2026-10-13): `CONFIRMED` with `ROOTS_PREVENTED`** (formation 30/30, AUC 1.000, recall 0.995, specificity 1.000, loops 30/30; rooted 0/30 against zero start 3/15); the B2-hard v2 construction is now sealed on this generator. The 64-example re-fit caps loop quality; the absolute bar at ~512 examples stays deferred.

**Track S (self-curriculum). SC0 anchor dose (Tier 1, band 5 world 64, 2026-10-12, plan `68f994d`): `GRADED`.**
Under the confirmed online construction (wake + exhaustive re-route + sleep) inside O2's stream, 4 and 8 length-1
anchors fail 5/5 at the floor (~1.4), 16 passes 2/5 (one near-miss 0.090), 60 passes; floor 0 fails. The online quota
is about the offline one (~16-18); uniform-over-programs sampling (~4.4 anchors at depth 3) is not a competitive
baseline. Exploratory. **SC0b (Tier 1, plan `8402b2b`, 2026-10-13): `LENGTHS_SUFFICE`:** 24, 32 and 40 anchors pass 5/5 (anchor
cell bitwise); per-stream thresholds 16-24. Uniform-over-lengths sampling clears the quota through depth 5 in
this frame, so an adaptive sampler has no terminal-endpoint opportunity. **Track S pauses** (decision 19 puts the
generality program first).

**D2 (Tier 1, depth 5, development worlds 37-43): `TRANSFERS`, 21 of 21.** One
end-of-stream exhaustive re-route pass + sleep formed the depth-5 substrate in
every cell (median 0.0208); sleep alone and wake alone collapsed in all 21. With
D1 and its census, the end-of-stream protocol has passed every development cell
at depths 4 and 5; quality drifts up about 1.4x per added step.

**D1 (Tier 1, depth 4, development worlds 30-36): `TRANSFERS`, 21 of 21.**
Wake + in-stream re-routing + sleep formed the depth-4 substrate in every cell
(median 0.013). Sleep alone and wake alone collapsed in ALL 21 cells (1.3-2.1).
At depth 3 sleep alone passed most cells; at depth 4 it passes none, so
in-stream re-routing goes from helpful to necessary as programs lengthen.

**Tier 0 after D1 (2026-10-05):** O6's END-of-stream protocol (one exhaustive
re-route pass + sleep) also passes 21 of 21 at depth 4 (median 0.0145, 31 s of
search per cell against ~3,090 s in-stream).

**O11 (SEALED, worlds 945-959): `CONFIRMED` (45 of 45) and `ATTRIBUTED` (45 of
45).** Wake + in-stream re-routing of earlier tasks + O3's sleep, with no
end-of-stream route search, passed every sealed cell (median 0.0100, max
0.019) and beat sleep alone in every paired cell (median 0.39x). Sleep alone
38/45, in-stream re-routing alone 40/45, wake alone 14/45, no anchors 0/15.
This is the online-formation line's fully online confirmed result. Band
930-959 is exhausted.

**Also confirmed:** O6 (915-929), wake + end-of-stream re-route + sleep, 45/45.
**O9 (930-944)** showed in-stream re-routing alone removes collapse but is not
reliable without consolidation (37/45).

**Next, needs the PI (decision 17):** the depth rung. In-stream re-routing
needs the length-linear gradient re-router (O7) from depth 4; that needs a
depth-4 world configuration and a new development band (30-49 recommended).


# O11 SEALED (2026-10-04): CONFIRMED + ATTRIBUTED

- Plan `a517af7`, scorer valid. Report `reports/o11_sealed_instream_sleep.json`;
  archive `reports/o11_sealed_instream_sleep_20261004/`.
- `RW_SLEEP` 45/45; beats `SLEEP` 45/45 paired; rescues all 7 sleep failures.


# O10 (Tier 1, 2026-10-04): REPAIRS

- Plan `264abd1`, code `81bb7c2`, scorer valid. Report
  `reports/o10_rw_sleep.json`; archive `reports/o10_rw_sleep_20261004/`.
- `r` 8/8, `b` 0/37; all 45 pass; median 0.0099; 31/45 below O9's
  end-of-stream re-route + sleep.
- Pre-launch dry cell was a target cell (931 s0, 0.0119), disclosed.


# O9 SEALED (2026-10-04): NOT_CONFIRMED + ATTRIBUTED

- Plan `0b9df24`, code `0d8d05b`, scorer valid. Report
  `reports/o9_sealed_online.json`; archive `reports/o9_sealed_online_20261004/`.
- `REROUTE_WAKE` 37/45 (median 0.0143, 0 collapses); `SHUFFLED` 21/45 (5
  collapses); `REROUTE_SLEEP` 45/45 (median 0.0105); `PLAIN` 0/15.
- Attribution 38/45 (30 needed). Failures: 8 near-misses, all repaired by
  end-of-stream re-route + sleep.
- Development (O8) overestimated: 20/21 against 0.82 sealed.


# O8 (Tier 1, 2026-10-03): PREVENTS (rule A), IMPROVES (rule B)

- Plan `b693ea2`, code `608c4c9`, scorer valid. Report
  `reports/o8_instream_reroute.json`; archive
  `reports/o8_instream_reroute_20261003/`.
- `REROUTE_WAKE`: 20 of 21 pass, 20 better than `SHUFFLED`, 1 harmed;
  median terminal 0.0112, 1.15x O5's end-of-stream re-route + sleep.
- `REROUTE_INTERLEAVED`: 19 of 21, 19 better than `INTERLEAVED`, 1 harmed.
- All 3 failures are uniform near-misses (no collapse, at most 1 stale route).
- Tier 0 census before it (`15e120f`): stale routes are early commitments,
  33% in the first third of the stream against 9-10% later.
- Exploratory, design evidence only (worlds 20-26 already carried O3/O5/O7).


# O7 (Tier 1, 2026-09-28): MATCHES_EXHAUSTIVE

- Plan `f3ec82e`, code `724e967`, scorer valid. Report
  `reports/o7_gradient_reroute.json`.
- Target set r = 10/10 (sleep alone 1/10); harm set b = 0/12. The gradient
  terminal is a median 1.08x exhaustive.
- Its depth-3 cost is ~55x exhaustive. The scaling advantage is argued, not
  yet measured.
- Tier 0 censuses: `reports/o7_coordinate_reroute_census.json` and
  `reports/o7b_gradient_reroute_census.json`.


# O6 CLOSED (SEALED): CONFIRMED + ATTRIBUTED (2026-09-28)

- Plan `666f961`, code `9140f90`, 150 cells, scorer valid, all checkers pass.
  Report `reports/o6_sealed_reroute.json`.
- `k_RS` 45/45 (needed 41); `n_better` 44/45 (needed 30). `k_SLEEP` 36,
  `k_SHUFFLED` 13, `PLAIN` 0/15.
- The reserve was lowered to 4.5 GiB on the PI's instruction via an external
  launcher. The runner is unchanged, and this is disclosed in PREDICTIONS and
  PROGRESS.


# O5 (Tier 1, 2026-09-27): COLLAPSE_REPAIRED, 87/87

- Plan `7ec7a28`, code `40d6416`, scorer valid. Report
  `reports/o5_reroute_sleep.json`.
- Collapses 8/8 rescued (terminals 1.06-2.04 -> 0.008-0.016), 0 of 78
  harmed. Pass counts per band: O2 21, O3 21, O4 45 (sleep alone: 20, 20, 38).
- Routes were stale in every learner (14-93 of 188 changed).
- G1 was vacuous (0 cells covered), and this is disclosed.
- Exploratory. Worlds 900-914 are contaminated for this protocol.


# O4 CLOSED (SEALED): NOT_CONFIRMED (2026-09-27)

- Run `b3b02b8`, 105 cells, scorer valid, all checkers pass. Report
  `reports/o4_sealed_confirmation.json`; archive
  `reports/o4_sealed_confirmation_20260927/`.
- `k_SLEEP` = 38/45 (0.84, CI 0.71-0.94) against 41 needed. Without
  consolidation: 16/45 (0.36).
- Descriptive: 21/23 near-miss repair, 0 harmed, 1/6 collapses rescued, and
  5 of 7 residual failures are collapses.
- **Successor direction (development first):** collapse prevention. Leads:
  interleaved consolidation (0 collapses in O3) and early detection with
  retry (O2G).
- Sealed seeds 915-929 remain unused.


# O3 CLOSED: WAKE_SLEEP_RELIABLE, phase EQUIVALENT (2026-09-27)

- Run `f4811a1` (v2), 70 cells, scorer valid, all checkers pass. Report
  `reports/o3_online_sleep_v2.json`; archive
  `reports/o3_online_sleep_v2_20260927/`.
- Passing cells of 21:
  - `SLEEP` 20: the one failure is a collapse;
  - `INTERLEAVED` 17: 3 near-misses plus the same hard cell, no collapse;
  - `SHUFFLED` 8;
  - `PLAIN` 0/7.
- The phase contrast is `EQUIVALENT`: 13/21 cells favour sleep, median ratio
  1.12x. The claim is "retained memory plus consolidation compute", not "sleep".
- All five pre-registered expectations were realised.


# O2 CLOSED: ORDER_FREE_UNRELIABLE (2026-09-26)

- Run `053da52`, 70 cells, exit 0, independent scorer valid, all checkers pass.
  Report `reports/o2_online_reliability.json`; archive
  `reports/o2_online_reliability_20260926/`. Development band 2, worlds 13-19.
- Passing cells out of 21: `SHUFFLED` 9, `STAGED` 12, `MIXED_L1` 4, `PLAIN` 0/7.
- The arms fail differently:
  - `SHUFFLED` mostly misses narrowly (8 of 12 failures in 0.05-0.2, one
    collapse), and its canonical tasks are fitted late.
  - `STAGED` either passes or collapses (3 cells above 2.0).
  - `MIXED_L1` collapses in 6 cells, so length-2 tasks matter online.
- **Consequences, registered before the data:**
  - L1-L8 are CLOSED (ladder decision 7 / status decision 10).
  - O2F (`O2F_ANCHOR_TIMING_CENSUS_PLAN.md`, registered at 0/70 cells) now runs.
    It asks whether early anchor dose predicts which streams form, within
    worlds.


# N1 CLOSED: ANCHORS_SUFFICE, 3 of 3 worlds (2026-09-22)

- **Verdict:** `ANCHORS_SUFFICE`. Run `3d2f5c6`, 12 cells, exit 0, independent
  scorer valid, prereg/invalid/adequacy pass. Report
  `reports/n1_anchor_supply.json`; archive `reports/n1_anchor_supply_2026-09-22/`.
  DEVELOPMENT evidence on worlds 0-2, never confirmatory.

| world | STAGED | INTERLEAVED | SHAM | NONE |
|---|---|---|---|---|
| 0 | 0.00623 | **0.00925** | 1.03669 | 0.95749 |
| 1 | 0.00514 | **0.01011** | 1.06240 | 0.90375 |
| 2 | 0.00725 | **0.00658** | 1.08676 | 0.90367 |

- **Anchors, not order, not volume.** `INTERLEAVED` (anchors at random
  positions, length never revealed) passes 0.05 in all 3 worlds. `SHAM` has the
  same pool, the same examples and verifiably identical minibatch draws, with
  length-3 fillers instead of anchors, and is the WORST arm - worse than the
  64-task floor. All three `STAGED` cells reproduce J1c bitwise.
- **Why it matters:** ordering needs program length, which an online learner
  lacks; an anchor supply needs only that easy tasks be present. SO2-SO4 carried
  the ORDER online. N1 says the order was never the active ingredient, and
  offers review 85's C1 an alternative that needs no confidence signal: inject,
  do not defer.
- **Not established:** anything online; anchor dose, proportion or length; other
  worlds; anything confirmatory.
- **Natural successors:** a Tier 0/1 dose census (how few anchors, of which
  length) on the same harness, then an ONLINE anchor-supply rung - which needs a
  new world band, so decision 5 is live again with a concrete purpose.
- **N1b CLOSED (2026-09-23): `L1_SUFFICES_ONLY`, `k* = 32`.** Length-1 anchors
  alone reach 0.0067-0.0175 (as good as all 124); 64 length-2 anchors do nothing
  (1.12-1.16, no better than none) despite above-chance clustering; 8 mixed
  anchors fail, 32 pass, monotone, no near-threshold cell. Run `fc8a742`, report
  `reports/n1b_anchor_dose.json`. NB1 and NB3 supported, NB2 not.
  **Post hoc (NB4, confounded):** every passing cell's length-1 anchors covered
  all 6 operations, every failing cell's covered <=5 - including one at 5 of 6
  that failed completely. Successor N1c holds anchor count fixed and varies
  coverage.
- **N1c CLOSED (2026-09-23): `K6_INSUFFICIENT`, `COUNT_COMPENSATES` - NB4
  REFUTED.** Six length-1 anchors fail with or without full coverage (1.04-1.09);
  eighteen covering only 5 of 6 operations suffice in 2 of 3 worlds (0.0129,
  0.0259; world 0 at 0.199). The registered split shows that in worlds 1 and 2
  the tasks USING the uncovered operation pass too - the library formed it from
  compositions - and world 0's failure is LOCAL (not-using 0.025, using 1.13).
  N1b's coverage pattern was a count effect. Run `6251a17`, report
  `reports/n1c_anchor_coverage.json`.
- **What the offline anchor line now says an online design needs:** a QUOTA of
  single-operation tasks - bracketed between 6 and roughly 16-18 over a 188-task
  stream at this budget - not their order (N1), not length-2 tasks (N1b), and not
  one for every operation (N1c). The successor is an ONLINE anchor-supply rung,
  which needs a new world band. **Worlds 10-19 were allocated by the PI on
  2026-09-23**. Tier 0 feasibility PASSED (bitwise equivalence at uniform depth
  through the real online lifetime; a mixed-length stream runs end to end).
- **O1 Tier 1 COMPLETE (2026-09-24): LIVE, exploratory.** Run `2e99765`, which
  launched 2026-09-24 after a first attempt failed closed on memory. Scorer valid.
  Report `reports/o1_online_anchor.json`, archive
  `reports/o1_online_anchor_20260924/`. Terminal medians, worlds 10/11/12:
  - `STAGED`: 0.272 / **0.0269** / **0.0188**
  - `SHUFFLED`: **0.0366** / 0.473 / **0.0184**
  - `MIXED_L1`: 0.191 / 0.149 / **0.0358**
  - `PLAIN`: 2.00 / 1.92 / 1.91
  Order is not needed online, and not sufficient for reliability either: the
  two 2-of-3 arms fail in different worlds. Without length-2 tasks, `MIXED_L1`
  passes only 1 of 3 (offline N1b: 3/3). One stream per world, so these are
  indications only.
- **O2 CLOSED (2026-09-26), `ORDER_FREE_UNRELIABLE`, see the O2 section above.** Plan as run: `O2_ONLINE_ANCHOR_RELIABILITY_PLAN.md`.
  Worlds 13-19, three replay streams, arms `SHUFFLED` / `STAGED` (lifetimes only,
  behind a bitwise gate against O1's cells) / `MIXED_L1` / `PLAIN`. Registered
  rule k-of-21: `>= 19` RELIABLE, `<= 16` UNRELIABLE. At the measured
  null (STAGED cell rate 14/24 = 0.583), false-fire is <= 0.021 and detection
  >= 0.838 at four heterogeneity levels. About 3.6 h.
  Gates E1-E5 passed before launch. E1/E2 reproduce O1's world-12 cells bitwise.

# SG0 CLOSED: NO-HEADROOM (2026-09-22)

- **Verdict:** `NO-HEADROOM`, `k = 0` of 36 staged cells against a registered
  `k <= 2` fixed before any data existed. Run `229fb97`, 72 cells, exit 0,
  independent scorer `valid: true`, prereg and invalid checks pass. Report
  `reports/sg0_full_v2.json`; archive `reports/sg0_full_2026-09-22/`; PROGRESS
  and PREDICTIONS 2026-09-22.
- **574 of 576 staged tasks have EXACTLY zero commitment regret**; the two
  exceptions are depth-4 tasks at 0.00994 and 0.00469 and neither cell clears its
  floor. No staged task has any route within 1% of the winner on support, at
  either depth or any support size. The bootstrap floor is exactly zero in every
  staged cell: 200 resamples never changed the selected route.
- **Non-vacuity passes decisively:** the same code path gives 500/576 control
  routes differing, regret to 0.663, 142/576 non-trivial near-ties, and 11 of 36
  control cells clearing their own floor.
- **Anchors pass:** J2A `enum_route`/`enum` at depth 3, and the committed
  depth-four execution gate at depth 4 world 0. Staged median query NMSE 0.00580
  and 0.00772 sit on the committed gates' 0.00571961 and 0.00871712.
- **In force, as registered in advance:** the amortized-proposer branch on this
  substrate is CLOSED; **PX7 is retired as UNMEASURABLE HERE**, not refuted; the
  full **L0d census is WITHDRAWN** rather than left indefinitely unfrozen.
- **Reading:** on the usable staged vocabulary the route space is not merely
  well-evidenced but FUNCTIONALLY SEPARATED, and every inference mechanism
  competes for a quantity measured here at zero. Consistent with the working
  reading that E5, E5.1 and L0d's four gates share one cause in the generator.
  A statement about THIS substrate at depths 3-4, not about program synthesis.
- **Sub-triage AMENDED AND SCORED: `NO-HEADROOM-SATURATED`**
  (`SG0_SUBTRIAGE_AMENDMENT.md`, module `row.experiments.sg0_subtriage`,
  report `reports/sg0_subtriage.json`, 9 tests). Amendment 1 fixes all three
  Revision 3 defects: aggregation is per program with both denominators (36
  cells, 576 programs); `eps` becomes a sensitivity curve calibrated on the
  control arm instead of a bare constant; the borrowed spread floor is deferred
  with a refusal clause that fires if staged near-ties are ever non-empty.
  Staged `j = 0` of 36 cells and **0 of 576 programs have ANY route within 1%
  of their winner**; staged median identifiability 53.9 against the controls'
  0.025, a ~2,000x separation. The reading holds across a tenfold widening of
  the tolerance (bound 0/2/2 of 36 at eps 0.01/0.05/0.10) and is not claimed
  beyond eps 0.10. Non-vacuity passes: controls read EVIDENTIAL with `j = 10`,
  142 of 576 tie-carrying programs and disagreement to 0.389.
  **It lives in a separate file because the plan is hashed into the run's
  protocol** - editing `SYNTHESIS_OPPORTUNITY_GATE_PLAN.md` would make
  `score_sg0_headroom_gate` refuse the report as `input changed since the run`.
  Still a DIAGNOSTIC: Revision 3 was written while the grid was running, so it
  is not preregistered for this run and decides only ladder decision 6. It is
  admissible post hoc because the staged answer is invariant to every part of
  it - 576/576 singleton near-tie sets leave nothing for any aggregation rule
  or floor to move.
- **One run was retired before scoring**
  (`INVALID_SG0_DEPTH4_WRONG_TARGET_LENGTH`): it searched depth-4 routes against
  depth-3 targets. Depth-3 evidence unaffected; plan Revision 4 fixes the program
  source per depth and requires a cross-check against a committed result at every
  depth.

# SG6 CLOSED BEFORE OPENING: no graded vocabulary-quality axis (2026-09-22)

- **The proposal.** SG0's reading is that a well-formed vocabulary dissolves the
  inference problem: staged median identifiability 53.9 against the controls'
  0.025, and 576 of 576 staged programs with no route within 1% of their winner.
  The natural successor was a Tier 0 census asking whether inference difficulty
  TRACKS vocabulary quality across the twelve held libraries - which would have
  turned ten negatives into one positive claim about when program inference is a
  real problem at all.
- **The gate was run FIRST, before any plan was written**
  (`row.experiments.sg6_quality_gate`, `reports/sg6_quality_gate.json`,
  `tests/test_sg6_quality_gate.py`, 9 tests), and it refused the rung. Verdict
  `NOT-MEASURABLE-HERE`.
  - Quality is BIMODAL with nothing between the clusters: staged
    0.00465-0.00725, control 1.26012-1.30157, a gap 30.2x the wider cluster's
    own spread.
  - Pooled Spearman against identifiability is **-0.692** and looks like a
    finding; within staged it is **+0.086** and within control **+0.429** -
    null, and the WRONG SIGN in both.
  - The pooled number re-detects cluster membership. Effective n is 2, not 12.
    Identical in form to the route-margin candidate that survived pooled and
    died once made comparable, except caught before the plan rather than after
    three withdrawals.
- **Not refuted, unmeasurable here.** Testing the hypothesis needs a generator
  with a graded vocabulary-maturity knob, its own balance gates and a
  non-vacuity check - a new substrate, not a census over these artifacts.
- **Tenth rung to fail an adequacy gate, and the FIRST to fail before a plan
  existed. Its gate was DISCRIMINATION (the sample has no graded axis), not
  opportunity or necessity** (relabelled 2026-09-24, A2 claims audit). The other
  nine cost a branch each; this cost one command. Recorded in AGENTS.md: the
  adequacy gates decide whether a plan gets written, not a step inside one.

# Two new plans drafted (2026-09-22): N1 and N2

Both are DRAFTS needing PI approval, both are offline, and both need the same
world-budget ruling (see below). They are the first plans written under
`DESIGN_ADEQUACY.md` and carry `# Necessity` and `# Discriminating power`
sections with MEASURED numbers.

- **N1, `N1_ANCHOR_SUPPLY_PLAN.md` — is it the ORDER, or the supply of anchors?**
  J1c confounds a monotone short-to-long ORDERING with the mere PRESENCE of
  length-1 tasks on which routing is clustering rather than search. Four arms at
  matched task count and budget: `STAGED` (the curriculum, and a bitwise anchor
  against the committed J1c cell), `INTERLEAVED` (same anchors pooled with the length-3 tasks, no order,
  no ordering, length never revealed), `SHAM` (matched anchor count and
  positions, filled with length-3 tasks), `NONE` (the matched non-staged floor).
  **If anchors suffice without ordering the online problem changes shape:** a
  curriculum needs program length, which an online learner does not have, while
  an anchor supply needs only that easy tasks be present. It is also a different
  fix to the deadlock blocking C1 - inject, do not defer.
  Gates, measured: refusal cost is 150-200x (0.0047-0.0072 against 0.92-0.97,
  published); the registered triage has false-fire **0.0000** and detection
  **1.0000** against the null and full-effect samplers built from those
  published values, and the three outcomes partition 0..3 worlds.
  **`check_adequacy` now covers this plan.** STATUS: **NOT freeze-ready**, and
  the blocker is no longer the world ruling, which is now GIVEN (below).
  **Audit 1 (2026-09-22) found the arms arithmetically inconsistent.** The plan
  says anchors "REPLACE length-3 tasks" with task count "matched exactly", but
  the committed J1c protocol is 60 + 64 anchors and 64 final-stage tasks:
  **124 anchors cannot replace tasks inside a 64-task stream.** Matching all
  arms at 188 tasks instead keeps `STAGED` verbatim but then (a) `NONE` at 188
  length-3 tasks is a NEW construction whose floor is not the published
  0.92-0.97, so the non-vacuity referent and the null sampler are borrowed from
  a different arm, and (b) `SHAM` collapses toward `NONE`, since both become 188
  length-3 tasks differing only in which task sits where - losing the control the
  design turns on. Four things must be registered before freezing: the single
  matching invariant, `NONE`'s construction and its non-vacuity referent, how
  `SHAM` stays distinct (the pool has up to 216 distinct length-3 programs), and
  re-derived samplers. The NECESSITY section is unaffected: its 150-200x refusal
  cost is measured from published values and stands. A second, non-blocking audit
  notes the anchor-difficulty check compares a margin over 12 routes against one
  over 1,728 - the route-margin comparability failure in a new place.
  **AMENDMENT 1 (2026-09-22) answers all four and the plan is now freeze-ready
  pending PI approval.** Invariant: 65,536 updates for every arm, 188 task slots
  for the three contrast arms. `NONE` stays the published 64-slot floor, so its
  non-vacuity referent is its own published 0.92-0.97 rather than a borrowed
  value. `SHAM` becomes 188 slots - the canonical 64 plus 124 DISTINCT additional
  length-3 programs (216 exist, 64 used, 152 available) at `INTERLEAVED`'s anchor
  positions - so it is no longer a near-duplicate of the floor, and the three
  arms differ in exactly one respect each: `STAGED` vs `INTERLEAVED` isolates
  ORDER, `INTERLEAVED` vs `SHAM` isolates ANCHOR EASINESS.
  Samplers re-derived by SWEEPING `SHAM`'s unmeasured location
  (`reports/n1_design/`): false-fire 0.0000 and full detection 1.0000 at every
  location, but **half-effect detection collapses below `SHAM` ~ 0.45** (0.0000
  at 0.20-0.25, 0.3125 at 0.30-0.35). Registered guard: if measured `SHAM` falls
  under 0.45 in a world, `PARTIAL` is UNINTERPRETABLE there, never
  `INSUFFICIENT` - a ratio test whose denominator collapses gives a false
  negative, not a negative. **AUDIT 2 IS NOW ANSWERED AND MEASURED (Amendment 2):**
  the route-margin form is replaced by the adjusted Rand index between teacher
  primitive labels and support-argmin slot labels on an UNTRAINED library - a
  chance-corrected, scale-free statistic, so depth 1 (12 routes) and depth 3
  (1,728) are the same quantity. Verdict `PREMISE_HOLDS` 3/3: depth-1 ARI
  +0.7677 / +0.5850 / +0.4595 against depth-3 mean ARI +0.0055 / +0.0240 /
  +0.0216, i.e. depth-3 routing is at CHANCE on a random library while depth-1
  clusters strongly. This also supplies the first MEASUREMENT of the clustering
  mechanism that has explained J1c since it was run and had only ever been
  argued. `reports/n1_anchor_difficulty_gate.json`, 6 tests.
  **N1 is now freeze-ready pending PI approval**, with both audits answered.
  **Amendment 3 (2026-09-22)** adds two pre-launch findings. (a) "Matched
  positions" is VACUOUS in this trainer: `train_stage` pools every task's
  examples and draws minibatches uniformly, so there are no stream positions.
  Restated as matched POOL COMPOSITION (188 tasks, 24,064 examples for both
  `INTERLEAVED` and `SHAM`) plus an identical minibatch index stream, which
  makes the contrast cleaner - `STAGED` vs `INTERLEAVED` isolates ORDER (three
  sequential stages against one pooled call over the same 188 tasks),
  `INTERLEAVED` vs `SHAM` isolates ANCHOR EASINESS. (b) Cells are SIZED by a
  measured performance pass: 24.56 ms/update at length 3 and 16.63 ms at length
  1, so a cell is ~25-27 min and **12 cells are ~5.26 h serial, ~1.75 h at pool
  3** - one local batch, no remote workers.
  **HOST PRECONDITION NOT MET:** free memory measured 4.3 GiB of 27.8, and SO4's
  first attempt died on paging exhaustion at about 5 GiB free. A registered
  launch precondition of 8 GiB free for a pool of 3 is added, failing closed.
  N1 is freeze-ready but **NOT launch-ready, and the blocker is the host**.
- **N2, `N2_FORMATION_IDENTIFIABILITY_PLAN.md` — is identifiability graded ALONG
  FORMATION?** SG6 died because the twelve held libraries are bimodal: good or
  broken, nothing between, effective n = 2. A formation run passes through the
  whole range BY CONSTRUCTION, so the trajectory is the graded axis SG6 lacked,
  and it would make SG0's "inference is hard only on immature libraries" reading
  testable with the instrument SG0 already validated. Preflight verified two
  things: the per-stage checkpoints EXIST (`stage1/2/3` under every staged J1c
  cell, up to 18 trajectory points), and the naive load FAILS - stage-1 and
  stage-2 models carry their own task codes and the strict loader rightly
  refuses them. Step 0 is therefore a LIBRARY-ONLY loader with an argued partial
  reconstruction, and a kill condition if it cannot reproduce stage 3 bitwise.
  STATUS: **not freeze-ready and deliberately NOT in `check_adequacy`'s scope** -
  its sampler rates are not yet measured and the plan says so. Registered in
  advance: a BIMODAL result at three coarse points escalates to finer
  checkpointing rather than closing the question, so a sampling artifact cannot
  be read as a substantive negative.

**World budget: RULED (2026-09-22, Claude under delegated judgement; the PI may
reverse).** Worlds 0-2 MAY be reused for N1 and N2, under three binding
conditions: (1) DEVELOPMENT ONLY, permanently - nothing measured there may ever
be reported as confirmatory, and a confirmatory version needs a fresh band;
(2) the reason is that `AGENTS.md` defines seeds 0-9 as the development
partition, which is repeated use by construction, and "spent" was recorded about
the ONLINE staged protocol where each world's outcome is now known - N1 and N2
are offline, ask a different estimand, and their new arms have never been run;
(3) `STAGED` is not blind, so it is an ANCHOR whose failure voids the run, never
evidence - the registered estimand is the CONTRAST between arms. Decision 5 is
answered for these two rungs and remains open for any ONLINE rung, which still
needs a fresh band.

# Candidate rungs from review 85 (2026-09-22, external suggestions)

Assessment in `reviews/reviewer-feedback-85.txt`. An external reviewer working
from the README alone proposed five directions. Two survive as candidates, one
is a vote on an open decision, one is largely already run and negative, and one
is a refinement of a closed line. None is a plan; none is approved.

- **C1, confidence-gated commitment (online).** Commit a route only when its
  margin clears a per-world-normalized threshold; otherwise defer. Predicts J1c's
  staging emerges online without being told program length. NECESSITY and
  OPPORTUNITY are satisfied by J1c (0.005-0.007 against 0.92-0.96 offline);
  DISCRIMINATION needs the sham-versus-real separation checked at the intended
  sample size. **Blocking design objection, to be answered IN the plan:** J0
  measured that gradient routing fails above about 0.6 median NMSE and that
  early in joint training every library is on the failing side, so a gate on a
  random library defers everything and nothing ever becomes confident - a
  DEADLOCK. The candidate fix is to withhold only the HARD commitment while soft
  routes still update the library. Also **blocked on PI decision 5**: this is an
  online rung and worlds 0-9 are spent.
  - **THE CANDIDATE FIX IS THE FAILING BASELINE** (2026-09-22). "Withhold only
    the HARD commitment while soft routes still update the library" is what the
    online protocol ALREADY does: `DiscreteLibraryLearner` is
    "Overcomplete operator library with relaxed training and hard evaluation
    routes", and `RotatedDiscreteLibraryLearner` inherits it unchanged, so
    SO2/SO3/SO4 trained through a temperature-annealed softmax and hardened only
    to score. The deadlock fix as stated therefore escapes nothing; it names the
    arm that failed three times. J1 is the exception that proves it - its cells
    carry `pinned_one_hot: True`, which is why J1 and the ordinary online
    protocol are different failures, not the same one.
  - **Three points on the commitment axis now fail, and the one that works is
    not on it** (J1 commitment census, 2026-09-22, read-only over
    `reports/j1_search_loop.json`; regenerate with
    `reports/j1_commitment_census_2026-09-22/derive_census.py`):
    soft throughout (ordinary online) fails in SO2/SO3/SO4; hard commitment (J1)
    freezes after round 2-3 - of 64 tasks only 1, 1 and 5 change in round 1 and
    0, 1 and 2 in all later rounds combined - at terminal 0.757-0.774; random
    hard reassignment (SHAM) churns 60-63 of 64 every round and is WORSE at
    0.975-0.982. J1c's length curriculum works at 0.005-0.007 and changes WHAT
    TASKS ARRIVE WHEN, not how or when the learner commits. C1 must show its
    gate is not interpolating among known failures.
  - **C1's gating signal is not recorded anywhere.** J1 round records carry only
    `round`, `argmin_ok`, `changed` and `slots_used` - no margin, gap, posterior
    or entropy - so whether margin at commitment time is informative about
    whether that commitment is RIGHT cannot be answered on held artifacts. C1's
    DISCRIMINATION gate needs instrumentation before it can be checked, which
    the three-gate protocol requires before freezing.
- **C2, depth recurrence / looping as sharing across position.** Manipulate how
  often the hidden program reuses the SAME operator across positions, and
  compare a weight-tied learner against an untied one at matched compute. This
  is a genuinely new axis - V1's `rho` is recurrence ACROSS TASKS, not within a
  program - and it is the cleanest bridge ROW has to an outside debate (looped
  transformers). **Admissible only on the ROTATED family:**
  `ITERATION_WORLD_SPEC.md` was withdrawn before freezing because repeated
  application in the canonical family is a CONTRACTION, failing its necessity
  gate at 0.026-0.123 against a required 0.25; the rotated family passes at
  1.67-1.73. **What may be registered is the CROSSOVER LOCATION and linearity in
  MEASURED positional recurrence**, never the sign: "tied beats untied at high
  recurrence" is true by construction and would be an implementation check.
  First step is the necessity gate on the new knob, not the learner comparison.
- **C3 = PI decision 7.** The reviewer's control-flow proposals (per-task
  iteration count; learned predicate selecting sub-routes) are PX2 and PX3 of
  the program ladder, reached independently from the README. Treat as a vote for
  the offline scope. It contributed one registrable clause the ladder lacked;
  see `PROGRAM_LADDER_PLAN.md` Revision 3.
- **C4, two-timescale plasticity: LARGELY ANSWERED.** This is SO2-P, which swept
  the shared learning rate down 2x/4x/10x and did not improve on the unchanged
  protocol anywhere; the committed learning is that MOVEMENT MAGNITUDE IS NOT
  INTERFERENCE - the best arm drifted more. Genuinely untested: the RATIO to the
  route rate, in both directions and across the whole run rather than stage 3.
  Low priority, and needs a stream-only control arm.
- **C5, macro create/refuse/wait: deprioritized** below everything else. The E6
  line is closed and E7 refuted the parameterized-macro rationale (for this
  testbed's corpus) against the learner's own unplanted-structure null, which any successor must beat; the
  prize is 40-55 bits on dead patterns.

The reviewer's recommendation to drop the amortized writer is agreed and already
executed by SG0. Their observation that C1 would pass through the
immature-library regime by construction - supplying for free the setting SG6
could not obtain on held artifacts - is the most useful connection in the review
and is the main reason C1 ranks first.

# Queued for another agent: five Tier 0 follow-ups (2026-09-22)

Full specification in `FOLLOWUP_AUDITS.md`. Written after the three gates were
separated (`DESIGN_ADEQUACY.md`) and applied retrospectively to what the
repository already holds. **No experiment needs re-running**: the retrospective
pass found no wrong numbers, only labels, unverified constructions, and plans
not yet written. None of the five opens a world, starts a run, or touches a
sealed band, and all are implementation audits rather than experiments.

| item | priority | blocked on |
|---|---|---|
| **A1 arm-provenance retrofit** - the only item that could surface a real defect | highest | nothing |
| **A2 claims audit** - necessity failure vs genuine refutation | high | nothing |
| **P1** record SG3's necessity problem in `notes/identifiability-sketch.txt` | high | nothing |
| **A3** re-read H39's two-slot claim against `capacity_forces_structure` | optional | nothing |
| **P2** re-specify ladder gates L0a-L0c under the new protocol | deferred | PI decision 7 |

- **A1 is the finding.** `src/row/arm_provenance.py` was built after E5's defect
  - three modules with an arm called `S`, one of which built it from the TRAINED
  library, making a fine-tuning arm mislabelled as scratch (0.23-0.44 log units;
  no verdict flipped). Every such arm is a REFUSAL ARM under the new vocabulary,
  and `refusal_cost` is only as good as the arm that refuses. **26** experiment
  modules build a scratch, fresh or deep-copied arm; **2** use the harness;
  **24** do not. Most sites will be legitimate probe copies, which are required
  practice - the value is in the few that are not, and in leaving the 24
  checked rather than assumed. Where a committed report depends on the code, the
  LABEL is corrected and the code stays as it was run.
- **A2 matters now** because the negative-results paper is becoming a primary
  output, and "reuse did not pay" versus "our task never required reuse" is the
  difference between a finding and a mistake.
- **P1** records that SG3 would MANUFACTURE the ambiguity it measures, so it
  would need to pass its own necessity gate. Worth recording whichever way
  decision 6 goes.

# Awaiting a PI decision (nothing running)

## Track B: online learnability of the strong (rotated) substrate

- **State:** SO4 CLOSED as `SO4_FAILS`. The online-failure stop rule (the THIRD
  Track-B stop rule in `POST_E6_RESEARCH_PROGRAM.md`) stands with three blocks of
  evidence. No B2 statement. C2 and the program ladder's learner rungs stay
  closed.
- **What the three online runs jointly show** (working hypothesis, not a
  verdict): the protocol acquires the substrate in SOME worlds at every seed
  tried - 6 of 10 development worlds across SO2 (1/3, seed 5000), SO3 (3/3, seed
  6000) and SO4 (2/4, seed 7000) - and within one world the replay stream alone
  moves terminal error by up to an order of magnitude. World identity dominates;
  the SO2-P consolidation settings did not improve on the unchanged protocol
  anywhere.
- **Development worlds 0-9 are now ALL spent** for this protocol.

| step | result | commit |
|---|---|---|
| rotated substrate spec | rotation makes iteration AND branching necessary | (spec + Amendments 1-2) |
| G5 / G5R / diagnosis / Stage D | not learnable online; localized downstream of operator fitting; `BUDGET_LIMITED` | 8b9b802 |
| SO0 / SO1 / SO1R | no budget axis; oracle passes, learned fails; routes recoverable, so the wall is co-formation | 1042878 / dd57e24 / 9c8d058 |
| J0 / J1 | routing tracks library quality; search in the loop locks in | f9bcc30 / 01305d4 |
| J1c / J1c-R / J2A | length curriculum acquires OFFLINE at 2 seeds; exports 64/64 unseen programs | d4e6808 / 3bf6a59 / 686e4d3 |
| curriculum cost | same compute, +124 tasks of data | aa79aa3 |
| SO2 | `SO2_FAILS`: terminal 1/3, margin 3/3 (one stream per world) | 6a4f707 |
| census / SO2-P / correction | loss is post-acquisition and recency-weighted; one-world rescue; replay arms stream-confounded | 3d87a0f / afb1ac6 / b250973 |
| SO3 | `SO3_FAILS`; unchanged protocol passed 3/3 fresh worlds; stream spread 0.009-0.066 | 0e0bd67 |
| SO4 | `SO4_FAILS`: terminal 2/4, margin 3/4; world 6 negative margin | acf8af9 |

- **World-quality census: DONE** (plan, module and tests `8f0369a`; report
  `reports/world_quality_census.json`; PROGRESS 2026-09-16). Tier 0, committed
  reports only, no new world. Registered triage: **MIXED**.
  - Pooled over 24 cells: stage-2 terminal error predicts stage-3 outcome
    (Spearman +0.669, permutation 0.0010; stage-2 end-of-task +0.698) but the
    fail/pass median separation is 1.66x, short of the registered 2x.
  - **Within the four worlds whose streams disagree** (SO3 w4, w5; SO4 w7, w8),
    with world identity constant, separation CLEARS the bar: 3.07x (stage-1),
    2.73x (stage-2), 2.41x (stage-2 end-of-task). In 3 of the 4, the failing
    stream is the worst-prefix stream, and in all three it is stream 0.
  - **SO4 w8 inverts it:** best prefix -> worst stage 3 (0.173, 33 tasks lost);
    worst prefix -> pass (0.016). Any prefix-based account must explain this.
  - **World 6's collapse is visible in its prefix:** the worst stage-2 values in
    the census (end-of-task 0.175-0.309) and all three streams then failed.
  - The stage-1-to-stage-2 improvement ratio carries nothing (rho -0.043).
- **Library-geometry census: DONE** (plan, module and tests `79b1b74`; report
  `reports/library_geometry_census.json`; PROGRESS 2026-09-16). Tier 0, 24 frozen
  stage-2 libraries, all guards including the bitwise anchor. Registered triage:
  **GEOMETRY-EXPLAINS**, but fired by ONE measure and resting on ONE cell.
  - `route_margin` (how sharply stage-2 support data identifies a route): pooled
    rho -0.514, permutation 0.0045; failing/passing medians 1.35 vs 4.20 (0.32x),
    and 1.20 vs 14.76 within mixed-outcome worlds.
  - The w8 clause passes by 2.6% (s0 1.605 passed, s2 1.201 failed, s1 1.170
    failed worst), so one cell carries the label.
  - Per run: -0.50 (SO2) / **+0.12 WRONG SIGN (SO3)** / -0.64 (SO4); the measure
    spans 0.23-67.48 and the plan states it is not comparable across task sets.
  - High margin neither guarantees success (w6 s1: 2.55 -> 2.17) nor is necessary
    (w9 s0: 0.87 -> passed).
  - The registered PRIMARY measure `min_pair` carries NOTHING (+0.095, separation
    1.01): the "near-duplicate slots" hypothesis is not what fired.
  - Among the 12 lowest-error cells the ordering inverts (`route_margin` +0.014;
    `effective_rank` +0.483; `mean_pair` +0.448).
- **Route-margin normalization census: DONE** (plan, module and tests `0d01702`;
  report `reports/route_margin_normalization.json`; PROGRESS 2026-09-16). Tier 0,
  all guards including a clean recovery gate (16/16 in every library). Registered
  triage: **SURVIVES**, on ONE marginal test.
  - Test A (within-world concordance, `route_margin`): k = 5/7, exact
    Binomial(7,1/3) tail 0.0453.
  - Test B (`self_margin`, library-intrinsic and comparable across worlds): rho
    **+0.143**, permutation 0.264, separation 1.11 - null, and SIGN-FLIPPED
    against `route_margin`'s pooled -0.514.
  - Within-world z-scoring drops `route_margin` from -0.514 to -0.221: most of the
    pooled effect was cross-world scale.
  - `self_margin` concordance 3/7 (chance); stage-2 ERROR reference 1/7 (worse
    than chance at picking the failing stream).
  - Test A's survival plausibly re-detects that stream 0 is usually the failing
    stream, which the world-quality census already established.
- **MECHANISM HUNT CLOSED.** All three candidates are withdrawn: slot duplication
  (flat), route identifiability (null once comparable), prefix error (1/7 per
  world). Two cells rule out any monotone account (w6 s1 highest `self_margin`
  fails at 2.17; w9 s2 nearly lowest passes at 0.016). The defensible position is
  that online staged formation is world- AND stream-dependent with NO IDENTIFIED
  MECHANISM, which is what `paper/draft.md` states.
- **Successor options (PI DECISION 7, now informed by ALL THREE censuses):**
  1. **Prefix-screen intervention** (registered, needs a new world band): act on
     stages 1-2 - budget, stopping criterion, or stream selection - with the
     stage-2 statistic as a pre-stage-3 eligibility screen. Its weakness is SO4
     w8.
  2. **Explain SO4 w8 first, Tier 0:** the one cell where a good prefix failed.
     Its saved prefix and stage-3 model exist, so the question "what did stage 3
     do to a good library" is answerable with no new lifetime.
  3. **Stage-3 reliability intervention** (the SO2-P line, now weakly supported:
     the census says the entering library matters, not only stage 3).
  4. **Stop the online line** and report it as world-dependent, which is what the
     paper now says.
  5. **NEW, and now Claude's recommendation: a Tier 0 normalization step.**
     `route_margin` is the only geometric quantity that tracked the outcome, but
     it is scale-incomparable across task sets, flips sign in one run, and its
     registered clause turned on a 2.6% gap in a single cell. Recompute it
     normalized within world, or on a common task set, over the 24 cells already
     in hand, and see whether the relation survives. Minutes, no new world.
  - **Option 5 is now DONE** (the normalization census above) and it did not
    rescue the screen: the comparable measure is null.
  - **Claude's recommendation: option 4 for Track B - stop the mechanism hunt and
    report the online result as world-dependent**, which the paper already does.
    No world band is justified for options 1 or 3 on the present evidence: every
    observable tried is either null when made comparable, or worse than chance
    per world.
  - **Next research step instead: L0d**, the program-inference census
    (`L0D_INFERENCE_CENSUS_PLAN.md`), which is runnable now, needs no world, and
    belongs to the program ladder rather than to Track B.
- **Any further online lifetime needs a new development band** (decision 5):
  worlds 0-9 are spent.

# Drafted, awaiting PI decisions

## Program ladder: compositional operators -> control flow -> higher-order programs

- **State:** DRAFT `PROGRAM_LADDER_PLAN.md`, REVISED 2026-09-22 (Revision 1:
  SG0 now precedes the inference rungs; recommended order and PI decisions
  updated). Hypotheses PX1-PX9 in `PREDICTIONS.md` (committed `fbb547a`);
  SG1-SG4 added 2026-09-22.
- **Learner rungs L1-L8 are gated on an UNREACHABLE condition** (Revision 2,
  2026-09-22). The gate was "SO3 or a successor clears online learnability";
  SO2, SO3 and SO4 all failed, worlds 0-9 are spent, and Track B's recommended
  disposition is to stop. Nothing can clear it, so the rungs are not pending -
  they are undecided. **Ladder decision 7** puts the fork to the PI: either
  amend stop rule 2 for OFFLINE scope on frozen J2A libraries (every claim
  scoped "offline, supplied curriculum", with a matched non-staged baseline and
  the curriculum compute charged to the claim), or CLOSE L1-L8 and let the
  ladder's live content be its Tier 0 gates plus SG0. L0a-L0d and SG0 train no
  learner and are unaffected either way.
- **L0d preflight COMPLETE, no PX7 verdict.** Full census still drafted in
  `L0D_INFERENCE_CENSUS_PLAN.md`.
  - PI-run preflight at 4a6aa47 exited 0 in about 21 seconds: twelve libraries,
    192 library/task pairs, 576 support measurements. Independent scorer,
    provenance/finite/anchor checks and preregistration/invalid checks pass.
    Report: `reports/l0d_preflight.json`; logs and reproducible descriptive
    counts: `reports/l0d_preflight_2026-09-17/`.
  - All 96 staged-library/task pairs select identical routes with support
    128/32/8 and retain identical query NMSE (pooled median 0.00572); all pass
    0.05. The 96 control pairs all fail at every support, despite route changes.
    The present evidence reduction has no observed hard-route commitment cost
    on the usable staged libraries.
  - **Bounded ambiguity gate COMPLETE** (`L0D_AMBIGUITY_GATE_PLAN.md`: one
    existing library, support 1/2/4 against its
    saved 128-example anchor): all 16 tasks retain the exact 128 route
    and query error at supports 4/2/1; independent scorer passes. This closes
    the evidence-size opportunity on this fixed depth-three library. No larger
    inference comparison is justified by these negative gates alone.
  - The full census draft needs defined posterior/commit-late semantics,
    assignment-independent eligibility, measured ambiguity, exhaustive triage,
    and memory/cost sizing before freezing. Its old teacher-route and monotone-
    gap gates are not accepted; see the preflight plan's design audit.
  - The earlier proposed depths 3-5 and ENUM/OPT/beam/posterior/commit-late grid
    stays deferred. The preflight's depth-three executor equivalence passes;
    deeper execution, uncertainty semantics and eligibility need new gates.
  - **Depth-four execution gate COMPLETE:** commit `1faf77d`, report
    `reports/l0d_depth4_execution_gate.json`, archived logs under
    `reports/l0d_depth4_execution_gate_2026-09-17/`. On STAGED5000/world 0,
    16 deterministic length-four programs all pass support-only exhaustive
    ENUM at query NMSE 0.05 (median 0.00872); diagnostic mapped routes agree.
    This is scoped frozen-vocabulary usability evidence, not a PX7 verdict.
    Beam, posterior and commit-late remain untested and require their own
    frozen protocol.
  - **Depth-five memory gate COMPLETE:** run 2026-09-17 at `2db0254`, scored,
    archived and recorded 2026-09-22 (report
    `reports/l0d_depth5_memory_gate_v2.json`; operational records, validation
    and query addendum in `reports/l0d_depth5_memory_gate_2026-09-17/`;
    PROGRESS 2026-09-22). Classification `MEMORY_SAFE_SEARCH`.
    All 12^5 = 248,832 routes searched in 243 blocks of 1,024 for one
    deterministic length-five program on the frozen STAGED5000/world-0 library,
    in 245.77 s. Largest block terminal 8,388,608 bytes against a
    2,038,431,744-byte (1.90 GiB) unchunked single-terminal lower bound;
    selected support MSE bitwise equal to direct hard execution of the same
    route. Independent scorer, `check_prereg.py` and `check_invalid.py` all
    pass; the plan's depth-three equivalence gate (chunked vs all-route loss
    vector within 1e-6, identical argmin) passes in the test suite.
    Two disclosed deviations: the plan-required selected-route query NMSE was
    never recorded by the runner and was recovered post hoc (0.01339981,
    passes 0.05, one program only - NOT comparable to the depth-four 16-program
    median as a depth trend); peak RSS was never recorded and is unrecoverable.
    This is a memory-feasibility result for one library, world, program and
    depth. It is not a depth-five execution or search horizon and not a PX7
    verdict.
  - **Four consecutive L0d gates (called opportunity gates in their plans;
    NECESSITY failures under `DESIGN_ADEQUACY.md`) have now failed to produce route
    ambiguity** on a usable frozen vocabulary: support 128/32/8 (preflight),
    support 4/2/1 (sparse-evidence gate), depth four (execution gate) and depth
    five (memory gate). PX7(a) is about the cost of premature commitment under
    ambiguity, and this substrate has not yet yielded ambiguity whose effect it
    could measure. Per the opportunity-gate rule, the census cannot be frozen
    until a pre-specified, MEASURED ambiguity source exists; repeating
    evidence-size sweeps on this library is closed.
  - **NEXT for L0d: gated on SG0** (see the top section and
    `PROGRAM_LADDER_PLAN.md` Revision 1). The full census stays unfrozen and is
    WITHDRAWN outright if SG0 returns NO-HEADROOM; it is frozen around SG0's
    statistic only under HEADROOM-LOCALIZED. Do not launch the original
    depth/mechanism grid on the strength of these negative gates, and do not
    repeat evidence-size sweeps on this library.
- **Prior evidence the ladder must respect:** the 2026-08-31 loop census and its
  correction (a straight-line generator cannot price loops); the E6 macro line
  (on this testbed macros pay; retrospective accounting alone cannot time
  creation but a gated criterion can (E6F); compilation works only at ~4x slot
  capacity and does not pay there); the E7 census (no real
  parameterized-macro family against the learner's own null).

# Paused

## H28 closure / coordinate reuse (H28-C, then H28-Q)

- **State:** provisional development checks only; no verdict. Oracle coordinate
  fixture validated; oracle-core adapter pilot transfers; learner harness has
  oracle, independent and random-core controls, reconstruction and
  parameter-byte accounting (`11c9471`).
- **Missing:** the amortized economic endpoint; a frozen
  `H28_C_LEARNER_OPPORTUNITY_PLAN.md`; independent scorer; restart test.
- **Next:** add the economic endpoint and freeze the plan. Free to resume: no run
  holds HEAD.

# Available in parallel

## Track A: role-filler semantics (review 84)

- RF0a done; RF0b UNRESOLVED (`71a4411`); RF1 not planned in detail; RF2 not
  started. The convergence gate (Track A RF1 plus Track B) is required before
  typed higher-order combinators, and the ladder's PX6 depends on RF1.

## Budgeted execution economy

- `BUDGETED_EXECUTION_ECONOMY_PLAN.md`, a PI-merged DRAFT marked do-not-freeze.
  B0/B1 are Tier 0/1 and queued; not started.

## Infrastructure backlog

- `CONCURRENCY_PLAN.md` still marked DRAFT (with Amendment 1); the pool practice
  it describes is in use.
- Non-bitwise speedups (batched `forward_tasks`, batched slots) remain versioned
  candidates in `notes/performance_audit.txt`, admissible only at a plan boundary
  with an equivalence gate.
- **Host memory is a real constraint:** SO4's first attempt died on paging
  exhaustion at about 5 GB free. Ask the PI to close large applications before
  any multi-hour launch, and run one heavy job at a time.

# Design only

## Track D: self-hosted program synthesis (SH0-SH4)

- Design in `POST_E6_RESEARCH_PROGRAM.md`; SH0 waits on C0's typed IR.

# Closed (do not reopen without a new plan)

- **V1-V5 sealed programs**; V5 closure includes review-55 withdrawals.
- **V6 / V6R** adaptation geometry (development).
- **H39** sealed; the formation line H47-H53 closed negative.
- **Export branch:** sealed export block confirmed (seeds 800-829); E5's writer
  failed on quality; E5.1 cost scaling; the E6 macro line; the E7 census; E8D and
  E9 withdrawn before freezing.
- **Iteration world spec** withdrawn; superseded by the rotated substrate.
- **SO2, SO3, SO4** as programs, and the SO2-P/SO3 consolidation candidates.

# Hypothesis families (all in `PREDICTIONS.md`)

| family | line | status |
|---|---|---|
| CF1-CF7 | staged formation (Track B) | working; J1c supported staging, CF4 refuted by J1 |
| CL1-CL8 | H28 closure / coordinate reuse | working, untested |
| PX1-PX9 | program ladder | working, recorded 2026-09-15 |
| B0-B3 | H47 membership / opportunity | closed |
| SO0-SO4, J-rungs | Track B plans | registered inside each frozen plan |

# Decisions pending from the PI

1. Ladder: may teacher-side and oracle-executor gates (L0a-L0c) run before online
   learnability is established? The plan reads "yes".
2. Ladder ordering resolved by continuing after the completed world censuses:
   L0d preflight is complete. The sparse-evidence gate is next; the full
   depth/mechanism protocol stays unfrozen.
3. (Folded into 7.)
4. Should ladder rungs L1-L3 target remote workers when they open?
5. Development-world budget. **ANSWERED.** Worlds 0-2 reusable by the OFFLINE
   rungs N1/N1b/N1c as development evidence only (Claude, delegated, 2026-09-22).
   **Worlds 10-19 allocated by the PI on 2026-09-23** as development band 2 for
   the ONLINE anchor-supply line; recorded in `AGENTS.md`'s partition list and
   verified unused beforehand.
6. (Answered by SO4: the re-test ran and failed.)
7. ANSWERED: the cross-run world census ran, along with the library-geometry and
   route-margin normalization censuses. The Track B mechanism hunt is closed
   with all three candidates withdrawn.
8. ANSWERED: SG0 was approved, implemented, run and scored. Verdict
   `NO-HEADROOM`; see the top section.
9. **ANSWERED 2026-09-25 (PI delegated to Claude): BANK.** No SG3
   identifiability generator. SG0's sub-triage returned
   `NO-HEADROOM-SATURATED` (staged `j = 0` of 36; 0 of 576 programs with any
   near-tie). A generator that restricts the support distribution to create
   ambiguity would manufacture the difficulty it measures (P1,
   `notes/identifiability-sketch.txt`). The amortized-proposer /
   program-inference line on this substrate is CLOSED. The online-formation
   line (O1/O2) is a different question and stays open. Recorded in
   `PREDICTIONS.md` 2026-09-25.
10. **ANSWERED 2026-09-25 (PI delegated to Claude), as a rule registered BEFORE
    any O2 cell existed.** The fork's premise, "nothing is pending", stopped
    being true when O1 reopened online learnability on fresh worlds. Resolution:
    - If O2 labels `SHUFFLED` or `STAGED` `RELIABLE` (>= 19/21), the online
      learnability gate of stop rule 2 is MET for that protocol, and L1-L8
      reopen. Every claim is scoped to that online protocol (an order-free
      anchor supply, or the staged curriculum), and the anchor supply is named
      as a task-distribution assumption.
    - Otherwise L1-L8 are CLOSED (option ii). The ladder's live content becomes
      its Tier 0 gates plus economics and negative results.

    Option (i), offline scope, is rejected: it would license only
    supplied-curriculum claims, which is the weaker result the online line
    exists to beat. Recorded in `PREDICTIONS.md` and `PROGRAM_LADDER_PLAN.md`
    (Revision 3), 2026-09-25.
    **APPLIED 2026-09-26:** O2 labelled both `SHUFFLED` (9/21) and `STAGED`
    (12/21) `UNRELIABLE`, so L1-L8 are CLOSED.
11. **ANSWERED 2026-09-25 (PI): freeze O2 with `MIXED_L1`.** Frozen `b3c1c85`,
    protected `e777851`, runner/scorer `053da52`.
12. **ANSWERED 2026-09-26 (PI): development band 3 = seeds 20-29.** O3 used 20-26;
    27 is the held-back dry-run world; 28-29 are unused. Recorded in `AGENTS.md`.
13. **ANSWERED 2026-09-27 (PI delegated to Claude): sealed band 900-929.** O4 used
    900-914 (`NOT_CONFIRMED`, 38/45); O6 used 915-929 (`CONFIRMED` 45/45,
    `ATTRIBUTED` 44/45). The band is now EXHAUSTED. Worlds 900-914 are also
    contaminated as design evidence for the re-route protocol (O5, O7).
14. **ANSWERED (2026-10-03, delegated to Claude): open the depth-4+ scaling
    rung?** Not yet, and not for the reason given. The premise compared route
    COUNTS: in wall time one end-of-stream exhaustive pass is ~1 s at depth 3
    and ~47 s at depth 4 (projected from a measured 15.9x step), so O6's
    protocol is feasible through depth 5. The O8 Tier 0 census then showed
    staleness is an early-commitment phenomenon, and O8 tested in-stream
    re-routing on the existing testbed with no new band. No seed band was
    allocated; 30-49 remain unused.

15. **ANSWERED (2026-10-04, PI: "Ok continue"): seal the fully online
    protocol?** Yes, with Claude's defaults: band 930-959 allocated, O9 run on
    930-944 with `REROUTE_WAKE`, `SHUFFLED`, `REROUTE_SLEEP` and `PLAIN`.
    Result: `NOT_CONFIRMED` (37/45) and `ATTRIBUTED` (38/45). 945-959 remain
    sealed and unused.

16. **ANSWERED (2026-10-04, PI: "Ok continue"): open worlds 945-959 for O11.**
    Plan frozen after a Tier 0 attribution sizing (in-stream re-routing + sleep
    below sleep alone in 45/45 cells on O9's worlds; sleep alone 41/45, so the
    two labels are read together). Band 930-959 is exhausted after O11; nothing
    new allocated.

17. **ANSWERED (2026-10-04, PI: "Ok continue"): open the depth rung.**
    Development band 30-49 allocated (D1 30-36, timing 48, dry run 49, 37-47
    unused). Premise corrected by measurement: the gradient re-router is not
    needed at depth 4. D1 (Tier 1) is the first rung.

18. **LIVE (2026-10-05): a sealed test of the depth result?** Development
    evidence: the end-of-stream protocol (one exhaustive re-route pass + sleep)
    passed 21/21 at depth 4 and 21/21 at depth 5; in-stream re-routing + sleep
    passed 21/21 at depth 4; sleep alone collapsed in every depth-4 and depth-5
    cell. A confirmatory claim needs a new sealed band (930-959 is exhausted).
    Claude's recommendation: allocate 960-989 (verify unused first) and run one
    sealed block of the end-of-stream protocol at depths 4 and 5 (15 worlds x 3
    streams per depth, arms re-route + sleep and sleep alone), about 9 hours.
    Alternatives without a new band: the sleep budget at larger streams, or a
    sparse in-stream re-route schedule.

19. **DECIDED (2026-10-13): generality program.** Claude recommended, after an assessment of the
    recent record (all control-flow positives exploratory; the testbed increasingly fails necessity),
    a harder generator as the step that moves every result at once, run concurrently with a sealed
    control-flow confirmation. The PI answered "Ok write all this down. New plan". Program:
    `GENERALITY_PROGRAM.md`. Bands: development 70-99 (Track G), sealed 1100-1129 (C-seal); 960-989 stays
    reserved for decision 18. Both verified unused as world seeds (1100-1102 appear only as SeedSequence
    components in `audit_e7_census.py`).

21. **CLOSED (2026-10-14): direction of the inference axis.** Option (i) was taken under the PI's "Continue. Use your
    best judgement"; G3b returned `HIGH_NOISE_ONLY`, whose consequence the plan stated in advance: close the
    learned-inference line in this program (option (iii)). Effort moves to decision 20 (a). Original text: G3a (`NO_HEADROOM`) showed that operator similarity
    shrinks the runner-up margin but cannot make route choice data-limited, because targets are noiseless. Claude's
    plan step 2 (G1 probes at `m = 8, 16`) is therefore not expected to help and Claude no longer recommends it.
    Options: (i) OBSERVATION NOISE, a generator knob inside the rotated family: first a Tier 0 census adding target
    noise to the SUPPORT of the six existing formed vocabularies (no training) to find the noise level at which
    route choice binds at small support, then, if it binds at a level formation could tolerate, a G1 probe forming
    under that noise; (ii) SEARCH COST at depth, which E5/E5.1 and decision 18 already cover; (iii) close the
    learned-inference line in this program and put effort into 20 (a). Claude recommends (i): it is the only one
    of the three that could create data-limited inference, and its first step is a census on existing artifacts.

22. **ANSWERED (2026-10-17): (a), the probe.** The PI answered "Use your best judgement to continue"; Claude chose (a), G1V (`G1V_TANH_PROBE_PLAN.md`), with the synthesis census after it either way. Original question: does the `tanh` line run a fresh-world formation probe after G1R `STALE_ONLY`? G1R's
    frozen branch stops the line (0.054-0.066 on world 70, just above 0.05). Claude's stop rule as stated to the PI
    would continue to the probe, since re-routing rescued 54/54. Options: (a) run the probe (full pipeline, lr 0.003,
    gain 1, wake u = 2, re-route then 65k sleep; worlds 71-72 paired with G1T plus fresh band-6 worlds; about 1.5-2 h);
    (b) stop the `tanh` line here and move to the synthesis-cycle census (`SYNTHESIS_CYCLE_PROPOSAL.md`).
20. **(a) and (b) ANSWERED (2026-10-14): operator family for Track G.** (a): the PI answered "sure" to adopting the `tanh` form and building a same-form learner; G1T (`G1T_TANH_FORMATION_PLAN.md`) runs the confirmed online pipeline and O11's mechanism arms on it. Earlier status: UPDATE (2026-10-13): the PI answered
    "Sure" to a Tier 0 operator-form survey; G0F returned `SELECTED` `tanh2` (`P(z) = c Q tanh(2 R z + b)`, no identity
    skip): S1 0.877 (anchor 0.978), clustering premise and single-operator fit kept; `tanh4` and `gate1` also pass.
    Pending: whether to adopt it, which means building a same-form learner and re-earning the online pipeline on it
    (G1 on the new form first). Earlier text: (b) was taken up when the PI answered
    "Continue autonomously": the G1 probe returned `FORMS` (above), so the inference axis is open INSIDE the rotated
    family at `m = 4` and G0's S3 bar is withdrawn as a requirement. (a) remains the PI's. Original text: G0 (`NO_CANDIDATE`) showed the two saturations have different
    causes. (a) Near-linearity belongs to the operator family that teacher and learner share, so a world where
    mid-state decisions matter needs a new family for BOTH, which `GENERALITY_PROGRAM.md` currently excludes ("the
    learner does not change"). (b) Inference difficulty and depth-1 clustering are coupled through operator
    similarity; whether formation needs clustering above G0's 0.30 bar is untested. Claude recommends (b) first: an
    exploratory Tier 1 formation probe with the confirmed pipeline on `m = 4` (inference in band, ARI 0.03-0.04),
    which needs no learner change and tests the coupling directly; and treating (a) as a separate program decision
    (a new teacher+learner family, e.g. a residual without the identity skip), with every existing result scoped to
    the rotated family meanwhile.

# Housekeeping owed

- **Untracked artifacts deleted outside the session (found 2026-10-05).** Every
  `artifacts/` directory created before about 10:40 local time on 2026-10-04 is
  gone: the O2, O3 v2, O4, O6, O8 and O9 saved terminals and the five
  V2-cited directories (`high_priority_controls`, `v2_hyper_rho09`,
  `v2_compiler`, `v2_consolidation`, `v2_consolidation_gate2`). Directories
  created later (O10, O11, D1, D2) are intact. The cutoff is bounded by logs:
  O11's gate E3b and the O11 sizing census read O9's terminals successfully at
  about 10:40 and 10:12 local that morning. Not Storage Sense (its Downloads
  cleanup is set to Never), the Recycle Bin is empty, and no session's memory
  records the deletion. **Resolved 2026-10-05: the PI deleted them to free disk space.** Tracked files are intact (git
  clean), so every report, verdict and archived log stands; the lost files are
  regenerable from committed code and seeds at hours of compute. Consequences:
  `check_prereg` now fails on the V2-cited paths (not papered over), and the
  O-line terminal censuses and the O7/O8/O10 tests that load saved terminals
  cannot run until the terminals are regenerated or restored. The four V2 paths the checker
  verifies are now acknowledged-absent in `tools/check_prereg.py` with that reason.

- **Statistic fix, verified latent (`8f0369a`).** The old `spearman` helper used
  `argsort(argsort(x))`, which gives tied values a strict order: it returned
  +1.0 for a CONSTANT predictor. `census_world_quality.spearman` uses average
  ranks and returns nan on zero variance. No committed number moved (the
  per-task log-ratio series have no ties; three recomputed cells reproduce their
  stored values exactly). Recorded in `AGENTS.md` and `notes/learnings.txt`.
- **`SPEC_AUDIT.md` full re-audit still owed.** A PARTIAL record-consistency
  re-audit (rotated substrate through SO3) was appended 2026-09-15; SO4 is not
  yet covered. Still owed: code-level audit of runner and scorer against plan,
  with at least one recomputed cell per milestone.
- **Stop-rule numbering:** documents written 2026-09-15 call the online-failure
  rule "stop rule 2"; in `POST_E6_RESEARCH_PROGRAM.md` it is the third Track-B
  rule. `SO4_B2_RETEST_PLAN.md` and this file name it correctly.
- **`PROGRESS.md` is not strictly chronological:** the 2026-09-14/15 SO2-line
  entries sit before that day's H28 entries; see the placement note.
- **Paper draft** is current through SO4. The copy in
  `~/Downloads/ROW_paper_draft_2026-09-15.md` predates the SO4 addendum.
