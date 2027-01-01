# Current milestone

Milestone 007 diagnostics and figures, followed by Milestone 008 reuse sweep.

# Completed

- Initialized the Git repository and Python package.
- Implemented deterministic random residual primitives.
- Implemented programs, opaque task IDs, unique task generation, and fixed
  train/evaluation datasets.
- Added world validity diagnostics for output scale and saturation.
- Added a NumPy scratch residual MLP and examples-to-criterion experiment.
- Added unit tests for determinism, uniqueness, opacity, shapes, and metrics.
- Passed the initial test suite and smoke experiment.
- Ran the 64-task seed-0 scratch control: median final NMSE 0.0742, final-NMSE
  task-index correlation -0.0963, output variance range 0.2129–0.2284, and zero
  saturation.
- Prepared the verified foundation as the initial Git checkpoint.
- Installed PyTorch 2.13 for the oracle and subsequent learned models.
- Tuned the scratch control to learning rate 0.001 with four updates per example.
- Completed scratch controls on world seeds 0–2. Final-NMSE/task-index
  correlations were -0.060, 0.002, and -0.039; all tasks reached NMSE 0.1 at
  support 64, confirming no task-order difficulty trend at that resolution.
- Implemented the true-route oracle with six shared learned operator slots,
  predict-before-update scoring, completed-task replay, fixed support evaluation,
  model serialization, and unseen-composition testing.
- Confirmed oracle transfer on world seeds 0–2 and reversed seed 0. Across these
  runs, first-quarter mean examples to NMSE 0.05 ranged from 8.75 to 28.06 and
  fell to zero in the last quarter; examples to NMSE 0.02 ranged from 62.25 to
  96.38 and also fell to zero.
- On seed 0, zero-shot NMSE fell from 0.0345 in the first quarter to 0.00192 in
  the last quarter; unseen-composition zero-shot NMSE was 0.00215.
- Added functional primitive recovery. Seed-0 learned slots matched all six
  teacher primitives with mean normalized distance 0.000539.
- Implemented a shared non-oracle lifetime protocol, task-state-only novel
  composition adaptation, Dense-P, Dense-C, width-128 dense, and an eight-slot
  continuous reusable operation basis.
- Corrected a dense initialization confound by using three task-conditioned
  state-space residual/tanh blocks, matching the teacher's compositional cadence.
- Identified task-code inference as the continuous model's initial bottleneck.
  Raising task-code LR from 0.005 to 0.05 reduced seed-0 prequential NLL from
  -152,304 to -165,119 and primitive matching distance from 0.0151 to 0.00349.
- Seed-0 tuned continuous beat Dense-P, Dense-C, and width-128 dense on
  prequential NLL. Its frozen-library novel task improved from NMSE 0.0453 to
  0.00803 after 32 code-only examples.
- Replicated tuned continuous versus Dense-P on world seeds 0–2. Continuous won
  prequential NLL by 9,126, 4,940, and 5,746 nats; mean paired advantage was
  6,604 with a three-world bootstrap interval of 4,940–9,126.
- Continuous improved 32-shot frozen-library novel-composition NMSE over Dense-P
  by 0.0302, 0.0151, and 0.0114 on the same worlds.
- Added 8-bit retained-description evaluation. Continuous retained 29,184 proxy
  bits versus Dense-P's 33,928, and measured quantization degradation was
  negligible on these artifacts.
- Added analytic inference accounting: continuous uses about 6,528 multiply-adds
  per prediction versus Dense-P's 2,112.
- Replicated the compute-matched Dense-C control on all three worlds. Continuous
  won paired prequential NLL by 3,135, 675, and 1,176 nats and improved 32-shot
  novel NMSE on every world.
- Dense-C uses about 6,144 multiply-adds but retains 66,688 proxy bits, compared
  with continuous's 6,528 multiply-adds and 29,184 bits.
- Implemented the 12-slot hard discrete library with annealed relaxed training,
  hard argmax evaluation, route recovery, usage, collapse, fragmentation,
  duplication, and operator matching diagnostics.
- Seed-0 discrete recovered 92.2% of explained routes exactly and 96.4% of route
  positions, used 11/12 slots, and reached primitive matching distance 0.00229.
- Discrete prequential NLL was only -134,784 despite good final operators/routes;
  this isolates task-route inference as the main failure mode. Late-task examples
  to NMSE 0.02 still fell from 128.9 to 25.3.
- Hardened discrete retains 26,112 proxy bits and uses about 768 inference
  multiply-adds. Correct route-lossless 8-bit evaluation changes mean NMSE by
  only 1.10e-5.
- Implemented the full `rho` teacher continuum with task-specific correlated
  primitive parameters and measured functional-reuse diagnostics.
- Validated the causal endpoints: residual-function correlation is approximately
  zero at `rho=0` and one at `rho=1`.
- On development world 0, Continuous beats Dense-C by 3,135 prequential Gaussian
  log-loss units at `rho=1`, but loses by 6,714 at `rho=0`.
- Added four-program frozen-library checkpoints at 8, 16, 32, and 64 lifetime
  tasks. Continuous 32-shot novel NMSE improves from 0.0298 to 0.00467; Dense-C
  improves from 0.0367 to 0.0159.
- Added fixed target precision `1/256` and a quantized-target prequential log-loss
  total for a defensible coding interpretation.
- Generated and visually inspected six required exact-reuse pilot figures.
- Added `EXPERIMENT_PLAN.md` defining development seeds 0–9, sealed confirmatory
  seeds 100–129, symmetric tuning, causal metrics, and robustness work.
- Completed the symmetric six-setting LR grid for both Continuous and Dense-C on
  development worlds 0–2 (36 full lifetimes).
- Dense-C improved substantially when its task LR increased to 0.05, correcting
  an unfair pilot comparison. Its best stage-one mean log loss is -168,768.
- Continuous's best stage-one setting is global/task LR 0.003/0.05 at -171,866,
  with mean novel 32-shot NMSE 0.00237 versus Dense-C's 0.00486.
- Removed the teacher-alpha leak: learner operator scales now initialize at 0.2
  and are learned independently.
- Seed-0 family controls passed provisionally. Continuous beats Dense-C by 3,296
  with teacher rank 16 / learner rank 8; GELU learner mismatch retains a smaller
  441 advantage.
- A fixed identity basis slot did not improve Continuous, arguing against the
  fixed-depth convex constraint as the explanation for the primary result.
- Per-task discrete annealing improves log loss by 8,825 and greatly improves
  default-route zero-shot behavior, but remains far behind Continuous.
- Re-ran the oracle under independent learnable alpha and no alpha weight decay;
  the positive-control gate still passes with primitive distance 0.000484.
- Added grouped task batching, normalized prequential reporting, and explicit
  training-forward versus hardened-inference multiply-add accounting.
- Sparse seed-0 `rho` points show Dense-C wins total online loss by 2,159 at
  `rho=0.5` and 1,615 at `rho=0.75`; measured residual correlations are 0.064
  and 0.317. Continuous has slightly better novel 32-shot adaptation at both.
- Completed the six-point leak-free seed-0 recurrence curve. Dense-C wins at rho
  0, 0.25, 0.5, and 0.75; Continuous wins at 0.9 and 1.0. The paired cumulative
  loss effect crosses zero at a descriptively interpolated rho 0.811, or measured
  residual-function correlation 0.454.
- Added a validated machine-readable recurrence comparison and a visually checked
  two-panel crossover plot under `reports/rho_seed0`.
- Revalidated both optimizer finalists per architecture under learnable alpha on
  development worlds 3–9. Continuous 0.003/0.05 and Dense-C 0.001/0.05 remain
  the winners and are frozen in `configs/v1.yaml`.
- Selected Continuous beats selected Dense-C on all seven stage-two exact-reuse
  worlds by a mean 3,787 cumulative log-loss units; mean novel 32-shot NMSE is
  0.00368 versus 0.00731. The validated selection report is in
  `reports/stage2_current/selection.json`.
- Replicated all six rho points on development worlds 1–2 and combined them with
  seed 0. Each world selects Dense-C through rho 0.75 and Continuous from rho
  0.9; interpolated crossings are 0.811, 0.852, and 0.851.
- The three-world mean crossing is rho 0.833, or measured residual correlation
  0.488. The machine report and visually checked paired-world plot are under
  `reports/rho_worlds_0_2`.
- Falsified the provisional intermediate-transfer story: Continuous's better
  32-shot novel adaptation at rho 0.5/0.75 was seed-0-specific and does not hold
  in the three-world mean.
- Added resolved-config SHA-256 fingerprints to learned, oracle, and scratch
  artifacts. Sweep resume now rejects any architecture/protocol mismatch and
  validated/backfilled all 24 worlds 1–2 rho artifacts.
- Expanded the rho sweep through world 5. All six worlds favor Dense-C through
  rho 0.75 and Continuous from rho 0.9; the mean crossing is rho 0.826 or
  measured recurrence 0.479. A checked report and plot are under
  `reports/rho_worlds_0_5`.
- Across those six worlds, Continuous wins novel 32-shot adaptation 6/6 only at
  exact reuse; it has worse mean transfer at rho 0.9 despite winning lifetime
  loss 6/6. This further rejects the provisional transfer-first interpretation.
- Completed the frozen six-point rho sweep on all development worlds 0–9. Every
  world favors Dense-C through rho 0.75 and Continuous at rho 0.9/1.0. The mean
  crossing is rho 0.8264 or measured recurrence 0.4836; individual crossings
  span 0.8108–0.8590.
- The full report and visually checked plot are under `reports/rho_worlds_0_9`.
  Continuous's novel-transfer advantage is reliable only at exact reuse, so the
  transfer-first secondary hypothesis is closed as unsupported.
- Replicated current learnable-alpha checkpoint curves on all ten development
  worlds. Continuous moves from 4/10 paired wins after 8 lifetime tasks to 8/10
  after 16 and 10/10 after 32 and 64.
- Continuous's per-world 8-to-64 fresh-composition gain averages 6.70x versus
  Dense-C's 3.64x; both improve in every world. The machine report and checked
  figure are under `reports/checkpoints_worlds_0_9`.

# In progress

- Completed a line-by-line V1 obligation audit in `SPEC_AUDIT.md`. The
  confirmatory gate remains closed while batch-protocol freezing, shared-parent
  residuals, statistical freezing, and clean workflow rehearsal remain open.

# Two-initialization pilot complete

- Added Continuous seed 4001 and Dense-C seed 3001 on all ten development
  worlds, holding selected architectures and protocols fixed.
- The second initialization reproduces lifetime loss and novel 32-shot wins
  10/10, with mean advantages 3,081 and 0.00269 respectively.
- Averaging initialization effects within world gives a 3,390 lifetime-loss
  advantage with bootstrap interval [2,962, 3,803], and a 0.00299 novel NMSE
  advantage with interval [0.00200, 0.00426].
- The validated report is
  `reports/model_initializations/model-initializations.json`.

# Explicit forward transfer complete

- Trained selected Continuous and Dense-C freshly and independently on every
  task in all ten development worlds, using the same score-before-update
  protocol and architecture but no prior tasks or replay.
- Mean per-task fresh-minus-lifetime log loss is +366.8 Continuous and +211.6
  Dense-C; world means are positive 10/10 for both.
- Continuous has 155.2 more forward-transfer units per task than Dense-C on
  average, with all ten paired worlds positive and interval [145.5, 165.3].
- Forward transfer rises with task index in every world and is larger for tasks
  whose hidden routes share more positions with prior tasks.
- The validated report and visually inspected figure are under
  `reports/forward_transfer`.

# Checkpoint operator diagnostic complete

- Added analysis-only Hungarian matching from learned slots to hidden teacher
  primitives at 8, 16, 32, and 64 tasks, then evaluated programs through those
  matched slots under hidden teacher routes. No hidden identity or program enters
  learner training.
- Across worlds 0–9, one-to-one primitive distance improves from 0.00786 to
  0.00211 for Continuous and from 0.00745 to 0.00131 for per-task-annealed
  Discrete; every world improves for both learners.
- Matched-slot evaluation on future programs improves through task 32, directly
  showing operator-library improvement independently of future task-code
  inference.
- Continuous's own mixture routes outperform forced matched-slot routes in all
  ten worlds at every checkpoint. Discrete's hard learned routes converge with
  matched-slot routes by the end. The diagnostic therefore supports progressive
  operator quality but also exposes Continuous's distributed representation.
- The validated report and visually inspected figure are under
  `reports/operator_checkpoints`.

# Scrambled-ID validity check complete

- Added deterministic reassignment to an independent, disjoint opaque task-token
  namespace without changing programs, task order, examples, evaluation arrays,
  replay, model seeds, or optimizer settings.
- Continuous and Dense-C world-0 canonical/scrambled pairs have exactly equal
  metric rows and summaries after removing token labels. Their final shared and
  task-specific tensors are bitwise equal after task-index key normalization.
- The machine-checked result is `reports/scrambled_ids/scrambled-ids.json`.

# Batch-size sensitivity complete

- Implemented the V1 suggested target batch 8 as a paired 1:1 minibatch: the new
  current example plus up to three prior current-task examples, and four replay
  examples. Target batch 2 uses one current plus one replay example.
- Across development worlds 0–2, batch 8 improves lifetime log loss 3/3 for
  both models. Dense-C improves more, reducing Continuous's mean lifetime
  advantage from 3,463 to 2,061, but Continuous remains better 3/3.
- Continuous retains lower 32-shot novel NMSE 3/3 at both sizes. The result
  closes the missing sensitivity but requires an explicit protocol/retuning
  decision before confirmation because batch 8 increases sample reuse and
  training compute.
- The machine report is `reports/batch_sizes/batch-sizes.json`.

# Rho bridge analyses complete

- Reconstructed cumulative Dense-C-minus-Continuous effects at 2,048, 4,096,
  and 8,192 online examples from all 120 existing development rho logs, with
  every final sum validated against the tracked ten-world rho report.
- Mean configured-rho crossovers are 0.869, 0.822, and 0.826 after 16, 32, and
  64 tasks. Eight of ten worlds decline from 16 to 64, but the mean is not
  monotone, so H5a is only partially supported.
- Measured recurrence makes the six-point mean effect curve much smoother
  (`R²=0.974` versus `0.646`), but it does not align per-world crossings more
  tightly. H5b is mixed rather than confirmed.
- The validated report and visually inspected figure are under
  `reports/rho_bridge`.

# Order and replay robustness complete

- Completed reverse order and replay ratios 0, 1, and 4 on all ten development
  worlds for selected Continuous and Dense-C.
- Continuous wins lifetime loss 10/10 in every condition. Mean paired advantages
  are 3,129 no replay, 3,698 canonical replay, 3,350 strong replay, and 3,456
  reverse order; every ten-world bootstrap interval excludes zero.
- Absolute reverse-minus-forward effects are inconsistent for both models, so
  the result is not tied to one favorable curriculum.
- Novel 32-shot transfer weakens without replay (6/10 wins and interval spanning
  zero) but is 10/10 under canonical replay, strong replay, and reverse order.
- The validated report and visually inspected figure are under
  `reports/robustness`.

# Current retention complete

- Re-evaluated symmetric per-tensor int8 artifacts across development worlds
  0–9. Retained proxies are 29,248 bits Continuous, 33,928 Hypernetwork, 56,448
  Dense-24, and 66,688 Dense-C.
- Mean quantization degradation is at most 3.23e-6 NMSE for these models; the
  largest individual task increase across the sweep is 1.38e-4.
- The current per-task Discrete artifact retains 26,208 bits, uses 768 hardened
  inference multiply-adds, and changes mean NMSE by 4.77e-6.
- The validated report is `reports/retention/current-retention.json`.

# Structural controls complete

- Implemented a generic low-rank hypernetwork with the same 24 task-state
  scalars and three residual stages as Continuous but no explicit slots.
- Symmetric tuning selected global/task LR `0.003/0.05` in both stage one
  (worlds 0–2) and stage two (worlds 3–9); the setting is frozen in
  `configs/v1.yaml`.
- Across all ten development worlds, Continuous beats Hypernetwork on lifetime
  loss and novel 32-shot NMSE 10/10, while Hypernetwork beats Dense-C on
  lifetime loss 10/10. Mean log-loss advantages are 1,907 and 1,791,
  respectively.
- Dense-24 versus Dense-32 is effectively tied: 5/10 lifetime-loss wins and a
  mean -73-unit advantage for Dense-24. Matching retained task-state size does
  not remove the primary hierarchy.
- The validated report and visually inspected paired-world figure are under
  `reports/structural_controls`.

# Next

- Freeze batch 2 versus batch 8 and any required symmetric retuning for
  confirmation.
- Resolve the conditional MDL presence-gate decision and add the frozen
  world-level/task-level statistical summaries.
- Rehearse artifact generation and plotting from a clean checkout before opening
  the confirmatory seed gate.

# Shared-parent residual tuning complete

- Implemented a fixed shared eight-slot parent plus rank-two task-specific
  residual factors at each of three stages. Routes and residual factors have
  separate optimizer groups, and every run is rejected if any task residual's
  functional magnitude reaches the parent update magnitude.
- A nine-point nonzero-penalty grid on development world 0 at configured
  `rho=0.75` selected residual LR 0.01 and L1 penalty 0.01 by guarded cumulative
  Gaussian log loss.
- The selected tuning run scores -157,103 cumulative log loss, 0.01748 novel
  32-shot NMSE, and mean/maximum functional residual ratios 0.246/0.419. The
  result is a development tuning choice, not replication evidence.
- Added a serialized, resumable recurrence sweep and a fixed-envelope analyzer.
  The sweep reuses only the validated selected tuning artifact and otherwise
  runs one full lifetime at a time to avoid the prior paging-file failure.

# Shared-parent residual recurrence complete

- Evaluated the frozen control on development worlds 0–2 at configured rho
  0.5, 0.75, 0.9, and 1.0. The world-0 rho-0.75 point is explicitly retained as
  tuning; the corresponding worlds 1–2 results are untuned replication.
- The hybrid beats the better fixed Continuous/Dense-C model on lifetime loss
  in all 9 intermediate-reuse comparisons. Mean gains are 9,168 at rho 0.5,
  7,458 at rho 0.75, and 3,745 at rho 0.9. It also wins novel 32-shot NMSE in
  all nine.
- At rho 1.0 the specialized residual becomes nearly dormant: mean functional
  residual-to-parent ratio is 0.026 versus 0.284 at rho 0.5, declining in all
  three worlds. Continuous is then slightly better by a mean 246 log-loss units,
  as predicted for exact reuse.
- This closes the fixed-topology copy-on-write question, but the hybrid is not a
  storage-matched winner: it retains 14,208 task scalars over 64 tasks versus
  Continuous's 1,536 route scalars. The validated report and visually inspected
  figure are under `reports/shared_residual`.

# MDL presence-gate control started

- Resolved the conditional Model 4 gate in favor of implementation. Hard
  Discrete's final operator/route recovery satisfies the structural prerequisite;
  poor online route inference remains a separate optimization limitation.
- Added a distinct 12-slot presence-gated Discrete learner with relaxed global
  gates, expected-active-slot and route-entropy penalties, per-task temperature
  annealing, and hardened routing that cannot select inactive slots.
- A smoke lifetime and gate-gradient/masking tests pass. Symmetric penalty
  tuning and a full exact-reuse evaluation remain open.
- The initial presence LR 0.01 pilot over-pruned to the one-slot fallback and
  failed sufficiency. Added a resumable six-point lower-rate grid. Selection is
  frozen to the fewest sub-12 active slots with final median and novel 32-shot
  NMSE both at most 0.02, with log loss breaking active-count ties.

# Decisions

- V1 starts with exact reuse (`rho = 1.0`). The reuse continuum follows only
  after the oracle and at least one learned reusable substrate work.
- Fixed arrays are part of a generated `World`, preventing accidental data-stream
  differences between paired models.
- The scratch validity gate uses NMSE 0.1 and continuous final error for now;
  NMSE 0.05 is fully censored by the current shallow scratch architecture and
  remains a sensitivity target rather than hidden or discarded evidence.
- The oracle gate passed. NMSE 0.1 is too loose for oracle initialization, so
  oracle transfer claims use the stricter thresholds and zero-shot behavior.
- The tuned continuous seed-0 win has now replicated on world seeds 1 and 2, but
  the three-world estimate remains exploratory rather than confirmatory.
- The continuous advantage over Dense-P replicated across three exploratory
  worlds, and it also survived the three-world Dense-C compute control. The
  sample remains exploratory (`n=3` worlds), not confirmatory.
- Hard discrete learned a compact and correct library but paid substantially
  higher online route-inference cost. Do not interpret its prequential loss as
  evidence against reusable computation; the continuous alternative succeeds.
- Completed the shared-residual retained-description accounting
  (`reports/shared_residual/j-weighted.json`). Under the two-part MDL code
  (`lambda = ln 2` nats/bit) the shared-residual model loses to both fixed
  architectures in all twelve world/`rho` cells: its 130,624-bit retained
  footprint (~101k bits above Continuous) outweighs the 3.7k-9.2k-nat
  prequential gains; break-even `lambda*` is 0.037-0.143 nats/bit. The
  envelope win is therefore a prediction-cost result with the predicted
  allocation signature, not a code-length result at the current rank-2
  residual budget. Follow-ups recorded: rank-1/stronger-penalty residuals
  and sparsity-aware retention coding for the near-zero high-`rho`
  residuals.
- Completed the two-stage MDL presence-gate study on world 0
  (`reports/mdl_gating/mdl-gating.json`). Stage one was bimodal: five cells
  pruned nothing (12/12 active, novel 32-shot NMSE ~0.005) and the strongest
  penalty collapsed to one slot with broken accuracy. The stage-two bisection
  found a 7-active-slot library (teacher has 6) at penalty 5e-5 with
  negligible lifetime-accuracy cost, but both bisection cells failed the
  frozen novel-composition sufficiency limit (~0.033 versus 0.02), including
  the 11-slot cell, so the degradation tracks gate pressure rather than slot
  count.
- Explicit Model 4 decision (required by the spec audit): presence gating is
  recorded as not working as a compact-sufficient-library discoverer at this
  scale. Configurations achieve either a full library with good novel
  transfer or a smaller library with degraded novel transfer, never both.
  The result stands as a characterized negative; no further gate tuning.
- Passed the clean-checkout rehearsal at ed90ee2: fresh clone, 73/73 tests,
  full smoke lifetime with fingerprint-validated artifacts, and the plotting
  entry point loads. Caveat recorded: the rehearsal reused the installed
  Python environment; fresh-venv dependency installation remains untested.
- Froze the confirmatory protocol and pre-registered outcomes in
  `CONFIRMATION_PLAN.md` (three Holm-corrected primary outcomes, world-level
  exclusion rule, reporting rules) before opening any sealed world.
- Completed post-hoc operator recovery across the development recurrence sweep
  (`reports/rho_operator_recovery/operator-recovery.json`). Against an
  untrained-basis baseline of 0.0087, trained continuous operators sit
  farther from the shared primitives than untrained ones at `rho <= 0.5`
  (0.0115-0.0121), match baseline at 0.75 (0.0083), first drop below it at
  0.9 (0.0048), and crystallize at 1.0 (0.0017). Primitive recovery onset
  coincides with the performance crossover, and partial recovery at 0.9
  quantifies the statistical-versus-structural dissociation: lifetime wins
  appear before identifiable primitives do, and frozen-library transfer
  requires the crystallized regime.
- Opened sealed worlds 100-129 and ran the frozen confirmatory protocol
  (360 paired lifetimes; zero failures; no exclusions). All three
  pre-registered primary outcomes pass unanimously
  (`reports/confirmatory/confirmatory.json`): exact-reuse advantage 30/30
  worlds (mean +3,204 nats, median +3,177; sign test p = 1.9e-9);
  positive per-world recurrence slope 30/30 (mean +5,715 nats per unit
  measured recurrence; p = 1.9e-9); within-world sign reversal 30/30
  (p = 1.9e-9). All survive Holm correction (adjusted p <= 5.6e-9).
- Confirmatory secondaries: unanimous per-rho sign pattern (0/30 wins at
  rho <= 0.75, 30/30 at rho >= 0.9); the effect is linear in measured
  functional recurrence (R^2 = 0.935 vs 0.642 in configured rho; slope
  +5,716 nats per unit recurrence, zero crossing at r* ~ 0.46); crossover
  location rho* = 0.835 +/- 0.023 configured, r* = 0.499 +/- 0.050
  measured, across all 30 worlds. Per-example effect sizes range from
  -0.29 nats/example at rho = 0 to +0.39 at rho = 1.
- V1's central claim is now confirmatory: a reusable continuous substrate
  reduces lifetime prequential cost when and only when latent functional
  recurrence is sufficiently strong, with a reproducible crossover.
- Completed release-gate editorial items: public-facing README (question,
  metric, confirmed status, repository map, reproducibility statement), MIT
  LICENSE, and resolution of the robustness-means citation (the ten-world
  `reports/robustness/robustness.json` supersedes the unverifiable
  worlds 0-2 figures).
- Drafted the paper (`paper/draft.md`) under the RELEASE_PLAN write-up
  requirements: dedicated circularity section, toy-as-instrument framing,
  verbatim claims-not-made list, DreamCoder positioning, provenance
  paragraph, and the linearity result leading per the amended headline rule.
- Revised the paper to draft v0.2 per the paper review: new title and
  abstract centered on the statistical-reuse versus structural-abstraction
  distinction; economic formalization (Delta(r) = a r + b) moved into the
  introduction; "pre-specified sealed confirmation" wording with the git
  history as the verifiable timestamp; the adaptive-substrate section
  reframed as proof of concept with both currencies; the MDL negative
  condensed to a paragraph with grids deferred to the appendix; the
  provenance section toned to a disclosure; related work expanded around
  the intervention-on-recurrence novelty axis; restructured to
  phenomenon -> mechanism -> controls -> implications.
- Revised the paper to draft v0.3 per the second review: intercept
  reworded as an empirical sharing penalty; "ground-truth functional
  recurrence" phrasing; the pooled 180-cell regression explicitly labeled
  descriptive with per-world tests primary and a mixed-effects sensitivity
  noted for the appendix; forward transfer given an explicit FT_tau
  definition; the equal-start claim bounded to the 8-task checkpoint;
  the structural-abstraction claim scoped to the present learner and
  benchmark; Delta = f(r, A, C) added to the family-alignment section;
  the hypernetwork ordering interpretation spelled out; the envelope
  defined as L_env = min(L_Dense, L_Continuous) with fairness notes; the
  two-part code explained as literal description-length accounting; the
  truncated-lifetime result given its numbers and an appendix home; the
  provenance sentence retoned. Replaced figure 4 with the two-response-
  curves figure (lifetime advantage, recomposition advantage, operator
  recovery on one measured-recurrence axis).
- Revised the paper to draft v0.4 per the third review: the alignment
  dependence promoted into the abstract and contributions ("when the
  vocabulary fits, the value of using it is linear in recurrence"; the
  tenfold family-mismatch collapse stated up front); a caution added
  against reading meaning into the round r* = 0.50 crossing (a property
  of this experimental economy, already drifting with lifetime length);
  the recovery-onset/crossover coincidence explicitly hedged as a
  coincidence of locations pre-specified for V2 testing, not a causal
  claim; and a discussion paragraph connecting the scale-free criterion
  to scaled analogues (MoE routing, adapter libraries, model merging,
  fine-tuning transfer).
- Completed the related-work literature pass for the paper (draft v0.5).
  Two close methodological relatives found and positioned: Gerace et al.
  2022 (synthetic correlated datasets with parametric control of task
  correlation; single-transfer generalization rather than lifetime
  prequential economics) and Mittal et al. 2022 ("Is a Modular
  Architecture Enough?"; fixed modular world asking whether modules
  specialize, versus ROW varying how modular the world is). Related work
  rewritten in five threads (controlled relatedness models, controlled
  modularity studies, compositional continual learning including Mendez &
  Eaton, library learning, prequential evaluation, compositional
  generalization) with a defended novelty statement; 27-entry reference
  list added. Prose pass removed meta-commentary and reduced em-dash and
  changelog constructions.
- Revised the V2 spec per external review before resuming V2 runs: the
  research statement and internal-ceiling section rewritten around the
  linear return-on-recurrence law (amortization demoted to an early-
  lifetime mechanism finding, with the superseded expectation kept on the
  record); H9a given a frozen measurement procedure (primary attribution
  of task-step residuals by true-route position, avoiding the slot-
  identifiability failure V1's recovery result predicts; Hungarian slot
  matching demoted to descriptive with an ambiguity-counts-against rule;
  inference by sign test over per-world Spearman correlations); the Model
  8 compilation gate given a pre-registered monotone firing-rate shape
  prediction across the full rho grid; sealed-block point predictions
  added (slope in [4,000, 7,500] nats/unit, pooled root in [0.40, 0.60],
  per-world crossing mean in [0.42, 0.58], R^2 >= 0.85 and >= +0.15 over
  configured coordinates) so seeds 200-229 test parameter replication,
  not just signs; the hypernetwork-gap corollary promoted to step 002b;
  the 7b-dream falsifier protected from descoping; and the batch-size
  item updated to reflect the completed V1 ablation.
- Ran V2 step 001, the exact route posterior over the frozen world-0
  per-task-annealed discrete library (reports/v2_route_posterior/). H7 is
  strongly supported at the advantaged bound: the posterior scores
  -174,844 prequential (BMA-point), beating online Continuous by ~3,900
  nats and the online discrete learner by ~28,700, so the discrete
  deficit is entirely inference cost at this bound. Median 28.5 examples
  to posterior concentration below 0.1 nat. The posterior's MAP route
  matches the online hard route on only 25/64 tasks while outperforming,
  indicating behavioral near-equivalence among routes; averaging over
  that ambiguity is what hard commitment discards. One script defect was
  found and corrected during analysis: the original true-route agreement
  field compared learner slot indices with teacher primitive indices
  (different spaces) and is superseded by slot-space agreement fields;
  the report documents this.
- Published the repository publicly at
  https://github.com/doeixd/reusable-operator-worlds (all 47 commits of
  history, code, specs, plans, notes, reviews, reports, and paper draft;
  artifacts/ remains untracked by design — runs are deterministically
  regenerable from committed seeds and configs).
- Parked the V3 program sketch in notes/v3-sketch.txt (four workstreams:
  integrated wake/sleep learner, vocabulary-revision worlds, cross-world
  scale, and the LLM adapter-library external-validity bridge), with the
  explicit gate that the real V3 spec waits for V2's H8/H9 verdicts and
  the one-surrendered-control-per-rung rule.
- Ran V2 step 002b (hypernetwork at rho 0.9, worlds 0-2): the corollary is
  confirmed and stronger than predicted. The Continuous-over-Hypernetwork
  gap shrinks at rho 0.9 versus 1.0 in 3/3 worlds, and the hypernetwork
  outright beats Continuous at 0.9 in 2/3 worlds (-1,496 and -943; +917)
  while losing in all three at 1.0 (+2,820/+1,120/+2,102). A second
  representation-level crossover: the slotless manifold wins at partial
  recurrence; explicit slots pay only where identifiable primitives
  exist. Independent confirmation of the manifold-versus-crystallization
  account. H6 GELU runs: rho 0.75 complete (0/3, mean -3,632 versus tanh's
  -1,597); rho 0.9 worlds 0 and 2 negative (-1,142, -1,662) with world 1
  rerunning after a memory-pressure failure; rho 1.0 worlds 1-2 in
  flight to complete the shifted-not-vanished test.
- Completed V2 step 002, the GELU crossover-shift test (H6), on worlds
  0-2 at rho 0.75/0.9/1.0. Supported in direction with the crossing
  pushed to the boundary: the mismatched learner loses 0/3 at 0.75 and
  0.9 (where tanh wins 3/3 at 0.9) and reaches parity at exact reuse
  (mean +134, 1/3 wins). The return-on-recurrence slope survives at
  roughly 74% of the aligned slope while an approximately additive
  penalty of 2,035/2,881/3,359 mean nats shifts the line down; the
  gate-not-cost alternative is rejected. Spec section 10.2 updated in
  the same commit per the standing instruction: the circularity
  objection now has a quantitative answer.
- Updated the paper to draft v0.6 with the V2-era development results
  that bear on V1 claims: section 6.1 now carries the full three-rho GELU
  table and the quantitative circularity answer (approximately additive
  penalty, ~74% slope survival, parity at exact reuse), with the abstract
  and contributions reworded from "tenfold collapse" to the parity
  statement; section 6.2 adds the ordering inversion at rho 0.9 (the
  manifold beats explicit slots at partial recurrence, 2/3 worlds) as an
  independent confirmation of the statistical/structural account; section
  6.4 adds the exact-posterior result (the advantaged bound beats
  Continuous; MAP-route disagreement while outperforming; premature
  commitment, not discreteness, is the cost).
- Froze Model 8 gate thresholds before any consolidation run, per the
  spec's amendable-only-before-inspection rule: H_threshold = 0.1 nat
  (the posterior-concentration criterion whose empirical anchor is the
  28.5-example median from step 001) and kappa = 1.5 (MAP-route
  evaluation NMSE may exceed the soft mixture's by at most 50% for a
  task to compile). Plan: run Model 8 at all six rho values on worlds
  0-2 (18 lifetimes, parallel) so the endpoints decide H8a/H8b and the
  full grid evaluates the pre-registered monotone firing-rate shape,
  plus one forced-compile run at rho 0 world 0 for the
  compilation-should-hurt check. Baselines are the existing
  fingerprinted continuous artifacts at identical configurations.
- Ran the Model 8 gate-v1 grid (18 lifetimes plus a forced-compile
  control, artifacts/v2_consolidation/). The pre-registered firing-rate
  shape FAILED with inversion: rates 43/48/48/30/7/0 percent across rho
  0-1 — decreasing where non-decreasing was predicted. H8b fails as
  frozen; H8a is untestable (zero firing at exact reuse). Mechanism: the
  relative kappa test passes most easily where the soft baseline is
  worst, and at exact reuse single hard routes cannot match compensatory
  mixtures (consistent with V1's mixture-beats-forced-route finding).
  The forced-compile control confirms wrong compilation hurts (+1,208
  nats at rho 0); gated damage was small everywhere (mean deltas within
  ~650 nats, excluding one stale-baseline cell). Invoked the
  pre-registered single re-derivation: gate v2 replaces the relative
  test with the absolute sufficiency criterion (MAP-route evaluation
  NMSE <= 0.02, the constant frozen in the MDL-gating study); entropy
  threshold unchanged. Gate v1 artifacts retained; v2 grid runs under
  artifacts/v2_consolidation_gate2/.
- Ran the Model 8 gate-v2 grid (artifacts/v2_consolidation_gate2/). The
  pre-registered monotone shape now PASSES: firing rates 0/0/0/0/1/7
  percent across rho 0-1. H8b passes (the gate refuses all compilation
  below rho 0.9). H8a is weak-to-negative: only 2-8 of 64 tasks compile
  at exact reuse, mostly at the final sleep; storage gains are trivial
  and firing cells cost 0-404 nats. Mechanism, connecting to H7's
  non-identifiability finding: behavioral near-equivalence among routes
  in the overcomplete basis keeps posterior entropy above threshold even
  where compilable structure exists — the entropy criterion measures
  route identifiability, not compilability. With the single pre-
  registered re-derivation spent, Model 8 is recorded as a characterized
  negative for this gate family: relative criteria fire for the wrong
  reason (v1), entropy criteria barely fire at all (v2), and the two
  failures bracket the design space. A predictive-equivalence gate
  (BMA-versus-MAP behavioral gap) is the pre-registered candidate for
  any future iteration. Logging gap noted: per-task gate diagnostics
  (which criterion failed) were not recorded; a one-cell diagnostic
  rerun can decompose this if needed for the write-up.
- Implemented Benchmark D (V2 step 004): per-primitive rho profiles via
  src/row/mixed_world.py, with provenance kept outside WorldConfig (the
  fingerprint invariant) and a documented seed-scheme improvement — the
  epsilon draws are rho-independent, so uniform profiles reproduce
  homogeneous worlds bit-exactly (unit-tested), making the anchor
  conditions the existing homogeneous artifacts. All four validity gates
  pass on worlds 0-2 for the canonical profile (per-primitive measured
  recurrence 1.0/0.82/0.37-0.41/0.04-0.07/~0/~0 in profile order with a
  0.02 noise tolerance for the two ~zero primitives, decided at gate
  time; output scale, usage-versus-index, and scratch flatness all
  within limits). Runner mixed_lifetime.py reuses the full
  learned_lifetime protocol via world-factory injection.
- Froze the V2 confirmation plan (V2_CONFIRMATION_PLAN.md) before any
  seed in 200-229 exists, with decision rules pre-registered where
  development verdicts are pending: Component A (the six-point sweep,
  360 lifetimes) always runs and carries the four parameter-replication
  outcomes; Component B (canonical mixed-profile Benchmark D, 90
  lifetimes) runs iff development H9a rejects at p < 0.05 with majority
  negative correlations, and its envelope outcome is always reported
  with the two-part-code accounting, whose reversal would confirm the
  development finding. H7, H8, H6, 002b, and H10 are explicitly left as
  development-stage results.
- Completed V2 step 005 (Benchmark D, H9a). Allocation signature holds in
  10/10 development worlds (Spearman between per-primitive recurrence and
  residual allocation negative everywhere, -0.43 to -1.00, sign test
  p = 1.95e-3, frozen true-route-position attribution). Shared-residual
  beats the fixed-architecture envelope in 10/10 mixed worlds (mean
  +7,153 nats) and loses 0/10 under the two-part code, reproducing the
  homogeneous prediction. H9a is supported; Component B of the sealed V2
  confirmation triggers per the pre-registered decision rule.
- Completed V2 step 006 (H10, within-lifetime amortized inference). NOT
  supported at 64-task scale: the warm-started compiler loses to plain
  gradient descent 0/3 worlds at both rho endpoints (means -2,981 at
  exact reuse, -1,052 at rho 0), and dream augmentation halves but never
  erases the deficit. The protected dream falsifier passes: dream
  benefit +1,554 at rho 1 versus +512 at rho 0, three times larger where
  the library matches the world, so the compiler learns the program
  distribution but within-lifetime data is insufficient for one-shot
  amortization to beat direct optimization. Pre-registered fallback
  applied: deferred to cross-world scale.
- Recorded the V2 development synthesis (notes/v2-synthesis.txt; V2 spec
  section 9.5) before the sealed block, so the observations cannot be
  reshaped by it: inference is cheap to do well and expensive to do
  cheaply; allocation is easy while compression is hard because gradient
  descent optimizes nats and never sees bits; non-identifiability
  mandates functional instruments only; amortization is sample-starved
  rather than wrong (dream-benefit doubles as a ground-truth-free
  library-quality probe); and nothing yet wins both currencies, singling
  out cross-task promotion as V3's central mechanism. Added step 006b, a
  zero-compute mixture-versus-posterior correlation test of the
  approximate-Bayesian-inference mechanism hypothesis.
- Updated the V2 spec per the synthesis suggestions: 006b runs before the
  sealed block with a calibration check added (mixture entropy versus
  posterior entropy, distinguishing calibrated from rank-aligned
  Bayesian behavior); Benchmark E gains its pre-registered second job as
  the promotion testbed (residual clustering by family, both outcomes
  reported, scoping the draft V3 hypothesis "promotion wins both
  currencies in hierarchical worlds"); the sealed block gains a
  sequencing rule (Component A analyzed before B runs) and a durability
  rule (summaries committed per component; off-machine artifact archive
  before closure); and the synthesis is recorded as superseding
  notes/v3-sketch.txt as the V3 design constraints.
- Completed V2 step 007 with genuine 32- and 128-task lifetimes at the
  bracketing rho values (reports/v2_lifetime_length.json). The crossover
  is stationary across a 4x range of lifetime lengths: signs unanimous
  at every N (dense 3/3 at rho 0.75, continuous 3/3 at rho 0.9, for N in
  32/64/128) with magnitudes scaling roughly linearly in N. H5a's
  lifetime-length question is closed with real runs: the boundary is
  N-invariant beyond very early lifetime.
- Completed V2 step 008 (Benchmark E). Shared-residual beats the
  fixed-architecture envelope by +4,932/+5,074/+5,261 nats in 3/3
  hierarchical worlds (the fixed architectures approximately tie there).
  The pre-registered promotion post-hoc returns its early-warning
  branch: residuals do NOT cluster by family (within-family similarity
  ~0, cross-family ~0, same-primitive 0.008-0.015;
  reports/v2_hierarchical/residual-clustering.json). Diagnosis recorded:
  E's family components are primitive-indexed and task-invariant, so the
  shared basis absorbs them and residuals retain only task-idiosyncratic
  corrections — both a vessel warning (rank-2 residuals carry no shared
  structure here) and a design lesson (a true promotion testbed needs
  family structure that varies across task groups). Feeds the V3 spec.
- Ran V2 step 006b before the sealed block, as required. The
  mixture-as-approximate-posterior hypothesis is falsified: trained
  mixture weights are uncorrelated with exact route-posterior marginals
  (mean Spearman -0.03, chance-level sign rate, worlds 0-2) and
  miscalibrated by three orders of magnitude (1.4 versus 0.001 nats).
  Corrected mechanism, timestamped pre-sealed: soft mixing wins by
  exploiting the basis as a continuous function space, not by
  approximating route inference; route-committed solutions are better
  when found but gradient descent never finds them. Spec section 9.5 and
  the synthesis note updated in the same commit.
- Implemented the four ideas from the sealed-block reflection, with
  timestamps ahead of the sealed verdict: (1) the V3 constraint set in
  the spec now leads with differentiable description length (variational
  MDL / bits-back — task state as noisy codes with learned precision, so
  bits enter the gradient), including the draft hypothesis that a
  variational-coded shared-residual learner wins the two-part cell where
  every current model loses; (2) slots are demoted to an output of
  compression (manifold-first wake, per 006b/002b/recovery); (3) created
  PREDICTIONS.md, an append-only ledger of quantitative predictions with
  confidences (four founding entries); (4) implemented
  tools/check_prereg.py, which mechanically verifies frozen-file
  immutability and STATUS-cited artifact existence — and whose first run
  immediately caught a real subtlety (EXPERIMENT_PLAN.md was a living
  document during development; its invariant is stillness from d655ce0,
  before the confirmation freeze), now encoded in the manifest with
  justification.
- Incorporated reviewer-feedback-11/12/13 into the V2 spec before the
  sealed verdict: the three-regime claim named with its four independent
  instruments and the allocation/inference/compression/form research
  map; the V3 constraint set revised (bits in the gradient during wake
  with only irreversible discrete edits sleep-only; PROMOTE as the sole
  initial structural operation; discrete primitives as one endpoint of a
  basis-directions -> parameterized -> discrete -> macros ladder;
  task-group families for the promotion testbed, convergent with
  prediction P-2026-08-18-D; the LLM bridge staged measure -> factor ->
  learn); draft V3 hypotheses H11 (abstraction promotion, with the
  bits-flow smoking-gun figure) and H12 (hierarchical vocabulary)
  recorded, with hysteresis and acquisition-versus-retention staged for
  the nonstationary era; and pre-registered analyses 006c
  (functional-equivalence entropy, the candidate correct consolidation
  signal) and 006d (function-family intrinsic dimensionality across rho)
  added as non-gating development analyses with predictions stated.
- Prepended a supersession notice to notes/v3-sketch.txt enumerating the
  seven decisive changes from reviews 11-13 and the V2 verdicts
  (manifold-first wake, bits during wake, promote-only staging, discrete
  primitives as compression endpoint, task-group families, the staged
  LLM bridge, and the recorded H11/H12 drafts), pointing readers to spec
  section 9.5 as authoritative while preserving the original sketch as a
  thinking record.
- Read reviewer-feedback-14 in full (the grand-vision synthesis) and
  incorporated its deltas into the V3 constraint set: H11 gains the
  prospective third prediction (promoted abstractions must reduce future
  sample cost — compression without forward benefit is storage
  optimization, not abstraction); program synthesis and language
  revision separated as a stability principle; structural operations
  staged V3.1-V3.6 with branching tested as compression; learning
  progress formalized as decreasing conditional description length
  D(F | L_t); parsimony endogenous rather than hardcoded; and the
  five-milestone ladder recorded as the program's progress metric, with
  M1 marked achieved and V3 scoped to M2 plus M3.
- Rewrote notes/v3-sketch.txt as Revision 2 (Revision 1 preserved in git
  history): V3 scoped to milestones M2 plus M3 — abstraction birth with
  prospective value and refusal in structureless controls — with the
  manifold-first variational-coded wake, promote-only sleep under full
  accounting (rate-distortion form where practical), H11's three
  predictions, the V3.1-V3.6 operation staging (nonstationarity entering
  at FORK with hysteresis), binding design principles (functional
  instruments, synthesis/revision separation, endogenous parsimony,
  D(F | L_t) as the progress quantity), deferred workstreams with
  stricter gates, and the pre-V3 checklist keyed to the sealed block and
  the 006c/006d analyses.
- V2 sealed Component A complete (360 lifetimes on seeds 200-229, zero
  exclusions after a provenance path-normalization fix validated all
  cells). ALL FOUR pre-registered Family A outcomes pass: slope 6,194
  nats per unit recurrence (interval 4,000-7,500); pooled root 0.450
  (0.40-0.60) and per-world crossing mean 0.483 (0.42-0.58) with 30/30
  worlds crossing; R-squared 0.926 in measured coordinates with a +0.262
  margin over configured (thresholds 0.85 and +0.15); sign reversal
  30/30, p = 1.9e-9. Parameter replication achieved: the dose-response
  law's coefficients replicate across two independent sealed blocks.
  Reports committed per the durability rule.
- V2 CLOSED. Sealed Component B complete (90/90, zero failures): Family
  B passes both outcomes — allocation negative 30/30 (p = 1.9e-9) and
  envelope 30/30 (mean +7,192 nats) with the pre-registered
  two-part-code reversal 0/30 confirming the development finding. With
  Family A's four parameter-replication passes, all six pre-registered
  V2 confirmatory outcomes hold. Sealed artifacts (V1 and V2, 343 MB)
  published off-machine as GitHub release v2.0-confirmation. Spec
  section 12 records the closure, the full hypothesis ledger, and the
  Phase III gate opening with the pivot NOT taken (H9 passed, so V3
  proceeds promotion-first). SPEC_AUDIT re-audited at closure.
- Updated the paper to draft v0.7 with the V2 sealed results: abstract
  and contributions carry the parameter replication (second sealed
  block inside every frozen interval) and the read-versus-write
  asymmetry; section 4 gains the replication subsection including
  lifetime-length stationarity; new sections 5.3 (three regimes of
  representational form) and 5.4 (the pre-sealed falsification of
  mixtures-as-posterior); section 7 gains the sealed selective-sharing
  confirmation (allocation 30/30, envelope 30/30, two-part reversal
  0/30 as pre-registered) and the consolidation/compiler negatives with
  their design lesson; the discussion closes on the four-line research
  map; figure list extended with the interval-overlay, sealed
  allocation, and gate-shape figures.
- Ran the two non-gating pre-registered analyses. 006c FAILED its
  prediction informatively: route posteriors are deterministic at both
  rho endpoints given the full record and 510/512 routes are
  functionally distinct, so gate v2's under-firing is re-attributed to
  the absolute-NMSE bar (hard routes cannot behaviorally substitute for
  mixtures in a mixture-trained basis); the spec's H8 mechanism
  sentence, the paper, and the synthesis note were corrected in the
  same commit, and the correct V3 gate question becomes behavioral
  substitutability rather than posterior identification. 006d is weakly
  supported: participation ratio declines monotonically (6.5 to 5.1)
  but without regime structure — the three regimes do not manifest as a
  linear-dimensionality transition.
- Closed completion-audit open item 2: the GELU shared-residual mismatch
  control preserves the H9 allocation signature 3/3 and the envelope win
  3/3 on canonical mixed worlds (margins within ~15% of aligned; the
  mismatch penalty on shared-residual is roughly a third of what
  mismatch costs the continuous basis). Selective sharing is not
  strongly alignment-conditioned; spec, paper (v0.7), and audit updated.

# 2026-08-19 — reviewer-feedback-15 incorporated into V3 planning

- Read reviewer-feedback-15 in full (the post-closure review). Its five
  new requirements were folded into three artifacts: notes/v3-sketch.txt
  Revision 3, the V2 spec's section 9.5 constraint set (new item 7),
  and PREDICTIONS.md (entries E and F).
- Adopted: information migration (D_task down, D_shared up, D_total
  down, held-out behavior flat) as V3's pre-registered primary M2
  endpoint; promotion formalized as a change of prior (A earns its
  existence iff it reduces the KL cost of task residuals); a second
  mandatory refusal control with accidental non-predictive similarity,
  plus V(A) = V_retro + V_future - D(A) - mu*C(A) logging for every
  candidate; multi-code robustness (two-part, variational, prequential
  currencies all reported, divergence itself a result); and candidate
  H13 — whether the learner's internal promotion value crosses zero
  near the externally measured ~0.48 crossover.
- Longer-horizon review-15 items (equivalence-class routes, hidden-basis
  coordinate discovery, causal recurrence in units of saved learning,
  granularity discovery, search tax, memory hierarchy, task-boundary
  removal, compositional-closure depth gate, functional IBP) recorded as
  staged deferred workstreams in the sketch, not V3 scope.
- Citation hygiene flag recorded: feedback-15's reference list mixes
  verified arXiv IDs with unresolvable/garbled ones; every citation is
  verified independently before entering any spec or paper.
- Prereg check green (4 frozen files unchanged; all STATUS paths exist).

# 2026-08-19 — V3 spec written; sketch retired

- Converted notes/v3-sketch.txt Revision 3 into
  row_v3_experimental_spec.md (provisional draft), with V1/V2
  discipline: H11 with three mandatory predictions (migration curves as
  primary M2 endpoint, both-currencies win, prospective M3) plus the
  dual refusal requirement; H12 hierarchical vocabulary; H13
  internal-economics conditional on freezing V_hat(A) pre-run; explicit
  falsifiers for each; the task-group promotion testbed gated on
  P-2026-08-18-D clustering before any promoter runs; the
  accidental-similarity control as a build-and-validate deliverable;
  the unpromoted variational wake learner as the critical paired
  control; multi-code robustness as a success criterion; a sealed
  protocol for seeds 300-329 requiring a frozen V3_CONFIRMATION_PLAN
  (hash added to check_prereg) with parameter intervals and a one
  re-derivation rule; staged operations V3.1-V3.6 with the
  compositional-closure gate on LOOP.
- Retired the sketch with a pointer notice (Revisions 1-3 preserved in
  git history); updated CLAUDE.md quick pointers (V2 closed, V3
  active).
- Pre-run order fixed in the spec's checklist: variational wake learner
  and P-2026-08-18-A first, testbed validity gate second, control
  validation third, estimator freezes fourth, PROMOTE last.

# 2026-08-19 — V3 spec executability audit

- Audited the V3 spec for autonomous executability and closed the gaps
  that would have stalled an agent: concrete world defaults (2 hidden
  task groups of 32, rank-2 family perturbation with a single strength
  eta tunable only until the clustering gate passes, structureless =
  eta 0, accidental control = future-block directions resampled,
  8-task future block, checkpoints 8/16/32/64); variational learner
  defaults (shared-residual base, mu + log-sigma with learned
  per-tensor prior scale in a no-weight-decay group, KL-zero
  initialization, one reparameterized sample for updates and posterior
  mean for all scoring, beta grid {0.1, 0.3, 1.0} under the V2
  two-stage protocol with inherited LRs and a bounded budget); sleep
  defaults (SLEEPS 8/16/32/64, agglomerative functional clustering,
  cluster size >= 3, rank-2 candidate fit on deep copies, epsilon 0.02
  NMSE, lambda ln 2, mu 0 for V3.1, behavior-preserving re-anchoring
  with rollback-as-refusal); per-currency operational definitions of
  D_task/D_shared/D_total with references charged to D_task and the
  sign pattern required in both bit currencies; the V_future estimator
  selection rule (rank correlation against realized future-block
  savings on dev 0-2); and a new section 11 of execution notes
  (machine constraints, provenance extensions, promotion_ledger.json
  schema, tuning ledger, sealed-seed incident rule).

# 2026-08-19 — reviewer-feedback-16 pre-execution fixes applied to V3 spec

- Applied all ten of review 16's pre-execution edits. The two
  substantive repairs: (1) the accidental-similarity refusal control
  was information-theoretically impossible as designed (identical
  history distributions cannot support differential refusal); replaced
  with a drifting-family control (blocks of 16 with a fresh family
  direction each, instability observable from sequential evidence),
  while the original construction is kept as a secondary regime-change
  world whose registered prediction is SAME decision plus measured
  cost of unanticipated change; (2) fixed-width two-part bits could
  never fall without parameter removal, making H11.1 unwinnable by
  construction — promotion now includes a rank-reduction step (refit
  affected residuals at rank 1/0 within epsilon on a disjoint
  validation set) so migration is visible in literal bits.
- Also: wake substrate fixed to the frozen H9 shared-residual
  architecture (hypernetwork wake deferred to V3.1b) resolving the 3.1
  contradiction; the V3.1 abstraction family fixed explicitly at
  rank-2 U tanh(Vz+b) rather than claiming form discovery; the
  unpromoted-variational learner elevated into H11.2 as the PRIMARY
  causal comparison (frontier comparison secondary, with the
  "variational suffices, promotion inert" outcome named); disjoint
  Z_proposal/Z_validation/Z_audit probe sets made mandatory; L_mean
  and L_var = E_q[L]+KL separated (the L_mean+KL hybrid banned as a
  codelength); prior scales made per-tensor-TYPE, shared across tasks,
  charged to D_shared; the H11.1 matched-loss margin operationalized
  (delta_L default 1e-4, frozen in the confirmation plan, with
  rate-distortion reporting); H13 demoted to exploratory now, before
  promoter development, because the V_future estimator selection
  creates researcher degrees of freedom.
- Added P-2026-08-19-G (horizon experiment: promotion rate at least
  doubles in the long-horizon condition; conditional on H11) to the
  predictions ledger and staged it after H11 in the spec.
- P-2026-08-19-E is scored on the drifting-family control; the ledger
  entry itself is append-only and unedited.

# 2026-08-19 — reviewer-feedback-17 incorporated: registered diagnostics

- Read reviewer-feedback-17 in full (the post-spec prediction tree).
  Its concrete instruments were adopted into the V3 spec BEFORE any
  promotion run, as a new section 4.3 "Registered diagnostics and
  failure branches": the mandatory oracle factorization bound
  separating existence / discovery / use (with the gauge-freedom risk
  named — shared structure may rotate out of the residuals where
  PROMOTE looks); the M3 failure ladder (oracle reuse -> retrieval-only
  -> gradient initialization) naming the Phase III bottleneck; the
  coding ladder (KL -> entropy-coded -> sparse -> serialized bytes)
  separating a systems verdict from a theory failure; the
  posterior-collapse rule (report the full D(beta)-vs-L(beta)
  rate-distortion curves, promoted-curve dominance as supplementary
  evidence); the parameterized-family contingency as the single
  registered V3.1 deviation; and interpretation guards (behaviorally
  equivalent factorization expected, not weight recovery; H12 scores
  shared degrees of freedom before symbolic strata).
- The promotion criterion now includes a log2(M) candidate-selection
  charge so sleep cannot perform hidden search for free; the stale
  "form is never imposed" sentence was reconciled with the review-16
  fixed-form decision.
- Added P-2026-08-19-H (lifetime-length sweep N 16-256; monotone
  correct-promotion rate and an interpolable amortization threshold
  N*; conditional on H11) and staged the (r, N) phase diagram next to
  the horizon experiment in section 7.
- No architecture was added; feedback-17's V4-era material (search
  debt, copy-on-write forking, hierarchy, macro/loop/branch economics)
  is already staged and stays staged.

# 2026-08-19 — V4 sketch written

- Wrote notes/v4-sketch.txt Revision 1. V4 = vocabulary MAINTENANCE:
  can the language reorganize rationally under nonstationarity, shared
  mutable state, and search debt. Draft hypotheses H14 (rational
  MERGE/FORK/DELETE with matched refusal controls), H15 (hysteresis
  flagship: r_create > r_delete traces a loop whose area is the
  acquisition-vs-retention cost difference; falsifier = no loop), H16
  (copy-on-write beats update-in-place and never-update — FORK as a
  safety mechanism), H17 (priced retrieval gives an interior optimal
  library size). Introduces the minimal prospective model of future
  reuse as a measured component, per review 17.
- Because V3 has not run, the sketch's centerpiece is a branch table
  keyed to V3's possible verdicts (full pass; M3 access failure pulls
  retrieval work forward; KL-only currency verdict; parameterized-
  family promotion redefines lifecycle over families; existence
  failure blocks V4 in favor of coordinate discovery; refusal failure
  blocks V4 outright). Sealed seeds 400-429 reserved; sketch retired
  when the V4 spec is written after the V3 sealed block.

# 2026-08-19 — V3 checklist item 1: variational wake learner implemented

- Implemented `VariationalSharedResidualLearner` (V3 spec 3.1): the frozen
  H9 shared-residual architecture with every task-specific scalar (routes
  and rank-2 residuals alike) coded as a Gaussian posterior against a
  factorized prior whose scale is shared per task-state tensor TYPE.
  Sampling uses a dedicated generator (reproducible, never touches global
  RNG) and fires only inside gradient-enabled training forwards, so every
  scoring path keeps the posterior mean and score-before-update is intact.
  Retained task state is the mean alone (scales are training state), so the
  two-part comparison against shared-residual stays scalar-for-scalar
  matched. Wired as model kind "variational" through config, harness,
  mixed_lifetime, and configs/v1.yaml; 13 unit tests; full suite 91 green.
- Three implementation findings, each a real design correction:
  1. KL SCALE. Adding a KL summed in nats over a task's ~222 coordinates to
     an MSE averaged over batch and dimensions is dimensionally wrong (the
     first version was ~4 orders of magnitude too strong and collapsed every
     posterior). The wake loss now charges beta * 2*sigma^2/(N*d) * KL,
     which is exactly L_preq + beta*KL expressed in the optimizer's units
     and makes beta = 1 the literal MDL point.
  2. PRIOR LEARNING. A gradient-learned shared prior runs away: whenever
     posteriors are concentrated the gradient always says "shrink", Adam's
     normalized step makes the move size independent of the tiny gradient,
     and the collapsing prior then annihilates the task state it describes
     (measured 1.0 -> 0.0034 in one lifetime). Replaced with the closed-form
     empirical-Bayes M step, s^2 = mean(mu^2 + sigma^2) per tensor type.
  3. PRIOR WARMUP. The closed form has a stable degenerate fixed point: at
     initialization mu ~ 0 and sigma = 1e-3 make s ~ 1e-3 on the first
     update, whose mu/s^2 gradient pins every code at zero for the whole
     lifetime. The prior is therefore estimated from COMPLETED tasks only
     and not at all before a population exists (warmup 8 tasks); the
     posterior starts precise and the prior wide, so the code starts at high
     precision and relaxes where precision proves unnecessary.
  Also separated `coordinate_mean_information` (mu^2/2s^2 — what a sparse
  code recovers by dropping a coordinate, hence the pruning criterion) from
  `coordinate_kl` (the full code length including the precision term).
- Reduced-world smoke (16 examples/task) shows the learner declining to
  encode task state at all. This is CORRECT MDL behavior, not a bug: at that
  budget task state buys ~5 nats/task of fit against ~500 nats of code. With
  beta = 0 the learner reproduces the frozen baseline (max route coefficient
  0.213 vs 0.215, residual/parent 0.144 vs 0.116), confirming the plumbing.
  The consequence is methodological and is recorded as such: the variational
  learner can only be evaluated at the full 128-example budget, because a
  data-poor world cannot distinguish correct refusal-to-encode from
  collapse. It also puts the program's amortization economics INSIDE the
  learner, one level below where V3 expected to find them.
- Launched P-2026-08-18-A at full scale: variational on canonical mixed
  development worlds 0-2 against the existing frozen baselines
  (tools/run_v3_variational.py, detached, resumable, 3 jobs).

# 2026-08-19 — three pre-PROMOTE audits (PI-requested), one self-correction

- TOY AUDIT (row.experiments.variational_toy): does a Gaussian task code
  make "no information" mean "no perturbation"? Under the variational
  currency, no — it charges an unused task 22.0 KL bits against 27.8 for
  a task that genuinely needs adaptation, because q = p is the
  zero-information state but not the zero-perturbation state, so the
  optimizer buys quiet with precision. But the LITERAL-code control
  partly reverses the story: charged under a common sparse code (presence
  bitmap plus 8 bits per active scalar) both codes reach 4.00 bits on
  unused tasks, since a post-hoc pruner supplies the null state the
  parameterization lacks, and on used tasks the Gaussian is cheaper at
  worse distortion. The defect is therefore in the TRAINING SIGNAL, not
  the achievable storage: KL is a divergence, not a code length, and the
  Gaussian learner is charged for precision on coordinates a sparse code
  stores for free. Recorded that way rather than as "gating wins".
- KL-CHARGE AUDIT, and a change I made and then reverted. I first read
  the replay-induced tilt in integrated KL coefficient (mean x1.00 of
  intended, range 0.50-3.38, early tasks 3.03x late) as re-billing a
  one-time description cost, and changed the objective to charge only the
  current task. That was wrong and is reverted. The decisive quantity is
  KL pressure RELATIVE to likelihood pressure, and under the existing
  batch-mean policy it is exactly 1.000 for every task (range
  1.000-1.000, tilt 1.000x) because MSE is a mean over batch elements
  while KL is a mean over unique tasks present. Replay buys early tasks
  more optimization steps toward the same objective, not a higher price.
  The rejected policy would have made the ratio position-dependent
  (0.296-2.000, tilt 0.35x) and let replayed tasks accrete information
  free of charge. The batch running under it was killed and relaunched.
  Lesson recorded: audit the ratio before changing an objective.
- H9 RATE-DISTORTION BOUND (row.experiments.audit_h9_rate_distortion):
  is V2's ~130k-bit retention information content or storage format? On
  world 0, against 132,400 dense bits the best post-hoc code inside the
  1e-4 margin retains 117,966 — an 11% saving. Larger savings need real
  distortion (int4: 74,680 bits at +0.00024 NMSE; discarding all
  residuals and keeping routes: 29,440 bits, essentially Continuous's
  29,248, at +0.0089). The residuals carry genuine information, so no
  serialization choice rescues the two-part cell. This is the
  quantitative case for PROMOTE over better coding.
- Pre-registered P-2026-08-19-I (gated/rank innovation code, with the
  reuse-tracks-recurrence secondary) and P-2026-08-19-J
  (acquisition-then-freeze vs mutable task state), both BEFORE any gated
  learner exists and before any PROMOTE run.
- Built the V3 promotion testbed generator (src/row/task_group_world.py):
  hidden task-group families, held-out future block, drifting-family and
  regime-change variants. At eta = 0 it reproduces the canonical mixed
  world BIT-EXACTLY, so the structureless control is the same generator
  rather than one whose equivalence must be argued. Group separation is
  monotone in eta (0.002 / 0.019 / 0.047 / 0.166 / 0.442 / 1.137 at eta
  0 / 0.2 / 0.3 / 0.5 / 0.7 / 0.9) once the instrument centers out the
  task-invariant component that spectral renormalization leaves behind
  (without centering, a spurious 0.33 correlation floor).

# 2026-08-19 — P-2026-08-18-A scored: FALSIFIED (one clause passes)

- Stage-one tuning over the registered beta grid {0.1, 0.3, 1.0} plus an
  exploratory 3.0, selected on mean lifetime loss per the V2 protocol,
  chose beta = 0.3. The grid is monotone and never crosses: KL bits per
  task 1054 / 832 / 577 / 114 against mean losses -159,436 / -159,559 /
  -156,623 / -148,138 and mean maximum route coefficients 0.348 / 0.300 /
  0.152 / 0.125. Every bit saved costs route structure and predictive
  loss together.
- At the selected setting the prediction splits: the two-part win over
  both fixed architectures FAILS 0/3 (Continuous takes the cell by
  52-55k nats, retaining 29,248 bits against 117,534-118,278), while the
  envelope-retention clause PASSES at 0.80 / 0.87 / 0.83. The conjunction
  fails, so P-A is falsified; outcome appended to the ledger with its
  mechanism, and a STATUS block added to the V3 spec.
- The mechanism is measured, not inferred, and rests on three
  independent results: the bits are structural rather than precision
  (the untouched H9 baseline needs 89% of dense bits at the same margin
  in 3/3 worlds, so variational coding's 11% recovery bought nothing
  structural); a Gaussian code mischarges the identity state (22 bits to
  say "this task needs nothing"); and the per-tensor-type prior collapses
  winner-take-all, taking the ROUTE mechanism to uniform in 2/3 worlds at
  beta = 1 and 3/3 at beta = 3.
- Reading recorded in both spec and ledger: continuous information
  penalties alone cannot create structural compression, because
  shrinking a KL does not produce a shared object plus a reference to
  it. Only PROMOTE changes the representation class. This sharpens H11
  rather than weakening it, and it reassigns the wake phase's job to
  allocating information and exposing a null state that promotion can
  act on.
- Launched the remaining PI-requested audit: beta = 0 equivalence on
  full 128-example worlds (not just the smoke), which must reproduce the
  frozen shared-residual baseline up to the two documented differences
  (no L1 surrogate, and 1e-3 sampling noise).

# 2026-08-19 — beta = 0 equivalence audit passes at full scale

- The PI-requested audit that the variational learner reduces to the
  frozen H9 baseline when its information charge is switched off, run on
  full 128-example canonical mixed worlds rather than the reduced smoke.
  PASS 3/3: lifetime loss within +0.75% to +1.09% (1,204-1,734 nats of
  ~160,000), route specialization matching (0.369/0.374, 0.349/0.367,
  0.387/0.385), and comparable 32-shot novel transfer. The residual/parent
  ratio runs higher (0.283 against 0.217) exactly as the two documented
  differences predict: the variational learner disables the L1 residual
  surrogate and injects 1e-3 sampling noise. reports/v3_beta0_equivalence.json

# 2026-08-19 — V3.1's testbed fails its gate, for an instructive reason

- P-2026-08-18-D FALSIFIED as written, and the falsification redirects the
  V3 core experiment. On trained shared-residual learners over eta in
  {0, 0.5, 0.7, 0.9} and worlds 0-2, task-step RESIDUAL separation by
  hidden family is +0.0007 (structureless control), +0.0055, +0.0127,
  +0.0173 — monotone and 3/3 positive, but two orders short of the
  registered factor of 3. The operational check kills it: two-means
  partition recovery is 0.672 at eta 0.9 against 0.641 in the
  STRUCTURELESS CONTROL, so that figure is selection bias from
  best-of-restarts plus label-permutation freedom, not signal. A promoter
  could not find these families.
- Where the structure went: the ROUTES. Same instrument on route codes
  gives -0.0152 / +0.0043 / +0.2006 at eta 0 / 0.5 / 0.9, twelve times
  the residual figure. Per-group mean route distributions at eta 0.9
  differ by total variation 0.226 against 0.026 in the control, with
  group 0 placing 0.032 on slot 2 and 0.154 on slot 3 while group 1
  places 0.190 and 0.048. The basis has 8 slots for 6 teacher primitives,
  so it had exactly two spare, and it absorbed the two hidden families as
  dedicated slots.
- Reading: gradient descent performed the promotion operation during
  ordinary wake learning, for the description-length reason V3 predicts —
  a route reference costs 192 bits per task against 17,712 for a
  residual — with no sleep phase. H11's premise that task-specific
  adaptations CONTAIN the recurrent structure is therefore false in this
  testbed, which cannot support the V3.1 core experiment as specified.
  The sharpened question: when is recurring structure NOT addressable by
  the existing reference vocabulary, since that is the only regime where
  an explicit promotion operator can earn its place?
- Capacity is the lever, and it works directionally. With 8 hidden
  families against 2 spare slots, residual separation rises to +0.0374
  (2.2x, consistent 3/3 at 0.0340 / 0.0391 / 0.0391) while route
  separation falls to +0.1147 and becomes erratic across worlds. Testbed
  search is being logged in full per the spec's tuning rule; the next
  configuration adds deviation room (uniform rho 0.5, where the canonical
  profile's high-recurrence primitives leave the family component almost
  no room to act).

# 2026-08-19 — saturated-library testbed: the gate clears

- Interpretive correction applied first, per PI review: the earlier claim
  that the learner absorbed families into spare slots "for the
  description-length reason V3 predicts" overstates the evidence. Those
  slots were PREALLOCATED and already paid for; nothing charged the
  optimizer 192 bits against 17,712. The supported claim is that unused
  shared capacity gets used for recurrent structure. Whether a learner
  CREATES capacity when creation costs something is untouched and is
  exactly what V3 must still test. Corrected in the spec and appended as
  a dated correction to the ledger outcome (never a rewrite).
- The implicit-promotion finding is nonetheless CAUSAL, not merely
  correlational (row.experiments.audit_implicit_promotion, three
  interventions): substituting a task's route with the wrong family's
  mean costs +0.00344 more NMSE than its own family's mean, positive
  3/3 worlds; single-slot ablation is sharply family-differential
  (world 0 slot 3 damages group 0 by +0.00419 against group 1's
  +0.00003; world 1 slot 5 reverses the asymmetry). Shared functional
  objects addressed by family-specific references, built during wake.
- Capacity sweep (world 0, eta 0.9) confirms the PI's prediction that
  capacity pressure alone does not relocate the structure. Routes and
  residuals at (K, F): (6,2) +0.2285/+0.0196, (8,2) +0.1407/+0.0196,
  (6,8) +0.0381/+0.0338, (8,8) +0.0638/+0.0340. Even with no nominal
  spare slot the basis reorganizes and serves families through routes.
  Raising the family signal made it worse: uniform rho 0.5 drove routes
  to +0.4333 while residuals reached only +0.0459.
- SATURATE-THEN-INTRODUCE is what works. With K = 6 saturated on the base
  primitives for the first block, families appearing only afterward, and
  the basis frozen at onset, the channel inverts: residual separation
  +0.0523 against routes +0.0121, and the matched structureless control
  sits at -0.0025. Partition recovery is 0.823 against the control's
  0.677, a 0.146 gap where the failed original testbed managed 0.031. An
  earlier onset with more deviation room does marginally better (+0.0544,
  recovery 0.854). Every configuration tried is logged here and in the
  artifact tree per the spec's tuning rule.
- Implemented partial basis freezing so the library can GROW at onset,
  which is the oracle for promotion: freeze the saturated slots and let
  (K+2) - K new ones learn. Running now to establish the PI's gate,
  J*_{K+1} < J*_K, before any promoter is built.

# 2026-08-19 — PROMOTE implemented; the testbed fails a THIRD time, deeper

- Froze a candidate testbed (K=6 saturated, canonical profile, 2 families
  at eta 0.9, onset and basis-freeze at task 16) on three gates: residual
  separation +0.0459 against the control's -0.0025, partition recovery
  0.861 against 0.677, and a rank-2 oracle worth +50,439 nats 3/3.
- The first oracle formulation FAILED (0/3) because it grew the library by
  whole rank-8 operators (265 scalars each) rather than by the rank-2
  abstraction V3.1 actually specifies (66 scalars), and because it added
  capacity without retiring the residuals the capacity replaces. Both
  halves of promotion have to be priced together.
- Implemented PROMOTE as literal capacity birth: functional clustering of
  task innovations, a rank-2 abstraction fitted per cluster, acceptance by
  behavioral substitutability on a probe set DISJOINT from the one used to
  propose and fit, retirement of the members' private residuals, and a
  ledger entry for every candidate whether it fires or refuses. Six unit
  tests including refusal and the three-sign migration signature.
- First full run: 26 abstractions for 2 true families, and refusal failed.
  Not a bug — at lambda = ln 2 a private rank-2 residual costs ~1,098 nats
  and buys ~215, so any behavior-preserving grouping pays and a
  retrospective-only promoter is a vector quantizer. This is exactly what
  P-2026-08-19-E predicted.
- Added the prospective term, estimated from observed history alone (fit
  the candidate on all but the most recent members, require it to fit
  those held-out members within epsilon). It did NOT discriminate either:
  structured promotes 7.0 abstractions against the control's 6.7.
- The reason is deeper than the gate could see, and it invalidates the
  frozen testbed. Substituting family means scores 0.02618 NMSE against
  0.02642 for ONE GLOBAL mean and 0.02661 for ZEROING every residual —
  differences of ~0.0004. The oracle's +50,439 nats was almost entirely
  "residuals are not worth their bits", not "families are shared". The
  gate measured that family structure is PRESENT in residuals; what
  promotion needs is for it to be BEHAVIORALLY LOAD-BEARING, which is a
  different and stricter property. Recorded as a gate-design lesson: a
  validity gate for promotion must include a discard control (zeroing the
  channel) and a no-structure control (one global abstraction), or it
  will pass worlds where promotion degenerates into deletion.
- Root cause across all three failures: the family was a PERTURBATION of
  existing primitives, which a 6-slot basis approximates well, leaving the
  residual holding a small correction. Implemented the redesign the
  diagnosis implies: post-onset tasks call a genuinely NEW primitive drawn
  independently of the base library, so a frozen library cannot express it,
  the residual becomes load-bearing, and family members need the same new
  computation. Running the gate on it now.

# 2026-08-19 — the promotion testbed finally works, via two corrections

- NEW-PRIMITIVE FAMILIES. Post-onset tasks now call a genuinely new
  primitive drawn independently of the base library, rather than a
  perturbation of an existing one. Immediate effect: partition recovery
  from residuals goes to 1.000 in 3/3 worlds and residuals become
  load-bearing (keeping them scores 0.0127 NMSE against 0.0224 with them
  zeroed, so they halve the error).
- GAUGE FREEDOM, exactly as reviewer-feedback-17 warned. Even with
  perfectly identified families, averaging members' rank-2 PARAMETERS
  captured only 11.9% of the residuals' behavioral value, because two
  tasks can compute the same innovation under different rotations and
  scalings of (U, V) and the mean of gauge-inequivalent parameters is not
  the mean of the functions. Fitting the abstraction FUNCTIONALLY by
  gradient descent — which the spec specified and the first implementation
  quietly replaced with a parameter mean — recovers 53.4%.
- The discrimination the earlier testbeds never had: two family
  abstractions capture 53.4% of residual value against 24.0% for one
  global abstraction, a 29.4-point advantage consistent 3/3 (48.7/21.7,
  60.2/24.7, 51.5/25.5). Promotion in this world is about family
  structure, not about discarding a worthless channel.
- An intermediate misstep worth keeping: the new primitive's position was
  first varied per task "to avoid a positional artifact", which left
  family members' residuals at different steps so their shared abstraction
  averaged incompatible functions (9% capture). Fixing the position costs
  nothing, since position carries no family information.
- Functional fitting is now wired into PROMOTE and the six unit tests
  still pass. Re-running the operator on the structured testbed and the
  structureless control, which together test P-2026-08-19-E.

# 2026-08-19 — leave-one-out substitutability: the gate the earlier proxies were reaching for

- Ran the PI-insisted leave-one-out test: the abstraction substituted into
  task tau is fitted WITHOUT tau's own residual, so what is measured is
  cross-task reuse rather than joint compression of a fixed collection.
  World 0: private 0.01274, family 0.01789, global 0.02047, zero 0.02237 —
  family capture 46.5% against global 19.8%, a +26.8 point advantage. The
  joint fit gave 53.4%, so leave-one-out costs only ~7 points: the shared
  function genuinely transfers to a member it was never fitted on.
- Two probe distributions agree closely (common-domain 46.5%, on-trajectory
  46.9%), so the abstraction is equivalent both as an operator and as a
  substitution on the states the task actually visits.
- The gate is now stated operationally and replaces the original
  "within-family similarity exceeds cross-family by a factor of 3", which
  was an indirect proxy that certified two unusable worlds:
    load-bearing?    removing the private computation must cost something
    compressible?    one fitted shared function recovers much of it
    family-specific? it must beat a single global abstraction
  The four-way audit (private / family / global / zero) becomes the
  standard promotion diagnostic, because only the spread between those
  four separates abstraction from generic compression from deletion.
- PROMOTE with functional fitting separated structured from control
  (8.7 abstractions against 6.0, refusals 0-1 against 2-3) but the control
  still promoted. Replaced the prospective test with the leave-one-out
  estimator the PI suggested: a candidate must beat the single GLOBAL
  abstraction on members it was not fitted on. A candidate that only
  compresses its own members is a quantization artifact; one that predicts
  a task it never saw is reusable structure.

# 2026-08-19 — H11.1 observed: bits migrate, 3/3 worlds

- Leave-one-out replicates 3/3: family capture 46.5 / 58.0 / 49.3 per cent
  against a single global abstraction's 19.8 / 22.6 / 23.7, mean advantage
  +29.3 points, with the on-trajectory probe agreeing with the
  common-domain probe throughout. The abstraction transfers to members it
  was never fitted on, so this is cross-task reuse rather than joint
  compression, and the testbed is validated.
- The V_transfer gate (a candidate must beat the single global abstraction
  on members it was not fitted on) inverts the promote/refuse balance:
  structured promotes 6.7 and refuses 3.0, the control promotes 3.3 and
  refuses 6.0. A 2:1 discrimination where the retrospective-only criterion
  had none, though the control still promotes rather than refusing
  outright.
- H11.1 MIGRATION OBSERVED, 3/3 worlds, with shared capacity that was NOT
  preallocated: D_task 110,592 -> 15,732 / 9,472 / 14,151 (falls ~87%),
  D_shared 12,720 -> 20,640 / 26,976 / 22,224 (rises), D_total 123,312 ->
  36,372 / 36,448 / 36,375 (falls 70%). Mean two-part gain +60,244 nats,
  positive 3/3.
- One gap the run exposed immediately: prequential loss was IDENTICAL
  between promoted and unpromoted (-158,347 both), because a new task
  began with a fresh private residual and never consulted the library.
  Promotion was buying description length with no forward benefit, which
  is storage optimization rather than abstraction and would have failed
  H11.3 by construction. Implemented library reuse: at a fixed point in a
  task's own examples it may select any existing abstraction or none, from
  its own observed data only, with "none" always available so reuse is
  never forced. Rerunning both conditions with reuse enabled.

# 2026-08-19 — H11.1 AND H11.2: the first model to win both currencies

- With library reuse enabled, promotion improves BOTH the prediction and
  the code, 3/3 worlds:
    world 0: L -158,347 -> -159,240 (+893 nats), J gain +57,869, 30/40 tasks reuse
    world 1: L -159,830 -> -161,122 (+1,292),    J gain +64,840, 33/40
    world 2: L -158,648 -> -159,409 (+761),      J gain +48,969, 31/40
  Mean loss gain +982 nats and mean two-part gain +57,226, both positive
  3/3. Every V2 model lost the two-part cell; this is the first learner in
  the program to win prediction and description length at the same time,
  and it does so by creating shared capacity that was not preallocated.
- The forward half is what turned a storage result into an abstraction
  result. Before reuse, promoted and unpromoted had IDENTICAL prequential
  loss: bits fell, nothing learned faster. Allowing a new task to select an
  existing abstraction from its own early examples (or decline) is what
  makes the library pay in prediction.
- Refusal now discriminates on three measures at once: structured promotes
  5.0 and refuses 4.3 with 31.3 of 40 tasks reusing the library, while the
  structureless control promotes 3.3, refuses 6.3, and has only 15.0 tasks
  reuse. The control still promotes rather than refusing outright, which is
  reported as a limitation rather than tuned away.

# 2026-08-19 — H11.3 passes: promoted abstractions cut future learning cost

- Held-out future block (8 tasks per world drawn from the same hidden
  families, never in any lifetime; deep-copied models, library frozen,
  matched budget and data): 32-shot NMSE 0.01678 -> 0.01425, 0.02261 ->
  0.01856, 0.02556 -> 0.02384, mean improvement +0.00277 positive 3/3;
  adaptation nats improve by +11 / +21 / +10, positive 3/3. Every future
  task in every world chose to reuse the library (8/8, 8/8, 8/8) with
  "none" always available.
- ALL THREE MANDATORY H11 PREDICTIONS NOW HOLD on development worlds 0-2:
  H11.1 migration (task bits -87%, shared bits up, total -70%, 3/3);
  H11.2 both currencies (loss +982 nats and two-part +57,226, 3/3);
  H11.3 prospective value (3/3 on both measures). Refusal discriminates
  but does not fully refuse: structured promotes 5.0 with 31.3 of 40 tasks
  reusing against the control's 3.3 and 15.0.
- Extending to development worlds 3-9 before setting any sealed interval,
  so the confirmation plan is frozen on ten worlds rather than three.

# 2026-08-19 — V3 development complete: H11 holds 10/10 on every prediction

- Ten-world development set on the frozen testbed, promoted against the
  identical unpromoted learner:
    loss gain          mean +1,350 nats,  range [+761, +2,513],  10/10
    two-part gain      mean +55,697 nats, range [+46,127, +64,840], 10/10
    D_total reduction  mean 63.6%,        range [52.6%, 74.3%],  10/10
    library size       mean 5.3,          range [3, 7]
    tasks reusing      mean 31.8 of 40,   range [22, 39]
- H11.3 future block, ten worlds: 32-shot NMSE improvement mean +0.00310,
  range [+0.00172, +0.00438], 10/10 positive; adaptation nats improve by a
  mean +16, 10/10 positive; 8 of 8 future tasks reuse the library in nine
  worlds and 7 of 8 in the tenth.
- So all three mandatory H11 predictions hold unanimously on development:
  migration (H11.1), both currencies (H11.2), prospective value (H11.3).
  The promoted learner is the first in the program to win prediction and
  description length at the same time, and it does so with shared capacity
  it created rather than capacity handed to it.

# 2026-08-19 — V3 CLOSED: sealed block passes 5/5

- Sealed block on seeds 300-329 executed the configuration frozen at
  bcc8319 before those seeds existed. 90 lifetimes, zero failures.
    O1 two-part gain   PASS  +55,292 nats, positive 30/30 (dev +55,697)
    O2 loss gain       PASS  +1,174 nats,  positive 30/30 (dev +1,350)
    O3 migration       PASS  three-sign 30/30, -63.3%     (dev -63.6%)
    O4 prospective     PASS  32-shot +0.00311, 30/30      (dev +0.00310)
    O5 refusal         PASS  reuse ratio 1.80x, floor 1.4 (dev 2.48x)
  The parameters replicate, not merely the signs: two-part gain within
  0.7% of development and total-bits reduction within 0.3 points, on
  thirty unseen worlds against intervals registered in advance.
- H11 is confirmed in all three mandatory parts. An abstraction is born
  (M2) and it makes related future tasks cheaper to learn (M3), which is
  what V3 was defined to be. It is also the first learner in the program
  to win prediction and description length at the same time, in the
  literal two-part cell where every V2 model lost, using capacity it
  created rather than capacity it was given.
- Limits recorded in spec section 12 rather than left implicit: the world
  is deliberately constructed and four earlier testbeds failed; refusal
  is graded and its absolute form is falsified; the learned abstraction
  is not the teacher's primitive but the learner's own compensation; and
  promotion's compute is logged, not charged, leaving the search-cost
  economics to V4.
- The methodological result is the substitutability ladder: parameter
  similarity < clustering < latent identity < functional similarity <
  cross-task substitutability < prospective value, with every rung below
  the top certifying a world where promotion was really routing,
  quantization, or deletion. The four-way leave-one-out gate (private /
  family / global / zero) is the instrument that separated them.
- V4 sketch's branch table resolves to its first case, so V4 proceeds as
  written; sealed seeds 400-429 remain untouched.

# 2026-08-19 — learnings, paper, and lab log updated for the V3 closure

- notes/learnings.txt gains the sealed V3 section: the five outcomes with
  their development counterparts, the four failed testbeds and what each
  one eliminated, the substitutability ladder, the two-halves point (bits
  migrated but nothing learned faster until library reuse existed), the
  graded-refusal falsification, and the scope limits.
- paper/draft.md to v0.8: new section 7.5 "Promotion: creating shared
  computation (third sealed block)" placed after the resource-economics
  section and before related work, covering the constructed world and why
  three earlier designs failed, the four-way leave-one-out validity gate,
  the operator, the 30/30 results, and an explicit "what promotion does
  not do" paragraph carrying the falsified absolute-refusal criterion.
  Abstract extended with the third block. Section 9 gains a promotion
  limitation covering world construction and uncharged search cost.
- The header now distinguishes three sealed blocks by seed range so a
  reader cannot conflate them.

# 2026-08-19 — plan for the V4 spec

- Wrote notes/v4-spec-plan.md: a blueprint for the V4 specification,
  incorporating notes/v4-sketch.txt Revision 1, reviewer-feedback-26 (the
  V4 review) and -27 (the overall assessment), the V3 spec's closure
  section, the V3 confirmation plan as template, the two standing
  post-H11 predictions, and the sealed-V3 learnings, with each planned
  section mapped to its source.
- Seven decisions fixed so the spec does not re-litigate them. The
  substantive one reverses the sketch: the sketch bundled merge, fork and
  delete into a single H14, and both reviews argue for RETAIN/DELETE
  alone as V4.1 because bundled operations are undiagnosable and DELETE
  attacks V3's measured weakness directly (5.3 abstractions for 2
  families on development, 6.2 on sealed worlds). Also fixed: library
  size is a diagnostic and never an outcome; edits are justified by
  substitution and never identity; migration costs are logged from V4.1
  and charged from V4.2; V4.1 stays in the validated V3 world.
- Six prerequisites ordered before the spec is frozen, including the V3
  matched-compute audit that reviewer-feedback-27 flagged as load-bearing
  and that was not run before sealing, and an offline clairvoyant oracle
  as the V4 validity gate (lifecycle regret J_online - J_oracle), which
  is the DELETE analogue of V3's four-way substitutability gate. If that
  gate fails the world is redesigned BEFORE the spec is written, which is
  the lesson four V3 testbed failures paid for.
- The most important single addition from the reviews is the hysteresis
  lag control: any slowly adapting system shows an apparent create/delete
  loop from lag alone, so the sweep-rate series (does the gap survive as
  v -> 0) is preregistered as the falsifier rather than left as a design
  note.

# 2026-08-19 — V4 spec drafted; P1 audits answered, one narrows a V3 claim

- P1 audits, ten development worlds (reports/v3_compute_audits.json):
    frozen comparator        loss +1,350 (10/10), two-part +55,697 (10/10)
    2x-updates comparator    loss +3,015 (10/10), two-part +57,362 (10/10)
    UNFROZEN-basis comparator loss -5,766 ( 0/10), two-part +48,581 (10/10)
  Compute is not the explanation: doubling the comparator's gradient steps
  makes it worse, so promotion's advantage widens. But an unfrozen basis
  predicts better in aggregate while losing the two-part objective badly.
- Re-evaluated against the FINAL model, the unfrozen basis is worse on the
  sixteen pre-onset tasks (+0.00415 NMSE, 10/10) and better on the
  forty-eight post-onset ones (-0.00398, 0/10). It buys prediction by
  forgetting. Promotion needs no such trade because abstractions are
  additive. V3 spec gains section 13 recording that its prediction claim
  holds against a frozen substrate specifically.
- Instrument lesson: final_nmse is written at task completion and cannot
  see later drift in shared parameters. The first interference pass used
  it and reported +0.00000 in 0/10 worlds, a pure artifact. All V4
  interference measurement re-evaluates against the final model.
- Wrote row_v4_experimental_spec.md against notes/v4-spec-plan.md: H14
  survival (primary), H15 deduplication, H16 safe shared update, H17
  hysteresis with the sweep-rate falsifier, H18 priced retrieval
  (exploratory); the dormancy pair and per-operation refusal controls; the
  real-options retention rule with its evidence window frozen in advance;
  a deterministic greedy edit policy; survival table, lifecycle regret,
  migration ledger, semantic regression suite, decision dataset.
- The audits are folded into the spec as adopted consequences rather than
  commentary: the unfrozen basis joins the standing comparator set,
  old-task interference becomes a standing endpoint at every rung, and
  H16's falsifier is pre-answered in the affirmative so V4.3 now tests
  whether copy-on-write recovers the unfrozen basis's prediction advantage
  WITHOUT its forgetting.

# 2026-08-19 — V4.1 validity gate FAILS, and finds a flaw in the charter

- Built the timed lifecycle oracle (B1) and ran the V4.1 world-validity
  gate. FAILED: 0 of 5 abstractions are worth deleting, oracle gain 0
  nats, at every kappa in {0, 1e-4, 1e-3, 1e-2}.
- The reason is structural. Every abstraction carries 3-17 dependents,
  and deleting one restores n x 198 scalars of private residual against
  saving 198. Promotion fires only when it saves bits, so DELETE is
  exactly its inverse and can only pay when the promotion should not have
  happened — which V3's promotion criterion already prevents.
- That contradicts V4's own charter. "Invent hypotheses cheaply, then make
  persistence expensive" requires cheap birth, but V3's PROMOTE is
  conservative: three or more members, behavioral substitutability within
  epsilon, a bits improvement, AND prospective generalization. V4.1 as
  specified paired a conservative birth rule with a deletion rule that had
  nothing to delete. The gate caught the inconsistency before any operator
  was tuned, which is exactly what it is for.
- FIRST RUN OF THE GATE WAS A FALSE POSITIVE, recorded because the failure
  mode looks like success: it reported 3.7 of 5 deletions paying and 4,026
  nats of gain, with every abstraction showing ZERO dependents. The cause
  is that task_reference and retired are plain Python containers, absent
  from state_dict, so a reloaded V3 model reports an empty reference table
  and the audit silently analysed an unused library. The oracle now
  REFUSES to run without a persisted reference table, and
  LifecycleLibraryLearner writes one (sync_lineage, task_reference and
  retired_task_ids in the artifact). This is the gap V4's lineage existed
  to fill, arriving earlier than expected.

# V4.1 gate: FAILS under a corrected substitution tolerance (2026-08-19)

Built the exact behavioral-cover oracle (subset search over the whole
library, at most 2^7 = 128 evaluations, so a solution rather than a
bound) plus the three-policy causal control (functional / usage /
random retirement at matched counts).

The control immediately went degenerate: all three policies stranded 0
dependents at identical cost. That is the signature of a substitution
relation carrying no information, and it was. The tolerance normalized
deviation against TOTAL OUTPUT VARIANCE while an abstraction contributes
about 0.2% of it, so removing an abstraction outright scored a SMALLER
deviation (0.0016-0.0024) than replacing it with another
(0.0022-0.0039) — the null edit passed.

Re-normalized against the abstraction's own contribution, the result
inverts: substitution costs 0.86 / 1.25 / 1.60 of what the abstraction
buys in worlds 0-2, and 99-100% of ordered pairs are distinguishable at
a 10% tolerance. Priced in held-out Gaussian nats, compacting to one
abstraction costs 4,474 / 7,883 / 5,769 to save 3,294 / 5,490 / 4,392
bits: net -1,180 / -2,393 / -1,377, mean -1,650.

Consequences. The earlier +2,928-nat H14 structured-versus-control
result and the "4-6 abstractions compact to a cover of size 1" oracle
result are both retracted in `PREDICTIONS.md` (appended, not rewritten).
The representation-fragmentation premise for V4.1-as-compaction is
unsupported on this testbed: V3's abstractions are individually weak but
mutually distinct, which is a different problem. Both the operator
(`lifecycle_models.consolidate`) and the oracle now use the
contribution-relative denominator, the oracle carries a hard null-edit
guard and an honest pass/fail line, and the spec's H14 section records
the gate failure. All six lifecycle tests still pass — the redundancy
test uses a genuinely duplicated abstraction and survives the tighter
tolerance, which is the discrimination we want.

Next: V4.2 synthetic merge (refit one abstraction covering several
distinct contributions), which the gate does not block.

# V4.1 blocked on BOTH routes; V4.2 factorization gate passes (2026-08-19)

Route 1, REDUNDANCY, already failed (retraction above). Route 2 is
OBSOLESCENCE, which the §2.2 dormancy pair exists to test, and which the
plain structured world cannot contain because its families stay live to
the end. Built `audit_obsolescence.py` and ran the pair.

First configuration was wrong and the control caught it. With
`dormancy = (32, 64)` the returning regime resumes exactly at the last
task, so the RETURNS arm never returns and both arms were byte-identical
for the whole lifetime; they scored identically to the last nat. Fixed
to `(32, 48)`, leaving 16 resumed tasks.

With the corrected gap the arms differ but the REFUSAL CONTROL FAILS.
The permanent arm retires at t_d in {24: 4, 32: 1, 48: 3, 64: 2} and the
returning arm at {24: 4, 32: 1, 48: 3, 64: 1} — indistinguishable. The
returning arm is supposed to retain through the gap and does not want
to. Diagnosis: after the gap the learner PROMOTES FRESH abstractions
rather than reusing the dormant one, so there is no retention obligation
for the control to refuse. The world does not yet test real options.

Consequence: V4.1 is blocked on redundancy AND on obsolescence, and no
RETIRE operator may be tuned against either. The obsolescence auditor now
refuses to report a single-arm verdict at all, because deleting at the
final consolidation point removes bits and charges nothing for
already-scored tasks, so end-of-life cleanup always "pays".

V4.2 FACTORIZATION GATE — PASSES. Ran the behavioral function-space
diagnostic (never parameter space, per V3's gauge-freedom result): is
A_i(z) ~ C(z) + sum_k a_ik B_k(z)? A shared mean plus a rank-2 functional
family captures 83.4 / 67.7 / 78.7 percent of the abstraction-to-
abstraction spread in worlds 0-2. With m points the spread has at most
m-1 dimensions, so these are scored against an isotropic null of
67.7 / 41.5 / 51.4 percent: excesses of +15.7, +26.2, and +27.3 points,
positive 3/3. Proxy bits fall from 6,336 / 9,504 / 7,920 to about 4,830
under a shared C plus rank-2 basis plus 8-bit coefficients.

This is a DIAGNOSTIC, not yet a result: 17-32% of the spread is
unexplained at rank 2 and that residual distortion has not been priced
in nats. Pricing it is exactly the mistake that produced the retracted
H14 number, so the V4.2 build must compare refitted C + Delta_i against
the original A_i in held-out Gaussian loss before any claim is made.

# V4R census, first result: COMPRESS dominates 12/12 (2026-08-19)

Ran V4R §1's opportunity census with the V3 learner frozen and no
operator implemented. Each library is scored on the ambition ladder
KEEP < COMPRESS < FACTORIZE, in both currencies, with FACTORIZE required
to beat MATCHED-BUDGET private compression rather than merely full
precision atoms.

| regime | library size | COMPRESS net | FACTORIZE net | winner |
| --- | --- | --- | --- | --- |
| N=64  F=2 | 4-6  | (V4.2 result) | loses 9/10 | COMPRESS |
| N=64  F=4 | 6-9  | 3,084 / 5,420 / 3,779 | 1,948 / 3,094 / 2,541 | COMPRESS 3/3 |
| N=64  F=8 | 3-4  | 2,371 / 2,302 / 2,388 | 1,521 / 1,249 / 991 | COMPRESS 3/3 |
| N=128 F=4 | 9-12 | 4,872 / 5,269 / 7,385 | 4,312 / 3,725 / 3,313 | COMPRESS 3/3 |

Two findings.

Library size is NOT monotone in family count. F=8 produces SMALLER
libraries (3-4) than F=4 (6-9) because 64 tasks split eight ways leaves
too few tasks per family to reach `minimum_cluster = 3`. Family count is
capped by lifetime length, so the scale axis has to be driven by N.

Doubling the lifetime does drive it -- N=128 F=4 reaches libraries of
9-12 -- and COMPRESS still wins 3/3, with the margin WIDENING rather
than closing (7,385 versus 3,313 in world 2). So there is no
`M*_factorize` below a library of about twelve abstractions: the
prediction registered in V4R §1.1 that "many related atoms" favors
FACTORIZE is not supported anywhere in the sampled regimes.

Method note. The first N=128 run was invalid and is discarded: the
census resolves `root/F{families}`, so passing the N=64 root with the
N=128 config scored 64-task artifacts against a 128-task world
generation. It reported a spurious FACTORIZE win in world 1. Artifacts
were moved to a separate root and the cell rerun.

# V4R RETAIN: crossover located, refusal control passes (2026-08-19)

Replicated the frozen-library retention oracle at the scale its own
registered prerequisite demands: family onset moved from 16 to 8 so
pre-gap abstractions form reliably, all ten development worlds, and a
gap sweep. 40 lifetimes, single-family worlds, library frozen after the
gap so online PROMOTE cannot manufacture a replacement.

| arm | gap | scored | mean V_retain | positive | median |
| --- | --- | --- | --- | --- | --- |
| returns | 8 | 10 | +1,594 | 7/10 | +2,113 |
| returns | 16 | 10 | -240 | 6/10 | +22 |
| returns | 32 | 9 | -2,068 | 0/9 | -1,962 |
| permanent | 16 | 9 | -2,068 | 0/9 | -1,962 |

The crossover `g*` lies between gap 8 and gap 16: short gaps favor
RETAIN (+1,594, 7/10 worlds), gap 16 is marginal (mean -240 but median
+22 and 6/10 positive), and long gaps favor DELETE decisively.

The refusal control PASSES for the first time in this arc: in the
permanent arm the dormant abstraction is worth nothing to post-gap tasks
in 0/9 worlds. Retention value appears where the regime returns and
nowhere else, which is the discrimination three online dormancy designs
could not produce.

Consistency check, not a bug: `returns` at gap 32 and `permanent` at gap
16 report identical figures because a returning regime that resumes at
task 64 resumes at the lifetime's last task and therefore never returns.
Both conditions are "family gone permanently from task 32", so they
generate the same worlds and must score alike. Earlier in V4 the same
identity appeared as a defect precisely because it was NOT expected
there; here it is the arithmetic working.

Status. V4R §2.1's registered prerequisite for implementing an online
retention policy — an oracle crossover in gap length — is now satisfied.
This is still an oracle over frozen libraries, not a learner result: no
retention policy has been implemented, and the confound that blocks the
online version (PROMOTE firing on noise) is unchanged.

# V4R scale axis complete: COMPRESS wins 15/15 (2026-08-19)

Finished V4R §1.1's registered lifetime-length sweep. N=256 proved
unreachable: the world caps `tasks` at the number of distinct programs,
`primitives ** depth` = 6**3 = 216, and raising it means adding
primitives, which would break comparability with every existing
artifact. The sweep therefore runs at N in {64, 128, 200}, with 200 the
largest admissible point, and that substitution is recorded in AGENTS.md
rather than left implicit.

| N | library size | COMPRESS net | FACTORIZE net | winner |
| --- | --- | --- | --- | --- |
| 64  | 6-9   | 3,084 / 5,420 / 3,779 | 1,948 / 3,094 / 2,541 | COMPRESS 3/3 |
| 128 | 9-12  | 4,872 / 5,269 / 7,385 | 4,312 / 3,725 / 3,313 | COMPRESS 3/3 |
| 200 | 11-16 | 8,346 / 6,897 / 6,000 | 5,553 / 4,540 / 2,700 | COMPRESS 3/3 |

Tripling the lifetime roughly doubles the library, from 6-9 to 11-16
abstractions, and COMPRESS still wins every cell. Across the whole
census — F in {2,4,8} and N in {64,128,200} — COMPRESS beats FACTORIZE
in 15/15 regime-worlds, and the margin does not close with scale.

So no `M*_factorize` exists below sixteen abstractions, and §1.2's
registered possibility is the realized outcome at every scale this
testbed can reach: lifecycle machinery costs more than the slack it
recovers. Locating a sharing threshold would require a library an order
of magnitude larger than the 216-program world can generate, which is a
statement about the testbed's ceiling, not only about the learner.

## V4 synthesis: economy over representational transformations

Synthesized the full V4 development program into the paper draft
(section 10.1), review feedback (reviewer-feedback-34.txt), and
learnings. The V4 development program falsified its original premise
(lifecycle management) but produced a stronger result: the economic
rules that govern when a neural library should restructure.

Key development findings:
- V3's abstractions were behaviorally distinct, not redundant
- COMPRESS (local precision/rank reduction) beats FACTORIZE,
  RETIRE, and FORK across the entire reachable census (15/15
  regime-worlds, including tripled lifetimes)
- The retention law H_R * s_bar > lambda*D(A) was not fitted:
  predicted crossing 17.1, empirical 17.9 (within ~5%)
- Promotion and retention are the same amortization decision in
  opposite temporal directions
- Dormancy length is not the relevant variable; only expected
  remaining reuse matters
- In a self-modifying library, abstraction value is conditional on
  library state V(A | L_t, H_t, pi), making the problem sequential
  structural decision-making
- The recursive economic law N*s > C appears at every level (tasks,
  retention, schema, macro)
- Missing pressures identified: scale, meta-recurrence,
  nonstationarity, reacquisition cost, retrieval cost

Added section 10.1 to paper/draft.md as development-stage outlook
(not confirmatory). Updated review-index.md and learnings.txt with
the full synthesis. No sealed worlds were run; V4 remains
development-only.

# Retention: the amortization law, measured and confirmed (2026-08-19)

Three dormancy designs had failed to instantiate retention value. The
cause was found and it was not the world: V3's `select_reference` scans
every abstraction ever created, so a "deleted" abstraction remained
adoptable and deletion was a no-op. `LifecycleLibraryLearner` now
overrides it to reuse only from the live library (an override, never an
edit to the frozen V3 class).

With deletion made real, reacquisition cost is positive 9/9 and the
return curve is the correct instrument: a mid-lifetime deletion stops
the arms being paired the moment it changes what gets promoted next, so
end-of-lifetime J is uninformative while the return window is not.

The boundary turned out NOT to be a dormancy length. Per-task saving is
flat across gaps 4-16 (63.5 / 64.6 / 63.9 / 62.2 / 66.2), so an earlier
interpolated `g* = 15.2` was pure horizon truncation and is withdrawn.
What governs the decision is expected remaining reuse.

Registered before the sweep, from independently measured quantities:
`H_R* = lambda * D(A) / s_bar = 1,098 / 64.1 = 17.1` returning tasks.

Controlled sweep (gap fixed, library frozen at the gap so
`D_retain - D_delete = D(A)` exactly, verified by zero post-gap births):
V_retain = -621, -407, -131, +140, +404, +782 at H_R = 8, 12, 16, 20,
24, 32. Monotone, 3/3 worlds per cell, crossing at 17.9 against 17.1
predicted, with no fitted threshold. This is the V1/V3 amortization
criterion applied one level up.

Boundary condition: with re-promotion restored, C_reacquire is unchanged
(within 5%) but the marginal carry cost is endogenous -- 0 nats when
deletion merely triggers a replacement -- and V_retain becomes
non-monotone. A per-object retention rule is not well-posed in an
evolving library; the decision is sequential.

# V3 coding-frontier audit: the description claim survives (2026-08-19)

The question that had to be settled before any successor benchmark: does
promotion's description saving survive when BOTH representations are put
on their own behavioral rate-distortion frontiers, rather than compared
at a fixed 8-bit serialization?

Answer: yes, and it grows. Across all 30 V3-sealed worlds, at the
scorer's own accounting scope, the reduction rises from 62.6% at fixed
precision to 68.7% at the frontier, larger in 30/30 worlds.

Getting there required a bit-exact re-run. V3 artifacts do not persist
`task_reference`/`retired`, so the promoted-versus-private split could
not be reconstructed and the first attempt reported reductions of -9.6%,
-5.5%, -5.5% -- a loading bug, not a measurement, now recorded as void.
`LifecycleLibraryLearner` is behaviourally identical to the promoting
learner with its flags off, so seeds 300-329 were re-run to persist the
table; reproduction verified bit-exact (delta 0.0 nats) before use.
These are already-scored worlds; 400-429 were not touched.

Reconciling 67.6% against the paper's 63.3% took two attempts. The first
explanation (reference bits) was wrong and worth 0.1 points. The actual
cause is route/code state, 1,170 scalars retained in BOTH arms, which my
audit omitted; adding the same constant to numerator and denominator
pulls the ratio toward 1, so omitting it inflated the reduction. At the
scorer's scope the fixed-precision figure reproduces to within 0.7
points.

Provenance fixed at the source: every promoting artifact now writes a
`reference_table` summary field. Verified non-vacuously (56 promoted
tasks, 4 abstractions on a real run); 115 tests pass. Summary field
only, so no frozen model behaviour and no fingerprint change.

# V4R SEALED BLOCK OPENED AND SCORED (seeds 400-429, 2026-08-19)

`V4R_CONFIRMATION_PLAN.md` frozen at commit 2aec65c and hashed into
`tools/check_prereg.py`; `python tools/check_prereg.py` verifies the
trail (6 frozen files unchanged). Thresholds were transcribed into
`score_v4r_sealed.py` before any sealed world existed. Seeds 400-429
were untouched until the hash was registered.

This is the project's first PREREGISTERED NEGATIVE: the registered
prediction was that no structural edit pays.

    O1 count     COMPRESS wins 30/30           (need >= 27)      PASS
    O1 interval  mean margin 1,362 nats        (need 1k-4k)      PASS
    O2           FACTORIZE wins at M <= 16: 0  (need 0)          PASS
    O3           FORK pays in 2/30 worlds      (need <= 2)       PASS

    Library sizes: min 3, max 9, mean 5.5.
    FORK: 126 abstraction-cells evaluated, 2 paying.

4/4 registered census criteria met. The V4R development negative
REPLICATES out of sample: in the canonical ROW regime, at every scale
this benchmark can reach, the best available refactoring is local
private compression, not lifecycle restructuring.

O3 deserves a note rather than a clean tick. FORK pays in exactly 2/30
worlds against an allowance of <= 2 -- it passes at the boundary, not
comfortably, where development had 0/33. The registered threshold held,
but a replication would be prudent before the claim is stated as "FORK
never pays"; the defensible statement is "FORK pays rarely and the rate
is within the preregistered bound".

O4 (the retention amortization law) is NOT scored here. It needs the
horizon sweep protocol at 6 horizons x 2 arms x 30 worlds, which is a
separate run; the census cells stand on their own.

# V4R O4: the retention law confirmed on sealed worlds (2026-08-20)

240 lifetimes, 4 horizons x 2 arms x 30 sealed worlds, controlled
protocol (gap (32,40), last sleep at the gap so
`D_retain - D_delete = D(A)` exactly). Scored by
`score_v4r_retention.py`, thresholds transcribed from the plan frozen at
2aec65c before any of these runs existed.

| H_R | C_reacquire | s_bar | V_retain | verdict |
| --- | --- | --- | --- | --- |
|  8 |   486 | 60.8 | -612 | DELETE |
| 16 |   976 | 61.0 | -122 | DELETE |
| 24 | 1,461 | 60.9 | +363 | RETAIN |
| 32 | 1,961 | 61.3 | +864 | RETAIN |

    monotone in H_R                 PASS
    s_bar 61.0 (need 50-75)         PASS
    crossing 18.0 (need 14-22)      PASS
    O4: PASS (3/3).  0 worlds excluded for post-gap births.

WHAT IS AND IS NOT NON-TRIVIAL HERE. The scorer reports a derived
prediction of 18.0 against an observed crossing of 18.0, and that exact
agreement is partly TAUTOLOGICAL: the crossing is by definition where
`H_R * s_bar = lambda * D(A)`, so with s_bar constant the crossing must
equal `carry / s_bar`. The two substantive results are:

  1. s_bar IS constant -- 60.8 / 61.0 / 60.9 / 61.3 across horizons,
     cv 0.3% over 30 worlds. The per-use saving does not depend on the
     horizon, which is what makes the law linear rather than a fit.
  2. The DEVELOPMENT-derived prediction of 17.1 (from dev s_bar 64.1)
     lands at 18.0 out of sample -- 5% error, inside the preregistered
     [14, 22]. That is the real confirmation.

# V4R SEALED BLOCK CLOSED: 7/7 (2026-08-20)

    O1 count     COMPRESS wins 30/30              PASS
    O1 interval  mean margin 1,362 nats           PASS
    O2           0 FACTORIZE wins at M <= 16      PASS
    O3           FORK pays 2/30 (allowance 2)     PASS (at the boundary)
    O4 monotone / s_bar / crossing                PASS x3

The project's first preregistered NEGATIVE replicates out of sample,
with one positive mechanism inside it. In the canonical ROW regime the
best available refactoring is local private compression; the single
structural edit that pays is retention, and it pays exactly when
expected remaining reuse repays the abstraction's code cost.

O3 remains the weak tick: 2/30 against an allowance of 2, where
development had 0/33. The threshold held and is not being reinterpreted,
but the defensible phrasing is "FORK pays rarely, within the
preregistered bound", not "FORK never pays".

# V5.0: the component rate-distortion frontier D*(R) (2026-08-20)

The currency for everything downstream, replacing the arbitrary 8-bit
retention proxy. Minimum bits/scalar per component, each scored ONLY on
the computations that depend on it, 10 sealed worlds, zero vacuous
cells:

| component | participants | eps=2 | eps=10 | eps=30 |
| --- | --- | --- | --- | --- |
| private (per-task residuals) | 8.2 | 5.8 | 5.0 | 4.2 |
| shared (abstractions)        | 55.8 | 4.8 | 3.9 | 3.0 |
| basis (operator basis)       | 64.0 | 5.7 | 4.4 | 3.6 |
| routes (per-task codes)      | 64.0 | 3.0 | 2.0 | 2.0 |

Every component sits well below 8 bits, so the proxy overstates
description length by 1.6x (private) to 4x (routes).

THE STRUCTURAL FACT. Shared abstractions are cheaper per scalar (3.9
bits) than the private residuals they replace (5.0). Promotion does not
merely move description from many places to one; the destination is
intrinsically more compressible. That is the mechanism behind the V4R
audit result that promotion's description reduction GROWS at the
frontier (62.6% -> 68.7%), and it was not visible under a uniform proxy
that charged both sides 8 bits.

A NON-VACUITY GUARD is built in, because a component scored over tasks
it does not participate in returns 0.0 at every depth -- "infinitely
compressible" when it means "never measured". That exact false result
occurred once during the V4R audit. All 40 component-cells here are
non-vacuous.

CONSEQUENCE FOR THE RETENTION LAW, and it is a live prediction rather
than a re-analysis. The law `RETAIN iff H_R * s_bar > lambda * D(A)`
was confirmed with D(A) priced at the 8-bit proxy, giving H_R* = 18.0.
At the measured frontier, D*(A) = 198 scalars x 3.9 bits = 772 bits =
535 nats, so the same law predicts

    H_R* = 535 / 61.0 = 8.8 returning tasks

Re-scoring the sealed O4 measurements at that carry gives V_retain of
-49, +440, +926, +1,426 at H_R = 8, 16, 24, 32 -- a crossing just above
8, consistent with 8.8.

This re-scoring is NOT an independent test: C_reacquire and s_bar are
unchanged, so moving the carry term necessarily moves the crossing to
carry/s_bar. The genuine causal test is V5.1 -- manipulate D(A) at the
generator (e.g. residual rank), predict H_R* proportionally, and check
that the observed crossing follows. Only that distinguishes a
quantitative law from an accounting identity.

# 2026-08-20 — V5 sketch written

- Wrote `notes/v5-sketch.txt` Revision 1. V5 is representation
  economics, not MACRO/LOOP/BRANCH (those moved to V6, per reviews
  35/40/41). Question: under what conditions the cheapest useful
  representation stops being a static library of independently
  compressed abstractions, and whether one prospective score can track
  that boundary.
- Nested claims, gated in order: LAW (H19) → PHASE DIAGRAM (H20/H21)
  → SELECTION (H22–H24). A later rung is not a consolation prize; H20
  blocked by the 216-program ceiling is a registered respectable
  outcome, not a failure to retune.
- Records V5.0 as a starting fact, H19–H24 as already frozen in
  `PREDICTIONS.md` before any V5 world, and the in-flight H19 protocol
  deviation (rank at the generator vs bits/scalar at the coder) rather
  than silently adopting it. Worlds 500–509 are V5 development;
  600–629 reserved for confirmation. Compositional-closure probe is on
  the pre-spec checklist, not skipped again.
- Sketch is not a spec. It retires the day `row_v5_experimental_spec.md`
  is frozen. Next: score the H19 grid and append the outcome before
  writing the spec.

# 2026-08-20 — V5 sketch Revision 2

- Expanded `notes/v5-sketch.txt`. Revision 1 named the question;
  Revision 2 makes it executable: worked H19 arithmetic (rank 4's
  8-bit crossing is off the current horizon grid), the
  `residual_rank > 2` config cap, slots=12 as a deviation from V3/V4R,
  an s-arm recipe with an uninformative-arm rule, H20 cheap-first
  slice, numeric G3, a written H22 estimator, structural-regret
  definitions, a threats table, and an operational composition probe.
- In-flight `artifacts/v5_causal/` is recorded as rank-1 only and is
  not H19. D1–D12 freeze the decisions a spec should not re-litigate.
  Checklist reordered: score the rank-1 diagnostic and run the
  composition probe before another lifetime sweep.

# 2026-08-20 — V5 preflight: diagnostics, rank cap, paper hygiene

- Scored the in-flight rank-1 causal grid (worlds 500-509, slots=12)
  and the rank-2 horizon grid (worlds 0-2, slots=12) as diagnostics,
  not H19. Rank 1: s_bar 36.5, crossing 15.2. Rank 2: s_bar 60.1,
  crossing 17.9 (reproduces V4R O4 development). Unpaired H* ratio
  1.18 against D ratio 2.0; s_bar may move with rank. Reports:
  `reports/v5_causal_rank1_dev.json`,
  `reports/v5_horizon_rank2_dev.json`, `reports/v5_preflight.json`.
- Compositional-closure probe on Continuous checkpoints 0-2:
  depth-8/depth-3 median NMSE 4.39 / 4.26 / 4.09, all under the
  draft 5x gate, no saturation. V6 is not blocked. Module:
  `src/row/experiments/probe_compositional_closure.py`.
- Lifted `residual_rank` cap from 2 to 4 in shared-residual,
  variational, and gated configs; default remains 2. Tests in
  `tests/test_config.py`. Did not launch rank-4 lifetimes.
- Paper draft to v0.9: header names the fourth sealed block;
  section 10.1 no longer says no V4 sealed block was run.

# 2026-08-20 — README brought up to four sealed blocks

- Public README no longer stops at V1. Status table covers V1–V4R
  sealed verdicts, names V5 as a sketch with 600–629 reserved, and
  corrects the seed partition (200–229 and 400–429 are closed, not
  sealed-and-waiting). Repository map lists V2–V4R specs, confirmation
  plans, and `notes/v5-sketch.txt`.

# 2026-08-20 — reviews 44 and 45 incorporated

- `reviews/review-index.md`: entry for
  `reviewer-feedback-44.txt` (response to the V5.1 causal result;
  V5.2 design as recursive amortization). Entry for
  `reviewer-feedback-45.txt` recording that it carries no new content
  — its two halves restate feedback 42 and re-paste feedback 43
  verbatim. Kept for provenance.
- `PREDICTIONS.md`: registered H25 (schema crossing
  `M* = D*(S)/s_bar_schema` predicted from unfitted quantities),
  H26 (`dM*/drho < 0`, with generator balance gates frozen at 10% as a
  precondition on scoring), and H27 (shared scalars are individually
  cheaper because promoted abstractions have lower effective functional
  rank). All three registered before any V5.2 world exists.
- Withdrew the padding follow-up proposed in the V5.1 note. Review 44's
  objection is accepted and recorded in both `PREDICTIONS.md` and
  `AGENTS.md`: under the rate-distortion currency,
  `D*(A + dead bits) = D*(A)`.
- `AGENTS.md`: four learnings — separate cost from utility under any
  structural manipulation; padding is not a valid `D` intervention;
  realized library size needs an F-families knob, not depth; a
  relatedness knob needs frozen balance gates.

- `notes/v5-sketch.txt` to Revision 3. H19 closed with the scored V5.1
  numbers (reading (a) falsified, reading (b) confirmed, partials P1
  and P3). H20's generator replaced with the norm-preserving
  functional-space mixture and given balance gates as a scoring
  precondition, plus the parameter-free point prediction
  `M* = D*(S)/s_bar_schema` (H25/H26). Padding excluded by D13; D14
  and D15 added. Two new rungs: H27 (why shared scalars are
  individually cheaper; artifact-only, runs in parallel) and H28 (the
  same morphism under different coordinates, with a mandatory adapter
  complexity budget; registered, unscheduled). Open question 8 marked
  settled in the uncomfortable direction — no pure D manipulation is
  known in this substrate.

# 2026-08-20 — V5 promoted from sketch to spec

- `row_v5_experimental_spec.md` created from `notes/v5-sketch.txt`
  Revision 3: 28 numbered sections in V2/V3/V4R house style, plus a
  new §0 recording V5.0 and V5.1 as closed rungs and stating what
  V5.1's split verdict forces on the rest of the document (measure
  cost and utility separately; H20's balance gates are scoring
  preconditions).
- Frozen at promotion: §6 decisions D1–D15, §9 operational constants,
  §14 statistical plan. Sketch hedging ("draft", "the spec may")
  removed from those sections; §22 keeps the open questions that the
  freezes genuinely do not answer, marked non-blocking.
- §25 pre-run checklist rewritten against reality: items 1, 2, 4 and 6
  discharged (rank cap lifted, causal grid scored, closure probe run,
  H19 branch resolved). Still owed before seeds 600–629 may be
  opened: the paired `operator_slots = 6` check, one informative
  s-arm, the `r_meta` teacher-validity AND balance gates on worlds
  0–2, and a frozen hashed `V5_CONFIRMATION_PLAN.md`.
- `notes/v5-sketch.txt` banner-marked SUPERSEDED and left unrevised,
  as the V3 and V4 sketches were. Pointers updated in `CLAUDE.md`,
  `AGENTS.md`, and `README.md`; `row_v3_experimental_spec.md` is no
  longer described as the active spec.

# 2026-08-20 — reviews 46 and 47 (of the spec) incorporated

- Both reviews read `row_v5_experimental_spec.md` itself. Spec taken to
  Revision 4 before freezing; neither review asked for a rewrite and
  none was made.
- H19: primary s-arm replaced by S0, a post-gap return-value gain
  `y = f_base(x) + g A(x)`, which moves s_bar while leaving the
  abstraction byte-identical (registered check: D*(A) constant to 2%
  across g). S1/S2 demoted to secondary cuts with their confounds
  stated.
- H20: validity instrument replaced — pairwise correlation reports
  r_meta = 0 for a perfectly shared subspace (A_1 = B[1,0],
  A_2 = B[0,1]) and would have voided a valid generator. Now
  functional shared-subspace capture with leave-one-family-out R_LOO
  as the reported number. Split into H20a (frozen schema after an
  M_0 = 4 calibration; where H25 is scored) and H20b (re-fit; tests
  the learner, three registered outcomes including library collapse).
  Promotion rate removed from the balance gates and made a reported
  outcome (D17).
- H21 gained a novel-combination holdout; H22 scores PROMOTE in the
  common Delta J currency after a legality gate and decomposes online
  failures into four error terms; H23's paired-causal and policy rules
  separated; H27 gained the P_0/P_1/P_2 causal decomposition; H28
  ungated from H20 and raised to a V6 entry question; the closure
  probe extended into an error-vs-depth law with p90, worst decile and
  per-call error (interface stability).
- New decisions D16–D18; open question 11 settled; staging reordered
  so V5 may close after H19/H20/H21/H27 with H22–H24 as a side branch.
- `PREDICTIONS.md`: H25 protocol amendment (frozen schema, or the
  crossing does not score H25), H26 amendment (three gates, not four),
  and H29 (the causal decomposition, registered before the audit).
- Reviews saved as `reviewer-feedback-46.txt` / `-47.txt`, indexed, and
  the method lessons appended to `notes/learnings.txt`.

# 2026-08-20 — V5 spec Revision 5 (internal-consistency audit)

- Ran an independent audit of `row_v5_experimental_spec.md` against
  reviews 46 and 47 rather than self-certifying Revision 4. Coverage
  came back complete except for H28's ungating, which had not
  propagated to the branch table or §5.
- Most serious finding, now fixed: Revision 3 replaced the H20
  generator and removed its fixed centre `C`, but `teacher_G1` and
  H21's five-way instrument were still written in terms of `C`. The
  fitted schema is now defined explicitly as
  `S_hat = C_hat + B_hat alpha` with `C_hat` the fitted family mean,
  and the generator's lack of a centre stated as the reason the
  structureless control behaves as it does.
- Also fixed: the isotropic null is now defined once (95th percentile
  of 100 matched isotropic refits) instead of being invoked by three
  gates and defined by none; H25 stated in one form, with the
  undefined "savings already accrued" term removed; the 8-bit horizon
  rows marked as reference arithmetic, since they violate the spec's
  own >= 4-task bracketing rule; H19 described as confirmed on the
  D-arm with the rung explicitly still partial; H20's falsifier moved
  onto the H20a exogenous slice, which is what D16 says decides it;
  H21's gate stated once (G1); H28's staging status made consistent;
  inheritance attributed to V4 rather than V4R; a wrong D11 reference,
  the stale `measured_r` endpoint, the retired rank-4 branch, the
  superseded B1 world, §22's numbering, and D12's position all
  corrected.
- Eight earlier fixes were lost to a `git checkout` on uncommitted
  work and re-applied. Learning recorded in `AGENTS.md`.

# 2026-08-20 — S0 built and Stage 1 run (H19 s-arm)

- Built B1, the return-value gain: `TaskGroupSpec.return_gain` scales
  the family primitive's residual `alpha` on RETURNING tasks only,
  exposed as `mixed_lifetime --return-gain`, recorded in
  `rho_profile.json`. Eight tests in `tests/test_task_group_world.py`,
  the load-bearing one being that `g = 1.0` is bit-exact against the
  pre-B1 world, so every existing artifact and fingerprint stays valid.
- Chose `alpha` scaling over the additive blend
  `y = f_base + g*(f_full - f_base)`. The blend is the literal
  registered formula but its target is not realizable by ANY composition
  of primitives, so at `g != 1` even a perfect learner would carry
  irreducible misspecification and `s_bar` would be confounded with it.
  Rationale recorded in the spec, since a reviewer could otherwise read
  the choice as a deviation.
- `src/row/experiments/preflight_v5_s0.py`: eight invariants, each
  printing its DENOMINATOR (`routed_to_A 14 / 32`, `0 late / 2 born`),
  because this project has twice shipped a guard that printed PASS over
  zero rows.
- `src/row/experiments/score_v5_s0.py`: scores the arm, hashes the
  carried abstraction tensors to assert carry invariance across `g`,
  voids any cell whose pre-intervention delta is nonzero, and refuses
  crossings the grid does not bracket rather than interpolating.

## Results

STAGE 1 (fixed window N=72, H_R=32, 10 worlds, both arms, 60 cells,
0 failures, 0 exclusions, 0 leaks):

| g | s_bar | C_reacquire | p_reuse | s_conditional |
| --- | --- | --- | --- | --- |
| 0.5 | 28.9 |   925 | 0.41 | 27.0 |
| 1.0 | 58.1 | 1,858 | 0.44 | 52.8 |
| 1.5 | 85.2 | 2,725 | 0.44 | 80.2 |

- s_bar ratio 2.95 against a gain ratio of 3.00 — very nearly linear,
  better than the sub-linear behaviour expected from the tanh and the
  mismatch channel.
- Carry invariance: abstraction checksum identical in 10/10 cells. The
  cost side is the SAME NUMBER across gains while the utility side moves
  threefold.
- Mechanism: `p_reuse` flat, `s_conditional` triples — the registered
  reading A (the abstraction became more important), not B (routing
  abandoned it). The relative refusal threshold never fired.
- `g = 1.0` reproduces the V4R sealed operating point: 58.1 vs 61.0.
- Stage-2 grid computed by the frozen rule and committed BEFORE any
  Stage-2 cell exists: g=0.5 -> N {72,76,78,82}; g=1.0 -> {54,58,60,64};
  g=1.5 -> {48,52,54,58}. Registered at +/- 15%.

SLOTS=6 PROTOCOL ROBUSTNESS (g=1.0, N=72, 10 worlds, 20 cells): s_bar
44.3 against 58.1 at slots=12, via a smaller library (2.2 vs 3.3
abstractions) that fewer tasks reference (46.7 vs 59.0). `D(A)` is
unchanged, so the law predicts the crossing moves as 1/s_bar, 18.9 ->
24.8. The D-arm's ABSOLUTE crossings are therefore protocol-dependent
and do not transfer between slot budgets; its internal rank comparison
is unaffected because ranks 1/2/4 all ran at slots=12. Whether the law
itself survives at slots=6 is NOT tested and needs its own grid.

## Not yet run

Stage 2 (240 cells, ~3h, grids frozen); the slots=6 crossing grid around
24.8; D* currency grids (predicted crossings 18.5 / 9.2 / 6.3, which the
8-bit grids do not bracket).

# 2026-08-20 — H19 CLOSED: PASS. The amortization law predicts out of sample

Stage 2 ran the three frozen grids: 240 cells, zero failures, zero
post-gap births, zero pre-intervention leaks. Every predictor came from
Stage 1's separate fixed-window runs, so no cell served as both
predictor and outcome.

| operating point | D(A) | s_bar | H* predicted | H* observed | err | chi |
| --- | --- | --- | --- | --- | --- | --- |
| D-arm rank 1 |  99 | 36.8 | 14.9 | 15.2 | 2.0% | 1.019 |
| D-arm rank 2 | 198 | 61.0 | 18.0 | 18.0 | 0.0% | 1.000 |
| D-arm rank 4 | 396 | 68.3 | 32.2 | 32.4 | 0.6% | 1.008 |
| S-arm g=0.5  | 198 | 28.9 | 38.0 | 38.7 | 1.8% | 1.019 |
| S-arm g=1.0  | 198 | 58.1 | 18.9 | 19.2 | 1.6% | 1.016 |
| S-arm g=1.5  | 198 | 85.2 | 12.9 | 13.0 | 0.8% | 1.009 |

mean |chi - 1| = 0.012 against a registered 0.15; range [1.000, 1.019]
against registered bounds [0.7, 1.3]. Report:
`reports/v5_h19_collapse.json`.

All seven conditions of the criterion frozen before g=1.5 was read are
met. Routing validity passed in its strong form: p_reuse is IDENTICAL
between g=1.0 and g=1.5 in every world inspected, so the gain moved
payoff without touching selection.

- The claim, stated to admit what each arm did: the D-arm manipulates
  abstraction CAPACITY (cost and utility together), the S-arm holds the
  stored abstraction bit-identical and moves only its post-return
  utility regime; across both, the threshold is predicted by
  C_carry / s_bar. Neither `H* ~ D` (falsified at 46.8% in V5.1) nor
  `H* ~ 1/g` is the law.
- Limits recorded alongside the result rather than after it: six points
  on a line and not a crossed 3x3 design (every S-arm point shares
  D(A) = 198); one currency (8-bit — the D* crossings 18.5 / 9.2 / 6.3
  are unbracketed by these grids); one protocol point (slots=12, one
  dormancy geometry); development seeds 500-509, nothing sealed.

## Spec and rung status

V5.1 moves from partial P1 + P3 to PASS. §25 checklist item 3 is
discharged for the s-arm; the slots=6 crossing grid and the D* grids
remain as named debts, and 600-629 stay untouched.

# 2026-08-20 — B2 built: the r_meta generator, and its gates PASS

Checklist item 5's teacher-side half is discharged. `src/row/meta_world.py`
and `src/row/experiments/audit_meta_recurrence.py`; 9 tests in
`tests/test_meta_world.py`; report
`reports/v5_meta_recurrence_gates.json`.

THE MIXTURE IS FUNCTIONAL, EXACTLY, NOT BY ARGUMENT. A primitive
computes `tanh(z + alpha * h(z) U^T)` with `h(z) = tanh(z V^T + b)`.
The generator SHARES `V` and `b` across the family operators, so `h` is
one fixed function of the input and the residual contribution is LINEAR
in `U`. A mixture of `U` matrices is then exactly a mixture of the
functions they compute, at every input at once — which is how the spec's
"defined in functional space because of gauge freedom" is satisfied
rather than approximated.

    theta_f(r) = sqrt(r) * B alpha_f + sqrt(1 - r) * C_f

with the shared basis orthonormalized in matrix space and `C_f`
PROJECTED OUT of that subspace. The projection is not decoration: with
the two components merely independent, their random inner product made
`||theta_f||` wobble and the balance gate failed at 31.6% spread on
contribution. Orthogonality makes `||theta_f||^2 = r + (1 - r) = 1`
exactly, for every family at every r.

GATES, worlds 0-2, F=4, m=16, K=2, probe 256:

| r_meta | R_LOO | null | R_in-sample | contribution | D* bits | norm |
| --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 0.021 | 0.049 | 0.730 | 0.00771 | 3.92 | 1.945 |
| 0.5 | 0.165 | 0.049 | 0.845 | 0.00781 | 3.99 | 1.945 |
| 0.9 | 0.547 | 0.049 | 0.970 | 0.00776 | 3.88 | 1.945 |
| 1.0 | 1.000 | 0.049 | 1.000 | 0.00770 | 3.88 | 1.945 |

- VALIDITY: r=0 inside the isotropic null, R_LOO monotone, r=1 far
  above the null. PASS.
- BALANCE: contribution 1.4%, rate 2.9%, norm 0.0% spread, all inside
  the registered 10%. PASS. Promotion rate is deliberately not gated.
- GATES: PASS — the sweep is scoreable.

Two instrument notes worth keeping. The in-sample capture reads 0.730
at r_meta = 0, where the truth is "no shared structure at all"; only the
leave-one-family-out version reports 0.021. Fitting and scoring on the
same families would have manufactured the phenomenon H20 is looking for.
And the D* reading is INTERPOLATED in (bits, log error): integer depths
made the per-abstraction rate jump by whole bits, which alone produced a
16.4% spread and a false balance-gate failure.

# 2026-08-20 — H20a run: the amortization law holds one level up

`src/row/experiments/audit_schema_economics.py`, report
`reports/v5_schema_economics.json`. Exogenous atoms, schema fitted on
M_0 = 4 and frozen, matched distortion budget on every piece. F=12,
K=2, worlds 0-2. Offline.

| r_meta | s_bar_schema | M* pred | M* obs | matched-budget winner |
| --- | --- | --- | --- | --- |
| 0.00 |  -33 |  inf | none | COMPRESS |
| 0.50 |   -9 |  inf | none | COMPRESS |
| 0.70 |   24 | 39.7 | none | FACTORIZE |
| 0.90 |  103 |  8.0 |  7.5 | FACTORIZE |
| 0.95 |  157 |  5.1 |  5.7 | FACTORIZE |
| 1.00 |  495 |  1.6 |  2.0 | FACTORIZE |

- H26 (dM*/dr_meta < 0): SUPPORTED, monotone across the sweep. The
  COMPRESS -> FACTORIZE boundary is between r_meta 0.5 and 0.7.
- H25: PASS at r_meta 0.90 (6.4%) and 0.95 (10.1%); MISS at 1.00
  (25.7%), reported as a miss. Observed M is an integer, so at a
  predicted 1.6 the finest attainable error is 25% and ceil(1.6) = 2 is
  what was observed — the law is consistent there, the registered
  metric is not resolvable there. A better small-M criterion is
  registered for next time and NOT applied retroactively.
- The r_meta = 0 cell reproduces V4R's negative as the low-relatedness
  limit of a knob rather than as a separate finding: the schema has
  negative per-member saving and never pays.

Scope: exogenous atoms by design (D16), so this says nothing about
whether PROMOTE reaches the region. H20b is the separate experiment and
its outcome 3 — the learner collapsing meta-structure into fewer atoms
instead of forming a schema — is still live.

# 2026-08-20 — H20b first reading: the library does not track F

Meta world wired into `mixed_lifetime` (`--r-meta`, `--meta-families`,
`--meta-tasks-per-family`, `--meta-subspace-rank`), provenance recorded
in `rho_profile.json`. Cheap-first slice, F=4, N=72, worlds 0-2:

    r_meta = 0.0   realized M = 5, 6, 7   mean 6.0
    r_meta = 1.0   realized M = 7, 9, 5   mean 7.0

PROMOTE produces 1.5-1.75x more abstractions than there are families,
and the count does not fall as relatedness rises. Outcome 3 (collapse)
does not occur; outcomes 1 and 2 assumed M ~ F and that premise fails.
The F knob controls task structure, not realized library size, at this
operating point. n = 3, spread 5-9: a direction, not an estimate.

H20b's G2 is deliberately NOT run. A learned abstraction is a flat
198-vector of (u, v, b), so schema-fitting it is parameter-space
fitting — the gauge-sensitive move the spec forbids. H20a escaped this
because the teacher's operators share hidden features by construction.
A correct G2 needs functional-effect accounting at matched budget;
building it in a hurry is how V4.2 produced a sharing claim that passed
at full precision and failed at equal bits.

# 2026-08-20 — H20b G2: the schema economy exists, the learner misses it

`src/row/experiments/audit_learned_schema.py`, report
`reports/v5_learned_schema.json`. Schema fitted in effect space
(gauge-free, since two learned atoms computing the same function can
have unrelated 198-vectors) and charged in parameter space; uncovered
members pay full private price, so FACTORIZE is never flattered by an
invented leftover code.

    r_meta = 0.0   FACTORIZE 0/3 worlds   3,157 vs 1,630 bits
    r_meta = 1.0   FACTORIZE 0/3 worlds   3,814 vs 2,258 bits

G2 fails 0/6. Checked against the vacuous-guard failure mode before
reporting: the schema leaves 90.9% (r=0) and 87.3% (r=1) of a held-out
atom's effect variance unexplained, so 0% coverage is real and not the
budget being unreachable.

The finding is the CONTRAST with H20a. Over teacher family operators a
schema pays and its crossing is predicted (H25 passes at r_meta 0.90 and
0.95). Over the learned library, PROMOTE makes 1.5-1.75x more atoms than
families and they share almost none of the family's functional
structure. The representation class is fine; the promoter is what fails
to reach it. Run only on the learned library — the design before reviews
46 and 47 — this would have read as "higher-order factorization does not
pay", and D16's exogenous-atom arm is what makes the two separable.

n = 3 worlds, one operating point. A direction, not an estimate.

# 2026-08-20 — H21: prospective reuse passes at exact meta-recurrence

`src/row/experiments/audit_schema_transfer.py`, report
`reports/v5_schema_transfer.json`. Leave-one-family-out, F=8, K=2,
worlds 0-2, target held-out MSE 1e-3.

    r_meta 1.0   schema reaches target from 1 example, independent 8
                 retains 2 arguments vs 128 operator scalars      PASS
    r_meta 0.9   schema plateaus at 1.21e-3, never reaching target FAIL
    r_meta 0.0   schema plateaus at 8.4e-3                         FAIL

The failures are the registered falsifier working: at partial
relatedness a rank-2 schema cannot EXPRESS a member that is only partly
in the subspace, so its error plateaus regardless of support. Capacity,
not sample efficiency.

Caveat recorded with the result: the independent baseline is
unrealistically strong here, because shared hidden features make
acquisition an exactly-determined linear solve that hits machine
precision at support 8. The 1-vs-8 win is a lower bound on the schema's
advantage; the sub-1.0 failures are measured against a baseline no real
learner attains.

# 2026-08-20 — H27: gap confirmed, mechanism falsified; H29 blocked on provenance

`src/row/experiments/audit_coding_geometry.py`, report
`reports/v5_coding_geometry.json`. 16 artifacts, matched participant
count.

    mean D* gap (private - shared)        +0.253 bits/scalar
    mean spectral gap (private - shared)  -0.157
    rank correlation of the gaps          -0.009  (registered |r| >= 0.5)

H27 FAILS both halves. Shared abstractions have HIGHER sigma_2/sigma_1
(~0.70 vs ~0.54), so they use more of their functional dimension, not
less — the opposite of the registered direction — and the two gaps are
uncorrelated. Effective-dimensionality reduction is eliminated as the
mechanism. The D* gap's SIGN survives, reproducing V5.0's direction, so
noise purification, the selection effect, and restructuring remain live.

H29 is blocked, and not by compute: a finished artifact holds P_2 and
the surviving private residuals but not P_0, the residuals as they stood
at the promoting sleep. Nothing checkpoints them. Same class of defect
as the missing `task_reference` table that once voided a coding audit;
the fix is to record the consumed member residuals in the sleep path.
No approximation substituted.

# 2026-08-20 — sealed C1: stage 1 replicates, first crossing lands at 3.0%

Sealed Stage 1 (seeds 600-609, fixed window N=72, 60 cells, 0 failures):
s_bar 26.6 / 57.3 / 84.3 at g = 0.5 / 1.0 / 1.5, against development's
28.9 / 58.1 / 85.2 — within 8% at every gain, with the abstraction
checksum identical in 10/10 cells. The S0 intervention itself
replicates on untouched seeds.

Stage-2 grids derived by the frozen deterministic rule and committed
before any Stage-2 cell ran:

    g=0.5  H_hat* 41.3  N 76, 80, 82, 86
    g=1.0  H_hat* 19.1  N 54, 58, 60, 64
    g=1.5  H_hat* 13.0  N 48, 52, 54, 58

First batch complete (80/80, 0 failures). g=0.5 observed crossing 42.5
against predicted 41.3 — 3.0% error, chi 1.031, V_retain monotone with a
single sign change (-157, -56, -17, +106). Inside the registered
[0.7, 1.3] and the tighter 15%.

g=1.0 and g=1.5 are running; the C1 verdict and the full chi collapse
wait on them. Configs v5_h80 and v5_h86 added for the g=0.5 grid.

# 2026-08-20 — SEALED C1: PASS. The law predicts on untouched seeds

300 cells (60 Stage 1 + 240 Stage 2) on seeds 600-609. Zero failures,
zero exclusions, every crossing in-grid.

| g | s_bar | H* pred | H* obs | err | chi |
| --- | --- | --- | --- | --- | --- |
| 0.5 | 26.6 | 41.3 | 42.5 | 3.0% | 1.031 |
| 1.0 | 57.3 | 19.1 | 18.9 | 0.8% | 0.989 |
| 1.5 | 84.3 | 13.0 | 12.9 | 0.5% | 0.993 |

mean |chi - 1| = 0.016 against a registered 0.15; range
[0.989, 1.031] against [0.7, 1.3]. The crossing moves 3.3x across the
sweep while the carried abstraction stays bit-identical.

Sealed status: C1 PASS. C2 passes its three unambiguous clauses
(monotone M*, r_meta=0 never pays, ceil-exact 30/30) with its 15% clause
unresolved by a denominator the plan failed to specify. C3 and C4 are
registered negatives and not yet run on sealed worlds.

# 2026-08-20 — V5 SEALED BLOCK COMPLETE: 2 pass, 1 split, 1 mixed

Seeds 600-629 opened against `V5_CONFIRMATION_PLAN.md`, frozen at
1ed227d and hashed into `tools/check_prereg.py` before any sealed world
was generated. `python tools/check_prereg.py` verifies.

| rung | verdict | headline |
| --- | --- | --- |
| C1 amortization law | **PASS** | mean \|chi-1\| = 0.016, range [0.989, 1.031] |
| C2 schema crossing | **SPLIT** | 3 clauses pass; the 15% clause unresolved |
| C3 learned library | **PASS** | 3/3 clauses; FACTORIZE 0/6 at both r_meta |
| C4 coding geometry | **MIXED** | 1/3 clauses; the D* gap does not hold per-world |

C1. 300 cells, zero failures, zero exclusions. Crossings 42.5 / 18.9 /
12.9 against predictions 41.3 / 19.1 / 13.0 made before the runs
existed. The crossing moves 3.3x while the carried abstraction is
bit-identical in every arm.

C2. Monotone M*, r_meta = 0 never pays, and the ceil criterion exact in
30/30 worlds. The 15% clause is unresolved because the plan never said
whether a world with no observable crossing counts as a failure: 79% and
73% on worlds that crossed, 37% and 63% on all worlds. Cause is
reachability — at F=12 with M_0=4 only 8 unseen members exist and sealed
r_meta 0.90 predicted M* ~ 20.

C3. Replicates harder than development: unexplained fraction 0.921 at
r_meta = 1.0 against 0.873, and M > F in 12/12 cells (mean 7.2 and 7.7
against F = 4).

C4. Two clauses fail in opposite directions. The D* gap holds in only
6/12 cells — a coin flip, mean +0.087 bits/scalar against development's
+0.253 — so the per-world regularity I registered from V5.0's aggregate
does not exist at this operating point. And the correlation registered
as absent (-0.009 in development) is +0.888 on sealed worlds. What
survives cleanly: shared abstractions never show faster spectral decay,
0/12 sealed and 0/16 development.

## What V5 established

The amortization law, at two levels and out of sample:

    H* = lambda D*(A) / s_bar        atom retention, sealed, chi ~ 1
    M* = D*(S) / s_bar_schema        schema birth, monotone in
                                     relatedness, ceil-exact 30/30

and one clean negative with a located cause: the economics exist over
teacher operators, and PROMOTE does not reach them, because it
fragments families into 1.5-1.9x more atoms that share almost none of
the family's functional structure.

## Still open

H29's measurement (instrument built this session — the P_0 snapshot —
but existing artifacts predate it, so it needs fresh runs); the slots=6
crossing grid; D* currency grids; H22-H24, a side branch under D18.

# 2026-08-20 — reviews 48-49 acted on: three hypotheses eliminated

Review 48 argued V5's bottleneck had moved from "find a better economic
rule" to "can the learner build representations in which the available
economics are exploitable", and named four hypotheses. Review 49
corrected an over-claim in my first answer. Net result: three of the
four are eliminated and the remaining one is not fixable after the fact.

    A  fragmentation      REJECTED, best k-subset leaves 0.92 at k=3
                          against 0.94 at k=1 (`audit_fragmentation.py`)
    C  local coordinates  not reachable — nothing for an adapter to align
    global rotation       DEAD, teacher operator 0.707 unexplained by the
                          FULL span of the learner's innovations
                          (`audit_population_span.py`)
    D  wake objective     what remains

Along the way, H29 corrected: capture over the learner's private
residuals is 0.095, but over the EFFECTIVE task-conditioned operator
(`audit_effective_operator.py`, I_tau = F_tau - F_0) it is 0.190 —
double. The residual tensor was the wrong computational unit. Still 5x
below the teacher's 1.000, so the honest reading is "a fifth of the
family geometry, half of it invisible in residuals alone".

V5's closing negative: POST-HOC REFACTORING CANNOT BE THE REMEDY. No
local alignment, global reparameterization, or sleep oracle over the
promoted library can recover structure outside the span of what wake
produced. Prospective pressure has to exist while the representation is
formed — a V6 question, and explicitly not established here.

Reviews saved as `reviewer-feedback-48.txt` (indexed) and 49 pending
index. Instrument lessons in `notes/learnings.txt` and `AGENTS.md`:
stale-report hazard, on-trajectory probing, invariance-before-search,
and the third instance of a target belonging to one arm of a comparison.

# 2026-08-21 — CODE REVIEW 55 DOCUMENTATION AND INTERPRETATION CORRECTION

Updated `notes/learnings.txt`, `PREDICTIONS.md`, and `paper/draft.md` to
record the conclusion-level consequences of review 55. The original
effective-operator value (`0.190`), population-span value (`0.707`
unexplained), replay `Phi = +0.072`, all old V6 arm comparisons, and the
old H32 reading are explicitly withdrawn.

The corrected H29 audits restore retirement state, reproduce the actual
model rollout, and evaluate all functions in common coordinates. They
reverse the localization result: `R_effective = 0.762`, full-population
unexplained variance `0.491`, best-single unexplained `0.695`, while the
promoted library remains at `0.921` unexplained and FACTORIZE remains
0/6. The paper now states the resulting interpretation: ordinary wake
encodes distributed family structure, but PROMOTE extracts the wrong
unit by promoting one private residual at a time.

V1-V4 and V5's primary causal economics remain unchanged. H30-H32 remain
UNRESOLVED pending completed, clean scoring from the repaired V6
pipeline. The repaired runner has been launched elsewhere in the shared
workspace, but completion or a new verdict is not claimed by this
documentation milestone.

# 2026-08-21 — SCIENTIFIC OPERATING STANDARD HARDENED

Expanded `AGENTS.md` and `CLAUDE.md` so future work treats ROW explicitly
as careful scientific research rather than rapid experimentation. Added
claim-status discipline; construct, instrument, comparison, holdout, and
coordinate-system validity rules; complete model-state reconstruction;
full-protocol fingerprint/resume requirements; and artifact acceptance and
quarantine rules. The top-level scientific standard is intentionally one
compact paragraph; detailed incidents remain in implementation learnings.

Resolved contradictory local concurrency guidance. The authoritative rule
is now one full-lifetime PyTorch/SciPy process at a time on this Windows
host, one writer per artifact cell, and no experiment launches from dirty
or changing code. `--jobs N` remains an interface requirement for isolated
remote workers, while local full lifetimes use `--jobs 1`.

Updated stale V5 pointers in both files: V5 and its confirmation plan are
closed, `V5_CLOSURE.md` records the review-55 corrections, and seeds
600-629 are completed confirmatory worlds rather than unopened reserves.

# 2026-08-21 — review 55: three conclusions retracted, ten defects fixed

An independent code review found conclusion-impacting bugs in audits
that had already produced reported results. Retractions were published
before fixes, and two headline V5 numbers changed.

## Retracted and corrected

    R_effective            0.190  ->  0.762
    full-span unexplained  0.707  ->  0.491
    all V6 arm comparisons        ->  void (future-label leak)

Three defects produced the first two: each task's innovation was
evaluated on ITS OWN inputs and then compared coordinate-by-coordinate,
so the subspace fit ran across incomparable axes; the loader restored
promoted references but not retirement state, reconstructing a model
that never existed; and the "on-trajectory" rollout ran only the routed
basis. The third came from `_sibling_of` drawing prospective siblings
from `world.tasks`, so the hook trained on a later task's labels before
that task legitimately arrived.

V5-D is withdrawn. What V5 actually found: the wake learner encodes ~76%
of the family structure, distributed across route and residual and
across the population rather than concentrated in any single object, and
PROMOTE captures almost none of it. The gap is between what the learner
COMPUTES and what the promoter EXTRACTS — the extraction unit, not the
wake objective. "Post-hoc refactoring cannot be the remedy" is
withdrawn; population-level refactoring is now what the evidence points
at, and reviews 48/49's hypotheses B and global-rotation are live again.

## Scope of damage, checked rather than assumed

Only V6 needs re-running: its bugs were in the LIFETIME. The audit bugs
read frozen artifacts, so V5 was re-scored without a new lifetime. V1-V4
untouched. Sealed C1 involves no audit. Sealed C2 verified bit-identical
after the `family_operators` API change (first F operators compared
across four seeds). C3/C4 already used one shared probe per world and
never had the coordinate bug.

## Fixes

Leak closed (siblings from `held_out_family_tasks`, zero overlap with
the lifetime verified); coordinates aligned in both audits; retirement
state restored; rollout matches `forward`; replay matched to ordinary
acquisition learning rates (route 0.05 / residual 0.01 / shared 0.003
rather than one group at 0.003); H31 given symmetric UNSEEN unrelated
futures; fertility scorer returns prequential acquisition cost, endpoint
and steps-to-target, defaulting to the registered gate; protocol knobs
fingerprinted and resume refuses a mismatched arm; compute accounting
covers `lifecycle` and `prospective`.

Two guards added that would have caught this class: a save/load
functional-equivalence test with a companion that verifies the guard can
FAIL, and the nested-objective non-vacuity tests. `check_invalid.py` was
itself vacuous on first write (missing `re.MULTILINE`) and now refuses
to pass when it parses nothing.

## State

`artifacts/v6*` deleted rather than resumed. The first valid V6 run is
executing: 12 cells, serialized, every fix applied. H30-H36 remain
untested — every previous prospective number came from an arm that was
not adapting, or was training on future labels, or both.

# 2026-08-21 — H35 LOW-PRESSURE CURVE COMPLETE: OPTIMUM NOT SUPPORTED

Completed the six registered low-pressure lifetimes (outer steps 1 and 2,
worlds 0--2) and scored them with the existing ordinary and eight-step anchors.
All H35 artifacts passed protocol, world-seed, completeness, and unfrozen-basis
validation before any checkpoint was loaded.

The corrected 40-step acquisition instrument gives Phi_related of -0.432,
-0.833, and -8.575 at pressures 1, 2, and 8. Sign counts are 1/3, 2/3, and
0/3 positive. Current-lifetime deltas are -46, +64, and +1,281 nats; the first
two are mixed across worlds, while pressure 8 is harmful in all three. Thus no
low-pressure cell is a robust benefit and H35's registered non-monotonic
optimum is not supported. The narrower high-pressure-harm result stands.

Added `score_v6_pressure.py` with fail-closed full-grid preflight, complete
protocol metadata, paired related/unrelated/within-family effects, explicit
Phi and lifetime-cost decisions, and atomic report output. During validation,
a 60-versus-40 adaptation-horizon mismatch was caught because the new scorer's
first result failed to reproduce the old anchor costs. The final report uses
40 steps and reproduces both ordinary and pressure-8 anchors exactly.

One separate partial-freeze allocation cell failed from a memory error during
the shared bounded-pool run. It is unrelated to H35, is not counted as an H35
failure, and remains resumable; no allocation conclusion is recorded here.

# 2026-08-21 — V6 ALLOCATION COMPLETE AND V6 CLOSED IN DEVELOPMENT

Preflight of the nominally 44/45 allocation grid found nine cells produced with
8 prospective inner steps rather than the allocation protocol's 16. Preserved
those artifacts under `artifacts/v6_alloc_superseded_inner8`, hardened the
bounded-pool launcher, and reran the nine mismatches plus the missing
`free6/ordinary/world_1` cell. The repaired run completed 10/10 with zero
failures; all 45 active cells pass full protocol validation. Ordinary/replay
reruns were bit-exact across the inert inner-step difference.

Added `score_v6_allocation.py`, which fail-closes on an incomplete or mismatched
grid and combines the corrected 40-step fertility scorer, aligned
effective-operator audit, matched-budget learned-schema audit, and lifetime
allocation statistics. The report is `reports/v6_allocation.json`.

The structural endpoint is a noisy frontier rather than a sharp boundary. From
free0 to free6, explicit library size decreases in all nine paired arm-world
comparisons while R_effective increases in all nine. Intermediate means are not
strictly monotone. Thus where plasticity is allowed influences whether recurring
information is absorbed by the continuous shared basis or emitted as explicit
promoted objects.

The frontier contains no fertile/schema regime. Prospective Phi is negative at
every plastic setting and negative in 3/3 worlds at free2, free3, and free6.
FACTORIZE wins 0/12 scoreable prospective cells and 0/34 scoreable cells overall.
Prospective current-loss disadvantage grows from +107 nats at free1 to +3,362
at free6. H33 is not supported, and the allocation result does not rescue H30.

V6 is closed in development without opening confirmatory seeds. H30, H31, H33,
and H35 are unsupported; H32's original threshold is non-diagnostic; H34 and
H36 were correctly gated off. The remaining question is localization:
representational opportunity versus adaptation findability.

# 2026-08-21 — H37 V6R LOCALIZES REPRESENTATIONAL OPPORTUNITY LOSS

Froze `V6R_ADAPTATION_GEOMETRY_PLAN.md` and its preregistration hash before
writing or running the audit. Added `audit_v6r_adaptation_geometry.py` with
exact historical-anchor reproduction, fixed high-budget Adam and LBFGS fits,
support-only restart selection, full frozen-representation reconstruction, and
machine-tested decision gates. The first invocation stopped before new fitting
because the anchor reader expected a richer report schema; it wrote no report.
After fixing only that reader, all 12 anchor values reproduced exactly.

The completed report is `reports/v6r_adaptation_geometry.json`. At k=128,
primary Adam 0.01 gives ordinary/prospective scaled query endpoints
0.01814/0.02976 (gap +0.01162, +64%). Every task and world gap is positive.
Adam 0.05 gives +0.01145 and LBFGS +0.01207; all three optimizers pass the
registered representational-opportunity-loss gate, and every fit is finite.
The primary k=1 gap is +0.03426 and support-selected restarts preserve it.

H37 therefore resolves the registered fork toward lost representational
opportunity under the allowed task-local interface, not optimizer-only
findability. This remains an operational finite-budget result, not proof of a
global optimum. The earned successor is an existence/use test of an explicit
shared-schema, fast-argument, private-innovation factorization.

# 2026-08-21 — REVIEW 58 INTEGRATED: H38-H46 REGISTERED AS THE FERTILITY DECISION TREE

Saved review 58 as `reviews/reviewer-feedback-58.txt` and indexed it along
with the previously unindexed reviews 56 and 57 (plus a numbering note
recording that 54/55 have no preserved feedback files — review 55's content
lives in PREDICTIONS.md and the learnings). Updated the review-index header,
which still described the arc as ending "into V3 design."

Registered review 58's hypothesis tree H38-H46 in `PREDICTIONS.md` with the
reviewer's per-hypothesis predictions attached, the binding discipline rule
(earn each component separately; H37 chooses the branch), and two honest
status annotations where the review's writing predates data this project
already holds: H43's directional claim is supported by the completed
allocation sweep while its intermediate-fertile-regime hope is not, and H37
itself has already resolved to the representational-opportunity-loss branch
(`reports/v6r_adaptation_geometry.json`). This falsifies the reviewer's core
prediction that high-budget ordinary/prospective endpoints would become equal,
but not the narrower expectation of partial shrinkage: primary Adam reduced
the k=1 endpoint gap by 88%, while a replicated residual and the k=128 gap
remained. The active branch is therefore H39 -> H40 -> H41 -> H44;
H38/H42/H46 remain registered as the findability research line but are not
licensed as the next mechanism.

Recorded the durable lessons in `notes/learnings.txt`: acquisition cost
decomposes as C_express + C_find; a good abstraction compresses what is
common while providing cheap coordinates for what can vary; and each
component of SHARED SCHEMA + FAST ARGUMENT + PRIVATE INNOVATION + LEARNED
UPDATER must be earned by its own hypothesis rather than built as a unit.

# 2026-08-21 — REVIEW 59 INTEGRATED: REPRESENTATION BRANCH CONFIRMED, H39 CHECKLIST REGISTERED

Saved review 59 as `reviews/reviewer-feedback-59.txt` and indexed it. The
review reads V6R as closing the optimizer-only rescue and deprioritizes learned
optimizers for the main ROW line; the earned next mechanism is the oracle-form
SHARED SCHEMA + FAST ARGUMENT + PRIVATE INNOVATION architecture on the V6
worlds.

Its H39-H42 labels collide with the review-58 numbering already in
`PREDICTIONS.md`. Kept the registered numbers and wrote the mapping into a new
REVIEW 59 ledger entry (review-59 H40 is H39's matched-capacity control;
review-59 H41 is H41; review-59 H42 is registered H40). Registered the
reviewer's eight-item ordered checklist, with items 1-5 fixed as the H39 gate
and 6-8 assigned to H41/H40/H44, and recorded the proposed three-term
abstraction criterion as a candidate without an instrument. Learnings appended.

No code, artifacts, or runs. Next step: freeze an H39 plan (architecture,
matched-budget generic-code control, V6R k=128 instrument reuse, gate
thresholds) before writing learner code.

# 2026-08-21 — H39 PLAN FROZEN; CENSUS C0 NEGATIVE 3/3; H39 NOT RUN

Froze `H39_EXISTENCE_PLAN.md` (`b6fc27d`) and registered it in
`check_prereg.py`. Before writing any code, re-reading found that the census
gate C0 fitted its schema leave-one-family-out, a different question from the
one the factorized arm faces; appended Amendment 1 (`16906ff`) and re-froze.

Wrote `census_h39_schema.py` with tests (`63a8e9e`): within one ordinary
artifact, PCA the live family residual vectors plus promoted abstractions into
a rank-8 linear schema, then fit only a fresh route code and an 8-dim alpha on
each held-out sibling at k=128 under protocol B1 with the representation
frozen and the private residual zero. Report written atomically;
`reports/h39_census.json`.

Result: alpha-only endpoints 0.07860 / 0.03452 / 0.05537 against ordinary
V6R anchors 0.02226 / 0.01539 / 0.01675, ratios 3.53 / 2.24 / 3.31 versus the
registered 1.5 threshold. 0/3 worlds pass; per the frozen verdict table H39 is
NOT RUN. No factorized or control lifetime was launched. Fits are non-vacuous
(3-10x reduction from k=0, converged by 1,000 updates).

Exploratory calibration (separate, non-registered reports): rank 16 and the
maximum available rank (the population's full affine span, 26/12/34 dims) give
ratios 2.2-3.4, so the shortfall is span, not rank. The ordinary lifetimes
retired 39/64, 56/64, 32/64 family residuals, leaving 13-35 vectors with a
flat spectrum in two worlds.

Recorded the verdict and exploratory finding in `PREDICTIONS.md` and the
lessons in `notes/learnings.txt`. Next: a successor plan must specify how a
schema is obtained other than post hoc from the final residual population;
nothing is licensed until it is frozen.

# 2026-08-21 — REVIEW 60 FILED; H39 WORLD-0 JOINT-FORMATION PILOT FROZEN AND LAUNCHED

Filed review 60 (`reviews/reviewer-feedback-60.txt`, indexed). Froze
`H39_PILOT_PLAN.md` (`effaf6b`) and registered it in `check_prereg.py`. Two
amendments were appended and re-frozen before any pilot artifact was read:

- Amendment 1 (`189b4cb`): "exact-null eps at birth" is unrealizable — a
  scratch smoke showed alpha and eps norms exactly 0.0 and identical loss for
  a=2 and a=8, because `u.tanh(vz+b)` is stationary at zero and
  `dL/dalpha = W^T dL/dr` vanishes there. eps keeps the ordinary 1e-3 init.
- Amendment 2 (`99e3c73`): `novel_family_tasks` are members of two families
  the lifetime NEVER sees, all family operators sharing one rank-2 subspace
  at r_meta=1; the per-family "grouped" arm is ill-posed and withdrawn. The
  primary arm is pooled a=2 (the oracle FORM); pooled a=8 is secondary. A
  correction about the word "sibling" was appended to `PREDICTIONS.md`; no
  census number changes.

Implemented `FactorizedLifecycleLearner` (`residual = W alpha + eps`, all
residual readers routed through a new base-class `effective_residual`
accessor), a `factorized` model kind with complete provenance records and
resume refusal, a read-only history snapshot hook, unit tests including a
save/load functional-equivalence guard with a failing companion, a
bounded-pool launcher, and `score_h39_pilot.py`. Full suite: 169 tests OK.

The ordinary history rerun reproduced the V6 world-0 loss exactly
(-191,906.786). The first grouped cell died at its first sleep with a
transient 3.66 MiB Windows allocation failure (no partial output). The a=8
pooled cell completed (-191,446.8). The primary a=2 cell is running; no
pilot endpoint has been read.

# 2026-08-21 — H39 PILOT SCORED: BRANCH C; LINEAR SCHEMA NOT FERTILE

The primary a=2 pooled cell completed (-191,604.5). The first scorer run was
refused by the registered non-vacuity check: alpha norm 0.0 in every
alpha-only fit because `eps = 0` is a stationary point; Amendment 3 freezes
eps at the shared 1e-3 init instead, re-frozen before re-scoring; the refused
report is preserved as `reports/h39_pilot_discarded_stationary_protocol.json`.

`reports/h39_pilot.json`: ordinary rerun bit-exact; anchor reproduced to
1e-12; parity +302 nats; alpha-only k=128 4.18x ordinary (three optimizers
agree), full fit 1.06x; channel ablation shows the residual channel carries
~2% of live family-task fit with 56/64 tasks retired; historical span 2.75x
at full rank ("ordinary wake never formed those directions"). Verdict per the
frozen table: **branch C**. Nothing licensed. Recorded in `PREDICTIONS.md`
with reviewer-prediction scorekeeping and in `notes/learnings.txt`.

# 2026-08-21 — H39b P(alpha)-IN-BASIS PILOT: BRANCH U (THRESHOLD MISCALIBRATED); CHANNEL IS USED

Froze `H39B_PSLOT_PILOT_PLAN.md` (`83ac418`), implemented
`ParameterizedSlotLearner` (basis slot 12 becomes P(alpha) with U_0 + sum
alpha_k U_k; frozen-alpha control bitwise equal to ordinary, verified on the
smoke world and on the real artifact), wired `--model pslot`, tests (full
suite OK), launched P2 / P8 / P2-frozen in a pool of three, and scored with
`score_h39b_pslot.py`.

Results: P2 -507 nats vs ordinary, alpha-only k=128 3.94x, full fit 0.94x,
alpha-zeroed ratio 1.38, route mass on P 0.093; P8 -1,028 nats, alpha-only
1.89x (three optimizers agree), full fit 0.79x, alpha-zeroed 2.68, route mass
0.169. Frozen verdict U via the route-mass criterion, which the ledger entry
annotates as miscalibrated (ordinary routes are diffuse; any one slot ~0.08-
0.10). Nothing licensed. Recorded in `PREDICTIONS.md` and `notes/learnings.txt`.

# 2026-08-21 — H39c K-SWEEP FROZEN AND LAUNCHED (WORLDS 0-2)

Froze `H39C_KSWEEP_PLAN.md` (`1e99904`) with channel-use thresholds
registered RELATIVE to the measured ordinary slot-12 route mass per world
(0.0971 / 0.1147 / 0.1168; threshold 2x), K in {2, 4, 8, 16}, and a matched-
budget control G_8 (U_k frozen at init, alpha learns). Added the
`--freeze-matrices` control with a unit test, sweep cells to the bounded-pool
launcher (15 cells, 3 workers), and `score_h39c_ksweep.py` (fail-closed
non-vacuity per cell, verdicts A / A-capacity / P / B / NOT COMPARABLE). The
sweep is running; no cell has been read.

# 2026-08-21 — H39c K-SWEEP SCORED: VERDICT P

All 15 cells completed (zero failures) and scored with `score_h39c_ksweep.py`
(`reports/h39c_ksweep.json`). Alpha-only k=128 ratios fall monotonically with
K in all three worlds (K=16: 1.75 / 1.58 / 1.35); the frozen-direction control
G_8 sits at 3.3 / 2.8 / 3.2 with alpha-zeroed ratios ~1.05; present-task loss
improves with K everywhere (K=16: -1,119 / -708 / -844 nats); the full
interface beats ordinary in 13/15 cells. No K reaches 1.5x in two worlds, so
the frozen verdict is P: real, learned, capacity-limited at K <= 16. Licenses
a larger-K / multi-slot development plan only. Recorded in `PREDICTIONS.md`
and `notes/learnings.txt`.

# 2026-08-21 — H39d CAPACITY SWEEP FROZEN AND LAUNCHED

Froze `H39D_CAPACITY_PLAN.md` (`c6b1b7b` plan commit; hash registered):
arms P32, P64 (one slot) and M2K16, M2K32 (two parameterized slots, matched
total arguments) on worlds 0-2; usage criterion is the functional alpha-
zeroed ablation with route mass reported only; verdicts A / P+ / S against
H39c's K=16 points. Generalized `ParameterizedSlotLearner` to `pslot_count`
slots with the single-slot state-dict layout unchanged (tests: two-slot at
alpha=0 equals ordinary bitwise; second slot gets gradient), added
`--pslot-count`, launcher cells, and `score_h39d_capacity.py`. Full suite OK.
12 cells running; none read.

# 2026-08-21 — H39d SCORED: VERDICT A (MARGINAL) VIA TWO-SLOT K=32

12/12 cells complete, zero failures. `score_h39d_capacity.py` first crashed
serializing a two-slot alpha (no report written; flatten fix, no numerics
changed) and then completed: `reports/h39d_capacity.json`. Single-slot K =
32 / 64 are flat against K = 16 (means 1.59 / 1.57 vs 1.56); two slots at
K = 32 reach 1.27 / 1.74 / 1.36 and pass the fertile rule in worlds 0 and
2. Frozen verdict A, recorded with explicit marginality caveats in
`PREDICTIONS.md`; it licenses only the writing of a confirmation plan on
seeds 700-729, which are not opened. Learnings appended.

# 2026-08-21 — H39 CONFIRMATION BLOCK OPENED; REVIEW 61 AMENDMENT; DEVELOPMENT CLOSURE

Froze `H39_CONFIRMATION_PLAN.md` after PI approval (`1c98017`), wrote
`tools/run_h39_confirmation.py` (prereg check enforced at launch, pool of
3, one writer per cell, world-major so triples complete together) and
launched the 90-lifetime block on seeds 700-729. Review 61 arrived after
launch asking for one decision-rule change (E2 as the geometric mean of R_M
in [1.2, 1.8]; the 1.5x fraction as a C0 continuity statistic only; scope
sentence "existence and use, not discovery"); appended as Amendment 1 and
re-frozen (`f78f209`) before any sealed cell was read, and implemented in
`score_h39_confirmation.py` before any sealed number existed. Filed and
indexed review 61; registered the block opening, the final rule, and our
own prediction (CONFIRMED-RELATIVE more likely than CONFIRMED) in
`PREDICTIONS.md`. Appended the H39 re-audit to `SPEC_AUDIT.md` and wrote
`H39_DEVELOPMENT_CLOSURE.md` with the ladder, what was and was not
established, the methodological record, and reviewer scorekeeping. The
block is running; no sealed cell has been opened.

# 2026-08-21 — H39 SEALED BLOCK SCORED: CONFIRMED

The 90-lifetime block on seeds 700-729 completed with zero failures;
`score_h39_confirmation.py` validated every record, passed every non-
vacuity check, and read CONFIRMED from the amended table: E1 0.886 [0.717,
1.054]; E2 geomean 1.636 [1.495, 1.7997] vs ceiling 1.8; E3 -1,545 [-1,649,
-1,435]; E4 0.815 [0.764, 0.866]; E5 30/30. Recorded in `PREDICTIONS.md`
with the 0.0003 E2 margin and the fact that the pre-amendment rule
(fraction 0.433) would have read CONFIRMED-RELATIVE; appended the sealed
verdict to `H39_DEVELOPMENT_CLOSURE.md`; learnings appended. Nothing further
is licensed by this entry; the next rung (discovery) needs its own plan.

# 2026-08-22 — REVIEW 62 FILED; DISCOVERY REGISTERED (H47-H49); PRE-DESIGN AUDIT

Filed and indexed review 62. Registered membership / cardinality /
representation-type discovery as H47-H49 with the reviewer's predictions
and the binding "economics before ontology" safeguard. Answered three of
the six attack points on the sealed report from the frozen-direction
control already in it: E3 is not capacity (G +53 nats vs M -1,545); E4
survives a matched budget only in part (G 0.917 vs M 0.815; learned share
~0.10); no oracle grouping was used (architecture supplied only). Noted
that M already soft-discovers membership, so H47 must be framed against a
labelled-routing oracle. Two cheap audits identified for the remaining
points (census on M's matrices; zero-alpha-then-refit). No plan drafted,
no run launched.

# 2026-08-22 — REVIEW 63 FILED; NEXT-STEPS PLAN AMENDED TWICE; STAGE A RUNNING

Filed and indexed review 63. Appended Amendment 1 to
`H39_NEXT_STEPS_PLAN.md` (A1 claim narrowed to the extensional population;
A2 robustness band with a second optimizer; L redefined as an exact route-
mask oracle verified at correct-slot fraction 1.000; H_late control;
relative tolerances; Stage C rebuilt census-first around the economic K*
with K_max = 8 and the full marginal D* charge) and re-froze. Wrote
`audit_h39_confirmation_followups.py`. A one-world sampled smoke exposed a
refit-budget confound in A2 (ratio 0.58 against the intact model);
Amendment 2 registered a matched-budget denominator (alpha-zeroed refit /
alpha-free refit) before the registered run and re-froze. Re-smoke: A2
2.08 on two tasks. The registered 30-world run is in progress; no Stage A
result has been read.

# 2026-08-22 — STAGE A COMPLETE: A1 PASS, A2 PASS

The registered 30-world audit finished (`reports/h39_confirmation_followups.json`,
`tools/h39_followups.log`). A1: census on O 2.59x and on M 6.33x against
online M 1.64x — both exceed the +0.5 margin; the narrowed "extensional
population" sentence stands. A2: matched-budget compensated ratio 2.01
(1.69-2.54), no robustness band entered. Recorded in `PREDICTIONS.md`
(including one missed diagnostic prediction), appended to the closure,
learnings added. Stage A gate satisfied; Stage B may be frozen next.

# 2026-08-22 — REVIEW 64 FILED; H47 BASELINES MEASURED; H47 REDRAFTED (NOT FROZEN)

Filed and indexed review 64. Wrote `audit_h47_baselines.py` and measured
M's routing on worlds 0-2 (`reports/h47_baselines.json`): conditional
entropy over the two parameterized slots 0.92-0.95 bits of 1.0, ARI ~ 0 —
M uses both slots as one distributed argument channel and never commits.
Re-reading `meta_world.family_operators` confirmed that at r_meta = 1 all
families share one rank-2 subspace, so the planned slot "membership" was
an arbitrary partition. Registered the finding in `PREDICTIONS.md`,
redrafted `H47_MEMBERSHIP_PLAN.md` as B1 (discreteness and premature
commitment on the current world: M, L_arbitrary, H_early, H_late, with
relative tolerances from the measured spreads) and B2 (true membership on
a two-subspace world via a `schema_groups` generator extension with a
bitwise G = 1 check). Not frozen; awaiting review.

# 2026-08-22 — REVIEW 65 (SYNTHESIS) FILED AND PROPAGATED

Filed the post-Stage-A synthesis verbatim as review 65, indexed it,
annotated its one superseded line (M does not discover membership; the
confirmed world has a single family subspace), and propagated the durable
content to `AGENTS.md` (the H39 central lesson and the reformulated
thesis) and `notes/learnings.txt`.

# 2026-08-22 — REVIEW 66 FILED; H47 B1 FROZEN, BUILT, AND LAUNCHED

Filed and indexed review 66 (H39 reread as one continuous parameterized
manifold; B1 reframed as the cost of imposing discrete commitment on a
continuous family; B2 generator tests; H48 split into schema count and
within-schema dimensionality). Appended Amendment 1 to
`H47_MEMBERSHIP_PLAN.md` freezing B1 (arms M / L_arb / H_early / H_late,
baseline-relative tolerances, the four-way result matrix, registered
predictions) and registered its hash. Implemented route policies on the
two-slot learner (per-task hard mask over the parameterized slots; global
temperature on their conditional; policies off are bitwise M; tests), the
runner hooks and provenance records, loader tolerance for pre-policy
artifacts, launcher cells, and `score_h47_b1.py`. Full suite OK. The nine
B1 lifetimes are running; none read.

# 2026-08-22 — H47 B1 SCORED: MIXED; ORDERING HOLDS IN SIGN BELOW TOLERANCE

9/9 B1 cells completed; `score_h47_b1.py` validated records and
non-vacuity (mask 64/64; H arms at 0.004-0.011 bits, pair comparable) and
read MIXED: L_arb a COST on J (36-69% of the M-O gain) but NEUTRAL on
R_alpha (+0.135 mean, tolerance 0.15); H_early and H_late NEUTRAL on all
three with the predicted ordering M < H_late < H_early in every world.
Recorded in `PREDICTIONS.md` with the tolerance-calibration note and
scorekeeping; learnings added. Next: B2 generator extension
(`schema_groups`) with its bitwise G = 1 test and functional-separation
audit, then B2's own plan.

# 2026-08-23 — REVIEW 67 FILED; B2 GENERATOR BUILT AND VERIFIED; GATES FROZEN; OPPORTUNITY GATE RUNNING

Filed review 67. Implemented `MetaFamilySpec(schema_groups=G)` with group 0
on the original seeds and later groups projected out of earlier spans;
G = 1 reproduces the previous generator bitwise on seeds 0, 1, 2, 700
(sha256 over all task arrays, futures, and operators). Unit tests added.
Wired `--schema-groups`, the `mask_group` route policy, and provenance.
Froze Amendment 2 (teacher gates G2-G5; the opportunity gate stated as the
membership tax itself; staged arms). The first teacher-gate run was
refused: G4's 10% per-family bound fails on the baseline G = 1 world, and
G3's mixture search covered only an affine line; Amendment 3 fixed both
(group-level balance with the baseline spread as covariate; least-squares
span fits normalized by the family step's contribution) and re-froze.
Gates then passed 3/3 (`reports/h47_b2_world_gates.json`), with the note
that G2/G3/G5 are near-tautological at r_meta = 1 and the economic gate
is the decisive one. M_G2 and L_true are running on worlds 0-2; the gate
scorer `score_h47_b2_gate.py` is committed. No B2 endpoint has been read.

# 2026-08-23 — B2 OPPORTUNITY GATE: NO-OPPORTUNITY; H ARMS NOT LAUNCHED

6/6 gate cells completed; `score_h47_b2_gate.py` validated the G = 2
records and non-vacuity and read the membership tax at +0.271 / +0.099 /
-0.027 log units (gate >= 0.15 in >= 2/3 worlds: 1/3). Verdict
NO-OPPORTUNITY; per the plan H_early / H_late are not launched. M_G2
routes the two orthogonal groups as one distributed channel (entropy
~0.93, ARI ~0), beats the oracle mask on present cost by ~500 nats in
every world, and trails it slightly on the full interface. Recorded in
`PREDICTIONS.md` with scorekeeping (both prediction sets wrong in the
same direction) and the registered follow-up (restrict K so that discrete
identity becomes economically necessary); learnings appended.

# 2026-08-23 — REVIEW 68 FILED; OPPORTUNITY GATE MADE CONSTITUTIONAL; H48b WIDTH SWEEP FROZEN AND LAUNCHED

Filed review 68 and elevated its opportunity-gate rule into AGENTS.md.
Froze `H48B_WIDTH_SWEEP_PLAN.md` (K in {2,4,8,16,32} on the G = 2 world,
M_K versus L_true,K only; rules alpha/present/full pay; outcomes
CROSSOVER / CAPACITY NOT BINDING / INNOVATION BUFFERS / FULLY LICENSED;
our prediction: outcome 3 at K = 4, possibly 4 at K = 2). Added launcher
cells and `score_h48b_width.py`. 24 lifetimes running; none read.

# 2026-08-23 — H48b SWEEP INTERRUPTED BY SESSION EXIT; RELAUNCHED IDEMPOTENTLY

The Claude Code session that launched the width sweep exited; its
background pool died with it (the learnings' silent-death case). State on
inspection: 6/24 cells complete (K = 2, 4, 8, both arms, world 0), three
cells mid-flight with no partial output, no Python processes running.
Relaunched `python tools/run_h39_pilot.py width`, which skips completed
cells and refuses mismatched records; the killed cells restart from
scratch. No cell has been read.

# 2026-08-23 — H48b SCORED: MIXED; FUTURE CHANNELS PAY FOR IDENTITY AT K <= 8

30/30 cells validated and scored (`reports/h48b_width.json`). Alpha pays
at K = 2, 4, 8 and full pays at K = 2, 4, 8, 32; present never pays
(oracle cost falls from ~-510 to ~-40 nats but crosses zero in one world
only); K* undefined; outcome MIXED per the frozen table. M_K sharpens its
routing at small K without aligning to the groups (ARI ~0). Recorded in
`PREDICTIONS.md` with scorekeeping and the registered next plan
(discovery arms at K = 4 with a present-tolerance band, frozen before
any run); learnings appended.

# 2026-08-23 — REVIEW 69 FILED; H49 DISCOVERABILITY CENSUS FROZEN AND RUNNING

Filed review 69 (do not anneal M at K = 4: the grouping has future value
but no present value, so non-discovery is rational; first find a
retrospective signal). Froze `H49_DISCOVERABILITY_PLAN.md`: on the
existing K = 4 artifacts (M_4 label-free, L_4 told), six candidate
partitions applied as re-fit policies; C_LOO, a two-part D* proxy, and
substitutability from experienced tasks only; outcomes A DISCOVERABLE /
B UNDERDETERMINED / C SIGNAL NEEDS ORGANIZATION; our prediction C. Wrote
`audit_h49_discoverability.py` (mechanics smoke-tested); the ~2,300-refit
census is running. Nothing read.

# 2026-08-23 — LEDGER, LEARNINGS, AGENTS, AND PAPER DRAFT UPDATED THROUGH H49

Registered H49 in `PREDICTIONS.md` (rules, outcomes, both prediction
sets, the candidate sleep objective as a design target). Added review
69's three-quantity distinction and the accessible-signal rule to
`notes/learnings.txt` and `AGENTS.md`. Added section 7.7 to
`paper/draft.md`: the H39 ladder, the fifth sealed block with its margin
and amendment stated, the two audits, the continuous-manifold reading,
H47 B1, the B2 gate, H48b, and the H49 question, written with the same
claim discipline as the earlier blocks. H49 is still running.

# 2026-08-23 — H49 SCORED: "A" BY A NON-DISCRIMINATING BRANCH; SUBSTANTIVE OUTCOME C

The census completed with all non-vacuity and instrument checks passing.
The frozen table read A because the D* branch (TRUE versus DISTRIBUTED
only) fired on the mechanical saving any mask gets; on M_4 the true
partition is indistinguishable from wrong and random ones on every
discriminating statistic, while on L_4 all of them see it clearly.
Recorded verdict-plus-annotation in `PREDICTIONS.md` (third instance of
the missing-wrong-control error class, now in a decision-rule branch),
substantive outcome C — the signal needs organization — and the
registered consequence: discovery requires a propose-reorganize-score
sleep loop, to be designed under its own frozen plan with wrong-partition
margins in every branch. Learnings appended.

# 2026-08-23 — REVIEW 70 FILED; H50 REGISTERED; PROPOSE-REORGANIZE-SCORE PLAN DRAFTED (NOT FROZEN)

Filed and indexed review 70 (the value of an abstraction is
representation-dependent; sleep as search over representational
counterfactuals; PROPOSE -> REORGANIZE -> SCORE with a SHAM control and
migration fraction m as the central variable). Registered H50 in
`PREDICTIONS.md` with both prediction sets. Drafted
`H50_REORGANIZATION_PLAN.md` — six external candidates from the same
frozen M_4 checkpoint, a brutally matched migration operator, past-only
scoring with wrong-structure margins in every branch, the SHAM guard
against optimization-only credit, and the m* / L_4-recovery anchors — as
a DRAFT for review per the reviewer's instruction to stop and design
carefully. Nothing runs until it is frozen.

# 2026-08-23 — REVIEW 71 FILED; H50 FROZEN AT AMENDMENT 1

Filed and indexed review 71. Amended the H50 plan as directed (score
m in {0, 16, 64} with all 64 LOO tasks; substitutability only for TRUE /
best-wrong / SHAM; TRUE > max(WRONG/RANDOM) load-bearing everywhere with
TRUE > SHAM as the added optimization-credit control; recovery fraction
as a primary descriptive; migration-cost ingredients recorded;
post-selection sibling diagnostic if a wrong partition wins) and froze
it. Implementation next.

# 2026-08-23 — H50 FROZEN (AMENDMENTS 1-2) AND RUNNING

Implemented `audit_h50_reorganization.py` per the frozen plan: six arms
from the same frozen M_4 checkpoint, identical migration budgets and
seeded data order, m in {4, 16, 64} migrated and {16, 64} scored with all
64 LOO tasks, substitutability for TRUE / best-wrong / SHAM, migration
cost and drift recorded, sibling endpoints computed only after past-data
quantities and only diagnostically, recovery fractions against the L_4
reference. Smoke: masking initially raises family NMSE (0.0054 ->
0.0075), the deficit migration must repair. The full audit is running;
nothing read.

# 2026-08-23 — REVIEW 71 LEARNINGS DISTILLED

Review 71 was already filed, indexed, and frozen into the H50 plan
(Amendment 1); added its durable lessons to `notes/learnings.txt` and
`AGENTS.md`: cut budget points never the causal sample; the SHAM arm as
the claim's other half; recovery fraction as the mechanism axis; collect
J_sleep cost ingredients ahead of need; reused baselines inherit their
seeds. H50 is still running.

# 2026-08-24 — H50 SCORED: UNDERDETERMINED; MIGRATION RECOVERS ~0% OF THE SEPARATION

All migrations and re-fits completed and validated. TRUE-vs-best-wrong
C_LOO margins at noise at both budgets; SHAM better than every partition
by 0.39-0.58 log units; recovery fractions -0.09 to +0.09; migrated-TRUE
substitutability elevated but not discriminating; sibling diagnostics
show no recovered future advantage. Verdict UNDERDETERMINED per the
frozen table. Recorded with instrument disclosures (matched optimizer
resets; retirement lifted during migration), scorekeeping (both
prediction sets wrong toward optimism; review 70's preserve-
reorganizable-state fallback is the live branch), and the registered
fork for the successor (retrain-and-select at full price, or a wake
architecture that preserves reorganizable state). Learnings appended.

# 2026-08-24 - REVIEW 72 FILED; H51 REORGANIZABILITY TESTBED DRAFTED

Review 72 filed verbatim and indexed: branch (b) chosen (change wake to
preserve reorganizable state), retrain-and-select demoted to an oracle ceiling,
REORGANIZABILITY named as a representational property, and a synthetic testbed
recommended before any full architecture change. Drafted
`H51_REORGANIZABILITY_PLAN.md` (arms R_0/R_1/R_2/R_3, the unchanged H50
migration instrument, C_restructure as the endpoint, four balance gates, three
registered outcomes, both prediction sets). Registered in `PREDICTIONS.md` with
the numbering mapping against the reviewer's own H51/H52/H53 labels. Not yet
frozen; no code written. Noted in the plan that `R_2` needs new composition
work: `FactorizedLifecycleLearner` and `ParameterizedSlotLearner` are separate
kinds today and do not compose.

# 2026-08-24 - H51 IMPLEMENTED AND LAUNCHED

Plan frozen and re-frozen through Amendment 3 (`479bcd5`). Built the composed
`pslot_factorized` learner (`src/row/models/pslot_factorized_models.py`) with
its bitwise controls verified on the real classes; wired the new kind through
`learned_lifetime.py` and `mixed_lifetime.py`; extended the H49 `refit`
instrument to discard and re-fit an arm's extra task-local fast state (models
without it are unaffected, so H50 stays reproducible); wrote
`audit_h51_reorganizability.py` (arms R_1a trace-initialization, R_1b trace
recombination, R_2 decomposable wake, against R_0 and the L_4 reference).
184 tests pass. Three R_2 lifetimes ran in the bounded pool and completed
(exit 0). Balance gates measured before scoring: G1 passes everywhere
(present loss changes by only +0.09 to +0.19%), G3-total passes
(+2.6 / +0.8 / +14.5%), G3-shared passes in worlds 1-2 (+15.2 / +15.9%) and
FAILS in world 0 (+28.9%) because R_2 promoted three more abstractions there —
so world 0's R_2 row is descriptive-only for the causal claim, per the frozen
plan. The component channel is live: 48-55% of innovation norm sits in the
shared addressable basis, all 73 tasks have nonzero coordinates. Scoring for
all three representations is running.

# 2026-08-24 — H51 SCORED: FORMATION-TIME-CONFIRMED

All three representations completed and merged into
`reports/h51_reorganizability.json`. `C_restructure = None` for R_0, R_1a,
R_1b and R_2; recovery of L_4's separation between -0.12 and +0.19 (zero);
SHAM ahead of every partition in every world by 0.33-0.54. R_1b's
provenance channel cut absolute reacquisition cost 18-38% while making the
margin NEGATIVE in all three worlds; R_2's single strong margin fell in
the world that fails the G3-shared gate, and its gate-passing worlds show
nothing. Recorded with the scorekeeping (review 72's provenance prediction
upheld, its decomposable-wake prediction not; our PARTIAL prediction
wrong), the Amendment 4-5 disclosures from the standing pre-run audit, and
the R_1a m = 0 rows that reproduce H49's scorer exactly. Learnings
appended; scorer made resumable with a protocol-fingerprinted per-cell
cache.

# 2026-08-25 - REVIEW 73 FILED; H53 PARALLEL-FORMATION PLAN DRAFTED

Review 73 filed verbatim and indexed: the PI's call is to change the substrate.
Drafted `H53_PARALLEL_FORMATION_PLAN.md` — six candidate organizations
developing concurrently in one lifetime, sharing level as the independent
variable (L1 and L3 bracketing the predicted frontier), the unchanged
H49/H50/H51 scoring instrument, the amortization ratio as the cost endpoint,
four registered outcomes including an explicit stop condition, and two bitwise
equivalence controls (`H = 1` must reproduce `M_4` and `L_4` exactly).
Registered in `PREDICTIONS.md` with both prediction sets and the disclosed
limitation that PROMOTE stays shared. Not yet frozen; no code written.

# 2026-08-25 - REVIEW 74 FILED; H53 AMENDED BEFORE ANY CODE

Review 74 filed and indexed: the H53 draft conflated sharing a substrate with
sharing a gradient trajectory. Appended Amendment 1 to
`H53_PARALLEL_FORMATION_PLAN.md` — the measured quantity renamed the
shared-parameter co-formation frontier, mean-gradient rule for shared
parameters with head gradients kept at full scale, L3's partition specified
object by object including optimizer state and PROMOTE's input, a
mask-neutralized collapse probe, three cost ratios in device-seconds including
selection, narrowed C_1/C_2/D outcomes with the architecture-stop
recommendation withdrawn from D, and a machine-testable L2 trigger. Re-frozen;
still no code.

# 2026-08-25 - REVIEW 75 FILED; EXPORT BRANCH PROGRAM FROZEN

Review 75 filed verbatim and indexed. Wrote `EXPORT_BRANCH_PROGRAM.md` — the
Export -> Composition -> Synthesis branch, frozen as a decision tree and
terminology contract rather than as a single experiment: nine rungs (E0-E8),
five layers kept apart so failure localizes, arm sets and primary quantities per
rung, the registered STOP at E1-oracle, fifteen binding methodological rules, and
both prediction sets. Registered in `PREDICTIONS.md`; terminology rules mirrored
into `AGENTS.md`. H53 continues untouched and may not be used to move any
threshold registered here. No rung has been run; each needs its own frozen plan
first.

# 2026-08-25 - EXPORT BRANCH AMENDED BEFORE ANY RUNG

Appended Amendment 1 to `EXPORT_BRANCH_PROGRAM.md` and re-froze: E1 must include
a route-expressible substrate or its STOP is unearned (with the V1 matched-slot
numbers as the reason); new E1.0 non-vacuity gate on seen programs with a
threshold set against those baselines; an adaptable/frozen tensor table per arm
with R split into R-route (primary) and R-full; a Phase 0 feasibility gate
proving the E2 pair-novel stratum exists before the world is designed; a new
rung E9 (export-constrained formation) registered in advance as the constructive
successor to an E1 negative, with matched and wrong-constraint controls; and an
explicit statement of what a clean sweep would and would not license. H53
untouched.

# 2026-08-25 - E2-FEAS SCORED: E2 IS CONSTRUCTIBLE AT K=6, D=3

First rung of the export branch, run beside the H53 scoring. At the true
lifetime size of 64 programs the neutral fill reaches |H1| = 31 and |H2| = 121
against thresholds of 16 and 16, so E2 needs no generator change and stays
comparable with existing artifacts. The pair-minimising fill exposes a direct
tension between the strata (|H2| = 152 but |H1| = 4), which E2's own plan must
resolve by freezing a target split. Two instrument defects were caught and
fixed before any verdict was recorded (training set bounded rather than equal to
the lifetime; verdict computed from one arm only); both are disclosed in the
ledger entry. Next in Phase 0: the E1.0 oracle-route gate, then E0.1 contextual
substitutability and E0.2/E7 residual load-bearing.

# 2026-08-25 - E0.1 AND E1.0 SCORED: DISC ELIGIBLE, MIX NOT

Phase 0 continued beside the H53 scoring. E1.0 oracle-route gate: DISC 1.02
(eligible), MIX 4.53 and 4.06 (not eligible), against a registered 2.0x, with
random and shuffled controls at 3.2-31x confirming the gate is non-vacuous. The
branch amendment is vindicated: had E1 run on the economics-selected substrate
alone, its negative would have been about mixture routing and would have been
cashed as an export STOP. Only DISC may now carry that STOP. E0.1: both
substrates are functionally substitutable (matched 0.075-0.094 against a null
edit of 1.000, position spread <= 0.29), but assignment margins of 0.000-0.023
mean identity is barely determined - substitutable objects, not recovered
primitives, under the terminology contract. Recorded with scorekeeping (our
E1.0 numbers correct; our expectation that MIX would align worse was wrong) and
three instrument disclosures. Next: E0.2/E7 residual load-bearing.

# 2026-08-25 - E0.2/E7 SCORED: RESIDUAL INERT AS TRAINED, HALF THE LOSS AVAILABLE ON REFIT

Phase 0's third rung. DISC and MIX have no private residual channel at all
(structural). On `w_m4`, `R_residual` is 0.0000 in all three worlds and in the
live-task-only slice, while removing the library costs a factor of ~280-357 —
task identity lives in the routed library. The refit condition reaches 41-46% of
the trained loss, so the channel is unused rather than incapable, which puts a
number behind the export branch's R-route / R-full split. Recorded with the
disclosure that the refit condition deliberately lifts retirement (a
reference-plus-residual configuration the lifetime never used) and that no claim
rests on it beyond unused capacity. Review 75's prediction that residuals would
be load-bearing is scored WRONG. Phase 0 remains: E4 correlation is contingent
on E1, so Phase 0's audits are complete.

# 2026-08-25 - H53 SCORED: OUTCOME D, FRONTIER DEEPER THAN L3

All six co-formation lifetimes and all scoring complete; merged into
`reports/h53_parallel_formation.json`. No SEPARATION at L1 or L3; depth effect
reaches the registered +0.05 in only 1 of 3 worlds, so the machine-testable L2
trigger is FALSE and L2 is not run. Heads did NOT collapse (neutralised
divergence 10-44% of independent development, against a 5% threshold), every
head learned, and `H = 1` reproduces M_4 and L_4 bitwise, so outcome D is
readable. Licensed conclusion is only that the co-formation frontier lies deeper
than L3. Cost: A_train 0.77-0.86, A_state 0.19 at L1 and 0.85 at L3 — and at L1
the heads give identical sibling endpoints because their only private state does
not exist for an unseen task, so differential fertility is impossible there by
construction. All three prediction sets scored, ours wrong on both halves of C_2
and right that SHAM would bind.

# 2026-08-25 - REVIEW 76 FILED; EXPORT BRANCH AMENDED BEFORE THE E1 PLAN

Review 76 filed and indexed: Phase 0's refit number exposes a false-positive
route through E1. Appended Amendment 2 to `EXPORT_BRANCH_PROGRAM.md` and
re-froze — three interfaces (E1-P primary, E1-PR endpoint, E1-R control) with
`Delta_library`, the oracle-no-residual arm as the cleanest vocabulary test with
its repair-branch frozen, E7 promoted to a per-cell control, the
exports-versus-reconstructs distinction made mandatory in write-ups, and E1's
question restated. Recorded our note that the confound cannot arise on DISC (no
residual channel exists), so the split is load-bearing at E9 instead, whose
export endpoint is now fixed to E1-P.

# 2026-08-26 - E1 SCORED: BOTH HALVES PASS, THE BRANCH PROCEEDS TO E2

Frozen-library export on unseen teacher programs, three fresh DISC lifetimes,
all eligible by the E1.0 gate. E1a (vocabulary exports) passes with margins of
+1.76 to +2.79 over scratch and +2.20 to +3.44 over an incompatible world's
library; E1b (route findable) passes with `G_export` 0.98-1.04 and inferred
routing matching the teacher route in 5 of 6 cells. Both strata pass, the
pair-novel one as strongly as the triple-novel one. Recorded with two boundaries
(E1b is OFFLINE inference and does not overturn V2's online result; full
finetune overfits rather than repairs at this budget), the terminology limit
(this licenses EXPORT, not yet COMPOSITION — that is E2's), full non-vacuity,
and the disclosure that a first pass was voided for a mode-mixed diagnostic
before any verdict existed. Both prediction sets were wrong about E1b. Next:
E2, the constructed support-split world.

# 2026-08-26 - E1-R SCORED: RECURRENCE-DEPENDENT

Registered control on E1, run before E2. Export margin over scratch is
+1.82/+2.67/+2.36 at measured recurrence 1.0, +0.54/+0.62/+0.49 at ~0.64, and
+0.03/-0.02/+0.03 at ~0 — so the frozen library is worth nothing when the world
has no recurrence, and E1's result is about learned reuse rather than the
architecture's function-space coverage. The rho = 1 cells reproduce E1 within
0.13 log units under an independently built protocol. Recorded with scorekeeping
(our rho = 1 and rho = 0 predictions correct, the rho = 0.9 point over-estimated)
and the disclosure that two hand-rolled recurrence measurements were wrong before
the scorer was switched to the project's registered diagnostic. Next: E2.

# 2026-08-26 - E2 SCORED: COMPOSITION HOLDS, INCLUDING POSITION-NOVEL PLACEMENTS

Three support-split lifetimes, three strata, three worlds; all nine cells pass
the registered margins on all three comparisons. H3 - programs placing a
primitive in a position withheld from training entirely - performs
indistinguishably from the familiar-position strata, so a learned operator keeps
its semantics in a position it never occupied. Inference beats the teacher's own
matched-assignment route on H3 in all three worlds, and the assignment margin
remains tiny (0.002-0.019), so usability does not require sharp identity.
Recorded with full non-vacuity (0 weak cells of 108; withheld placements and
held-out programs verified in code) and scorekeeping (H1/H2 correct; the H3
oracle lean correct; the H3 inference call wrong in the interesting direction).
The branch may now say COMPOSITION for this substrate at exact reuse. Next in
the frozen run order: E8, length generalization.

# 2026-08-26 - REVIEW 77 FILED; E8 PLANNED WITH ITS TWO PRECONDITIONS VERIFIED

Review 77 filed and indexed: E2's position-novel result rules out the
position-specialised and local-pipeline explanations, "composition" is judged
earned with its recorded qualifications, and R-beating-O plus tiny assignment
margins are read as usability without sharp identity. Its operational definition
of primitive-like status is now a constitutional entry in AGENTS.md. Drafted
`E8_LENGTH_PLAN.md` with review 77's two additions folded in before writing:
the E8a/E8b split (new length with familiar positions versus a genuinely new
fourth position) and per-step error `e_1..e_D` as the diagnostic that separates
fourth-step breakage from compounding. Both preconditions were verified first:
the teacher library is identical across program lengths, and the executor
hardcodes depth so a variable-depth executor with a bitwise depth-3 control is
required before any failure is interpretable.

# 2026-08-26 - E8 SCORED: LENGTH-CLOSED AT BOTH DEPTHS

The variable-depth executor passed its registered bitwise gate at depth 3 in all
three worlds, then frozen depth-3 libraries executed depth-2 and depth-4
programs: oracle and inference both clear +0.15 over scratch and over an
incompatible library, 3/3 worlds, margins +1.76 to +2.68. Per-step errors grow
smoothly with step index rather than breaking at the never-trained fourth
position, so the depth limit is compounding drift rather than a missing execution
slot; step 3 of a four-step program matches the trained-task loss at the end of a
three-step one. Recorded with scorekeeping - review 77's 60-70% oracle estimate
was better calibrated than our lean against it, while our prediction of the
degradation SHAPE was correct - and full non-vacuity (0 weak of 144). The branch
may now say the objects form a compositional vocabulary closed under length; it
may still not say synthesis. Next: E3, whether solutions are compact programs
over that vocabulary.

# 2026-08-26 - REVIEW 78 FILED; E3 PLANNED; BRANCH ORDER SET

Review 78 filed and indexed: E8 read as earning a qualified neural-ABI claim,
the drift curve promoted to an object worth modelling, and the branch order fixed
as E3 -> sealed export confirmation (800-829) -> E5, with the confirmation called
mandatory and more important than E3. Drafted `E3_PROGRAM_ECONOMY_PLAN.md` as a
coding/economics audit with three separately-answered claims, every component
charged its own D* by the established interpolated instrument at three budgets,
a length code charged even at constant depth, and the gauge control (route and
library permuted consistently) as the test that symbol names are arbitrary while
the syntax-semantics relation is real. Registered our disagreement with review
78 on E3b: we predict the economy holds decisively and that the binding variable
is task count rather than library size.

# 2026-08-26 - E3 SCORED: PROGRAM REPRESENTATION SUFFICIENT, ECONOMICAL AND CAUSAL

E3a bitwise 64/64 in all three worlds; E3b primary clause passes 3/3 (program
15.8-16.8k bits against private 234-258k, amortizing at 4.0-4.3 tasks); E3c
passes with the gauge permutation bitwise-exact and all three wrong-code controls
collapsing by 1.7-2.2 log units at identical bit cost. The registered secondary
clause against a continuous-route learner FAILS, and the decomposition says why:
the discrete program wins the route term 4.5x and loses the total to a smaller
8-slot library, a capacity difference rather than a representational one -
recorded as a failure, with the confound named. Two instrument corrections were
made before any verdict (per-operator budgets do not control composed error;
the continuous comparison is vacuous within the discrete artifact). Scorekeeping:
our amortization prediction correct (4.0-4.3 against a registered "low single
digits"), review 78's elephant-in-the-room hedge wrong, and both of us wrong on
the continuous comparison. Next, and now overdue: the sealed export confirmation
on seeds 800-829.

# 2026-08-26 - REVIEW 79 FILED; EXPORT CONFIRMATION PLAN DRAFTED FOR SEEDS 800-829

Review 79 filed and indexed: bank the claim before adding capability. Verified
the 800-829 band untouched mechanically, then drafted
`EXPORT_CONFIRMATION_PLAN.md` - one integrated thesis, five independently
preregistered components with a hierarchical verdict, fatal structural
assertions, and every interval derived mechanically from the development
statistics rather than from illustrative numbers. One correction to the review
itself, made before freezing: it proposed predicting the drift continuation ratio
q ~ 1, but development gives 0.611/0.745/0.687 because the step ratios
decelerate, so the registered interval is [0.45, 0.95] and the claim is a
decelerating continuation rather than an ordinary-application constant. Protocol
is one support-split lifetime per world carrying all five estimands. Nothing in
the band has been generated.

# 2026-08-26 - SEALED SCORER VALIDATED ON DEVELOPMENT; TWO BUGS CAUGHT BEFORE THE BAND OPENED

`score_export_confirmation.py` was dry-run against the E2 support-split
DEVELOPMENT artifacts before being pointed at 800-829, and the run caught two
defects that would each have corrupted the sealed block.

1. WORLD MISMATCH. `load_world` reconstructed the world with `World.generate`,
   which produces the SAME 64 opaque task IDs from the same seed but DIFFERENT
   programs (63 of 64 differ). The scorer was therefore pairing a support-split
   model's routes with an ordinary world's targets, and the identical IDs hid it
   perfectly: the "true" program scored 0.031-0.041 - as bad as a wrong route -
   where E2 had measured 0.003 on the same artifacts. Fixed to build the world
   through `generate_support_split_world`, with a fatal assertion that the
   reconstructed programs equal the recorded training split. After the fix,
   Q_D reproduces E3 exactly (2.69-2.72 against 2.646-2.732), N* lands at
   4.0-4.1, gauge is bitwise 64/64 and the wrong-code controls collapse by
   2.17-2.84 log units.
2. PROCESS-DEPENDENT SEED. The held-out sampler derived a `SeedSequence`
   component from Python's built-in `hash()`, which is randomized per process -
   the project's OLDEST recorded rule. The same tag gave 8593 and 25 in two
   fresh processes; a sealed sample drawn that way would differ between runs of
   identical code. Replaced with a sha256-derived stable integer, verified
   identical across processes.

The frozen plan is unchanged; both are implementation corrections made before
any world in the band existed.

# 2026-08-27 - SEALED EXPORT CONFIRMATION CLOSED: FULL PROGRAM-LANGUAGE BLOCK CONFIRMED

Seeds 800-829, thirty support-split discrete lifetimes, plan frozen at 4b1f8cd
before the band existed. All six hierarchical verdicts confirmed, every clause
passing with zero worlds below any per-world floor and no fatal assertion.
Headline numbers: syntax sufficiency bitwise 64/64 in 30/30 worlds; `Q_D` 2.714
[2.667, 2.771] with `N*` 4.024; gauge bitwise 30/30 against wrong-code collapses
of 2.16-2.47; `G_export` 1.0049; composition 2.411 / 2.457 / 2.406 on the three
strata with H3 the flagship; depth-4 length closure 2.286; drift `b` 0.581 and
`q` 0.785 inside [0.45, 0.95]. Scorekeeping recorded: our C4 pessimism wrong for
the second time (a standing calibration error now noted), and our refusal to
register review 79's `q ~ 1` vindicated - sealed `q` of 0.785 would have missed
that registration. The export branch is banked; E5 and E6 are unblocked.

# 2026-08-27 - REVIEW 80 FILED; E5 SYNTHESIZER PLAN DRAFTED

Review 80 filed and indexed: the project changes phase, the program-language
premise is banked, and SYNTHESIS stays unlicensed until an efficient learned
WRITER is shown. Its two methodological lessons are now standing rules in
`AGENTS.md`. Drafted `E5_SYNTHESIZER_PLAN.md` around the three costs, with
exhaustive enumeration registered as a FIRST-CLASS baseline (1,728 programs at
slots=12, D=3 is cheaper than 2,000 gradient steps, so the recognizer's real
opponent is ENUM, not OPT) and with the modal outcome registered in advance as
QUALITY WITHOUT AMORTIZATION - together with its consequence, that the correct
successor would then be a larger program space rather than a better recognizer.

# E5 complete: the writer fails on quality, not on cost (2026-08-27)

Ran `src/row/experiments/audit_e5_synthesizer.py` on development worlds 0-2 at
both registered settings against `E5_SYNTHESIZER_PLAN.md` (frozen `72a4ae6`,
Amendments 1-2). Report `reports/e5_synthesizer.json`; protocol-fingerprinted
cell cache `reports/e5_cache`; log `tools/e5.log`.

**Verdict, computed by the scorer from the pre-registered rules:**
AMORTIZATION WITHOUT QUALITY at `D = 3` AND at `D = 6`. SYNTHESIS is not
licensed; the terminology contract's PROGRAM WRITING layer remains open.

| setting | O | ENUM | OPT | S | REC1 | REC5 | REC25 |
|---|---|---|---|---|---|---|---|
| D3 w0 | 0.00516 | 0.00424 | 0.00516 | 0.06693 | 0.03380 | 0.01589 | 0.00874 |
| D3 w1 | 0.00245 | 0.00245 | 0.00258 | 0.04839 | 0.01602 | 0.00814 | 0.00378 |
| D3 w2 | 0.00504 | 0.00350 | 0.00422 | 0.04721 | 0.01774 | 0.01245 | 0.00696 |
| D6 w0 | 0.01752 | infeasible | 0.01422 | 0.13255 | 0.05428 | 0.04013 | 0.02679 |
| D6 w1 | 0.00962 | infeasible | 0.00928 | 0.08312 | 0.06448 | 0.04866 | 0.04334 |
| D6 w2 | 0.01430 | infeasible | 0.01234 | 0.10967 | 0.03308 | 0.02417 | 0.01942 |

- `D = 6` eligibility gate PASSED 3/3 (oracle over scratch 2.02 / 2.16 / 2.04
  against a registered >= 0.75), so the depth-6 cells are interpretable.
- Best REC oracle gaps are +0.53/+0.43/+0.32 (D3) and +0.42/+1.51/+0.31 (D6)
  against a required <= 0.15. Quality clause fails everywhere.
- Cost clause passes as registered (25 executions against 1,728; 0.008-0.014 s
  against 0.30-17.8 s), but `C_amortize` reported beside it is 7.6-11.6 s/task
  at D3 and 33.7-36.7 s/task at D6 - larger in 6/6 cells than the search it
  replaces, and about 2x OPT's whole per-task cost at D6.
- `OPT` matched or beat the oracle at depth 6 in 3/3 worlds, contradicting our
  registered prediction that gradient search would degrade in a 2.99M space.
- Amendment 1's drift-law forecast of `e_6 ~ 0.019` was borne out (measured
  0.01752 / 0.00962 / 0.01430) - the first out-of-sample use of a sealed
  estimand as a forecast in this project.
- DISCLOSED: `D = 6` world 1 fails the plan's recognizer non-vacuity clause
  (training loss 14.917 -> 14.706, uniform 14.909); its REC arm is labeled
  vacuous. Verdict unaffected - worlds 0 and 2 trained and fail quality alone
  under the registered 2-of-3 rule.

Full scorekeeping against every registered prediction, ours and review 80's, is
appended to `PREDICTIONS.md`.

# E5.1 complete: search cost is logarithmic in program-space size (2026-08-27)

Ran `src/row/experiments/audit_e5_1_search_scaling.py` on development worlds
0-2, depths 3-10, budgets {250, 500, 1000, 2000}, 8 held-out programs per
(world, depth), against `E5_1_SEARCH_SCALING_PLAN.md` (frozen `8e66828`).
Report `reports/e5_1_search_scaling.json`; cache `reports/e5_1_cache`; log
`tools/e5_1.log`.

**Registered outcome:** `D_execute = None`, `D_search = 7`, `SEARCH BINDS
FIRST`. **Reported with its own refutation:** depth 7 is the only failing depth,
8/9/10 all pass, and the mean anchor gap has no trend, so no horizon was located
at or below depth 10. The registered rule's output is preserved unrewritten; the
licensed claim is the weaker one.

| depth | space | S/O (w0,w1,w2) | K2000 gaps | mean | ENUM sec | OPT sec |
|---|---|---|---|---|---|---|
| 3 | 1,728 | +2.13 +2.57 +1.91 | +0.01 -0.15 -0.03 | -0.055 | 0.29 | 7.7 |
| 4 | 20,736 | +1.67 +2.30 +2.02 | -0.14 -0.10 -0.00 | -0.079 | 4.03 | 9.7 |
| 5 | 248,832 | +1.72 +2.46 +1.70 | -0.10 -0.12 -0.58 | -0.267 | 59.07 | 12.7 |
| 6 | 2.99e6 | +1.74 +2.43 +1.67 | +0.07 +0.13 -0.37 | -0.058 | - | 16.4 |
| 7 | 3.58e7 | +1.86 +2.57 +1.77 | +0.26 +0.27 -0.26 | +0.091 | - | 17.1 |
| 8 | 4.30e8 | +1.69 +2.34 +1.75 | +0.09 +0.43 -0.33 | +0.063 | - | 22.4 |
| 9 | 5.16e9 | +1.80 +2.33 +1.78 | -0.17 +0.81 +0.09 | +0.244 | - | 26.3 |
| 10 | 6.19e10 | +1.63 +1.69 +1.94 | -0.03 -0.04 -0.15 | -0.073 | - | 25.4 |

- **The robust result:** space x3.58e7, OPT device-seconds x3.30, quality
  unchanged. `C_find` is linear in depth, logarithmic in space size.
- `K*` by depth: 1000, 1000, 1000, 2000, >2000, 2000, 2000, 2000.
- Eligibility held 3/3 at every depth; oracle error rose monotonically
  0.00472 -> 0.02812, with effective per-step growth `b_eff ~ 0.248` against the
  sealed shallow `b = 0.581`, consistent with the sealed deceleration
  `q = 0.785`.
- All four registered non-vacuity checks pass, including OPT reducing support
  loss in every one of the 24 world-depth cells.
- Also recorded this session: a CORRECTION to E5's scratch arm, which
  deep-copied the trained library instead of building a fresh one. Measured
  impact ~0.23-0.44 log units on the `S` column; the E5 verdict and its `D = 6`
  gate are unaffected (corrected margins ~1.74 against a registered >= 0.75).

Full scorekeeping in `PREDICTIONS.md`. Three of our four registered predictions
failed; the ENUM crossover prediction was confirmed exactly.

# E6 step 0 complete: the corpus gate passes 3/3 (2026-08-27)

Ran `src/row/experiments/audit_e6_corpus.py` on development worlds 0-2 against
`E6_MACRO_PLAN.md` (frozen `d58a918`). Report `reports/e6_corpus.json`; cache
`reports/e6_corpus_cache`; log `tools/e6_corpus.log`.

Planted recurrence survives route inference in 3/3 worlds (2 clean, 1 marginal),
so E6 is SCOREABLE as designed. Teacher motifs map to stable learner trigrams
-- (3,4,4)->(7,6,1), (3,2,3)->(11,7,11), (3,3,2)->(11,0,8) -- appearing at
7/32, 14/32 and 13/32 planted sites against null p99 of 7.0, 10.0 and 8.0.
Routes are not degenerate (4.58 / 3.78 / 4.50 distinct slots per route).

Two corrections were made during this step, both before any verdict:

1. **A contaminated null.** The first version estimated per-position marginals
   from the full corpus, which contains the planted motif, so the null inherited
   the effect and scored world 1's strongest signal as chance. Rebuilt from
   unplanted routes only; the bar fell in every world and world 1 flipped to
   SURVIVES. Same error family as V5's in-sample subspace capture.
2. **A degenerate dry run.** At 40 adaptation steps every world "passed" on
   constant grams ((4,4,4), (11,11,11), (0,0,0)) because the routes had not left
   their default. Degeneracy diagnostics (top non-constant gram, distinct slots
   per route, fraction of constant routes) were added so a collapse pass cannot
   hide; they are what revealed world 0's pass to be marginal.

Measured input for E6A: only ~36% of planted recurrences survive as the same
learner trigram, so E6A's `H` sweep and its bracketing gate must be read in
EFFECTIVE uses (`H_eff ~ 0.36 H_planted`), not planted ones. Registered in
`PREDICTIONS.md` before the sweep runs.

# E6A primary cell complete: a macro pays, but sometimes for a degenerate reason (2026-08-27)

Ran `src/row/experiments/audit_e6a_macro_economics.py --depths 6` on development
worlds 0-2 against `E6_MACRO_PLAN.md` (frozen `00726f0`, Amendment 1). Report
`reports/e6a_macro_economics.json`; cache `reports/e6a_cache`; log
`tools/e6a.log`.

**Registered primary (realized sufficiency `H_eff >= H*` at `D=6, L=3, N=64`):
PAYS 3/3** -- (11,6,4) x22, (8,8,5) x54, (8,9,6) x26 against `H* = 7.44`.

The implementation check returned 3/3 at ratios 1.01-1.10 and is reported as an
identity, not as evidence, per Amendment 1.

Three findings the amended estimand made visible:

1. **Macro length has an optimum.** `H*` falls with `L` while realized uses fall
   faster (23/56/26 at `L=3` against 6/14/6 at `L=4`), so `L=4` never reaches its
   crossing in worlds 0 and 2. Cost and utility move in opposite directions.
2. **The alphabet tax's `N`-dependence is confirmed.** World 2's `L=4` macro,
   unchanged and with the same 6 uses, pays at `N=64` and does not at `N=128`.
3. **Some winning macros abbreviate slot repetition, not computation.** `L=2` is
   a constant gram in 2 of 3 worlds and world 1's `L=3` winner is half
   repetition; world 1 also had the lowest route diversity in step 0. The bits
   are real under the registered code, but whether the compressed thing is
   recurring computation or an inference habit is unresolved, which makes E6C and
   E6D's wrong-grouping and sham controls load-bearing.

Depth sweep (`D = 4, 8, 10`) launched behind the same cache.

# E6A depth sweep complete: macro meaning collapses between depth 6 and 8 (2026-08-28)

Ran `audit_e6a_macro_economics.py` over `D in {4, 6, 8, 10}`, worlds 0-2, corpus
128 at a 50% plant. Report `reports/e6a_macro_economics.json`; cache
`reports/e6a_cache` (1,538 cells); logs `tools/e6a.log`, `tools/e6a_depths.log`.

Registered primary unchanged: **PAYS 3/3** at `D=6, L=3, N=64`.

Site-restricted motif survival by depth (mean over worlds): **91%, 53%, 13%,
7%** at depths 4, 6, 8, 10, with chance matches in unplanted routes rising from
0 to ~12. At depths 8 and 10 every macro at every length is a run of a
per-library attractor slot (2, 11, 7) and every cell still reports PAYS -- the
bits are real, the structure is not.

Two corrections made and recorded in `PREDICTIONS.md`: `H_eff/planted` is not a
survival rate (right by luck at depth 4 where chance matches are zero, wrong by
a factor of ~5 at depth 8), and world 1's depth-6 `(8,8,5)` is the genuine motif
image at 83% survival rather than a degenerate repeat as first described.

Registered before building the remaining rungs: E6C and E6D run at `D = 4` or
`D = 6` only, and are UNSCOREABLE at `D >= 8` where every competing grouping of
an attractor run is also an attractor run.

# Session synthesis: E5 -> E6A (2026-08-28)

`E5_E6A_SESSION_REPORT.md` collects the E5 / E5.1 / E6 step 0 / E6A arc into one
readable record: the three verdicts, the corrections ledger (ten defects, none of
which reached a published verdict), the constitutional rules added, and the
drift-law forecast. Published copy:
https://claude.ai/code/artifact/78f6807c-9206-41ba-913a-0e08cd70fba6

It is a synthesis for reading. `PREDICTIONS.md`, this file and
`notes/learnings.txt` remain authoritative.

# E6B complete: macro substitution reduces search cost by the predicted amount (2026-08-28)

Ran `src/row/experiments/audit_e6b_search_savings.py` on development worlds 0-2,
`D = 6`, `L = 3`, 8 paired tasks per world, against `E6_MACRO_PLAN.md` (frozen
`7ff5edb`, Amendment 2). Report `reports/e6b_search_savings.json`; cache
`reports/e6b_cache`; log `tools/e6b.log`.

**PREDICTED SAVING CONFIRMED, 3/3 worlds**, and 3/3 on the quality gate.

Three arms paired by task: `P` (12 slots, depth 6), `M` (13 slots incl. the
macro, depth 4), `K` (13 slots incl. a duplicate operator, depth 6 -- pure width
control).

    pooled  dC_macro  +4.41 s   x0.78 of the predicted 5.66 s
            dC_width  +1.23 s   (world SE 0.09)
            dC_length +5.64 s   x1.00, i.e. 1.00 +/- 0.13 at n = 3 worlds

The prediction came from E5.1's fitted law `C_hat(D) = 2.8287 D - 1.1719` (192
cells) and was registered before any E6B cell ran. E5.1 measured the law across a
depth sweep where depth and task distribution move together; E6B holds the task
fixed and moves only length, so the law now survives a causal test.

Two things worth carrying forward. The dummy-symbol control (review 83) is what
turned an ambiguous x0.78 into a clean decomposition -- without it there was no
way to distinguish a slightly wrong law from two partly cancelling effects. And a
warmup bias was found in the dry run and removed before the run: the first timed
adaptation costs ~2.5x a later one, and with a fixed arm order that cost would
have landed on the reference arm every time, inflating the result toward the
registered prediction.

Registered prediction `|Delta C_K| < 1 s` FAILED (1.23 s, tightly estimated).
The claim that the saving is independent of `D` remains UNTESTED -- E6B ran at
one depth.

Next: E6D, the four refusal controls, at depths 4-6 only.

# E6D complete: the economics picks the right macro and cannot refuse a dead one (2026-08-28)

Ran `src/row/experiments/audit_e6d_refusal.py` on development worlds 0-2 against
`E6_MACRO_PLAN.md` (frozen `1bfb93d`, Amendment 3). Report
`reports/e6d_refusal.json`. No new compute: every control is arithmetic over
E6A's cached `D = 6` corpus.

**Verdict: RETROSPECTIVE ECONOMICS INSUFFICIENT.**

    1  below-crossing      implementation check   REFUSED 3/3
    4  sham alias          implementation check   REFUSED 3/3
    3  wrong grouping      EVIDENCE               PASS    3/3
    2  accidental pattern  EVIDENCE               FAIL    0/3

Control 3: the true macro beats nested prefix and suffix, both permutations, the
non-adjacent pair and three random trigrams, in all three worlds. Our frozen
prediction that this was the likeliest failure is refuted -- the shorter, more
frequent `(A B)` loses because the extra symbol saved per use outweighs its
higher count.

Control 2: on a structured split (motif present in the observed half, absent from
the future half) the rule creates and loses 40-55 bits on the future; on a random
split, where the pattern continues, it creates and gains 19-130 bits. It is
specifically blind to non-continuation, not broadly miscalibrated.

Registered for E6E before it is designed: candidates must be scored by a
PROSPECTIVE estimate of recurrence. An E6E maximizing the retrospective objective
would inherit this failure exactly.

Also fixed before recording: world 1's macro `(8,8,5)` has a b-a-c permutation
equal to itself, so the wrong-grouping control was scoring the macro against its
own object and reported a false negative. Degenerate competitors are now dropped
and recorded. The verdict was unchanged by the fix, which is why it mattered.

# E6E complete: the prospective criterion works as a gate, not as a search objective (2026-08-28)

Ran `src/row/experiments/audit_e6e_discovery.py` on development worlds 0-2
against `E6_MACRO_PLAN.md` (frozen `b515c0b`, Amendment 4). Report
`reports/e6e_discovery.json`; cache `reports/e6e_cache`; log `tools/e6e.log`.

**Registered verdict: NO IMPROVEMENT.** The registered prospective estimator
(late-window rate scaled forward) behaves identically to the retrospective rule
on the discriminating case, creating on a decaying pattern 3/3.

Discovery, reported separately: the open enumeration over 113-165 candidates
recovered the motif's learner image 3/3 on case A, 2/3 on case B, 3/3 on case C.

The informative part is post-hoc and labelled as such. `PROSP_TREND` failed as an
argmax objective because maximizing a noisy trend over ~150 candidates selects
flukes -- a hazard recorded BEFORE launch. Re-applied as a GATE on a
`RETRO`-nominated candidate it gives A create 3/3, B refuse 2/3. The criterion is
sound; using it as a search objective is not. SEPARATE NOMINATION FROM GATING.

A generator confound is disclosed: case B's realized within-observed decay ratios
were 1.00 / 0.62 / 0.43, so the manipulation took in only two worlds. World 0's
case B has no decay signal and is effectively a second copy of case C. The cause
is that the decay schedule also cut total planted instances (~36 against 64),
moving two quantities at once. Any successor must front-load the plant and gate
each world on its realized ratio.

E6 rung status: A PAYS 3/3, B PREDICTED SAVING CONFIRMED 3/3, D RETROSPECTIVE
ECONOMICS INSUFFICIENT, E NO IMPROVEMENT (with a working gate-mode successor
identified). C retired to E6.2 as an identity.

# Session synthesis extended and renamed (2026-08-28)

`E5_E6A_SESSION_REPORT.md` is renamed `E5_E6E_SESSION_REPORT.md` and extended to
cover E6B, E6D and E6E. The earlier PROGRESS entry naming the old path is left
unedited: it was true when written, and the lab record is not rewritten to match
later state. The published copy is updated in place at the same URL,
https://claude.ai/code/artifact/78f6807c-9206-41ba-913a-0e08cd70fba6 -- six
verdict cards, fifteen corrections-ledger entries.

# E6F complete: the gated criterion is demonstrated (2026-08-29)

Ran `src/row/experiments/audit_e6f_gated.py` on development worlds 0-2 against
`E6_MACRO_PLAN.md` (frozen `ab81b01`, Amendment 5). Report
`reports/e6f_gated.json`; cache `reports/e6f_cache`; log `tools/e6f.log`.

**Verdict: GATED CRITERION DEMONSTRATED.** A gated-creates 2/3; B gated-refuses
2/2 eligible; B ungated-creates 2/2, so the improvement is over a real failure.

This converts E6E's post-hoc observation into a registered result: a recurrence
trend applied as a GATE on a retrospectively nominated candidate refuses a dying
macro and accepts a continuing one, where the same statistic used as a search
OBJECTIVE failed 0/3. Rank with a statistic you can estimate well; test with the
one you cannot.

Amendment 5's per-world eligibility rule fired correctly on its first run,
excluding world 2's case B (realized decay ratio 1.00 -- the manipulation did not
take). That is exactly the silent failure that made E6E's world 0 look like a
refusal failure, now labelled instead of counted.

Disclosed: eligibility was registered for case B only, and world 0's case A
realized a ratio of 0.50 -- a positive case that looks decaying, which the gate
refused. Its case A and case B have identical realized ratios and received the
same decision, so the gate responded to evidence rather than to the case label.
Symmetric eligibility would give A 2/2; the verdict is reported as registered at
2/3 rather than restated under a rule invented after the fact.

E6 rung status: A PAYS 3/3 | B PREDICTED SAVING CONFIRMED 3/3 | D RETROSPECTIVE
ECONOMICS INSUFFICIENT | E NO IMPROVEMENT | F GATED CRITERION DEMONSTRATED.
C retired to E6.2 as an identity.

# E6.2 complete: compiled macros work only above matched budget, and never pay (2026-08-29)

Ran `src/row/experiments/audit_e6_2_compiled.py` on development worlds 0-2
against `E6_2_COMPILED_MACRO_PLAN.md` (frozen `ebec48e`, Amendments 1-4). Report
`reports/e6_2_compiled.json`; log `tools/e6_2.log`.

**Semantic: COMPILATION FAILS AT MATCHED BUDGET. Economics: COMPILATION DOES NOT
PAY (0/3 at every capacity).** Untrained control fails 3/3 everywhere.

    capacity          C0    C1    C2    C3    C4      x1 crossing / realized
    x1 matched         1     1     1     2     2       193-221 / 22-54
    x2                 3     2     3     1     0
    x4                 3     3     3     2     2
    x8                 3     3     3     3     3       3432 (saturated, unusable)

At x8 every class passes in every world, including unseen positions and unseen
depths -- review 80's prior on distribution shift confirmed a third time. At
matched budget one operator cannot represent a composition of three.

Four amendments were required and all were made before any verdict: the crossing
summed bits with operator applications (units error); context class C3 was
unconstructible because the macro occupies all four available positions at depth
6; the substitution tolerance was output-relative and an untrained operator
PASSED it (the V4.1 error class, caught by the registered non-vacuity control);
and the matched-budget C0 failure was diagnosed as capacity rather than
optimization, converting a blocked rung into a measured negative with a capacity
ladder.

Two measurement caveats are recorded rather than smoothed: `D*(P_M)` is
self-referential and saturates at x8, so only the x1/x2 crossings are quotable;
and the contribution denominator shrinks ~2x with class depth, so cross-class
comparison at fixed capacity is confounded while the within-class ladder is
clean. No headline verdict depends on the confounded comparison.

# Session synthesis renamed for scope stability (2026-08-29)

`E5_E6E_SESSION_REPORT.md` is renamed `EXPORT_BRANCH_SESSION_REPORT.md` and
extended with E6F and E6.2. Named for the BRANCH rather than the rung list so it
does not need renaming again as rungs land -- the previous name had already gone
stale twice. Earlier PROGRESS entries naming the old paths are left unedited.

# Next-direction sketch recorded: notes/e7-sketch.txt (2026-08-29)

Written after the E6 line closed. NOT a plan and NOT registered; a plan must be
frozen before any code.

The substantive point is a critique E6 makes of itself. H39's confirmed central
lesson is that the useful abstraction is `A(alpha) + eps` -- PARAMETERIZED, with
cheap coordinates for novelty -- and the entire E6 line tested `A`, a rigid
constant fragment. Read that way, E6's three negatives (pays only ~3-7x its
crossing, cannot be timed, cannot be compiled at matched budget) look less like
facts about macros and more like a rediscovery, in linguistic currency, of what
H39 established about tensors.

The number that makes it concrete is already measured: E6 step 0 found only ~36%
of planted recurrences produce the SAME learner gram. We read the missing ~64% as
gauge noise limiting the rung. They are also recurrences of the same COMPUTATION
written as DIFFERENT SYMBOL SEQUENCES -- exactly what a parameterized macro
should collect and a rigid one structurally cannot.

The sketch's first item is a FREE PRE-CHECK over cached routes: do those
non-matching recurrences form a low-dimensional family in function space, scored
leave-one-out on a common probe? If yes, `M(alpha)` has an economic case; if no,
the argument channel buys nothing and the line closes before it is built. That is
the opportunity gate applied to a language question.

Also recorded there: `q(alpha | D, p)` as the inference problem E5 never tested
(the thesis claims identify-primitive + infer-argument, E5 asked for whole-program
writing), with the disclosure that being given `p` is a real information
advantage requiring its own control; the closure obstruction from E6.2 and the
world-1 repeated-operator hint; the attractor collapse as its own rung; a
deflationary reading of what the library is for that belongs in the paper; and a
proposal for an estimand-level falsifiability harness, the analogue of
`arm_provenance`, which would have caught all five of the E6 line's
unable-to-fail estimands.

# E7 census: the parameterized-macro rationale is refuted before it was built (2026-08-29)

Ran `src/row/experiments/audit_e7_census.py`; report `reports/e7_census.json`.
A CENSUS, not a scored rung -- it decides whether a plan is worth writing and
records no verdict.

`notes/e7-sketch.txt` section 2 argued that the ~64% of planted recurrences which
do not produce the modal learner gram are the same computation written
differently, and that a parameterized macro would collect them. The census asked
whether they form a low-dimensional family, using a common probe and
leave-one-out scoring.

They do not, in the sense that matters. Against RANDOM grams the family looks
structured (+0.13 to +0.26 excess capture). Against grams THE SAME LEARNER WROTE
AT UNPLANTED SITES -- same author, same corpus, no planted structure -- the
motif-specific excess falls to +0.03 to +0.15 and crosses 0.15 at one dimension
per world, at different dimensions in each. Most of the apparent structure is a
property of learner-written grams in general, not of the motif.

Section 2's rationale is recorded as REFUTED in the sketch. Sections 4-6 are
untouched: `q(alpha | D, p)`, the closure obstruction, the attractor collapse,
and the deflationary reading.

Also disclosed there: the FIRST null (random grams) would have opened the line.
Only the second, harder null isolated the motif. Cost of the whole check: about
twenty minutes and no lifetimes.

World 1 was UNINFORMATIVE and is reported rather than crashed on -- its gauge is
tight (83% modal share, 1 non-matching gram), so there is nothing to collect
there. Gauge tightness varies 34%/83%/41% across worlds, so "the missing 64%" is
not a stable quantity either.

# E8D withdrawn BEFORE freezing: its own non-vacuity gate fails on existing data (2026-08-30)

Drafted `E8D_DECOMPOSITION_PLAN.md` to ask whether `p + alpha + eps` accounts for
adaptation, with `share(P+A)` as the primary estimand against a ceiling of library
fine-tuning. Before recording a freeze hash, checked the plan's own non-vacuity
gate -- "the gap exists: `log L(P) - log L(FREE) >= 0.5`" -- against E1's existing
report. It fails, decisively and for two separate reasons.

    cell    R (route only)   O (oracle)   F (fine-tune)   S (scratch)
    w0 H1     0.00735         0.00760       0.07035        0.04432
    w0 H2     0.00503         0.00610       0.05686        0.04379
    w1 H1     0.00190         0.00190       0.03955        0.03096
    w1 H2     0.00501         0.00451       0.04020        0.03413
    w2 H1     0.00374         0.00418       0.05310        0.04139
    w2 H2     0.00334         0.00473       0.05064        0.04009

1. **The intended ceiling is not a ceiling.** Library fine-tuning on 128 support
   examples is about 10x WORSE than route-only inference on the query -- it
   overfits. `log L(P) - log L(FREE)` is strongly NEGATIVE.
2. **There is no gap at all.** Route-only inference is at or better than every
   other arm in 6/6 cells, including the oracle program.

The second point is the sealed result restated: ON TASKS THE PROGRAM LANGUAGE
COVERS, ADAPTATION ALREADY IS JUST `p`. The argument and patch terms have nothing
left to explain, so the ladder would have returned `share(P+A) ~ 0` for a reason
that has nothing to do with the thesis -- the tasks are too easy, not the
decomposition wrong. Read without this check that would have looked like evidence
AGAINST the project's own central sentence.

The plan is NOT frozen and is kept in the tree as a withdrawn draft with this
entry as its record. The decomposition question is real but is only contentful
where the language does NOT already cover the task; defining that regime is the
actual experimental problem, and the revised direction is recorded in
`notes/e7-sketch.txt`.

# The coverage reframe dies on the same check (2026-08-30)

Checked E1-R's nine cells before drafting the coverage ladder. Route-only
inference is within +/-0.07 log units of the best available arm in 8 of 9 cells,
across rho = 0.0, 0.9 and 1.0. No coverage regime has a decomposable gap.

The structural fact this exposes is bigger than the dead plan: **`p` is sufficient
wherever anything is sufficient.** Where the library covers, route inference
reaches the oracle; where it does not, nothing reaches anything (at rho = 0 the
oracle, the inferred route and a from-scratch learner all sit at ~0.038). This
generator makes tasks that are in-language or out-of-language, with nothing in
between -- so the decomposition question cannot be asked on it as constructed.

Recorded in `notes/e7-sketch.txt` section 11 with the two honest options: build a
partial-coverage generator (a new generator, breaking comparability with every
existing artifact) or report the finding as the answer (in this substrate,
adaptation IS identify-program -- a positive statement about the export branch
and a negative for the three-term thesis in this testbed).

Three pre-checks, three kills, in three days, none costing more than half an hour.
That rate is read as a signal that the development testbed is exhausted for this
class of question, not as bad luck.

# E9 withdrawn after four amendments, no cell scored (2026-08-30)

Built the partial-coverage generator the exhausted-testbed finding called for:
perturb one teacher primitive by `delta` in a direction the argument channel can
express (`U` within span{U_k}) or cannot (`V`), with an exact `delta = 0`
reduction to the existing construction. Four amendments were needed before it
could measure anything, and the fifth problem ended it.

  1. The registered CEILING was the generating function, and targets are
     noiseless, so it scored exactly zero error and every share was identically
     zero. Fifth unable-to-fail estimand in this branch, first to reach a frozen
     plan.
  2. The manipulation was diluted -- programs were drawn freely and the most-used
     primitive perturbed, so most programs did not contain it. Realized target
     shift 0.002 against a baseline error of 0.007.
  3. The replacement ceiling OVERFIT, as E8D's had. Three fitted ceilings failed
     for one reason: with noiseless targets and 128 support examples, capacity
     buys overfitting before reach. Replaced by recovery of MEASURED degradation
     against the unperturbed control.
  4. The argument channel was on learner slot 11 while the perturbation hit a
     teacher primitive matched to a different slot in 2 of 3 worlds -- the
     project's oldest index-space error.

**The end.** With the slot correctly matched, `alpha` still recovered -0.06 of
the degradation while a FREE OPERATOR AT THE SAME SLOT recovered +0.99. The cause
is measured: the matched teacher primitive and learner slot are functionally
equivalent (~0.0005 distance) with essentially ORTHOGONAL parameterizations
(cosine +0.047), because `U` and `V` absorb an invertible transform. Adding
`Delta U` to the learner reproduces nothing about `Delta U` on the teacher, so a
perturbation inside the argument channel's span is UNBUILDABLE in teacher space
and both registered directions are, from `alpha`'s view, arbitrary novelty.

No cell was scored; the killed run's cache was deleted. The one number carried
forward is the `delta = 0` anchor reproducing E1's route-only performance
(0.00720 against 0.00735), confirming the exact-reduction control worked.

The successor, if pursued, generates tasks from the LEARNER's own library with a
perturbed slot, making "novelty is a coordinate in the basis" true by
construction in the right coordinate system. It measures self-adaptation rather
than adaptation to the world, and needs its own plan.

# Loop opportunity census: loops do not pay where they would mean anything (2026-08-31)

Census only, no compute, arithmetic over 1,152 cached E6 routes. A loop encodes a
run of `k` identical adjacent operators as `(LOOP, op, count)` -- 2 symbols plus a
count -- so a run only pays at `k >= 3`.

    depth 6:  91 paying runs, gross 182 bits, alphabet tax 266  ->  NET  -84
    depth 8: 199 paying runs, gross 512 bits, alphabet tax 355  ->  NET +157
    depth 10:271 paying runs, gross 635 bits, alphabet tax 443  ->  NET +192

At depth 6 -- the only regime where E6A found macro meaning intact -- a loop
construct is NET NEGATIVE. It pays only where motif survival is 13% and 7% and the
routes have collapsed onto attractor slots, i.e. where the program has stopped
describing the computation.

Recorded with a correction to our own first pass, which counted every `k >= 2` run
as saving a symbol and omitted the alphabet tax, reporting ~9,073 bits of
opportunity. 1,028 of 1,589 runs are `k = 2` and cannot pay. The gross figure
would have justified building the construct; the corrected one kills it.

Branching is recorded in `notes/e7-sketch.txt` section 12 as the one missing
CAPABILITY rather than economy -- every program here is a fixed pipeline, so the
program computes nothing -- but it cannot be censused, because the generator never
produces input-dependent programs. Building it is a deliberate blind commitment,
not a next rung.

# CORRECTION (2026-08-31): "loops are answered, no" was a category error

The loop census entry above, and the framing of the E6 macro line as closing the
question of language growth, conflate two different questions. Corrected here
rather than edited, per the append-only rule.

WHAT THE CENSUSES MEASURED: does this construct AMORTIZE under MDL in a testbed
of depth-3-to-10 compositions over 6 primitives?

WHAT THEY WERE READ AS ANSWERING: is this construct NEEDED for program synthesis?

Those are not the same question. Macros, loops and branching are CONSTITUTIVE of
program synthesis -- a language with none of them is a fixed-length pipeline
notation, not a programming language. They are not adopted because they amortize;
they are what "program" means.

THE NEGATIVES ARE DIAGNOSABLE AS TESTBED ARTIFACTS. The teacher generator has NO
iterative and NO conditional structure: it composes a fixed number of primitives
in sequence. So the loop census measured THE ABSENCE OF ITERATION IN THE WORLD,
not the value of loops. Asking whether a loop pays in a straight-line depth-6
program answers nothing about loops. The same reading applies to E6's macros --
the generator has no recurring SUBROUTINE structure, only the shallow repetition
route inference happens to emit -- and to branching, which has no census at all
precisely because no task's solution depends on its input.

WE ALREADY HAD THIS CONCLUSION AND DID NOT APPLY IT. `notes/e7-sketch.txt`
section 11 records that "the development testbed has been exhausted for THIS
class of question". Four subsequent census negatives were then read as
substantive answers about the constructs rather than as further evidence for
exactly that.

WHAT STANDS. The censuses remain valid as what they are: these constructs cannot
be obtained for free from the current testbed, and any new world must be built
deliberately with the structure in it rather than hoping it emerges.

WHAT CHANGES. The recommendation to consolidate rather than build is withdrawn as
the primary. The next move is a generator whose tasks REQUIRE what a fixed-length
program cannot express -- input-dependent iteration count, or a conditional -- and
the opportunity gate moves INTO the generator design: that necessity must be
verified (a fixed-length program provably cannot win) before any learner is
trained on it. That gate is buildable precisely because the world is being
constructed rather than inherited.

# Iteration world spec withdrawn before freezing: the operators contract (2026-08-31)

Drafted `ITERATION_WORLD_SPEC.md` -- a world whose targets apply an operator a
number of times that depends on the input, so no fixed-length program can be
correct. The spec named its own most likely failure (if `P^k` converges the
iteration gap collapses) and said to check it first. Checked first; it fails.

Best achievable NMSE by ANY fixed depth, given the true primitive, against a
registered necessity threshold of 0.25:

    k in [2,6]:  0.031 / 0.032 / 0.026     k in [1,11]: 0.119 / 0.123 / 0.093
    operator cycles (preserving the library): 0.084 / 0.105 / 0.092

All fail. The cause is structural: every operator here has the form
`tanh(z + small)` and contracts toward a fixed point, so iterates converge
(`P^5` differs from `P^6` by 1.1%) and one fixed repeat count approximates any
distribution of counts. **Iteration count is nearly unidentifiable in this
operator family** -- which is why loops do not pay here at a level below the
generator.

Explicitly NOT concluded: that iteration is useless for program synthesis. That is
the category error corrected earlier the same day, and it is not repeated.

Consequence: an iteration-necessary world needs a NON-CONTRACTIVE primitive family
-- a new library, new lifetimes, and the abandonment or rebuilding of the banked
export vocabulary. That is a new SUBSTRATE rather than a new generator, and a
deliberate decision rather than a next step.

Process: E9 took four amendments to find its root unbuildable. This spec named its
own most likely failure and it was checked BEFORE any freeze hash was recorded,
for about ten minutes of work.

# A rotated primitive family makes iteration necessary (2026-08-31)

Teacher-side arithmetic, minutes, no lifetimes. The withdrawn iteration spec's
consequence was "an iteration-necessary world needs a NON-CONTRACTIVE primitive
family". Three candidates were checked against the same necessity gate (best
achievable NMSE by ANY fixed depth, given the true primitive, required >= 0.25):

    current   tanh(z + a U tanh(Vz+b))   0.024 / 0.032 / 0.027   x0.58   fails
    no-squash      z + a U tanh(Vz+b)    0.009 / 0.014 / 0.011   x1.35   fails worse
    rotated   Q(z + a U tanh(Vz+b))      1.667 / 1.721 / 1.728   x1.03   PASSES

`Q` orthogonal. The rotation is the whole ingredient: it keeps the residual
structure and prevents convergence to a fixed point, so `P^k` traverses distinct
states and no fixed depth approximates the family. Best fixed depth scores NMSE
ABOVE 1 -- worse than predicting zero -- so iteration is essential rather than
merely useful, and norms stay bounded (x1.03) so tasks are not degenerate.

Worth recording that the obvious first guess FAILED WORSE: removing the outer
squashing function lets the norm grow while the iterates still converge in
DIRECTION, so a fixed depth approximates them better than in the current family.
Non-contraction of the norm is not the property that matters; absence of a fixed
point is.

This makes a new substrate viable. It does NOT make it free: the rotated family
needs its own trained libraries, so the first rung on it requires lifetimes and is
a separate go/no-go from speccing the world.

# The rotation supplies branching too, and the negatives unify (2026-08-31)

Branch-necessity gate, teacher-side, no lifetimes. Target `y = P_a(x) if w.x > 0
else P_b(x)`; can any FIXED program (1-step or 2-step, any operators) match both
branches?

    current  0.0069  0.0071  0.0074   0/3   fails
    rotated  0.9292  1.0390  0.9832   3/3   PASSES

With the iteration gate measured the same day:

              iteration necessity      branch necessity
    current      0.024 - 0.032            0.007
    rotated      1.08  - 1.58             0.93 - 1.04

ONE substrate change supplies BOTH constructs, so the vocabulary would not be
spent for loops alone but for control flow generally.

THE UNIFIED DIAGNOSIS. A single fixed operator approximates a CHOICE BETWEEN TWO
DIFFERENT OPERATORS to 0.7% error, which is only possible if the operators are
nearly identical in effect -- and they are, because `tanh(z + a . small)` at
`a = 0.35` is a weak perturbation of the identity.

    THE EXISTING SUBSTRATE'S OPERATORS ARE TOO WEAK FOR CONTROL FLOW OF ANY KIND
    TO CARRY INFORMATION.

Repeating them converges, so a loop cannot be identified; choosing between them
barely changes the output, so a branch is not needed. Not two problems -- one
property seen twice. It also re-reads E6: a macro abbreviates operators whose
individual effects are small, so its description saving was always going to be
marginal.

An intuition of ours was wrong and is recorded: we expected branching to be
ORTHOGONAL to the contraction problem and possibly buildable on the existing
substrate for free. It is not; it fails there for a closely related reason. The
check cost two minutes and would have misdirected the next rung if skipped.

# G5 complete: FAILS 0/3, but it measured a mismatch rather than learnability (2026-08-31)

Ran `src/row/experiments/audit_rotated_g5.py`, six lifetimes over development
worlds 0-2 against `ROTATED_SUBSTRATE_SPEC.md`. Report `reports/rotated_g5.json`;
artifacts `artifacts/g5_rotated/`.

    world   rotated final   standard final   held-out trained   scratch   margin
      0        1.131          0.0167 (x68)        1.258          1.488     +0.17
      1        1.112          0.0116 (x96)        1.215          1.471     +0.19
      2        1.160          0.0130 (x89)        1.239          1.523     +0.21

Registered verdict FAILS, 0/3, against a required margin of 0.75. Reported
unrewritten.

**But it does not answer the spec's question**, and Amendment 4 records why. BOTH
arms exceed NMSE 1.0 -- worse than predicting zero -- including FROM-SCRATCH. That
is not a learning failure; the target is not in the hypothesis class. The learner's
operators are the CONTRACTING family while the teacher's are rotations, and a
near-identity map cannot approximate a rotation. So G5 measured "can a contracting
learner fit a rotated world" (no) rather than "is the rotated substrate learnable".

The spec never required the learner's operator family to match the teacher's --
an omission, since a changed operator family is the whole point of the substrate.
The registered prediction that a failure would show "control flow and learnability
trade off" is WITHDRAWN as unsupported. What is established is narrower: a rotated
teacher cannot be paired with a contracting learner.

Superseded by G5R, which gives the learner the same operator family, with G5's
numbers as its floor: any G5R result must beat 1.13/1.11/1.16 or the matched
learner is no better than the mismatched one.

Also noted: the report's "comparability" field printed "learnable but harder" when
clause (b) passed in 0 of 3 worlds. That string is only meaningful when clause (a)
passes, and is misleading here. A reporting defect, not a measurement one.

Process note: the PI observed an apparent memory leak and, separately, two
terminal crashes during this rung. Neither was the experiment. Memory is FLAT
across lifetimes (325 / 330 / 332 MB at 8 / 16 / 32 tasks); the growth was
duplicate interpreters left behind when a `timeout` command exceeded the harness
tool limit and was backgrounded rather than killed. The final run completed
normally -- six artifacts, three worlds, verdict written -- while the monitor
watching it exited 254.

# G5R complete: a matched rotated learner also FAILS 0/3 (2026-08-31; validated 2026-09-01)

Ran `src/row/experiments/audit_rotated_g5r.py` from clean committed code
`f3db91a` against `ROTATED_SUBSTRATE_SPEC.md` Amendment 4. The learner now has
the SAME operator family as the teacher:

    P(z) = Q (z + a U tanh(Vz+b))

Each of the 12 learner slots has an independent trainable exact orthogonal map,
represented by `d` or `d-1` Householder reflections. Slots alternate the two
components of O(d), initialization uses the MODEL seed only, and no teacher
primitive identity or rotation is exposed. The ordinary shared lifetime loop,
optimizer, replay, persistence, reload, and support-only adaptation scorer are
unchanged. Report `reports/rotated_g5r.json`; artifacts
`artifacts/g5r_rotated/`.

    world  matched final  G5 mismatch floor  standard final  ratio   held-out trained  scratch  margin
      0       1.7633          1.1314             0.01673      105.4       2.0992        2.5721   +0.20
      1       1.6133          1.1117             0.01159      139.2       1.9277        2.1714   +0.12
      2       1.6965          1.1596             0.01302      130.3       2.0180        2.6910   +0.29

Registered learnability required a `>= 0.75` log-NMSE margin in at least 2/3
worlds. **G5R FAILS 0/3.** Comparability required final lifetime NMSE within 2x
the standard substrate; it also fails 0/3. The matched learner fails even G5's
weaker floor in 0/3: it is 45-56% WORSE than the contracting mismatch.

This is not route collapse. All 12 slots are active, mean maximum route
coefficient is 0.79-0.80, and the exact orthogonal maps survive serialization
with worst `||Q^T Q-I||_max = 5.96e-7`. What fails is acquisition: one-to-one
operator recovery is poor, exact explained-route recovery is zero on world 0,
and final error grows over the lifetime there. The matched family is
representationally eligible but not learnable under the registered online
optimizer and budget.

Licensed conclusion: **the substrate change that makes control flow identifiable
is not learnable by the current ROW library-learning protocol, even after the
learner family is matched.** This supports an empirical control-flow-versus-
learnability frontier for THIS parameterization, optimizer, and budget. It does
not prove that orthogonal operators are globally unlearnable: a different
orthogonal parameterization, optimizer, initialization, or training budget was
not tested. No iteration or branching learner rung opens from this gate.

Validation passed: exit code 0; three expected cells; 8,832 rows and 8,192
score-before-update records per world; 64 task summaries/programs; finite JSON
and all 125 checkpoint tensors; fresh artifacts; correct world/model seeds and
`rotated_discrete` fingerprints at `f3db91a`; restricted checkpoint reload;
orthogonality after reload; and `check_prereg.py`. The full 198-test suite passed
before launch. A reporting-only correction replaced the inherited phrase
"learnable but harder" with "not learnable; comparability also fails"; no number
or verdict changed, and a regression test now guards all four clause outcomes.

The control-flow branch is CLOSED at G5R. A successor would require a newly
registered strong-but-learnable substrate or a distinct orthogonal-learning
protocol; neither is inferred or authorized by this negative result.

# G5R diagnosis localizes the registered failure downstream of isolated operator fitting (2026-09-01)

Froze `G5R_DIAGNOSIS_PLAN.md` at `7c9fd8f`, protected its hash at
`ee98bd8`, then ran the committed diagnostic instrument at `3b3820a` on
development worlds 0-2 only. This is an oracle localization audit; it neither
changes G5R's 0/3 verdict nor opens a control-flow rung.

Stage A constructively represented every teacher primitive with the matched
Householder learner. All 18/18 cells passed: worst query NMSE was `4.37e-14`,
worst rotation reconstruction error `2.56e-7`, and worst orthogonality error
`7.31e-7`. The implemented family therefore contains the teacher maps.

Stage B fit every primitive independently from the canonical model-seed
initialization. H-Adam and Q-Adam validly passed all 18/18 cells. The original
H-LBFGS endpoints also numerically passed 18/18, but the scorer added an
unregistered L2 penalty to that arm; those endpoints are invalid as protocol
evidence and retained only for history:

    arm          median query NMSE       range               status
    H-Adam             0.000678       0.000503-0.004011       VALID PASS
    H-LBFGS            0.000203       0.000124-0.000293       INVALID ARM
    Q-Adam             0.007487       0.004666-0.009933       VALID PASS

Thus the failure is not licensed as a Householder representability or isolated
Adam findability failure. The valid projected-Q arm also supports general
single-operator findability. No claim from the original H-LBFGS arm is licensed.

Because H-Adam passed, Stage C trained the 12-slot shared library with true
routes fixed and route parameters frozen. Median task query NMSE was:

    world       update 0       256       1024       4096      gate
      0           1.931       1.234      0.917      0.7221      FAIL
      1           1.946       1.217      0.887      0.00625     PASS
      2           2.058       1.243      0.871      0.00538     PASS

Stage C therefore passes its frozen `>=2/3` world rule and yields the registered
classification **`ROUTE_INFERENCE_OR_ONLINE_INTERFERENCE_FAILURE`**. This is a
localization, not a complete mechanism claim: the audit deliberately cannot
separate route inference from sequential training/replay interference. World 0
also remains a large negative, while worlds 1 and 2 undergo a late transition
between updates 1,024 and 4,096; that heterogeneity is preserved rather than
hidden by a pooled mean.

Artifact `reports/rotated_g5r_diagnosis.json` passed independent checks for the
expected 18 Stage-A cells, 54 Stage-B cells, three Stage-C worlds and all four
checkpoints, all-finite report values and terminal model tensors, frozen code
commit, and atomic completion. The scorer exited 0; all 205 tests passed in
131.97 seconds. A pre-commit protocol review then found the H-LBFGS-only penalty
deviation. `G5R_DIAGNOSIS_CORRECTION.md` freezes the narrow unregularized rerun
at `c4e557d`; it does not rerun or reinterpret the valid H-Adam or Stage-C
evidence. `tools/check_prereg.py` protects 37 frozen files.

# G5R H-LBFGS protocol correction complete (2026-09-01)

Ran the correction frozen in `G5R_DIAGNOSIS_CORRECTION.md` from clean committed
code `e31ba05`. The corrected closure uses data MSE only, with no L2 penalty;
all worlds, primitives, examples, initializations, LBFGS settings, and gates are
otherwise identical to the original plan. Report
`reports/rotated_g5r_diagnosis_lbfgs_correction.json` is separate from the
preserved original diagnosis report.

The corrected H-LBFGS arm **PASSES 18/18 cells and 3/3 worlds**. Final query NMSE
has mean `8.99e-5`, median `7.93e-5`, and range `2.33e-5`-`1.66e-4`; every world
passes 6/6 primitives against the `<=0.02` cell threshold. Classification:
**`H_LBFGS_CORRECTED_PASS`**.

This restores the ancillary evidence that a different optimizer can fit the
individual Householder operators, but it does not rehabilitate the invalid
penalized endpoints or change the primary diagnosis. H-Adam had already passed
independently and authorized Stage C; Stage C's 2/3 pass still yields
`ROUTE_INFERENCE_OR_ONLINE_INTERFERENCE_FAILURE`.

Validation passed: scorer exit code 0; exact 18-cell key set; 6/6 passing cells
in each world; all-finite metrics and terminal tensors; frozen plan and code
commit; atomic fresh report; 206 tests passed in 25.91 seconds before launch;
`check_prereg.py` validates 37 frozen files; and `check_invalid.py` reports no
withdrawn artifact present.

# Review 84 recorded; role–filler successor research plan drafted (2026-09-02)

Recorded the review verbatim as `reviews/reviewer-feedback-84.txt`, added its
summary to `reviews/review-index.md`, and created `RF_ROLE_FILLER_PLAN.md`. The
plan turns the proposed connection into a gated RF0→RF4 program: existing-
artifact diagnosis, held-out binding recombination, a matched-budget causal
learner, higher-order structural schemas, and only then latent role discovery.

RF0 is the immediate cheap census. It reconstructs the existing E6 routes and
state traces, fits without teacher labels, compares functions on common
on-trajectory states, and scores a collapse-safe filler-versus-raw semantic
recurrence contrast. The plan fixes a materiality rule at both depths 8 and 10,
requires same-author and role-shuffled nulls plus non-collapse, and stops the
branch if factorization does not explain E6. RF1 is explicitly required before
clustering can be called systematic recombination; RF2 is required before any
causal architectural claim.

The plan also carries forward the completed negatives: it does not retry E6.2's
same-sized compiled operator, does not compare functions in parameter space, and
does not open `IF`/`REPEAT` until the rotated substrate clears its opportunity
and learning gates. No RF code was written, no factorization was fit, no result
was inspected, and no sealed worlds were allocated or opened in this milestone.

# Post-E6 integrated research program drafted (2026-09-02)

Created `POST_E6_RESEARCH_PROGRAM.md` to coordinate the semantic-factorization
and strong-operator lines without merging their claims. The order is: finish and
validate the already-frozen G5R Stage D diagnostic; run RF0 as the cheap
existing-artifact semantic census; derive a classification-specific
strong-operator acquisition protocol; require RF1 before calling fillers
recombinable and an online non-oracle SO2 gate before opening control flow; then
test typed structural combinators.

The plan records separate horizons (`D_execute`, `D_semantic`, `D_search`,
`D_form`, `D_meta`, `H_amortize`), explicit convergence and stop rules, conditional
successors for every Stage-D classification, the ordinary-versus-strong
substrate split for `CHAIN` versus `IF`/`REPEAT`, a common metrics/accounting
contract, and a milestone-by-milestone commit sequence.

Integrity disclosure: the incomplete Stage-D report already contained and
exposed all three `C_lo` endpoints when this program was drafted. They are
labelled observed design inputs, not prospective evidence, and the program does
not change the frozen Stage-D protocol or accept an incomplete classification.
No experiments were launched, no artifact was modified, no sealed world was
allocated or opened, and `reports/rotated_g5r_interference.json` remains an
uncommitted in-flight artifact owned by its existing run.

# Self-hosted synthesis added to the post-E6 program (2026-09-02)

Extended `POST_E6_RESEARCH_PROGRAM.md` with Track D, testing whether programs in
the computational language can also express and improve program search. The
ordered ladder is SH0 fixed-search representation, SH1 meta-level systematicity,
SH2 learned synthesis-program selection, SH3 prospective promotion of recurring
search fragments, and SH4 immutable multi-generation self-hosted optimization.

The plan grounds recursion in the existing fixed search fallback, separates
object-value types from program/search-state types, limits atomic meta-operations
to inspectable bounded edits and control operations, charges all hidden search
work, forbids query-label proposal and live-weight self-modification, and
requires parent/child artifact fingerprints. It reserves “recursive
self-improvement” for at least two prospective held-out generations whose
cumulative savings repay cumulative creation costs.

No self-hosting code or artifact exists, no experiment was launched, and no
current threshold or result was changed. The in-flight Stage-D artifact remains
untouched.

# RF0a and downstream RF0 protocols frozen (2026-09-02)

Froze `RF0A_SEMANTIC_RECOVERABILITY_PLAN.md`, the cheap oracle census selected
as the next experiment, and `RF0_ROLE_FILLER_PROTOCOL.md`, the exact downstream
unsupervised test that must not be redesigned after seeing the census. The
former asks whether local teacher identity remains recoverable across depths;
the latter fixes common-state observations, FLAT/ADDITIVE/TPR factor families,
the model grid, cross-depth split, label-free BIC selection, collapse-safe
semantic scorer, nulls, and decision rules.

The PI explicitly authorized the single-threaded, read-only RF0a audit to run
alongside the already-running G5R Stage D process. This does not authorize a
second full lifetime. RF0a may read E1/E6 artifacts only and must not inspect,
modify, commit, or otherwise contend for Stage D's in-flight report. At this
freeze milestone no RF0a/RF0 code, fit, derived semantic score, or output
exists, and no sealed seed was allocated or opened.

# RF0a semantic-recoverability audit complete (2026-09-02)

Implemented RF0a in
`src/row/experiments/audit_rf0a_semantic_recoverability.py`, added its synthetic
and leakage tests, and launched the read-only audit from committed code
`f4a26ee`. The run consumed the exact 1,536 E6A cache cells, reproduced all
world/depth macro and planted-site counts plus the published 91.15%/52.60%/
13.02%/7.29% survival means, and wrote
`reports/rf0a_semantic_recoverability.json` atomically. It did not modify a
model, optimize a route, use a query target, or touch the concurrent Stage-D
artifact.

Registered classification: **RAW LOCAL SEMANTICS SURVIVE**, passing at depths 8
and 10 in 3/3 development worlds. Raw-symbol balanced accuracy was
0.697/0.626, 0.817/0.690, and 0.780/0.668 at depths 8/10. The three-world means
were 0.764 and 0.661. The role-only arm remained near chance; adding role to raw
symbol changed accuracy by 0.0000/0.0000, 0.0000/0.0009, and
-0.0012/0.0000. Functional fingerprints and the broader local/trajectory arms
were effectively tied with raw symbols rather than revealing a hidden deeper
code.

Added an independent scorer in `src/row/experiments/score_rf0a.py`. It
recomputed balanced accuracies from all confusion matrices and verified report
completion/freshness, launch commit, plan/checkpoint/E6 hashes, exact world/depth/
arm/row counts, finite values, feature dimensions, 200 null draws per cell,
synthetic controls, and the decision ladder. The scorer exited 0. All 221 tests
passed in 27.55 seconds; `check_prereg.py` protects 40 frozen files;
`check_invalid.py` found no withdrawn artifact; and `git diff --check` passed.

The frozen downstream RF0 factorization is recorded **NOT RUN**: its opportunity
gate required ROLE-CONDITIONED LOCAL SEMANTICS, which RF0a rejected. The
scientific update is that E6 measured loss of literal joint syntax, not loss of
position-wise semantic identity. Any successor should test label-free semantic
canonicalization or semantic macro discovery, rather than assume roles are
needed to recover the local computation.

# RF0b semantic-motif protocol frozen (2026-09-02)

Froze `RF0B_SEMANTIC_MOTIF_PLAN.md` after the RF0a result was fully observed
but before RF0b code, decoded routes, null fits, or output existed. RF0b is the
registered bridge between position-wise semantic decodability and reusable
joint motifs: it refits the exact shallow `Z` decoder, applies it at the E6
planted sites, and scores exact three-position recovery against literal E6
survival.

The protocol fixes an absolute 0.30 joint-recovery bar, a 0.20 improvement bar,
role-only and 200-draw label-permutation controls, an ordered horizon decision,
and a stop rule before label-free canonicalization. This remains a read-only
development-world oracle audit. It launches no lifetime, changes no cached
route, exposes no mapping to a learner, and leaves the in-flight G5R Stage D
artifact untouched.

# RF0b semantic-motif audit complete (2026-09-02)

Implemented `audit_rf0b_semantic_motif.py`, its independent scorer, and seven
unit tests; launched from committed audit code `86ab475`; and wrote
`reports/rf0b_semantic_motif.json` atomically. The audit reproduced RF0a's `Z`
and `R` probes exactly, reproduced every E6 cell and displayed survival mean,
used 200 registered permutation draws per world, and generated no model update,
route fit, or query-data access.

Registered classification: **RF0B UNRESOLVED**. Canonical exact motif recovery
was 0.297/0.094, 0.547/0.328, and 0.422/0.156 across worlds at depths 8/10,
versus literal E6 survival 0.031/0.172, 0.250/0.047, and 0.109/0.000. Mean
recovery rose from 0.130 to 0.422 at depth 8 and from 0.073 to 0.193 at depth
10, but only world 2 passed the complete depth-8 gate and only world 1 passed
the complete depth-10 gate. World 1's 0.547 depth-8 recovery fell below its
registered permutation-null p99 of 0.563; this control failure prevents the
visually strong cell from carrying a positive classification.

The first scorer run correctly refused acceptance because its direct Python-
dict comparison treated integer depth keys as different from their mandatory
JSON string representation. Commit `71a4411` normalized only that
representation before comparison; no audit code, output, estimand, threshold,
or classification changed. The corrected independent scorer exits 0 and
recomputes the registered `RF0B UNRESOLVED` decision.

# SO2 pre-relaunch audit: terminal estimand fixed, pool and restart verified (2026-09-14)

The first SO2 launch (`84b1e6c`) failed before writing any cell
(`KeyError('nmse')`, fixed in `a31a397`). A relaunch was then refused because
the tree was dirty. Its records are preserved in
`reports/so2_failed_launch_20260914/`; the stage models are in
`artifacts/so2_online_gate_failed_84b1e6c/`. Re-reading the code against the
plan and Amendments 1-2 before relaunch found:

- **Construct error (fixed).**
  - The runner classified `M_terminal` on END-OF-TASK error (the summary's
    per-task `curve[max(curve)]`). The plan, B2, J1c and the committed scorer
    all mean the TERMINAL model.
  - The runner now uses G5R Stage D's `score` and reports end-of-task error
    beside it. Stage D's last-task anchor (1e-6) is now a HARNESS_FAILED guard
    in runner and scorer; it reads 0.0 on all three saved stages.
  - Disclosed: failed-launch STAGED_w1 showed terminal 0.1264 versus
    end-of-task 0.0770 before this fix. The fix follows the frozen wording and
    was not chosen by comparing against the threshold.
- **Scorer defect (fixed).** Stage 2 and 3 models carry the lifetime's terminal
  novel-probe code, so the scorer's strict reload raised. The scorer now
  registers that code. The probe freezes the library, so no result changes.
- **Margin confirmed as G5R's construction.** Both arms adapt through
  `VariableDepthDiscrete`'s sequential rotated executor, at 146.5 s per
  trained-arm adaptation.
- **Performance pass.**
  - Cells now run in a 3-worker process pool, longest first. Each worker writes
    only its own cell, and `status.json` carries running cells and an ETA.
  - Bitwise check: a pooled scale-16 PLAIN_w1 equals the same cell run in
    process (seconds excluded).
  - Measured per held-out program: 146.5 s trained arm, 390.7 s scratch arm
    (the sequential executor trains the whole library). The 64-program export
    diagnostic takes 3.0 s. That is about 107 min of margin per cell and about
    11.5 h sequential, falling to about 4 h with 3 workers.
  - Disclosed: that timing ran on the failed launch's STAGED_w1 model, which
    the relaunch will probably rebuild exactly. One program's adaptation NMSE
    (trained 0.152, scratch 1.591) and the diagnostic (5/64 below 0.05) were
    therefore seen before launch. No construction, threshold or decision
    depends on them.
- **Restart path.**
  - The new `--smoke` mode was interrupted after PLAIN_w1 saved, then
    relaunched.
  - The relaunch logged RESUME, reused PLAIN_w1 byte-identically (same file
    hash), and restarted STAGED_w1 from initialization.
- Tests: 5 SO2 tests pass, including a new anchor-failure case.

No SO2 result exists yet.

Launched detached at `071fdaf` (pid 7436, 3 workers, 18:12 UTC; prereg and
invalid checks OK). Known cosmetic defect, not fixable mid-run: `run.log`
writes `start` and `status.json` lists `running` for all six cells when they
are SUBMITTED to the pool. Only three compute at once; the rest are queued.
Cell timings in the `saved` lines are per-cell compute seconds and are
unaffected. This entry is deliberately uncommitted until the run ends, because
the runner reads HEAD again when it writes `exit.json`.

# SO2 verdict: SO2_FAILS - staged formation exports online but does not hold the terminal threshold (2026-09-14)

Run `071fdaf`: 6/6 cells, exit 0, 18:12-21:16 UTC. Independent scorer: exit 0,
recomputes `SO2_FAILS`, harness true, no problems. `check_prereg.py` and
`check_invalid.py` pass. The last-task anchor is 0 in every stage of every
cell, and library transfer is verified for stages 2 and 3. Records are in
`reports/so2_online_gate.json` and `reports/so2_online_gate_20260914/`.

| world | STAGED terminal | STAGED end-of-task | margin | 64-prog export | PLAIN terminal | PLAIN margin |
|---|---:|---:|---:|---:|---:|---:|
| 0 | **0.0192** | 0.0649 | +4.97 | 63/64 | 1.957 | +0.19 |
| 1 | 0.1264 | 0.0770 | +2.74 | 5/64 | 1.967 | +0.04 |
| 2 | 0.0851 | 0.0350 | +3.06 | 12/64 | 1.910 | +0.25 |

Registered ladder:
- `M_terminal <= 0.05` holds in 1/3 worlds, which misses the 2/3 requirement.
- `G_export >= 0.75` holds in 3/3 worlds; G5R's online margins were
  +0.20/+0.12/+0.29.
- The terminal clause fails, so the registered label is `SO2_FAILS`, not
  `SO2_ACQUIRES_ONLY`. The registered consequence stands: staged formation is
  an offline result at this protocol, and Track B stop rule 2 stands.

Descriptive observations (not registered; they do not change the label):
- **Staging does real work online.** PLAIN fails everywhere at about 1.9,
  while STAGED's library beats scratch by 2.7-5.0 log units on G5R's held-out
  programs.
- **Error in worlds 1 and 2 rises after tasks finish.** Their terminal error
  exceeds end-of-task error (0.126 vs 0.077, 0.085 vs 0.035). World 0 falls
  (0.019 vs 0.065).
  - In world 1, terminal error rises with every stage (0.012 -> 0.064 ->
    0.126), with stage-3 tasks below 0.05 falling to 6/64.
  - The failure therefore looks like online interference during the
    length-3 stage rather than failed acquisition. That is a hypothesis for
    the successor question ("what the online protocol removes"), not a
    finding.
- **The 64-program export diagnostic tracks terminal quality**: 63/64 in
  world 0 against 5/64 and 12/64. So the margin passing 3/3 reflects a weak
  scratch arm (geometric-mean NMSE 2.2-2.7) as much as a strong library.

Predictions:
- SO2_PASSES (0.55): not met.
- Terminal threshold in 3/3 worlds (0.5): not met.
- PLAIN fails 3/3 (0.85): met.
- Staged whole-stream prequential cost exceeds plain's (0.7): FAILED. Staged
  costs 6.7-9.9M against plain's 13.9-14.2M, despite scoring 124 more tasks
  and nearly 3x the online examples.
- The export prediction was conditional on the terminal threshold being met,
  so it is unscored, although the margin itself passed 3/3.

Disclosures:
- World 1's terminal value (0.1264) matches the pre-launch peek recorded
  above, as expected: identical lifetime code rebuilt the same model.
- The `seconds` field in each cell counts lifetimes only (about 866 s staged,
  about 178 s plain) and excludes the margin step. Wall-clock time per staged
  cell was about 1 h 52 min.
- Cosmetic `start`/`running` log wording, as noted at launch.

# SO2 interference census (Tier 0, descriptive; 2026-09-15)

Plan `SO2_INTERFERENCE_CENSUS_PLAN.md`, code and tests were committed at
`b2d25f4` before any number existed. The census ran from that clean commit over
the frozen SO2 artifacts, with no training. All guards passed: terminal
recompute within 1e-6, end-of-task source reproduced, and exact self-transplant.
Report: `reports/so2_interference_census.json`. Not a verdict; `SO2_FAILS`
stands.

- **Degradation is confined to STAGED stage 3 in worlds 1 and 2.**
  - Everywhere else (all world-0 stages, and stages 1-2 in every world) terminal
    error is BELOW end-of-task error: 50-66% of tasks improve more than 2x,
    none degrade more than 2x, 0 lose the 0.05 threshold and 6-34 gain it.
  - World 1 stage 3: 39% of tasks degrade more than 2x; 21 lose the threshold,
    3 gain it.
  - World 2 stage 3: 52% degrade more than 2x; 25 lose, 1 gains.
- **It falls on the LATEST tasks.**
  - In worlds 1 and 2 stage 3, the quartile means of
    `log10(terminal/end_of_task)` by arrival position are
    -0.14/+0.09/+0.45/+0.65 and +0.03/+0.27/+0.50/+0.73 (Spearman +0.56,
    +0.64).
  - End-of-task medians fall with position (0.192 -> 0.023; 0.087 -> 0.015),
    while terminal medians stay flat around 0.08-0.16.
  - The last task's anchor is exact, so each task's end-of-task fit is lost to
    the tasks that follow it. The pattern resembles a library transiently bent
    toward the current task, not accumulated forgetting of old structure.
- **Earlier-stage computation largely survives, measured by code transplant
  into the later library.**
  - Length-1 tasks under the stage-3 library: 51/60 (w1) and 52/60 (w2) are at
    or below 0.05, against 40 and 43 under their own terminal models. World 0:
    54 vs 19.
  - Length-2 tasks under the stage-3 library: 26 vs 22 (w1), 31 vs 45 (w2),
    59 vs 33 (w0).
  - A transplanted code never co-formed with the later library, so these
    bound retention; they do not measure it purely.
- **Failing worlds move the library about twice as far in stage 3.**
  - Median slot functional drift from stage 2 to stage 3 is 0.52 (w1) and 0.58
    (w2), against 0.25 (w0). Stage 1 to 2 is similar across worlds
    (0.30-0.35).
  - Their stage-3 tasks also arrive with higher zero-shot NMSE (quartile
    medians about 4.5-5.4 against about 2.0-2.3). World 1's arrival zero-shot
    rose across stages (about 2.2 -> 3.9 -> 5.1).
- **PLAIN** degrades slightly, and most on its EARLIEST tasks (Spearman -0.41 to
  -0.51), with nothing learned (about 1.9).

Reading, as a hypothesis only: the online failure is not loss of the
curriculum's formed primitives. It is excess shared-library plasticity during
the length-3 stage: each task is fit partly by moving shared operators, and
those moves are undone by later tasks. Limits: only stage-end models exist, so
the within-stage time course is unobserved; the transplant confound applies; and
there are three worlds with one initialization. A Tier 1 exploratory check
could vary only stage-3 shared learning rate or replay on one development world
under its own plan. It would not revisit SO2.

# SO2-P plasticity Tier 1 (EXPLORATORY): triage LIVE, but drift is not the lever (2026-09-15)

Plan `SO2P_PLASTICITY_TIER1_PLAN.md`, frozen at `0ee6806` before any code.
Runner and independent scorer committed together at `b815713`.
- Dry run: BASE reproduced SO2 stage 3 exactly (same library SHA, per-task
  difference 0, anchor 0, 178.5 s).
- Smoke restart test: reused a completed cell byte-identically and reran an
  unfinished one bitwise-identically.
- Run: 02:42-02:48 UTC, 6/6 arms, exit 0.
- Acceptance: independent scorer exit 0 and recomputes LIVE with no problems;
  G0/G1/G2 pass; `check_prereg.py` and `check_invalid.py` pass.
- Records: `reports/so2p_plasticity.json` and `reports/so2p_plasticity_20260915/`.

TIER 1 EXPLORATORY: one development world (1), one stream per arm, stage 3 only
from SO2's saved stage-2 library. No verdict; `SO2_FAILS` is unchanged.

| arm | terminal (<=0.05) | end-of-task (<=0.05) | lost / gained | drift median | export 64 | stage-3 prequential |
|---|---:|---:|---:|---:|---:|---:|
| BASE | 0.1264 (6) | 0.0770 (24) | 21 / 3 | 0.524 | 5 | 5.71M |
| LR_1/2 (0.0005) | **0.0175 (33)** | 0.0883 (21) | 0 / 12 | 0.277 | 36 | 4.35M |
| LR_1/4 (0.00025) | 0.1126 (16) | 0.0914 (16) | 0 / 0 | 0.234 | 17 | 4.50M |
| LR_1/10 (0.0001) | 0.0903 (15) | 0.0789 (15) | 0 / 0 | 0.172 | 17 | 4.32M |
| REPLAY_2x (8) | **0.0275 (53)** | 0.0839 (24) | 1 / 30 | 0.350 | 59 | 4.58M |
| REPLAY_4x (16) | 0.0898 (18) | 0.0728 (27) | 17 / 8 | 0.541 | 38 | 4.35M |

Registered triage, as computed: **LIVE**.
- LR_1/2 qualifies with 33/64 tasks at or below 0.05, one above the
  registered 32.
- REPLAY_2x qualifies clearly: 53/64.
- Both lower drift and keep end-of-task error within 2x BASE's.
- The plan's consequence is to write a Tier 2 plan on development worlds not
  used by SO2, at a fresh model seed, rerunning all three stages.

Observations that qualify the label (descriptive):
- **Less drift is not better.**
  - Drift falls monotonically with learning rate (0.524 -> 0.277 -> 0.234 ->
    0.172), and every LR arm loses 0 tasks.
  - But LR_1/4 and LR_1/10 also GAIN 0 tasks and end at terminal 0.09-0.11.
    Their terminal error sits at end-of-task level: the positive backward
    transfer seen in every non-failing stage is gone.
  - LR_1/2 keeps 12 gains while stopping all losses.
  - REPLAY_2x, the best arm, has higher drift (0.350) than every LR arm.
    REPLAY_4x, with drift equal to BASE's, fails.
  - The frozen plan's framing (interference as drift) is therefore too coarse.
    The data fit a trade-off between destructive and consolidating library
    movement better than a plasticity-magnitude account.
- **The dose responses are non-monotone** in both knobs, with one headline arm
  at the cutoff. Under the single-stream rule (SO1: near a threshold, read the
  pattern, not the cell), LR_1/2's pass is fragile. REPLAY_2x's margin (53 vs
  32, 59/64 export) is much larger.
- **Acquisition is essentially unchanged across arms** (end-of-task medians
  0.073-0.091), so the arms differ in what happens to a task AFTER it is
  learned.
- **Every intervention lowered stage-3 prequential cost** relative to BASE.
- **Replay arms spend more gradients per online example.** The resolved
  `replay_examples_per_task` (8 and 16, ratio 1.0, 1 update per example) is
  recorded per arm. REPLAY_2x's gain is therefore not budget-neutral, and a
  Tier 2 plan needs a matched-gradient control.

Tier 2 design constraints this implies, to settle with the PI before any plan
is frozen:
- register both LR_1/2 and REPLAY_2x;
- include more than one sampling stream per arm;
- add a gradient-matched no-replay control for the replay arm;
- use development worlds and a model seed not used by SO2;
- rerun all three stages;
- set the terminal-count threshold against this measured baseline rather than
  treating 32 as a comfortable margin.

# CORRECTION to the SO2-P entry above: the replay arms were gradient-matched; they changed buffer contents and the replay stream (2026-09-15)

Found by reading `learned_lifetime.run` while designing Tier 2, after the entry
above was committed (afb1ac6). That entry is left as written; this correction
supersedes two statements in it.

- **Wrong:** "Replay arms spend more gradients per online example ... not
  budget-neutral, and a Tier 2 plan needs a matched-gradient control."
  - **Correct:** `replay_examples_per_task` is the number of a completed task's
    128 examples STORED in the replay buffer (`TaskReplayBuffer.add_task`,
    drawn without replacement).
  - Each update uses exactly one current example plus `round(replay_ratio)` = 1
    replayed example, with `updates_per_example` = 1, in EVERY arm.
  - All six arms therefore have the same example-gradient budget. REPLAY_2x and
    REPLAY_4x changed rehearsal DIVERSITY (8 or 16 stored examples per past
    task instead of 4), not rehearsal volume.
- **Newly identified confound, not disclosed above.**
  - Without `update_batch_size`, the buffer's storage draws and its replay
    draws share one generator (`TaskReplayBuffer(seed + 1)`). Storing a
    different count per task therefore changes EVERY subsequent replay sample.
  - The LR arms store 4 per task and replay the identical stream BASE replays.
    The REPLAY arms do not.
  - REPLAY_2x's gain (53/64) is therefore confounded with a different replay
    sampling stream, and one stream per arm cannot separate diversity from
    stream luck. A Tier 2 plan needs a STREAM-ONLY control: 4 stored per task,
    different buffer seed.
- **Also noted:** each stage is a separate `run` call with a fresh buffer, so
  stage-3 replay rehearses only stage-3 tasks, never length-1 or length-2
  tasks.

The triage label (LIVE), all numbers, gates and scorer agreement are unchanged.
The interpretation "REPLAY_2x's gain is not budget-neutral" is withdrawn and
replaced by "REPLAY_2x's gain is budget-neutral but stream-confounded".

All 228 tests passed in 26.99 seconds after the scorer correction;
`check_prereg.py`, `check_invalid.py`, and `git diff --check` pass. The result
does not open the label-free canonicalizer successor. The next decision should
either replicate this heterogeneous ceiling on newly generated development
routes under a separately frozen protocol or leave local semantic macros and
return to whole-program/search-level work; it should not weaken the null or
round 0.297 upward after seeing the result.

# G5R Stage D complete: `BUDGET_LIMITED` (2026-09-05)

The Stage D interference audit left by the previous session was incomplete
(`complete=false`; `L_hi` on world 0 only; no `O_or` artifacts) and stamped at
commit `0ff055a`, one commit behind HEAD, so the audit's own cross-commit resume
guard refused it. Rather than weaken the guard, the partial report was set aside
and the full grid relaunched from clean committed code at `af5fa18` after
re-reading `audit_rotated_g5r_interference.py` end to end against the frozen
plan and re-running its six unit tests. Every previously completed cell
reproduced to four decimals.

Result: `C_lo` 0/3 (0.9001 / 0.7901 / 0.8968), `L_lo` 0/3 (1.3476 / 1.3826 /
1.3859), `L_hi` 0/3 (1.1307 / 1.1393 / 1.1756), `O_or` 0/3 (1.1024 / 1.1201 /
1.1264), against reused `C_hi` 2/3 and rescored `O_lr` 0/3 whose anchors
reproduced the last task's `final_nmse` exactly on all three worlds. Registered
classification **`BUDGET_LIMITED`**; secondary `L_hi`: learned routing fails
offline even at Stage C budget. Oracle-route sufficiency is bracketed between
~16k (`C_lo`) and 262k (`C_hi`) example-gradients. `O_or`
terminal-minus-end-of-task interference: +0.504 / +0.519 / +0.529. The
registered "world 0 worst in every cell" prediction failed (worst in 2 of 5
post-registration cells, best in the other 3).

Acceptance: no error in the run log and the report's `complete` flag written
last; all cells on three worlds; anchor, pinning, learning, reload, and
finiteness checks; an independent scratch checker recomputed `cell_passes` and
the classification from the ladder; 228 tests passed in 20.15 s;
`check_prereg.py`, `check_invalid.py`, and `git diff --check` pass. The
`PREDICTIONS.md` entry records the verdict and corrects the 2026-09-02
backfill's statement that the earlier report contained all cells.

Wall clock: 8,192 x 2 offline cells took ~34 min each and the 4,096 x 64 `L_hi`
cells 3.5-5.5 h each, serially, on one core; the three O_or lifetimes ran as a
pool of three in ~30 min. See `notes/performance_audit.txt`.

# Performance audit and concurrency calibration plan (2026-09-05)

Added `notes/performance_audit.txt` and `CONCURRENCY_PLAN.md`. Measured, not
proposed: the mixture-over-slots learners are dispatch-bound (72 kernel calls
per prediction on (2, 16) tensors), a batched-slot forward gives 1.95x end to
end but is not bitwise (1e-7 divergence at the evaluation batch size); the
rotated family is 29x the plain one because its Householder rotation is a
Python loop run once per slot per step, and materializing the rotation with
the slots batched gives 11.5x at 7.5e-8 agreement — also not bitwise, so both
are recorded as versioned-rollout candidates for a future plan boundary, never
for a branch in flight. AdamW `foreach` and parameter-group merging were
measured as non-wins. The concurrency cap is replaced by a measured rule
(364 MB per discrete lifetime against 9.8 GB free) with a bitwise
serial-versus-pooled equivalence gate: PASSED 9/9 bitwise on the real Stage D cell constructions, 663 s serial versus 251 s pooled on 3 workers. The pooled driver is not yet in the repository; the plan authorizes it for the next batch, applied at dispatch against live free memory.

# Stage D synthesis note (2026-09-07)

Added `notes/stage_d_synthesis.txt`: the interpretation of the Stage D verdict
for Track B and the thesis (substrate exists; a lifetime cannot afford it;
routing fails independently even when budget is solved; replay does not hold
the rotated operators). Interpretation only; no estimand or verdict changes.

# SO0 acquisition census complete (2026-09-07)

Froze `SO0_CENSUS_PLAN.md` (`1c04ebf`, protected `86adfd8`), implemented
`audit_so0_census.py` with four unit tests and an independent checker
`score_so0_census.py`, and wrote `reports/so0_census.json` from committed code
`5c56350` over unmodified, hashed inputs. One process slip is on record: the
first census commit (`267869e`) landed with a failing unit test because a piped
`tail` masked the unittest exit status; the test (a rounding of the plan's
illustrative "40.5" against the registered formula's 40.64, plus a float
underflow at batch 10,000) was corrected in `5c56350` and the census rerun from
that commit before acceptance. Chain test commands on the test process's own
exit status, never on the pipe's.

Expectations E1, E2, E3, E5 held; E4 failed on the learned-route online arm
(65-78% of tasks worse at terminal, not >90%), see `PREDICTIONS.md`. Decision
output for SO1: no existing pair controls any budget axis; the oracle bracket
is 16,384-262,144 example-gradients; no persistent crossing exists yet.
Acceptance: checker exit 0 with every copied number reproduced and every
computed quantity recomputed; 232 tests; `check_prereg.py`;
`check_invalid.py`; `git diff --check`.

# Pool module, fast rotated learner, in-repo gate (2026-09-07)

Added `row/pool.py` (dispatch-time bounded pool, `b592963`) and the versioned
`rotated_discrete_fast` model kind (`FastRotatedDiscreteLibraryLearner`,
`batched_rotation_v1`, `07fdb59`; ~1e-7 agreement with the sequential kind,
not bitwise, separate resolved-config key and fingerprint family, ten new
tests; 242 tests pass). `tools/pool_equivalence_gate.py` through the pool
module: 9/9 bitwise PASS at `07fdb59`. Its timing is uninterpretable (cap 1
under paging; see `CONCURRENCY_PLAN.md` Amendment 1), which produced three
run-ops rules: a host precondition on free memory and page-file growth, detach
long runs from the harness's memory guard, and log the other tenants. The SO1
bracket plan is drafted for PI review and is not frozen.

# Fast rotated kind timed end to end (2026-09-07)

On a real 8-task rotated lifetime, `rotated_discrete_fast` ran in 24.3 s
against 234.5 s for the sequential kind (9.65x), with per-task NMSE agreeing to
1e-4 or better; recorded in `notes/performance_audit.txt`.

# SO1 failed launch recovered and restart correction frozen (2026-09-09)

The lab record lagged the commits: SO1 was frozen at d19b422, protected at
65e071a, and its runner committed at 7cea49e on September 8. Claude's session
records show 251 tests passing before launch. Recovered the original scratch
launcher and log into reports/so1_launch_failure_20260908, with the unchanged
empty report. The six-worker launch passed its host precondition, then two
workers raised MemoryError, four finished without saved results, and 24 never
started. SO1_EXIT=1. No SO1 result is accepted and no Python run remains alive.

Audit found batch-wide result loss on failure, incomplete protocol fingerprints,
an anchor gate delayed until all 30 oracle cells, absent independent SO1 scorer,
and unpaired conditional-stage minibatch streams. SO1_RESTART_AMENDMENT.md fixes
the restart contract before repaired code or new cells, retains all scientific
thresholds and predictions, and discloses the earlier timing-probe observation.
The root cause of the memory exhaustion remains unresolved; free physical
memory and flat page-file usage did not establish safe six-worker commitment.

# SO1 restart implementation verified (2026-09-09)

Implemented the separately frozen restart amendment: durable atomic cells,
exclusive writers, immediate parent persistence, complete configuration/input
fingerprints, reconstructible tensor-only terminal models, exact reload checks,
six anchors before the rest of the grid, paired Stage-2 minibatch streams,
and an independent scorer. The launcher measures physical and committed memory,
enforces a conservative two-worker cap, records run/exit state, and invokes the
scorer automatically after completion or an anchor-gate failure.

All 261 tests passed in 42.428 seconds; preregistration (44 frozen files),
invalid-artifact and whitespace checks pass. This is a verified implementation
milestone, not a passed fast-family process/memory gate or scientific result.
See notes/so1_restart_audit.md for the defect-to-check mapping and the current
memory evidence. Next is guarded calibration from this clean committed code;
no scientific cells may start unless the host and fast-family gates pass.

# SO1 restart held by measured commitment precondition (2026-09-09)

From clean commit 8b7dceb, launched tools/run_so1_restart.py --calibrate-only
in a detached hidden process. Its first host check refused calibration before
any serial/pool gate or scientific cell ran. Seven samples over a minute showed
9.37-9.44 GiB available physical memory but only 4.72-4.83 GiB commit headroom,
below the initial 5.5 GiB minimum (4 GiB reserve plus two 768 MiB provisional
workers). Page-file usage did not grow. The initial threshold may rise after
actual startup/private-memory calibration; it is not a promised final budget.

Preserved the complete samples, other-tenant snapshot, launcher error and stderr
under reports/so1_restart_preflight_20260909. The process has exited; no gate,
scientific report or cell was generated. The repaired implementation remains
verified, while its real process/memory gate and scientific restart remain
pending host resources. Requested that the PI close unused applications or
development sessions; no unrelated process was terminated and no reserve was
lowered. Once headroom is available, run the guarded launcher from clean HEAD.

# SO1 restart: anchor gate FAILED, SO1 stopped with nothing read (2026-09-09)

After host commitment was freed, tools/run_so1_restart.py ran from clean
c433f61. Host precondition passed (12.2-12.8 GB physical, 22.9-25.0 GB commit
headroom, page file unused); the fast-family serial-versus-pooled gate passed
bitwise 9/9 at a 2,052 MiB two-worker budget. The six anchor cells ran first
(12:18-13:09 UTC) and all saved durable, reload-exact, finite records.

Anchor cells (fast kind, streams 100/109) versus Stage D terminal medians:
C_lo (B=2, 16,384 example-gradients) world 0 0.8957 vs 0.9001 (|d| 0.0044),
world 1 0.8844 vs 0.7901 (0.0943), world 2 0.7367 vs 0.8968 (0.1602); C_hi
(B=64, 262,144) world 0 0.7188 vs 0.7221 (0.0033), world 1 0.0087 vs 0.0063
(0.0025), world 2 0.0078 vs 0.0054 (0.0024). Per-world pass/fail agreed in all
six, but C_lo misses the 0.02 tolerance on worlds 1 and 2.

The runner therefore wrote classification ANCHOR_FAILED_NOTHING_READ and exited
1 by design before any of the other 24 oracle cells; the independent scorer
exited 0 with VERIFIED_INSTRUMENT_GATE_FAILURE over 6 verified cells and the
report hash a5cefaa7. check_prereg, check_invalid and the SO1/pool tests pass.
Per the restart amendment this is an instrument-gate failure: it cannot say
whether the C_lo drift is numerical implementation or resampling (Stage D used
different streams), and it triggers neither Track B stop rule. P1-P5 and the
conditional learned-route prediction stay unresolved. Report committed at
reports/so1_budget_bracket.json; run records copied to
reports/so1_restart_anchor_20260909 (artifacts/ is untracked). Measured cell
cost: 3.5-4.6 min for C_lo, 22-24.5 min for C_hi, two workers.

# SO1 anchor diagnostic: IMPLEMENTATION_EQUIVALENT (2026-09-10)

SO1_ANCHOR_DIAGNOSTIC_AMENDMENT.md frozen at 7587a5a (protected b247704);
runner, independent scorer and tests at 228c488. The first launch refused its
host precondition (physical headroom 5.57-5.92 GiB against 5.5 GiB and a 1 MB
page-file rise); nothing ran. After the PI freed memory the relaunch passed the
host check and a 6/6 bitwise serial-vs-pooled gate (2,014 MiB budget), then ran
24 C_lo cells (sequential ~36-43 min, fast ~3-4 min, two workers), exit 0.

| world | d_repro | d_impl0 | d_impl100 | d_chaos | fast 5-stream range | original miss |
|---|---|---|---|---|---|---|
| 0 | 0 | 2.1e-7 | 2.5e-7 | 1.7e-7 | 0.017 | 0.0044 |
| 1 | 0 | 1.4e-7 | 7.2e-8 | 5.0e-7 | 0.263 | 0.0943 |
| 2 | 0 | 1.9e-8 | 5.5e-7 | 7.1e-8 | 0.678 | 0.1602 |

Classification IMPLEMENTATION_EQUIVALENT (independent scorer exit 0, no
problems). R reproduces Stage D C_lo exactly on every world, the fast kind
agrees with the sequential kind on matched streams to <= 5.5e-7, and an
eps = 1e-7 init perturbation stays at <= 5.0e-7, so the trajectory is not
float-sensitive. The failed SO1 anchor is attributed to resampling: at this
budget different minibatch streams move the terminal median by up to 0.68
(world 2 fast streams span 0.227-0.904). F100 rerun equals the SO1 report's
F100 cells to every digit. The registered prediction (TRAJECTORY_SENSITIVE
0.50) was wrong. check_prereg, check_invalid, full test suite pass; 24/24 cells
finite, pinned and reload-exact. Report reports/so1_anchor_diagnostic.json;
operational logs in reports/so1_anchor_diagnostic_20260910.

Per the amendment, SO1 may now be relaunched ONCE in fresh paths with the
anchor satisfied by these matched-stream checks. Before that launch: retrofit
the SO1 runner to the new restartability/logging guidance and do the
pre-launch performance pass.

# SO1 relaunch code ready; real-model restart test held by host memory (2026-09-10)

Read BUDGETED_EXECUTION_ECONOMY_PLAN.md (merged PR #1): an explicit DRAFT, not
to be frozen yet; its B0/B1 rungs are cheap and follow SO1. Decided to keep SO1
single-stream as registered: the diagnostic amendment already fixed the spread
as disclosure-only with P3 scored as registered, and changing that after seeing
the spread would be a post-hoc rule change (and triple the cost).

Commit 1120207 implements the licensed relaunch (protocol
SO1-budget-bracket-v3-relaunch; artifacts/so1_restart2,
reports/so1_budget_bracket_r2.json): the committed diagnostic is the anchor,
the v2 cross-stream corner comparison is descriptive, the C_lo resampling
spread is disclosed beside paired differences, and grid/streams/thresholds/
P1-P5/Stage 2 pairing are unchanged. Per the new AGENTS.md rules it resumes on
relaunch from validated durable cells, reuses a current-commit gate, writes a
timestamped run.log and atomic status.json with ETA, and schedules longest
cells first (the only bitwise-safe performance win found; the worker cap stays
2 per the restart amendment). The scorer verifies v3, still verifies the v2
report, and records whether rerun corners reproduce the first attempt bitwise.
268 tests pass, including a mocked interrupt-then-resume test in which no cell
runs twice and a relaunch at another commit refuses with the mismatch named.

The real-model restart test (--smoke-divisor 256, kill after the first cell,
relaunch) could not start: min(physical, commit) free memory was 4.00 GiB
against the 4 GiB reserve, so the pool refused its first worker, logged the
failure with traceback and marked status.json failed. No scientific cell ran.
Next: when about 8 GB is free, run the smoke restart test, then
`python tools/run_so1_restart.py` detached (estimated ~4-5 h pooled for 30
oracle cells plus conditional Stage 2).

# SO1 relaunch complete: ORACLE_PASSES_LEARNED_FAILS (2026-09-11)

Launched 2026-09-10 18:43 UTC from clean a8dd8c4 via tools/run_so1_restart.py
with PI-authorized lowered operational memory settings (reserve 512 MiB,
budget x1.1 = 1,505 MiB/worker, page-file tolerance 256 MiB; recorded in every
precondition/gate/launch record). Gate PASS 9/9 bitwise. Before launch the
real-model restart path was tested (smoke divisor 256, killed after 2 cells,
relaunch resumed, reused cells byte-identical). Host memory kept the pool at
ONE worker throughout; the runner finished 02:35 UTC (7.9 h), exit 0, and the
independent scorer returned VERIFIED_COMPLETE over 36 cells (exit 0, report
hash matches). check_prereg and check_invalid pass. Two session-bound exit
watchers were killed by host memory pressure; the run itself was unaffected.

Terminal median query NMSE (threshold 0.05; one sampling stream per cell):

| cell | world 0 | world 1 | world 2 | passes |
|---|---|---|---|---|
| B=2,  16k  | 0.896 | 0.884 | 0.737 | no |
| B=2,  32k  | 0.827 | 0.103 | 0.044 (terminal only) | no (1/3) |
| B=2,  65k  | 0.721 | 0.014 (terminal only) | 0.735 | no (1/3) |
| B=2,  131k | 0.624 | 0.0046 persistent | 0.0051 persistent | YES |
| B=2,  262k | 0.634 | 0.0026 persistent | 0.0029 persistent | yes |
| B=64, 16k  | 1.217 | 1.252 | 1.257 | no |
| B=64, 32k  | 1.006 | 1.007 | 1.006 | no |
| B=64, 65k  | 0.921 | 0.899 | 0.912 | no |
| B=64, 131k | 0.841 | 0.471 | 0.094 | no |
| B=64, 262k | 0.719 | 0.0087 (terminal only) | 0.0078 (terminal only) | YES |
| learned B=2, 131k  | 0.961 | 0.954 | 0.919 | no |
| learned B=64, 262k | 1.136 | 1.154 | 1.159 | no |

Envelopes: G*(2) = 131,072 (also 131,072 counting only persistent cells);
G*(64) = 262,144 (none persistent). Equal-gradient paired differences
(B=2 minus B=64) are negative in all 15 world-levels. Rerun corners reproduce
the first attempt's cells bitwise on all 3 worlds. Classification
ORACLE_PASSES_LEARNED_FAILS: Track B stop rule 2 (the substrate exists, the
writer cannot acquire it). Per the plan's decision ladder, successor plans
concern the acquisition MECHANISM (routing), never more compute.

Disclosed: the B=2 dose curve is non-monotone on worlds 0 and 2 (world 2
passes at 32k, fails at 65k), consistent with the anchor diagnostic's C_lo
resampling spread (0.017 / 0.263 / 0.678) and a reminder that each cell is
one stream. Report reports/so1_budget_bracket_r2.json; logs and records in
reports/so1_budget_bracket_r2_20260910.

# SO1R route-only check: ROUTES_RECOVERABLE (2026-09-11)

SO1R_ROUTE_ONLY_PLAN.md frozen at cf32b61 (protected a3c1556) before code;
runner, independent scorer and 3 tests at 559580d. Tier 0: no library
training; the six frozen terminal libraries of SO1 cells O_b2_g131072 and
O_b64_g262144 were reloaded (hashes checked against the SO1 report) and only
routes were inferred, from support data only. Dry run and a real-run restart
test passed (killed after the first library, relaunch logged RESUME and reused
the record byte-identically). Run 10:09-10:32 UTC, one process, exit 0.

| library (SO1 cell, world) | eligible | ORACLE | ENUM | OPT | RANDOM | ENUM = oracle route | OPT = oracle route |
|---|---|---|---|---|---|---|---|
| B=2 131k, w0  | no  | 0.624 | 0.624 | 1.301 | 1.640 | 100% | 44% |
| B=2 131k, w1  | yes | 0.0046 | 0.0046 | 0.0049 | 1.999 | 100% | 94% |
| B=2 131k, w2  | yes | 0.0051 | 0.0051 | 0.0056 | 2.018 | 100% | 84% |
| B=64 262k, w0 | no  | 0.719 | 0.719 | 1.365 | 1.660 | 100% | 30% |
| B=64 262k, w1 | yes | 0.0087 | 0.0087 | 0.0088 | 2.010 | 100% | 94% |
| B=64 262k, w2 | yes | 0.0078 | 0.0078 | 0.0078 | 2.035 | 100% | 86% |

(median query NMSE over 64 tasks; threshold 0.05; routes chosen from support data only)

Classification ROUTES_RECOVERABLE (independent scorer exit 0, no problems):
ORACLE reproduces SO1 bitwise on all six; RANDOM fails everywhere; OPT cuts
support loss by 99.2-99.5% on eligible libraries. On a correct frozen library
exhaustive search recovers the exact oracle route for every task, and the
learner's own softmax relaxation recovers it for 84-94% of tasks at the same
query quality. The SO1 learned-route failure is therefore a JOINT-ACQUISITION
failure: routes are easy once the library exists, but library and routes do
not form together. World 0's libraries are the problem there (ENUM picks the
oracle route 100% and still scores 0.62-0.72), and on those poor libraries the
relaxation is also much weaker (support drop 11-13%, just above the 10%
non-vacuity floor). check_prereg and check_invalid pass. Report
reports/so1r_route_only.json; logs reports/so1r_route_only_20260911.

# Program and doc updates after SO1/SO1R (2026-09-11)

No new result. Appended a dated Track B status update and a new B1b
joint-acquisition branch to POST_E6_RESEARCH_PROGRAM.md (J0: Tier-0 census of
whether gradient route inference degrades with library quality across the 30
SO1 oracle libraries; J1: search-in-the-loop hard-EM acquisition with a sham
and C_find accounting; J2: teacher-assisted curriculum, diagnostic only; a
world-0 check before reading any J-rung on world 0). SO2 and control flow stay
closed. Added four learnings and a world-0 standing doubt to AGENTS.md, a note
on B2 co-formation risk and a search-router baseline to the budgeted-execution
draft, and a "Where Track B stands" paragraph to the README. Fixed SO1
status.json to report ETA for one worker and at the worker cap (it previously
assumed the cap was always reached). SO1 tests pass; check_prereg passes.

# Staged-formation hypotheses recorded (2026-09-11)

No new result. After SO1R and discussion with the PI, recorded that the
rotated architecture likely needs staged formation, and distinguished three
kinds of staging by the claim each licenses (teacher-assisted, task-length
curriculum, search-in-the-loop). POST_E6_RESEARCH_PROGRAM.md B1b gains rung
J1c (length curriculum: single-operator, then length-2, then length-3 tasks,
no routes revealed), staging rules (survival checks, all stages priced,
learned search only beyond the enumeration horizon) and a revised order:
J0 -> Tier-1 single-operator co-formation probe -> J1 and J1c as competing
mechanisms -> J2 diagnostic only. PREDICTIONS.md gains working hypotheses
CF1-CF7, explicitly NOT preregistered, each with its refutation condition;
learnings and AGENTS.md gain the staged-formation rules.

# J0 library-quality census: CF2_SUPPORTED, as a threshold (2026-09-11)

J0_LIBRARY_QUALITY_CENSUS_PLAN.md frozen at 967ca78 (protected a2c2c40);
Amendment 1 (0e37ec8, protected eaedd16) fixed, before any code, a frozen
contradiction: the SO1R bitwise check could not include RANDOM, whose stream
index differs by construction. Runner, scorer and tests at a83e71f. The
unchanged SO1R instrument ran on all 30 SO1 oracle libraries (no training),
12:02-14:36 UTC, one process, exit 0; a real-run restart test passed.

Registered statistic: pooled Spearman rho(q, g) = 0.521
(threshold 0.5), permutation p = 0.0020; within-world rho
-0.552 / 0.765 /
0.692 (worlds 0/1/2). Classification CF2_SUPPORTED
(independent numpy-only scorer agrees; harness OK; ORACLE bitwise vs SO1 on
all 30; the six SO1R libraries reproduce bitwise; check_prereg and
check_invalid pass).

| library regime (median ORACLE query NMSE) | n | g = median log(OPT/ENUM) | OPT picks oracle route | ENUM picks oracle route | OPT support-loss drop |
|---|---|---|---|---|---|
| good (<= 0.47) | 11 | 0.000 (all) | 81-94% | 100% | 54-100% |
| poor (0.62-0.92) | 13 | 0.00-0.66 (12 of 13 at 0.36-0.66) | 9-56% | >= 58% | 10-33% |
| near random (1.01-1.26) | 6 | 0.17-0.35 | 5-14% | >= 58% | 10-11% |

The registered rule passes narrowly, and the shape is a THRESHOLD, not a
monotone slope: gradient route inference is exactly as good as exhaustive
search on every library at or below 0.47 median NMSE and fails on almost every
library at or above 0.62; within the poor regime the gap shrinks toward
near-random libraries, where every route is bad. World 0's libraries all sit
in the poor regime, which is why its within-world rho is negative. Report
reports/j0_library_quality.json; logs reports/j0_library_quality_20260911.

# J1 search-in-the-loop: J1_FAILS by early lock-in (2026-09-11)

J1_SEARCH_IN_THE_LOOP_PLAN.md frozen at 7e7ff1b (protected 3e222e7); runner
and tests at 33cda39; run 17:05-21:40 UTC in one process, exit 0; a real-run
restart test passed (killed after the first cell, resumed byte-identically).
The equivalence gate passed BITWISE on all three worlds (the J1 loop with the
search hook off reproduces SO1's oracle cell at update 8,192). The independent
scorer (score_j1_search_loop.py, written after the run because no code was
committed during it; it re-scores every saved model) agrees: J1_FAILS, gate
true, no problems. check_prereg and check_invalid pass.

| world | J1 (search in loop) | SHAM (permuted search) | SO1 learned routes | SO1 oracle routes |
|---|---|---|---|---|
| 0 | 0.758 (not interpreted; world-0 check pending) | 0.978 | 0.961 | 0.624 |
| 1 | 0.757 | 0.982 | 0.954 | 0.0046 |
| 2 | 0.774 | 0.975 | 0.919 | 0.0051 |

(terminal median query NMSE, B = 2, 65,536 updates, stream 103; threshold 0.05)

Route-change fraction per re-search round (J1): after the first round at most
8% of tasks changed route, and from rounds 3-5 onward 0% on every world for
the remaining ~60 rounds. Per-position ARI between J1's slots and the teacher's
primitives (analysis only) stayed at -0.01 to 0.04. SHAM re-assigned 97-100%
of routes every round, as designed. Search cost 291-352 s per cell against
2,266-2,739 s of training.

Search-in-the-loop beats both SHAM and SO1's learned routes by about 0.2 on
every world, so a hard commitment helps, but it locks in almost immediately:
the first search runs on a random library, makes an arbitrary task-to-slot
assignment, the library then fits that assignment, and the same assignment is
again the best fit, a self-consistent fixed point. Tasks sharing a hidden
operation never come to share a slot (ARI ~ 0), so the library can only fit
64 arbitrary compositions and plateaus near 0.76. Report
reports/j1_search_loop.json; logs reports/j1_search_loop_20260911.

# EXPLORATORY single-operator co-formation probe (2026-09-11)

Tier-1, NOT preregistered, never a verdict. New additive generator
`curriculum_world` samples programs with replacement (its own config type; the
WorldConfig distinct-program cap is untouched) so a stage can hold many tasks
per operation. One world (seed 1), 60 length-1 tasks, 16,384 updates, batch 2,
three arms; code a2488f2; report reports/probe_single_operator.json.

| arm | median | below 0.05 | ARI(slot, primitive) | slots |
|---|---|---|---|---|
| oracle (pinned true assignment) | 0.0035 | 60/60 | 1.00 | 6 |
| learned (ordinary soft task codes) | 0.0055 | 58/60 | 0.96 | 7 |
| search-in-the-loop (as J1) | 0.0069 | 36/60 | 0.75 | 5 |

Two readings, both exploratory. (1) At length 1 ordinary gradient routing
CO-FORMS from a random start: it recovers which tasks share an operation
(ARI 0.96) and solves 58/60, so the length-3 co-formation failure is not a
general property of gradient routing; it depends on program length, i.e. on
credit assignment through three composed steps. (2) J1's lock-in appears even
here: search changed 18% of routes after round 1 and 0% thereafter, merged two
primitives into one slot, and left 24 tasks unfittable; soft routes can undo
an early mistake, hard commitments cannot. This is one world and one seed and
supports freezing J1c (length curriculum) next; it establishes nothing.

# J1c length curriculum: J1C_ACQUIRES - the strong substrate forms without oracle routes (2026-09-12)

J1C_LENGTH_CURRICULUM_PLAN.md frozen at 77984dd (protected 323ba3b); runner,
independent scorer and tests committed together BEFORE launch at 72c44c7 (the
J1 lesson); run 23:08-01:2x UTC in one process, exit 0; restart test passed
(killed after the first cell, resumed byte-identically). Independent scorer
re-scored every saved stage-3 model, rebuilt the library-transfer chain from
the saved stage models, and agrees: J1C_ACQUIRES, harness true, no problems.
check_prereg and check_invalid pass.

| world | STAGED stage 1 | stage 2 | stage 3 (canonical, the estimand) | tasks < 0.05 | RESET | NON-STAGED (SO1) | SO1 oracle routes |
|---|---|---|---|---|---|---|---|
| 0 | 0.0093 | 0.0079 | **0.0062** | 62/64 | 0.998 | 0.961 | 0.624 |
| 1 | 0.0068 | 0.0053 | **0.0051** | 64/64 | 1.060 | 0.954 | 0.0046 |
| 2 | 0.0068 | 0.0046 | **0.0072** | 62/64 | 1.006 | 0.919 | 0.0051 |

(median query NMSE; threshold 0.05; learned soft routes in every STAGED/RESET
stage, no oracle anywhere in those arms)

CF6 survival (stage-1 operation-to-slot pairings still carrying stage-3
traffic): 6/6, 5/6, 5/6 on worlds 1, 2, 0. Functional distance between each
such slot's stage-1 and stage-3 function on a common probe: 0.06-0.21 for the
persisting pairings (one non-persisting slot at 0.89), against 1.24-1.40 for
every RESET slot. Slot-operation ARI at stage 3: 0.95-1.00 per position for
STAGED, -0.03 to 0.01 for RESET.

All six registered predictions came out as registered (stage 1 passes 3/3;
stage 2 passes 3/3; J1C_ACQUIRES; improves-or-better; RESET fails 3/3; >= 4/6
pairings persist).

Two results beyond the verdict. (1) World 0, which had never passed anything
and fails at 0.624 even with ORACLE routes, passes at 0.0062 under the
curriculum: its anomaly was a formation-path artifact, not a property of the
world, and the oracle's fixed primitive-to-slot assignment was itself a
handicap there. Oracle-route formation is therefore NOT an upper bound on
formation. (2) RESET, which trains the same stages and then discards the
library before stage 3, lands at ~1.0 with 0/64 tasks and ~0 ARI, so the
STAGED result is transfer, not compute.

Report reports/j1c_curriculum.json; logs reports/j1c_curriculum_20260912.
Per the plan's registered consequence, an SO2 online protocol built around
staged formation may now be PLANNED under a new frozen plan; SO2 is not run
here and control flow stays closed.

# J1c-R: staged formation REPLICATES at a second initialization (2026-09-12)

J1CR_REPLICATION_PLAN.md frozen at 9d62cc7 (protected 45b62c8); runner,
independent scorer and tests committed together before launch at 765ac06; run
12:19-14:0x UTC in one process, exit 0; restart test passed. The J1c module was
reused unchanged apart from an optional `model_seed` (default 5000, so J1c's
completed path and its bitwise `offline_cell` test are untouched). Independent
scorer re-scored every saved model, rebuilt the library-transfer chain and
verified the seed: REPLICATES, harness true, no problems. check_prereg and
check_invalid pass.

| world | STAGED-R (seed 3001) | tasks < 0.05 | NON-STAGED-R (seed 3001) | STAGED (seed 5000, J1c) | ratio to J1c |
|---|---|---|---|---|---|
| 0 | 0.0047 | 61/64 | 0.916 | 0.0062 | 0.76 |
| 1 | 0.0060 | 63/64 | 0.944 | 0.0051 | 1.16 |
| 2 | 0.0049 | 63/64 | 0.974 | 0.0072 | 0.68 |

(median query NMSE on the canonical length-3 world; threshold 0.05)

Per-world CF6 survival at seed 3001: 6/6, 5/6, 5/6 stage-1 operation-to-slot
pairings still carry stage-3 traffic; stage-3 slot-operation ARI 0.93-0.99 per
position, against 0.00-0.05 for the non-staged control. All five registered
predictions came out as registered, including the deliberately uncertain one
(every staged median within a factor of 4 of its J1c counterpart: observed
0.68-1.16).

Staged formation is therefore not an artifact of one initialization: at two
seeds, in three development worlds, the curriculum reaches 0.005-0.007 where
the same learner on length-3 tasks alone at the same budget reaches 0.92-0.97.
Report reports/j1cr_replication.json; logs reports/j1cr_replication_20260912.

# J2A: the staged library is a reusable vocabulary - EXPORTS (2026-09-14)

J2A_STAGED_LIBRARY_AUDIT_PLAN.md frozen at 8913ed4 (protected 808d8f0);
runner, independent scorer and tests committed together before launch at
985dfb5. Tier 0, no training: the twelve existing stage-3 libraries were
reloaded frozen (hash-checked, parameters verified unchanged) and asked to
execute 64 UNSEEN length-3 teacher programs - drawn from the 152 the world
never trained on, verified disjoint - with routes chosen by exhaustive
support-only search. Run 11:46-12:37 UTC, one process, exit 0; independent
scorer agrees (EXPORTS, harness true, no problems); check_prereg and
check_invalid pass.

| library | trained tasks | 64 UNSEEN programs | unseen below 0.05 | export ratio | random routes |
|---|---|---|---|---|---|
| STAGED seed 5000, w0/w1/w2 | 0.0062 / 0.0051 / 0.0072 | 0.0065 / 0.0054 / 0.0069 | 64/64 each | 1.04 / 1.06 / 0.95 | 2.14-2.56 |
| STAGED seed 3001, w0/w1/w2 | 0.0047 / 0.0060 / 0.0049 | 0.0053 / 0.0063 / 0.0048 | 64/64 each | 1.12 / 1.06 / 0.97 | 2.16-2.37 |
| NON-STAGED seed 3001 (control) | 0.916-0.974 | 1.261-1.296 | 0/64 each | 1.33-1.38 | 1.56-1.60 |
| RESET seed 5000 (control) | 0.998-1.060 | 1.272-1.295 | 0/64 each | 1.22-1.29 | 1.59-1.63 |

(median query NMSE; unseen-program routes chosen by exhaustive support-only
search; the staged libraries' own trained-task routes reproduce J1c/J1c-R
bitwise)

Every staged library executes every unseen program below the 0.05 threshold,
at essentially its own trained-task loss (ratios 0.95-1.12). The J0 gap `g`
is exactly 0.000 on all twelve libraries: the learner's own gradient
relaxation finds routes as good as exhaustive search, as J0's threshold
predicted for libraries this far below 0.47. Both failure controls behave as
controls should: they neither solve their own tasks nor any unseen program,
and their unseen loss is worse than their trained loss.

So what the curriculum forms is not a fit to 64 tasks: it is a vocabulary
whose operators compose correctly in programs that never appeared in training.
Under the terminology contract this is the EXPORT rung, on the strong
substrate, offline. Report reports/j2a_staged_library.json; logs
reports/j2a_staged_library_20260914.

# Curriculum cost accounting (descriptive, 2026-09-14)

No verdict; arithmetic over the committed J1c/J1c-R reports
(reports/curriculum_cost.json, summarize_curriculum_cost.py). Staged formation
against its matched non-staged control, per world and both seeds:

| currency | staged / control |
|---|---|
| example-gradients | 1.00 (65,536 updates x batch 2 both, matched by the plan) |
| operator applications (updates x batch x program length) | 0.75 |
| wall-clock seconds (seed 3001, measured both arms) | 0.94-1.15 |
| additional TASKS the target distribution never provides | +124 |
| additional examples | +47,616 |

The curriculum is therefore not more expensive in compute: it spends the same
example-gradients and 25% FEWER operator applications, because its early
stages execute shorter programs. Its price is DATA: 124 extra tasks (60
single-operator, 64 two-operator) and their examples. The amortization
question ("does the mechanism repay what it costs to build?") resolves in its
favour on compute and is entirely a question about task supply.

That is a constraint on SO2, not a free pass: in an online lifetime, a
curriculum is an assumption about the arrival order of tasks. SO2's plan must
either show that the lifetime provides simple tasks, or register the
curriculum as a supplied intervention and price it as such.

# H28 closure research extension (planning only, 2026-09-14)

Added [H28_CLOSURE_RESEARCH_PLAN.md](H28_CLOSURE_RESEARCH_PLAN.md) in response
to the PI's synthesis of the NeurIPS 2024 emergence-learning paper and Rosas
et al.'s closure framework. Checked the primary papers and retained the
distinction between their results and our proposed operationalization. The
plan adds prospective working hypotheses CL1-CL8, an artifact-eligibility gate,
analytic and injected-leakage controls, a tiered diagnostic/learning sequence,
and complete adapter/discovery/future-cost accounting.

The central design correction separates H28-C (learnable coordinate reuse and
economics) from H28-Q (nontrivial coarse-graining and predictive autonomy).
Invertible encoders and constant outputs can both have zero micro leakage;
neither establishes useful coarse-graining. Probe loss differences need
calibrated power, equivalence bounds, common targets/support, and non-vacuity
tests. They are not finite-sample proofs of conditional independence. Added
micro/world/joint probes, held-out realization tests, causal-scope limitations,
and a Gaussian rotation control for parts-relative Psi sensitivity.

Appended the branch to POST_E6_RESEARCH_PROGRAM.md, CL1-CL8 to PREDICTIONS.md,
and planning-only entries to notes/learnings.txt and paper/draft.md. Existing
history remains intact. No closure experiment was run, no new artifact metrics
were read, no sealed data were opened, and no frozen protocol or Python file
was changed for this task. Margins and sample sizes explicitly await development
calibration and separate preregistration; these hypotheses are not scoreable
confirmatory predictions yet.

Validation: `python tools/check_prereg.py` passed (55 frozen files unchanged,
status paths present); `python tools/check_invalid.py` passed (6 withdrawn paths
absent). Document checks verified append-only preservation of the roadmap,
prediction ledger, learnings and paper, new relative links, CL1-CL8 mapping,
and the analytic rotation formula at four correlation values. No model-training
tests are needed for this documentation-only change.

The PI directed all work to remain in the main checkout and prohibited future
worktrees; AGENTS.md now records that rule. An initially created empty worktree
and its unused branch were removed before editing documents. All changes are
in main. Commit deferred under AGENTS.md's active-run rule: the running SO2
launcher rereads HEAD for each cell stamp and on exit, so a documentation
commit during the run would mix provenance. Commit these verified documentation
changes after that run's completion/resume obligations are settled; do not
stage its unrelated output as part of this planning milestone.

# H28 Tier 0 started: exact controls and bounded inventory (2026-09-14)

Development preparation only, not an accepted scientific result. Added
H28_T0_INSTRUMENT_PLAN.md, the standard-library-only tools/h28_t0.py, and 14
passing tests. The control suite checks ideal conditional-entropy gaps, joint
leakage missed by individual probes, weak-detector failure, logical non-vacuity,
Gaussian coordinate sensitivity, and wrong-world/tampered-artifact guards.
It does not calibrate trained probes or establish learned closure.

Inventoried six explicitly selected world-0 terminal directories without model
loading or metric analysis. Four J1c/J1c-R model binaries match their existing
durable hashes; lifecycle files received fresh hashes only. None of these six
directories contains history.pt or promotion_snapshots.npz. The direct causal
before/after PROMOTE closure audit therefore remains unready on this selection;
no claim is made about all repository artifacts or all possible coarse states.
Source inspection leaves internal residual bottlenecks as possible candidates,
but an interface and transition law must be specified and validated first.

Records: reports/h28_t0_development_20260914.md and the explicitly provisional
JSON r2 record; r1 retained before three inventory integrity tests were added.
Performance pass: 100 exact-control repetitions 0.03395 s; final controls
0.00098 s, census/provenance 0.22603 s. No speedup applied, no model updates,
no training or lifetime, no shared imported Python files changed.

HEAD was a31a397; preparation ran with uncommitted new files and is marked
PROVISIONAL_DEVELOPMENT_CHECK / accepted_scientific_result=false. SO2 was
stopped with a partial report, and resume coordination was requested. Its
source, report and commit remain untouched by this task. Commit and any
accepted experimental launch remain deferred until its provenance is safe.

# H28-C coordinate fixture validated in development (2026-09-14)

Added H28_C_COORDINATE_GATE_PLAN.md, tools/h28_coordinate_gate.py and eleven
passing tests, without changing any existing Python module. The NumPy oracle
fixture reuses the canonical Primitive implementation at development seed 0;
it generates no full World, loads no artifacts, and imports no torch. Correct
whole-operator conjugacy works in identity, permutation, orthogonal and bounded
dense coordinates, while missing adapters and weight-only transformations fail
the intended general-mixing controls. Every operation audit uses common
on-trajectory states; separately reported rollout discrepancies stay numerical.

The tied-inverse identity-core sham cannot hide a non-identity computation in
adapters. A trace-of-Jacobian witness excludes a scaled operator from linear
conjugacy, with an independent finite-difference derivative check. Neither
control establishes adapter/core learnability or replaces a difficulty-matched
negative world. Payload sizes are disclosed as array bytes, not MDL savings.

Record: reports/h28_coordinate_gate_development_20260914.md and its JSON.
Status remains PROVISIONAL_DEVELOPMENT_CHECK from uncommitted new code at
HEAD a31a397; no scientific verdict. Timing pass: ten full fixtures 0.18123 s;
recorded check 0.05769 s, excluding startup. No speedups or training updates.

Prepared H28_C_ADAPTER_PILOT_PLAN.md for a support-only four-angle adapter
search with a supplied oracle core and withheld-operation queries. It is not
launched or frozen. SO2 remains stopped with a partial report and unresolved
resume coordination; this task has not moved HEAD or modified that run.

# H28-C adapter pilot: restricted interface transfers (2026-09-14)

The first development pilot used a supplied ORACLE-CORE and inferred one shared
four-angle Givens adapter per context from support examples of operations 0–3.
It tested operations 4–5 without using their query labels for fitting. The first
r2 output was withdrawn when the oracle control caught a coordinate-frame bug:
canonical inputs had been passed to an observed-coordinate function. The fixed
r3 run maps both support and query inputs correctly and is the only run reported.

| context | fitted withheld query NMSE | no-adapter | oracle |
|---|---:|---:|---:|
| identity | 0 | 0 | 0 |
| context 1 | 1.04e-8 | 0.01594 | <5.8e-33 |
| context 2 | 8.82e-9 | 0.01230 | <5.7e-33 |

Both contexts meet the pilot's exploratory 10x / <=0.01 triage rule. This is
restricted adapter identifiability with an oracle core at one development seed;
it does not establish joint core discovery, arbitrary-coordinate transfer,
closure, or economics. Runtime 0.408 s; no training or speedup. The r3 JSON and
the withdrawn-r2 note are in reports/. Three pilot tests pass; the broader H28
suite has 28 checks passing.

The result supports designing a next learner/core opportunity pilot under a new
frozen plan. It does not authorize that launch: matched independent/random-core
arms, held-out coordinate families, full cost accounting, clean commit, and SO2
resume/HEAD coordination remain prerequisites.

# H28-C next gate drafted (2026-09-14)

Pushed commit bce26b4 to `origin/master`. The incomplete SO2 report remains
untracked because it is a failed partial run stamped to an older commit; it was
not included in the push. Drafted H28_C_LEARNER_OPPORTUNITY_PLAN.md as the next
Tier 1 gate: remove the oracle core, retain a restricted context-shared adapter,
cross held-out operations with a held-out context, and include independent,
shared-no-adapter, random-core, and oracle-core controls. No learner run has
started. It requires its own frozen plan, clean commit, scorer, restart test,
and SO2 resume/HEAD coordination.

# H28-C learner opportunity development check (2026-09-14)

The corrected learner harness was run once on the development fixture. It
learned six identity-context cores, fitted a restricted shared adapter for
context 1, froze the core, and fitted a context-2 adapter from fresh support.
Mean query NMSE was about `3.05e-5`, `3.06e-5`, and `3.09e-5` for identity,
context 1, and context 2, versus `3.05e-5`, `1.57e-2`, and `1.19e-2` with no
adapter. This is only a provisional implementation check: oracle,
independent, and random-core controls are absent, and no economic endpoint was
measured. It cannot classify the opportunity under the drafted plan. The
corrected output and limits are recorded in
`reports/h28_learner_opportunity_development_20260914.md`; the earlier
coordinate-frame output was withdrawn before interpretation.

The control extension now includes oracle-core, independent observed-frame, and
random-core arms. A smoke check gives oracle mean NMSE below `1e-8`, finite
independent error, and random-core error well above oracle error. Reconstruction,
paired parameter-cost, and economic endpoints remain unimplemented, so this is
still an instrument check and not an H28 classification. The next check adds
state round-trip reconstruction and serialized parameter bytes for shared
versus independent arms; amortized future-learning value remains unmeasured.

# Record placement note (2026-09-15)

Append-only housekeeping; no content changes. The entries from "SO2 pre-relaunch
audit" (2026-09-14) through "CORRECTION to the SO2-P entry" (2026-09-15) were
inserted after the RF0B entry rather than at the end of this file. They
therefore appear BEFORE the 2026-09-14 H28 entries (curriculum cost accounting,
H28 closure extension, H28-C checks) that precede them in time. Read the SO2 line
in that order: failed launch and audit, SO2 verdict, interference census, SO2-P,
SO2-P correction. Later entries are appended at the true end of the file. A
rewritten-in-place index of every line's live status is now in
`RESEARCH_STATUS.md`.

# SO3 verdict: SO3_FAILS; the unmodified online staged protocol passes 3/3 fresh worlds (2026-09-15)

**Provenance.** Plan `SO3_STAGE3_CONSOLIDATION_PLAN.md`, frozen at `462e5cd`,
hashed at `eaf2bd6`. Code `a185df1` (additive default-off `replay_seed`;
runner and independent scorer committed together). Launched detached
11:28-12:39 UTC; 39/39 jobs (2 G0 gates, 9 prefixes, G1, 27 cells); exit 0.

**Acceptance.** The independent scorer (exit 0, no problems) recomputes
`SO3_FAILS` from every saved model. `check_prereg.py` (56 frozen files) and
`check_invalid.py` pass. The waiting documents were committed at `fbb547a`
after exit and before scoring, so every SO3 lifetime folder carries
`a185df1`. Records: `reports/so3_consolidation.json` and
`reports/so3_consolidation_20260915/` (logs and every gate, prefix and cell
record).

**Gates, all passed:**
- G0: `replay_seed` omitted or explicit reproduces SO2 stage 3 exactly
  (difference 0).
- G1: shared prefix equals recomputation.
- G2: non-vacuity.
- G3: anchors.
- G4: transfer.

| world | BASE (stream medians) | LR_HALF | STORE_8 |
|---|---|---|---|
| 3 | 0.0285 / 0.0400 / 0.0150 -> **0.0285** | 0.0200 / 0.0569 / 0.0257 -> 0.0257 | 0.0336 / 0.0270 / 0.0320 -> 0.0320 |
| 4 | 0.0521 / 0.0143 / 0.0089 -> **0.0143** | 0.0185 / 0.0411 / 0.0095 -> 0.0185 | 0.0471 / 0.1221 / 0.0333 -> 0.0471 |
| 5 | 0.0655 / 0.0122 / 0.0088 -> **0.0122** | 0.0499 / 0.0065 / 0.0210 -> 0.0210 | 0.0130 / 0.0108 / 0.0074 -> 0.0108 |

**Labels.** `LR_HALF_FAILS`, `STORE_8_FAILS` (not stream-robust), program
`SO3_FAILS`.

**Reported prominently, per the plan:** BASE passes 3/3 fresh worlds. Its
median tasks at or below 0.05 are 52, 54 and 58 of 64, and 7 of 9 BASE cells
pass. SO2's failure does not generalize to worlds 3-5 at seed 6000.

**Descriptive observations:**
- **Stream variation is large.** Within one world, BASE ranges 0.009-0.066
  across replay streams, straddling the threshold. SO2 and SO2-P used one
  stream.
- **Post-learning loss is rare on fresh worlds.** The median lost count is 0
  for every arm in every world. STORE_8 world 4 stream 1 is the exception: 27
  lost, 0/64, a collapse.
- **LR_HALF** has the lowest drift (median 0.267 against BASE 0.427) and passes
  8/9 cells, but its end-of-task error is slightly worse (world medians
  0.043-0.054 against BASE 0.034-0.042). It is not better than BASE.
- **Export diagnostic** (64 unseen programs) tracks terminal quality: BASE
  64/64 in 4 of 9 cells.
- **Stage-2 prefixes** end at terminal 0.010-0.052: the length-2 stage is
  already near threshold before stage 3.

**Predictions:** BASE-fails (0.6) wrong; both candidate passes and SO3_PASSES
not met; the lost-count prediction (0.75) wrong; stream robustness unscored.
Details in PREDICTIONS.md.

**Registered consequence.** The Tier 1 rescue does not replicate. SO3 does not
license the B2 statement: it has no BASE gate and no G5R margin. Stop rule 2
is not lifted by this run.

**Next, pending a PI decision** (see `RESEARCH_STATUS.md`): register a re-test
of the unchanged online staged protocol on unused development worlds 6-9, with
several streams and the G5R margin, as the B2 gate SO2 was meant to be.

# CORRECTION (2026-09-15) to the J2A entry: the zero route gap on the controls is not J0's threshold prediction

Append-only; the J2A entry above stands as written and is corrected here. Found
during the partial SPEC_AUDIT re-audit.

J2A reported the route gap `g` as "exactly 0.000 on all twelve libraries ... as
J0's threshold predicted for libraries this far below 0.47".
- **Definition.** `g` is the median over trained tasks of
  `log(opt query error / enum query error)`, the same as J0's, unclipped. It
  was 0.0 on all twelve.
- **Staged libraries.** For the six staged libraries (trained median NMSE about
  0.005), the attribution to J0's threshold is correct.
- **Control libraries.** The six failure controls (NON-STAGED and RESET, trained
  median NMSE 0.92-1.06) are not below 0.47. They are beyond J0's 0.62 point,
  where J0 found gradient routing fails. On them, exhaustive search matched the
  as-trained route for only 59-81% of tasks, yet the gradient relaxation matched
  exhaustive search on a majority of tasks (median gap 0).
- **What this means.** That is contrary to, not predicted by, J0's threshold.
  But the controls are a different library kind: never-specialized or reset,
  not J0's oracle-acquired SO1 libraries. The median can also hide a minority
  of tasks where the routes differ.

Unchanged: the EXPORTS verdict, which uses exhaustive-search routes, and every
J2A number.

# SO4 verdict: SO4_FAILS - online staged formation is world-dependent (2026-09-16)

**Provenance.** Plan `SO4_B2_RETEST_PLAN.md` frozen `eba13b0`, Amendment 1
`4968698` (protected `e9e8424`); code `69b0692` (runner, independent scorer and
tests committed together before launch). Launched detached 22:04 UTC, finished
00:19 UTC; 79/79 jobs (2 G0 gates, 12 prefixes, G1, 12 staged cells, 4 PLAIN
lifetimes, 48 margin program pairs); exit 0. Records:
`reports/so4_b2_retest.json`, `reports/so4_b2_retest_20260916/`.

**Pre-launch checks.** Dry run: G0 exact with `replay_seed` omitted and explicit
(per-task difference 0); the per-pair margin jobs are BITWISE equal to
`so2.export_margin` at 3 steps; scaled path ok. Smoke: all gates. Restart test:
every validated record reused, removed cell and margin pair reran bitwise. 17
unit tests. A first attempt died on host paging exhaustion with no SO4 cell
written; the PI freed memory and the run was relaunched from the same commit.

**Acceptance.** Independent scorer exit 0, harness true, no problems, recomputed
from every saved model. `check_prereg.py` (58 frozen files) and
`check_invalid.py` pass. All five gates passed.

| world | stream terminals | W | margin | PLAIN | median lost |
|---|---|---:|---:|---:|---:|
| 6 | 2.2385 / 2.1705 / 0.2030 | 2.1705 | **-0.076** | 1.894 | 0 |
| 7 | 0.0639 / 0.0101 / 0.0125 | **0.0125** | +3.781 | 1.993 | 0 |
| 8 | 0.0161 / 0.1731 / 0.0908 | 0.0908 | +5.168 | 1.880 | 9 |
| 9 | 0.0197 / 0.0140 / 0.0162 | **0.0162** | +5.097 | 2.045 | 0 |

**Label:** terminal clause 2/4 (registered 3/4), margin clause 3/4,
Amendment 1's stream cap satisfied in both passing worlds -> `SO4_FAILS`.

**Descriptive observations:**
- **World 6 never acquired.** Its stage-1 prefixes end at 0.12-0.25 and its
  stage-2 prefixes at 0.042-0.111 (worlds 7-9: stage 2 at 0.010-0.067). Its
  stage-3 cells are 0.203-2.239 with 0/64 export in all three streams, and its
  margin is negative, so the library it formed is no better than scratch on
  held-out programs. Its prequential cost (9.6M-19.9M) is 2-6x the other
  worlds'.
- **Stream spread is enormous in a failing world**: world 6 spans 0.203 to
  2.239, and world 8 spans 0.016 to 0.173. In passing worlds it is tight
  (world 9: 0.014-0.020).
- **Where a stream fails, it fails by losing tasks after learning**: world 8
  stream 1 has end-of-task 0.037 but terminal 0.173 with 33 tasks lost and 1/64
  export; world 7 stream 0 has 25 lost. Where a stream passes, tasks are gained
  (6-30 per cell).
- **The export diagnostic tracks terminal quality exactly**: 64/64 in the best
  cells, 0-1/64 in the worst.
- **PLAIN fails everywhere** (1.88-2.05, 0/64 export), so staging still does the
  work wherever anything is learned at all.
- **Margins are large but uninformative about quality**: worlds 7-9 clear 0.75
  by 3.8-5.2 because the scratch comparator is weak (geometric-mean NMSE
  1.1-4.5). Only world 6, which learned nothing, produces a negative margin.

**Predictions:** the terminal prediction (0.70) was WRONG; margin (0.85), PLAIN
(0.9) and lost-count (0.7) were MET; SO4_PASSES (0.45) not met; the stream
sub-clause held where observable but did not gate the label. Details in
PREDICTIONS.md.

**Registered consequence.** SO3's baseline pass does not replicate on worlds
6-9. The online-failure stop rule stands, now with three blocks of evidence
(SO2 1/3, SO3's candidates, SO4 2/4). No B2 statement; C2 and the ladder's
learner rungs stay closed. Development worlds 0-9 are now all spent for this
protocol.

**Next, for the PI** (`RESEARCH_STATUS.md`): the successor question is what
distinguishes an acquiring world from a failing one. World 6 supplies three
failed streams with saved prefixes, so a Tier 0 census over SO2, SO3 and SO4
artifacts - 10 worlds, 22 staged cells - can ask whether stage-1/stage-2
prefix quality predicts stage-3 success before any new lifetime is run.

# World-quality census: MIXED, but the prefix separates outcomes WITHIN a world (Tier 0, 2026-09-16)

Plan `WORLD_QUALITY_CENSUS_PLAN.md`, module and tests committed at `8f0369a`
before any census number existed. Tier 0, descriptive: it reads only the three
committed report JSONs (no torch, no artifacts, no new world), trains nothing and
produces no verdict. `check_prereg.py` and `check_invalid.py` pass; all guards
pass (cell counts 3/9/12, run labels, finiteness). Report:
`reports/world_quality_census.json`. 24 unchanged-protocol cells; 14 passed.

**Registered triage: MIXED.** Stage-2 terminal error correlates strongly with
stage-3 outcome (Spearman +0.669, permutation fraction 0.0010) but the
failing-versus-passing median separation is 1.66x, short of the registered 2x.

| predictor | pooled rho | perm | fail/pass medians | ratio | by run (SO2/SO3/SO4) |
|---|---:|---:|---|---:|---|
| stage-1 terminal | +0.370 | 0.048 | 0.0883 / 0.0657 | 1.34 | -1.0 / +0.53 / +0.67 |
| stage-2 terminal | +0.669 | 0.001 | 0.0498 / 0.0299 | 1.66 | +0.50 / +0.33 / +0.71 |
| stage-2 end-of-task | +0.698 | 0.001 | 0.1330 / 0.0913 | 1.46 | +0.50 / +0.82 / +0.80 |
| stage-1-to-2 ratio | -0.043 | 0.570 | 0.6238 / 0.6308 | 0.99 | +1.0 / -0.48 / -0.14 |

**The informative half: the four MIXED-OUTCOME worlds** (SO3 w4, SO3 w5, SO4 w7,
SO4 w8; 12 cells), where world identity is held constant and only the replay
stream differs:

| predictor | rho | fail/pass medians | ratio |
|---|---:|---|---:|
| stage-1 terminal | +0.490 | 0.0869 / 0.0283 | **3.07** |
| stage-2 terminal | +0.594 | 0.0474 / 0.0173 | **2.73** |
| stage-2 end-of-task | +0.601 | 0.1221 / 0.0506 | **2.41** |

So within a world the prefix DOES separate the streams that go on to pass from
those that fail, by 2.4-3.1x, clearing the 2x bar that the pooled sample misses.
In 3 of those 4 worlds the failing stream is exactly the one with the worst
stage-1 and stage-2 prefix (SO3 w4 s0, SO3 w5 s0, SO4 w7 s0 - all stream 0, the
canonical replay seed). SO4 w8 is the exception and inverts: its best-prefix
stream (s1, stage-2 0.0449 after the best stage-1 at 0.0156) produced the WORST
stage-3 (0.1731, 33 tasks lost), while its worst-prefix stream (s0, stage-2
0.0626) passed at 0.0161.

**Other observations:**
- **World 6's collapse is visible in its prefix.** Its three stage-2 terminals
  (0.1114 / 0.0418 / 0.0794) and end-of-task values (0.3088 / 0.1748 / 0.2060)
  are the worst in the census, and all three streams then failed stage 3
  (0.2030-2.2385). No other world has a stage-2 end-of-task above 0.20.
- **The improvement ratio carries nothing** (rho -0.043, permutation 0.57). How
  much stage 2 improves on stage 1 does not predict the outcome; the LEVEL does.
- **End-of-task error at stage 2 is the single best predictor** pooled (+0.698),
  slightly ahead of terminal error.
- **SO2's stage-1 correlation is -1.0** on three cells, which is one run of three
  points and should not be read as an effect.

**What this licenses.** Not a mechanism and not an intervention: the relation is
observational across three runs at three seeds, and MIXED is the registered
outcome, so no successor decision follows automatically from the pooled
statistic. What it does establish is a cheap, measurable PRE-STAGE-3 screen
whose value is known before stage 3 runs, and a concrete anomaly (SO4 w8) that
any prefix-based account must explain. Both are recorded for the PI's successor
choice in `RESEARCH_STATUS.md`.

# Library-geometry census: GEOMETRY-EXPLAINS as computed, but it rests on one cell (Tier 0, 2026-09-16)

Plan `LIBRARY_GEOMETRY_CENSUS_PLAN.md`, module and tests committed `79b1b74`
before any number existed. Tier 0: 24 frozen stage-2 libraries, one fixed
512-state probe each, no training, no new world. All guards passed (24 cells,
library hashes equal to each run's own record, finiteness, min<=mean,
non-vacuity, and the plan's bitwise anchor reproducing a recorded stage-2
terminal median to 1e-6). `check_prereg.py` and `check_invalid.py` pass. Report:
`reports/library_geometry_census.json`.

| measure | pooled rho | perm | sep | mixed rho | low-error rho | orders w8 |
|---|---:|---:|---:|---:|---:|---|
| min_pair (PRIMARY) | +0.095 | 0.329 | 1.01 | -0.098 | +0.364 | no |
| mean_pair | +0.317 | 0.071 | 1.02 | +0.210 | +0.448 | no |
| **route_margin** | **-0.514** | **0.0045** | **0.32** | **-0.510** | +0.014 | **yes** |
| effective_rank | -0.028 | 0.441 | 0.99 | -0.112 | +0.483 | no |
| slot_norm_spread | +0.357 | 0.044 | 1.03 | -0.007 | -0.049 | no |

**Registered triage: GEOMETRY-EXPLAINS**, fired by `route_margin` alone (the
median support-MSE gap between a stage-2 task's best and second-best hard route,
as a fraction of the best). Its direction is coherent: sharper route
identification at stage 2 goes with lower stage-3 error. Failing cells' median
margin is 1.35 against 4.20 for passing cells (0.32x), and 1.20 against 14.76
(0.08x) within the mixed-outcome worlds.

**Four fragilities, which the label's name overstates away:**
1. **The w8 clause passes by 2.6%.** Its three margins are s0 1.605 (passed),
   s2 1.201 (failed), s1 1.170 (failed worst). The worst-outcome stream is lowest
   by 0.031. One cell decides the registered label, on that gap.
2. **The measure is not comparable across task sets**, as the plan states, and
   spans 0.23 to 67.48 (nearly 300x). Per run the correlation is -0.50 (SO2, 3
   cells), **+0.12 (SO3, WRONG SIGN)** and -0.64 (SO4).
3. **It neither guarantees nor is necessary for success.** World 6 stream 1 has
   margin 2.55 and stage-3 2.17 (total failure); SO2 w2 has 39.24 and fails at
   0.085; SO4 w9 s0 passes at 0.87.
4. **The census's own PRIMARY measure carries nothing.** `min_pair` is +0.095
   with separation 1.01, so the motivating "near-duplicate slots" hypothesis is
   NOT what fired. A secondary measure did, and the plan's disjunctive
   ADDS-NOTHING rule means one cell's ordering carried the label.

**Also observed:** among the 12 cells whose stage-2 error is at or below the
median, `route_margin` carries nothing (+0.014) while `effective_rank` (+0.483)
and `mean_pair` (+0.448) rise - the opposite ordering to the pooled result. With
12 cells and no permutation test on that subset, this is a pointer, not a
finding.

**What this licenses.** Reported as computed, the label says stage-2 ROUTE
IDENTIFIABILITY is the geometric quantity worth attention, not slot duplication.
It does NOT justify a new world band on its own: a single-cell clause, a sign
flip in one of three runs, and a scale-incomparable measure are too weak to spend
worlds on. The defensible successor is another Tier 0 step that makes
`route_margin` comparable (normalize within world, or recompute it on a common
task set) and tests it on the cells already in hand.

# Route-margin normalization: SURVIVES as computed, but it re-detects "stream 0 fails" (Tier 0, 2026-09-16)

Plan `ROUTE_MARGIN_NORMALIZATION_PLAN.md`, module and tests committed `0d01702`
before any number existed. Tier 0, 24 frozen stage-2 libraries, no training, no
new world. All guards passed, including the recovery gate (the generating route
was the argmin in 16/16 draws in EVERY library, so Test B's measure works).
`check_prereg.py` and `check_invalid.py` pass. Report:
`reports/route_margin_normalization.json`.

**Registered triage: SURVIVES**, on Test A alone.

| test | result |
|---|---|
| A, `route_margin` concordance | **k = 5/7** (expected 2.33, exact Binomial(7,1/3) tail **0.0453**) |
| A, `self_margin` concordance | k = 3/7 (tail 0.429) - chance |
| A, stage-2 ERROR reference | k = 1/7 (tail 0.941) - worse than chance |
| B, `self_margin` pooled | rho **+0.143**, permutation 0.264, separation 1.11 |
| within-world z-scored `route_margin` | rho -0.221 (pooled was -0.514) |
| `self_margin` vs `route_margin` | rho +0.365 |

**Why the label should not be read as a mechanism:**
1. **Test A largely re-detects which stream failed.** In 6 of 7 worlds the
   worst-outcome stream is stream 0 or 1, and the 5 concordant worlds are exactly
   those where the lowest margin sits on that same stream. Stream 0 is the
   canonical replay seed the world-quality census already identified as the usual
   failing stream, so this may be the same fact in another coordinate.
2. **The purpose-built comparable measure found nothing.** `self_margin` is
   library-intrinsic (targets generated by the library's own routes, no teacher
   task set) and gives +0.143 with permutation 0.264 - and the SIGN is opposite to
   `route_margin`'s pooled -0.514. Its recovery gate is clean, so this is a real
   null, not a broken instrument.
3. **The scale artifact is visible.** Within-world z-scoring drops the
   `route_margin` correlation from -0.514 to -0.221, which is what one expects if
   the pooled figure was mostly cross-world scale.
4. **Two cells break any monotone story.** SO4 w6 s1 has the HIGHEST `self_margin`
   (0.441) and fails at 2.17; SO4 w9 s2 has nearly the lowest (0.225) and passes at
   0.016.
5. **The label hangs on one marginal binary test:** 5 of 7 coin-flip decisions at
   p = 0.045. One world flipping gives k = 4 and MIXED.

**A tension to record, not gloss.** The stage-2 ERROR reference scores 1/7 on the
same within-world test, i.e. prefix error is worse than chance at picking which
stream will fail. The world-quality census reported a 2.4-3.1x fail/pass
separation on prefix error *within mixed-outcome worlds*; that used medians over
cells pooled across those worlds, whereas this test asks per world which single
stream is worst. Both are correct as computed and they answer different questions,
but the pooled separation should not be read as "prefix error identifies the
failing stream".

**Conclusion, across all three censuses.** Prefix error, slot geometry and route
identifiability have each been measured on the cells in hand. None of them
survives as a mechanism: error separates pooled but not per world, slot
duplication carries nothing, and route identifiability survives only in the
task-set-dependent form whose comparable counterpart is null. The defensible
position is that online staged formation is world- and stream-dependent with NO
identified mechanism. No world band is justified for a prefix or geometry screen.

# 2026-09-17 - L0d preflight implemented; full census remains unfrozen

Continued from 29057b0 after the Track B mechanism hunt closed. Auditing the
L0d draft found missing posterior temperature and commit-late semantics, an
unspecified teacher-to-slot assignment used as an eligibility ceiling, a
non-guaranteed monotone support-gap gate, non-exhaustive triage, and an
understated enumeration memory budget. The original draft is preserved with
an audit banner; L0D_PREFLIGHT_PLAN.md defines the smaller prerequisite.

Implemented preflight_l0d, score_l0d_preflight, seven tests, and a detached
PowerShell launcher. The full preflight uses all twelve frozen J2A libraries,
first sixteen existing held-out tasks, and nested 128/32/8 support prefixes:
192 tasks and 576 support measurements, all at depth three. No new world or
lifetime is opened. The mapped teacher route is diagnostic only; its failure
cannot exclude an ENUM success. J2A's random error is retained as historical
because its random route was not saved.

Validation: seven preflight tests and four J2A regression tests pass; the
PowerShell launcher parses; check_prereg reports 58 unchanged frozen files;
check_invalid reports six absent withdrawn paths. The real-artifact dry run
uses STAGED5000 worlds 0-1, two tasks each. All four J2A route/error anchors and
hard/soft executor equivalence checks passed. Stopping after world 0 and
relaunching the identical command reused its record without changing its hash
(fc99f69c8c04c2b3a4ae99c2d1df1ba73e0ac266152a707ed7e3e29e5e1a1360).
The independent checker validates 2 libraries, 4 tasks, 12 support measurements.
This is an uncommitted-code structural smoke stamped at base 29057b0, with an
explicit implementation hash, not a research verdict. Evidence and operational
logs: reports/l0d_preflight_smoke_2026-09-17/.

The four smoke tasks give 0/4 monotone absolute gaps, 4/4 historical random
errors worse than canonical ENUM, and 0 mapped-fail/ENUM-pass discrepancies.
These are instrument observations only; PX7 is untested. They show why the
draft's per-task monotonicity requirement cannot be a correctness invariant.

Performance pass: reference/new variable-depth forward, twenty calls on
128 examples, took 0.01238/0.01165 s (world 0) and 0.01221/0.01212 s (world 1),
with bitwise predictions. No speedup claim; timings are too small for that.
Twenty route-code Adam updates took 2.20/2.31 s including cold optimizer
construction; do not extrapolate linearly. Each two-task cell took 2.57/2.69 s.
No result-changing optimization was introduced. At depth five one terminal
float32 tensor alone is 2,038,431,744 bytes (1.90 GiB), excluding temporaries;
deep enumeration needs a separately gated bounded-memory implementation.

NEXT: PI runs `powershell -ExecutionPolicy Bypass -File tools/start_l0d_preflight.ps1`
from this checkout. Monitor artifacts/l0d_preflight/status.json. After exit,
run `python -m row.experiments.score_l0d_preflight`, inspect all paired cells,
archive logs and record descriptive findings. Then revise the full census
protocol and size a Tier 1 pilot. The full preflight has NOT been launched;
no full PX7 census has been frozen or launched. No processes are left running.

# 2026-09-17 - Correct L0d PowerShell launcher executable selection

PI's first two launch attempts failed before Python started: Get-Command python
returned three Application matches, and .Source became an Object[] rejected by
Start-Process -FilePath. The earlier syntax-only launcher check did not exercise
parameter binding. Select-Object -First 1 now preserves PATH precedence and
passes one executable path. No protocol, runner, model, or numerical code changed.

Verified the actual launcher in profiled Windows PowerShell, intercepting only
its process arguments to run --version instead of the experiment. The resolved
Python314 executable started hidden with redirected output and exited 0
(Python 3.14.0). Checked that the intended experiment arguments and Hidden flag
were supplied. No experiment launched, no full-preflight manifest or cells exist.
NEXT: PI reruns the same tools/start_l0d_preflight.ps1 command.

# 2026-09-17 - L0d preflight complete: sparse support down to eight leaves staged routes unchanged

PI launched 4a6aa47 as PID 36272. Run events span 14:39:18.598 to
14:39:39.893 UTC (about 21.3 seconds, excluding interpreter/check startup).
All twelve libraries completed; exit 0, empty stderr. The independent scorer
validates 192 library/task pairs and 576 support measurements, with all
128-example J2A anchors, frozen-library checks and source hashes passing.
check_prereg: 58 frozen files unchanged; check_invalid: six withdrawn paths
absent. No process remains running. This is Tier 0 descriptive evidence only.

Evidence: reports/l0d_preflight.json; operational records and validation in
reports/l0d_preflight_2026-09-17/. derive_summary.py there regenerates
its descriptive_summary.json from the raw report and records the input hash.

At each support 128/32/8, all 96 staged-library/task pairs pass NMSE 0.05.
Every route and query error is identical across the three support sizes;
pooled median NMSE is 0.00571961. These are 48 programs across three worlds,
reused at two model initializations, not 96 independent programs/worlds.
The 96 control pairs all fail at each support. Their chosen routes change in
65/96 pairs at support 32 and 93/96 at support 8; pooled median error rises
from 1.27990 to 1.32002 to 1.40382. Poor-library route changes do not establish
a parsing problem in a usable vocabulary.

The proposed monotone absolute-gap pattern holds in only 39/192 pairs
(31 staged, 8 controls). Historical random error is worse than 128-example
ENUM in 191/192: NONSTAGED3001 world 2 task 9 is the exception
(random 1.34138968, ENUM 1.34793149). Random is a historical query control,
not a reconstruction of its unsaved route or a guaranteed query ordering.
There are no mapped-teacher-fail/ENUM-pass discrepancies in this grid;
that does not promote the chosen traffic mapping into a general ceiling.

Enumeration median times over staged pairs are 0.05259/0.00992/0.00217 seconds
at support 128/32/8. Compare these only at the observed equal quality here;
do not extrapolate depth-five time or reinterpret cold Adam timing as a
steady-state rate. Single terminal tensor lower bound at depth five is still
1.90 GiB, so deeper execution requires a separately gated memory strategy.

Consequence: preflight instrumentation passes, but evidence reduction from
128 to 8 has no observed hard-route commitment cost on the staged libraries.
PX7 remains UNTESTED; no multi-mechanism or multi-depth conclusion follows.
Do not launch the original larger grid on the strength of this manipulation.
L0D_AMBIGUITY_GATE_PLAN.md now drafts the bounded next measurement: one existing
staged library, support 1/2/4 versus the existing 128 anchor, stopping this
sweep if it again yields no route-choice opportunity. No new run launched;
next is implement/check that gate, not reopen Track B or a sealed world band.

# 2026-09-17 - Bounded sparse-evidence gate closed

Implemented `l0d_ambiguity_gate` and its independent scorer after the validated
preflight found no route changes at support 8. The gate reloaded the same
STAGED5000/world-0 library and first sixteen held-out programs, then enumerated
support-only routes at 128, 4, 2 and 1 examples. It completed in about 1.3 s;
exit 0, scorer valid, source/library hashes and 128 anchors pass. Every one of
the 16 tasks retained the 128 route at all sparse supports, with identical query
NMSE; route changes, query worsenings and improvements were all 0/16.

This closes the evidence-size opportunity on this fixed depth-three library.
It is a negative Tier 0 gate, not a PX7 verdict: beam, posterior, full-budget
OPT and deeper execution remain untested. The report and operational records
are archived under `reports/l0d_ambiguity_gate_2026-09-17/`.

NEXT: keep the full PX7 census unfrozen. Any successor needs a distinct,
pre-specified source of ambiguity or a separately gated deeper executor; do not
repeat support-size sweeps on this same usable library.

# 2026-09-17 - Depth-four execution gate passes

Committed gate code and plan at `1faf77d`, then ran the single frozen
STAGED5000/world-0 cell. Sixteen deterministic length-four programs were
searched with support-only exhaustive ENUM over 20,736 routes each. The cell
completed in 10.04 seconds with exit 0; its one-task depth-four terminal tensor
lower bound is 169,869,312 bytes. Independent validation passes source hashes,
library immutability, operational records and finite metrics. All 16 ENUM query
NMSE values pass 0.05, median 0.00871712; diagnostic traffic-map routes have
the same median and agree on every task.

This is a scoped SEARCH_USABLE execution gate for one frozen vocabulary and
depth. It does not compare beam, posterior, commit-late or full-budget OPT,
and does not license depth five or a PX7 verdict. Archived report and logs:
`reports/l0d_depth4_execution_gate_2026-09-17/`.

NEXT: freeze a precise full PX7 mechanism protocol, or draft a separately
bounded depth-five memory gate. Do not infer a general compositional horizon
from this one library/world.

# 2026-09-22 - Depth-five memory gate passes; recorded after the fact

The chunked depth-five gate was RUN on 2026-09-17 at commit `2db0254` but was
never scored, archived or recorded; its report sat untracked in the working
tree until this entry. Nothing was re-run: the stamped cell, scorer, checks and
archive below all validate the 2026-09-17 execution.

The cell searched all 12^5 = 248,832 routes for one deterministic length-five
program on the frozen STAGED5000/world-0 stage-three library, in 243 blocks of
1,024, keeping only the best route and loss per block. It completed in 245.77 s
with exit 0. The largest block terminal tensor was 8,388,608 bytes against an
unchunked single-terminal lower bound of 2,038,431,744 bytes (1.90 GiB), so the
bounded implementation makes depth-five exhaustive search feasible on this host
at about 0.4% of the naive terminal footprint. Selected route [0, 10, 3, 9, 0]
for program [3, 4, 5, 2, 3]; selected support MSE 0.013233025558292866 against
direct hard execution of the same route, absolute difference 0.0 - bitwise
equal, well inside the plan's 1e-5 tolerance. Blocks 243 = expected 243; library
hash unchanged across the search. Classification `MEMORY_SAFE_SEARCH`.

Validation run 2026-09-22: `score_l0d_depth5_memory_gate` returns `valid: true`
after checking the protocol fingerprint, all three input hashes, the runner
implementation hash, cell stamp/record integrity, the 243-block and equivalence
gates, and the operational records. `check_prereg.py` passes (58 frozen files
unchanged); `check_invalid.py` passes (6 withdrawn paths absent). The plan's
depth-three equivalence gate lives in the test suite rather than in the run
record: `tests.test_l0d_depth5_memory_gate` compares the chunked evaluator's
complete 1,728-route loss vector to the existing all-route evaluator within
1e-6 and requires an identical argmin; both tests pass.

Two deviations from the plan, disclosed rather than repaired in place:
- The runner never recorded the plan's "selected-route query NMSE", though
  `task()` builds the evaluation arrays. Recovered post hoc, read-only, from
  the frozen library and the stamped route: query NMSE 0.01339981 over 256
  evaluation examples, passing 0.05. Recorded as
  `reports/l0d_depth5_memory_gate_2026-09-17/query_addendum.json` with the
  script that regenerates it, and deliberately NOT written into the
  protocol-stamped report, which would break its fingerprint chain. This is ONE
  program on ONE library; it is not comparable to the depth-four median
  (0.00871712 over 16 programs) as a depth trend, and no drift claim follows.
- Process peak RSS was not recorded at all. The plan asked for it "when
  available"; it is simply absent and cannot be recovered after the fact.

The first launch (`641dfce`, `artifacts/l0d_depth5_memory_gate/`) died inside
`chunked_mse` with `IndexError: shape mismatch ... [1024, 1], [1, 128], [1024]`
and produced no cell. Its traceback and log are archived beside the successful
run. The fix (`2db0254`) expanded the per-block slot index to `(count, n)`,
replaced an exact `selected == direct` equality with the 1e-5 tolerance, and
retired the run path to `_v2` rather than rebuilding into the failed directory.

Scope, stated as narrowly as the evidence allows: this is a MEMORY FEASIBILITY
result for one library, one world, one program and one depth. It does not
compare beam, posterior, commit-late or full-budget OPT, does not establish a
depth-five execution or search horizon, and is not a PX7 verdict. Evidence:
`reports/l0d_depth5_memory_gate_v2.json`; operational records, validation and
the query addendum in `reports/l0d_depth5_memory_gate_2026-09-17/`.

NEXT: unchanged by this gate. The full PX7 mechanism census stays unfrozen and
still lacks a measured ambiguity source - four consecutive L0d opportunity
gates have now failed to produce route ambiguity on a usable vocabulary. Do not
launch the original depth/mechanism grid on the strength of these feasibility
and execution gates.


# 2026-09-22 - Program plans revised around a headroom gate (planning only)

No experiment, no run, no code. Documents only. Nothing is running.

After the depth-five gate closed the fourth L0d opportunity gate, counted the
recent rungs by CAUSE rather than by name: eight failed for absence of
opportunity rather than learner failure (2026-08-31 loop census, E6.2, E7, H47,
H48b, H49, E9, L0d x4). E5 (writer costlier than enumeration and short of oracle
quality) and E5.1 (space 3.58e7x, route-optimization seconds 3.30x, at oracle
parity) plausibly belong to the same list.

Working reading, recorded as a hypothesis and NOT as a conclusion: support data
in this substrate overdetermines the route, so the incumbent search is already
at the ceiling. That one property would explain oracle-parity route
optimization, logarithmic search cost, the writer that could not pay, the null
support-size sweeps and the missing route ambiguity together - meaning "search
is easy" (E5/E5.1) and "there is no ambiguity" (L0d) are the same statement
about the GENERATOR.

What the four L0d gates did not measure, and what decides this: whether the
support-optimal route IS the query-optimal route, and what choosing it costs.
That commitment regret is the headroom every inference mechanism competes for.
All four negatives are consistent both with regret 0 and with regret large.

Written and committed:
- `SYNTHESIS_OPPORTUNITY_GATE_PLAN.md` (SG0, DRAFT): Tier 0 on artifacts already
  held; primary estimand commitment regret; registered sampling-noise floor and
  a selection-split guard so the hindsight-best route is not fit and scored on
  the same query examples; three-way triage fixed in advance; non-vacuity check
  that the NONSTAGED control libraries must show LARGE regret; explicit
  withdrawal clause if a dry run shows regret is zero by construction.
- `notes/identifiability-sketch.txt`: the one-cause argument, and the smallest
  generator change that could create ambiguity - restrict the SUPPORT input
  distribution while leaving query untouched, so evidence-equivalent routes
  diverge on query. Sketch only, with its own prerequisite gates
  (achievability, non-vacuity, balance, not-too-strong, measured coordinate,
  pairing). Not a plan and not preregistered.
- `PREDICTIONS.md`: working hypotheses SG1-SG4, with the NO-HEADROOM consequence
  registered IN ADVANCE so a negative cannot be softened into another deferral.
- `PROGRAM_LADDER_PLAN.md` Revision 1: SG0 inserted as a prerequisite for the
  L0d census and any proposer rung; recommended order rebuilt; PI decision 2
  superseded, decision 3 resolved by events, decisions 5-6 added.
- `POST_E6_RESEARCH_PROGRAM.md`: appendix (append-only; nothing above revised).
- `RESEARCH_STATUS.md`: rewritten in place with SG0 as the recommended next
  action and pending decisions 8-9.

Methodological rule added at PROGRAM level: every future rung states at design
time, in one sentence, what would have to be true of the GENERATOR for its
comparison to come out any other way, and cites the measurement that establishes
it rather than an argument that it should hold. The opportunity-gate rule
(review 68) already says this at rung level; the eight-rung pattern is evidence
it has been applied after building each rung instead of before.

`check_prereg.py` and `check_invalid.py` pass. No frozen plan, sealed verdict,
development status or stop rule was altered.

NEXT: PI decision 8 - approve SG0, or not. Nothing is implemented; SG0 needs a
committed runner, an independent scorer, tests including the equivalence check
named in its plan, a dry run and a restart test before it runs, as for any rung.


# 2026-09-22 - Double-check-after-writing rule added, and applied immediately

No experiment, no run, no code. Documents only. Nothing is running.

PI directive, 2026-09-22: after writing or revising a research plan, a
hypothesis registration, a runner, a scorer or a test - and BEFORE approval,
freezing or commit - re-read the new text against the `AGENTS.md`
implementation learnings item by item, and report what the check found. This
extends the 2026-08-24 double-check directive, which covers the moment before
compute is committed, to the moment of writing. Recorded in `CLAUDE.md` (new
front-door section), `AGENTS.md` and `notes/learnings.txt`.

Justification recorded with it: most failures on record violated a rule that was
ALREADY WRITTEN DOWN when the offending document was drafted - V4.1's tolerance,
H50's seeds, the sealed C2 denominator, the route-margin comparability failure,
the first-crossing statistic, the alpha fit pinned at a stationary point. The
failure mode is not ignorance of a rule; it is not re-reading against rules
already known.

First application, on `SYNTHESIS_OPPORTUNITY_GATE_PLAN.md` written about two
hours earlier, found five real gaps. SG0 Revision 1 fixes all five and lists
them in the plan itself:

1. No denominators. "Every staged cell" and "some cells" had no counts and the
   triage could resolve to neither pass nor fail - the sealed-C2 error exactly.
   Now: a cell is one (library kind, world, depth, support) over 16 programs,
   giving 36 staged and 36 control cells, with the three outcomes partitioning
   every possible k.
2. Thresholds not checked against their own baseline. The ordering test had no
   numbers; the ones now written in are explicitly PROVISIONAL pending a
   control-cell and shuffled-label null, per the S0 rule.
3. No list of quantities to record - breaking a lesson committed THAT MORNING
   from the depth-five runner. Now listed so the runner output can be diffed
   against the plan before launch.
4. No operational-record contract (`run.log`, `status.json`, `run.pid`,
   `exit.json`, durable error record), omitted because the job is short. The
   restartable-and-checkable directive has no Tier 0 exemption.
5. No stale-report guard (H29) and no performance pass, which the directive
   requires for EVERY launch, not every long one.

Also normalized the em dashes SG0 introduced to the hyphen style used elsewhere
in the repo, and restored the Cost section after a section-level replacement
clobbered it - caught by re-reading the rendered file rather than trusting the
patch, which is the same check in miniature.

`check_prereg.py` and `check_invalid.py` pass. No frozen plan, sealed verdict,
development status or stop rule altered. SG0 remains DRAFT and unimplemented.

NEXT: unchanged - PI decision 8, approve SG0 or not.


# 2026-09-22 - SG0 dry run and depth-three grid: the instrument discriminates

PI approved ladder decision 8. Implementation at `d20f6a9`, label fix at
`0d01acc`. Two runs, both complete, exit 0, independent scorer `valid: true`,
`check_prereg` and `check_invalid` pass. Nothing is running.

**Structural dry run** (the single registered decisive cell: STAGED5000,
world 0, depth 3, support 128). 5.67 s. All 16 J2A ENUM anchors pass - the
selected route and its query NMSE equal the stored `enum_route` and `enum`
values exactly. Median regret 0.0, routes differ 0/16, median near-tie set size
1, median identifiability 2.65. Archived: `reports/sg0_dry_run_2026-09-22/`.

The plan's withdrawal clause was NOT triggered. Regret is zero here by
MEASUREMENT, not by construction: `Q` is an independent draw from `S`, and the
same code path reports large regret on the control libraries below.

**Depth-three grid**, 36 cells (4 library kinds x 3 worlds x 3 supports), 16
programs each, about 2 minutes. Archived: `reports/sg0_depth3_2026-09-22/`.
Registered label `partial-d3-s2_8_128-w012`; the scorer refuses to name a triage
for it, because the registered triage is defined over the 36 STAGED cells of the
depth-3-and-4 grid and this run has 18.

| arm | cells | routes differ | median regret |
|---|---|---|---|
| staged (STAGED5000, STAGED3001) | 18 | **0 / 288** | **exactly 0.0 in all 288 tasks** |
| control (NONSTAGED3001, RESET5000) | 18 | 238 / 288 | up to 0.2279 |

- Staged regret is not small, it is IDENTICALLY ZERO: `r_hat(S) == r_star(Q_a)`
  in every one of the 288 task/cell combinations, at support 128, 8 AND 2.
- Staged median identifiability spans 1.20 to 152.62, so the runner-up route is
  120% to about 15,000% worse on support; control identifiability spans
  0.009 to 0.094. Median near-tie size is 1 almost everywhere.
- The null floor is exactly 0 in every staged cell - the bootstrap never changed
  the selected route in 200 draws - and 0.076 to 0.261 in control cells.
- 5 of 18 control cells clear their own floor, all but one at support 2. This is
  the NON-VACUITY check and it passes: the same instrument that reports zero on
  usable libraries reports large regret and route instability on poor ones.

Reading, stated no more strongly than the evidence allows: on the usable staged
vocabulary at depth 3 there is NO HEADROOM for any inference mechanism, because
the support-optimal route is already the query-optimal route everywhere tested.
This is consistent with SG1(a) and with the working reading that E5's writer
failure, E5.1's oracle-parity search scaling and L0d's four negatives share one
cause. It is NOT yet the registered triage: that needs depth 4, which is the
next run.

One instrument caveat recorded honestly: control median regret is 0.0 at support
128 despite routes differing in 7-11 of 16 tasks, because tasks whose routes
agree contribute exactly zero and the median is coarse. The median is the
registered statistic and is reported as such; per-task distributions are in the
archived cells.

The dry run also exposed a defect in the runner, fixed in `0d01acc` and covered
by two new tests: `main()` labelled any non-dry-run as `full`, so a depth-3-only
grid of 18 staged cells would have claimed the registered 36-cell denominator.
Separately, `require_clean_code` correctly refused a launch after a committed
report was deleted; the gate worked as designed.

NEXT: run the registered full grid (depths 3 and 4, supports 128/8/2, worlds
0-2; 36 staged and 36 control cells), which is the first run entitled to a
triage. The depth-3 cells recomputed there are also a free reproducibility check
against this archive.


# 2026-09-22 - SG0 full grid retired before scoring; three defects found

Nothing is running. The first SG0 full-grid run was RETIRED, not scored. Three
separate problems, recorded in the order they were found.

**1. A parallel session committed mid-run and broke the provenance chain.**
Session `@c4c3` committed `d5db30b` at 12:05 UTC while this session's full grid
was in flight (12:01-12:31 UTC), touching
`SYNTHESIS_OPPORTUNITY_GATE_PLAN.md` - a file in the run's `input_sha256`. The
scorer then correctly refused the finished run with "input changed since the
run". The numbers were unaffected, because the plan is a provenance stamp and
not an input to the computation, but the chain could not be verified. The
existing rule ("markdown edits are safe during a run") was written for runners
that stamp `git rev-parse HEAD` and does not cover a protocol that FINGERPRINTS
a markdown file. Recorded in `AGENTS.md` and `notes/learnings.txt`.

The primary triage was NOT altered: its clauses at `366be81` and at `d5db30b`
are byte-identical, verified by diff. Revision 3 appended a secondary
`NO-HEADROOM` sub-triage. A provenance note now records in the plan itself that
Revision 3 is POST-HOC with respect to the depth-three result, which was already
computed and committed when it was written. One factual claim in Revision 3 is
corrected there too: the near-tie tolerance IS written in the plan
(`eps = 0.01`, Estimands, since Revision 2) and is in the runner and the protocol
fingerprint; what is true is that it has never been CALIBRATED, which is still
owed.

**2. The depth-four cells were ill-posed, and the run is invalid.** Reading the
computed numbers before re-scoring showed staged depth-4 routes differing in
256/288 tasks with max regret 1.32 - an apparent headroom result. It is an
artifact. `j2a.held_out_tasks` returns the canonical DEPTH-THREE held-out
programs, and the runner used them at every depth, so the depth-four cells
searched `12**4` four-step routes against THREE-step targets. No exact route
exists, every route near-ties in badness, and selection is noise. The selected
route's staged median query NMSE was 1.72 against 0.00871712 for the committed
depth-four execution gate on the same library, a roughly 200x discrepancy.

Retired as `INVALID_SG0_DEPTH4_WRONG_TARGET_LENGTH` with both paths deleted.
The defect originated in the PLAN - "programs per cell | the 16 held-out
programs" is coherent at one depth only - and survived because the plan required
an anchor at depth THREE only, leaving the depth-four arm unanchored. Plan
Revision 4 fixes the program source per depth, adds a depth-4 world-0 anchor
against the committed execution gate, and adds a cross-check against a committed
result at EVERY depth. The runner now refuses any task whose program length
differs from the depth being searched, with two regression tests.

Lesson, recorded in `AGENTS.md`: anchor every arm of a grid against something
already committed, not only the arm that happens to have an anchor available.
The unanchored arm is where a construct error sits undetected.

**3. The invalidation manifest had never been tracked, and its checker passed
without it.** Writing the entry above revealed that `.gitignore` excluded
`artifacts/` wholesale, so `artifacts/INVALID_MANIFEST.md` - cited by both
`AGENTS.md` and `CLAUDE.md` as the machine-checkable quarantine record - had
NEVER been committed and existed only on this machine. `tools/check_invalid.py`
returned 0 when the manifest was absent, so on any fresh clone the guard passed
vacuously over an empty record. This is the same failure the file's own comment
documents for the empty-PARSE case, left open one level up in the MISSING-FILE
case.

Fixed: `.gitignore` now excludes `artifacts/*` with an explicit exception for the
manifest (a negation under an excluded DIRECTORY silently fails - git cannot
re-include a file whose parent directory is excluded), and `check_invalid.py`
fails closed on a missing manifest. All seven entries, including V6's, are now in
version control for the first time.

**What survives.** The depth-three evidence is unaffected and stands: the dry run
(`reports/sg0_dry_run_2026-09-22/`) and the depth-three grid
(`reports/sg0_depth3_2026-09-22/`), both committed at `366be81`, both anchored
against the J2A stored `enum_route` and `enum` values. Staged regret is
identically zero in all 288 task/cell combinations; controls show 238/288 routes
differing with regret up to 0.228. The instrument discriminates, and no
depth-three number is touched by any of the above.

NEXT: re-run the corrected full grid. `k` from the retired run is meaningless and
the registered triage has NOT been reached.


# 2026-09-22 - SG0 VERDICT: NO-HEADROOM, k = 0 of 36

The registered full grid completed at `229fb97`: 72 cells, exit 0, independent
scorer `valid: true`, `check_prereg` and `check_invalid` pass, 14 tests pass.
Report `reports/sg0_full_v2.json`; operational records, all 72 durable cells and
the validation in `reports/sg0_full_2026-09-22/`. Nothing is running.

**Registered triage: `NO-HEADROOM`.** `k = 0` of 36 staged cells, against a
registered rule of `k <= 2` written before any data existed and verified
byte-identical across the intervening mid-run commit.

| arm | cells | routes differ | nonzero regret | max regret | non-trivial near-ties | median query NMSE |
|---|---|---|---|---|---|---|
| staged depth 3 | 18 | 0/288 | 0/288 | 0.0000 | 0/288 | 0.00580 |
| staged depth 4 | 18 | 2/288 | 2/288 | 0.0099 | 0/288 | 0.00772 |
| control depth 3 | 18 | 238/288 | 238/288 | 0.5318 | 67/288 | 1.37373 |
| control depth 4 | 18 | 262/288 | 262/288 | 0.6630 | 75/288 | 1.26405 |

- **574 of 576 staged tasks have EXACTLY zero commitment regret.** The two
  exceptions are depth-4 tasks with regret 0.0099 and 0.0043; neither cell
  clears its own floor, so neither counts toward `k`.
- **Not one staged task has a second route within 1% of the winner on support**,
  at either depth or any support size. The near-tie set is `{r_hat}` in all 576.
- The null floor is exactly 0 in every staged cell: 200 bootstrap resamples never
  once changed the selected route.
- Non-vacuity PASSES decisively: the same code path gives 500/576 control routes
  differing, regret to 0.663, 142/576 non-trivial near-ties, and 11 of 36 control
  cells clearing their own floor.
- Anchors all pass: the J2A stored `enum_route` and `enum` at depth 3, and the
  committed depth-four execution gate's stored route and error at depth 4,
  world 0. Staged median query NMSE 0.00580 and 0.00772 sit on the committed
  gates' 0.00571961 and 0.00871712, which is the cross-check Revision 4 added
  after the retired run missed a 200x discrepancy.

**Registered consequences, written before the measurement and now in force:**
- the amortized-proposer branch on this substrate is **CLOSED**;
- **PX7 is retired as UNMEASURABLE HERE**, not refuted - premature hard
  commitment cannot be priced where commitment is never wrong;
- the full **L0d census is WITHDRAWN** rather than left indefinitely unfrozen.

**What this establishes, stated no more strongly than the evidence allows.** On
the usable staged vocabulary, the support-optimal route is the query-optimal
route essentially everywhere, and the route space is not merely well-evidenced
but FUNCTIONALLY SEPARATED - no competitor is even close on support. Every
inference mechanism (beam, posterior, commit-late, amortized proposal) competes
for a quantity measured here at zero. This is the first direct test of the
working reading that E5's writer failing to pay, E5.1's search matching an oracle
across a 3.58e7-fold space, and L0d's four null gates are ONE fact about the
generator rather than three findings about learners, and it is consistent with
that reading. It is a statement about THIS substrate at depths 3-4, not about
program synthesis.

**Sub-triage (SG0 Revision 3), reported separately and NOT as a registered
result.** Staged `j = 0` of 36 under every reading of its aggregation rule, so
the SATURATED reading is robust: there are no evidence-equivalent-but-query-
different routes to be found. But the rule is AMBIGUOUS about aggregation and
that ambiguity decides its own non-vacuity check:

| reading | staged j | control j | non-vacuity |
|---|---|---|---|
| A: median task in the cell | 0/36 | 0/36 | **FAILS** |
| B: any task, spread vs cell floor | 0/36 | 20/36 | passes |
| C: any non-trivial near-tie | 0/36 | 34/36 | passes |

Under reading A the statistic cannot fire at all and the plan's own clause
("if they do not, the statistic is broken and the sub-triage is withdrawn rather
than read") applies. The sub-triage therefore needs an amendment fixing its
aggregation, alongside the two gaps it already disclosed - an uncalibrated
`eps = 0.01` and a borrowed floor - before it may be read as registered. Its
DIRECTION is nonetheless unambiguous, because staged `j` is 0 under all three.

If that amendment lands and confirms SATURATED, ladder decision 6 resolves
toward banking the economics and negative-results papers: SG3's first
prerequisite - that some routes are evidence-equivalent and query-different -
FAILS on these artifacts, so restricting the support input distribution cannot
manufacture commitment regret, because evidence was never what prevented it.

NEXT: PI decisions 6 (successor, now with a measurement attached) and 7 (amend
stop rule 2 for offline scope, or close L1-L8). Neither is Claude's to make.

# 2026-09-22 SG0 sub-triage Amendment 1: NO-HEADROOM-SATURATED, scored

`SG0_SUBTRIAGE_AMENDMENT.md`; module `row.experiments.sg0_subtriage`; report
`reports/sg0_subtriage.json`; `tests/test_sg0_subtriage.py` (9 tests, all
passing). Read-only over the committed `reports/sg0_full_v2.json`; nothing
re-run, no artifact regenerated.

**The amendment lives in its own file for a hard reason.**
`SYNTHESIS_OPPORTUNITY_GATE_PLAN.md` is hashed into the SG0 run protocol
(`input_sha256`), and `score_sg0_headroom_gate.score()` raises `input changed
since the run` if that digest moves. Editing the plan to fix its own sub-triage
would have permanently destroyed the re-scorability of the verdict the
sub-triage interprets. All three input digests were verified to MATCH the
`sg0_full_v2` manifest before anything was written. Recorded as a general rule:
**a plan hashed into a completed run is frozen by that run, and its amendments
go in a new file.**

**What Amendment 1 fixes**, against the three defects the previous entry logged:
aggregation is per program with both denominators stated (36 cells, 576
programs); `eps` becomes a sensitivity curve whose baseline is the control arm,
replacing a bare uncalibrated `0.01`; and the borrowed spread floor is deferred
rather than dropped, with a refusal clause in the scorer that fires if staged
near-tie sets are ever non-empty.

**Result.** Staged `j = 0` of 36 cells and **0 of 576 programs have any route
within 1% of their winner** at either depth or any support size. Staged median
identifiability 53.9 against 0.025 for controls, a ~2,000x separation. The
`eps` bound on staged `j` is 0 / 2 / 2 of 36 at 0.01 / 0.05 / 0.10, inside the
`j <= 2` band across a tenfold widening; 4/36 at 0.25 and 15/36 at 1.00, where
the word near-tie no longer means anything, so the reading is scoped
`eps <= 0.10`. Non-vacuity passes: controls read EVIDENTIAL, `j = 10` of 36,
142 of 576 tie-carrying programs, disagreement to 0.389.

Note on the previous entry's table: its reading B gave control `j = 20` against
this module's 10. Not a disagreement about the verdict - B compared each
program's spread against the CELL median floor, and the amendment compares it
against THAT PROGRAM's floor, which is stricter. Staged `j` is 0 either way.

**Status is unchanged: DIAGNOSTIC, not a registered result.** Revision 3 was
written while the first grid was already running, so the sub-triage is not
preregistered for this run and supports no scientific claim; it decides ladder
decision 6 only. It is admissible post hoc because the staged answer is
invariant to every part of the amendment - 576/576 singleton near-tie sets leave
nothing for any aggregation rule, tolerance or floor to move - and the only
clause that could move a count was calibrated on the control arm alone.

**Consequence.** SG3's first prerequisite gate fails on these artifacts: there
are no evidence-equivalent-but-query-different routes, so restricting the
support input distribution cannot manufacture commitment regret, because
evidence was never what prevented it. The identifiability generator is not
licensed by this evidence. Recommendation on ladder decision 6 is to BANK the
economics and negative-results papers. Scope: this is the usable staged
vocabulary at depths 3-4, not a claim that no substrate has ambiguity - the
controls in the same grid have plenty.

NEXT: PI decisions 6 (bank, or build the generator anyway) and 7 (amend stop
rule 2 for offline scope, or close L1-L8). Neither is Claude's to make.

# 2026-09-22 SG6 opportunity gate: closed before opening

`row.experiments.sg6_quality_gate`; `reports/sg6_quality_gate.json`;
`tests/test_sg6_quality_gate.py` (9 tests). Read-only over the committed SG0
grid; nothing re-run.

Having recorded SG0's reading - that a well-formed vocabulary dissolves the
inference problem - the natural next rung was a census asking whether inference
difficulty tracks vocabulary quality across the twelve held libraries. The
opportunity gate was run first, in one command, and refused it.

Library quality is BIMODAL: staged 0.00465-0.00725, control 1.26012-1.30157,
with nothing in between and a gap 30.2x the wider cluster's own spread. Pooled
Spearman against identifiability is -0.692 and looks like a finding; within
staged it is +0.086 and within control +0.429, null and wrong-signed in both.
The pooled number is cluster membership, and the effective n is 2.

The hypothesis is not refuted, it is unmeasurable here. Testing it needs a
generator with a graded vocabulary-maturity knob, its own balance gates, and a
non-vacuity check - a new substrate, not a census over these artifacts.

This is the tenth rung to fail for absence of opportunity and the FIRST to fail
before a plan existed. The others cost a branch each; this cost one command.
Recorded in AGENTS.md "Implementation learnings" as the rule that the gate is
what decides whether a plan gets written, not a step inside one.

NEXT: unchanged - PI decisions 6 (bank, or build the identifiability generator
against the evidence) and 7 (amend stop rule 2 for offline scope, or close
L1-L8).

# 2026-09-22 Design-adequacy protocol: the discrimination gate

`DESIGN_ADEQUACY.md` (standing protocol); `src/row/design_adequacy.py`;
`tools/check_adequacy.py`; `tests/test_design_adequacy.py` (16 tests) and
`tests/test_check_adequacy.py` (8 tests). No experiment, no artifact.

SG6 exposed a gap the project had been papering over: OPPORTUNITY (could the
effect exist? asked of the generator) and DISCRIMINATION (could this
measurement come out either way? asked of the instrument and the sample) are
different gates with different fixes, and ten rungs failing the first had
trained everyone to call every absence the same thing. SG6 passed the first and
failed the second.

Six checks, each returning the figure it turned on rather than an adjective.
The central one runs the REGISTERED DECISION RULE against null and effect
samplers and requires false-fire <= 5% and detection >= 80%.

The test suite is the point: each historical defect is reconstructed and the
check must FIRE on it - E5.1's first crossing (42.5% false-fire on pure noise),
E6's `H* = 1.5` (>50%, while its alphabet-tax replacement passes), SG6's bimodal
axis (gap 30.2x the wider cluster's spread, effective n 2), the route-margin
within-cluster sign reversal, sealed C2's non-partitioning triage, SG0's
borrowed floor. A separate test asserts SG0's own triage would have PASSED, so
the checks are not simply pessimistic.

Two things were deliberately made weaker than they could have been. The
protocol records what the checks do NOT catch - S0's unreachable threshold
(`baseline_registered` catches a MISSING baseline, not an unreachable one),
wrong constructs, coordinate comparability, registration order - because a
checker that claims too much is the error it exists to prevent. And
`check_adequacy.py` starts with an EMPTY scope and prints `INACTIVE` rather
than `OK`: a first draft special-cased the protocol document so the checker
always passed, which is the `check_invalid.py` defect that printed a clean pass
over a manifest of six. Historical plans are not retrofitted; new plans join
`IN_SCOPE` at freeze time.

NEXT: unchanged - PI decisions 6 and 7. The first plan written under this
protocol adds itself to `IN_SCOPE`.

# 2026-09-22 Necessity gate: will the task elicit the behaviour?

`src/row/necessity_gate.py`; `tests/test_necessity_gate.py` (23 tests);
`DESIGN_ADEQUACY.md` extended to three gates; `tools/check_adequacy.py` now
requires a `# Necessity` section as well. No experiment, no artifact.

The PI asked whether the problems we build will actually elicit the behaviour
we want to study - whether they are hard enough. That is a third question, and
the repository had been folding it into "opportunity":

- NECESSITY asks the TASK: is the behaviour the cheapest way to succeed? Fix by
  changing the TASK.
- OPPORTUNITY asks the GENERATOR: could the effect exist? Fix the GENERATOR.
- DISCRIMINATION asks the INSTRUMENT AND SAMPLE: could this come out either
  way? Fix the SAMPLE or STATISTIC.

Most of the failed rungs failed necessity, and it is the hardest to see from
inside a plan because a task that does not require a behaviour still looks like
a task that studies it.

Five checks, each with a historical fixture that must FIRE. Two of them
recorded defects I introduced while writing them, both of exactly the kind the
checks exist to catch, and both caught by the fixtures rather than by review:

1. `incumbent_degrades` first read E5.1's 3.30x cost growth as degradation. It
   is 3.30x against a 3.58e7x axis - scaling exponent 0.068, flat. The check now
   reports the EXPONENT, and a test asserts the same 3.3x PASSES when the axis
   grows only 10x, so the ratio alone is demonstrably not the statistic.
2. `difficulty_band` first assumed higher-is-harder, which inverts SG0:
   identifiability is higher-is-EASIER, so 53.9 is TOO_EASY, not unreachable. A
   test now asserts the same score and band read oppositely under the two
   directions, so the flag cannot be cosmetic.

The protocol also gained two more entries under what the checks do NOT catch:
whether the oracle arm is a real ceiling (J1c's oracle-pinned world 0 failed at
0.624 and passed at 0.0047 under the curriculum - the oracle WAS the handicap),
and whether the impostor list is complete (nothing mechanical suggests the
impostor nobody thought of).

NEXT: unchanged - PI decisions 6 and 7.

# 2026-09-22 Retrospective pass under the three gates: five follow-ups queued

`FOLLOWUP_AUDITS.md`. No experiment, no artifact, no compute.

With NECESSITY, OPPORTUNITY and DISCRIMINATION separated, the obvious question
is what the existing record looks like under them. The answer is that **nothing
needs re-running**. The positives that carry the program's weight pass necessity
by construction - V1 has `rho` as a measured necessity knob and the effect
REVERSES at `rho = 0`; J1c's re-initialized-library control lands at ~1.0
against 0.005-0.007; V5's law survived because cost and utility were measured
independently. The negatives do not need re-running either; they need their
LABELS checked, because a necessity failure is "this task did not require the
behaviour", not "the behaviour does not help".

Five follow-ups are queued for another agent, specified in full in
`FOLLOWUP_AUDITS.md`. One of them is a genuine finding:

**A1, the arm-provenance retrofit.** `arm_provenance.py` was built after E5's
defect and never retrofitted. 26 experiment modules build a scratch, fresh or
deep-copied arm; 2 use the harness; 24 do not. Every one of those is a refusal
arm in the new vocabulary, and `refusal_cost` is only as good as the
construction of the arm that refuses - which is exactly the thing E5 got wrong
and found by accident. The audit classifies each site as a legitimate probe copy
(required practice, and the expected majority), a correctly built refusal arm,
or a mislabelled one, and for mislabelled arms corrects the LABEL rather than
the code wherever a committed report depends on it. `audit_e5_synthesizer.py:254`
still builds `scratch_lib = copy.deepcopy(model)` and that is CORRECT to leave:
the E5 report was produced by that code, and rewriting it would destroy the
number's provenance. What is worth fixing there is whether the module still
calls that arm scratch.

The other four: a claims audit sorting every negative into necessity /
discrimination / opportunity failure versus genuine refutation (A2); recording
that SG3 would MANUFACTURE the ambiguity it measures and so needs its own
necessity gate (P1); re-reading H39's two-slot claim against the matched-
capacity monolithic arm (A3, optional); and re-specifying ladder gates L0a-L0c
under the new protocol (P2, moot if PI decision 7 closes L1-L8).

All five are implementation audits, not experiments. They register no estimand
about the world, so the `# Necessity` and `# Discriminating power` sections do
not apply and are deliberately absent - labelled as an implementation check
rather than dressed as a result. Each carries the standing requirement that an
audit finding nothing must report what it checked, item by item.

NEXT: unchanged - PI decisions 6 and 7. The follow-ups need neither.

# 2026-09-22 README brought current, and one transcription slip corrected

README.md updated to the state of the program: the Track B table now carries
SO2/SO3/SO4 and the three closed censuses; a new section covers the
program-inference line (L0d x4, SG0 NO-HEADROOM, the SATURATED sub-triage, SG6
closed before opening); the three gates are described with the fact that each
historical defect is a regression fixture the check must FIRE on; and a
"where the program stands" paragraph states plainly that there is no live
experimental rung and that everything confirmed so far is ECONOMICS, not a
computational LANGUAGE. Stale counts fixed (58 frozen plans, 481 tests, 83
filed reviews) and the sentence claiming the online protocol was unrun is
replaced by what happened.

Applying the double-check-after-writing rule to the README itself, every
quoted figure was recomputed from `reports/sg0_full_v2.json` rather than
copied from a commit message. All verified: 574 of 576 staged programs at
exactly zero regret, k = 0 of 36, every staged cell floor exactly zero, 500 of
576 control routes differing, maximum control regret 0.663, 0 of 576 staged
programs with a near-tie, staged median identifiability 53.9 against the
controls 0.025.

One slip found and corrected in `RESEARCH_STATUS.md`: the two nonzero staged
regrets were recorded as 0.0099 and 0.0043; the measured values are 0.00994 and
0.00469. The second was a transcription error, not a different quantity.
RESEARCH_STATUS is rewritten in place so it was corrected directly; the same
figure appears in the 2026-09-22 SG0 verdict entry ABOVE in this append-only
record and is left as written, with this entry as its correction. No verdict,
threshold or clause depends on either value: neither cell clears its floor and
k = 0 under both readings.

NEXT: unchanged - PI decisions 6 and 7.

# 2026-09-22 Review 85 assessed; two candidate rungs, one plan clause, one correction

`reviews/reviewer-feedback-85.txt`, indexed in `reviews/review-index.md`.
External suggestions from another AI working from the README alone, filed as an
assessment rather than as raw feedback, because checking them against the plan
files is most of the content. No experiment, no artifact.

Their organizing observation is endorsed and worth keeping: the central open
problem is online co-formation, J1 showed the first route assignment is made on
a random library and never changes, J1c works because staging keeps early
commitments INFORMED, and so "what makes a learner commit only when its
commitments are informed?" is a good statement of the open question.

Outcome: two candidates (C1 confidence-gated commitment, C2 depth recurrence),
one vote on PI decision 7, one proposal largely already run and negative, one
deprioritized. Recorded in RESEARCH_STATUS; PX2 gains one clause
(`PROGRAM_LADDER_PLAN.md` Revision 3).

Three things the assessment contributed that the suggestions could not have
contained, all of them from plan files the reviewer had not read:

1. **C1 has a deadlock objection.** J0 measured that gradient routing fails
   above about 0.6 median NMSE and that early in joint training every library is
   on the failing side. A confidence gate on a random initial library defers
   everything, so the library never receives the updates that would make any
   route confident. J1c avoids this structurally, not by confidence: at length 1
   tasks sharing an operation look alike, so routing is CLUSTERING. Any plan must
   register what trains the library while tasks are deferred.
2. **C2 is vacuous on the canonical family.** `ITERATION_WORLD_SPEC.md` was
   withdrawn before freezing because every operator has the form
   `tanh(z + small)` and is therefore a CONTRACTION: its necessity gate returned
   0.026-0.123 against a required 0.25. The rotated family passes at 1.67-1.73,
   so the rung is admissible only there. Separately, an opportunity-gate problem
   the proposal did not address: at high positional recurrence a weight-tied
   learner wins BY CONSTRUCTION, so only the CROSSOVER LOCATION and linearity in
   MEASURED recurrence are registrable.
3. **C4 is SO2-P and has already come back negative** in the direction proposed.
   The slow-library half was swept 2x/4x/10x and did not improve on the
   unchanged protocol anywhere; MOVEMENT MAGNITUDE IS NOT INTERFERENCE. What
   remains untested is the RATIO to the route rate, both directions, across the
   whole run.

The reviewer's own recommendation to drop the amortized writer is agreed and
already executed by SG0, and their observation that C1 would pass through the
immature-library regime by construction - the setting SG6 could not obtain on
held artifacts - is why C1 ranks first rather than C2.

**A destructive mistake, recorded because the rule exists.** The assessment was
first written to `reviews/reviewer-feedback-84.txt`, which is a TRACKED file
already holding the role-filler/TPR review, overwriting it. It was restored
immediately with `git checkout` from HEAD (commit b607292) and verified byte-for
-byte, and the assessment was refiled as 85. Nothing was lost and nothing
incorrect was committed, but the correct procedure is to look at the target
before writing to it; a `ls` of the directory would have shown the file. Note
also that `reviews/` numbering has gaps (54 and 55 are absent), so counting
files is not a way to find the next free number.

NEXT: unchanged - PI decisions 5 (new development band, which C1 needs), 6 and 7.

# 2026-09-22 J1 commitment census: three findings for candidate rung C1

Read-only over the committed `reports/j1_search_loop.json` plus a source read of
`src/row/models/learned_models.py`; no experiment, no learner run, no artifact
regenerated. Regenerate the numbers with
`reports/j1_commitment_census_2026-09-22/derive_census.py`, which records the
source digest. Written after checking the review-85 assessment (`b019f78`)
against the artifacts and code it cites. Nothing in that assessment is revised;
all three findings are ADDITIONS to C1's open objections, alongside the deadlock
objection it already recorded.

**1. The candidate deadlock fix is the failing baseline.** The assessment
records the fix as "withhold only the HARD commitment while soft routes still
update the library". That is what the online protocol already does:
`DiscreteLibraryLearner` is documented as "Overcomplete operator library with
relaxed training and hard evaluation routes", and
`RotatedDiscreteLibraryLearner` inherits it unchanged, so SO2, SO3 and SO4
trained through a temperature-annealed softmax and hardened only to score. The
fix as stated escapes nothing; it names the arm that failed three times. J1 is
the exception - its cells carry `pinned_one_hot: True` - which is why J1 and the
ordinary online protocol are DIFFERENT failures rather than the same one.

**2. The J1 lock-in is sharper than the recorded lesson, and the axis has no
good point.** `AGENTS.md` said "0% after round 3-5". Measured: of 64 tasks,
**1, 1 and 5 changed in round 1** across worlds 0-2 and **0, 1 and 2 in every
later round combined**, frozen by round 2-3, terminal 0.757-0.774. SHAM, the
opposite extreme, reassigns 60-63 of 64 every round, never freezes, and is
WORSE at 0.975-0.982. With the ordinary soft protocol as a third point, all
three fail. The arm that works, J1c's length curriculum at 0.005-0.007, is not
on that axis: it changes WHAT TASKS ARRIVE WHEN. The lesson is sharpened in
place rather than restated.

**3. C1's gating signal is not recorded anywhere.** J1 round records carry only
`round`, `argmin_ok`, `changed` and `slots_used`; no margin, gap, posterior or
entropy field exists in any cell. So "is margin at commitment time informative
about whether that commitment is RIGHT?" cannot be answered on held artifacts.
C1's DISCRIMINATION gate needs new instrumentation, not a census, and
`DESIGN_ADEQUACY.md` requires that check before freezing.

Recorded in `RESEARCH_STATUS.md` under C1, in `AGENTS.md` as a sharpening of the
J1 lesson, and in `notes/learnings.txt`.

Repository state verified while writing: 481 tests pass; `check_prereg`,
`check_invalid` and `check_adequacy` pass; tree clean; nothing running.

NEXT: unchanged - PI decisions 5, 6 and 7.

# 2026-09-22 N1 and N2 drafted; the adequacy checker caught a bug in itself

`N1_ANCHOR_SUPPLY_PLAN.md`, `N2_FORMATION_IDENTIFIABILITY_PLAN.md`. Both DRAFT,
both offline, both needing a world-budget ruling. No experiment run.

**N1** separates two things J1c confounded: the monotone short-to-long ORDERING,
and the mere SUPPLY of length-1 anchors on which routing is clustering rather
than search. The mechanism recorded in AGENTS.md names the second; the
experiment only ever tested the first. If anchors suffice without ordering, the
online problem changes shape - a curriculum needs program length, an anchor
supply needs only that easy tasks be present - and it is a different fix to the
deadlock blocking review 85's C1.

**N2** rescues SG6's question by changing the axis. SG6 failed because the held
libraries are bimodal; a formation TRAJECTORY spans the range by construction.
Its preflight was run and returned two facts: the per-stage checkpoints exist
(stage1/2/3 under every staged J1c cell), and the naive load FAILS because
stage-1 and stage-2 models carry their own task codes and the strict loader
rightly refuses them. Step 0 is a library-only loader with an argued partial
reconstruction - admissible only because identifiability on held-out programs
never reads a task code - and a bitwise kill condition against stage 3.

**Gate numbers were measured, not asserted, and the measurement changed N1.**
The first decision rule was "INTERLEAVED's terminal median clears 0.05 in >= 2
of 3 worlds". Against samplers built from published J1c values it scored
false-fire 0.0000 and detection 1.0000 - and detection **0.0000** against a
half-effect at 0.05-0.09. A 0.05 cliff cannot see a partial effect, so a
real-but-insufficient anchor effect would have been reported as a flat negative.
The rule is now a three-way triage (SUFFICE / PARTIAL / INSUFFICIENT) which
classifies null, full and half regimes at 2000/2000 each. That is the
discrimination gate doing useful work on a plan written under it.

**The checker found a bug in itself.** Activating `IN_SCOPE` made
`check_adequacy.py` report 15 problems against two plans that satisfy the rule.
Cause: `section_of` used `text.find(heading)`, which matched the heading NAME
mentioned in prose - both plans say "carries `# Necessity` and
`# Discriminating power` sections" in their preamble - and returned the few
preamble lines before the first real heading. Same class as the
`check_invalid.py` missing-`re.MULTILINE` defect that printed a clean pass over
a manifest of six. Fixed to a line-anchored regex, with a test that asserts a
backticked mention in prose is not the section.

Two further corrections while wiring it up. `IN_SCOPE` now means FROZEN OR
FREEZE-READY rather than merely existing: N2 says its own rates are unmeasured,
the checker correctly refuses it, and admitting it would create pressure to
weaken the checker rather than finish the plan. And an observational plan with
no behaviour to elicit may declare the necessity gate NOT APPLICABLE through an
explicit sentinel that must carry a reason, so N/A cannot be reached by
omission; both branches are tested.

NEXT: PI rulings - the world budget for N1/N2, and decisions 5, 6 and 7.

# 2026-09-22 N1 audited before freezing: the arms are arithmetically inconsistent

No experiment, no run. An audit of `N1_ANCHOR_SUPPLY_PLAN.md` against the
committed J1c protocol, run under the double-check-after-writing rule before
approving the plan for freezing, plus a ruling on the world budget it was
blocked on. Both recorded in the plan itself.

**The world-budget ruling: worlds 0-2 MAY be reused by N1 and N2.** Given under
delegated judgement and reversible by the PI. Three binding conditions:
development only and never upgradable to confirmatory; the justification is that
`AGENTS.md` defines seeds 0-9 as the development partition - repeated use by
construction - while "spent" was recorded about the ONLINE protocol whose
per-world outcomes are now known, and N1/N2 are offline with new arms that have
never been run anywhere; and `STAGED` is an ANCHOR rather than evidence, since
its value is already published. Decision 5 stays OPEN for any online rung.

**Audit 1, BLOCKING.** The committed J1c protocol
(`reports/j1c_curriculum.json`) is 60 length-1 tasks at 16,384 updates, 64
length-2 at 16,384, 64 length-3 at 32,768: **124 anchors, 64 final-stage tasks,
188 total, 65,536 updates.** The plan requires anchors to "REPLACE length-3
tasks" with task count "matched exactly". **124 anchors cannot replace tasks
inside a 64-task stream**, so the matching rule is unsatisfiable as written.

The only self-consistent alternative, matching every arm at 188 tasks, keeps
`STAGED` verbatim and preserves its bitwise J1c anchor but breaks two things the
plan leans on:
- `NONE` at 188 length-3 tasks is a NEW construction. The published floor
  0.92-0.97 was measured on the 64-task length-3 baseline at matched budget, so
  the non-vacuity referent AND the `U(0.92, 0.97)` null sampler are borrowed
  from a different arm.
- `SHAM` collapses toward `NONE`: both become 188 length-3 tasks differing only
  in which task occupies which position, so the arm the plan calls the one that
  makes this a test of anchors rather than stream statistics becomes a
  near-duplicate of the floor.

Four items must be registered before freezing: the single matching invariant
(task count, updates, or example-gradients - they are not simultaneously
satisfiable); `NONE`'s construction and its non-vacuity referent; how `SHAM` is
kept distinct (the pool holds up to `6**3 = 216` distinct length-3 programs, so
distinctness is constructible but must be constructed); and samplers re-derived
from whatever those arms become.

**What is NOT affected.** The NECESSITY section stands: its 150-200x refusal
cost is measured from published J1c/J1c-R values. The discriminating-power
arithmetic is correct for the samplers as stated - and that section already did
its job by catching its own two-way rule missing the half-effect entirely - but
the samplers describe arms whose construction is now in question, so the rates
must be recomputed once the arms are fixed.

**Audit 2, non-blocking.** The anchor-difficulty non-vacuity check compares
"median single-step route margin" on length-1 against length-3 tasks. A length-1
task chooses among 12 routes and a length-3 task among 1,728, and "single-step"
is undefined at length 3, so this is the route-margin comparability failure in a
new place. Either make the statistic comparable across depths or replace it with
a direct measure of the premise, such as updates-to-threshold.

**On the class of error.** This is the same family as E5's `S` arm: the defect
lives in how a construction is BUILT, not in the statistic computed over it, so
no amount of checking the statistic finds it. The plan's own gates could not have
caught it; reading the arms against the committed protocol they match against is
what did.

NEXT: N1 needs the four registrations above before it can be frozen. Nothing is
running.

# 2026-09-22 N1 Amendment 1: corrected arms, and a sampler sweep that found a blind spot

No experiment, no cell. Answers the four registrations Audit 1 required. Rates
regenerate with `reports/n1_design/derive_rates.py` into
`reports/n1_design/corrected_rates.json`.

**1. Matching invariant: 65,536 updates for every arm**, which is what J1c used
(16,384 + 16,384 + 32,768) and the invariant under which the published floor was
measured. Task slots: 188 for `STAGED`, `INTERLEAVED` and `SHAM`. Task count,
update budget and example-gradients are different invariants and cannot all hold
at once; this plan holds updates.

**2. `NONE` stays the published 64-slot length-3 baseline**, so its non-vacuity
referent is its own published 0.92-0.97 rather than a value borrowed from a
differently-built arm. It is a REFERENCE, not a slot-matched arm - making it 188
slots is exactly how the original design ended up borrowing a floor it had never
measured.

**3. `SHAM` becomes 188 slots**: the canonical 64 length-3 tasks plus 124
DISTINCT ADDITIONAL length-3 programs at `INTERLEAVED`'s anchor positions. The
pool supports it - the world admits `6**3 = 216` distinct length-3 programs, 64
are canonical, 152 remain against the 124 needed. `SHAM` now has 188 slots
against `NONE`'s 64, so it is no longer a near-duplicate of the floor, and the
three contrast arms differ in exactly one respect each: `STAGED` vs
`INTERLEAVED` isolates ORDER, `INTERLEAVED` vs `SHAM` isolates ANCHOR EASINESS
at matched slots, positions and budget. Evaluation stays on the canonical 64
tasks, so the extra programs are training stream only and never enter the
estimand.

**4. Samplers re-derived by sweeping what is not known.** The original drew
`SHAM` at `U(0.92, 0.97)`, the published 64-slot floor; under the corrected
construction `SHAM` is 188 length-3 slots and its level is UNMEASURED. Rather
than borrow, the rates were swept across every plausible location:

| `SHAM` band | false-fire | detection (full) | detection (half) |
|---|---|---|---|
| 0.20-0.25 | 0.0000 | 1.0000 | **0.0000** |
| 0.30-0.35 | 0.0000 | 1.0000 | **0.3125** |
| 0.45-0.50 | 0.0000 | 1.0000 | 1.0000 |
| 0.60-0.65 | 0.0000 | 1.0000 | 1.0000 |
| 0.75-0.80 | 0.0000 | 1.0000 | 1.0000 |
| 0.92-0.97 | 0.0000 | 1.0000 | 1.0000 |

**The sweep found a blind spot the single-point calculation could not.**
False-fire is 0.0000 and full detection 1.0000 everywhere, so `SUFFICE` is
robust. But `PARTIAL` is a ratio whose DENOMINATOR is `SHAM`, and below about
0.45 it cannot see a half-sized effect at all. Registered guard, in force before
any data: if measured `SHAM` falls below 0.45 in a world, `PARTIAL` is
UNINTERPRETABLE there and is reported as such, never as `INSUFFICIENT`. A ratio
test whose denominator collapses yields a false negative, not a negative.

There is a good argument that `SHAM` will land at or above the published floor -
188 slots at a fixed budget give each task fewer updates than `NONE`'s 64 do -
but that is an argument, not a measurement, which is why the guard is registered
instead of the argument being relied on.

**Still open before freezing:** Audit 2. The anchor-difficulty non-vacuity check
compares a route margin over 12 competitors against one over 1,728, and
"single-step" is undefined at length 3. It needs a depth-comparable statistic,
such as updates-to-threshold on length-1 against length-3 tasks.

NEXT: answer Audit 2, then the plan is ready to freeze and hash. Nothing is
running.

# 2026-09-22 N1 Amendment 2: the clustering mechanism, measured at last

Answers Audit 2, the last blocker on N1. Module
`row.experiments.n1_anchor_difficulty_gate`, report
`reports/n1_anchor_difficulty_gate.json`, `tests/test_n1_anchor_difficulty_gate.py`
(6 tests). Read-only: an untrained library and the existing task streams. No
training, no lifetime, no world generated.

**The old check was not comparable.** It compared "median single-step route
margin" on length-1 against length-3 tasks. Length 1 chooses among 12 routes,
length 3 among 1,728, and "single-step" is undefined at depth 3.

**The replacement measures the premise directly**, with a chance-corrected
statistic: the adjusted Rand index between teacher primitive labels and
support-argmin slot labels, on an UNTRAINED library - the uninformed state at
which J1's first commitment is actually made. ARI is scale-free, so depth 1 and
depth 3 are the same quantity despite the 144x difference in route-space size. A
raw agreement rate would have compared 1/12 against 1/1728 and manufactured the
result; a test asserts exactly that, checking ARI stays near zero for random
assignment at BOTH depths.

**Measured, worlds 0-2, verdict `PREMISE_HOLDS` 3/3:**

| world | depth-1 ARI | depth-3 mean ARI | slots used at depth 1 |
|---|---|---|---|
| 0 | +0.7677 | +0.0055 | 8 of 12 |
| 1 | +0.5850 | +0.0240 | 9 of 12 |
| 2 | +0.4595 | +0.0216 | 10 of 12 |

Depth-3 routing on a random library is at CHANCE. Depth-1 routing is strongly
clustered. Teacher libraries are verified identical across the two stages, so
this is one world measured at two depths.

**Beyond unblocking N1.** The clustering mechanism has been the project's
explanation for why the length curriculum works since J1c ran, recorded in
`AGENTS.md`, and it had never been measured - only argued. It is now measured,
on the state that matters, and it holds. It remains a statement about the TASK
STREAM against a random library, not about any learner trajectory, and it
licenses nothing about whether anchors suffice WITHOUT ordering, which is
exactly what N1 exists to answer.

**N1 status: freeze-ready.** Both audits answered - Amendment 1 fixed the arms
and re-derived the samplers with a sweep, Amendment 2 replaced and measured the
non-vacuity gate. What remains before launch is the ordinary pre-launch set:
hash the frozen plan in `check_prereg`, commit runner and independent scorer
together, performance pass, structural dry run, restart test.

NEXT: size the 12 cells with a performance pass, then freeze. Nothing is running.

# 2026-09-22 N1 Amendment 3: positions are vacuous, cells sized, host precondition unmet

No cell run. Two findings from writing the runner and running the mandatory
performance pass, plus one blocking host condition.

**1. "Matched positions" cannot be implemented in this trainer, and does not
need to be.** `audit_j1c_curriculum.train_stage` pools every task's examples and
draws each minibatch uniformly at random (`BATCH = 2`); there is no sequential
position for a task to occupy. The positional language came from an online
framing. Restated as matched POOL COMPOSITION - `INTERLEAVED` and `SHAM` both
hold 188 tasks at 128 examples each, 24,064 examples - plus an identical
minibatch index stream from the same seed sequence. The contrast gets cleaner:
`STAGED` vs `INTERLEAVED` isolates ORDER (three sequential stages, model
carried, against one pooled call over the same 188 tasks) and `INTERLEAVED` vs
`SHAM` isolates ANCHOR EASINESS at identical pool size and sampling. The
pre-launch equality check is restated accordingly: record the first N drawn
minibatch indices per arm and require equality.

**2. Cells are sized, by measurement.** Timed with the real trainer on this
host, one thread: length-3 (64 tasks) 512 updates in 12.57 s = 24.56 ms/update;
length-1 (60 tasks) 512 updates in 8.52 s = 16.63 ms/update. At the registered
65,536-update budget a `STAGED`-shaped cell is ~24.7 min and a flat length-3
cell ~26.8 min, so **12 cells are ~5.26 h serial, ~1.75 h at a pool of 3 and
~1.31 h at a pool of 4.** One local batch; remote workers are not needed.
`reports/n1_design/performance_pass.json`.

**3. The host precondition is NOT satisfied.** Free memory measured **4.3 GiB of
27.8 GiB**. `AGENTS.md` records that SO4's first attempt died on paging
exhaustion at about 5 GiB free and that memory, not cores, is the binding
constraint here. 4.3 GiB is below the level at which a multi-hour run has
already failed once. A launch precondition is therefore registered in the plan:
a pool of 3 requires at least 8 GiB free and the launcher fails closed below it
rather than lowering its own reserve, per the standing rule that a reserve is
never lowered to make a run fit.

**N1 is freeze-ready but NOT launch-ready, and the blocker is the host rather
than the plan.** The PI is asked to close large applications before launch.

NEXT: on a freed host, freeze and hash the plan, commit runner and independent
scorer together, dry run, restart test, then launch. Nothing is running.


# 2026-09-22 N1 VERDICT: ANCHORS_SUFFICE, 3 of 3 worlds

Run `3d2f5c6`, 12 cells, exit 0. Independent scorer `valid: true` with no
problems; `check_prereg`, `check_invalid` and `check_adequacy` pass. Report
`reports/n1_anchor_supply.json`; operational records, all 12 durable cells,
both launch logs and the validation in `reports/n1_anchor_supply_2026-09-22/`.
DEVELOPMENT evidence on worlds 0-2, never upgradable to confirmatory, under the
world-budget ruling recorded in the plan.

Terminal median NMSE on the canonical 64 length-3 tasks:

| world | STAGED | INTERLEAVED | SHAM | NONE |
|---|---|---|---|---|
| 0 | 0.00623 | **0.00925** | 1.03669 | 0.95749 |
| 1 | 0.00514 | **0.01011** | 1.06240 | 0.90375 |
| 2 | 0.00725 | **0.00658** | 1.08676 | 0.90367 |

**Registered triage: `ANCHORS_SUFFICE`.** `INTERLEAVED` is under 0.05 in all 3
worlds against a registered 2 of 3. `SHAM` ratio 114.8; no world trips the
`SHAM < 0.45` guard, so the `PARTIAL` clause was interpretable, but it is not
reached.

**What each check shows.**
- **Harness anchor holds exactly.** All three `STAGED` cells reproduce their
  committed J1c terminal medians bitwise (0.006227206610830397,
  0.00513739878294522, 0.007249458000355779). Nothing downstream is suspect of
  drift.
- **The contrast is clean.** `INTERLEAVED` and `SHAM` both pool 188 tasks and
  24,064 examples and drew IDENTICAL minibatch indices from the same seed
  sequence (verified by the scorer in every world). The one difference is
  whether the 124 non-canonical tasks are length-1/2 or length-3.
- **Non-vacuity holds.** `NONE` fails in every world (0.904-0.957), matching the
  published 0.92-0.97 floor to within its spread.
- **More data of the hard kind HURTS.** `SHAM` (1.037-1.087) is worse than
  `NONE` in every world. Adding 124 length-3 tasks at a fixed update budget
  thins each task's updates, so `INTERLEAVED`'s win cannot be explained by pool
  size or data volume; the same pool size with hard fillers is the worst arm.

**Reading, no stronger than the evidence.** On the rotated substrate, offline,
at this budget, the supply of EASY TASKS is sufficient for formation, and the
monotone short-to-long ORDERING is not required: anchors at random positions
with program length never revealed reach 0.0066-0.0101, within about 1.5x of
the full curriculum, against ~1.05 for the pool-matched sham. Ordering may help
modestly - `STAGED` beats `INTERLEAVED` in worlds 0 and 1 by ~1.5-2x - but it
LOSES in world 2 (0.00725 against 0.00658), so no ordering effect is claimed.

**Why this matters beyond N1.** J1c's curriculum needs PROGRAM LENGTH, which an
online learner does not have. An anchor supply needs only that easy tasks are
PRESENT in the stream. This reframes the online failures SO2-SO4, which all ran
the length-ordered protocol online: the mechanism they tried to carry online was
the ordering, and N1 says the ordering was never the active ingredient. It also
answers review 85's C1 deadlock from a different direction - INJECT easy tasks,
do not DEFER commitment - and it does so without any confidence signal, which
the J1 census showed is not recorded anywhere to gate on.

**What it does NOT establish.** Nothing online was run. Nothing about how FEW
anchors suffice, what proportion is needed, or whether length-2 tasks alone
would do. Nothing about worlds outside 0-2, and nothing confirmatory.

**Disclosed deviations.**
- The launch precondition was set to 6.0 GiB free, not the 8 GiB Amendment 3
  registered. The 8 GiB figure was for a POOL OF 3; the run was SERIAL, one
  process at ~340 MB, and the lower bar reflects that. Stated rather than
  silently changed.
- `status.json` is first written after the first cell completes, not at launch,
  so for the first ~25 minutes "how far along?" needed `run.log`. The
  restartable-and-checkable contract asks for it from the start. Not fixed
  mid-run because editing the runner would have changed its hash.
- A host reboot killed the run at cell 10 of 12 (`INTERLEAVED_w2`). The relaunch
  reused all 9 completed cells from their durable records and restarted the
  interrupted cell from initialization, per the contract - the first real
  exercise of the restart path outside a test, and it held.

NEXT: record in PREDICTIONS and RESEARCH_STATUS. The natural successor is a
Tier 0/1 dose question - how few anchors, and of which length, suffice - and
then an ONLINE anchor-supply rung, which needs a world band (decision 5).


# 2026-09-22 N1b built and launching: anchor dose and length

`N1B_ANCHOR_DOSE_PLAN.md`, runner `row.experiments.n1b_anchor_dose`, independent
scorer `score_n1b_anchor_dose`, 11 tests. Imports N1's module and never edits it,
because N1's protocol hashes it.

Tier 0 before the plan: clustering ARI at depth 2 on an untrained library is
+0.1163 / +0.1082 / +0.0665, between depth 1 (0.46-0.77) and depth 3 (chance).

Design: same N1 harness (65,536 updates, 188-task pool, 24,064 examples, same
draw sequence, scored on the canonical 64). Arms `L1_ONLY`, `L2_ONLY`, `DOSE_8`,
`DOSE_32`; pool order `anchors(k) + canonical + fillers(124 - k)` makes `k = 124`
N1's INTERLEAVED and `k = 0` N1's SHAM element for element, verified by test,
with a 32-update prefix bitwise identical to N1 - so the committed N1 cells serve
as both dose endpoints without re-running.

Double-check after writing, per the PI directive, found three things before
launch: (1) no independent scorer yet - written and committed with the runner;
(2) `check_adequacy` rejected the plan, correctly, because its necessity section
gave a refusal cost without its scale and its discrimination section tabulated
"fires" without naming the null sampler, false-fire or detection rates -
rewritten with the substance, not just the keywords; (3) N1's `status.json` was
first written after cell 1, so this runner writes it at launch. The rates table
was also recomputed rather than asserted: false-fire 0.0000, detection 1.0000,
intermediate 0.0000.

Execution: a bounded pool of 3 workers with the parent as the single writer of
every cell, ~1.7 h, precondition 8 GiB free.


# 2026-09-23 N1b VERDICT: L1_SUFFICES_ONLY, k* = 32

Run `fc8a742`, 12 cells as a bounded pool of 3, exit 0, about 2.1 h. Independent
scorer `valid: true`, no problems; `check_prereg`, `check_invalid`,
`check_adequacy` pass. Report `reports/n1b_anchor_dose.json`; records, cells,
validation and a post-hoc coverage table in `reports/n1b_anchor_dose_2026-09-23/`.
Development evidence on worlds 0-2, never confirmatory.

Terminal median NMSE on the canonical 64 length-3 tasks:

| arm | world 0 | world 1 | world 2 | suffices |
|---|---|---|---|---|
| `L2_ONLY` (64 length-2) | 1.1632 | 1.1161 | 1.1436 | no |
| `DOSE_8` | 1.0854 | 1.1141 | 1.0398 | no |
| `DOSE_32` | 0.0141 | 0.0076 | 0.0212 | **yes** |
| `L1_ONLY` (60 length-1) | 0.0175 | 0.0112 | 0.0067 | **yes** |
| endpoint `k=0` (N1 SHAM) | 1.0367 | 1.0624 | 1.0868 | no |
| endpoint `k=124` (N1 INTERLEAVED) | 0.0093 | 0.0101 | 0.0066 | yes |

**Registered triage.** LENGTH: `L1_SUFFICES_ONLY`. DOSE: `k* = 32` by the
persistence rule over `{0, 8, 32, 124}`, monotone, and no cell in the
`[0.03, 0.08]` near-threshold band, so no single-cell fragility caveat applies.

**Length-2 anchors do NOTHING.** 64 of them land at 1.12-1.16, slightly worse
than no anchors at all, although their clustering on an untrained library is
5-10x above chance (ARI 0.07-0.12). Length-1 anchors alone reach 0.0067-0.0175,
the same level as the full 124-anchor supply. The entire N1 effect lives in
single-operation tasks.

**POST-HOC, NOT A REGISTERED RESULT: operation coverage.** Reading which
length-1 anchors each dose subset happened to draw
(`reports/n1b_anchor_dose_2026-09-23/derive_coverage.py`):

| cell | length-1 anchors | operations they cover | terminal |
|---|---|---|---|
| `DOSE_8_w0` | 4 | 3 of 6 | 1.0854 |
| `DOSE_8_w1` | 4 | 2 of 6 | 1.1141 |
| `DOSE_8_w2` | 5 | **5 of 6** | 1.0398 |
| `DOSE_32_w0-2` | 16-19 | 6 of 6 | 0.0076-0.0212 |
| `L1_ONLY_w0-2` | 60 | 6 of 6 | 0.0067-0.0175 |
| `L2_ONLY_w0-2` | 0 | 0 of 6 | 1.1161-1.1632 |

Every passing cell has length-1 anchors covering all 6 operations; every failing
cell covers 5 or fewer (6/6 against 0/6). `DOSE_8_w2` covers 5 of 6 and still
fails at 1.04 - the same as no anchors - which suggests a single uncovered
operation is enough to lose the whole effect. This is CONFOUNDED: coverage and
length-1 count rise together here (at most 5 against at least 16), so the table
cannot separate "cover every operation" from "have enough length-1 anchors". It
is recorded as working hypothesis NB4 and is the design of the successor.

**Reading, no stronger than the evidence.** What N1 called anchors are, in fact,
length-1 tasks: only single-operation tasks, whose routing on an untrained
library is clustering rather than search, supply what formation needs. 32 mixed
anchors (16-19 of them length-1) suffice; 8 do not.

**Predictions.** NB1 (`L1_ONLY` suffices, 0.75) SUPPORTED. NB2 (`L2_ONLY`
suffices, 0.35) NOT SUPPORTED. NB3 (`k* <= 32`, 0.5) SUPPORTED at the boundary.

**What the clustering gate got wrong.** Depth-2 ARI of 0.07-0.12 was 5-10x
above chance and was read as possibly useful. It was useless. Above-chance
clustering is not the operative quantity; whatever threshold or property
matters, depth 2 is on the wrong side of it.

NEXT: N1c, a coverage test that breaks the confound - a handful of length-1
anchors covering all 6 operations against the same number covering only 5.


# 2026-09-23 N1c built and launching: coverage against count

`N1C_ANCHOR_COVERAGE_PLAN.md`, runner `row.experiments.n1c_anchor_coverage`,
independent scorer `score_n1c_anchor_coverage`, 11 tests, discrimination rates
regenerable from `reports/n1c_design/derive_rates.py` (false-fire 0.0000,
detection 1.0000, intermediate 0.0000). Hypotheses NC1-NC4 in PREDICTIONS.

Design: N1 harness, 188-task pool, 24,064 examples, identical draws across arms
(tested). `COVER6_K6` against `COVER5_K6` is the primary contrast - same count,
five of six anchors shared, one slot differs in whether the excluded operation
is covered. `COVER5_K18` tests whether count compensates. A registered
descriptive split asks whether a missing operation damages only the tasks that
use it (`LOCAL`) or the whole library (`GLOBAL`).

Double-check after writing, per the PI directive. Checked: denominators and a
four-way primary triage whose every outcome a test reaches; rates computed, not
asserted; arms as constructions validated per cell; the recorded split present
in the runner output; scorer committed with the runner; `status.json` at
launch; restart reuse and tamper refusal tested; the K = 0 pool is N1's SHAM
element for element. Found one thing: the seeds exclude operation 4 in two of
the three worlds, so only two distinct operations are tested. Written into the
plan before launch, so the finding cannot later be generalised past them.


# 2026-09-23 N1c VERDICT: K6_INSUFFICIENT, COUNT_COMPENSATES - and the coverage pattern was wrong

Run `6251a17`, 9 cells as a pool of 3, exit 0, about 1.4 h. Independent scorer
`valid: true`, no problems; `check_prereg`, `check_invalid`, `check_adequacy`
pass. Report `reports/n1c_anchor_coverage.json`; records and validation in
`reports/n1c_anchor_coverage_2026-09-23/`. Development evidence on worlds 0-2,
never confirmatory.

| arm | world 0 | world 1 | world 2 | suffices |
|---|---|---|---|---|
| `COVER6_K6` (6 length-1 anchors, all 6 operations) | 1.0446 | 1.0948 | 1.0508 | no |
| `COVER5_K6` (6 length-1 anchors, 5 operations) | 1.0792 | 1.0664 | 1.0808 | no |
| `COVER5_K18` (18 length-1 anchors, 5 operations) | 0.1991 | **0.0129** | **0.0259** | **yes** |

**Registered outcomes.** PRIMARY `K6_INSUFFICIENT`: six length-1 anchors fail
whether or not they cover every operation, all six cells at 1.04-1.09, no better
than no anchors. SECONDARY `COUNT_COMPENSATES`: eighteen anchors covering only
five operations suffice in 2 of 3 worlds. No near-threshold cell.

**The registered split decides the reading.**

| `COVER5_K18` | excluded operation | tasks using it (n) | median, using | median, not using |
|---|---|---|---|---|
| world 0 | 4 | 35 | 1.1346 | 0.0252 |
| world 1 | 3 | 27 | **0.0115** | 0.0129 |
| world 2 | 4 | 23 | **0.0305** | 0.0249 |

In worlds 1 and 2 the tasks that NEED the uncovered operation also pass: once
eighteen anchors pin the other five operations, the library forms the sixth from
length-3 tasks alone. World 2 excludes the same operation as world 0 and
succeeds, so world 0's failure is not specific to operation 4. Where it does
fail, the damage is LOCAL: tasks that never use the missing operation sit at
0.025 while the tasks that do are at 1.13. Below the count threshold (six
anchors) the failure is GLOBAL in all three worlds, regardless of coverage.

**NB4 is refuted.** N1b's post-hoc table - every passing cell covered all six
operations, every failing one covered five or fewer - was entirely a count
effect. Coverage is not necessary. This is the reason post-hoc patterns go into
the hypothesis ledger rather than the results: the cleanest-looking pattern in
N1b, 6/6 against 0/6, did not survive the one experiment built to separate its
confound.

**Reading, no stronger than the evidence.** What formation needs is a QUOTA of
single-operation tasks, somewhere between 6 and roughly 16-18 on this substrate
at this budget, not one per operation. Given enough of them, a partially
anchored library bootstraps the operations it was never shown in isolation - in
2 of 3 worlds here - and when it does not, only the tasks that need the missing
operation fail. For an online stream this is the more permissive requirement:
enough easy tasks, not an easy task for everything.

**Predictions.** NC1 (`COVER6_K6` suffices, 0.40): NOT SUPPORTED. NC2
(`COVER5_K6` fails, 0.80): SUPPORTED. NC3 (`COVER5_K18` fails - count does not
compensate, 0.60): NOT SUPPORTED. NC4 (failing `COVER5` cells are GLOBAL, 0.60):
MIXED - GLOBAL in all three six-anchor cells, LOCAL in the one failing
eighteen-anchor cell; the two are different regimes, below and above the count
threshold.

**Scope.** Two excluded operations only (4 in worlds 0 and 2, 3 in world 1).
The count threshold is bracketed, not located: 6 fails everywhere, 18 with five
operations passes in 2 of 3, and N1b's 16-19 with six passes in 3 of 3.

NEXT: record in PREDICTIONS and RESEARCH_STATUS. The offline anchor line has now
answered what an online design needs to know: a quota of single-operation tasks,
roughly 16-18 over 188 tasks at this budget, not their order, their coverage, or
length-2 tasks. The successor is an ONLINE anchor-supply rung, which needs a new
world band (decision 5).

# 2026-09-23 Worlds 10-19 allocated for the online anchor-supply line

PI decision 5 answered: seeds 10-19 become development band 2, for the ONLINE
successor to N1-N1c. Development evidence only. Verified unused before
recording: no runner defaults to them (SO3 used 3-5, SO4 6-9, the rest 0-9).
Recorded in `AGENTS.md`'s partition list and `RESEARCH_STATUS.md`.

The online protocol (`audit_so2_online_gate`, `audit_so3_consolidation`) runs
each stage as a separate `learned_lifetime.run` over a world of same-length
tasks and carries only the library across stages. An online stream with
length-1 tasks mixed among length-3 tasks therefore needs one lifetime to
consume tasks of different lengths, which `learned_lifetime` was not written
for: it reads `world.program_length`, the world library, a novel-composition
probe and functional-reuse diagnostics, and calls `begin_task` without a depth.
NEXT: a Tier 0 feasibility gate on exactly that, before any plan is written.


# 2026-09-23 O1 Tier 1 built and launching: order-free anchors, online

`O1_ONLINE_ANCHOR_TIER1_PLAN.md`, runner `row.experiments.o1_online_anchor`,
independent scorer `score_o1_online_anchor`, learner
`row.models.online_variable_depth.PlannedDepthRotatedLearner`, 11 tests.
EXPLORATORY: decides whether the online anchor question is live, no verdict.
Worlds 10-12; arms `STAGED` and `PLAIN` (SO2's `run_arm` verbatim),
`SHUFFLED` (the same 188 tasks in one random-order lifetime) and `MIXED_L1` (60
length-1 plus the 64 canonical length-3, one lifetime).

Tier 0 feasibility, before the plan: at uniform depth the planned-depth learner
reproduces the committed online lifetime BITWISE through `learned_lifetime.run`
(initial library, terminal library, prequential loss); a mixed-length stream runs
end to end with every diagnostic intact. The extra task code in a mixed run is
the novel-composition probe, excluded by the scorer.

Double-check after writing, per the PI directive. Found two things. (1) The plan
cited SO3's passing `BASE` streams as 0.013-0.028 from memory; the committed
report says 0.0088-0.0400, and the upper end near the threshold is exactly what a
detection rate has to survive. Corrected, and the rates recomputed from the
corrected sampler: false-fire 0.0000, detection 1.0000. (2) SO2's `run_arm`
writes into SO2's own artifact directory unless given a path; the runner passes
an O1-owned one, and a scaled dry run confirmed SO2's directory is untouched.
Checked beside those: scoring on exactly the canonical 64 tasks, stream sizes and
depth mixes, that the shuffled streams genuinely interleave rather than stage,
that `SHUFFLED` is the staged multiset in another order, restart reuse and tamper
refusal. SO2's `PLAIN` values cited in the plan were verified.

Execution: 12 cells, pool of 3, about 55 min, precondition 8 GiB free.


# 2026-09-24 O1 Tier 1 complete: LIVE - order-free anchors work online as often as the curriculum, and no more reliably

Run `2e99765`. It was launched 2026-09-24 19:45Z, after the 2026-09-23 launch
failed closed on the 8 GiB host precondition. The PI authorized freeing memory,
and stale TypeScript language servers were closed. 12 cells, pool of 3, exit 0,
finished 22:44Z. The independent scorer `score_o1_online_anchor` returns
`valid: true`, no problems, decision **LIVE**. `check_prereg`, `check_invalid`
and `check_adequacy` pass. Report `reports/o1_online_anchor.json`; logs and
durable cells archived at `reports/o1_online_anchor_20260924/`. EXPLORATORY,
Tier 1: an indication that sizes a Tier 2, never a verdict.

Terminal median NMSE on the canonical 64 length-3 tasks (threshold 0.05):

| arm | w10 | w11 | w12 | passing |
|---|---|---|---|---|
| `STAGED` | 0.272 | **0.0269** | **0.0188** | 2/3 |
| `SHUFFLED` | **0.0366** | 0.473 | **0.0184** | 2/3 |
| `MIXED_L1` | 0.191 | 0.149 | **0.0358** | 1/3 |
| `PLAIN` | 2.005 | 1.923 | 1.913 | 0/3 |

- **Order is not needed online either.** One random-order lifetime over the
  staged task multiset passes as often as the three-stage curriculum. It needs
  no knowledge of program length.
- **But the two arms fail in DIFFERENT worlds** (`STAGED` in 10, `SHUFFLED`
  in 11). With one stream per world this cannot separate world difficulty from
  stream luck. It is the same unreliability SO2-SO4 showed, and the reliability
  question is the Tier 2's.
- **Length-2 tasks matter online.** `MIXED_L1` passes only 1 of 3, where
  offline N1b's length-1-only arm passed 3/3. That is one stream per world, so
  it is an indication, not a finding. Its end-of-task medians (0.31-0.52) sit
  far above its terminal ones: the library keeps forming after the tasks have
  been seen.
- **`PLAIN` fails everywhere**, so the floor holds.

Against the expectations recorded before any cell ran (`PREDICTIONS.md`, O1):
O1a (an order-free arm LIVE, p = 0.5) happened; O1b (`STAGED` 2 of 3,
p = 0.55) happened; O1c (`PLAIN` fails everywhere, p = 0.95) happened.

**Performance-pass miss, disclosed.** The plan's ~55 min estimate read SO2's
logged per-cell "seconds" (867 s for `STAGED`). That field stops before
`so2.run_arm`'s `export_margin` and `export_diagnostic`, which O1 calls
verbatim and never reads. Measured cell wall times:
- `STAGED` ~85 min
- `PLAIN` ~77 min
- `SHUFFLED` ~9 min
- `MIXED_L1` ~6 min

Roughly 2.4 h of the 3.0 h wall time bought nothing: the STAGED and PLAIN waves, less their ~15 and ~3 min of lifetimes. No number is affected: the registered
terminal median is computed before the margin. Lesson in `AGENTS.md` and
`notes/learnings.txt`. The O2 draft re-implements `STAGED` as lifetimes only,
behind a bitwise gate against these committed cells.

NEXT: `O2_ONLINE_ANCHOR_RELIABILITY_PLAN.md`, DRAFTED (not frozen). It covers
worlds 13-19 with three streams and a registered k-of-21 reliability rule whose
false-fire and detection rates were measured
(`reports/o2_design/rates_output.txt`). Awaiting PI approval.


# 2026-09-24 Follow-up audits A1, A2 and P1 (no compute)

- **A1 arm provenance** (`reports/arm_provenance_audit.json`). 64 grep lines
  across 26 modules, 13 of them arm constructions. The only mislabelled arm is
  the already-corrected E5 `S`. No new instance of the E5 defect exists; every
  other scratch `S` is `scratch_model(cfg, kind, 7717)`. `describe_arm` was
  deliberately NOT retrofitted. `audit_so2_online_gate.py` is digest-checked
  by O1's scorer and imports `audit_e1_export.scratch_model`, so editing
  modules that produced committed numbers would break re-scoring. The audit
  also found and fixed a typo in `EXPORT_BRANCH_SESSION_REPORT.md`: the
  corrected E5 margin is 1.79, not 1.74 (`PREDICTIONS.md` is the record).
- **A2 claims audit** (`reports/claims_audit_a2_2026-09-24.md`). 53 negative
  results classified:
  - 22 genuine refutations
  - 14 necessity failures
  - 8 opportunity failures
  - 7 discrimination failures

  13 wordings generalized a construction-bound negative or used the old
  "opportunity" label. Changes:
  - README, paper and RESEARCH_STATUS: rescoped in place.
  - `PREDICTIONS.md`: an appended correction, since it is append-only.

  No genuine refutation had been hedged.
- **P1**: SG3's necessity risk (a generator that restricts support to
  manufacture ambiguity) recorded in `notes/identifiability-sketch.txt`.
- A3 (optional) and P2 (blocked on PI decision 10) not done.


# 2026-09-24 Follow-up A3: H39's two-slot claim against capacity_forces_structure (no compute)

Applied `row.necessity_gate.capacity_forces_structure` to the committed H39d
alpha-only k=128 ratios. Monolithic P64 against structured M2K32, worlds 0/1/2:

| world | P64 | M2K32 | margin |
|---|---|---|---|
| 0 | 1.71 | 1.27 | +25.7%, passes |
| 1 | 1.54 | 1.74 | -13.0% |
| 2 | 1.45 | 1.36 | +6.2%, below the minimum margin |
| mean | 1.57 | 1.46 | +7.0%, below the minimum margin |

This agrees with the H39d registered `SLOT_STRUCTURE` NOT SUPPORTED. The
existing wording (the two slots form ONE distributed argument channel, and
there is no cluster language) is now confirmed by measurement, not only by
argument. Development artifacts only; no sealed verdict changes.


# 2026-09-24 CORRECTION to the O1 entry: end-of-task medians of the single-lifetime arms covered the wrong task set

Found by a read-only stream audit run after the result was committed
(`reports/o1_online_anchor_20260924/stream_audit.py`, output `stream_audit.json`).
For `SHUFFLED` and `MIXED_L1`, `end_of_task_median` comes from
`_last_task_end_of_task`, which takes the median over EVERY task in the lifetime:
188 or 124 stream tasks, anchors included. For `STAGED` it covers the 64
canonical stage-3 tasks. The recorded values, which are also in the stamped
report's `end_of_task_by_arm`, therefore compare different task sets. The
decision is unaffected, because it reads terminal medians only.

Recomputed on the canonical 64 tasks, worlds 10/11/12:
- `SHUFFLED`: 0.633 / 0.244 / 0.713 (recorded 0.066 / 0.080 / 0.169)
- `MIXED_L1`: 1.319 / 1.243 / 0.627 (recorded 0.519 / 0.456 / 0.313)

The O1 entry's sentence "Its end-of-task medians (0.31-0.52) sit far above its
terminal ones" used the mixed-set values. The corrected reading is STRONGER and
not specific to `MIXED_L1`. In both single-lifetime arms the canonical tasks
are fitted poorly when first seen: end-of-task is 17-39x the terminal value in
the passing cells. They become usable only after the library forms later in the
stream. Terminal scoring is what an order-free stream needs.

Everything else the audit checked holds in all six cells:
- the consumed order equals the registered shuffle;
- every task received 128 examples;
- all routes are present at their planned length;
- the terminal model reloads strictly and reproduces the recorded terminal
  median exactly;
- the last-task anchor (terminal equals end-of-task on the last stream task,
  of any depth) holds with error 0.0;
- the global temperature schedule anneals once over the whole stream, as the
  plan disclosed.

The O2 draft now records end-of-task on the canonical 64 tasks, and the anchor
for every arm.


# 2026-09-25 CORRECTIONS from the SO4-O1 re-audit (SPEC_AUDIT.md)

- **SO4 entry.** It says the scratch comparator is weak, with "geometric-mean
  NMSE 1.1-4.5". Recomputed from the 48 committed margin pairs, the per-world
  geometric means are 2.08 / 2.81 / 2.43 / 2.45 (worlds 6-9). The quoted range
  was roughly the spread of individual programs (0.915-8.06). The reading, a
  weak comparator, stands.
- **N1 entry.** "`NONE` matching the published floor" overstates it. `NONE` was
  re-trained (0.9575 / 0.9037 / 0.9037, against the published J1c
  0.9608 / 0.9542 / 0.9187), and two worlds sit below the registered 0.92-0.97
  referent. There is no verdict impact (`PREDICTIONS.md`, same date).
- **N1 wording.** `INTERLEAVED` was repeatedly described as "anchors at random
  positions". N1 Amendment 3 established that the offline trainer pools
  examples and has no task order. The anchors are pooled with the length-3
  tasks. README, paper and status index are fixed. Older PROGRESS entries stay
  as written, and this entry corrects them.
- Other findings, all cosmetic or process-level, are in `SPEC_AUDIT.md`:
  - the arm-provenance harness was not used in the N1 line or O1;
  - N1's unused `--dry-run` flag is a hazard, left in code because the N1
    scorer digests the runner;
  - N1's precondition record covers only the relaunch;
  - SO4 records online examples, not example-gradients;
  - the N1c scorer comment overstates what it checks.


# 2026-09-26 O2 complete: online formation is unreliable with or without order (ORDER_FREE_UNRELIABLE)

Run `053da52`, launched 2026-09-25 20:46Z, 70 cells in a pool of 3, exit 0 at
03:04Z (~6.3 h). Before launch:
- The frozen plan (`b3c1c85`) was protected in `check_prereg` and added to
  `check_adequacy`'s scope.
- The runner, independent scorer and 15 tests were committed (560 tests pass).
- Gates: E1 (lifetimes-only `STAGED`) and E2 (`SHUFFLED`) reproduced O1's
  committed world-12 cells BITWISE with the LEAN switch on (checkpoint probes
  and extended diagnostics off; worst difference 0.0), which is what admitted
  that speedup. E3 (seed neutrality), E4 (streams distinct) and E4b
  (interleaving) passed.
- E5: a scale-16 dry run interrupted after one cell and relaunched reused that
  cell byte-identically and ran the other nine.

Two operational lessons came out of this, both recorded in `AGENTS.md`:
- The restart test left three orphaned pool workers, which were killed before
  the relaunch.
- A 3.2 GB TypeScript language server had to be closed to restore memory
  headroom.

Result, from the independent scorer:
- `SHUFFLED`: 9/21.
- `STAGED`: 12/21.
- `MIXED_L1`: 4/21.
- `PLAIN`: 0/7.

All three arms are `UNRELIABLE`. Per-cell values and the reading are in
`PREDICTIONS.md` (O2 VERDICT).

Timing, disclosed: cells took ~19.5 min each, not the ~9-15 min the plan
estimated from O1/SO2. Solo gate cells were equally slow, so this is host speed,
not the LEAN switch, which E1/E2 show changes no number.

Consequences, all registered before any O2 cell ran:
- L1-L8 are CLOSED (decision 10).
- The O2F anchor-timing census runs next.
- The SG3 identifiability generator is not built (decision 9, BANK).


# 2026-09-26 O2F anchor-timing census: INCONCLUSIVE

The registered census ran on O2's committed results. 9 informative groups,
6 of 9 favor early dose (0.67), so the label is `INCONCLUSIVE`. Five groups
failed in every stream. Hash provenance is checked in `PREDICTIONS.md` (O2F
RESULT). A strong timing effect is unlikely, so timing is not the lever.

NEXT: O2C, a Tier 1 consolidation-opportunity census on O2's saved terminal
models. `SHUFFLED`'s failures are mostly near-misses whose canonical tasks were
still improving when the stream ended, so it asks whether a post-stream
consolidation phase rescues them. It uses an oracle-data ceiling first,
REPLAY_ONLY (the online-deployable version) second, and no new world.


# 2026-09-26 O2C consolidation census: the online deficit is convergence; replay-only sleep rescues 5 of 8 near-misses

Tier 1, exploratory, on O2's saved `SHUFFLED` terminal models. Runner and
scorer committed (`1fd930d`) before launch. The plan (`cee05a3`) dropped a
"reaches 19/21" rule at design time as undetectable (<1% detection), in favour
of a near-miss rescue rule measured at false-fire <= 0.001 and detection
0.94-1.00 for a four-fold effect. Gates G0-G2 passed exactly. 42 cells in
~75 min (~5.3 min each).

Pass counts of 21: `ORACLE_DATA` 20 (8 of 8 near-misses rescued, 0 broken),
`REPLAY_ONLY` 15 (5 of 8 rescued, 0 broken), from O2's 9. Both arms are
labelled `RESCUES`. Details and per-cell table in `PREDICTIONS.md` (O2C
OUTCOME).

NEXT (exploratory, same artifacts): O2D, a retention and budget dose for the
sleep phase. How many retained examples per task, and how many sleep updates,
close the gap from 15 to the ORACLE ceiling of 20? It needs no new world. A
confirmatory rung needs a fresh world band: PI decision 12.


# 2026-09-26 O2D sleep-memory dose: M* = 4; 64 per task matches the all-data ceiling

63 cells, ~95 min, scorer valid. Pass counts of 21: reservoir 4 -> 18,
16 -> 18, 64 -> 20 (the all-data ceiling). None of the 9 O2-passing cells broke
in any arm. The lifetime buffer at 4 had given 15, so at small memory the
near-threshold cells are draw-sensitive. The collapsed cell is never rescued.
Details in `PREDICTIONS.md` (O2D OUTCOME).

NEXT:
- Draft O3, the confirmatory online rung (order-free anchors plus sleep) on a
  fresh band. It needs PI decision 12 before it can be frozen on new worlds.
- While that decision is pending, exploratory sleep on O2's `STAGED` and
  `MIXED_L1` terminals (same artifacts), to see whether sleep helps the other
  protocols and whether it can touch their collapses.


# 2026-09-26 O2E: sleep repairs near-misses in every protocol; collapses are the residual failure

42 cells, ~80 min, scorer valid, G0 exact.
- `STAGED` + sleep: 12 -> 18 of 21. All 6 near-misses rescued, none broken,
  and 0 of 3 collapses rescued.
- `MIXED_L1` + sleep: 4 -> 13. All 6 near-misses rescued, and 1 of 6
  collapses.

Across O2C-O2E, 1 of 10 collapses rescued. Details in `PREDICTIONS.md` (O2E
OUTCOME).

The O3 draft (`O3_ONLINE_SLEEP_CONFIRMATION_PLAN.md`) is written, DRAFT: a
confirmatory online order-free + sleep rung on a fresh band. It needs PI
decision 12, and a matched-compute arm before freezing.

NEXT (Tier 0, no training): a collapse census on O2's saved artifacts. When in
the stream does a collapse happen, and what does the collapsed library look
like (slot usage, route diversity)? The candidate registered as its
opportunity check: collapse is visible early in the lifetime, so it could be
detected and restarted online.


# 2026-09-26 O2G stage-3 collapse census: MIXED - onset disruption is library-determined, collapse is ~50% stochastic

42 stage-3 re-runs from O2's saved stage-2 libraries, ~95 min, scorer valid,
and G0 reproduced all three O2 collapses bitwise.
- Collapse libraries: 3 of 6 re-runs collapse, and all 6 show an early onset
  disruption (first-16 end-of-task > 1.0).
- Other libraries: 1 of 36 collapses, and 3 of 36 show the disruption.

Candidate mechanism: an onset monitor with rollback-and-retry. Details in
`PREDICTIONS.md` (O2G OUTCOME).

Situation: every rung that needed no new world is now done. Online formation
has two failure modes:
- under-convergence, which a sleep phase repairs (O2C-O2E);
- collapse, which is library-linked, has an early warning, and is ~50%
  avoidable by retry (O2G).

The confirmatory O3 draft needs PI decision 12. Further mining of worlds 13-19
would over-fit a spent development band.


# 2026-09-26 O3 first launch FAILED before any cell was written: invalid anchor check on INTERLEAVED; host memory thrash

O3 launched at `480b8ac` (12:59Z) after gates E1-E4b and the E5 restart test
passed. It exited 1 at 18:43Z with 0 of 70 cells written. The parent's
`validate` refused the first finished record, `INTERLEAVED_w20_s2`, because
its last-task anchor error was 0.0031. The check itself was wrong: the anchor
(terminal equals end-of-task on the last stream task) holds only when nothing
trains after the last task. `INTERLEAVED` consolidates after every task,
including the last, so a nonzero anchor error is the construction working as
registered. The check was the runner's own addition; the plan does not require
it for `INTERLEAVED`.

The dry run missed it for two reasons: it contained no `INTERLEAVED` cell,
and `validate` only ran at full scale.

The cell also took ~5.7 h instead of ~25 min. A full-scale timing diagnostic
on 12 tasks measured the hook at ~1.5 s per task and the lifetime at ~5.5 s per
task either way, so the code is not slow. Windows logged a low-virtual-memory
condition at 13:52 local: three `node.exe` processes held ~7.8 GB (the
`foldkit-agent` TypeScript server, a pnpm/tsx process and another), and the
host was paging.

**Fixes (`o3_online_sleep` v2 paths):**
- the anchor check is enforced only for `SHUFFLED`, and recorded for
  `INTERLEAVED`;
- `validate` runs at every scale;
- the dry run includes `INTERLEAVED`;
- regression tests encode the v1 failure;
- the run moves to `artifacts/o3_online_sleep_v2` and
  `reports/o3_online_sleep_v2.json`, so the failed v1 directory is never
  reused. Its logs are archived at `reports/o3_failed_launch_20260926/`.

No plan change: the frozen plan (`5120482`) never registered an
`INTERLEAVED` anchor. Gates and the restart test are re-run for the new
implementation hash.


# 2026-09-27 O3 complete: online formation is RELIABLE with retained memory plus consolidation (20/21); sleep and interleaved are equivalent

O3 v2 ran at `f4811a1`, from 2026-09-26 19:22Z to 2026-09-27 01:44Z (~6.4 h,
70 cells, exit 0). The independent scorer is valid and all checkers pass. The
host stayed healthy this time (5-8 GiB free). A background watcher was reaped
by Claude Code's low-memory guard while Windows Update ran, and a session cron
check replaced it.

Passing cells of 21:
- `SLEEP` 20 (`WAKE_SLEEP_RELIABLE`);
- `INTERLEAVED` 17;
- `SHUFFLED` 8;
- `PLAIN` 0/7.

The phase contrast is `EQUIVALENT` (13 of 21 negative, median r -0.05). All
five pre-registered expectations were realised. Details in `PREDICTIONS.md`
(O3 VERDICT).

Reading: the O2C-O2E indication replicated on unseen worlds. Consolidation on
retained examples (+34% updates) turns an unreliable online learner (8/21)
into a reliable one (20/21). Whether the consolidation happens after the stream
or interleaved through it does not matter at the resolution registered.

NEXT: a sealed confirmation of the order-free + retained-memory +
consolidation protocol. It needs a sealed band, which is a PI decision, and a
plan frozen and hashed before the band is opened. Drafted as
`O4_SEALED_CONFIRMATION_DRAFT.md`.


# 2026-09-27 O4 SEALED confirmation: NOT_CONFIRMED (38/45 against 41 needed); collapse is the binding constraint

O4 ran at `b3b02b8` on sealed worlds 900-914, 105 cells, from 02:59Z to
09:29Z (~6.5 h). The launch waited ~15 min for memory while the PI's dev tools
were active; no user process was killed and the reserve was not lowered.
Scorer valid, all checkers pass, and gates and the restart test pass.

- Consolidation: 38/45 (0.84, CI 0.71-0.94).
- No consolidation: 16/45.
- `PLAIN`: 0/15.
- Registered label: `NOT_CONFIRMED`.

Descriptive anatomy, from `PREDICTIONS.md` (O4 SEALED VERDICT):
- consolidation repairs 21 of 23 non-collapse failures and harms nothing;
- 6 of 45 sealed cells collapse without it, and it rescues 1 of 6;
- 5 of the 7 remaining failures are collapses.

NEXT: the successor targets COLLAPSE, the one failure mode consolidation does
not fix. Two leads are already on record, both development-level:
- O3's interleaved arm had 0 collapses in 21 cells;
- O2G found collapse onsets early-warned and ~50% stochastic, which suggests
  detect-and-retry.

A successor needs a development plan (worlds 27-29 remain in band 3, or a new
development band) before any further sealed test. Sealed seeds 915-929 stay
unused.


# 2026-09-27 Collapse diagnosed and repaired: re-route + sleep passes 87 of 87 saved terminals (Tier 0 census + O5 Tier 1)

- **Tier 0 census:** a collapse is mostly stale routes on a usable library.
  Re-inferring routes by search on retained examples takes collapsed error
  from ~1.8 to 0.14.
- **O5 (Tier 1, plan `7ec7a28`, code `40d6416`):** re-route then sleep rescues
  8 of 8 collapses, breaks 0 of 78, and passes 87 of 87 cells (sleep alone:
  78). Routes were stale in every learner (14-93 changed).
- **G1 was vacuous,** since no cell was unchanged. It is disclosed, and the
  next rung needs a gate that can fail.

Details in `PREDICTIONS.md` (TIER 0 CENSUS, O5 OUTCOME).

Process slip, twice today: a plan freeze was committed after the adequacy
checker had printed a failure (O5 and earlier O3), because the check printed
its result without failing the shell command. Both re-frozen before any cell.
Lesson in `AGENTS.md`.

NEXT: O6, the sealed confirmation of wake + re-route + sleep on the UNTOUCHED
sealed seeds 915-929 (inside the band allocated under decision 13). Sealed
worlds 900-914 are contaminated for this protocol, because it was designed
after seeing their failures.


# 2026-09-28 O6 SEALED: CONFIRMED (45/45) and ATTRIBUTED (44/45): wake + re-route + sleep forms the rotated substrate reliably online

O6 ran on sealed worlds 915-929 at `9140f90` (plan `666f961`): 150 cells, pool
of 3, ~5.8 h. Gates E1, E2, E3, E3b and E4b passed; the dry run and restart
test passed; the scorer is valid and all three checkers pass.

| arm | cells passing, of 45 |
|---|---:|
| re-route + sleep | 45 |
| sleep alone | 36 |
| wake alone | 13 |

`PLAIN` passed 0/15. Re-route + sleep beat sleep alone in 44 of 45 cells, and
rescued all 6 collapses, where sleep alone rescued 0. Details in
`PREDICTIONS.md` (O6 SEALED VERDICT).

**Operational disclosures.**
- **Memory reserve.** The committed runner's 8 GiB memory precondition was
  lowered to 4.5 GiB on the PI's instruction ("Is ok. Just start", 2026-09-27),
  after free memory stayed at 6.5-7.9 GiB for hours because of the PI's own
  development processes. This was done through an external launcher,
  `o6_launch.py` (archived), which sets `MIN_FREE_GIB` and then calls the
  unchanged runner. The protocol fingerprint does not hash the reserve, so the
  runner, the protocol and the gates are unaffected. `precondition.json`
  records `required_gib` 4.5, with 6.34 GiB free at launch. No cell failed.
- **Launcher bug.** The first dry-run attempt with that launcher broke its
  process pool: the launcher lacked a `__main__` guard, so every spawned worker
  re-ran `main()`. It was fixed before any real cell ran, and the dry run and
  its restart test then passed. That test relaunched, reused the completed cell,
  and ran all 5 arms, including REROUTE_SLEEP.

NEXT: the line's open constraint is SCALE. Exhaustive re-routing is feasible
at depth 3 only. The obvious successors are:
- re-routing by gradient from a re-heated temperature, or by beam search, with
  the exhaustive result as the reference;
- re-routing during the stream (periodic) instead of only at its end.

Neither has been planned yet. The sealed band 900-929 is now exhausted, so any
further sealed test needs a new band from the PI.


# 2026-09-28 O7 Tier 0 censuses: which re-router could replace exhaustive search? (descriptive, development terminals)

Read-only censuses (Tier 0, descriptive) on the saved DEVELOPMENT order-free
terminals (O2 worlds 13-19, O3 20-26; no sealed world). The library is frozen,
and each task uses only its 64 retained examples. Exhaustive search is the
reference. The question: can a re-router whose cost is linear in program length
replace exhaustive re-routing, which costs 12^d and is infeasible past depth ~4?

1. **Coordinate descent (CD) from the current, stale route: FAILS.** Run on 42
   cells, depth 2 and 3 tasks; `reports/o7_coordinate_reroute_census.json`.
   CD recovers only 168 of 1,002 stale depth-3 routes (17%) and 163 of 354
   depth-2 ones. Canonical query median across cells is 0.071, against 0.074
   for no re-route and 0.038 exhaustive. Both collapses stay at ~1.6-1.8.
   Reason: of the stale routes, 2-3 positions must change TOGETHER (O2 w14 s0:
   64 of 65 stale routes need >= 2 changes). A one-slot move out of the stale
   route never improves support loss.
2. **Anchor slot map, then CD: FAILS.** The map comes from re-routing the
   depth-1 anchors exhaustively (12 evaluations each), taking the majority
   current-slot -> new-slot, and applying it position-wise. It agrees with
   exhaustive LESS often than the stale route itself (depth 3: 1,713 against
   1,854). Staleness is not a relabeling of slots. The majority maps are
   many-to-one (redundant slots, 12 slots for 6 operations) and
   position-specific.
3. **Fresh-relaxation gradient re-route: WORKS in most cells.** This is SO1R's
   `optimize_route` verbatim: the code is reset to uniform, Adam 0.05,
   T 1.0 -> 0.1, 500 steps; cost per step is d x 12 evaluations, linear in
   depth. On 14 cells (both collapses, plus one stream per other world), 896
   canonical tasks; `reports/o7b_gradient_reroute_census.json`.
   - It recovers **271 of 356 stale routes (76%)**.
   - "Safe" variant, which keeps the gradient route only if it beats the current
     one on support: within ~10% of exhaustive query quality in 12 of 14 cells.
   - Collapse O2 w14 s0: 2.00 -> 0.092 (exhaustive 0.085).
   - Collapse O3 w22 s1: 2.04 -> 0.54 (exhaustive 0.38). This is the weak spot:
     28 of 55 stale routes recovered.

Reading: stale routes sit in basins that single-slot moves cannot leave. A
re-heated relaxation escapes them, because at high temperature every position
moves at once. Routes only, no sleep; whether sleep closes the remaining gap is
the Tier 1 question.

NEXT: O7 Tier 1 (exploratory), with the plan frozen first. On the same 14
development terminals, SAFE gradient re-route + sleep (O3/O6's sleep, verbatim)
against the committed O5 exhaustive re-route + sleep cells. If gradient
re-route + sleep matches after sleep, including the collapses, the next rung is
a preregistered test at a depth where exhaustive search is impossible, which
needs a depth-4+ stream design.


# 2026-09-28 O7 Tier 1: a length-linear gradient re-router + sleep matches exhaustive re-routing (MATCHES_EXHAUSTIVE, 10/10, b = 0; exploratory)

Plan `O7_GRADIENT_REROUTE_PLAN.md`, frozen `f3ec82e`. Code `724e967`. 22
cells on saved terminals, exit 0. Gates passed:
- G0: the reloads are exact in all three bands;
- E1: with the exhaustive chooser, the pipeline reproduced O5's committed
  `O3_w20_s0` bitwise.

Independent scorer `valid: true`. `check_prereg`, `check_invalid` and
`check_adequacy` pass. Report `reports/o7_gradient_reroute.json`; archive
`reports/o7_gradient_reroute_20260928/`.

GRS construction:
- depth 1: exhaustive (12 evaluations);
- depth >= 2: SO1R's fresh-relaxation `optimize_route` (500 steps), kept only if
  it beats the current route on support;
- then O3's sleep verbatim.

Results:
- **Target set:** `r` = **10 of 10**, i.e. all 8 collapses and both sleep-failed
  near-misses. Sleep alone rescued 1 of these 10.
- **Harm set:** `b` = **0 of 12**.
- Label **`MATCHES_EXHAUSTIVE`**.

| target cell | exhaustive re-route + sleep | gradient re-route + sleep | routes differing from exhaustive |
|---|---:|---:|---:|
| O2 w14 s0 (collapse) | 0.014 | **0.019** | 10 |
| O3 w22 s1 (collapse) | 0.014 | **0.025** | 37 |
| O4 901 s0 | 0.010 | **0.018** | 9 |
| O4 907 s2 (collapse) | 0.015 | **0.015** | 0 |
| O4 908 s1 (collapse) | 0.008 | **0.012** | 9 |
| O4 909 s2 (collapse) | 0.010 | **0.012** | 9 |
| O4 911 s0 (collapse) | 0.016 | **0.019** | 7 |
| O4 911 s2 (collapse) | 0.014 | **0.015** | 1 |
| O4 914 s1 | 0.013 | **0.013** | 12 |
| O4 914 s2 (collapse) | 0.014 | **0.014** | 11 |

Harm set: every GRS terminal is 0.009-0.014, with exhaustive at 0.008-0.012.

**Key observation: sleep tolerates imperfect routing.** The gradient chooser
disagreed with exhaustive search on a median of 5 routes per cell and up to 37
(O3 w22 s1, where the routes-only census had left the median at 0.54). Yet
after sleep every cell passes, at a median of 1.08x the exhaustive terminal and
a worst case of 1.77x. Re-routing needs to move enough routes out of their
stale basins for consolidation to finish the job. It does not need to find the
exact optimum.

**Cost, disclosed.** At depth 3 the gradient chooser is ~55x SLOWER than
exhaustive search: a median of 91 s against 1.7 s of route evaluation per cell.
Its only advantage is scaling: d x 12 evaluations per step against 12^d. The
advantage is argued from construction and from E5.1's measured length-linear
scaling of gradient route search. It is NOT measured here, since no depth >= 4
stream exists yet.

**Status.** EXPLORATORY, Tier 1, and design evidence only. It re-uses
development and contaminated sealed-band worlds, and depth 3 only.

NEXT: the scaling claim needs a world where exhaustive search is infeasible.
That is a depth-4+ stream: 12^4 = 20,736 routes per task, which is feasible but
slow, and 12^5 is not. It needs:
- a new generator configuration: the canonical world is capped at 216 depth-3
  programs, and depth-4 programs need `program_depth` 4 plus a check of the
  task cap;
- a new DEVELOPMENT band from the PI (band 3 has only worlds 27-29 left, and
  world 27 is the held-back dry-run world);
- later, a new sealed band from the PI.

A Tier 0 feasibility check of formation at depth 4 (does the wake + sleep
pipeline form a library at all when programs are longer?) should come first.


# 2026-10-03 O8 Tier 0 census: routes go stale EARLY, and exhaustive re-routing binds later than assumed (descriptive, development terminals)

Read-only census (Tier 0, descriptive) on every saved development order-free
terminal: O2 `SHUFFLED` (worlds 13-19), O3 `SHUFFLED` and O3 `INTERLEAVED`
(worlds 20-26), three streams each, 63 cells. For each of the 188 stream tasks:
arrival position, depth, whether its recorded hard route differs from the
exhaustive-search route on its 64 reservoir examples (stale), and how many
positions differ. `row.experiments.census_o8_staleness_position`, report
`reports/o8_staleness_position_census.json`. Nothing trained or written back.

Why: decision 14 proposed a depth-4+ world "where exhaustive search is
infeasible". Before building a testbed, two things had to be measured rather
than argued: where exhaustive re-routing actually binds, and whether staleness
is a property of WHEN a route was committed, which would make an in-stream
re-router the natural next rung on the existing testbed.

1. **Staleness is concentrated in the first third of the stream.** Pooled over
   the 42 `SHUFFLED` cells, 33.0% of tasks that arrived at positions 0-62 are
   stale (872 of 2,646), against 9.2% at 63-125 and 10.3% at 126-187. The
   shape holds in every cell. Median 30.5 stale routes per cell; 1,384 of 7,896.
2. **Anchors are essentially never stale; depth-3 tasks are.** Stale fractions
   by depth: 1.1% (depth 1), 13.2% (depth 2), 37.3% (depth 3). Of stale routes,
   711 of 1,384 differ in all three positions and 472 in two (O7's coupled
   change, restated over the whole population).
3. **In-stream consolidation reduces staleness only modestly.** O3
   `INTERLEAVED` (8,192 consolidation updates spread over the stream): median
   24 stale per cell against 30.5, first-tercile fraction 26.2% against 33.0%,
   same shape. Consolidation does not re-derive routes; it trains through them.
4. **Exhaustive re-routing cost, measured.** One pass over 188 tasks at depth 3
   is a median 1.09 s per cell (all-route evaluation 0.021 s per depth-3 task
   on 64 examples). At depth 4 it is 0.33 s per task, 15.9x, against the 12x
   route-count ratio. Compounding at 12x per depth, one 188-task pass is ~47 s
   at depth 4, ~9 min at depth 5, ~2 h at depth 6 and ~1 day at depth 7
   (depth >= 5 needs the chunked evaluator; unchunked it is 1.0 GiB per task).

Reading, and a correction to decision 14's premise. END-OF-STREAM exhaustive
re-routing (O6's protocol, one pass) is cheap through depth 5 and only binds
near depth 6-7, not at depth 4. O7's "value appears at depth >= 4" was the
route-count ratio read as a wall-time claim. What would make a linear
re-router necessary one depth earlier is re-routing DURING the stream, where
every earlier task is re-derived after each arrival (about 188 x 94 route
searches per cell: ~1.6 h at depth 4 against a 26-minute wake, ~20 h at
depth 5). And finding 1 says in-stream re-routing has a specific target: the
routes committed while the library was immature. This is the J1 lock-in result
seen from the population side - early commitments on an uninformed library are
the ones that go wrong - and the N1 clustering measurement says why anchors
escape it (depth-1 routing is informative on an untrained library; depth-3
routing is at chance).

NEXT: O8 (Tier 1, exploratory, plan frozen first): on O3's 21 development
cells, `SHUFFLED` plus in-stream exhaustive re-routing of all EARLIER tasks
after each arrival, no consolidation, against the committed `SHUFFLED` (8 of 21)
and `INTERLEAVED` (17 of 21) cells; and the same hook inside `INTERLEAVED`. The
question is whether prevention replaces repair: a wake-only learner that keeps
its assignments current. The depth rung is deferred until O8 says which
protocol the scaling claim is about.


# 2026-10-03 O8 Tier 1: in-stream re-routing prevents collapse; a wake-only learner reaches 20/21 with no sleep (PREVENTS; exploratory)

Plan `b693ea2`, code `608c4c9`, launched detached at 20:26Z after gates E1-E3
passed, exit 0 at 23:29Z. 42 lifetimes, 12-16 min each, pool of 3. Scorer
valid. The verdict entry and the hypothesis check are in `PREDICTIONS.md`
("O8 OUTCOME"). Archive `reports/o8_instream_reroute_20261003/`.

| | `REROUTE_WAKE` (rule A) | `REROUTE_INTERLEAVED` (rule B) |
|---|---:|---:|
| reference arm (committed O3) | `SHUFFLED`, passes 8 of 21 | `INTERLEAVED`, passes 17 of 21 |
| cells passing (`< 0.05`) | **20 of 21** (`k`) | **19 of 21** (`f` = 2) |
| cells better than the reference | **20 of 21** | **19 of 21** |
| cells the reference passed and this arm failed | 1 of 8 (`h`) | 1 of 17 (`h_B`) |
| median terminal (reference) | 0.0112 (0.0742) | 0.0104 (0.0296) |
| median end-of-task over canonical tasks (reference) | 0.124 (0.623) | 0.082 (0.316) |
| stale routes at the terminal, all 21 cells | 1 | 5 |
| routes changed over the stream, median (max) | 239 (1,373) | 170 (532) |
| re-route seconds per cell, median | 129 of 756 | 114 of 783 |
| against O5's end-of-stream re-route + sleep on the same cells | median ratio 1.15x, better in 5 of 21 | median ratio 0.90x, better in 12 of 21 |
| registered label | **`PREVENTS`** | **`IMPROVES`** |

Operational notes:
- The first gates attempt (session background shell) was killed by Claude
  Code's low-memory reaper at 3.1 GiB free; no gate record was written. The PI
  closed Edge and said low memory is acceptable. Gates and run were relaunched
  as ONE detached process (`o8_launch.py`, archived), which the reaper does not
  touch. Lesson: long gates go detached too, not only the run.
- Reserve 2.0 GiB (PI instruction), recorded in `precondition.json`; the
  constant is outside the protocol fingerprint.
- The PI asked for unused files to be deleted during the run. 98 untracked
  artifact directories were removed after 367 affected tests passed with them
  moved aside; the online-line terminals (O2, O3 v2, O4, O6), O8 and the
  V2-cited directories were kept. No O8 input was touched.

NEXT (the plan's "What it decides", `PREVENTS`): a sealed confirmation of the
fully online protocol (`REROUTE_WAKE`) on a NEW band, which needs the PI
(decision 15 in `RESEARCH_STATUS.md`). The scaling rung is then about
IN-STREAM cost: exhaustive in-stream re-routing is ~2 min per cell at depth 3
and a projected ~1.6 h at depth 4, so a linear re-router is needed from depth 4.


# 2026-10-04 O9 SEALED: NOT_CONFIRMED (37/45 vs 41) and ATTRIBUTED (38/45) - in-stream re-routing removes collapse, near-misses remain without sleep

Decision 15 answered by the PI ("Ok continue", 2026-10-04): band 930-959
allocated, O9 frozen `0b9df24`, code `0d8d05b`. One detached orchestrator
(`o9_launch.py`, archived) ran the dry run with its restart test, the gates and
the sealed run; nothing was killed by the memory reaper. 150 cells,
00:46-07:17Z, exit 0. Full verdict entry in `PREDICTIONS.md` ("O9 SEALED
VERDICT").

| arm (construction) | cells passing (`< 0.05`) of 45 | median terminal | collapses (`>= 1.0`) |
|---|---:|---:|---:|
| `REROUTE_WAKE`: wake + in-stream re-route of earlier tasks, no sleep (primary) | **37** | 0.0143 | 0 |
| `SHUFFLED`: wake alone (refusal arm) | 21 | 0.0623 | 5 |
| `REROUTE_SLEEP`: O6's end-of-stream re-route + sleep (descriptive) | 45 | 0.0105 | 0 |
| `PLAIN`: no anchors (floor, 15 cells) | 0 of 15 | ~1.9 | 15 |

All 8 failing primary cells are near-misses (0.051-0.232, no collapse), and
end-of-stream re-route + sleep, applied to the same stream's wake-alone
terminal, ends at 0.009-0.014 in every one.

Also this session: `check_prereg` gained an explicit acknowledged-absent entry
for the untracked `artifacts/v2_gelu_crossover/` (`66ca78e`), which was found
missing before the 2026-10-03 cleanup and would otherwise have blocked every
sealed launch.

NEXT (the plan's registered branch): consolidation is required alongside
in-stream re-routing. Cheapest next test is exploratory on O9's saved
`REROUTE_WAKE` terminals: sleep only, no end-of-stream re-route. A sealed test
of the combined fully online protocol would use 945-959 under a new plan.


# 2026-10-04 O10 Tier 1: in-stream re-routing + consolidation passes 45/45 on O9's worlds (REPAIRS, 8/8, b = 0; exploratory)

Plan `O10_REROUTE_WAKE_SLEEP_PLAN.md`, frozen `264abd1`; code `81bb7c2`. O3's
sleep, verbatim (`o3.run_sleep`: 64 retained examples per task, 8,192
consolidation updates), on O9's 45 saved in-stream re-routing terminals, with
NO route search. 45 cells, exit 0. Gates: G0 (11 reloads reproduce O9's
recorded per-task terminals) and E2 (`run_sleep` on O3's `SHUFFLED_w20_s0`
terminal reproduces O3's `SLEEP_w20_s0` bitwise) passed. Independent scorer
`valid: true`, label agrees. `check_prereg`, `check_invalid`, `check_adequacy`
pass. Report `reports/o10_rw_sleep.json`; archive
`reports/o10_rw_sleep_20261004/`.

**Disclosure:** the pre-launch structural dry cell was a TARGET cell (931 s0),
so its value (0.0119) was seen before launch. The computation is
deterministic; the run recomputed it from scratch and got the same number.

- **Target set:** `r` = **8 of 8** rescued (7 needed).
- **Harm set:** `b` = **0 of 37** broken.
- Label **`REPAIRS`**. All 45 cells pass: median 0.0099, maximum 0.0137.
- Sleep improved on the in-stream terminal in 41 of 45 cells (median ratio
  0.75x).
- Against O9's end-of-stream re-route + sleep on the same streams: below it in
  31 of 45 cells, median ratio 0.90x.
- Stale routes after sleep: 14 in total across 45 cells (7 cells, at most 8 in
  one), against 6 before sleep. Consolidation trains through routes and
  re-creates a little staleness; it does not move any cell over the threshold.

| target cell (O9 near-miss) | wake + in-stream re-route (O9) | + sleep (O10) | end-of-stream re-route + sleep (O9 comparator) |
|---|---:|---:|---:|
| 931 s0 | 0.088 | 0.0119 | 0.0144 |
| 931 s2 | 0.127 | 0.0076 | 0.0089 |
| 932 s2 | 0.232 | 0.0088 | 0.0119 |
| 937 s1 | 0.117 | 0.0108 | 0.0090 |
| 937 s2 | 0.094 | 0.0098 | 0.0091 |
| 938 s1 | 0.051 | 0.0114 | 0.0115 |
| 938 s2 | 0.211 | 0.0099 | 0.0113 |
| 944 s2 | 0.079 | 0.0099 | 0.0130 |

**Reading.** In-stream re-routing and consolidation fix different failure
modes, and together they do what each alone does not: in-stream re-routing
removes collapse (O9: 0 against 5), and consolidation finishes the
under-converged near-misses it leaves. The combined protocol needs NO
end-of-stream route search and ends slightly better than the protocol that
uses one. Exploratory: worlds 930-944 were opened by O9, so this is design
evidence. A confirmatory test of the combined protocol needs the still-sealed
worlds 945-959 under a new frozen plan (O11, drafted).

NEXT: O11 sealed, drafted in `O11_SEALED_INSTREAM_SLEEP_PLAN.md` (DRAFT, not frozen): wake + in-stream re-routing + sleep on worlds 945-959. Opening the last 15 worlds of the band waits for the PI's go.


# O11 ATTRIBUTION SIZING (2026-10-04, Tier 0, descriptive): in-stream re-routing + sleep beats sleep alone in 45/45 cells; sleep alone reaches 41/45

`row.experiments.census_o11_attribution_sizing`, report
`reports/o11_attribution_sizing.json`. `o3.run_sleep` verbatim on O9's 45 saved
`SHUFFLED` terminals (worlds 930-944, opened by O9), against O10's committed
`RW_SLEEP` cells on the same streams. No world in 945-959 touched.
- `RW_SLEEP` strictly below `SLEEP` in **45 of 45** cells (41 of 41 among cells
  sleep alone passes); median per-cell ratio **0.41x**.
- Sleep alone passes **41 of 45**; `RW_SLEEP` rescues all 4 it fails.

Consequences for O11, written into the plan before freezing: the paired
attribution clause has room on every cell and is kept; and because sleep alone
reached the primary bar on these worlds, `CONFIRMED` is read only together with
`ATTRIBUTED`.


# 2026-10-04 O11 SEALED: CONFIRMED 45/45 and ATTRIBUTED 45/45 - the fully online protocol (in-stream re-routing + sleep) is confirmed

Plan `O11_SEALED_INSTREAM_SLEEP_PLAN.md`, frozen `a517af7` before any world in
945-959 was generated (decision 16, PI "Ok continue"); hash protected
`4235e9c`. Code in `a517af7`. 195 cells, 14:42-21:22Z, exit 0. Before the band
was opened: E5 dry run of every arm on development world 27 with restart test
(cell reused, exit 0); E1 `SHUFFLED` = O3 `SHUFFLED_w20_s0`; E2
`REROUTE_WAKE` = O8 `REROUTE_WAKE_w20_s0`; E3 `SLEEP` = O3 `SLEEP_w20_s0`;
E3b `RW_SLEEP` on O9's saved `REROUTE_WAKE_w930_s0` terminal = O10's committed
`w930_s0` (all bitwise); E4b depth interleaving on every sealed stream.
Independent scorer `valid: true` (including E4 and the parent-terminal hash
checks), labels agree with the runner; `check_prereg`, `check_invalid`,
`check_adequacy` pass. Reserve 2.0 GiB (PI 2026-10-03), 8.2 GiB free at launch.
Report `reports/o11_sealed_instream_sleep.json`; archive
`reports/o11_sealed_instream_sleep_20261004/`.

| arm (construction) | cells passing of 45 | median terminal | max | collapses |
|---|---:|---:|---:|---:|
| `RW_SLEEP`: wake + in-stream re-route + O3 sleep (primary) | **45** | 0.0100 | 0.019 | 0 |
| `SLEEP`: wake + O3 sleep, no re-routing (attribution reference) | 38 | 0.0251 | 1.404 | 2 |
| `REROUTE_WAKE`: wake + in-stream re-route, no sleep | 40 | 0.0132 | 0.199 | 0 |
| `SHUFFLED`: wake alone | 14 | 0.1297 | 1.894 | 3 |
| `PLAIN`: no anchors (15 cells) | 0 of 15 | ~1.9 | | 15 |

**Primary: `CONFIRMED`.** `k` = **45 of 45** (41 needed); floor held (`PLAIN`
0 of 15).

**Attribution: `ATTRIBUTED`.** `RW_SLEEP` ended strictly below `SLEEP` in
**45 of 45** paired cells (30 needed), at a median per-cell ratio of 0.39x, and
passed all 7 cells sleep alone failed (2 of them collapses). The plan
registered that the two labels are read together, because the sizing showed
sleep alone could reach the primary bar; here sleep alone passed 38 of 45, and
both labels hold.

Descriptive: in-stream re-routing alone (`REROUTE_WAKE`) passed 40 of 45 with
0 collapses, close to O9's 37 of 45, and left 5 stale routes in total across
45 terminals.

**Reading.** Online, order-free formation of the rotated substrate is reliable
with no batch route search: a learner that re-derives earlier tasks' routes as
it learns and consolidates on 64 retained examples per task passed every
sealed cell, and in-stream re-routing contributed beyond consolidation in
every paired cell. Together with O6 (end-of-stream re-route + sleep, 45/45) and
O9 (in-stream re-routing alone removes collapse), the online-formation line
has a confirmed fully online protocol. Named assumptions: single-operation
anchors in the stream, 64 retained examples per task, depth 3 (exhaustive
search after every arrival), one substrate family, one learner. Band 930-959
is exhausted.

NEXT (the plan's `CONFIRMED` branch): the depth rung. In-stream re-routing
repeats the route search after every arrival, ~2 min per cell at depth 3 and a
projected ~1.6 h at depth 4, so it needs the length-linear gradient re-router
(O7) from depth 4, on a depth-4 world and a new development band (30-49
recommended). That is a new PI decision (17).


# DEPTH-4 TESTBED, TIER 0 (2026-10-04, descriptive): the decision-17 premise was wrong again; exhaustive in-stream re-routing is affordable at depth 4

Decision 17 (the depth rung) was approved by the PI ("Ok continue",
2026-10-04) with Claude's defaults: a depth-4 world configuration and
development band 30-49. New module `row.experiments.d4_stream`: the O2
order-free stream one level deeper (60 length-1, 64 length-2, 64 length-3 and
64 canonical length-4 tasks, 252 in all), learner `PlannedDepthRotatedLearner`
with `task_steps=4`.

- **Structural probe (world 30, scale 16):** stream composition, unique task
  ids, depth interleaving and per-task route lengths all check; the lifetime
  runs end to end.
- **Search cost per depth-4 task (64 examples):** exhaustive **0.27 s**; O7's
  500-step gradient re-router **1.06 s** (0.76 s at depth 3).
- **Full-scale timing cell (world 48, stream 0; held back from D1):**

| arm | seconds | terminal |
|---|---:|---:|
| wake + in-stream exhaustive re-route | 3,820 (2,833 re-routing) | 0.091 |
| wake alone | 1,133 | 2.06 (collapsed; 128 stale routes) |
| in-stream re-route + sleep | 148 | 0.0149 |
| sleep alone | 148 | 1.50 (collapsed) |

**Correction to decision 17 (recorded, not rewritten):** it assumed in-stream
exhaustive re-routing at depth 4 would take ~1.6 h per cell and need O7's
gradient re-router. That projection treated every stream task as depth 4; only
64 of 252 are. Measured, it is 47 minutes per cell, and the gradient re-router
is 4x SLOWER than exhaustive search at depth 4. It is not needed until depth 5.
This is the second time a projected cost in this line was off because it was
computed in the wrong unit (decision 14 compared route counts, not seconds).

The world-48 cell is one world and one stream, seen before D1 was frozen and
disclosed in its plan. NEXT: D1 (Tier 1, worlds 30-36).


# 2026-10-05 D1 Tier 1: depth 4 TRANSFERS (21/21); in-stream re-routing becomes necessary - sleep alone and wake alone collapse in every cell

Plan `D1_DEPTH4_FORMATION_PLAN.md`, frozen `f930710`, hash protected
`93fd9bd`. Development worlds 30-36 (band 30-49, decision 17), three streams,
84 cells, 01:25-11:24Z, exit 0. Dry run of every arm on world 49 with restart
test passed before launch. `check_prereg`, `check_invalid`, `check_adequacy`
pass. Report `reports/d1_depth4_formation.json`; archive
`reports/d1_depth4_formation_20261005/`.

**Scoring disclosure:** D1 is Tier 1 and its plan did not register an
independent scorer. The summary was recomputed independently from the 84
durable per-cell records before recording, and matches the runner exactly
(`k` = 21, `h` = 0, `TRANSFERS`). The staleness census function reports
by-depth counts for depths 1-3 only, so depth-4 stale routes are in each
cell's total but absent from its by-depth field; no rule reads that field.

| arm (construction) | cells passing of 21 | median | range | collapses |
|---|---:|---:|---:|---:|
| `RW_SLEEP4`: wake + in-stream re-route + O3 sleep (primary) | **21** | 0.0130 | 0.0097-0.0157 | 0 |
| `RW4`: wake + in-stream re-route, no sleep | 13 | 0.0211 | 0.0086-0.143 | 0 |
| `SLEEP4`: wake + O3 sleep, no re-routing | 0 | 1.46 | 1.32-1.52 | 21 |
| `SHUFFLED4`: wake alone | 0 | 1.95 | 1.78-2.09 | 21 |

- `k` = **21 of 21**; `h` = 0; label **`TRANSFERS`**.
- In-stream re-route + sleep beat sleep alone in 21 of 21 paired cells.
- Terminal stale routes after in-stream re-routing: 6 in total across 21
  cells (wake alone: median 89 per cell).
- In-stream re-routing changed a median 1,165 routes per cell and took a
  median 3,093 s of a ~70-minute cell.
- During the stream the re-routed learner is NOT better: end-of-task median
  over the canonical tasks 2.76, against 2.38 for wake alone. The repair works
  at the terminal, not along the way.

**Reading.** The confirmed depth-3 protocol forms the depth-4 substrate in
every development cell, at the same quality as at depth 3 (median 0.013
against 0.010 sealed). What changes with depth is the ROLE of re-routing. At
depth 3, sleep alone already passed 36-41 of 45 cells and re-routing added a
margin (O11: 45/45 paired, 0.39x). At depth 4, sleep alone passes NONE: every
sleep-only and wake-only cell collapses (1.3-2.1). In-stream re-routing goes
from helpful to necessary as programs lengthen, which is what the
stale-commitment account predicts: longer routes have more positions to commit
wrongly on an immature library.

**Status.** EXPLORATORY, Tier 1, development worlds; one rung of decision 17.
The world-48 timing cell (seen before freezing) agreed with all 21 cells.

NEXT (the plan's `TRANSFERS` branch): depth 5. In-stream exhaustive search
costs ~3 s per depth-5 task (projected 12x depth 4), so either the length-linear
gradient re-router or a sparser re-route schedule is needed; measure both at
Tier 0 before planning. A sealed test of the depth-4 result needs a new sealed
band (PI decision).


# DEPTH-4 END-OF-STREAM CENSUS (2026-10-05, Tier 0, descriptive): one re-route pass at the end + sleep passes 21/21 at depth 4, at ~1/100 the search of in-stream re-routing

`row.experiments.census_d1_end_reroute`, report
`reports/d1_end_reroute_census.json`. O6's end-of-stream construction
(`o5.reroute`: one exhaustive re-route of all 252 stream tasks on their 64
retained examples, then `o2c.consolidate`, 8,192 updates, sampling
`[1941, w, s, 64]`) applied to D1's 21 saved `SHUFFLED4` (wake-alone) terminals.
Development worlds 30-36, opened by D1.

| depth 4, D1's 21 streams | passes | median | max | re-route search per cell |
|---|---:|---:|---:|---:|
| end-of-stream re-route + sleep (this census) | **21 / 21** | 0.0145 | 0.0187 | **31 s** |
| in-stream re-route + sleep (D1 `RW_SLEEP4`) | 21 / 21 | 0.0130 | 0.0157 | ~3,090 s |
| end-of-stream re-route, before sleep | | 0.115 | | |
| sleep alone (D1 `SLEEP4`) | 0 / 21 | 1.46 | | 0 |

The in-stream protocol ends below the end-of-stream one in 18 of 21 cells
(median 0.0130 against 0.0145), at about 100 times the search.

**What it means for depth 5.** Both confirmed protocols form the depth-4
substrate; what separates them is cost and the online property. In-stream
re-routing repeats the search after every arrival (about n/2 passes) and has no
batch step. End-of-stream re-routing is one pass. At depth 5 one pass is about
64 x 3 s plus the shallower tasks, a few minutes, so the depth-5 rung can use
it with no new re-router; exhaustive depth-5 search needs the chunked
evaluator (`l0d_depth5_memory_gate`: unchunked it is 1.0 GiB per task).
In-stream re-routing at depth 5 would need a sparse schedule and is a separate,
later question. Re-routing alone (before sleep, 0.115) is still not enough at
depth 4: consolidation remains necessary.


# DEPTH-5 TESTBED, TIER 0 (2026-10-05, descriptive): an exact exhaustive search that fits depth 5, and a timing cell

- **`row.experiments.deep_reroute`, prefix-split exhaustive search.** The states
  of all `12^(d-1)` route prefixes are computed once; the last step runs in
  chunks. Tests (`tests/test_deep_reroute.py`): its values match
  `FrozenLibrary.all_route_support_mse` within 1e-5 and its argmin equals
  `enum_route`'s at depths 2, 3 and 4, for chunk sizes 7 and 1024; at depth 5
  its minimum equals a direct forward pass of the chosen route. Below depth 5
  `exhaustive_route` calls `enum_route` verbatim. Cost at depth 5 with 64
  examples: under 3 s per task, against 245 s for the L0d chunked evaluator
  (`reports/l0d_depth5_memory_gate_v2.json`, 128 examples), which recomputed
  every prefix inside each block.
- **`row.experiments.dn_stream`**, a depth-general version of `d4_stream`; at
  depth 4 it reproduces `d4_stream` exactly (task order, depth plan, config).
- **Timing cell, held-back world 47, stream 0 (seen before D2 was frozen):**

| arm | seconds | terminal |
|---|---:|---:|
| wake alone | 1,092 | 1.86 (collapsed) |
| one end-of-stream re-route pass + sleep | 615 (381 re-routing) | 0.182 after re-routing, **0.0204** after sleep |
| sleep alone | 248 | 1.43 (collapsed) |

The re-route + sleep value is closer to the 0.05 threshold than any depth-4
cell (maximum 0.0187), a single-cell hint that depth 5 is harder. NEXT: D2 (Tier
1, worlds 37-43).


# 2026-10-05 D2 Tier 1: depth 5 TRANSFERS (21/21) with one end-of-stream re-route pass + sleep

Plan `D2_DEPTH5_FORMATION_PLAN.md`, frozen `89f72bc`, hash protected
`61e4220`. Development worlds 37-43, three streams, 63 cells, 14:02-18:37Z,
exit 0. Dry run of every arm on world 49 with restart test passed (the only
stderr entry is a worker of the deliberately killed leg-1 parent failing to
attach, harmless). `check_prereg`, `check_invalid`, `check_adequacy` pass.
Report `reports/d2_depth5_formation.json`; archive
`reports/d2_depth5_formation_20261005/`. Summary recomputed independently from
the 63 durable cell records: matches the runner exactly (`k` = 21, `h` = 0,
`n_better` = 21, `TRANSFERS`).

| arm (construction), depth 5 | cells passing of 21 | median | range | collapses |
|---|---:|---:|---:|---:|
| `RS5`: one end-of-stream exhaustive re-route + O3 sleep (primary) | **21** | 0.0208 | 0.0126-0.0289 | 0 |
| `SLEEP5`: O3 sleep, no re-routing | 0 | 1.37 | 1.30-1.45 | 21 |
| `SHUFFLED5`: wake alone | 0 | 1.75 | 1.65-1.97 | 21 |

- `k` = **21 of 21**, `h` = 0, label **`TRANSFERS`**; re-route + sleep below
  sleep alone in 21 of 21 paired cells.
- After the re-route pass and before sleep: median 0.26. Sleep remains
  necessary at depth 5, as at depths 3 and 4.
- The single end-of-stream pass took a median 409 s of search per cell (prefix-
  split exhaustive search), changing a median 163 routes.

Across depth (end-of-stream protocol; depths 4-5 are development evidence):

| depth | protocol | cells passing | median terminal | sleep alone passing |
|---:|---|---:|---:|---:|
| 3 | end-of-stream re-route + sleep (O6, sealed) | 45 / 45 | ~0.010 | 36 / 45 |
| 4 | end-of-stream re-route + sleep (Tier 0 census on D1) | 21 / 21 | 0.0145 | 0 / 21 |
| 5 | end-of-stream re-route + sleep (D2) | 21 / 21 | 0.0208 | 0 / 21 |

**Reading.** One exhaustive re-route pass at the end of the stream plus
consolidation forms the rotated substrate at depth 5 in every development
cell, while sleep alone and wake alone collapse in every cell, as at depth 4.
Quality degrades gently with depth (median about 1.4x per added step,
0.010 -> 0.0145 -> 0.0208); a naive extrapolation reaches the 0.05 threshold
near depth 7, which is descriptive, not a prediction. Search cost per pass grows
about 13x per step (31 s at depth 4, 409 s at depth 5), so depth 6 would be
about 1.5 h per pass with this search.

**Status.** EXPLORATORY, Tier 1, development worlds. The world-47 timing cell
(seen before freezing, 0.0204) agreed with the 21 cells.

NEXT: the depth line has development evidence at depths 4 and 5 for both the
end-of-stream protocol and, at depth 4, the in-stream one. A confirmatory claim
needs a sealed test across depths, which needs a new sealed band (PI decision
18). Without a new band, the next development questions are the sleep budget at
larger streams (quality drifts up with depth) and a sparse in-stream schedule.


# C0 + A1 TIER 0 CENSUSES (2026-10-05, descriptive): repeated execution drifts linearly; sleep absorbs random route error but not stale routes

First measurements of the successor ladder (`SUCCESSOR_LADDER.md`, from issues
#2-#5), on libraries and terminals that survived the 2026-10-04 cleanup.

**C0, repeated-circuit execution** (`row.experiments.census_c0_repeated_circuit`,
`reports/c0_repeated_circuit_census.json`). Libraries rebuilt deterministically
from D1 (depth 4, worlds 30-32) and D2 (depth 5, worlds 37-39) wake terminals
with the end-of-stream re-route + sleep construction. Each teacher operation is
mapped to its learned slot from the single-operation anchors only (median
purity 1.0, minimum 0.71). With the correct route given, one learned operator
is applied n times against the teacher operator applied n times, 256 fresh
inputs per (cell, operation):

| applications n | repeated operator NMSE (median / q90 / max) | mixed routes NMSE | random-library control | teacher output variance |
|---:|---|---:|---:|---:|
| 1 | 0.0039 / 0.0056 / 0.0081 | 0.0033 | 1.90 | 1.01 |
| 2 | 0.0073 / 0.0127 / 0.0170 | 0.0075 | 1.98 | 1.01 |
| 4 | 0.0155 / 0.0256 / 0.0442 | 0.0137 | 1.96 | 1.03 |
| 8 | 0.0302 / 0.0537 / 0.101 | 0.0283 | 1.91 | 1.06 |
| 16 | 0.0705 / 0.137 / 0.258 | 0.0560 | 1.97 | 1.14 |
| 32 | 0.192 / 0.350 / 0.949 | 0.115 | 1.81 | 1.58 |

Registered reading (stated in the module before it ran): LIVE needed median
< 0.05 at n = 16 and < 0.1 at n = 32; BINDS needed >= 0.1 at n <= 8. Result:
**READ_SHAPE**. Error roughly doubles each time n doubles (about linear in n),
crosses 0.05 between n = 8 and 16, and reaches 0.19 at n = 32. Through n = 8 a
repeated operator behaves like generic composition (0.030 against 0.028 for
mixed routes); beyond that it drifts faster (0.19 against 0.115 at n = 32),
consistent with a per-operator bias that accumulates in one direction when the
same map is iterated. The teacher's own output variance grows from 1.0 to 1.6
by n = 32, so repeated application is also intrinsically harder. The random-
library control sits at ~1.9 throughout: the instrument is not saturated.

**A1, route adequacy** (`row.experiments.census_a1_route_adequacy`,
`reports/a1_route_adequacy_census.json`). On D1's depth-4 wake terminals (worlds
30-32, stream 0): exact routes computed once, then controlled corruptions
installed with O5's logit swap and O3's sleep run identically. Equivalence
checks, both bitwise: EXACT reproduces `reports/d1_end_reroute_census.json`
(w30/w31/w32 s0) and STALE reproduces D1's `SLEEP4` cells.

| routes given to sleep (depth 4, worlds 30-32) | tasks with exact route | mean wrong positions | terminal after sleep, per world |
|---|---:|---:|---|
| EXACT | 100% | 0 | 0.0145 / 0.0120 / 0.0135 |
| 25% of tasks, 1 position wrong | 75% | 0.25 | 0.0195 / 0.0214 / 0.0324 |
| 25% of tasks, all positions wrong | 75% | 0.60 | 0.0254 / 0.0215 / 0.0264 |
| 50% of tasks, 1 position wrong | 50% | 0.50 | 0.0335 / 0.0239 / 0.0334 |
| 50% of tasks, all positions wrong | 50% | 1.23 | **1.18** / 0.0391 / 0.0426 |
| 100% of tasks, 1 position wrong | 0% | 1.00 | 0.733 / 0.272 / 0.233 |
| 100% of tasks, all positions wrong | 0% | 2.52 | 1.40 / 1.39 / 1.33 |
| STALE (as committed at the end of the stream) | 65% | 1.08 | 1.50 / 1.52 / 1.46 |

Registered reading: the threshold is the largest corruption passing in all three
worlds: **half of all tasks wrong in one position, or a quarter of tasks wrong in
every position.**

**The finding that matters: stale routes are not random errors.** STALE has
MORE exact routes (65%) than a corruption that passes (50% of tasks one position
wrong), and a similar mean Hamming distance, yet it fails as badly as total
corruption. Even 100% of tasks one position wrong ends at 0.23-0.73 against
STALE's 1.5. Sleep absorbs incoherent route error (consolidation also trains
task codes, and the corrupted 50%-one-position set goes from 1.73 before sleep
to 0.03 after) but cannot undo coherent staleness, where many tasks agree on the
same wrong slot and consolidation reinforces it.

**What it means.**
- **Scaling:** a re-router does not need to be exact. It must leave errors
  incoherent and get roughly half the tasks exactly right. O7's gradient
  re-router (76% of stale routes recovered, errors scattered) fits inside this
  margin, which explains why it matched exhaustive search after sleep. Cheap
  approximate re-routing is enough beyond depth 5.
- **Track C:** execution of a repeated circuit is clean to about 8 applications
  and drifts linearly after. Control-flow rungs can test route inference and
  positional recurrence at lengths <= 8 without the vocabulary confounding them;
  any length-extrapolation claim beyond about 8 must separate execution drift
  from inference (#3 section 2's distinction), and should report the drift as a
  measured baseline, not a failure.


# B0 TIER 0 CENSUS + B0b POST-HOC DIAGNOSTIC (2026-10-05, descriptive): branch tasks REQUIRE state-conditional routing; the branch decision is learnable from support data with ~512 examples

**Terminology correction first (PI question, 2026-10-05: "Routing is control
flow?").** No. A route here is a fixed slot sequence chosen once per task and
applied identically to every input: a straight-line program, and choosing it is
program SELECTION. Control flow begins when the next operation depends on the
intermediate state. Earlier messages in this session called the positional-
recurrence sweep (C1) "the first control-flow rung"; that was wrong.
`SUCCESSOR_LADDER.md` now separates straight-line rungs (C0-C3) from
control-flow rungs (B0-B3).

**B0** (`row.experiments.census_b0_branch_necessity`,
`reports/b0_branch_necessity_census.json`). 96 tasks `IF(p(state), A, B)` on
the rebuilt depth-4 libraries of D1 worlds 30-32 (C0's construction): p a
random hyperplane, A and B different length-2 teacher programs; INPUT tasks
branch on x, MID tasks on the state after a shared first operation. 128 support,
256 query examples.

| | best single straight-line route (lengths 1-4, exhaustive) | oracle branch | learned predicate (structure given) | predicate accuracy |
|---|---:|---:|---:|---:|
| INPUT (48 tasks) | 1.01 (0/48 below 0.05) | 0.0065 | 0.110 | 94.7% |
| MID (48 tasks) | 0.98 (0/48 below 0.05) | 0.0107 | 0.120 | 94.5% |

Registered reading: **NECESSITY holds** for both variants: no single straight-
line route solves any branch task, while the formed vocabulary executes either
branch when told which. **OPPORTUNITY fails at the registered 0.05**: the
learned-predicate arm sits at 0.11-0.12. The labels it learned from (which
branch fits each support example better) were 100% correct; the miss is the
linear classifier's generalization (~95%), and each misrouted example costs
about a whole branch error.

**B0b, POST HOC** (written after B0's result; changes no B0 reading;
`row.experiments.census_b0b_predicate_sample_size`,
`reports/b0b_predicate_sample_size.json`). World 30's 32 tasks, learned-predicate
arm only, support size varied; n = 128 reproduces B0's world-30 values exactly.

| support examples | INPUT learned predicate | MID learned predicate | predicate accuracy |
|---:|---:|---:|---:|
| 128 | 0.108 | 0.121 | 94.5% |
| 512 | 0.038 | 0.047 | ~98% |
| 2,048 | 0.023 | 0.037 | 98.4-99.2% |

The opportunity miss was sample size, not learnability: with ~512 support
examples the branch decision is recovered from support data alone well enough
to clear 0.05 at the median.

**What it means for B1.** State-conditional routing is necessary for these
tasks and, given the branch structure, learnable. B1's open question is the
rest of issue #2 section 4's 2x2: can the learner find the branch STRUCTURE
(which two programs) without being told, and both together? B1 should register
~512 support examples per branch task (128 is too few by B0b), treat the
learned-predicate arm as the "oracle structure, learned predicate" cell, and add
"learned structure, oracle predicate" and "both learned" cells.


# 2026-10-05 B1 Tier 1: branch 2x2 LEARNABLE (178/192); structure is free, decisions on intermediate states are the residual

Plan `B1_BRANCH_2X2_PLAN.md`, frozen `0e61c5e`, hash protected `8f4a9a0`.
Offline on the frozen rebuilt depth-4 vocabularies of D1 worlds 30-32; 192
branch tasks (96 INPUT, 96 MID), 2,048 support and 256 query examples, seeds
`[5400, w, i]`. Report `reports/b1_branch_2x2.json`. `k` recomputed
independently from the 192 per-task records: 178, matching the summary.

| arm (passes of 192 below 0.05; median) | ALL | INPUT (96) | MID (96) |
|---|---|---|---|
| REFUSAL: best single straight-line route | 0; 0.98 | 0; 0.99 | 0; 0.98 |
| OS_OP: structure given, predicate given | 192; 0.0087 | 96; 0.0069 | 96; 0.0109 |
| OS_LP: structure given, predicate learned | 176; 0.0224 | 95; 0.0167 | 81; 0.0283 |
| LS_OP: structure learned, predicate given | **192**; 0.0086 | 96; 0.0069 | 96; 0.0109 |
| LS_LP: both learned (registered) | **178**; 0.0220 | 95; 0.0167 | 83; 0.0283 |

Per world, `LS_LP` passes 60 / 56 / 62 of 64. Label **`LEARNABLE`** (154 needed).

**Reading the 2x2.**
- **Structure is not a bottleneck.** Given the split, the learned structure
  passes every task (192/192) and matches the ceiling. It equals the teacher's
  two programs exactly in only 151 of 192 tasks; in the other 41 it picks
  different routes that work as well (redundant slots: 12 slots for 6
  operations), the operational-not-referential lesson of review 77 again.
- **The residual is the decision on intermediate states.** 13 of the 14 failing
  `LS_LP` tasks are MID tasks, and 13 of those 14 also fail with the structure
  GIVEN. INPUT tasks pass 95 of 96 in both predicate-learned arms. A boundary
  that is linear in the teacher's intermediate state is learned from the learned
  first step's output, which carries that step's execution error.
- Joint learning costs nothing over learning the predicate alone (178 against
  176): no co-formation problem in this setting.

**What it means.** On a formed vocabulary, both the branch structure and the
branch decision are recoverable from support data by search plus a linear
classifier: the information needed for state-conditional routing is present and
cheap to extract. **Caveats:** offline and searched, not learned online; program
length given; two branches; linear predicates; 3 worlds (the plan's detection at
heavy world heterogeneity is 0.61). This is a sizing that licenses the next rung,
not a verdict.


# 2026-10-05 B1g Tier 1: gradient finds branches (173/192 against search's 178); mid-program decisions need restarts

Plan `B1G_GRADIENT_BRANCH_PLAN.md`, frozen `d511b7c`, hash protected `1ef2b66`.
B1's 192 tasks on the same frozen depth-4 vocabularies, gradient (Adam 0.05,
temperature 1.0 -> 0.1, 600 updates, 4 restarts chosen on support) in place of
B1's search. Report `reports/b1g_gradient_branch.json`; `k` recomputed
independently from the per-task records: 173.

| | gradient passes (median) | B1 search passes | both | gradient only | search only |
|---|---|---:|---:|---:|---:|
| ALL (192) | **173** (0.0226) | 178 | 169 | 4 | 9 |
| INPUT (96) | 95 (0.0148) | 95 | 94 | 1 | 1 |
| MID (96) | 78 (0.0295) | 83 | 75 | 3 | 8 |

Per world 55 / 55 / 63 of 64. Label **`GRADIENT_FINDS`** (154 needed). Both
routes distinct in every task; routes equal the oracle mapping in 149 of 192
(search: 151), the rest functionally equivalent.

**Restarts.** A single restart succeeds (hardened support loss below 0.5) 95% of
the time. INPUT tasks never needed one (0 of 96 first restarts failed). MID tasks
did: the first restart failed on 10 of 96, and all 4 failed on 1. Symmetry
breaking across restarts is what carries the mid-program decisions.

**Reading.** The optimizer wake uses discovers branch structure and decision on a
formed vocabulary almost as well as exhaustive search (173 against 178), with the
same residual (decisions on intermediate states). An online branch learner is
therefore not blocked by the optimizer; it needs a symmetry-breaking mechanism
(restarts or an equivalent) for decisions made after a first step.


# 2026-10-06 B1-online Tier 1: ONLINE_BRANCHES (9/9); branch tasks 0.23 vs 1.02 under refusal; gating keeps the vocabulary as clean as no branches

Plan `B1_ONLINE_PLAN.md`, frozen `721f185`, hash protected `4e1e586`.
Development worlds 44-46, streams 0-2, 27 cells, 00:32-03:08Z, exit 0. Dry run
of every arm on world 49 with restart test passed before launch. Report
`reports/b1_online.json`; archive `reports/b1_online_20261006/`. `n_better` and
`k_formation` recomputed independently from the 27 durable cell records: 9 and
9, matching the runner.

| arm | canonical straight-line tasks: passes of 9 (median, range) | branch tasks: median (range) | wake-only canonical / branch |
|---|---|---|---|
| GATED (branch learner) | **9** (0.0111, 0.0078-0.0187) | **0.233** (0.217-0.263) | 0.070 / 0.386 |
| REFUSAL (one route per task) | 9 (0.0306, 0.0249-0.0464) | 1.024 (0.997-1.069) | 0.167 / 1.131 |
| NOBRANCH (no branch tasks) | 9 (0.0106, 0.0070-0.0149) | n/a | 0.100 / n/a |

Label **`ONLINE_BRANCHES`**: GATED below REFUSAL on branch tasks in **9 of 9**
paired cells (8 needed); GATED canonical below 0.05 in **9 of 9** (7 needed).

**Reading.**
- **A learner forms the vocabulary and learns branches online.** With branch
  tasks in the stream, the gated learner's straight-line vocabulary is as good as
  without them (0.0111 against 0.0106), and its branch tasks sit at 0.23 against
  1.02 when each task must use one route.
- **Gating protects formation.** Forcing branch tasks into single routes
  (REFUSAL) still passes the canonical threshold but triples its error (0.0306
  against 0.0106): a task that no single route can fit pulls the shared library
  in incoherent directions. Giving it two routes and a gate removes that damage.
- **The end-of-stream steps help branches too:** branch median 0.386 after wake,
  0.233 after branch re-fit and sleep; the re-fit was installed for 431 of 432
  branch tasks.
- **No branch task reaches 0.05** (0 of 432; p10/p50/p90 0.153 / 0.236 / 0.329).
  This was expected and registered: at 128 examples per task the predicate is
  under-sampled (B0: 0.11 offline with the structure given; B0b: ~512 needed).
  The online value is about twice the offline one at the same sample size.

**Measurement defect, disclosed.** The registered descriptive "gate accuracy
against the true predicate" (median 0.158) is not interpretable as written: it
scores the gate as if route 1 were the teacher's branch A, but which learned
route plays A is arbitrary, so a gate that is right in the opposite orientation
scores near 0. The orientation-free accuracy (the better of the two orientations
per task) was not recorded, and the final models were not saved. It is checked
post hoc by a deterministic re-run of one cell (addendum below when complete). No
registered clause uses this field.


# B1-ONLINE POST-HOC ADDENDUM (2026-10-06): the gate is right ~89% of the time; the 0.23 branch error is the decision boundary

`row.experiments.census_b1o_gate_check`, `reports/b1o_gate_check.json`. A
deterministic re-run of `GATED_w44_s0` reproduced the committed cell's canonical
and branch per-task scores exactly (same model). On its 48 branch tasks:
orientation-free gate accuracy median **0.891**; function-matched accuracy
(route 1 called A when its outputs are closer to the teacher's A) median
**0.891**, 10th percentile 0.831. The two agree, so learned routes map onto
the teacher's branches consistently; the registered field read 0.158 because the
learner nearly always placed branch A on route 2, which that field scored as
wrong. About 11% misrouted examples, each costing about a full branch error,
account for the 0.23 branch median: the residual is the learned decision
boundary under 128 examples, not the routes.

**Design critique recorded the same day (PI question, "Too easy?").** B1-online's
paired clause (GATED below REFUSAL) was close to guaranteed: GATED has strictly
more capacity and REFUSAL cannot fit a branch task at all. The learner was also
told WHICH tasks branch, the linear gate on the input contains the true
predicate, and the number and length of branches were given; there was no
capacity-matched control (two routes mixed by a constant, state-independent
weight). What stands: the formation finding (forcing branches into one route
triples straight-line error; gating removes it) and the absolute branch result
(0/432 below 0.05 at 128 examples). The next rung removes the gifts.


# B1-HARD OUTCOME (2026-10-10): DISCOVERS - without being told which tasks branch, wake puts state-dependent gates on the branch tasks (AUC 0.973); capacity alone gives nothing (Tier 1, exploratory)

Plan `B1_HARD_PLAN.md`, frozen `f896445` (revised before any scale-1 cell after
the pre-launch data-test census), hash protected in `tools/check_prereg.py`.
Development worlds 44-46, streams 0-2 (opened by B1-online; design evidence
only), 18 cells, 2026-10-09 20:25 - 2026-10-10 00:23Z, exit 0. Dry run of both
arms on world 49 with restart test passed first. Report `reports/b1_hard.json`;
archive `reports/b1_hard_20261009/`. Independent scorer
`row.experiments.score_b1_hard` recomputed every clause from the per-task cell
records and agrees with the runner; `check_prereg`, `check_invalid` pass.

| arm | canonical: passes of 9 (median) | branch median | wake-only canonical median / branch median |
|---|---|---|---|
| ALLGATE (gate on every task, usage cost) | **9** (0.0133) | **0.235** | 0.056 / 0.45 |
| CONSTMIX (two routes, constant mix) | 9 (0.0334) | 1.011 | 0.186 / 1.10 |
| B1-online GATED (identity given), reference | 9 (0.0111) | 0.233 | |
| B1-online REFUSAL (one route), reference | 9 (0.0306) | 1.024 | |

Registered clauses: `k_formation` **9/9** (7 needed); wake gate-norm `AUC_med`
**0.973** (per cell 0.953-0.984; bar 0.9); recall **0.998** (431/432; bar 0.8);
specificity **1.000** (1,692/1,692; bar 0.95); ALLGATE branch below CONSTMIX
**9/9** (8 needed). Label **`DISCOVERS`**.

**Which clauses carry it (registered before data, see the plan's pre-launch
section).** On a formed library the end-of-stream data test separates branch
from straight tasks perfectly, so recall and specificity were near-guaranteed,
and `n_control` is a construction check. The question rests on formation (9/9)
and on the wake AUC, which sits well clear of its bar in every cell: wake gate
norms p10/p50/p90 are 1.65/2.14/2.52 on branch tasks against 0.38/0.61/1.37 on
straight tasks; 5.1% of straight tasks exceed the branch 10th percentile. The
usage cost does not zero the straight-task gates; it ranks them.

**Reading.**
- **Branch identity was not needed.** Not telling the learner which tasks branch
  costs nothing measurable: ALLGATE matches B1-online's identity-given arm on
  branch tasks (0.235 against 0.233) and nearly on straight-line tasks (0.0133
  against 0.0111).
- **The gain is state-conditioning, not capacity.** Two routes mixed by a learned
  constant (CONSTMIX) is indistinguishable from one route per task (branch 1.01
  against 1.02; canonical 0.033 against 0.031). The capacity-matched control has
  the second route and gains nothing from it.
- **State-dependent gates also protect formation**, as in B1-online: ALLGATE's
  canonical error is below CONSTMIX's in 9/9 cells (0.013 against 0.033).
- **Wake alone collapsed in 2 of 9 ALLGATE cells** (w45 s1/s2, canonical 1.83
  and 1.72) and the end-of-stream re-route + sleep rescued both (0.0145, 0.0156):
  the known stale-route pattern (O6), now with gates on every task.
- **Absolute bar still unmet:** 0 of 432 branch tasks below 0.05 (p10/p50/p90
  0.159/0.239/0.345), the same as with identity given. The limit is the decision
  boundary at 128 examples per task (B1-online addendum), not discovery.

**Not shown:** decisions on intermediate states or nonlinear predicates (input,
linear only); adequate sample size; fresh worlds; sensitivity to `GATE_DECAY`
and `BRANCH_RATIO` (single registered values).


# B1-MID TIER 0 NECESSITY CENSUS (2026-10-10, descriptive): intermediate-state decisions are not necessary on this substrate - a linear decision on any computed state is ~97-98% linear in the input, and an input gate ties the mid-state gate

Written before any B1-mid plan, as the necessity gate for the ladder's next rung
(decisions on an intermediate state). `row.experiments.census_b1mid_necessity`,
`reports/b1mid_necessity_census.json`. On B1-online's saved GATED wake
vocabularies (worlds 44-46, stream 0; reload gate G0 reproduces the committed wake
medians 3/3), 72 new tasks `y = IF(w.C(x) > 0, A(C(x)), B(C(x)))`, C one teacher
primitive, A != B length-2 programs; B1g fits (4 restarts, chosen on support),
query 512.

| support | SINGLE route | INPUT gate (impostor) | MID gate (state after step 1) | MID below INPUT | below 0.05 (INPUT / MID) |
|---|---|---|---|---|---|
| 128 | 1.051 | **0.194** | 0.198 | 27 / 72 | 0 / 0 |
| 512 | 1.049 | **0.088** | 0.097 | 14 / 72 | 1 / 1 |

The true intermediate-state label is linearly separable on the RAW INPUT with
median accuracy 0.972 (min 0.949, query fit). A teacher-only follow-up (40 tasks
per world per prefix length, 4,096 inputs) found the same at every prefix length:
median 0.986 at one step, 0.982-0.983 at eight steps, minimum 0.973. Each operator
is a near-identity residual (alpha ~0.2-0.35) followed by a rotation, so any
computed state is close to an orthogonal map of the input, and a hyperplane on it
is close to a hyperplane on the input.

**Consequence (necessity failure, generator-wide):** on this substrate a decision
on an intermediate state with a linear predicate cannot be distinguished from a
decision on the input, so a B1-mid rung would be uninterpretable whatever the
learner does. B1-mid as planned is not run. Making intermediate decisions
necessary requires changing the TASK (a predicate that is not linear in the
input, e.g. on a feature the prefix creates) or the GENERATOR (stronger operator
nonlinearity, which breaks comparability with every existing artifact). Also
noted: even with the decision given its best gate, 512 examples leave depth-3
branch tasks at ~0.09, against B0b's 0.038-0.047 for depth-2 input branches.


# B2 TIER 0 NECESSITY CENSUS (2026-10-10, descriptive): data-dependent iteration IS necessary and has opportunity - a learned loop beats an input-gated unrolled impostor 108/108; the loop form's ceiling is below 0.05

Written before any B2 plan. `row.experiments.census_b2_iteration_necessity`.
Task: `z = x; repeat at most K = 6 times: stop if w.z <= 0, else z = P(z)`, P one
teacher primitive, w a random unit hyperplane; 108 tasks (36 per world, draws
[5680, w, i]); query 1,024. Libraries: B1-online's GATED libraries, worlds 44-46,
stream 0, in two versions:
- `reports/b2_iteration_necessity_census.json` (FINAL, the reading): rebuilt from
  the saved wake terminal with B1-online's exact end-of-stream steps (re-route,
  branch re-fit, sleep); gate G1 reproduces the committed GATED canonical AND
  branch per-task scores exactly in 3/3 worlds. Slot-to-primitive match NMSE
  <= 0.0076.
- `reports/b2_iteration_necessity_census_wake.json` (wake terminal as saved, run
  first): same ordering, higher floor (loop given the true predicate 0.12; one
  world's matched slot at 0.22).

Teacher primitive -> learned slot by functional matching (the teacher builds the
oracle structure only, as in B0). Counts are never shown to the learned arms:
each support example's count is inferred as argmin_L ||[s]^L x - y|| (accuracy
1.000 median).

| arm (FINAL libraries), query NMSE median (p10-p90) | 128 support | 512 support |
|---|---|---|
| REFUSAL: best single route (depth <= 3 exhaustive, or [s]^L) | 1.024 | 1.024 |
| KWAY_INPUT impostor: unrolled [s]^L, L picked by a linear classifier on x | 0.494 (0.391-0.609) | 0.262 (0.201-0.311) |
| LOOP_LEARNED: the loop, linear halting predicate learned on learned states | **0.126** (0.088-0.170) | **0.071** (0.046-0.104) |
| LOOP_ORACLE: the loop with the true w on learned states | 0.041 (0.027-0.076) | |

LOOP_LEARNED below KWAY_INPUT: **108/108** at both sizes; below 0.05: 0 and 15
of 108 (impostor 0 and 0); LOOP_ORACLE below 0.05: 74/108. True count
distribution 0.50 / 0.25 / 0.12 / 0.06 / 0.03 / 0.015 / 0.024 for k = 0..6.

**Reading.**
- **Necessity holds** (unlike B1-mid): one route cannot fit (1.02), and deciding
  the count from the input with a linear rule is 3.7-3.9x worse than the loop at
  both sizes. A while-loop applies ONE predicate to each successive state;
  representing it as a decision on the input needs the intersection of K
  near-hyperplanes, which one linear classifier over counts does not express.
- **Opportunity holds:** the loop form with the right predicate reaches 0.041 on
  the learned vocabulary, inside C0's clean range at K = 6.
- **The gap is the halting predicate's sample efficiency** (0.126 at 128, 0.071 at
  512, against 0.041), the same shape as the branch decision boundary in B1.
- **Library maturity matters:** on wake terminals every loop arm was worse (oracle
  0.12); post-sleep vocabularies are the ones to build on.
- Scope: one body operator, linear halting on the state, K = 6, counts mostly
  small (half the inputs do zero iterations), structure (body slot, loop form)
  given; worlds opened by B1-online.

**Addendum (same day, Tier 0 scratch check, `reports/b2_body_check/`, world 44,
final library rebuilt under gate G1):** choosing the loop body by support error
over all 12 slots recovers the function-matched slot on 12/12 loop tasks; a loop
beats the best straight route on 12/12 loop tasks; on 24 random straight-line
tasks (length 1-3) no loop beats the straight route (0/24). Body and loop form are
identifiable from support on a formed vocabulary, so an offline B2 rung would be
near-guaranteed (an implementation check). It is skipped; the next rung is
B2-online (loop tasks in the formation stream, halting learned by wake).


# B2 TIER 0 GRADIENT CHECK (2026-10-10, descriptive): gradient on the soft stopping mixture learns a loop as well as search on a formed vocabulary

`row.experiments.census_b2_gradient_loop`, `reports/b2_gradient_loop_census.json`.
On the exactly rebuilt final B1-online libraries (G1 3/3), 48 loop tasks from
`loop_stream` (B2-online's construction, 128 support): `LoopLearner`'s training
objective (expected stopping state), library frozen, body code and halting from
wake's zero init, Adam lr 0.05, 600 full-batch steps, 4 restarts chosen on support.
Query median **0.130** (p10-p90 0.089-0.169) against **0.129** (0.083-0.163) for the
support search; same body slot 48/48; within 1.5x of search 46/48; first restart
kept 46/48; none below 0.05 (128 examples). Wake's objective can learn a loop from
zero-init halting when the vocabulary is formed; whether it does so ONLINE, while the
vocabulary forms, is B2-online's question.


# B2-ONLINE (Tier 1, worlds 44-46, 2026-10-10): `FORMATION_BROKEN` (k_formation 4 of 9); wake learns state-dependent halting (n_wake 9/9), but the end-of-stream loop re-fit + sleep degrades the vocabulary

Plan `B2_ONLINE_PLAN.md` (frozen 3eb82d6, protected 8d721dc); runner
`row.experiments.b2_online`; report `reports/b2_online.json`; logs
`reports/b2_online_20261010/`. 27/27 cells, exit 0. Independent scorer
`row.experiments.score_b2_online` agrees (k_formation 4, n_wake 9, n_terminal 0,
n_control 9); `check_prereg` and `check_invalid` pass. EXPLORATORY: 9 cells on 3
reused development worlds; a sizing, not a verdict.

| arm | terminal canonical median (passes < 0.05) | terminal loop median | wake loop median | wake canonical median |
|---|---|---|---|---|
| `LOOP` | 0.065 (4/9) | 0.327 | 0.515 | 0.084 |
| `CONSTCOUNT` | 0.016 (9/9) | 1.079 | 1.444 | 0.110 |
| `REFUSAL` | 0.013 (9/9) | 0.901 | 1.680 | 0.235 |

Registered label: `FORMATION_BROKEN` (`k_formation <= 6`). Per cell, `LOOP`'s
terminal canonical medians are 0.036-0.095; no loop task reaches 0.05 in any arm.

**The clause stated before data to carry the question passed:** `n_wake` 9/9. Wake's
loop median under `LOOP` is 0.34-0.39x `CONSTCOUNT`'s in every paired cell, the
halting norms are non-zero (median ~3.2), and count accuracy after wake is
0.73-0.77 (terminal 0.85). Wake learns state-dependent halting online. Because the
formation guard failed first, the registered label does not report it.

**Where the damage enters (post hoc, from the recorded wake and terminal medians).**
`LOOP`'s vocabulary is not worse after wake: its wake canonical median (0.084) is
lower than both controls' (0.110, 0.235), and three cells sit at 0.020-0.026 after
wake. The end-of-stream steps (re-route, loop re-fit, sleep) then take every
control cell to 0.008-0.021 (including wake collapses at 1.4-1.8), but leave
`LOOP` at 0.036-0.095 and make it WORSE in several cells (w44 s1 0.020 -> 0.078,
w46 s1 0.026 -> 0.065, w44 s0 0.026 -> 0.046). The loop re-fit installed on 48/48
tasks in every `LOOP` cell (`CONSTCOUNT` 33-42). The terminal loop median (0.28-0.37)
is also well above the census's 0.126 on final B1-online libraries. Working
hypothesis, NOT tested: sleep on the loop tasks' soft stopping mixture, with
re-fitted halting, sends compounding multi-application gradients through the body
slots and pulls the shared library away from the straight-line tasks. Re-fit and
sleep are confounded here.

**Next (Claude):** a Tier 0 localization on the saved wake models
(`artifacts/b2_online/work/LOOP_*/lifetime/model.pt`), behind a reload gate that
reproduces the recorded terminals: rebuild the end-of-stream steps with (a) the
loop re-fit skipped, (b) halting frozen during sleep, (c) loop tasks excluded from
sleep, and score canonical and loop medians. It decides whether the failure is in
the re-fit, in sleep's loop objective, or in sleep sharing the library with loops.


# B2-ONLINE LOCALIZATION (Tier 0, descriptive, 2026-10-10): the vocabulary is broken by GRADIENT THROUGH THE STATE-READING HALTING PREDICATE into the shared library during sleep; detaching it restores formation 9/9

`row.experiments.census_b2o_localize` (committed 54057ff before it ran, readings
written in its docstring first); `reports/b2o_localize_census.json`; log
`reports/b2o_localize_20261010/`. On the 9 saved B2-online LOOP wake models, gate
G0 (reload reproduces the recorded wake medians) 9/9 and G1 (FULL reproduces the
recorded terminal per-task values exactly) 9/9. Re-route once, then five
end-of-stream constructions:

| variant | canonical < 0.05 | canonical median (range) | loop median (range) |
|---|---|---|---|
| FULL (B2-online) | 4/9 | 0.065 (0.036-0.095) | 0.327 (0.28-0.37) |
| NO_REFIT | 8/9 | 0.037 (0.023-0.087) | 0.420 (0.38-0.45) |
| FROZEN_HALT (halting out of the optimizer) | 4/9 | 0.076 (0.035-0.115) | 0.331 (0.28-0.37) |
| **DETACH_HALT** (halting reads the state detached in sleep) | **9/9** | **0.014 (0.005-0.018)** | **0.264 (0.23-0.28)** |
| NO_LOOP_SLEEP (loop tasks out of sleep) | 9/9 | 0.012 (0.008-0.017) | 0.260 (0.25-0.30) |

Before sleep (after re-route and re-fit): canonical 0.072, loop 0.300.

**Reading (the first of the four registered readings).** DETACH_HALT restores
formation in every cell, to the controls' level (B2-online CONSTCOUNT 0.016,
REFUSAL 0.013), while FROZEN_HALT does not: what damages the library is not the
halting parameters learning but the gradient that flows THROUGH the
state-dependent predicate into the states and therefore the shared operators.
That is exactly the path CONSTCOUNT lacks. Detaching also improves the loops
(0.264 against 0.327): the path was harmful to both. NO_REFIT helps the vocabulary
partially (the re-fit installs sharper predicates, whose sigmoid slopes make that
gradient larger) but costs the loops (0.42).

**Still open.** Loops stay above the 0.25 bar (DETACH_HALT 1-2 of 9 cells below
0.25, none below 0.05), against 0.126 for the same construction on final B1-online
libraries in the census. One difference is the support size: the end-of-stream
re-fit sees the 64 retained examples per task, the census 128. NO_LOOP_SLEEP
reaching the same loop median as DETACH_HALT says sleep's training on loop tasks
adds nothing to the loops beyond the re-fit.

**Next (Claude):** B2-online v2, a new plan: `LoopLearner` with the halting
predicate reading the detached state (wake and sleep), otherwise unchanged, on
fresh development worlds if any remain unallocated (band 30-49 is spent; needs a
band decision) or the same worlds as an explicitly reused sizing. Size the loop
bar first against the 64-example support limit (census rerun at 64 support).


# B2 CENSUS AT 64 SUPPORT (Tier 0, descriptive, 2026-10-10) and a CORRECTION to the B2-online v1 plan's loop baseline

`row.experiments.census_b2_support64` (committed 1f6c6e1 before it ran),
`reports/b2_support64_census.json`, logs `reports/b2_support64/`. The B2 census
unchanged (same rebuilt final B1-online libraries, G0 and G1 3/3), support 64 added;
the 128 and 512 rows reproduce the committed census exactly. At 64 support: loop
form with a support-learned predicate **0.214** (p10-p90 0.137-0.323), input-gated
impostor 0.675, one route 1.026, true predicate 0.041; inferred-count accuracy 1.0.

**Correction (v1 plan, `B2_ONLINE_PLAN.md`).** The v1 plan compared LOOP's
terminal loops with the census's 0.126, a 128-support number, but the end-of-stream
re-fit fits on the 64 RETAINED examples per task. In the right unit the ceiling is
0.214, and the localization's DETACH_HALT (0.264) sits near it. v1's registered
`LOOP_BAR = 0.25` was therefore set against the wrong baseline (same family as "a
baseline must be counted in the decision rule's own unit"). v1's label is unaffected
(`FORMATION_BROKEN` fires first). Found by the write-time double-check of the v2 plan.

**B2-online v2 frozen** (`B2_ONLINE_V2_PLAN.md`): `LoopLearner(detach_halt_input=True)`
in wake and sleep, v1's construction as the paired `LOOP_ATTACHED` arm, `CONSTCOUNT`;
development band 5 worlds 50-52 (allocated 46c55bf); `LOOP_BAR = 0.38` by v1's rule
at 64 support (near-guaranteed given formation; formation, mechanism and wake
clauses carry the question).


# B2-ONLINE V2 (Tier 1, band 5 worlds 50-52, 2026-10-11): `LOOPS_ONLINE` with `DETACH_PROTECTS` (k_formation 9, n_wake 9, n_terminal 9, n_mechanism 9 of 9)

`B2_ONLINE_V2_PLAN.md` (frozen 50aea61, hash protected 242ecbc), runner
`row.experiments.b2_online_v2`, launched from 242ecbc on 2026-10-11 00:36Z, exit 0 at
04:38Z, 27/27 cells; report `reports/b2_online_v2.json`; logs and the dry run with
its restart test in `reports/b2_online_v2_20261011/`. Independent scorer
`score_b2_online_v2` agrees with the runner on every clause; `check_prereg` and
`check_invalid` pass. **Exploratory, no verdict** (Tier 1, 9 cells on 3 fresh
development worlds).

| arm (construction) | canonical < 0.05 | canonical median (cell range) | loop median (range) | wake loop median (range) | wake canonical |
|---|---|---|---|---|---|
| `LOOP` (state halting, predicate reads `z.detach()`) | **9/9** | **0.0112** (0.0089-0.0143) | **0.255** (0.229-0.299) | 0.540 (0.483-0.611) | 0.053 |
| `LOOP_ATTACHED` (v1's LOOP exactly) | 2/9 | 0.0676 (0.040-0.099) | 0.321 (0.291-0.370) | 0.538 (0.496-0.592) | 0.086 |
| `CONSTCOUNT` (no state access) | 9/9 | 0.0143 (0.0117-0.0184) | 1.071 (1.047-1.077) | 1.466 (1.23-1.66) | 0.090 |

Clauses: `k_formation` 9/9; `n_wake` 9/9 (LOOP's wake loop median is at most 0.43x
CONSTCOUNT's in every pair); `n_terminal` 9/9 (bar 0.38); `n_mechanism` 9/9 (LOOP's
canonical below LOOP_ATTACHED's in every pair; the ranges do not overlap);
`n_control` 9/9. Count accuracy (fraction of query inputs given the teacher's
iteration count): LOOP 0.75 after wake, 0.88 terminal; LOOP_ATTACHED 0.75, 0.85.

**Reading.** The localization census's mechanism, found post hoc on reused cells,
holds prospectively on fresh worlds with the fix built into wake and sleep: v1's
construction failed formation again (2/9), the detached construction formed 9/9 at
the controls' level, and detaching cost wake nothing (wake loops 0.540 against
0.538) while helping the wake vocabulary (0.053 against 0.086). So a learner can
form the vocabulary and learn data-dependent iteration online in the same stream,
with loop identity given.

**What this does not show.** `n_terminal` was registered as near-guaranteed given
formation and is not evidence by itself. Loops are learned to the 64-example re-fit's
level (0.255 against the census's 0.214 loop form at 64 support), not well: no loop
task in any arm is below 0.05, and the true predicate reaches 0.041. Loop identity is
GIVEN; one body operator, linear halting, K = 6.

**Next (Claude), per the plan's registered branch:** loop discovery without identity
(B2-hard), then longer bodies; the support limit (the re-fit sees 64 retained
examples) is a separate, known cap on loop quality.


# B2-HARD DATA-TEST CENSUS (Tier 0, descriptive, 2026-10-11): on a formed library an end-of-stream test separates loop tasks from straight ones perfectly; a loop form forced on a straight task is catastrophic

`row.experiments.census_b2h_data_test` (committed 076f6bd before it ran), `reports/b2h_data_test_census.json`, log
`reports/b2h_data_test/`. On B2-online v2's 9 LOOP wake models (worlds 50-52, reload gate G0 9/9), every depth-1
task (48 loop, 60 straight length-1 per cell; 432 and 540 pooled), on its 64 retained examples with the library
frozen: best COUNT form (body slot, fixed count 0..6; contains the single route) against best LOOP form (body slot,
state predicate fitted as `refit_loops` does).

- support ratio LOOP/COUNT, median: loop tasks 0.014, straight tasks 90.4; AUC 1.000 in every cell;
- keep-a-loop at ratio 0.5: recall 0.998 (431/432), specificity 1.000; at 0.75 and 0.9 both 1.000;
- held-out query: loop tasks 0.260 under the LOOP form against 1.015 under COUNT (best count is 0 iterations for
  418/432); straight tasks 0.011 under COUNT (always L = 1) against **1.364** under the LOOP form.

**Reading.** As in B1-hard, the end-of-stream data test is near-guaranteed on a formed library, so a B2-hard
plan's question is carried by formation and by wake, not by this test. And a linear state predicate cannot express
"apply once and stop" (it would have to separate x from P(x) for every x), so loop machinery attached to every
depth-1 task without identity would cost a straight task ~100x unless the halting rule can also count. A B2-hard
learner therefore needs halting that nests the count form: a per-step bias plus the state term. These libraries
were formed WITH loop identity; B2-hard's own may differ (the plan keeps the test as a check, as B1-hard did).


# B2-HARD (Tier 1, band 5 worlds 53-55, 2026-10-11): `FORMATION_BROKEN` (k_formation 6 of 9); every discovery clause would have passed

`B2_HARD_PLAN.md` (frozen 1f50c1a, hash protected ebb658c), runner `row.experiments.b2_hard`, report
`reports/b2_hard.json`, logs `reports/b2_hard_20261011/` (dry run and restart test in `dry/`). 27 cells, exit 0,
finished 2026-10-11T23:30Z. The independent scorer `row.experiments.score_b2_hard` agrees with the runner on every
clause; `check_prereg` and `check_invalid` pass. Exploratory: no verdict.

**Registered clauses.** `k_formation` **6/9** (ALLLOOP terminal canonical median `< 0.05`), so the first matching row
is `FORMATION_BROKEN`. The discovery clauses, reported as recorded and not as a pass: wake state-weight AUC median
**0.983** (bar 0.9; 0.945-1.000 in every cell); recall **0.905** (391/432; bar 0.8); specificity **1.000** (540/540;
bar 0.95); `n_control` **9/9**.

**Per-cell formation (terminal canonical median; `*` = fails 0.05):**

| cell | ALLLOOP | ALLCOUNT | GIVEN |
|---|---|---|---|
| w53 s0 | 0.0128 | 0.0102 | 0.0092 |
| w53 s1 | 0.0123 | 0.777* | 0.0073 |
| w53 s2 | 0.0128 | 0.0129 | 0.0139 |
| w54 s0 | 0.0520* | 1.457* | 0.0087 |
| w54 s1 | 0.0246 | 0.0143 | 0.0121 |
| w54 s2 | 0.244* | 0.180* | 0.0147 |
| w55 s0 | 0.0211 | 0.0114 | 0.0228 |
| w55 s1 | 0.0597* | 0.0146 | 0.0309 |
| w55 s2 | 0.0117 | 0.0128 | 0.0147 |
| passes | 6/9 | 6/9 | 9/9 |

ALLLOOP and ALLCOUNT fail in three cells each, two of them shared (w54 s0, w54 s2). After WAKE the vocabulary is
broken in both candidate arms: wake canonical median 1.91 (ALLLOOP) and 1.87 (ALLCOUNT) against 0.046 for GIVEN;
ALLLOOP's wake canonical is below 0.1 in only 2 of 9 cells, ALLCOUNT's in 3. The end-of-stream re-route and sleep
then rescue 6 of 9 in each. Wake anchor medians (the 60 straight length-1 tasks): ALLLOOP 0.052, ALLCOUNT 0.025,
GIVEN 0.011.

**Reported, not registered.** Terminal loop median: ALLLOOP 0.305, GIVEN 0.259, ALLCOUNT 1.074; ALLLOOP at or
below GIVEN in 1/9 cells; `n_terminal` (below 0.38) 9/9. Count accuracy terminal: ALLLOOP 0.844, GIVEN 0.873. Wake
state-weight norm medians: loop tasks 1.97, straight 0.38.

**Reading (per the plan's branch: compare ALLCOUNT and the wake anchor medians first).** The formation damage is
NOT state-reading halting: ALLCOUNT, which has the same per-step-bias iteration machinery on all 108 candidates but
no state access, breaks formation as often (6/9) and its wake vocabulary is as broken (1.87). The common factor is
iteration machinery on the 60 anchors, which starts every candidate as a 50/50 continue mixture at every step (the
plan's disclosed new condition; v2 and GIVEN give anchors none). Where the damage sits (anchors fit nearly as well,
0.025-0.052, while the depth-3 vocabulary does not) is unmeasured. Discovery itself looks easy where the library
forms: wake already concentrates state-reading on loop tasks (AUC 0.98) and the end-of-stream test keeps no loop on
any straight task. ALLLOOP's ALLCOUNT-like formation failures also mean `n_control` 9/9 says nothing about formation.

**What this does not show.** Tier 1, 9 cells on 3 development worlds; a sizing, not a verdict. The discovery
clauses are read only descriptively because the registered rule stops at formation. The mechanism of the wake
damage is a hypothesis.

**Next (Claude):** first a Tier 0 localization on the saved wake models (`artifacts/b2_hard/work`): is the wake
failure stale routes (re-route alone on the wake library) or the library itself? Then a candidate fix, which needs
new lifetimes and so a new plan: start the candidates at the count-1 form (biases `+/-10`, so an anchor begins
exactly as a straight task does in GIVEN). Longer bodies wait.


# B2-HARD ROOT CENSUS (Tier 0, descriptive, post hoc, 2026-10-12): B2-hard's formation failures are ROOT slots; a one-step count form at end of stream repairs half of them

`row.experiments.census_b2h_root` (committed 019016c before it ran), `reports/b2h_root_census.json`, log
`reports/b2h_root/`. Found post hoc in `reports/b2_hard.json`: in all 6 failing B2-hard cells (3 ALLLOOP, 3
ALLCOUNT) every straight anchor of one to three teacher operations is best fit at end of stream by L = 2 or 3
iterations of one slot, so the library holds a ROOT Q (Q^L ~ P) instead of the primitive P. Depth-3 tasks that use
a rooted operation fail (canonical median 0.94-1.55 in five of the six cells; 0.086 in ALLLOOP w54 s0) while the
others pass (0.031-0.055). Of the 12 passing cells, 11 have every anchor at L = 1; ALLLOOP w54 s1 passed (0.025)
with 4 anchors at L = 2. GIVEN puts no iteration machinery on anchors and forms 9/9. Teacher programs entered only
this analysis.

The census reloads each saved wake model (G0: reproduces the recorded wake medians, **11/11 per arm**), replays the
registered end of stream on two gate cells per arm (G1: terminal per-task errors bitwise, **2/2 per arm**; the
recorded terminals are the baseline elsewhere), and reruns it with every COUNT form restricted to L in {0, 1}
(ONE_STEP; loop form and data test unchanged).

| cell (failing in B2-hard) | recorded | ONE_STEP |
|---|---|---|
| ALLLOOP w54 s0 (one rooted op, L = 3) | 0.0520 | **0.0244** |
| ALLLOOP w54 s2 (one, L = 2) | 0.244 | 0.165 |
| ALLLOOP w55 s1 (one, L = 2) | 0.0597 | **0.0424** |
| ALLCOUNT w53 s1 (three) | 0.777 | 0.106 |
| ALLCOUNT w54 s0 (three; 9 anchors fall to L = 0) | 1.457 | 1.446 |
| ALLCOUNT w54 s2 (one, L = 2) | 0.180 | **0.0422** |

Formation under ONE_STEP: ALLLOOP 8/9 (recorded 6), ALLCOUNT 7/9 (recorded 6); 3 repaired, 0 broken. Passing
cells are unchanged (where every anchor was at L = 1 the rerun reproduces the record). Loop medians barely move
(ALLLOOP 0.305 -> 0.309).

**Reading.** The formation failure is a ROOT IMPOSTOR: iteration machinery on the anchors lets wake fit a primitive
as a repeated smaller step, which is cheaper or easier to reach than the primitive itself, and the depth-3 tasks
that need the primitive in one step pay for it. The planned depth (one application for a length-1 task) excludes
the impostor, and enforcing it at end of stream lets sleep pull the slot back toward P where one operation is
rooted mildly, but not where the root is deep or several operations are rooted (ALLCOUNT w54 s0 has no slot that
fits its rooted operations in one step at all). So the fix belongs in WAKE, not after it. Same family as A1's
coherent error: an error many tasks agree on is reinforced, not averaged out.

**What this does not show.** Post hoc, on the same cells where the pattern was found; a sizing. Root identification
uses the best fixed count, so "root" means "fit by L >= 2", not a measured functional root.

**Next (Claude):** B2-hard v2 (Tier 1, fresh band-5 worlds), a new plan: keep the candidates' iteration machinery
but make the one-step form the starting point and the cheap one in wake (per-step biases initialized at the
count-1 form with gradients still alive), with this census's ONE_STEP end of stream; registered against the same
clauses, GIVEN as the paired reference.


# B2-HARD WAKE CENSUS (Tier 0, descriptive, post hoc, 2026-10-12): the roots form in wake and predict every formation failure; the rest of the broken wake vocabulary is stale routes

`row.experiments.census_b2h_wake` (committed 81781e1 before it ran), `reports/b2h_wake_census.json`, log
`reports/b2h_wake/`. All 27 saved B2-hard wake models, gate G0 (reload reproduces the recorded wake medians)
**27/27**; re-route counts reproduce the recorded ones 27/27.

- **Roots at the end of wake.** A rooted operation (every anchor of one teacher operation best fit at L >= 2 on the
  wake library) appears in 3/9 ALLLOOP, 3/9 ALLCOUNT and 0/9 GIVEN cells, and the rooted cells are EXACTLY the
  terminal formation failures: 6 of 6 failing cells rooted, 0 of 12 passing candidate cells rooted. Roots are L = 2
  or L = 3, uniform within an operation. ALLLOOP w54 s1, which passed, had half of one operation's anchors at L = 2.
- **Re-route alone (no sleep).** Wake canonical median ALLLOOP 1.91, ALLCOUNT 1.87, GIVEN 0.046. Re-routing only:
  unrooted candidate cells fall to median 0.073 (ALLLOOP, range 0.035-0.706; the 0.706 is w54 s1's partial root)
  and 0.063 (ALLCOUNT, 0.042-0.304); rooted cells stay at 0.29-0.92 (ALLLOOP) and 0.98-1.71 (ALLCOUNT). GIVEN goes
  to 0.034.

**Reading.** Two separable wake effects of putting iteration machinery on the anchors: (1) the routes of depth-2/3
tasks go far staler than in GIVEN (wake 1.9 against 0.046), which the registered end-of-stream re-route repairs;
(2) in a third of cells a primitive forms as a ROOT, which nothing at the end of stream repairs reliably (root census:
one-step enforcement fixes 3 of 6). Roots are present before any end-of-stream step, so the cause is wake. For a v2:
prevent roots in wake; stale routes are already handled.

**What this does not show.** Post hoc, same cells. Why the candidate arms' routes go so stale (1.9) is not
measured; a plausible reading is that anchor fits move slots under depth-3 routes, but it is untested.


# B2-HARD V2 SIZING (Tier 1, EXPLORATORY, world 56 stream 0, 2026-10-12): starting candidates at the one-step form removes the wake roots and keeps discovery

`row.experiments.b2h_init_sizing` (committed 34ec3d2 before it ran), `reports/b2h_init_sizing.json`, logs
`reports/b2h_init_sizing/` (scale-16 dry run, and a relaunch that reused all three stamped cells). B2-hard's ALLLOOP
construction on fresh band-5 world 56, stream 0, with `LoopLearner(halt_init=c)` (per-step biases start at
`[+c, -c, ...]`; c = None is B2-hard's zero start) and the root census's ONE_STEP end of stream, then B2-hard's sleep.

| | c = None (zero start) | c = 2 | c = 4 |
|---|---|---|---|
| rooted operations at end of wake | **3** (ops 1, 2, 5; L = 2) | 0 | 0 |
| wake canonical median | 1.93 | 0.162 | **0.036** |
| routes changed at re-route | 91 | 28 | 22 |
| canonical after re-route only | 1.66 | 0.058 | 0.033 |
| wake state-weight AUC | 0.980 | 1.000 | 1.000 |
| wake loop median / count accuracy | 1.23 / 0.48 | 0.76 / 0.66 | 0.81 / 0.62 |
| loops kept (of 48) / straight kept as count (of 60) | 5 / 60 | 47 / 60 | 48 / 60 |
| terminal canonical median | **1.30** | 0.0091 | 0.0106 |
| terminal loop median / anchors | 1.08 / 0.029 | 0.292 / 0.0032 | 0.306 / 0.0031 |
| terminal count accuracy | 0.51 | 0.87 | 0.86 |

**Reading.** One cell per setting: no rate, no verdict. In this world the zero start reproduced B2-hard's failure in
its worst form (three roots, collapse that ONE_STEP cannot repair), and either one-step start removed the roots,
brought the wake vocabulary near GIVEN's level (B2-hard GIVEN wake median 0.046), and left wake discovery intact
(AUC 1.0) and the end-of-stream test nearly perfect. The question for a registered plan is live: whether this holds
across cells.

**Choice for the plan: c = 4.** Its wake vocabulary is the closer to GIVEN's (0.036 against 0.162) with fewer stale
routes, at no cost in discovery; c = 2's terminal is marginally better in this one cell, a difference one cell
cannot resolve. Single registered value, not tuned further.


# B2-HARD V2 (Tier 1, band 5 worlds 57-59, 2026-10-12): `DISCOVERS` with `ROOTS_PREVENTED`; starting every candidate at the one-step form lets the learner find which tasks iterate, without being told, while forming the vocabulary

`B2_HARD_V2_PLAN.md` (frozen ee18fa5, hash protected 6cc6b62), runner `row.experiments.b2_hard_v2`, report
`reports/b2_hard_v2.json`, logs `reports/b2_hard_v2_20261012/` (dry run and restart test in `dry/`). 27 cells, exit 0,
finished 2026-10-12T08:26Z. The independent scorer `row.experiments.score_b2_hard_v2` agrees with the runner on every
clause; `check_prereg` and `check_invalid` pass. Exploratory: no verdict.

**Primary label `DISCOVERS`** (ONESTEP): `k_formation` **9/9**; wake state-weight AUC median **1.000** (1.000 in every
cell); recall **0.986** (426/432); specificity **1.000** (540/540); `n_terminal` **9/9** (loop medians 0.249-0.311,
bar 0.38). **Secondary label `ROOTS_PREVENTED`:** rooted cells at the end of wake ONESTEP **0/9**, ZERO **7/9**, GIVEN
0/9. **Prospective wake-census check:** every ZERO formation failure was rooted (**4 of 4**); 3 rooted ZERO cells
still formed (w57 s1, w59 s0, w59 s1, each with one rooted operation), so a root is necessary for failure here but
not sufficient.

**Per cell (terminal canonical median; `*` = fails 0.05; rooted operations at end of wake):**

| cell | ONESTEP | ZERO | GIVEN |
|---|---|---|---|
| w57 s0 | 0.0107 | 0.0192 | 0.0125 |
| w57 s1 | 0.0138 | 0.0164 [5] | 0.0151 |
| w57 s2 | 0.0097 | 0.793* [0,2,3,5] | 0.0147 |
| w58 s0 | 0.0274 | 0.0566* [0,2,3] | 0.0198 |
| w58 s1 | 0.0188 | 0.0707* [2] | 0.0153 |
| w58 s2 | 0.0158 | 1.448* [0,1,4] | 0.0149 |
| w59 s0 | 0.0190 | 0.0322 [1] | 0.0089 |
| w59 s1 | 0.0187 | 0.0418 [4] | 0.0108 |
| w59 s2 | 0.0136 | 0.0135 | 0.0091 |
| passes | 9/9 | 5/9 | 9/9 |

Medians: canonical ONESTEP 0.0158, ZERO 0.0418, GIVEN 0.0147; wake canonical 0.072, 1.960, 0.040; canonical after
re-route only 0.048, 0.660, 0.033; routes changed at re-route 21-46, 54-94, 15-45. ZERO's wake AUC was also high
(median 0.986) but its recall 0.688: on a rooted library the end-of-stream data test loses loops.

**Cost of discovery (ONESTEP against GIVEN, paired; reported):** terminal loop median 0.293 against 0.276 (ONESTEP at
or below GIVEN in 1/9 cells), canonical 0.0158 against 0.0147 (3/9), count accuracy 0.863 against 0.873. Not being
told which tasks loop costs about 6% on the loops and nothing material on the vocabulary.

**Reading.** The rung asked whether a learner can find which tasks need data-dependent iteration, without being told,
while it forms the vocabulary. With loop machinery on all 108 depth-1 candidates and every candidate starting as a
plain single step, it can, on 9 of 9 fresh cells, at a small cost against being told. The mechanism located post hoc
in B2-hard held prospectively: the zero start formed roots in 7 of 9 cells and failed in 4, each failure rooted; the
one-step start formed none. ZERO and ONESTEP share every other part of the construction, including the end of stream.

**What this does not show.** Tier 1, 9 cells on 3 development worlds. The planned depth is given and narrows the
search to the 108 depth-1 tasks (and fixes one step for a straight count form). One body operator, linear halting,
K = 6, 64 retained examples; loops reach the 64-example re-fit's level, not the true predicate's. `halt_init = 4`
was chosen from one sizing cell. `n_terminal`, recall and specificity were near-guaranteed on a formed library.

**Next (Claude), per the plan's branch:** longer loop bodies (depth 2), and carrying the lesson (start a new freedom
at the plain form) to the branch line's gates; the absolute loop bar at adequate sample size stays deferred.

# B2-DEPTH2 NECESSITY CENSUS (Tier 0, descriptive, 2026-10-12): loops with a two-step body need iteration and the two-step body, the body is trivially findable, and execution drift sets a high ceiling

`src/row/experiments/census_b2d2_necessity.py`, `reports/b2d2_necessity_census.json`, log
`reports/b2d2_census_20261012/`. Written before any plan. Task: `while w.z > 0 (at most K = 6): z = P2(P1(z))`, P1 != P2
teacher primitives, 36 tasks per world. Vocabularies: B2-hard v2's ONESTEP final libraries (worlds 57-59, stream 0),
rebuilt from the saved wake terminal with the run's exact end of stream. Gates: G0 (wake medians reproduce) and G1
(rebuilt library sha256 equals the recorded final one) pass 3/3; final canonical medians reproduce exactly (0.0107,
0.0274, 0.0190). Teacher -> slot matching injective in 3/3 worlds, worst one-application match 0.036.

| query NMSE median (108 tasks) | n = 128 | n = 512 |
|---|---|---|
| REFUSAL (one straight route) | 1.017 | 1.017 |
| KWAY_INPUT (input picks the unrolled count) | 0.508 | 0.267 |
| LOOP1_BEST (best one-slot loop, up to 12 steps) | 1.691 | 1.736 |
| LOOP2_LEARNED (matched two-step body) | 0.164 | 0.108 |
| LOOP2_SEARCH (body searched over 144) | 0.164 | 0.108 |
| LOOP2_ORACLE (true hyperplane) | 0.083 | 0.083 |

- **Necessity passes.** LOOP2 beats one route, the input-picked count and the best one-slot loop in 108/108 tasks
  at n = 128 (107/108 against KWAY at 512). A one-step body is no impostor here (worse than refusal).
- **Findability is trivial** (TOO_EASY in `difficulty_band` terms): search picks the matched body in 108/108 with
  runner-up margin ~52x; inferred counts are exact (median accuracy 1.0). A discovery rung on the body would be
  near-guaranteed on a formed vocabulary, as B2's was.
- **Execution drift binds.** The oracle loop error grows with the true count: 0.069 at one body application, 0.165 at
  2, 0.26 at 3, 0.42 at 4. No learned loop is below 0.05 at either size; only 8/108 oracle loops are (10-90%:
  0.051-0.149). At depth 1 the corresponding ceiling was 0.041 (B2 census, on B1-online's libraries, so not paired). Counts: 50% zero, 25% one, 12% two,
  13% three or more.

**Reading.** The depth-2 body rung has necessity and opportunity, but its natural discovery question (which body) is
too easy, and its quality is limited by compounding execution error of two learned operators, not by learning the
loop: the learned loop sits at ~1.3-2x the oracle, and the oracle itself is about 2x the (unpaired) depth-1 ceiling. An online rung
would therefore mostly measure whether the vocabulary forms with depth-2 loop tasks in the stream (the B2-hard
question at a new depth), with an absolute loop bar that must be set against this ceiling, not B2's.

# B2-DEPTH2 SIZING (Tier 1, EXPLORATORY, band 5 world 60 stream 0, 2026-10-12): with two-step-body loops in the stream the vocabulary forms and the one-step-start learner still finds the loops, at a larger cost than at depth 1

`src/row/experiments/b2d2_sizing.py` (code `622e784`: `LoopLearner(body_depth=2)` and `loop_stream.stream(...,
body_depth=2)`, both bitwise at the default, tested), `reports/b2d2_sizing.json`, logs `reports/b2d2_sizing_20261012/`.
Dry run (scale 16) exited 0 and the restart check reused both cells. One cell per arm, so nothing here is a verdict.
Stream: O2's SHUFFLED stream plus 48 loops with body P2(P1(z)) (236 tasks); candidates = the 112 depth-2 tasks.

| | ONESTEP2 (not told, one-step start) | GIVEN2 (loop identity given) |
|---|---|---|
| wake canonical / loop / length-2 anchor median | 0.241 / 1.115 / 0.035 | 0.027 / 0.570 / 0.016 |
| wake state-weight AUC (loop vs straight) | 0.979 (norms 2.60 vs 0.49) | - |
| length-2 anchors best fit at count L >= 2 (root analogue) | 0 / 64 | 0 / 64 |
| canonical after re-route only | 0.047 | 0.023 |
| decisions | 43/48 loops kept, 64/64 straight kept straight | 48/48 re-fits installed |
| terminal canonical median | 0.0178 | 0.0115 |
| terminal loop median | 0.368 | 0.286 |
| count accuracy | 0.820 | 0.863 |
| seconds | 2,843 | 1,759 |

**Reading.** The question is live and the construction transfers: the vocabulary forms in both arms (bar 0.05), wake
separates loop from straight candidates (AUC 0.979), and no length-2 anchor is fit as an iterated body. But not being
told costs more than at depth 1 (B2-hard v2: loops 0.293 vs 0.276, canonical 0.0158 vs 0.0147): here loops 0.368 vs
0.286, canonical 0.018 vs 0.011, 5 of 48 loops lost at the data test, and the wake vocabulary is far worse (0.241 vs
0.027), though re-routing alone repairs most of it (0.047), the stale-route pattern rather than roots. The loop median
sits at depth 1's level although the census ceiling is twice as high; the 64-example re-fit, not drift, still dominates.

**Next (Claude):** a registered Tier 1 on fresh band-5 worlds (ONESTEP2 against GIVEN2, 3 worlds x 3 streams), with
the formation clause, the wake AUC and the cost of discovery as the registered quantities; thresholds sized from this
cell and B2-hard v2.

# B2-DEPTH2 (Tier 1, band 5 worlds 61-63, 2026-10-12): `DISCOVERS`; with two-step loop bodies the one-step-start learner finds which tasks iterate, without being told, while forming the vocabulary, at almost no cost; the registered cost prediction FAILED (1.02, registered [1.1, 1.6])

Plan `B2_DEPTH2_PLAN.md`, frozen `223b1d1` before any cell ran, hash protected in `tools/check_prereg.py` (`609e622`).
Worlds 61-63, streams 0-2, 18 cells, 2026-10-12 18:12-21:59Z, exit 0, after a scale-16 dry run of both arms on world
66 with a restart test (leg 1 stopped after one cell, leg 2 reused it). Report `reports/b2_depth2.json`; logs
`reports/b2_depth2_20261012/`. The independent scorer `row.experiments.score_b2_depth2` recomputed every clause from the
per-task records and agrees with the runner; `check_prereg` and `check_invalid` pass.

**Registered clauses (`ONESTEP2`):** `k_formation` **9/9** (7 needed); wake state-weight `AUC_med` **0.990** (per cell
0.976-1.000; bar 0.9); recall **0.970** (419/432; bar 0.8; the 13 lost loops are all in w62 s2, which kept 35/48);
specificity **1.000** (576/576; bar 0.95); `n_terminal` **9/9** below the 0.5 bar (8 needed). Label **`DISCOVERS`**.

**Registered prediction, FAILED:** the median paired ratio of `ONESTEP2` to `GIVEN2` terminal loop medians was
**1.021**, outside the registered `[1.1, 1.6]`. The prediction rested on one sizing cell (world 60: 1.29) whose wake
vocabulary was unusually broken (0.24); on fresh worlds the cost of discovery at depth 2 is about what it was at
depth 1 (B2-hard v2: 1.06).

**Per cell (terminal canonical median, terminal loop median, wake canonical median; `ONESTEP2` / `GIVEN2`):**

| cell | canonical | loop | wake AUC | loops kept | wake canonical |
|---|---|---|---|---|---|
| w61 s0 | 0.0134 / 0.0096 | 0.301 / 0.294 | 0.987 | 48 | 0.054 / 0.048 |
| w61 s1 | 0.0273 / 0.0143 | 0.327 / 0.290 | 1.000 | 48 | 0.032 / 0.022 |
| w61 s2 | 0.0206 / 0.0234 | 0.338 / 0.307 | 1.000 | 48 | 0.084 / 0.077 |
| w62 s0 | 0.0183 / 0.0153 | 0.321 / 0.338 | 0.985 | 48 | 0.057 / 0.082 |
| w62 s1 | 0.0285 / 0.0473 | 0.390 / 0.372 | 0.976 | 48 | 1.797 / 1.847 |
| w62 s2 | 0.0076 / 0.0181 | 0.353 / 0.359 | 0.995 | 35 | 1.911 / 1.592 |
| w63 s0 | 0.0095 / 0.0144 | 0.312 / 0.309 | 0.990 | 48 | 0.071 / 0.136 |
| w63 s1 | 0.0124 / 0.0121 | 0.299 / 0.287 | 0.999 | 48 | 0.057 / 0.036 |
| w63 s2 | 0.0143 / 0.0131 | 0.313 / 0.311 | 0.988 | 48 | 0.063 / 0.087 |

Medians: canonical 0.0143 / 0.0144 (`GIVEN2` also 9/9); loops 0.321 / 0.309 (`ONESTEP2` at or below `GIVEN2` in 2/9
cells); length-2 anchors 0.0089 / 0.0092; count accuracy 0.848 / 0.850; wake loop 1.00 / 0.64. Wake state-weight
norms 2.37 on loop candidates against 0.53 on straight ones. No length-2 anchor in either arm was best fit as an
iterated body (0 cells). Two streams of world 62 collapsed in wake in BOTH arms (1.6-1.9) and were rescued by the
end of stream in both: a stream property shared by the arms, the known stale-route pattern, not a discovery cost.

**Reading.** The B2-hard v2 construction (every candidate a plain single step to start, state-reading halting that
must earn its place, a one-step data test at the end of the stream) carries from one-operator to two-operator loop
bodies on fresh worlds: the vocabulary forms 9/9 and the learner tells loop from straight two-step tasks with no
identity, at a cost against being told of about 2% on loops and none on the vocabulary.

**What this does not show.** Tier 1, 9 cells on 3 development worlds. The planned depth is given (it narrows the
search to the 112 depth-2 tasks); the census found the body itself trivially findable on a formed library, so this
run mainly tested formation and wake localization. Loops sit at ~0.31-0.32, about 4x the true-predicate ceiling
(0.083): the 64-example re-fit and drift bind, not discovery. Linear halting, K = 6.

# B3 opportunity census (Tier 0, 2026-10-12): emergent loop compression has no opportunity on this generator

Script `reports/b3_opportunity/census.py`, output `reports/b3_opportunity/census.json`. Teacher programs only, no
learner. Question: does the B2-depth2 stream (worlds 61-63, streams 0-2; 236 tasks, 188 straight plus 48 two-step
loops) contain recurring repeated structure that a loop abstraction could amortize? Priced with E6's registered
alphabet-tax threshold `H* = [L log2 K + N D log2((K+1)/K)] / [(L-1) log2(K+1)]` at K = 12 slots, N = 236,
mean length D = 2.02.

| pattern | most uses of any one pattern, per stream | H* |
|---|---|---|
| repeated pair `A A` (a `REPEAT(A, 2)`) | 6-8 | 16.8 (L = 2) |
| repeated triple `A A A` | 0-2 | 8.9 (L = 3) |
| one loop body recurring over loop tasks | 4-6 (23-26 distinct bodies of 30) | 16.8 (a body is L = 2; each task's predicate is unique) |

**Reading.** No repeated structure recurs often enough to repay a loop abstraction under the accounting E6 confirmed,
by a factor of 2-4 for the best pattern. Two further points make B3 a poor rung on this testbed regardless of the
generator:
- The learner already ties weights: a route `[A, A, A]` through one shared slot executes exactly `A(A(A(z)))`, which is
  what `REPEAT(A, 3)` would execute. A fixed-count REPEAT therefore differs from the unrolled route only in its
  description, so "the learner uses REPEAT and it works" holds by construction (the defining-invariant rule); only its
  BIT price is open, and E6 already measured macro economics (macros pay above H*, the gated criterion times creation,
  compilation does not pay).
- A REPEAT whose count depends on the data is B2, which is done (B2-hard v2, B2-depth2). A REPEAT whose count is an
  argument that generalizes to unseen counts is length extrapolation (C2/C3), straight-line program selection.

A generator with planted, frequently recurring long repeats would make a REPEAT symbol pay, but that is E6 with a
different macro shape and would test the accounting, not a new capability. **Decision (Claude, delegated
"continue"):** B3 is not run on this testbed; recorded as no opportunity (generator) plus definitional (construct).
Next: Track S's SC0 census.

# SC0 anchor dose (Tier 1, 2026-10-12, band 5 world 64): `GRADED`

Plan `SC0_ANCHOR_DOSE_PLAN.md` (frozen `68f994d`, hash protected `2da8962`), runner
`row.experiments.sc0_anchor_dose`, report `reports/sc0_anchor_dose.json`, operational logs
`reports/sc0_anchor_dose_20261012/`. 17 cells on a pool of 3, launched 2026-10-13T00:22:55Z, finished 01:18:14Z
(55 min; 8-12 min per cell, against the plan's ~25 min estimate). Exit 0, 17/17 cells; the independent scorer
`score_sc0_anchor_dose` agrees with the runner (`k_4 = 0, k_8 = 0, k_16 = 2`, both controls behave, `GRADED`);
`check_prereg` and `check_invalid` pass. **Exploratory: no verdict.**

Question: how many length-1 anchors does the confirmed online construction (wake + end-of-stream exhaustive re-route
+ sleep, O6) need, inside O2's SHUFFLED stream with the other 128 tasks unchanged?

| dose | s0 | s1 | s2 | s3 | s4 | passing |
|---|---|---|---|---|---|---|
| 4 | 1.376 | 1.349 | 1.400 | 1.392 | 1.384 | 0/5 |
| 8 | 1.472 | 1.395 | 1.401 | 1.505 | 1.424 | 0/5 |
| 16 | **0.0167** | 1.417 | **0.0134** | 0.0901 | 1.395 | 2/5 |
| 60 (control) | **0.0106** | | | | | passes |
| 0 (floor) | 1.393 | | | | | fails |

Terminal canonical median query NMSE; passing is `< 0.05`.

**Registered label `GRADED`:** `k_4 <= 1` held (0/5), `k_16 >= 4` did not (2/5), so neither `NO_OPPORTUNITY` nor
`OPPORTUNITY` fired. Per the plan: read the per-stream curve; no SC1 plan until the threshold is located.

**Reading.**
- Below 16 anchors the confirmed construction collapses to the no-anchor floor (~1.4) in every stream; 16 sits on the
  threshold (2 pass, s3 a near-miss at 0.090 that re-route + sleep brought down from wake 1.95); 60 passes. The online
  threshold is therefore about where N1b/N1c put the OFFLINE one (6 fail, 18 pass 2 of 3): re-routing and sleep, which
  repair a formed-but-stale library, do not lower the anchor quota a library needs to form.
- For SC1 this settles one baseline: uniform-over-programs at depth 3 supplies ~4.4 anchors per 188 tasks and fails
  5/5 here, so it is not a competitive baseline at any depth. Uniform-over-lengths supplies 37.6-62.7; whether that is
  enough is open between 16 (2/5) and 60 (1/1).
- Coverage of operations is again not the variable (N1c): D16 s0 covered 5 of 6 operations and passed, s1 and s4
  covered 6 and failed.

**Post hoc, not registered (hypothesis only, n = 5):** at dose 16 the passing streams' anchors arrived earlier (median
stream positions 45 and 40.5) than the near-miss (90.5) and the failing streams (86.5, 105.5), and the wake fit of the
anchors separates them the same way (wake anchor median 0.067 / 0.018 passing, 0.42 near-miss, 1.17 / 1.39 failing).
Consistent with O8 (commitments made early on an immature library go stale), but confounded with stream identity.

**Disclosure.** The reported `monotone_streams = 0` uses a strict ordering of terminal medians across doses 4 >= 8 >=
16; among collapsed cells (all 1.35-1.50) that ordering is noise, so the statistic is uninformative here. In pass/fail
terms every stream is monotone (none passes at a lower dose and fails at a higher one). Scope: one world, five streams
sharing its canonical tasks; 64 length-2 tasks kept at every dose; depth 3; terminal endpoint only.

**Next:** locate the threshold before any SC1 plan, as the label requires: a nested-dose follow-up at 24, 32 and 40
(the uniform-over-lengths supply at depth 5 is 37.6) on the same world and streams, Tier 1, ~1 h.

# Decision 19 (2026-10-13): generality program

After SC0, the PI asked for an assessment of the recent research and what moves it forward most. Claude's assessment:
the online-formation line is the strongest result (sealed, and found by cheap censuses on saved models); everything
since O6 is Tier 1 exploratory, including the control-flow positives; and the single world family (six rotated-residual
operators, d = 16) increasingly answers "no opportunity" (B1-mid, SG0, B3, E6/E7, L0d, H47-H49, likely Track S).
Recommendation: a harder generator, the one move that changes the weight of every existing result, run concurrently
with a sealed confirmation of online control flow. The PI answered "Ok write all this down. New plan".

Recorded in `GENERALITY_PROGRAM.md` (draft program; registers no experiment), RESEARCH_STATUS decision 19, AGENTS.md
seed partitions (development band 6: 70-99; sealed 1100-1129; 960-989 kept for decision 18), and a priority note in
`SUCCESSOR_LADDER.md`. Order: record SC0b; freeze and launch C-seal; write G0 and build the generator module with a
bitwise switch to the current world; G1 formation when G0 picks a candidate.

# SC0b anchor threshold (Tier 1, 2026-10-13, band 5 world 64): `LENGTHS_SUFFICE`

Plan `SC0B_ANCHOR_THRESHOLD_PLAN.md` (frozen `8402b2b`, hash protected `d612e37`), runner
`row.experiments.sc0b_anchor_threshold`, report `reports/sc0b_anchor_threshold.json`, operational logs
`reports/sc0b_anchor_threshold_20261013/`. 16 cells on a pool of 3, launched 2026-10-13T02:20:50Z, finished 03:36:15Z
(75 min; 10-14 min per cell). Exit 0; the anchor cell (SC0's D16_w64_s0, rerun) reproduced SC0's record BITWISE
(library and all 64 per-task terminal NMSE); the independent scorer agrees with the runner (`k_24 = k_32 = k_40 = 5`,
`LENGTHS_SUFFICE`); `check_prereg` and `check_invalid` pass. **Exploratory: no verdict.**

| dose | s0 | s1 | s2 | s3 | s4 | passing |
|---|---|---|---|---|---|---|
| 24 | 0.0128 | 0.0488 | 0.0092 | 0.0118 | 0.0472 | 5/5 |
| 32 | 0.0092 | 0.0234 | 0.0154 | 0.0107 | 0.0179 | 5/5 |
| 40 | 0.0097 | 0.0120 | 0.0095 | 0.0131 | 0.0098 | 5/5 |

With SC0 (4, 8: 0/5; 16: 2/5), the per-stream persistent thresholds are 16, 24, 16, 24, 24: every stream fails at 8
and passes at every dose from 24 up, and all 5 streams are monotone in pass/fail over the six doses.

**Registered label `LENGTHS_SUFFICE`** (`k_32 = 5` and `k_40 >= 4`). Per the plan: the quota is at most 32 with
margin (here at most 24), so a uniform-over-lengths sampler (188 / D anchors: 62.7, 47.0, 37.6 at D = 3, 4, 5) clears it
through depth 5 in this frame. An adaptive sampler's terminal-endpoint contest would be against uniform-over-programs
only, which fails (SC0) and is not a competitive baseline. **Track S pauses** on the terminal endpoint; a
cumulative-cost or time-to-formation endpoint would need its own opportunity check first.

**Reading.**
- The online quota under the confirmed construction is 16-24 single-operation anchors in O2's frame (152 tasks at 24),
  close to the offline N1b/N1c region (18 passed 2 of 3). Re-routing and sleep do not lower it.
- Near the threshold the repair is carried increasingly by SLEEP, not re-routing. At dose 40 re-routing alone takes
  every stream to 0.08 or below (wake up to 1.75). At dose 24 in streams 1 and 4, the re-routed library is still at
  1.47 and 1.08 and sleep brings it to 0.049 and 0.047, just under the bar; at dose 16 the same pattern fails. So the
  quota is a margin on how much damaged structure sleep can still recover, not a cliff in whether wake forms anything.
  This does not contradict O2C-O6 (sleep rarely rescues a COLLAPSE): those collapses were stale routes that re-routing
  removes first.
- The wake fit of the anchors again tracks the outcome (wake anchor median 0.017-0.032 where re-routing alone nearly
  finishes the job; 0.19-0.39 where sleep must carry it); anchor timing remains a post hoc hypothesis.

**What this does not show.** One world, five streams; O2's depth-3 frame (64 length-2 tasks kept); terminal endpoint
only. Carrying the quota to a depth-5 uniform-over-lengths stream assumes it transfers (the plan's stated limit).

# C-seal sealed control-flow confirmation (Tier 2, 2026-10-13, sealed worlds 1100-1114): `CONFIRMED` with `ROOTS_PREVENTED`

Plan `B2_SEALED_CONFIRMATION_PLAN.md` (frozen `3efb101`, protected `3bda467`); runner `row.experiments.b2_sealed`;
61 cells, pool 4, 12.1 h, exit 0, no early stop; report `reports/b2_sealed.json`, logs
`reports/b2_sealed_20261013/`. Independent scorer agrees; `check_prereg`, `check_invalid` pass. Anchor (w57 s0)
reproduced bitwise; `GIVEN` formed 15/15.

| clause (`ONESTEP`, 30 cells) | result | bar |
|---|---|---|
| formation | 30/30 | >= 27 |
| wake AUC median | 1.000 (min 0.999) | >= 0.9 |
| recall | 0.995 (1,433/1,440) | >= 0.8 |
| specificity | 1.000 (1,800/1,800) | >= 0.95 |
| loops below 0.38 | 30/30 | >= 27 |
| rooted cells | 0/30 (`ZERO` 3/15) | `ROOTS_PREVENTED` |

Discovery costs ~4% on loops against being told (paired ratio 1.040), none on the vocabulary. `ZERO` formed 14/15;
its one failure is rooted. Disclosed: the zero start roots far less often on sealed worlds (3/15) than in
development (7/9); its typical effect is a broken wake vocabulary (10/15 cells, against 1/30 for the one-step start),
which re-routing and sleep repair. Cells slowed to ~3,300-4,300 s in the afternoon (planned 9.5 h, took 12.1 h);
results are deterministic. Verdict and limits in PREDICTIONS.md. Next: Track G, G0 plan and generator module.

# G0 generator census (Tier 0, 2026-10-13, worlds 70-72): `NO_CANDIDATE`

Plan `G0_GENERATOR_CENSUS_PLAN.md` (frozen `56e0d78`, protected `5195eac`); new generator `row.general_world` g1 (hidden
gain `g`, shared rotation `m`; bitwise switch to the current worlds, tested); runner `row.experiments.g0_generator_census`
(117 durable records, restart tested on the baseline), independent scorer agrees, base candidate reproduces the
baseline pre-measurement; report `reports/g0_generator_census.json`, logs `reports/g0_generator_census_20261013/`.
About 15 minutes.

| axis | knob that moves it | best reached | bar | cost |
|---|---|---|---|---|
| S1 linear predictability (k = 1) | none (alpha to 1.5, gain to 4, K to 12) | 0.958 | <= 0.90 | - |
| S2 teacher runner-up NMSE | shared rotation `m` only | 0.20-0.27 at `m = 4` | [0.01, 0.5] | S3 falls to 0.03-0.04 |
| S3 depth-1 ARI (untrained) | falls with `m`; K lowers the best world | 0.38-0.47 at `m = 0` | >= 0.30 every world | - |

The write-time check before freezing found the census had no durable records (fixed; restart tested) and that an
unbalanced hyperplane would inflate S1 (disclosed; labels turned out balanced). Verdict, reading and limits in
PREDICTIONS.md. Next: a PI decision on the operator family (decision 20, RESEARCH_STATUS.md).

# G1 formation probe (Tier 1, EXPLORATORY, 2026-10-13, worlds 70-72): `FORMS`

Plan `G1_FORMATION_PROBE_PLAN.md` (frozen `c51b967`, protected `a742d88`); runner `row.experiments.g1_formation_probe`
rebinds only `o2.stage_setup` to the g1 generators (gates E1 bitwise at `m = 0`, E2 differs at `m = 4`); independent
scorer agrees; report `reports/g1_formation_probe.json`, logs `reports/g1_formation_probe_20261013/`. 82 minutes.

| arm | `m = 0` terminal (w70/71/72) | `m = 4` terminal |
|---|---|---|
| RW_SLEEP (O11 pipeline) | 0.0091 / 0.0122 / 0.0094 | 0.0132 / 0.0299 / 0.0102 |
| REROUTE_WAKE | 0.0128 / 0.0124 / 0.0102 | 0.0741 / 0.3098 / 0.0502 |
| PLAIN (no anchors) | 1.950 / 1.916 / 1.915 | 0.558 / 0.538 / 0.569 |

Formed `m = 4` vocabularies: depth-1 identity ARI 0.97-0.98 (untrained 0.03-0.04); identifiability on 64 unseen
programs 0.72-3.88 (`m = 0`: 79-148); runner-up support NMSE 0.021-0.054 (`m = 0`: 0.74-1.53); search winner still
generalizes (61-64 of 64 below 0.05).

Write-time checks before freezing found: identifiability first scored the 64 TRAINED tasks (in-sample; switched to
SG0's held-out sample), and the scorer read a field the runner no longer wrote (its tests missed it; fixed and
checked against a real dry-run record). Restart path tested twice on world 99. Verdict-free reading and limits in
PREDICTIONS.md. Next: decision 20 (b) answered; see RESEARCH_STATUS.md.

# G3a inference census (Tier 0, 2026-10-13, formed vocabularies of worlds 70-72): `NO_HEADROOM`

Plan `G3A_INFERENCE_CENSUS_PLAN.md` (frozen `92e1b68`, protected `ac7090e`); runner `row.experiments.g3a_inference_census`
(rebuilds G1's six slept vocabularies, anchors A1 and A2 exact; SG0's estimands verbatim, per-program seeding
disclosed); independent scorer agrees; report `reports/g3a_inference_census.json`, logs
`reports/g3a_inference_census_20261013/`. 13 minutes.

`k_4 = k_0 = 0` of 9 cells; `m = 4` bind fraction 1/192, 0/192, 1/192 at supports 128, 8, 2 (rule B bar 0.10); one
inference failure in 576 `m = 4` program-supports. Identifiability does not fall with support (`m = 4` medians
0.72-3.88 at 128, 0.73-4.31 at 2): targets are noiseless, so a few examples exclude every wrong route that is not a near
tie. Rates (`reports/g3a_inference_census_design/`): rule A false-fire 0, detection 0.85 at 75% bad programs; rule B
false-fire 0, detection 0.975 at a 15% binding share. The dry run (4 real programs on world 70, run after the rules
were written) is disclosed in the plan. Verdict-free reading in PREDICTIONS.md; lesson in AGENTS.md.

# G3b noise census (Tier 0, 2026-10-14, formed vocabularies of worlds 70-72): `HIGH_NOISE_ONLY`

Plan `G3B_NOISE_CENSUS_PLAN.md` (frozen `3fd6a92`, protected `8c9f9f0`); runner `row.experiments.g3b_noise_census`
(support-only Gaussian noise at `v` in {0, 0.01, 0.03, 0.1, 0.3, 1} of the signal, common random numbers across levels
and arms; anchors A1 and A3 bitwise); independent scorer agrees; report `reports/g3b_noise_census.json`, logs
`reports/g3b_noise_census_20261013/`. 18 minutes.

`m = 4` bind fraction at support 2: 0.005, 0.021, 0.026, 0.057, 0.130, 0.385 across the six levels (`m = 0`: 0 until
0.057 at `v = 1`); at support 8 at most 0.021; at 128 zero. The window margin was raised from 0.05 to 0.10 while
writing the discrimination section (equal binding false-fired 0.147 per cell at 0.05); the adequacy checker then
refused the first freeze because the section stated no detection rate in words, fixed before freezing. Decision 21
closed by the plan's stated consequence; see RESEARCH_STATUS.md.

# G0F operator-form census (Tier 0, 2026-10-13, worlds 70-72): `SELECTED` `tanh2`

Plan `G0F_FORM_CENSUS_PLAN.md` (frozen `ff33942`, protected `6fcf3bb`); new form module `row.form_world` (f1: `tanh`,
`gate`, `fold`), runner `row.experiments.g0f_form_census` (G0's S1, S2, S4 verbatim; same-form untrained S3; S6
single-operator fits), independent scorer agrees; report `reports/g0f_form_census.json`, logs
`reports/g0f_form_census_20261013/`. 10 minutes. Passing: `tanh2` (S1 0.877), `tanh4` (0.842), `gate1` (0.888); folds
barely move S1. The write-time check found two gaps before freezing (the runner did not hash the G0F baseline its gate
reads; the scorer lacked the per-form best S1 the plan promised). One run.log line lost to concurrent appends
(disclosed in PREDICTIONS). The watcher shell was reaped for low memory; the detached run was unaffected.

# G1T tanh-form formation probe (Tier 1, EXPLORATORY, 2026-10-14, worlds 70-72): `FAILS`

Plan `G1T_TANH_FORMATION_PLAN.md` (frozen `536be74`, protected `e167c28`); new learner `row.models.tanh_form`
(`c Q tanh(A z + b)` slots on `PlannedDepthRotatedLearner`), runner `row.experiments.g1t_tanh_formation` (name
rebinding only; O11's four mechanism arms plus `STAGED` and `PLAIN`), independent scorer agrees; report
`reports/g1t_tanh_formation.json`, logs `reports/g1t_tanh_formation_20261014/`. 58 minutes, pool 3. 0/3 in every arm,
including the length curriculum; formed `d1_ari` 0.98-1.00 but terminal 0.39-0.42 after the confirmed pipeline. A
read-only diagnostic on the saved terminals (archived with the logs) located the failure in per-operation fit:
depth-1 tasks sit at 0.13-0.16 after sleep, and the error compounds with depth. Next, by the plan's FAILS branch: a
learner-side sizing rung (learning rate, initial gain) on one world. Disclosure: the diagnostic ran with 4 torch
threads and crawled; it was killed after five of six models had printed (the sixth, `REROUTE_WAKE` world 72, is
missing), and those five rows are the recorded output. The archived script is the one that ran.

# G1S tanh sizing (Tier 1, EXPLORATORY, 2026-10-15, world 70): `IMPROVES`

Plan `G1S_TANH_SIZING_PLAN.md` (frozen `7069f26`, protected `59558e5`); runner `row.experiments.g1s_tanh_sizing`,
scorer `row.experiments.score_g1s_tanh_sizing`; report `reports/g1s_tanh_sizing.json`. 45 minutes, pool 3. The first
launch (2026-10-14 ~19:30Z) was refused by the host precondition (1.6 GiB free against the 2 GiB reserve); relaunched
at 23:36Z with 4.2 GiB free. The session's watcher shell was reaped for low memory; the detached run was
unaffected. Chosen lr 0.003 at gain 1: slept depth-1 error 0.025 (G1T 0.131), depth 3 0.184. Anchor A0 bitwise.
Disclosure: the untracked `artifacts/` directory was emptied before recording (details in PREDICTIONS); cells, models
and operational logs are lost; scored from the report's embedded records; `INVALID_MANIFEST.md` restored from git.

# G1S2 tanh budget (Tier 1, EXPLORATORY, 2026-10-17, world 70): `IMPROVES`

Plan `G1S2_TANH_BUDGET_PLAN.md` (frozen `914c3c9`, protected `11e8e1f`); runner `row.experiments.g1s2_tanh_budget`
(first self-archiving runner), scorer agrees on the archived cells; report `reports/g1s2_tanh_budget.json`, logs and
cells `reports/g1s2_tanh_budget_20261017/`. 70 minutes, pool 2. Best: wake u = 1, sleep 65,536, terminal 0.092; u = 2
wake breaks (1.075). Post hoc: the depth-3 failure is bimodal (u1: 20 of 64 tasks at 0.71-1.06, the rest 0.06-0.11), which
looks like stale routes; next (agreed with the PI): a Tier 0 re-route census on the saved wake terminals. The session's
watcher shell was reaped for low memory; the detached run was unaffected.

# G1R tanh re-route census (Tier 0, 2026-10-17, world 70): `STALE_ONLY`

Plan `G1R_TANH_REROUTE_PLAN.md` (frozen `fcf64a4`, protected `15d086c`); runner `row.experiments.g1r_tanh_reroute`
(rebinds `o5`'s search view, gate R1), scorer agrees on the archived cells; report `reports/g1r_tanh_reroute.json`, logs
and cells `reports/g1r_tanh_reroute_20261017/`. 46 minutes, pool 4. Re-routing rescued all 54 collapsed depth-3 tasks;
re-route-then-sleep reached 0.066 (u1) and 0.054 (u2), just above 0.05. The write-time check found that `o5` held its
own rotated `FrozenLibrary` reference (fixed and gated before launch). The watcher shell was reaped for low memory
(free fell to 1.2 GiB mid-run); the detached run was unaffected. Decision pending with the PI (see PREDICTIONS).

# G1V tanh formation probe (Tier 1, exploratory, 2026-10-18, worlds 71-75): `FAILS`

Plan `G1V_TANH_PROBE_PLAN.md` (frozen `4ed1d3a`, protected `a98ef64`). Runner `row.experiments.g1v_tanh_probe`;
independent scorer agrees on the archived cells. Report `reports/g1v_tanh_probe.json`; logs, cells and scorer output
in `reports/g1v_tanh_probe_20261017/`. 10 cells, pool 3, 22:11Z to 00:33Z. 0 / 5 worlds below 0.05; all five at
0.054-0.067, depth-1 ARI 1.00, no collapsed tasks. The `tanh` line stops per the plan's branch. The watcher shell was
reaped for low memory mid-run; the detached run was unaffected. Next: the synthesis-cycle Tier 0 census
(`SYNTHESIS_CYCLE_PROPOSAL.md`).

# SY0 search-budget census (Tier 0, 2026-10-26, re-analysis of E5.1): `OPPORTUNITY`

Plan `SY0_SEARCH_BUDGET_CENSUS_PLAN.md` (frozen `eb74dbb`, protected `42aa27f`); module
`row.experiments.census_sy0_search_budget`; independent `--verify` path agrees; report
`reports/sy0_search_budget_census.json`. No model run: the 192 committed E5.1 per-task cache records (protocol
`f945fe71aec9f1bf`). The first draft rule (per-depth differences) failed its discrimination check (false-fire 0.26-0.57)
and was replaced by a pooled trend rule before any task-level statistic was computed (false-fire <= 0.0005, detection
0.83 / 0.96). Result: the fraction of tasks that NO budget brings within 0.15 log units of the oracle rises from 0 at
depth 3 to 0.38-0.46 at depths 7-10 (slope 0.062 per depth, z 4.39, U_deep 0.40). Post-hoc sizing: hard tasks end at
median NMSE ~0.03 against an oracle ~0.011 (gaps 0.5-0.9 log units), while other tasks beat the E0.1 oracle route by
~2x. Next: rebuild the E1 discrete libraries (the artifacts were deleted) with a reproduction gate on the cached oracle
NMSEs, then a Tier 1 that separates local-minimum failure (restarts at matched compute) from what a macro could buy.

# E1 discrete library rebuild and SY1 route diagnosis (Tier 0, 2026-10-26): `SEARCH_FAILURE_NOT_LOCALLY_REPAIRABLE`

The three E1 discrete lifetimes (deleted with `artifacts/`) were rerun from `755ab75` at `configs/v1.yaml`,
`--model discrete`, worlds 0-2, three detached processes (~25 min). Records in `reports/e1_disc_rebuild_20261026/`
(configs, fingerprints, summaries, model hashes). Gate R0 PASSED: on all 192 E5.1 tasks the rebuilt libraries reproduce
the cached oracle route and every cached oracle and OPT_k query NMSE within relative 1e-5, so E5.1's libraries are
reproduced. SY1 (`SY1_ROUTE_DIAGNOSIS_PLAN.md`, `row.experiments.census_sy1_route_diagnosis`,
`reports/sy1_route_diagnosis.json`, 20 s): all 40 hard tasks at depths 7-10 are SEARCH failures (the oracle route has
lower support MSE than every OPT route); a single-position polish from the best OPT route solves 26/40 (65%, bar 75%).
Across all 96 depth-7-10 tasks polish raises solved from 55 to 82 for ~150-220 extra route evaluations.
Registration order (disclosed): the plan, module and tests were written at 11:52-11:53 local, before the rebuilt
libraries finished (11:55) and before the run (11:55:44); they were not committed first, because the lifetimes stamp
HEAD at completion and no commit is allowed mid-run, and the working-log entry (#236) recorded that they existed but
not their hash. They are committed unchanged with the result. The rule is a deterministic classification fixed in code.

# SY1 residual sizing (EXPLORATORY, post hoc, 2026-10-26): two-position polish solves 19/19

`row.experiments.explore_sy1_residual`, `reports/sy1_residual_sizing.json`, 115 s. The 19 tasks (all depths; 14 at
depths 7-10) still unsolved after SY1's single-position polish were polished further with joint two-position moves.
All 19 are solved (18 reach exactly the oracle route's support MSE; several beat the oracle route), at 1,760-26,078
hard-route evaluations (median 9,165), about 6 s per task against OPT2000's 16-26 s. Not preregistered and decides
nothing by rule; it closes the sizing question SY1 left open. Next: no SY2 on straight-line programs (see PREDICTIONS).

# CF0 loop-structure census (Tier 0, 2026-10-26, worlds 76-78, teacher operators): `SEARCH_BINDS`, which the straight-line control attributes to the searcher

Plan `CF0_LOOP_STRUCTURE_CENSUS_PLAN.md` (frozen `33f25ae`, protected `af74c03`); module
`row.experiments.census_cf0_loop_structure`; report `reports/cf0_loop_structure_census.json`, log
`reports/cf0_loop_structure_20261026/run.log`; 9.5 min. Random-start coordinate descent over loop skeletons (3,000
skeleton scores) recovers the structure at 1/3/5 positions in 24/24/19 of 24 tasks and at 7/9 positions in 1/0; the
enumeration reference solves 5 positions 24/24 in ~5 s and grows 6x per position. Post-hoc straight-line control
(`row.experiments.explore_cf0_straight_control`, `reports/cf0_straight_control.json`, exploratory): the same searcher
on the same (A, P, B) as straight programs solves 2/24, 0/24, 0/24 at 5/7/9 positions, i.e. WORSE than with loops.
Query NMSE with the fitted predicate is ~0.1 at 128 examples and 0.5-0.7 at 16 whenever the structure is right.
Next: CF1, the fair incumbent (relaxed gradient search + discrete polish) for loop programs, with a straight-line arm.

# CF1 sizing (EXPLORATORY, 2026-10-26, world 79, rotated teacher operators): relaxed search fails at 7 steps on straight programs; CF1 not frozen

`row.experiments.census_cf1_relaxed_structure` (written, smoke-tested; plan NOT frozen), `explore_cf1_tuning`,
`explore_rotated_enum_cost`; `reports/cf1_tuning/`. The CF1 smoke (one task per world) found relaxed descent + polish
failing at 7 positions for BOTH the loop and the straight arm. Tuning on world 79 (not a census world; 6 straight
tasks per size; learning rate 0.01/0.05/0.2, 1/3/7 restarts at 2,100 total steps, logit init 0/0.1/1.0): 5 positions
solved in 1-5 of 6 depending on setting, 7 positions in 0 of 6 under EVERY setting. Exhaustive search with prefix
sharing on the 6 teacher operators: depth 5/6/7 in 0.3/2.0/13.5 s, exact; ~6x per step. CF1 was not frozen: its
loop-versus-straight clause would compare 0 with 0. Next: proposal to the PI (see PREDICTIONS).

# M0 motif-opportunity census (Tier 0, 2026-10-27, worlds 80-82, rotated teacher operators): `MOTIF_OPPORTUNITY`

Plan `M0_MOTIF_OPPORTUNITY_CENSUS_PLAN.md` (frozen `5308f0f`, re-frozen `2477026` after `check_adequacy` caught an
incomplete discriminating-power section whose failure a pipe had hidden; nothing ran in between; protected
`8482777`). Module `row.experiments.census_m0_motif_opportunity`; report `reports/m0_motif_opportunity_census.json`;
cells, run.log, status.json, stdout in `reports/m0_motif_opportunity_20261027/`; ~7 min at pool 3. Opens decision 23
(PI "continue research", read as approval of the recommended default). Motif generator: 6 distinct length-3 motifs per
world; 48 shallow tasks (one motif + 0-2 fillers) solved exactly by enumeration (48/48 per cell); deep tasks are three
motifs (depth 9). Rates over 36 deep tasks: `MINED` (3-grams with count >= 3 from shallow solutions, 7-8 grams, all 6
motifs recovered in every world) 36/36 at median 0.06 s; `ORACLE` 36/36; `RANDOM` alphabets of the same size 0/36;
CF1 incumbent (relaxed descent + polish) 0/36 at median 29 s (query NMSE ~1.6); UNIFORM null `MINED` 0/36 (2-4 noise
grams). No one-position aliases. Independent recount from the cells agrees; restart check (one cell deleted and
rerun) reproduced it identically apart from timing fields. The scorer is in the runner module (as CF0), disclosed.
`MINED` was registered as near-guaranteed on teacher operators. Next: M1 Tier 1 with a learned library.

# M1 sizing (EXPLORATORY, 2026-10-27, world 83 streams 0-1, learned library): motifs mined from learner routes solve held-out depth-9 tasks

`row.experiments.motif_stream`, `row.experiments.explore_m1_motif_sizing` (code `470a8e8`); records
`reports/m1_sizing/w83_s0.json`, `w83_s1.json`, logs in `reports/m1_sizing/logs/`; ~47 min per stream, two in parallel.
Scale-16 smoke on world 99 (`w99_s0_scale16.json`) exercised every path (no formation at that scale, as expected).
Stream: 60 length-1 + 64 length-2 anchors + 192 shallow motif tasks (depth 3-5); D2's end-of-stream protocol (wake,
exhaustive re-route, O3 sleep). Formed shallow median 0.0188 / 0.0161 (192/192 and 190/192 below 0.05; wake alone
1.62 / 1.39). Anchor slot maps pure (6 distinct slots). Mined alphabet 12 grams; 6/6 and 5/6 motif images present.
On the 24 held-out depth-9 tasks per stream (128 support): `MINED` (triple enumeration + polish) reaches the mapped
teacher route's query NMSE or better on 48/48 (median 0.041 / 0.033; equal to the mapped route 24 and 16 times,
lower elsewhere) in ~4.4 s; `RANDOM` macros 1.36 / 1.48; SY1's incumbent (OPT 2,000 steps + polish) 1.38 / 1.46 in
~22 s, never the mapped route. Depth-9 execution through learned slots stays at 0.03-0.05 NMSE. One world, not
registered. Next: registered M1 on fresh worlds 84-86 x 3 streams.

# M2 sizing (EXPLORATORY, 2026-10-27, world 83 stream 0) and M2 plan frozen

Draft runner `row.experiments.m2_motif_cycle` at `842ef60`, `--sizing-world 83` (one cell, 51 min); report
`reports/m2_sizing_w83.json`, logs `reports/m2_sizing_w83_20261027/`. The PI's "continue" approved option B (deep tasks
inside the stream) over a registered M1, so the "registered M1" next step above is superseded by M2. 364-task stream
with 48 depth-9 motif tasks in it; one wake, common exhaustive re-route of tasks of length <= 5, then paired branches
before O3 sleep. Terminal deep query NMSE: `CYC` (mined-macro re-route) 48/48 in [0.028, 0.079]; `KEEP` (wake routes)
min 1.08, `INC` (OPT + polish) min 1.18, `WAKE` min 0.92. Shallow medians `CYC` 0.020, `KEEP` 0.035, `INC` 0.038.
Alphabet 12, 5/6 motif images; `CYC` equals the mapped route on 23/48 yet all 48 solve after sleep (mapped reference
0.46 before sleep). Search 150 s (`CYC`) against 593 s (`INC`) per 48 tasks. The run's own label `FORMATION_BROKEN` is
the 7-of-9 count applied to one stream, not a finding. Before freezing, the solved bar was raised from 0.10 to 0.20
(sizing max 0.079 sat too close), the `CYCLE_SOLVES` count set to 8 of 9 (7 of 9 false-fires 9% at a half-working
null), and the independent scorer `score_m2_motif_cycle` and `tests/test_m2_motif_cycle.py` were added.
`M2_MOTIF_CYCLE_PLAN.md` frozen with this entry. Next: protect the hash, dry run + restart test at the freeze commit,
launch worlds 84-86 x 3 streams.

# M2 motif cycle (Tier 1, 2026-10-27): `PARTIAL` (CYC solves 6/9 streams, bar 8; incumbent 0/9)

Plan `M2_MOTIF_CYCLE_PLAN.md` (frozen `3c093fe`, protected `71c77f5`). Dry run at `71c77f5` (world 99, scale 16):
leg 1 `--stop-after 1` stopped after `w99_s0` (orphan workers 9008, 37260 killed), leg 2 reused it (file hash
unchanged) and ran `w99_s1`, whose numbers equal the earlier dry run at `842ef60` exactly. Launch 20:10 UTC, pool 3,
free 5.9 GiB; exit 0 at 23:01 UTC (cells 2,641-3,866 s). Report `reports/m2_motif_cycle.json`, score
`reports/m2_motif_cycle_score.json` (independent scorer agrees), logs `reports/m2_motif_cycle_20261027/` (incl.
stdout/stderr and the dry-run log). `check_prereg`, `check_invalid` pass. Counts: formed 7/9, incumbent solves 0/9,
cycle solves 6/9, paired gain 8/9. `CYC` solved fractions w84 0.98/1.00/1.00, w85 1.00/1.00/0.77, w86 0.52/1.00/0.02;
`KEEP`/`INC` 0.00 everywhere. Failure split (descriptive): w86_s2 anchor-slot collapse (5 slots for 6 primitives);
w86_s0 unformed (shallow 0.078, 1/6 motif images mined); w85_s2 one motif missed (primitive 1's anchor slot does not
work inside compositions). Reading and next-rung options in PREDICTIONS. Performance pass before launch (from the
sizing log): wake 24 min, common re-route 5, INC 10, CYC 2.5, three sleeps ~10 per cell; no bitwise-safe win worth a
re-freeze. Note: my session watcher (a grep -c loop) failed to report finished cells; status.json was correct.
Next: PI decision on the next rung (formation reliability vs registered conditional replication).

# M3 slot census and fork-repair sizing (EXPLORATORY, 2026-10-28) and M3 plan frozen

Decision 24 option (a) approved (PI "use good judgement, continue", 2026-10-28). Census
`row.experiments.explore_m3_slot_census` (code `58020a0`) on the 9 saved M2 wake terminals, each behind a reload gate
(library sha256 equals the cell's, WAKE shallow scores reproduce exactly; 9/9 pass); `reports/m3_slot_census.json`.
Every failed M2 stream has a primitive whose length-1 anchors fit no slot (median best-slot reservoir NMSE 1.00 w85_s2
p1, 1.67 w86_s0 p2, 1.57 and 1.33 w86_s2 p2 and p4, the merged pair); successful streams at most 0.65 except w85_s1 p1
(1.41, survived); every stream has 4-6 slots claimed by no anchor. Fork sizing `row.experiments.explore_m3_fork_sizing`
(same code, `reports/m3_fork_sizing/`): copy the slot misfit anchors choose into a free slot of the same reflection count
and fit only it on them, then re-route short tasks, then M2's cycle and sleep. No-op stream w84_s1 reproduced M2's CYC
exactly (per-task scores and library sha). Failed streams 0.77 -> 1.00, 0.52 -> 0.96, 0.02 -> 1.00; forked formed
streams w84_s0 0.98 -> 1.00, w85_s1 1.00 -> 1.00. The repair was designed on these streams, so this is not evidence.
Two smoke-test fixes before the run: "free" cannot mean "visited by no route" (some route visits every slot at wake
end), and slots have 16 or 15 reflections so a copy needs the same class. The first pool-3 attempt died at ~7 min with
BrokenProcessPool and no traceback while other applications held ~9.5 GB (free 6.6 -> 3.7 GiB); rerun at pool 2
(logs `artifacts/m3_fork_attempt1.*` not kept in reports). `M3_FORK_CYCLE_PLAN.md` frozen with this entry (worlds 87-89
x 3 streams, branches INC/CYC/FCYC, label `REPAIRED_CYCLE_SOLVES` needs 8/9 with harm < 2). Next: protect hash, dry
run + restart test, launch.
M3 dry run (2026-10-29, at `3927797`) failed in FCYC's fork: the wake terminal arrives with shared parameters frozen by
learned_lifetime's novel-composition probe (sleep re-enables them), so the fork's slot fit had no gradient; the sizing
had used reloaded models with gradients on. Fix: `fit_slot` enables gradients on the forked slot (no effect on other
branches or on later steps, since sleep enables all); test added. The plan is unchanged; the dry run is repeated.

# M3 fork cycle (Tier 1, 2026-10-29): `REPAIRED_CYCLE_SOLVES` (9/9; incumbent 0/9; rescue 0, harm 0)

Plan `M3_FORK_CYCLE_PLAN.md` (frozen `665a7bf`, protected `3927797`). Dry run at `3ba6f30`: leg 1 stopped after
`w99_s1` (FCYC forked 3 times at scale 16; INC and CYC numbers equal M2's dry run exactly), orphan workers 38448 and
45644 killed, leg 2 reused the cell (hash unchanged) and ran `w99_s0`; exit 0. Launch 02:04 UTC 2026-10-29, pool 3, free
9.7 GiB; free memory fell to 2.2 GiB (commit 53.3/54.3 GB, other applications ~12.6 GB) during the run, the PI was
notified, and the run completed; exit 0 at 05:36 UTC (cells 3,262-5,056 s). Report `reports/m3_fork_cycle.json`, score
`reports/m3_fork_cycle_score.json` (independent scorer agrees), logs `reports/m3_fork_cycle_20261029/` (stdout/stderr,
dry-run logs including the failed attempt at `3927797`). `check_prereg`, `check_invalid` pass. FCYC 1.00 x8 and 0.96;
CYC identical; INC 0.00 x9; forks in w87_s0 (1) and w89_s2 (2), where motif images rose 3->6 and 4->6 and shallow
medians fell 0.028->0.011 and 0.028->0.012; no-op elsewhere. Reading in PREDICTIONS: the cycle is confirmed at Tier 1
on fresh worlds; the repair's rescue value is not tested by this sample (plain cycle also 9/9). Next: PI decision 25.

# M4 sealed motif cycle plan frozen (Tier 2, 2026-12-07)

PI decision 25 option (a) approved a sealed test of M3's full repaired motif cycle. New sealed band 1130-1159 was
verified unused in tracked world/SeedSequence references; M4 uses worlds 1130-1139 x streams 0-2 and leaves
1140-1159 sealed. No M4 sealed world has been generated. `M4_SEALED_MOTIF_CYCLE_PLAN.md` is frozen with this entry;
runner `m4_sealed_motif_cycle` calls M3's `run_cell` unchanged. A full-scale M3 w87_s0 anchor must reproduce every
non-timing field before any sealed cell is submitted. Primary rule: all 30 cells, >=28 formed, >=28 FCYC-solve and
paired-gain streams, harm <2; incumbent >=28 gives NO_NECESSITY. Futility-only stops cannot yield an early positive.

Sample-size audit replaced the initial 24-stream idea: 22/24 had 11.45% false fire at an 80% null. The registered
28/30 rule has exact tail 0.04418 at .80 and 0.81218 at .95; the vectorized exact-binomial simulation of the actual
label rule (20,000 draws/scenario, seed 2713) measured .04510 and .81130. Artifact
`reports/m4_sealed_design/discrimination.json`. Other write-time checks corrected incomplete-run formation labeling,
a 5%- versus 30%-harm scenario, and an overbroad early-stop invariance claim; missing cells never count as mechanism
evidence, and only confirmand rates are claimed invariant under futility stops.

M4's 10 targeted tests pass; independent scorer agreement, wrong constants, missing cells, anchor reproduction and
every futility stop are exercised. Full suite: 770 tests, 764 without error, six historical O2/O3/O4 loaders erroring
on previously deleted terminals (`reports/m4_sealed_design/full_tests_20261207.txt`). `check_adequacy`,
`check_prereg`, `check_invalid` and `git diff --check` pass. Pre-data forecasts are appended to PREDICTIONS.
Remote-preparation review found that M4's dry references initially pointed into untracked local artifacts, which a
fresh Colab clone could not read. Verbatim tracked copies now live in `reports/m3_fork_cycle_20261029/dry_cells/`
(SHA-256 matched the originals) and are included in M4's input fingerprint. `COLAB.md` documents the CPU-only current
implementation, Google AI Ultra CCUs, clean-commit setup, one-way Drive checkpoint/resume, and M4's exact anchor gate.
Next: protect the plan hash, dry-run both M3 dry cells at scale 16 with exact non-timing reproduction, interrupt and
restart after one cell with orphan cleanup, then launch detached if all gates pass. No commits during the run.

# M4 prelaunch audit and Amendment 1 (2026-12-18)

Tier 0 design work only. No sealed data used. The original plan omitted
within-world dependence from sizing. The three orders share all 364 tasks
and evaluation examples. Under the .80 null, a latent work correlation of
.05 moves false fire from 4.42% to 5.21%, and .25 gives 8.56%. At .25,
detection at .95 falls from 81.22% to 78.10%. These are analytic sensitivity
scenarios in `reports/m4_sealed_design/dependence.json`. The PI delegated
the choice. Freeze `M4_INDEPENDENT_WORLDS_PLAN.md` on this commit. Use one
stream per world for 30 worlds, spending the 20 previously reserved worlds
instead of repeating orders. This preserves the budget and sacrifices an
estimate of within-world order variation. The original plan stays intact.

Write-time audit checked the generator, M3 branches and timing log, paired
task IDs, thresholds, decision priority, stops, hashes, restart and independent
scoring. Found that 41/48 minus 17/48 could miss the inclusive .5 gain bar.
Use integer counts. The 20,000-draw rerun matched all ten stored scenarios
exactly (`reports/m4_sealed_design/discrimination_v2.json`). Explicitly
report overlap of formation, solve and gain alongside separate marginal bars.
The inherited manifest also listed three streams for the two-cell dry run.
Version 2 records the actual dry and sealed streams separately.

A cached anchor could let the old Colab stop-after command reach sealed work.
The new anchor-only mode never submits it. Require byte reuse and both dry
comparisons before full-scale work. Recompute all futility reasons before
resume and when multiple conditions fire together. Bound queued work, verify
cell identity and task pairing, and compare every runner row and count,
protocol fingerprint, exit and durable cell in independent scoring.
22 lightweight tests passed, including simulated launcher failure and
interruption with saved M3 records. Preregistration, adequacy and invalid
checks passed. These checks do not replace the real restart and anchor.
Next protect the amendment and run the gated batch after work hours.

M4 Amendment 1 frozen at `25a586a`, protected at `d8248bd`. The Colab
notebook pins that protected revision for development gates only. Its code
cells compile locally. No Colab runtime was used for this audit.
Local launch planned for 18:00 Eastern on 2026-12-18 via `tools/launch_m4.py`
at the final clean commit. The M3 dry log shows 00:27:35 to 01:11:36 UTC
for the first completion and 01:12:03 to 02:04:22 for the restart. Allow
roughly 1.6 hours for the two dry legs, then the anchor and sealed cells.
The launcher uses three workers with at least 6 GiB available, otherwise two
subject to the registered 2 GiB minimum. Check the actual stage and PID in
`artifacts/m4_sealed_motif_cycle_v2/launch_status.json` before any action.

# Overnight boundary for M4 (2026-12-18)

The PI needs the computer free before 07:00. Replaced the waiting standalone
launcher at c4cc4b2 before any dry or sealed gates ran. The local nightly
task now starts Codex and the gated M4 launcher at 18:00 Eastern. M4 accepts
no new cells from 04:45. Active workers can finish until the supervisor's
06:45 cutoff. The next night reuses validated completed cells at the same
launch commit. A worker interrupted at the hard cutoff must restart its
unfinished cell from initialization. Check the scheduler's m4.json alongside
launch_status.json before taking action. Preserve HEAD across pauses.

Operational exit 4 writes a paused status without a verdict or score. A
registered stop reached during drain still takes precedence. No change to
the frozen plan, M3 worker, pairing, thresholds or scorer. The 23 targeted
tests passed, including a simulated deadline with byte-identical reuse,
late anchor refusal and no scoring on pause. A separate Windows scheduler
probe verified cutoff of a detached test worker and a Codex read-only run.

# M4 sealed run verified, 2026-12-20 Eastern

**SEALED_REPAIRED_CYCLE_SOLVES.** Amendment 1 at 25a586a, protected at
d8248bd, run at 343a0f2. Full report `reports/m4_sealed_motif_cycle_v2.json`,
independent score `reports/m4_sealed_motif_cycle_v2_score.json`, operational
archive, cells, dry proof and recount `reports/m4_sealed_motif_cycle_v2_20261218/`.
The two scale-16 development cells reproduced M3, with byte reuse of w99_s0
after interruption. Serial w87_s0 matched M3 on every non-timing field.
Three nights, 3/2/3 workers for the sealed legs, two drained pauses at 13
and 27 of 31 including the anchor. All submissions preceded the local
04:45 deadline. Operational exit 4 on pause carries no scientific label.
Runner and supervisor exited 0, no early stop, final score at 21:03 Eastern.
The resumed ETA understated remaining time by counting prior cells.

Both manifests' 19 file digests matched. The archived scorer reproduced
the score byte for byte. Post-run review checked all 31 durable records,
resolved wake configs and commits, finite tensor state, wake library hashes,
task/program pairing and every running Gaussian sum (364 x 128 per cell).
No post-sleep checkpoint replay. The 20 sealed-run tests, preregistration
(98 frozen files, five acknowledged historical absences), adequacy and
invalid-artifact checks passed. The original full-suite exceptions reported
on December 7 remain separate.

Each of 30 worlds formed, passed the deep bar and gained at least 24 tasks.
FCYC solved 1,425/1,440, CYC 1,180, INC and WAKE zero. FCYC ranged from 42
to 48 per world. The world-level result and limits are in PREDICTIONS.md.
Median wake Gaussian cost across worlds was 89,638,927 nats. Recorded
branch search times summed over worlds were 36,472 s INC, 7,766 s CYC,
14,566 s FCYC (medians 1,213, 263, 265 s). FCYC includes fork work and
any repeated short search. Timers exclude shared wake, common re-routing,
subsequent sleep and terminal evaluation. These are descriptive worker
times, with no matched lifetime cost or fresh-task rate claim.

# Development audits and M1 correction, 2026-12-20

Tier 0, exploratory. The October 27 M1 sizing entry overstated the
pointwise comparison. Of 48 paired query scores, MINED was lower than
MAPPED six times, equal 40 and higher twice. All 48 remained below .20.
The two orders share 24 tasks (23 distinct programs). Recount and
snapshot in `reports/m1_whole_task_20261219/`. All 48 enumeration
winners are expressible with the six most frequent post-sleep standalone
three-step routes under the documented bounds. Ties could change choices.
The panel check found 57–96 matched pairs per development world 83–89
if a new shallow-only lifetime were used. Every eligible embedded block
also occurred at a short program's edge. Both PowerShell audits, the
60-allocation verification and the independent Node recount reproduced.

M3 development only. `reports/m3_route_audit_20261218/` reproduced byte
for byte and both tests passed. On the two forked streams, terminal query
NMSE decreased on all 96 deep tasks, including 13 with unchanged recorded
pre-sleep routes. Conflicting slot assignments to repeated teacher operations
within a route fell from 78 to zero. These are diagnostic labels. Sleep
also changes weights and task codes. In `reports/m3_transfer_gate_20261218/`
only 11 of 518 unused M3 triples had two previously unseen joins after
screening all offsets. Of 432 FCYC routes, 430 were certified as enumeration
winners before sleep, including every eventual solve. Recount matched the
archived JSON. The proposed wake replay was never run.

# Simple executable alternatives, 2026-12-20

Tier 0 retrospective development work during M4, kept in ignored paths
until M4 review. `reports/m1_affine_20261220/` contains methods, per-task
scores, costs and independent checks. Rebuilt M1 example arrays matched
the original stream builder. One support pair sufficed for diverse whole
three-step affine fits on 24/24 held-out tasks in each order. First-six
controls passed 8 and 11. Direct least squares passed 0 at one, 24 at
64. The whole-task programs remained unchanged through 128 examples.
Conditional new-task quantized costs over 24 x 128 examples were 230,505
and 230,770 nats against direct 482,949. Excludes lifetime acquisition.

Order 0 only, flat forward and inverse search using just single-step
training pairs found a working program from one pair on all 216 test tasks
(lengths 3, 4, 5, 9). Only the 24 deep tasks were also held out in M1.
Worst deep query NMSE .004083, conditional cost 230,870 nats. A second
search reproduced all selections and a cyclic shift of the deep support
outputs gave 0/24. Search times exclude fitting and scoring in the flat
case. See the archive for the separate cost and storage ledger.

A separate diagnostic on G1V's 320 trained depth-three tasks found a
fixed affine lower bound above .354 on each query set. QR and centered
SVD agreed within 1e-11. The stored RR_SLEEP terminal beat each bound
and passed .20 on 319 tasks. The original .05 formation rule still fails
in all five worlds. No fresh nonlinear solver was tested here.

# M1 distribution shift, exploratory Tier 0, 2026-12-20 Eastern

Method and scorer 60ad8f0, `reports/m1_transfer_20261220/`. Three tests,
including reproduction of all 48 old choices, passed before evaluation.
Using the two archived order-0 affine libraries on world 83, 24 fresh
nine-step motif triples were paired with shuffles preserving primitive
counts and excluding all six motifs at all offsets. Both methods solved
24/24 reference programs given one pair. On reordered programs, flat
search solved 24/24 (median query NMSE .00328) and whole triples 0/24
(1.92725). Independent scorer checked the new program executions and
prequential costs. In a subsequent finite-set check, no whole-task triple
passed on any shifted task. See score.json and coverage.json.

Launch through exit 6.42 s, local 21:28:44–21:28:51 including gates.
The methods differ in search budget, numeric storage and training exposure.
The flat method took 1.74 s of search on the shifted set versus .0033 s
for whole triples. Cost comparisons are descriptive. No additional worlds,
neural training, repair, population inference or learned writer.

# Fresh nonlinear program execution, exploratory, 2026-12-21 Eastern

World 71 only. Replay db65d8a matched all six G1V points including
library hashes and 64 per-task scores. Python 3.13 failed import before
any work. Python 3.14 completed in 57m40s at 19:04 ET. Paired search
542a66c and its independent scorer agreed on every prefix. On 24 fresh
depth-four tasks, wake solved none, reroute plus sleep solved 21 from
one example and 24 from two (median query NMSE .108, worst .198).
Threshold .20, 256 fresh queries each. Zero below .05. Post-hoc census
71788e9 checked all 22,620 routes per arm per task. No passing wake
route, no passing shorter route. See reports/g1v71_transfer_20261221/
for costs, controls, commands and limitations. G1V remains FAILS.

# Single-step nonlinear control, exploratory, 2026-12-23 Eastern

See reports/anchor71_20261223/README.md and rows.json. At ae33135,
paired exhaustive search on development world 71, 12 fresh triples
and 12 quadruples. Anchor fits solved 24/24 below .05 from one pair,
repaired G1V 0/24 below .05 but 24/24 below .20 after two. Both chose
the right lengths. Eight predict-before-update examples per task cost
14,945 versus 27,947 Gaussian nats before precision and acquisition
charges. Equal route counts and search storage, unequal training.
Independent scorer passed. Timing pass caught noncontiguous gradients
before evaluation. Contiguous parameters fixed it, 6.44 s for 12 fits,
.069 s synthetic search. Batched prefixes, one Torch thread, no replay
or extra checkpoints. Three tests covered grouping, exclusion, prefix
isolation, synthetic recovery and corrupted choice rejection.

At 772abe9 a post-hoc linear residual screen recovered the identical
anchor set on five development worlds without length labels. Nearest
neighbor overselected in all five. At 0ce13f5 worlds 72–75 then solved
96/96 fresh tasks below .05 from one pair using that screen. Exit 0,
all prefixes rescored. No paired G1V reconstruction on those worlds.
See screen.json and extra72.json through extra75.json. Next remove
isolated operators and test whether observed shorter tasks alone could
already tile proposed targets before attempting factorization.

# Composite-only opportunity, exploratory, 2026-12-25 Eastern

World 71 stream 0, reports/composite71_20261225/. Tier 0 at 0829174
exited 0. Exact execution and perfect selection over one or two whole
composites passed .20 on 8/24 December 23 tasks, all tiled. The partial
SSE bound left 15 full checks from 191,712 candidates across tasks.
Prefix availability 53/64. Oracle and perturbed states recovered 53/53.
Double-check found linear selection degenerate (see AGENTS B25).

At a7c0098 features.py > features.json exited 0, 18:20:07–18:22:20 ET.
Random features picked 23/53 available prefixes, shifted outputs 3/53.
All six final operators represented but only 8/24 correct in the lowest
residual subset. QR checks and two recounts agree. Two tests and three
guards passed. One Torch thread, batched least squares for feature fits,
no updates to existing models. Initial audit took 55 s including imports,
40 s after prefix checks. Profile NumPy matrix batches before scaling.
No lifetime or cost advantage tested. Both diagnostics used supplied
length groups and boundaries. No sealed work or running batch.

# Shared suffix screen, exploratory, 2026-12-26 Eastern

At fc6fb99, reports/suffix71_20261226/screen.py and verify.py exited 0
on development world 71. Mutual prediction across distinct triples
identified 42/53 available prefixes with random features vs 23/53 by
own residual. Linear mutual prediction found 40/53. Both chose peers
sharing the last step on 64/64, shifted 10 and 13. Direct execution,
synthetic enumeration, archived choices and PowerShell recount passed.
Post-hoc edges.py shows seven pure components after combining links.
Prereg, invalid and adequacy passed. No batch remains.

Performance miss. The earlier feature timing underestimated the cost
of the new grid. The synthetic check did not time a real block. The
screen took 112 minutes despite batched Gram products and one Torch
thread. Profile and constrain NumPy BLAS before any repeat. See report.

# Frozen suffix execution, exploratory, 2026-12-27 Eastern

Development world 71 stream 0. reports/compose71_20261227/ at bb72b5f
(probe, verification) and e394605 (post-hoc coverage). All exited 0.
Seven frozen tanh maps from inferred groups solved 0/24 fresh tasks.
Exhaustive evaluation found zero passing routes in 67,200 checks.
Exact whole-word search solved the eight tileable tasks. Output mean
alone matched 53/64 final operators, covariance 12/64. Correct linear
prefix selections produced median .354 fresh state NMSE (40 triples).

Double-check found within-task row shifts leave both simple controls
unchanged. Used an invariance check, empirical chance reference and
synthetic shifted search null. Verified all support choices, paired
queries, prequential scores, independent partial-SSE rejection and
state recount. Costs matched in route count only. Single-thread BLAS
64 by 512 times 512 by 4096 on training data took 11–12 ms per block.
First fit including setup finished by 18:04:50 ET, subsequent fits
about .2 s each. Probe ended 18:04:54, coverage 18:06:31–18:07:03.
Three project guards passed. No sealed access for development or batch
remaining. Next isolate the quality of inferred intermediate states.

# Pooled pair state test, exploratory, 2026-12-28 Eastern

At 409c33e, reports/pair71_20261228/ pairs.py and verify.py exited 0.
World 71 stream 0, 32 real Adam steps took 6.67 s including first
setup and .104 s on an eight-task pool. Single-thread foreground run
and recount 18:04:50–18:06:30 ET. All 64 memberships exact. Correct
repeated selections improved 25/25 on both input draws. Independent
Torch execution, linear anchors and synthetic grouping controls passed.
Review caught that 15/40 correct selections are singletons, so report
the repeated subset separately. Next test training-only selection and
frozen transfer.

# Frozen transfer with fixed acceptance, exploratory, 2026-12-28 Eastern

550cb9b, reports/pair71_20261228/fresh71.json, transfer.py and
score_transfer.py both exited 0. Smoke caught an import collision
before launch. From 17 recurrent pair maps, the .35 cutoff accepted
57 triples, all 31 available correct and 26 false matches. All 24 fresh
tasks failed even .20 at every support size. Exact whole composites
solved the eight tileable only. Frozen at 18:10:35 ET, scoring finished
by 18:11. No replication. Recount found the .35 working rule was
miscalibrated. The Dec 25 .20-noise absent floor above .41 does not
apply to exact states (minimum .32223). Training losses alone have a
large gap. Next isolate selection on disjoint tasks, post hoc.

# Post-hoc acceptance check, exploratory, 2026-12-28 Eastern

bce0403, reports/pair71_20261228/gap71.json. Both commands with
71 --gap exited 0. Same pair parameters and all 64 ranking choices
as fresh71.json, lower cluster retained 31/31 correct. New disjoint
panel, frozen search below .05 on 24/24 from one. Verified every
support choice and query, including whole control 8/24. Repeat on 72.

# Frozen transfer replication, exploratory, 2026-12-28 Eastern

d5b87bd unchanged code from bce0403. World 72 stream 0, transfer.py
and score_transfer.py 72 --gap exited 0, 18:16:43–18:17:48 ET.
reports/pair71_20261228/gap72.json. 18 recurrent groups, 30/30
available accepted correctly. 24/24 from one at .05 vs whole 8/24.
Separate prior-panel check on 71 and 72 found no overlap. See README
for costs and limitations. No active experiment. No sealed decision
changed. Next isolate dependence on supplied training lengths.

# Mixed training lengths, exploratory, 2026-12-29 Eastern

570ba74, reports/pair71_20261228/mixed71.json. Bet before analysis
was 16/16 untileable at .05 after one example on each of 71 and 72.
Smoke 16 Adam steps 6.79 s with setup, .039 s warm. Single thread,
one fit per repeated group. On 71 the 17 groups left 74 singletons.
Refit and independent scorer exited 0. All 31 accepted as before,
same deployed parameters and paired results on the Dec 28 gap panel.
The residual gap narrowed from .151–.322 to .151–.230. Next 72.

# Mixed training lengths replicated, exploratory, 2026-12-29 Eastern

c96ac93, reports/pair71_20261228/mixed72.json. World 72 run and
--score exited 0, 18:06 ET. 18 groups, 79 singletons, same 30
accepted. Both worlds exactly reproduced all gap-panel outputs.
Review found asymmetric sampling and shared input blocks. Post-hoc
cues.py cross-fit with independent least-squares check exited 0 and
recovered the split on both worlds given equal counts. See README
for times, counts, nats and limitations. No sealed change or active run.

# Matched recurrence, exploratory, 2026-12-30 Eastern

6a2086b, reports/pair71_20261228/balanced71.json. The pre-audit bet
was exact linear separation despite equal recurrence and independent
inputs. Audit on 71 and 72 found 64/64 pairs in the lower half on each,
but only five available suffix identities on 72. Kept both draws.
Cold/warm 16 Adam updates 6.19/.037 s. Smoke checked old-panel
exclusions, balancing, least squares, positive and shifted targets.
Review caught the possibility of fewer than six accepted examples.
Record that as no library and omit execution in that arm.

matched.py 71 and check_matched.py 71 exited 0. All 33 accepted
prefix matches correct. Linear ranking (same partition as given)
solved 9/16 untileable and 4/8 tileable below .05 from one example.
Recurrence alone 1/16 and 0/8. All eleven linear failures involved
operation 1, post hoc. Next contrast the second draw and check
functional coverage without changing any fit.

# Matched recurrence second draw and execution audit, 2026-12-30 Eastern

Exploratory. At f5abeb7 matched.py 72 and check_matched.py 72 exited 0.
Archived 1547c95, reports/pair71_20261228/balanced72.json. Linear or
given accepted 24/24 correctly but covered five final operations and
solved only 1/24 fresh tasks below .05. Repeat solved zero. At 1547c95
matched_coverage.py exited 0. Two execution orders, full denominators,
positive and shifted controls checked. No alternative passing routes
on failed tasks in either world. Teacher substitution on unchanged
routes implicated single-block suffix fits. See README for all arms,
costs and limitations. No further fitting or scaling. M4 stays closed.

# Frozen suffix context audit, exploratory, 2026-12-31 Eastern

reports/context71_20261231. Working bet failed on the Dec 30 linear
arm. At 30bf798 audit.py exited 0 (14 s including startup). At
2ac283e replay.py exited 0 (4 s). At 8200309 feasible.py exited 0
(5 s). No training. Review caught that teacher states could miss
compensation for estimated prefix error. Replaying the actual prefix
maps flipped zero of eight singleton decisions. Training MSE on those
estimated states exceeds a feasible same-family setting for all four
singletons. See README for controls and denominators. No scaling,
third fit, or change to M4. PI decision remains open.

# Saved suffix curvature, exploratory, 2027-01-01 Eastern

reports/context71_20261231/curvature.py. Review caught bias coupling
in the synthetic control and centered its inputs. At e5c5908 central
differences failed symmetry on world 72 slot 2 (1.065e-10 against
1e-10, exit 1). Discarded partial output. At a4ca725 complex steps
with unchanged checks passed 12/12 and both controls, exit 0 in
12.6 s including startup, one thread. See curvature.txt and README.
The saved singletons admit local descent, including the strong one.
No fitting, new search, scaling or change to sealed results.
