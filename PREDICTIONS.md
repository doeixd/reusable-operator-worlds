# Standing predictions ledger

Quantitative predictions for experiments not yet run, committed before
the data exists. Each entry carries a confidence and its freeze commit;
entries are never edited after the experiment runs — outcomes are
appended. The point is to make the repository a falsifiable position
about what will happen, not only a record of what did. (The V1 and V2
sealed-block intervals in CONFIRMATION_PLAN.md and
V2_CONFIRMATION_PLAN.md are the founding entries of this practice; new
predictions accumulate here.)

## P-2026-08-18-A: variational coding wins the two-part cell

A shared-residual learner whose task state is trained as a noisy code
(learned per-parameter precision, KL to a shared prior; variational MDL)
will beat BOTH fixed architectures in canonical mixed worlds under the
literal two-part code at lambda = ln 2 — the cell where every existing
model loses — while retaining at least half of the raw prequential
envelope gain. Confidence: 0.55. Rationale: the failure diagnosis
(gradient descent never sees bits) is well-evidenced; the fix is
principled; the risk is optimization difficulty of learned precisions at
this scale.

## P-2026-08-18-B: the GELU crossing localizes inside (0.9, 1.0)

On a finer configured-rho grid (0.925, 0.95, 0.975), the GELU-continuous
learner's crossing against Dense-C lands strictly inside (0.9, 1.0) on
at least 2 of development worlds 0-2, with the mismatch penalty in
2,000-4,500 nats at every grid point. Confidence: 0.7. Rationale: the
additive-penalty reading of the H6 data.

## P-2026-08-18-C: the crossover is stationary at 256 tasks

A genuine 256-task lifetime at configured rho 0.75 and 0.9 (worlds 0-2)
preserves the sign pattern (Dense 3/3 at 0.75, Continuous 3/3 at 0.9)
with per-task effect magnitudes within a factor of two of the 64-task
per-task effects. Confidence: 0.75. Rationale: step 007's stationarity
across 32-128.

## P-2026-08-18-D: task-grouped families make residuals cluster

In a redesigned promotion testbed where family components are assigned
per TASK GROUP (half the tasks draw family A's perturbation direction,
half family B's — cross-cutting structure a task-invariant basis cannot
absorb), shared-residual task-step residuals will cluster by task group
(within-group functional similarity exceeding cross-group by at least a
factor of 3) in a majority of worlds. Confidence: 0.6. Rationale: the
Benchmark E negative traced to absorbable (task-invariant) family
structure, not to the residuals' inability to carry structure.

## P-2026-08-19-E: the promoter refuses accidental similarity

In a control world with the same marginal statistics, task count, and
rank distribution as the promotion testbed, but where residual
similarity is constructed to be non-predictive of the held-out future
task block, a promotion criterion that includes prospective value
(V_future estimated from held-out or streamed future prefix) will
refuse promotion in a majority of worlds, while the same criterion
fires in a majority of true task-group-family worlds. A
retrospective-only criterion (V_retro alone) will be fooled: it fires
in the accidental control at a rate within a factor of two of its rate
in the true worlds. Confidence: 0.6 for the joint pattern. Rationale:
the accidental control is designed so retrospective compression exists
by construction; only the prospective term can distinguish the cases.

## P-2026-08-19-F: internal promotion economics reproduces the crossover

If V3's promotion value V-hat(A) is frozen operationally before any
promotion run, then across worlds spanning measured recurrence 0.0-1.0,
the recurrence at which mean V-hat(A) crosses zero will fall within
[0.35, 0.60] measured recurrence — bracketing the externally measured
V1/V2 sharing crossover (~0.48) — and V-hat will be monotone
increasing in measured recurrence across the grid. Confidence: 0.5.
Rationale: if the learner's decision variable is a consistent estimate
of the sharing economics, it must inherit the law; but V-hat estimation
noise at 64-task lifetimes may be large, and the promotion value and
the paired-architecture crossover are related, not identical,
quantities.

## P-2026-08-19-G: promotion tracks the remaining horizon

In paired worlds identical through task 32 — one ending after 8 more
tasks, one with 128 remaining, the remaining horizon exposed to the
learner — a promotion criterion whose V_future term uses the horizon
will promote in the long-horizon condition at a rate at least twice
its rate in the short-horizon condition, holding all observed history
fixed. Confidence: 0.65 conditional on H11 passing (this experiment
runs only after V3.1's verdict). Rationale: N_future * s > C is the
investment logic promotion is built on; exposing the horizon removes
the estimation confound, so failure would indicate the criterion does
not actually use prospective value.

## P-2026-08-19-H: an abstraction-promotion amortization threshold in N

Across lifetime lengths N in {16, 32, 64, 128, 256} on the promotion
testbed, the rate of correct promotion (candidate matching a true
family component functionally) increases monotonically with N, and the
ratio D(A)-plus-overheads to realized reuse savings decreases
monotonically, yielding an interpolable threshold N* below which
promotion does not pay under the two-part code and above which it
does. Confidence: 0.6 for the joint monotone pattern; no interval on
N* itself is claimed before development data. Rationale: V1/V2
amortization economics (N * savings > cost) applied one level up; 64
tasks may sit near the threshold, which is precisely why the sweep is
informative. Conditional on the H11 development verdict; runs on
development worlds first.

## P-2026-08-19-I: gated innovation beats Gaussian innovation

Registered BEFORE any gated learner exists, and before any PROMOTE run,
so the transition away from the Gaussian wake code is not fitted to its
outcome. Giving the task code an exact null state — delta = g * R with
a gate over whole RANK COMPONENTS, so rank(R_tau) in {0, 1, 2} and
rank 0 is exactly "reuse the shared computation" — improves the
rate-distortion frontier over the Gaussian variational code on canonical
mixed development worlds: at matched held-out NMSE (within 1e-4), the
gated learner's retained two-part bits are lower in a majority of worlds
0-2. Confidence: 0.6. Secondary and more interesting, registered at
confidence 0.7: the gate becomes an explicit reuse decision that tracks
recurrence — the probability that a task-step carries rank 0 INCREASES
with that step's measured primitive recurrence (Spearman positive in a
majority of worlds). Rationale: the Gaussian code's identity state is
not free (measured: 22.0 KL bits for a task needing nothing), so its
gradient prices precision rather than presence; a null-state code makes
"does this task need an innovation at all" a decision the learner takes
rather than one a post-hoc pruner takes for it. Risk: relaxed-Bernoulli
gates were the mechanism that failed in V1/V2 MDL gating, albeit on
shared library components rather than task innovations.

## P-2026-08-19-J: acquisition-then-freeze versus mutable task state

Two protocols for what replay may change, run as a registered ablation
rather than adopted silently. Option A (current): replay updates task
codes and charges their KL, keeping the KL-to-likelihood pressure ratio
at 1.000 for every task. Option B: a task's code is optimized during its
own 128 examples and then FROZEN, with replay updating only shared
structure. Prediction: Option B reduces total retained task bits by at
least 10% at matched held-out NMSE (frozen codes stop accreting
information under replay pressure) but loses lifetime prequential loss
by less than 1,500 nats per world, in a majority of worlds 0-2.
Confidence: 0.45. Rationale: freezing is the only way "charge the code
once at acquisition" is coherent, and it has an attractive reading as
fast acquisition, medium-term frozen episode, slow consolidation — but
it removes the learner's ability to correct an early task's code once
the shared substrate improves, which is exactly what replay is for.

---
Outcome log (append-only):

- **V3 SEALED BLOCK (seeds 300-329): ALL FIVE REGISTERED OUTCOMES PASS**
  (2026-08-19; plan frozen at bcc8319 BEFORE these seeds were generated;
  reports/v3_sealed.json, reports/v3_sealed_future.json,
  artifacts/v3_sealed/). 90 lifetimes, zero failures.
    O1 two-part gain   PASS  +55,292 nats, positive 30/30 (dev +55,697)
    O2 loss gain       PASS  +1,174 nats,  positive 30/30 (dev +1,350)
    O3 migration       PASS  three-sign 30/30, D_total -63.3% (dev -63.6%)
    O4 prospective     PASS  32-shot +0.00311, positive 30/30 (dev +0.00310)
    O5 refusal         PASS  reuse ratio 1.80x (floor 1.4; dev 2.48x)
  The parameters replicate, not merely the signs: the two-part gain
  reproduces to within 0.7% and the total-bits reduction to within 0.3
  points, on thirty worlds nobody had inspected, against intervals frozen
  in advance. H11 is confirmed in all three mandatory parts — an
  abstraction is born (M2) and it makes future related tasks cheaper to
  learn (M3).
  * SCOPE, stated so the result is not over-read: this holds in a
    deliberately constructed world (saturated 6-slot library, a genuinely
    new hidden primitive introduced at task 16 at a fixed program
    position, two hidden task-group families). Four earlier testbeds
    failed, each because a weaker notion of shared structure certified a
    world where promotion degenerated into routing, quantization, or
    deletion. The claim is that promotion works WHEN recurring structure
    is load-bearing, compressible, and family-specific — the three
    properties the frozen validity gate measures — not that those
    conditions arise on their own.
  * The refusal requirement in its ORIGINAL absolute form (no promotion
    at all in structureless controls) remains FALSIFIED; only the graded
    contrast registered in the plan passed. The promoter builds a smaller
    library on structureless worlds rather than declining to build one.

- **P-2026-08-18-D: FALSIFIED as written, and the reason redirects V3**
  (2026-08-19; reports/v3_group_clustering.json,
  artifacts/v3_taskgroup/). The prediction was that in a task-group
  testbed the shared-residual learner's TASK-STEP RESIDUALS would
  cluster by hidden family, within-group functional similarity
  exceeding cross-group by at least a factor of 3, in a majority of
  worlds. Measured on trained learners over eta in {0, 0.5, 0.7, 0.9},
  worlds 0-2, with similarities centered to remove the task-invariant
  component a shared basis can absorb: residual separation is +0.0007
  (structureless control), +0.0055, +0.0127, +0.0173 — monotone in eta
  and positive 3/3 for every eta > 0, but two orders of magnitude short
  of the registered factor of 3. An operational check confirms the
  structure is not usable: two-means partition recovery reaches 0.672 at
  eta = 0.9 against 0.641 IN THE STRUCTURELESS CONTROL, so the recovery
  figure is selection bias, not signal.
  * WHERE THE STRUCTURE WENT. The same instrument applied to the ROUTE
    codes gives separation -0.0152 / +0.0043 / +0.2006 at eta 0 / 0.5 /
    0.9 — twelve times the residual figure at eta 0.9. Per-group mean
    route distributions at eta 0.9 (world 0) differ by total variation
    0.226 against 0.026 in the control, with group 0 placing 0.032 on
    slot 2 and 0.154 on slot 3 while group 1 places 0.190 and 0.048.
    The learner has absorbed the two hidden family components INTO ITS
    SHARED BASIS as dedicated slots and references them through routes.
    The basis has 8 slots for 6 teacher primitives, so it had exactly
    two spare, and it used them.
  * WHY THIS MATTERS MORE THAN THE FALSIFICATION. Gradient descent
    performed, during ordinary wake learning, the operation V3's core
    experiment was built to test: recurring cross-task structure became
    a shared object referenced by a cheap code. It did so for exactly
    the description-length reason V3 predicts a promoter would — a route
    reference costs 192 bits per task against 17,712 for a residual —
    and it needed no sleep phase to do it. The prediction assumed the
    innovation channel; the learner chose the reference channel, which
    is the cheaper one.
    [CORRECTION, appended same day, before any successor run: the
    description-length clause above overstates what was shown. The eight
    slots were PREALLOCATED and already paid for, so the optimizer was
    never charged 192 bits against 17,712; it simply found the shared
    basis plus task-conditioned routes an easier fit. The supported
    claim is that unused shared capacity gets used for recurrent
    structure, not that MDL drove the choice. Whether a learner CREATES
    shared capacity when creation carries a cost is untouched by this
    result and is exactly what V3 still has to test. The finding is
    nonetheless causal, not merely correlational: substituting the wrong
    family's mean route costs +0.00344 more NMSE than the right
    family's (3/3 worlds), and single-slot ablation damages the families
    differentially in the direction their route mass predicts.] Consequence: H11's premise ("task-specific
    adaptations CONTAIN recurrent functional structure") does not hold
    in this testbed, so the testbed cannot support the V3.1 core
    experiment as specified. The V3 question sharpens to: when is
    recurring structure NOT absorbable by the shared basis, and is that
    the regime where an explicit promotion operator earns its place? The
    natural candidate, being tested now, is capacity — more latent
    families than the basis has spare slots, which makes promotion a
    capacity-ALLOCATION decision rather than a discovery problem.

- **P-2026-08-18-A: FALSIFIED** (2026-08-19; confidence had been 0.55;
  reports/v3_variational.json, artifacts/v3_variational/). Scored at the
  stage-one-selected `description_beta` = 0.3 (grid 0.1/0.3/1.0 plus an
  exploratory 3.0, selected on mean lifetime loss per the V2 protocol) on
  canonical mixed development worlds 0-2. The prediction had two clauses
  and they split:
  * TWO-PART WIN over both fixed architectures: FAILS 0/3. Continuous
    wins the cell by 52-55k nats (world 0: J = -131,324 against the
    variational learner's best -76,120), because it retains 29,248 bits
    against the variational learner's 117,534-118,278 inside the
    behavioral margin.
  * ENVELOPE RETENTION ("at least half of the raw prequential envelope
    gain"): PASSES, 0.80 / 0.87 / 0.83, mean 0.83.
  The conjunction fails, so the prediction is falsified. Mechanism,
  measured rather than inferred: (1) the bits are STRUCTURAL, not
  precision — an independent post-hoc audit of the untouched H9 baseline
  needs 89% of dense bits at the same margin in 3/3 worlds, and
  variational coding recovers 11%, the same order, so it bought no
  structural compression; (2) a Gaussian code mischarges the identity
  state, paying 22 bits to say "this task needs nothing"; (3) the
  per-tensor-type prior collapses winner-take-all and took the ROUTE
  mechanism — the cheap shared-reference channel — to uniform mixtures in
  2/3 worlds at beta = 1 and 3/3 at beta = 3. The beta sweep is monotone
  and never crosses: more beta buys fewer bits, less route structure, and
  worse loss together. Reading: continuous information penalties alone
  cannot create structural compression, because shrinking a KL does not
  produce a shared object plus a reference to it. Only PROMOTE changes
  the representation class, which makes H11 a sharper hypothesis rather
  than a weaker one.
  * NARROWING (appended 2026-08-19, same day, before any successor run):
    the reading above was first written as "continuous information
    penalties alone cannot create structural compression", which is
    wider than the experiment supports. The supported claim is that a
    continuous penalty over a FIXED representational topology does not
    by itself create shared-object-plus-reference structure, and that
    this Gaussian implementation did not induce useful structural
    sparsity indirectly. A continuous penalty over a different
    parameterization might; that was not tested. The durable distinction
    is that changing the cost of values is not the same operation as
    changing the vocabulary of representations.

# V4.1 H14 — RETRACTED (recorded 2026-08-19)

The first V4.1 result reported that lifecycle compaction beats V3 by
+2,928 nats in structured worlds against +1,098 in controls, and the
exact behavioral-cover oracle then reported that a library of 4-6
abstractions compacts to a cover of size 1 in 3/3 worlds for 3,371-5,578
nats. Both are ARTIFACTS of the substitution tolerance and are retracted
here rather than edited out above.

The defect. Substitutability was tested as

    ||f_j(x) - f_cur(x)||^2 / Var[f_cur(x)]  <=  epsilon = 0.02

normalizing the deviation against TOTAL OUTPUT VARIANCE. On this testbed
an abstraction contributes about 0.2% of that variance, so the
denominator is roughly a thousand times larger than the quantity being
judged. Every abstraction therefore substituted for every other, which
is why the oracle's causal control came back degenerate: functional,
usage, and random retirement all stranded 0 dependents at identical
cost. The control was working correctly and was reporting that the
relation it had been handed carried no information.

The diagnostic that exposed it. Removing an abstraction ENTIRELY scored
a smaller deviation (0.0016-0.0024) than replacing it with a different
one (0.0022-0.0039). A tolerance under which deleting the whole library
is admissible cannot certify anything about which members are redundant.

The corrected measurement. Normalizing instead against what the
abstraction itself contributes, ||f_cur - f_no-abs||^2, substitution
costs 0.86, 1.25, and 1.60 of the contribution in worlds 0-2 — as much
as or more than deletion — and 99-100% of ordered pairs exceed a 10%
relative tolerance. Priced in the objective's own currency, compacting
to a single abstraction costs 4,474 / 7,883 / 5,769 held-out Gaussian
nats to save 3,294 / 5,490 / 4,392 bits: net -1,180, -2,393, and -1,377,
mean -1,650 nats.

Reading. On the frozen V4 testbed, V3's 4-6 abstractions are NOT
redundant estimates of one or two concepts. The representation-
fragmentation hypothesis that motivated V4.1-as-compaction is not
supported here, and compaction is net negative in all three development
worlds. The abstractions are individually weak (0.2% of output variance)
but mutually distinct, which is a different problem from fragmentation
and points at V4.2 consolidation — a REFITTED synthetic merge that could
capture several distinct contributions at once — rather than at
retiring redundant copies, which there are none of.

Durable methodological rule. A functional tolerance must be normalized
against the quantity whose loss it is licensing, not against total
output scale. Any epsilon under which the null edit (delete everything)
passes is measuring nothing, and a degenerate causal control is the
symptom to look for.

# V4.2 economic factorization — FAILS its independent-compression null (2026-08-19)

The V4.2 gate as first scored PASSED 3/3: a shared centre plus a rank-1
or rank-2 functional family beat both the behavioral ceiling cost and
the rank-0 collapse null by 1,192-1,637 net nats on worlds 0-2, with
both currencies priced (bits saved minus held-out Gaussian nats paid).

It does not survive the matched-bit independent-compression control.
Give each abstraction the SAME total bit budget the factorization costs,
spent privately as coarser symmetric per-tensor quantization, and
private storage wins in 9/10 development worlds. Net nats, shared versus
matched-bit: 459/1,055, 1,192/3,153, 1,637/2,043, 1,450/2,028,
1,584/2,129, -34/-34 (tie), 2,643/3,861, 1,610/2,974, 676/3,090,
1,709/3,040. The single non-loss is a tie at a negative value.

Reading. The apparent factorization gain was NOT cross-abstraction
reuse. V3's abstractions are individually overparameterized -- each one
survives coarse quantization nearly intact -- and a shared family
captures less than private precision reduction does for the same bits.
The rank-2 excess over the isotropic null (+15.7, +26.2, +27.3 points)
is real geometry, but real low-dimensional geometry is not the same
thing as an economically preferable representation.

The prospective test is correspondingly weak. Leave-one-abstraction-out
(fit centre and rank-2 basis on m-1 abstractions, infer ONLY the held-out
one's two arguments, evaluate on disjoint audit probes) beats the
centre-only baseline in 9/10 worlds, but recovers a mean of only about
7.5% of the centre-only deficit (range -2.9% to +16.4%). A real operator
family should let a new member be acquired from a couple of scalars;
this one does not.

Durable rule. A structural sharing claim needs a MATCHED-BUDGET private
baseline, not only a no-sharing baseline. "Shared beats unshared at full
precision" and "shared beats unshared at equal bits" are different
claims, and only the second supports reuse.

# V4R census, RETAIN cell — BLOCKED by V3's promotion false-positive rate (2026-08-19)

Three dormancy designs have now failed to instantiate retention value,
and the third identifies the structural cause rather than adding another
null.

  1. Gap (32, 64): the returning arm resumes at the final task, so both
     arms are byte-identical for the whole lifetime and score alike.
  2. Gap (32, 62), two returners, below `minimum_cluster = 3`: the OTHER
     task group keeps promoting through the return window, so post-gap
     births occur in both arms and the dormant family's option is not
     isolated.
  3. Single family (`--task-groups 1`), gap (32, 48), registered in
     V4R §2.1 as the fix for (2): STILL fails. Abstractions are born at
     or after sleep 48 in the PERMANENT arm — worlds 0 and 2 — where the
     family never returns and every post-gap task is background noise.

Diagnosis. The confound is not the world. It is a known property of the
V3 learner, already recorded: PROMOTE fires in structureless controls,
creating 2.9-3.0 abstractions where there is no family at all. A
retention experiment asks whether the learner needed to KEEP an
abstraction; that question is unanswerable while the learner
manufactures replacement abstractions from noise at a comparable rate,
because deletion is never actually costly.

Consequence for V4R. The census's RETAIN cell cannot be measured on this
learner in the online setting. Two admissible routes, neither yet taken:
freeze the library after the gap so the retain-versus-delete comparison
is not contaminated by fresh promotion, which keeps the census offline
and oracle-only as V4R §1 requires; or reduce PROMOTE's false-positive
rate first, which is a change to the frozen V3 substrate and therefore a
separate rung with its own gate.

Durable rule. A refusal control is only as clean as the baseline rate of
the behavior it asks the learner to refuse. Before building a world in
which an operator must NOT fire, measure how often the mechanism fires
with no cause present; if that rate is comparable to the effect, no
world design can rescue the control.

# V4R RETAIN cell — GATE PASSES under a frozen-library oracle (2026-08-19)

Taking the first of the two admissible routes recorded above: freeze the
library after the gap so retain-versus-delete is not contaminated by
fresh promotion. This keeps the census offline and oracle-only as
V4R §1 requires, and it is the first clean refusal control in the V4/V4R
arc.

Question: for tasks arriving AFTER the return, is referencing a pre-gap
abstraction better than referencing none?

| arm | world | post-gap tasks | value of best pre-gap abstraction |
| --- | --- | --- | --- |
| returns | 1 | 9 | +2,828 nats |
| returns | 2 | 13 | +2,433 nats |
| permanent | 2 | 4 | -90 nats |

The separation is exactly the registered direction and is large. Where
the regime RETURNS, the dormant abstraction is worth 2,433-2,828 nats to
tasks that arrive after it; where the regime is PERMANENTLY gone, it is
worth nothing (-90). Against a carry cost of one residual, about 1,098
nats, `V_retain = P(return) * C_reacquire - C_carry` is comfortably
positive in the returning arm and negative in the permanent arm.

So the retention OPPORTUNITY exists. What blocked it was never the
world's economics; it was that online PROMOTE manufactures replacement
abstractions from noise, so deletion was never costly. Freezing the
library removes that confound without modifying the frozen V3 substrate.

LIMITS, and they are real. Only three of six cells are scoreable: the
other three have no abstraction born before task 32 at all, because
`family_onset = 16` leaves just sixteen tasks in which to promote. The
permanent arm contributes a single usable cell. This is a
three-observation sign separation, not an interval estimate. Before this
becomes a rung it needs an earlier family onset so pre-gap abstractions
form reliably, the full ten development worlds, and a gap sweep
establishing the crossover `g*` that V4R §2.1 registers as the
prerequisite for implementing any online retention policy.

# PROMOTE false positives are separable by the carry cost (2026-08-19)

The confound blocking every online lifecycle experiment is that PROMOTE
fires on noise. Measured directly: per-abstraction VALUE, defined as the
held-out Gaussian loss its dependents would pay if it were removed,
in structured worlds versus structureless controls where every promotion
is by construction a false positive.

| condition | n | mean | median | fraction below one residual (1,098 nats) |
| --- | --- | --- | --- | --- |
| structured (eta=0.9) | 15 | 1,245 | 1,281 | 33% |
| control (eta=0) | 10 | 651 | 432 | 90% |

Per-world values, sorted:

    structured 0:  1437 1281 1194  -60
    structured 1:  2757 2241 2156 1572 1266  163
    structured 2:  1566 1335  987  859  -82
    control    0:   923  653  326  123
    control    1:   385  354  325
    control    2:  2302  643  479

Reading. A threshold at ONE RESIDUAL'S CARRY COST -- 8 bits x the
residual width, about 1,098 nats, the price of keeping the abstraction
to the end of the lifetime -- retains 67% of structured abstractions and
rejects 90% of control abstractions. That threshold is not tuned: it is
the abstraction's own storage cost, so the rule is simply "an
abstraction must be worth at least what it costs to keep", which is the
MDL criterion the project already uses everywhere else.

Why PROMOTE misses this. Its acceptance criterion is behavioral
deviation within epsilon plus a V_future generalization check. Neither
compares the abstraction's value against its storage price. An
abstraction can fit its members well, generalize to held-out members,
and still not be worth its bits.

CAVEAT, and it is the difference between a diagnostic and an operator.
This is measured post hoc on final models with full dependent sets. An
online rule must estimate value at promotion time, when few dependents
exist and the estimate is noisiest. `LifecycleLibraryLearner` already
accrues `realized_savings_bits` for exactly this purpose, so the
instrument exists; whether an online estimate separates the
distributions as cleanly as the post-hoc one is untested and is the next
thing to measure. Note also that control world 2 contains one
2,302-nat abstraction, so the threshold is not a perfect classifier and
should be reported with its error rates, never as a clean gate.

# Value filter at promotion time — FAILS (2026-08-19)

The post-hoc diagnostic above separated real abstractions from PROMOTE's
false positives cleanly at an untuned threshold (one residual's carry
cost: 90% of control abstractions below it, 33% of structured). I
implemented that rule as an online promotion filter and it does not
work.

`prune_by_value` refuses a promotion made at the current sleep whose
value to its dependents is below its carry price. Reversal is free only
for a fresh promotion, because the dependents' private residuals are
still current -- reversing an OLD promotion pays n private residuals to
reclaim one shared one and can never pay, which is the trap V4.1's
compaction gate fell into. So the operator is a filter, not a collector.

Result on worlds 0-2, live library after filtering versus baseline:

| condition | filtered | baseline |
| --- | --- | --- |
| structured | 0, 2, 0 | 4, 6, 5 |
| control | 0, 0, 0 | 4, 3, 3 |

It refuses almost everything in BOTH conditions. The library collapses
where it should be preserved.

Why, and it is not a coding error. At the moment of promotion an
abstraction has its MINIMUM dependent set -- a cluster of about three
tasks -- so its measured value is at its lowest, while its price is the
full carry cost to the end of the lifetime. Value accrues later as
further tasks join. The post-hoc measurement that separated the
distributions used FULL dependent sets, which is information the learner
does not have at birth. The threshold is right; the estimate available
at decision time is not.

A units bug was found and fixed on the way, and is recorded because the
first version looked like the same result. Value was computed as a mean
squared deviation on a probe and compared directly against a price in
nats, so a quantity of order 1e-2 was tested against one of order 1e3
and everything failed trivially. Converting through the Gaussian
likelihood, `d * deviation * examples / (2 sigma^2)`, changed one cell
(structured world 1 keeps 2 abstractions) and left the conclusion
intact. Same class of error as the V3 KL-scaling bug: comparing two
quantities in different currencies.

Reading. Refusing bad promotions requires PROSPECTIVE value -- expected
future dependents -- not realized value at birth. That is exactly V3's
H11.3 territory and is not free. Until it exists, the promotion
false-positive rate cannot be reduced by a retrospective MDL test, and
the online retention experiment stays blocked. The frozen-library
oracle remains the only clean route to the RETAIN question.

# V4R FORK census cell — bound too loose to be a gate (2026-08-19)

Attempted the FORK cell with a conservative upper bound: a forked
abstraction A' can do no better for a subgroup than giving each member
its own PRIVATE residual, so if that bound fails to exceed one
abstraction's bits, FORK has no opportunity.

The bound "passes" in 24/33 abstraction-cells across F=2 and F=4. It
should NOT be reported as a FORK opportunity, because the bound does not
discriminate. In nearly every cell the best subgroup is ALL dependents,
which means the quantity measured is "private residuals beat the shared
abstraction", priced against the cost of ONE abstraction. But serving n
tasks privately costs n residuals, not one. A single A' can only match
per-task private residuals if the subgroup is functionally homogeneous,
and nothing here tests that.

So the cell is UNRESOLVED, not positive. Deciding it requires actually
fitting A' to each candidate subgroup and pricing the fit -- the same
functional-fit machinery `factorize` uses -- rather than bounding it.

Incidental finding, worth its own follow-up: private residuals beat the
shared abstraction for essentially every dependent, by 857-5,869 nats.
That is not alarming on its face, since PROMOTE exists to trade
prediction for description length, but the magnitude has not been
audited against the bits it buys, and it bears on why the V4.1
compaction and V4.2 factorization gates both failed -- the shared
objects are cheaper than private state but meaningfully worse at
prediction.

Method note. An upper bound is only a gate in the direction it bounds. A
FAILING loose bound is decisive; a PASSING loose bound says nothing.
This one was built to fail-closed and then read as though it could pass,
which is the same error as scoring a single dormancy arm.

# RETRACTION: "PROMOTE false positives are separable by the carry cost"

The entry above is WRONG and is retracted here rather than edited out.
It used raw ablation as the counterfactual — remove the abstraction and
give the dependent NOTHING — which is not an alternative the learner
would ever face. The correct comparison is against the best admissible
alternative, which in this substrate is the task's own private residual,
and it must be a two-part comparison because the whole point of the
abstraction is that it replaces n private residuals with one shared one:

    V(A) = lambda * n * D_residual - (loss_with_A - loss_private)
    RETAIN iff V(A) > T_A, where T_A = lambda * D(A), untuned

Recomputed on development worlds 0-2:

| condition | abstractions repaying their own cost | V(A) range |
| --- | --- | --- |
| structured | 15/15 | 3,241 - 15,085 |
| control    | 10/10 | 4,777 - 21,692 |

EVERY abstraction repays, in both conditions, by margins of 3x to 20x
the threshold. The economic survival rule does not discriminate at all
here, and the earlier "90% of control abstractions fall below carry
cost, versus 33% structured" was an artifact of the wrong counterfactual.

Why the reversal is so large. Raw ablation measures only the prediction
A buys against nothing, of order 400-2,300 nats. The correct measure is
dominated by the DESCRIPTION term: not storing n private residuals saves
`n * 1,098` nats, which for a typical dependent set of 6-16 tasks is
6,600-17,600 nats. Against that, the prediction A gives up relative to
private residuals (656-10,148 nats) is real but smaller. Any abstraction
with more than about two dependents repays trivially.

Reading, and it is consistent with every other V4 gate. PROMOTE is NOT
creating uneconomic abstractions. Its libraries are not inflated in
description-length terms; they are economically justified even in
structureless controls, where an abstraction over noise still beats
storing that noise n times. So there is no lifecycle slack here either
— which is now the fourth independent measurement saying the same thing
about this regime.

This retraction is itself the strongest evidence for the rule that
produced it, adopted as constitutional alongside the other two:

    STRUCTURAL VALUE IS ALWAYS MARGINAL VALUE AGAINST THE CHEAPEST
    LEGITIMATE ALTERNATIVE.

Three counterfactual errors have now produced three false positives in
this project: a tolerance normalized against total output variance, a
sharing claim scored against full-precision atoms instead of matched
bits, and this one. In all three the favorable number came from
comparing against something the learner would never actually do.

# The exchange rate discriminates where V(A) does not (2026-08-19)

V(A) is dominated by its description term — not storing n private
residuals saves `n * 1,098` nats — so every abstraction repays in every
condition and the economic survival rule cannot sort them. The quantity
that survives that domination is the RATE of the trade:

    exchange rate = prediction nats GIVEN UP / description nats SAVED

Development worlds 0-2, world-level means (abstractions within a world
are not independent, so the abstraction-level Mann-Whitney p = 0.0079
across 15 versus 10 abstractions OVERSTATES the evidence and is not the
headline):

| world | structured | control | control - structured |
| --- | --- | --- | --- |
| 0 | 0.194 | 0.321 | +0.127 |
| 1 | 0.190 | 0.300 | +0.110 |
| 2 | 0.164 | 0.275 | +0.111 |

Structured is lower in 3/3 worlds, mean paired difference +0.116. Per
project rule at n=3, the paired deltas are the result; no interval is
reported.

Reading. Abstractions over real recurring structure give up about 0.18
nats of prediction per nat of description saved; abstractions over noise
give up about 0.30. Both trades are profitable at lambda = ln 2 — 0% of
abstractions in either condition reach the break-even rate of 1.0 — so
PROMOTE is not miscalibrated, and this does NOT revive the idea that
control promotions should be refused. What it shows is that abstraction
QUALITY is visible in the rate even when it is invisible in the net.

This is the first measurement in the V4/V4R arc that separates
structured from structureless on a per-abstraction economic quantity.
It is a diagnostic, not an operator: a rate threshold would be a tuned
hyperparameter, unlike `T_A = lambda * D(A)`, which is untuned but
non-discriminating. Whether the rate has any decision-theoretic use is
untested.

# V4R FORK cell — RESOLVED NEGATIVE, 0/30 (2026-08-19)

Replaced the too-loose upper bound with an actual refit: split each
abstraction's dependents by their behavioral residual functions using the
learner's own clustering, fit A' functionally to one part with
`_fit_abstraction` (the same machinery PROMOTE uses), reassign that
subgroup, and price one extra abstraction.

FORK pays in 0/30 abstraction-cells across F=2 and F=4. The best gain is
670 nats against a cost of 1,098, and five splits are NEGATIVE: a
refitted A' is worse for its own subgroup than the parent it was carved
from, because the parent was fitted to more data.

This overturns the bound's apparent 24/33 "pass". The bound measured
"private residuals beat the shared abstraction", priced against one
abstraction rather than n, so it was answering a question about
un-promotion, not forking. Confirms the method note recorded with it: a
failing loose bound is decisive, a passing one says nothing.

The census is now complete: COMPRESS dominates 12/12, FACTORIZE
negative, RETIRE negative, FORK negative 0/30, RETAIN positive only as a
frozen-library oracle. At this scale, under stationary recurrence with
cheap reacquisition, the optimal representation IS a static library of
independently compressed abstractions, and lifecycle machinery costs
more than the slack it recovers.

# The remaining slack is CODING, not topology (2026-08-19)

Direct test of the hypothesis that V3's library is minimal-sufficient at
the FUNCTIONAL level but wasteful at the CODING level. Symmetric
per-tensor quantization of the abstractions, structured worlds 0-2,
loss increase over the 8-bit reference:

| bits/scalar | 1 | 2 | 3 | 4 | 6 |
| --- | --- | --- | --- | --- | --- |
| mean nats paid | 6,224 | 2,681 | 599 | 127 | -7 |

At SIX bits the behavioral cost is zero (-7 nats, i.e. marginally
better). At four bits it is 127 nats across an entire library. Priced
against the description saved at lambda = ln 2, the net is positive
everywhere and is MAXIMIZED at the most aggressive setting tested:

    1 bit: save 38,428, pay 6,224 -> net +32,204
    2 bit: save 32,938, pay 2,681 -> net +30,258
    4 bit: save 21,959, pay   127 -> net +21,832

So `D_min(A) ~ 1-2 bits/scalar` against a stored `D(A) = 8`. The
abstractions carry roughly a quarter to an eighth of the information
their encoding pays for. CONFIRMED: the expensive thing is the encoding
of each learned function, not the number of distinct functions.

Consequences, and the second is a caution about this project's own
accounting.

First, it explains the whole census. FACTORIZE must beat COMPRESS at
matched bits; if each atom is 4-8x overparameterized, private
requantization harvests that slack with no fixed cost, while a shared
basis pays `D(C) + D(B)` up front for structure that is weaker than the
waste. RETIRE and FORK are unaffected either way. Local compression wins
because there is a large, cheap, purely numerical reservoir sitting in
front of every structural edit.

Second, the 8-bit retention proxy used throughout V1-V4 OVERSTATES
description length by roughly 4-8x in absolute terms. Every paired
comparison in this project survives, because the proxy is applied
symmetrically to all models and the comparisons are relative. But any
ABSOLUTE two-part claim -- "the library costs N bits", "V(A) repays its
storage by 3x to 20x" -- is inflated by that factor and should be
restated at the measured frontier rather than at 8 bits. This is worth
an audit before the paper quotes any absolute figure.

Reading. The next bottleneck for this architecture is neural coding
efficiency, not library topology. Restructuring the computational
language is not yet rational: the existing words are simply written in
too many bits.

# C_reacquire measured ONLINE, and it decays with gap length (2026-08-19)

First online measurement of reacquisition cost, and the first time the
dormancy pressure has produced a graded signal rather than a null.

Two arms per cell, identical single-family worlds with a returning
regime, differing only in whether the live library is force-deleted at
the gap (task 32). Deletion had to be made meaningful first: V3's
`select_reference` scans every abstraction ever created, so a "deleted"
abstraction was still adoptable by new tasks and deletion was a no-op.
`LifecycleLibraryLearner` now overrides it to reuse only from the LIVE
library — an override, never an edit to the frozen V3 class.

Paired cumulative prequential Gaussian log loss, deleted minus retained
(this project reports loss as a large negative number, so a POSITIVE
difference means the deleted arm is worse):

| gap | world 0 | world 1 | world 2 | mean |
| --- | --- | --- | --- | --- |
| 8  | +1,841 | +1,636 | +1,210 | **+1,563** |
| 16 | +1,283 | +1,198 |   +841 | **+1,107** |
| 32 |   +280 |    +11 |   +105 |   **+132** |

C_reacquire is positive in 9/9 cells and DECAYS MONOTONICALLY with gap
length, 1,563 -> 1,107 -> 132. That is the real-options structure the V4
dormancy pair was built to produce and never did: the longer the family
stays away, the less a retained abstraction is worth, because the
learner has time to rebuild one.

WHAT THIS DOES NOT SHOW. Retention still does not pay on net here,
because the intervention deletes the WHOLE library, so the carry cost
being avoided is roughly 5 abstractions at 1,098 nats each, about 5,490,
against a reacquisition cost of at most 1,563. `V_retain < 0` at every
gap. The clean test deletes only the DORMANT family's abstraction and
charges only its carry; that is the next cell and it is not yet run.

So the correct reading is narrow and real: reacquisition is no longer
free, and its decay curve in `g` is measurable online. Whether it ever
exceeds carry cost is still open, and the frozen-library oracle's
earlier crossover between gap 8 and 16 remains the only positive
retention result.

Reporting note: the first printout of this table carried an inverted
legend, reading a positive difference as "no cost". The sign convention
here is that more negative loss is better, so deleted-minus-retained
POSITIVE means deletion hurt. The numbers were right; the label was not.

# Single-abstraction retention probe: V_retain not reliably positive (2026-08-19)

The decisive RETAIN test, with every confound removed: one abstraction,
no redundancy, no re-homing, no alternative representative. Only the
most-depended-upon abstraction is deleted at the gap, and only its own
forward-looking carry is charged — historical creation cost is sunk and
correctly excluded, so the comparison is future carry versus
P(return) * C_reacquire.

    V_retain = (loss penalty of deleting) - (description ACTUALLY saved)

| gap | loss penalty | V_retain per world | mean |
| --- | --- | --- | --- |
| 8  | +1,841 / +1,636 / +1,210 | +1,841 / +538 / -2,084 | +99 |
| 16 | +1,283 / +1,198 / +841 | -913 / +2,296 / -2,453 | -357 |
| 32 | +280 / +11 / +105 | +280 / +11 / -993 | -234 |

Outcome 3, with a caveat that matters. V_retain is NOT reliably positive
at any gap. But the two terms behave very differently and should not be
reported as one number:

  * The LOSS term is clean — positive 9/9, decaying monotonically with
    gap (1,563 -> 1,107 -> 132 in the whole-library probe). Reacquisition
    genuinely costs something and the option genuinely decays.
  * The DESCRIPTION term is noisy, and structurally so. Deleting one
    abstraction at task 32 perturbs the whole downstream promotion
    trajectory: arms end with 5/5, 6/5, 5/2, and in one cell 6/7, where
    the DELETED arm finishes with MORE abstractions than the retained
    one. Final description is therefore not a controlled quantity in
    this design, and it swings V_retain by +/-2,000.

Methodological consequence. A deletion intervention mid-lifetime is not
a paired comparison in the sense the rest of this project uses: the two
arms stop being matched the moment the intervention changes what gets
promoted next. Only the pre-divergence window is genuinely paired. The
right instrument is the RETURN CURVE — cumulative loss over the first
returning tasks, where the arms are still comparable — rather than an
end-of-lifetime J difference. That is the measurement to build next,
and it is what "area between the curves" was asking for.

Standing reading. Reacquisition is not free, but in this learner it is
cheap enough, and library evolution divergent enough, that persistent
retention has no demonstrated net value at any tested gap. n=3 worlds
per gap; the deltas are reported, no interval is claimed.

# RETURN CURVE: V_retain goes POSITIVE at short gaps (2026-08-19)

The end-of-lifetime V_retain above is superseded as an instrument, not
as data. A mid-lifetime deletion stops the arms being paired the moment
it changes what gets promoted next, so final description is
uncontrolled. The paired window is the RETURN CURVE: prequential loss
over tasks arriving after the regime resumes.

Deleted minus retained, cumulative over the full return window:

| gap | returning tasks | per world | mean | vs carry (1,098) |
| --- | --- | --- | --- | --- |
| 8  | 24 | +1,807 / +1,581 / +1,214 | +1,534 | ABOVE -> RETAIN |
| 16 | 16 | +1,168 / +1,179 / +829 | +1,059 | at parity |

3/3 worlds in both cells. Over the first eight returning tasks the
deleted arm is worse on EVERY task (~60 nats each) with no catch-up
inside the window: the relearning curve has the predicted shape, and
the area between the curves is the value of memory.

This is the first POSITIVE online retention result. The crossing lies
between gap 8 and gap 16 and independently reproduces the
frozen-library oracle's crossover, from an unrelated measurement.

CORRECTION to the entry above. "C_reacquire decays monotonically,
1,563 -> 1,107 -> 132" was partly an artifact. The g=32 cell uses
dormancy (32, 64), which resumes at the FINAL task, so its returning
window is empty; the +132 was no-returning-tasks, not a decayed option.
The decay between gaps 8 and 16 is real (+1,534 -> +1,059); the
collapse to +132 is withdrawn.

Standing rule, third occurrence of the same error: a dormancy gap must
CLOSE strictly before the lifetime ends, with enough tasks after it to
measure. This has now produced a false reading in V4.1, in the retention
sweep, and here. Any dormancy config must be validated by counting
returning tasks BEFORE its numbers are read.

# g* WITHDRAWN. The boundary is a HORIZON, not a dormancy length (2026-08-19)

The interpolated "g* = 15.2" from the fine gap sweep is withdrawn. It is
an artifact of a fixed 64-task lifetime: as the gap grows, the return
window shrinks (28, 26, 24, 20, 16 tasks), so cumulative value falls
even if dormancy has no effect at all.

Two checks, both from the same runs:

PER-TASK RATE across gaps 4, 6, 8, 12, 16:
    63.5  64.6  63.9  62.2  66.2   (mean 64.1, sd 1.3, cv 2%)

MATCHED 16-TASK WINDOW, identical number of returning tasks per gap:
    +971  +976  +979  +981  +1,059

Both are FLAT. Dormancy length has no detectable effect on what the
stored abstraction is worth. What varies is only how many post-return
uses remain to amortize it.

THE LAW, and it is derived rather than fitted:

    retain iff  H_R * s_bar  >  lambda * D(A)
    H_R* = lambda * D(A) / s_bar = 1,098 / 64.1 = 17.1 returning tasks

Observed: 24 returning tasks retains clearly (+1,534); 16 returning
tasks is break-even (+1,059 against 1,098). The data bracket the
prediction at 16-24 with no retention threshold fitted anywhere. This is
the SAME amortization logic as abstraction birth in V1/V3 — enough
repeated future use to repay a code cost — now applied one level up, to
whether a learned abstraction is worth carrying.

So the correct statement is not "memories decay while dormant" but
"a dormant abstraction is worth carrying when expected remaining reuse
exceeds its amortization threshold".

TWO LIMITS, both real. (1) The measured quantity is C_reacquire, not
V_retain: the marginal carry counterfactual is endogenous, because when
deletion triggers re-promotion the final description is unchanged and
the true saving is 0, not 1,098. A controlled test must suppress
re-promotion during the evaluation window so that
D_retain - D_delete = D(A) exactly. (2) n=3 worlds per cell; deltas
reported, no interval claimed.

SEPARATE FINDING, not noise. Deleting ONE abstraction at task 32 changes
later library size to 5/5, 6/5, 5/2, and in one cell 6/7 — the deleted
arm ending LARGER. Library state is PATH-DEPENDENT: removing one object
changes what later looks worth promoting, so V(A_i) is not independent
of the rest of the library or of history. That is a substantive result
about lifecycle management being sequential rather than per-object, and
it is why the paired return window, not endpoint J, is the right
instrument.

# CONFIRMED: retention obeys the amortization law (2026-08-19)

The controlled horizon sweep. Gap fixed at (32,40); library FROZEN at
task 32 (last sleep at the gap start), so no replacement abstraction can
be born and `D_retain - D_delete = D(A)` exactly. Verified in every
inspected cell: zero births after task 32, retained arm carries exactly
one more abstraction than deleted. This is the counterfactual the
earlier probe could not supply.

Registered BEFORE the sweep, from independently measured quantities:

    H_R* = lambda * D(A) / s_bar = 1,098 / 64.1 = 17.1 returning tasks

Result:

| H_R | C_reacquire | per-task rate | V_retain | verdict |
| --- | --- | --- | --- | --- |
|  8 |   476 | 59.6 |   -621 | DELETE |
| 12 |   691 | 57.6 |   -407 | DELETE |
| 16 |   967 | 60.5 |   -131 | DELETE |
| 20 | 1,238 | 61.9 |   +140 | RETAIN |
| 24 | 1,502 | 62.6 |   +404 | RETAIN |
| 32 | 1,880 | 58.8 |   +782 | RETAIN |

Monotone in H_R, 3/3 worlds agreeing in every cell. Interpolated
crossing 17.9 against a prediction of 17.1 — within 5%, with NO fitted
retention threshold. Using this sweep's own rate (60.2 nats/use) the
prediction is 18.2, closer still. The per-task saving is flat across
horizons (57.6-62.6), which is what makes the law linear.

    RETAIN A  iff  H_R * s_bar  >  lambda * D(A)

This is the same amortization logic as abstraction birth in V1/V3 --
enough repeated use to repay a code cost -- now operating one level up,
on whether a learned abstraction is worth carrying. Retention is not a
separate mechanism requiring its own theory; it is the birth criterion
applied to a future horizon instead of a past one.

It also settles what the dormancy experiments were failing to find. The
boundary is NOT a dormancy length. Gap length has no detectable effect
on the stored abstraction's value (per-task rate flat across gaps 4-16);
what matters is expected remaining reuse. Every earlier dormancy design
failed because it varied the wrong quantity.

LIMITS. n=3 worlds per cell, deltas reported, no interval claimed. The
law is established with promotion SUPPRESSED after the gap; with
endogenous re-promotion the marginal carry cost falls toward zero and
the crossing must move. Measuring that shift is the next step, and it is
the difference between retention economics in isolation and retention
under a library that keeps evolving.

# Open library: C_reacquire survives, the DECISION RULE does not (2026-08-19)

Same horizon sweep with re-promotion restored (sleeps inside the return
window), so the marginal carry cost is endogenous rather than fixed.

| H_R | C_reacquire | marginal carry | V_retain | vs frozen-library |
| --- | --- | --- | --- | --- |
|  8 |   473 |     0 |   +473 | frozen said -621 |
| 16 |   971 | 1,098 |   -127 | frozen said -131 |
| 24 | 1,529 | 1,098 |   +431 | frozen said +404 |
| 32 | 1,960 |   366 | +1,594 | frozen said +782 |

TWO SIDES BEHAVE DIFFERENTLY, and this is the result.

The LOSS side is invariant. C_reacquire is 473 / 971 / 1,529 / 1,960
against 476 / 967 / 1,502 / 1,880 with the library frozen — within 5% at
every horizon. Allowing re-promotion does NOT materially reduce the cost
of having deleted the abstraction, at least within these windows. The
per-use saving and the amortization arithmetic are robust properties of
the learner.

The CARRY side collapses. What deleting an abstraction SAVES is not
lambda*D(A); it is whatever the altered trajectory ends up costing. Here
it is 0, 1,098, 1,098, and 366 nats across the four horizons — zero when
deletion simply triggers a replacement promotion, full when it does not,
and fractional when the library sizes diverge by a non-integer mean.
V_retain therefore becomes NON-MONOTONE in horizon (+473, -127, +431,
+1,594) even though C_reacquire rises smoothly.

Reading. The amortization law
`RETAIN iff H_R * s_bar > lambda * D(A)` is correct as an economic
statement and predicts the crossing to within 5% when the counterfactual
is controlled. But in a library that keeps evolving, `D(A)` is the wrong
carry term: the quantity that matters is the marginal description of the
whole trajectory, which is endogenous to the decision being evaluated.

This is the same path-dependence recorded earlier, now with a
consequence. A per-object retention rule is not well-posed in an
evolving library, because the value of retaining A depends on what the
learner would build instead — which depends on whether A was retained.
The decision is sequential, not per-object: the right object is
something like Q(L_t, e_t), not a scalar attached to each abstraction.

LIMITS. n=3 worlds per cell, four horizons, deltas only. The carry
figures are cross-world means of integer library-size differences, so
the fractional 366 reflects worlds disagreeing, not a partial
abstraction. A larger sweep would be needed to say whether V_retain is
genuinely non-monotone or merely noisy at this n.

# Audit: which absolute two-part figures are affected (2026-08-19)

Triggered by the coding-frontier result (`D_min ~ 1-2 bits/scalar`
against 8 stored). Checked every absolute description-length claim in
`paper/draft.md`.

ROBUST (ratios and orderings, unaffected by a rescaling):
  * "per-task residuals retain ~130,624 bits (9x the Continuous task
    state)" -- a ratio between two components at the same proxy.
  * The retention/compute frontier ORDERING (Discrete < Continuous <
    Hypernetwork < Dense-24 < Dense-C).

NEEDS RELABELLING, not correction:
  * "int8 retention: Discrete 26,208 bits, Continuous 29,248, ..." is
    presented as the retention cost when it is one point on a frontier
    that was never swept downward. It is an upper bound at 8 bits, and
    should say so. Caveat on my own generalization: the 1-2 bit frontier
    was measured on the V3/V4 ABSTRACTION tensors, not on Dense-C or
    Hypernetwork parameters. Whether those tolerate the same depth is
    untested, so no absolute figure should be restated downward without
    measuring that model's own frontier.

CHECKED AND CONSERVATIVE:
  * "total retained description length falls 63.3%" survives, and if
    anything UNDERSTATES the effect. The ratio is only rescaling-proof
    if task-private and shared components compress equally, and they do
    not. Nats paid per task at 4 bits/scalar, each component scored only
    on the tasks it actually affects:

        shared abstractions   2.0 / 1.2 / 4.0
        task-private          24.5 /  -  / 11.1   (world 1 has no live
                                                   private tasks)

    Shared state is 6-14x more compressible per task than private state.
    Promotion moves description FROM private INTO shared, so the 8-bit
    proxy overcharges the post-promotion side more than the
    pre-promotion side, and the true reduction exceeds 63.3%.

METHOD NOTE. The first version of this measurement returned exactly 0.0
for task-private at every bit depth, which reads as "infinitely
compressible" and is instead "never measured": the loss was scored over
`refs`, the tasks that USE abstractions, which are precisely the retired
tasks whose private residuals are inactive. Second vacuous guard this
session -- the other printed "CONTROL HOLDS" over zero rows. A check
that cannot fail is worse than no check; both now score each component
only where it acts.

# CODING-FRONTIER AUDIT: V3's description claim SURVIVES (2026-08-19)

The audit that had to be settled before anything else: does promotion's
description reduction survive when BOTH representations are placed on
their own behavioral rate-distortion frontiers, rather than compared at
a fixed 8-bit serialization?

Method. For each arm, find the minimum bits/scalar per component -- task
-private residuals and shared parameters separately -- such that total
held-out Gaussian loss rises by no more than a matched per-task budget.
Each component is scored ONLY on the computations that depend on it.
Paired arms on development worlds 0-2: promotion disabled
(`shared_residual`) versus promotion enabled (`lifecycle`).

| world | promoted / private (AFTER) | reduction @8bit | reduction @frontier |
| --- | --- | --- | --- |
| 0 | 56 / 9  | 71.2% | 73.1% |
| 1 | 64 / 1  | 79.4% | 80.1% |
| 2 | 49 / 16 | 60.2% | 55.8% |
| mean | | 70.3% | 69.7% |

Tolerance sensitivity, mean reduction at the frontier: 71.1% at 2
nats/task, 69.7% at 10, 73.1% at 30 -- stable across a 15x range.
Selected component depths are 4-5 bits for task-private state and 4-5
for shared, so both sides do carry slack; they simply carry comparable
amounts, which is why the ratio holds.

OUTCOME 1. Promotion reduces description length even after each
representation is independently compressed near its behavioral frontier.
The absolute bit counts in V1-V4 are inflated by roughly 2x at this
tolerance, but the STRUCTURAL claim is unaffected: PROMOTE is not merely
substituting one naive numerical encoding for another. This answers the
main available criticism of the two-part accounting, and it makes the
V3 result harder to dismiss rather than easier.

A PROVENANCE BLOCKER, and the first attempt at this audit was void
because of it. V3's SEALED artifacts (300-329) do not persist
`task_reference` or `retired` -- both are plain Python containers absent
from `state_dict`, the same defect recorded for the V4.1 oracle. Without
them every task reloads as private in BOTH arms, promotion's entire
saving disappears, and the audit reported reductions of -9.6%, -5.5%,
-5.5%. Those figures are VOID; they measure a loading bug, not a
representation. The audit is therefore run on development worlds where
the lifecycle learner persists the table, and the sealed worlds CANNOT
be audited this way without re-running them. Any future artifact whose
analysis depends on the promoted/private split must persist that split.

LIMITS. Development worlds 0-2, n=3, deltas reported. The sealed-world
figure (63.3%) is not itself re-derived here; what is shown is that on
matched development worlds the same comparison survives frontier
optimization, with the fixed-precision and frontier numbers agreeing to
within 1 point on average.

# V5 proposed hypotheses — preregistered before any V5 experiment (2026-08-20)

These six hypotheses form a ladder, not a single version. They are
committed here before any V5 world is generated, in the same spirit as
the V1/V2/V3 confirmation plans. None has been run.

## H19 — Code-cost invariance

The V4 retention law H* = lambda*D(A)/s_bar predicted 17.1 returning
tasks and observed 17.9 (within ~5%). V5.1 deliberately and
independently manipulates D(A) (store equally functional abstractions
at 2, 3, 4, 6, 8 bits/scalar) and s_bar (vary per-reuse savings while
holding D fixed), predicting before running that the empirical
retention threshold follows H*(D) = lambda*D/s_bar -- i.e., H* is
proportional to D and inversely proportional to s. If halving the code
cost approximately halves the threshold, and halving s_bar approximately
doubles it, then N*·s ~ C is an empirical law of neural abstraction
economics, not one lucky boundary. No fitted threshold.

Prediction: the threshold moves quantitatively as C/s predicts across
at least two independent manipulations of C and two of s.

Confidence: high. The single-point V4 result was unfitted and within 5%.
The strongest risk is that s_bar changes when D changes (coarser
operators may be slightly less useful per reuse), which would bend but
not break the proportionality.

## H20 — Higher-order amortization

At sufficiently high abstraction-level recurrence (r_meta) and library
scale (M), FACTORIZE overtakes matched-budget COMPRESS. V4 found no
factorization crossing below ~16 abstractions. V5.2 controls r_meta
and M independently while holding task support per abstraction fixed.
Predicted: M small => COMPRESS wins even at decent r_meta; M↑ and
r_meta↑ eventually produce FACTORIZE. The experiment discovers
M*(r_meta), which is V1's recurrence experiment one abstraction level
higher.

Prediction: a COMPRESS-to-FACTORIZE crossing exists and M*(r_meta) is
monotone non-increasing in r_meta.

Confidence: moderate. The existence of a crossing is theoretically
expected from the amortization law, but the required M may exceed the
216-program world's ceiling unless primitives are added.

## H21 — Prospective schema reuse

A learned operator family A(z;alpha) makes a novel family member
cheaper to acquire by learning only its arguments alpha_new rather
than a complete new operator. Measured by prequential cost, samples to
criterion, retained bits, and held-out behavior, always against a
matched-budget independently compressed operator.

Prediction: family acquisition beats full acquisition on at least
prequential cost and retained bits when the family was fit on enough
members.

Confidence: moderate. V4's leave-one-abstraction-out test recovered
only ~7.5% of the centre-only deficit, so the current rank-2 family is
weak. A richer family parameterization or higher r_meta may be needed.

## H22 — Economic edit selection

One prospective scoring rule selects the correct representation edit
across regimes where different edits are oracle-optimal (low recurrence
=> KEEP, repeated innovation => PROMOTE, bloated atoms => COMPRESS,
related atoms => FACTORIZE, future return => RETAIN, obsolete => RETIRE).
Initially hand-designed, not learned.

Prediction: a single scoring rule matches the oracle-optimal edit in
a majority of (regime, world) cells.

Confidence: moderate. The rule must generalize across structurally
different edits; the risk is that no single hand-designed estimator
covers all regimes.

## H23 — Structural planning

When edits alter future library formation, finite-horizon structural
planning beats myopic per-object decisions. V4 showed deleting A can
trigger replacement promotion A', saving 0 bits -- path-dependence.
V5.5 compares myopic (argmin_e J_{t+1}), short-horizon rollout Q_h, and
clairvoyant oracle.

Prediction: under library evolution or nonstationarity, rollout
structural regret < myopic structural regret. In stationary worlds,
myopic ~ oracle.

Confidence: high for the qualitative claim (myopic is insufficient
under path-dependence); moderate for the quantitative margin.

## H24 — Learned restructuring

A policy trained on restructuring trajectories reduces structural regret
on held-out worlds/economic conditions not seen during training (e.g.,
held-out code cost, held-out horizon). The first test of "train the
optimizer with the model."

Prediction: the trained policy's structural regret is lower than the
hand-designed estimator's on held-out conditions.

Confidence: low-moderate. This is the most ambitious rung and depends
on H22 and H23 producing usable signal first.

# V5 preflight diagnostics — NOT H19 (2026-08-20)

Scored existing artifacts as development diagnostics. Neither grid is
the H19 protocol in notes/v5-sketch.txt (unpaired seeds, slots=12,
no s-arm, no rank 4). Outcomes appended so the scores are not
mistaken for the registered test.

Rank 1, artifacts/v5_causal, worlds 500-509, N in {48,56,64},
slots=12: s_bar = 36.5 nats/use (flat across H_R=8/16/24), crossing
15.2 against predicted 15.0 at 8-bit carry 549. Zero post-gap-birth
exclusions.

Rank 2, artifacts/v5_horizon, worlds 0-2, N in {48,52,56,60,64,72},
slots=12: s_bar = 60.1, crossing 17.9 against predicted 18.3 at carry
1098. This cell reproduces the V4R O4 development numbers
(s_bar ~61, crossing 17.9).

Unpaired rank-2/rank-1 ratios: D = 2.00, H* = 1.18, s_bar = 1.65.
If this survived a paired grid it would be sketch T1 (s_bar moves
with rank, so H* does not track D). It is not paired. H19 as
specified remains unrun.

Compositional closure, Continuous checkpoints worlds 0-2: Hungarian-
matched slots vs teacher primitives, random programs. Median NMSE
depth-8 / depth-3 = 4.39 / 4.26 / 4.09, all under the draft 5x gate;
neither teacher nor learned saturates at depth 8. V6 is not blocked.
The gate is tight: error grows smoothly, it does not explode.

# Frontier audit on ALL 30 SEALED worlds: the claim strengthens (2026-08-19)

The development-world audit above is superseded by the real thing. The
sealed worlds could not initially be audited because V3 artifacts do not
persist `task_reference`/`retired`. Resolved WITHOUT re-opening anything:
`LifecycleLibraryLearner` is behaviourally identical to the promoting
learner with its flags off, so re-running seeds 300-329 reproduces the
same trajectory and persists the table. Verified BIT-EXACT against the
original artifacts in the first three worlds (delta 0.0 nats in each);
these are already-scored worlds, and sealed seeds 400-429 were not
touched.

Componentwise behavioral rate-distortion, each component scored only on
the computations depending on it, tolerance 10 nats/task:

    MEAN over 30 sealed worlds:  @8bit 67.6%   @frontier 71.1%
    frontier reduction >= fixed-precision reduction in 29/30 worlds

The reduction is LARGER once both representations are independently
compressed near their behavioral frontiers. Promotion is therefore not
buying its description saving from numerical slack that quantization
could have harvested anyway; the saving grows when that slack is removed
from both sides. This is the strongest available form of H11.1 and it
answers the main criticism of the two-part accounting.

DISCREPANCY TO RECONCILE BEFORE PUBLICATION. This audit's
fixed-precision figure is 67.6%, while the paper reports 63.3% for the
same sealed block. The gap is an accounting-scope difference, not a
disagreement about the data: this audit prices task-private residuals
plus abstractions plus shared basis, and the paper's retained-description
figure evidently includes or excludes a component differently (route or
reference state being the likely candidate). The two must be reconciled
and a single accounting fixed before either number is quoted. Until then
the defensible claim is the RELATIVE one: whatever the exact scope,
frontier optimization does not reduce the effect and increases it in
29/30 worlds.

LIMITS. Single tolerance (10 nats/task) on the sealed block; the
development-world check showed stability from 2 to 30 nats/task but that
sweep was not repeated here. Uniform per-component scalar quantization,
not an optimal code, so every D* is an upper bound on the true minimum
description length -- which makes the comparison conservative in the
right direction for both arms.

# Reconciled: frontier audit at the paper's own accounting scope (2026-08-19)

The 67.6% vs 63.3% discrepancy is resolved, and my first explanation for
it was wrong. I guessed `reference_bits_total`; including or excluding
those changes the reduction by 0.1 points (63.3% -> 63.5%), so they are
not the cause.

The actual cause is ROUTE/CODE STATE. `score_v3_sealed.py` prices
retained task state including per-task route codes (1,170 scalars),
which are retained in BOTH arms. My audit omitted them. Adding the same
constant to numerator and denominator moves the ratio toward 1, so
omitting it INFLATES the apparent reduction — which is exactly the
4-point gap.

Re-run with route codes included as a third independently-quantized
component, matching the scorer's scope:

    MEAN over 30 sealed worlds:  @8bit 62.6%   @frontier 68.7%
    frontier reduction >= fixed-precision reduction in 30/30 worlds

The fixed-precision figure now reproduces the paper's 63.3% to within
0.7 points (residual: the scorer's `task_state_scalar_count` and my
live-residual-plus-codes count differ slightly in which tasks' residuals
count as retained). The two accountings are therefore the same
measurement, and the earlier 67.6% is superseded by 62.6%.

FINAL RESULT. At the paper's own scope, placing every component on its
own behavioral rate-distortion frontier raises the description reduction
from 62.6% to 68.7%, in 30/30 sealed worlds. Promotion's economic claim
does not depend on both representations being stored wastefully; it is
larger when they are not. H11.1 survives in its strongest form.

Method note: three components (task-private residuals, shared
abstractions plus basis, route codes), each scored only on the
computations depending on it, uniform scalar quantization at a matched
10 nats/task behavioral budget. Uniform quantization is not an optimal
code, so each D* is an upper bound on true minimum description length —
conservative for both arms.

# V5.1 CAUSAL TEST: the law holds, the proportionality prediction FAILS (2026-08-20)

Registered prediction: `H_R* proportional to D(A)`, manipulated at the
generator via residual rank (99 / 198 / 396 scalars at rank 1 / 2 / 4).
200 lifetimes, 10 worlds per cell, controlled protocol, 0 excluded.

| rank | D(A) | carry | s_bar | crossing | predicted (carry/s_bar) |
| --- | --- | --- | --- | --- | --- |
| 1 |  99 |   549 | 36.8 | 15.2 | 14.9 |
| 2 | 198 | 1,098 | 61.0 | 18.0 | 18.0 |
| 4 | 396 | 2,196 | 68.3 | 32.4 | 32.2 |

PROPORTIONALITY: FALSIFIED. D(A) ratio rank4/rank1 = 4.00; observed
crossing ratio = 2.13; relative error 46.8%.

THE LAW ITSELF: CONFIRMED, and this is not the same statement. At each
rank, carry and s_bar are measured independently and the crossing lands
within 2% of carry/s_bar (14.9 vs 15.2, 18.0 vs 18.0, 32.2 vs 32.4).
The relation predicts across three regimes it was not fitted to, so it
is not the accounting identity the single-point V4R confirmation could
not rule out.

WHY PROPORTIONALITY FAILS. `s_bar` co-varies with D(A): 36.8, 61.0,
68.3. A higher-rank abstraction is both more expensive to carry AND more
useful per use. Factoring that out closes the arithmetic exactly:
D ratio 4.00 / s_bar ratio 1.86 = 2.15 against an observed 2.13.

Reading. The governing relation is `H_R* = lambda * D(A) / s_bar(D)`,
and in this substrate D(A) is NOT an independently manipulable knob --
residual rank sets an abstraction's cost and its expressive capacity
together. Testing proportionality alone requires a manipulation that
inflates the ENCODING of an abstraction without changing what it can
compute (padding, or a coarser code), which is a different intervention
and is not yet run.

This is the second time in this project that a registered prediction
failed while the mechanism behind it survived (cf. H5b, where the mean
recurrence curve smoothed but cross-world dispersion worsened). Report
both halves; the failure of the simple scaling form is as informative as
the success of the underlying relation.

# H25-H27 — recursive amortization (registered 2026-08-20, before any V5.2 world)

Registered after review 44 and before the V5.2 generator exists. The
V5.1 outcome licenses exactly one form of the law -- `H* = lambda D*(A)
/ s_bar`, with cost and utility measured SEPARATELY -- so the
higher-order version is registered in the same form and never as a
proportionality.

## H25 — the schema crossing is predictable from unfitted quantities

With `A_i = S(alpha_i) + eps_i`, private cost `sum_i D*(A_i)` and schema
cost `D*(S) + sum_i [D(alpha_i) + D*(eps_i)]`:

    FACTORIZE  iff  M * s_bar_schema > D*(S)
    M*(rho)    =    D*(S) / s_bar_schema(rho)

PREDICTION: with `D*(S)` and the leave-one-out per-member saving
`s_bar_schema` measured independently at a fixed meta-recurrence rho,
the observed COMPRESS-to-FACTORIZE crossing in a sweep over realized
library size M lands within 15% of `D*(S)/s_bar_schema`. Both
quantities are recorded before the M sweep is run; fitting the crossing
and then explaining it with them does not count.

Falsified by: a crossing outside 15%, or no crossing at any reachable M
when the predicted M* is reachable.

## H26 — meta-recurrence moves the boundary, and only the boundary

    dM*/drho < 0

PREDICTION: the more related the abstractions, the fewer family members
are needed before naming the family. Registered jointly with the
generator BALANCE GATES, which are a precondition on reading H26 at all
and are frozen here at +/- 10%: across the swept rho, each of
`D*(A_i)`, `s_bar(A_i)`, per-abstraction behavioral contribution, and
promotion rate must be constant to within 10%. If any gate fails, the
sweep is UNSCOREABLE, not weak evidence -- the boundary would then move
for the same confounded reason proportionality failed in V5.1.

## H27 — shared scalars are individually cheaper, and it is a mechanism

V5.0 measured `D*_shared ~ 3.9` bits/scalar against `D*_private ~ 5.0`.
PREDICTION: this gap is not a selection artifact. Specifically, promoted
abstractions have lower effective functional rank than private residuals
of matched participant count, and the per-component `D*` gap is
predicted by that spectral difference (rank-order correlation across
worlds |r| >= 0.5) rather than by abstraction size or usage count.

Falsified by: no spectral difference; or a spectral difference that does
not track `D*`; or the gap disappearing once participant count is
matched, which would make it a selection effect.

Not registered: any padding/dead-bit manipulation of `D(A)`. Review 44's
objection is accepted -- under the rate-distortion currency this project
now uses, `D*(A + dead bits) = D*(A)`, so padding tests a storage tax
rather than abstraction economics. The V5.1 note proposing it as the
clean proportionality test is superseded.

# H25 protocol amendment and H29 (registered 2026-08-20, reviews 46-47)

## H25 amendment, before any V5.2 world

H25 registered `M* = D*(S)/s_bar_schema` within 15%. Review 47 shows
the protocol as written could not deliver that: re-fitting S at every
M makes both inputs functions of M, so the prediction would use
quantities that depend on what it predicts. The interval is unchanged;
the protocol is now fixed. `D*(S)` and `s_bar_schema` are measured on a
calibration set of M_0 = 4 members with S FROZEN thereafter, written
down before any member is added, and members are added one at a time
without re-fitting. A crossing scored against a re-fit schema (H20b) is
descriptive and does NOT score H25.

## H26 amendment

The four balance gates become three. Promotion rate is removed: it is a
learner response, not a generator property, and gating on it would
discard the outcome where PROMOTE births fewer atoms because the
lower-level representation already absorbs the commonality. That
outcome is now registered as a reading in its own right (H20b outcome
3), not a failure. `D*(A_f)`, `s_bar(A_f)` and behavioral contribution
remain hard preconditions at 10%.

## H29 — abstraction changes coding geometry, decomposed

Registered before the audit runs. On the same residual clusters, with
PROMOTE-rejected clusters of matched size as the control:

    P_0   private residuals as they stood before promotion
    P_1   one functionally fitted shared residual, no further training
    P_2   that shared residual after post-promotion SGD

PREDICTION: `D*(P_2) < D*(P_1) < D*(P_0)`, and the selection term
`D*(P_0 selected) < D*(P_0 rejected)` accounts for less than half of
the measured 5.0 -> 3.9 bits/scalar gap. That is: the gap is mostly
made, not selected.

Falsified by: selection accounting for the majority of the gap; or
`D*(P_2) >= D*(P_1)`, which would mean continued learning does not
restructure the code even though sharing helps.

This is the causal form of H27, which stays as the cheap correlational
audit. The stronger sequel — matched lifetimes with PROMOTE disabled
versus enabled, compared at matched behavioral performance — is NOT
registered here; it waits until the decomposition says which term
dominates.

# S0 protocol, frozen before Stage 1 (2026-08-20, review 48)

Registered before any `p_reuse`, `s_conditional`, or fixed-window
`s_bar(g)` measurement exists. Seven `g=0.5 / N=56 / retained` cells and
one `g=1.0 / N=56` pair survive an aborted batch; they are development
scratch and are NOT the Stage-1 estimate, which runs at a separate
fixed window.

## What S0 is, stated so it cannot drift

S0 is NOT a pure s-only intervention and is not claimed as one. The gain
scales the family primitive's residual scale, so at `g != 1` the
post-gap operator is a SCALED version of the pre-gap one:

    g changes the value/match regime while D(A) remains fixed.

`D(A)` is fixed in the strong sense — the carried tensor is
bit-identical across `g`, so `lambda * D*(A)` is the same number, not a
number within tolerance. That is what H19 needs; the weaker semantic
story ("same function, worth more") is not claimed.

## Registered refusal threshold

    p_reuse(g) = P(retained A is selected | returning task)

PREDICTION and REFUSAL: `p_reuse(g) >= 0.5` at every gain. Below that,
the retained arm has effectively stopped using the abstraction, S0 is
measuring selection collapse rather than payoff, and the gain is
reported UNSCOREABLE rather than folded into the law.

## Registered decomposition

    s_bar(g) ~= p_reuse(g) * s_conditional(g) + residual

with `s_conditional` the mean saving on returning tasks that actually
route to `A`. Three readings, all legitimate for the law because it uses
measured `s_bar`, but distinguishable in mechanism:

    A  s_conditional up, p_reuse flat   the abstraction became more
                                        economically important
    B  p_reuse down                     the scaled target drifted far
                                        enough that routing stopped
                                        trusting A
    C  both                             mixed; report as mixed

## Two-stage protocol, deterministic and committed in advance

STAGE 1 estimates the predictor ONLY, at a fixed window (N=72,
H_R=32) large enough for a stable rate. It does not locate a crossing.

STAGE 2 estimates the crossing from SEPARATE runs. Using one horizon
sweep for both the predictor and the outcome would partially reintroduce
the identity concern that V5.1 exists to rule out.

The Stage-2 grid is a deterministic function of Stage 1, fixed here
before any Stage-2 outcome exists:

    1. measure s_hat(g) at the fixed window
    2. H_hat*(g) = lambda * D*(A) / s_hat(g)
    3. H_low  = largest admissible horizon <= H_hat*(g) - 4
       H_high = smallest admissible horizon >= H_hat*(g) + 4
    4. add interior points at the two horizons nearest H_hat*(g),
       rounded to the N grid (N = H_R + 40, even N only)

## Registered statistic: the dimensionless collapse

    chi = H*_observed * s_bar / (lambda * D(A))

PREDICTION: chi = 1 across every operating point — ranks 1, 2, 4 from
the D-arm and every gain from S0 — with all points falling on the
identity line of observed against predicted threshold. Registered
tolerance: mean |chi - 1| <= 0.15 across operating points, and no single
point outside [0.7, 1.3].

## Retained, not scored here: reuse under drift

`delta(g)` = functional distance between the carried `A` and the scaled
post-gap operator, recorded alongside `s_bar(g)`. S0 incidentally
produces the first reuse-under-drift curve, which is the FORK /
specialization question in V6+. Measured and stored; no prediction is
registered on it in V5.

## S0 amendment at baseline, before any gain data (2026-08-20)

The absolute `p_reuse >= 0.5` registered above FAILS at `g = 1.0` — the
unmodified world — which makes it a specification error, not a result.
Measured on the first paired cell (N=56, world 500): 4 / 16 returning
tasks route to the retired abstraction, while 16 / 16 route to SOME
abstraction, and `s_bar` is a healthy 63.1 against V4R's sealed 61.0.

The threshold was meant to catch "the gain made routing abandon A". A
bound that the baseline already violates cannot detect that. Amended to
the relative form the review offered, fixed now while only `g = 1` data
exists and before any `g != 1` cell is scored:

    REFUSE gain g if  p_reuse(g) < 0.5 * p_reuse(g = 1)

reported alongside the any-abstraction rate and `s_conditional`. The
absolute form is withdrawn and recorded here rather than deleted.

## Two properties of the retention instrument, measured not assumed

Both are inherited from the V4R O4 protocol and apply to its sealed
result as much as to S0. Recorded because they were found by looking.

1. DELETING ONE ABSTRACTION COLLAPSES THE REUSE PATHWAY. The deleted
   arm keeps abstraction 0 live, yet 0 / 16 of its returning tasks adopt
   anything, against 16 / 16 in the retained arm (12 to id 0, 4 to the
   retired id 1). So `C_reacquire` prices the loss of the reuse
   behaviour, not the direct use of one object. Consistent with that,
   the saving is flat across the split: 61.3 nats/use on tasks routed to
   the retired abstraction, 63.7 on tasks routed elsewhere.

2. `D_retain - D_delete = D(A)` IS AN ACCOUNTING CONVENTION, NOT A
   MEASURED DIFFERENCE. Both arms' checkpoints store identical scalar
   counts — 2 abstractions (396 scalars), 57 task residuals (11,286),
   57 task codes (2,052). Retirement is logical; the deleted arm is
   charged as though it need not store `A`, and referencing a live
   abstraction does not reduce a task's stored residual count.

Neither blocks S0, and S0 is unusually robust to both: whatever the
carry convention is, it is IDENTICAL across `g` by construction, so the
s-arm varies only the measured saving. They do bear on how the D-arm's
absolute crossings should be described, and on any future per-object
carry claim.

# S0 STAGE 1 RESULT and the Stage-2 grid it determines (2026-08-20)

Stage 1 measured the PREDICTOR only, at a fixed window N=72 (H_R=32),
10 worlds per gain, both arms, 0 excluded, 0 pre-intervention leaks.
No crossing was located and none is claimed; Stage 2 estimates the
threshold from separate runs.

| g | s_bar (nats/use) | C_reacquire | p_reuse (w500) | s_conditional |
| --- | --- | --- | --- | --- |
| 0.5 | 28.9 |   925 | 0.41 | 27.0 |
| 1.0 | 58.1 | 1,858 | 0.44 | 52.8 |
| 1.5 | 85.2 | 2,725 | 0.44 | 80.2 |

CARRY INVARIANCE: the abstraction checksum is identical in 10/10 cells.
The carry term is the same number across gains, not a number within
tolerance, which is what makes this a clean s-arm.

MONOTONE in g: PASS. s_bar ratio g=1.5/g=0.5 = 2.95 against a gain ratio
of 3.00 — very nearly linear, better than the sub-linear behaviour
expected from the tanh and the mismatch channel.

MECHANISM, against the registered decomposition: reading A. `p_reuse` is
flat (0.41 / 0.44 / 0.44) while `s_conditional` rises (27.0 / 52.8 /
80.2). The gain made the same abstraction more economically important;
it did not make routing abandon it. Reading B (selection collapse) is
excluded, and the relative refusal threshold never fired.

`g=1.0` reproduces the V4R sealed operating point: s_bar 58.1 across 10
worlds (60.1 on world 500) against the sealed 61.0.

## Stage-2 grid, computed by the frozen rule, committed before any Stage-2 outcome

H_hat*(g) = lambda * D(A) / s_hat(g) at the 8-bit carry of 1,098 nats,
then H_low <= H_hat* - 4, H_high >= H_hat* + 4, plus the two nearest
interior even horizons. N = H_R + 40.

| g | s_hat | H_hat* | N grid |
| --- | --- | --- | --- |
| 0.5 | 28.9 | 38.0 | 72, 76, 78, 82 |
| 1.0 | 58.1 | 18.9 | 54, 58, 60, 64 |
| 1.5 | 85.2 | 12.9 | 48, 52, 54, 58 |

PREDICTION: each gain's observed crossing lands within 15% of its
H_hat* above. These are parameter-free — every input was measured at a
window that contains no crossing.

At the D* currency (535 nats) the predicted crossings are 18.5 / 9.2 /
6.3, which the grids above do NOT bracket. The 8-bit currency governs
grid selection, as it did for the D-arm; D* crossings are reported where
a grid happens to bracket them and are otherwise declared unscoreable
rather than interpolated.

## slots=6 protocol robustness, g=1.0, N=72, 10 worlds (2026-08-20)

The registered constant is `operator_slots = 6`; the scored D-arm ran at
12. Both artifact roots were internally consistent at 12, so this is
external protocol robustness, not repair of an invalid experiment.

    slots=12   s_bar 58.1   library 3.3 abstractions   59.0 tasks referencing
    slots= 6   s_bar 44.3   library 2.2 abstractions   46.7 tasks referencing

`D(A)` is unchanged (residual rank 2 = 198 scalars either way), so the
law predicts the crossing moves purely as 1/s_bar: H* 18.9 -> 24.8.

FINDING: the protocol constant is NOT neutral for magnitude. Halving the
slot budget costs 24% of the per-use saving, and it does so by producing
a smaller library (3.3 -> 2.2 abstractions) that fewer tasks reference
(59.0 -> 46.7). The D-arm's absolute crossings are therefore
protocol-dependent and are not transferable between slot budgets.

NOT YET TESTED: whether `H* = lambda D / s_bar` still holds at slots=6.
That needs its own bracketing grid around 24.8, and until it is run the
slots=6 arm establishes that s_bar moves, not that the law survives.
Carry invariance held 10/10 here as well.

## Stage-2 grid: one correction, made before any Stage-2 cell ran

The committed g=0.5 grid began at N=72 (H_R=32). Two reasons to move
that point to N=74 (H_R=34), both applied before running:

  1. The registered rule says `H_low` is the LARGEST admissible horizon
     <= H_hat* - 4. With H_hat* = 38.0 that is 34, not 32; the helper
     script's floor arithmetic emitted the conservative value. N=74
     follows the registered rule more exactly.
  2. N=72 at g=0.5 is the fixed window Stage 1 measured s_bar on. Using
     it again as a Stage-2 outcome point would let one cell serve as
     both predictor and outcome, which is precisely the shared-noise
     path the two-stage split exists to close.

Final Stage-2 grids, unchanged otherwise:

    g=0.5   N 74, 76, 78, 82     (H_R 34, 36, 38, 42)   H_hat* 38.0
    g=1.0   N 54, 58, 60, 64     (H_R 14, 18, 20, 24)   H_hat* 18.9
    g=1.5   N 48, 52, 54, 58     (H_R  8, 12, 14, 18)   H_hat* 12.9

No Stage-2 cell shares a run with Stage 1. 240 cells.

# WHAT CLOSES H19 — frozen 2026-08-20, before g=1.5 was scored

Written while batch 3 was still running and before any g=1.5 cell was
read. Not to be modified after that point lands.

## The claim, stated so it admits what actually happened

NOT "we independently manipulate D and s". That is false and the
project has already paid once for a claim of that shape.

    The D-arm manipulates abstraction CAPACITY, jointly changing
    storage cost and per-use utility. The S-arm holds the stored
    abstraction EXACTLY fixed — bit-identical tensors — while
    manipulating its post-return utility regime. Across both
    interventions the measured threshold is predicted by
    C_carry / s_bar.

The invariant is neither `H* ~ D` (falsified in V5.1 at 46.8% error)
nor `H* ~ 1/g`. It is

    H* = C_carry / (expected saving per future use).

## H19 PASSES iff all of the following hold on the g=1.5 grid

1. Routing validity: `p_reuse(1.5) >= 0.5 * p_reuse(1.0)`.
2. The predicted crossing 12.9 is bracketed by the grid (H_R 8, 12, 14,
   18) with >= 4 returning tasks on both sides.
3. Observed-vs-predicted relative error < 0.25, the registered H19
   falsifier. The tighter Stage-2 registration of 15% is reported
   separately; missing 15% while meeting 25% is a PASS with the miss
   stated, not a quiet pass.
4. The S-arm delivers >= 1.5x variation in s_bar across gains. (Already
   satisfied at 2.95x from Stage 1; restated so it is part of the
   criterion rather than an assumption.)
5. Zero post-gap births, zero pre-intervention leaks, in every scored
   cell.
6. No off-grid interpolation. A crossing outside the grid is refused,
   not extrapolated.
7. The slots=6 pairing stays a SEPARATE robustness debt. It is not
   evidence for or against the s-arm verdict, and H19 does not borrow
   its result either way.

If all seven hold: H19 PASS, and the rung moves off partial P1 + P3.
The claim licensed is then, within this testbed:

    The lifetime over which a reusable computation is worth retaining
    is quantitatively determined by its representation cost divided by
    its realized per-use saving.

## Why this matters beyond RETAIN

The decision rule is not "is this abstraction big?" nor "is this
abstraction useful?" — neither is sufficient. It is "how many future
uses are required to amortize what this representation costs?" A small
abstraction of little use may deserve deletion; a large one with a large
per-use benefit may deserve retention.

The same form is what H25 and V6 are registered against, which is why
H19 is foundational rather than a local threshold:

    atom birth      N_uses      * s_bar_A > D(A)
    atom retention  H_R         * s_bar_A > D(A)      <- H19
    schema birth    M           * s_bar_S > D(S)      <- H25
    macro birth     N_programs  * s_bar_M > D(M)      <- V6

# H19 VERDICT: PASS (2026-08-20), scored against the criterion frozen above

Stage 2 ran 240 cells, 3 gains x 4 horizons x 10 worlds x 2 arms, zero
failures, zero post-gap births, zero pre-intervention leaks.

| operating point | D(A) | s_bar | carry | H* predicted | H* observed | err | chi |
| --- | --- | --- | --- | --- | --- | --- | --- |
| D-arm rank 1 |  99 | 36.8 |   549 | 14.9 | 15.2 | 2.0% | 1.019 |
| D-arm rank 2 | 198 | 61.0 | 1,098 | 18.0 | 18.0 | 0.0% | 1.000 |
| D-arm rank 4 | 396 | 68.3 | 2,196 | 32.2 | 32.4 | 0.6% | 1.008 |
| S-arm g=0.5  | 198 | 28.9 | 1,098 | 38.0 | 38.7 | 1.8% | 1.019 |
| S-arm g=1.0  | 198 | 58.1 | 1,098 | 18.9 | 19.2 | 1.6% | 1.016 |
| S-arm g=1.5  | 198 | 85.2 | 1,098 | 12.9 | 13.0 | 0.8% | 1.009 |

    mean |chi - 1| = 0.012   (registered <= 0.15)
    chi range      = [1.000, 1.019]   (registered inside [0.7, 1.3])

## The seven frozen conditions

1. Routing validity. PASS, and more strongly than required: p_reuse is
   IDENTICAL between g=1.0 and g=1.5 in every world inspected
   (0.22/0.22, 0.00/0.00, 1.00/1.00 at the common N=58). The gain moved
   payoff without touching selection.
2. Bracketing. PASS. 12.9 sits inside H_R {8, 12, 14, 18} with 4.9 and
   5.1 returning tasks on either side.
3. Relative error < 0.25. PASS at 0.6%, and also inside the tighter
   Stage-2 registration of 15%. No miss to report.
4. s_bar variation >= 1.5x. PASS at 2.95x.
5. Zero post-gap births, zero leaks. PASS, 240/240 cells.
6. No off-grid interpolation. PASS; every crossing is interior to its
   own grid.
7. slots=6 stays a separate robustness debt. Honoured; the verdict
   borrows nothing from it in either direction.

## What is licensed, and what is not

LICENSED, within this testbed:

    The lifetime over which a reusable computation is worth retaining is
    quantitatively determined by its representation cost divided by its
    realized per-use saving.

The D-arm manipulates abstraction CAPACITY, moving storage cost and
per-use utility together. The S-arm holds the stored abstraction
bit-identical and moves only its post-return utility regime. Across both
interventions the threshold is predicted by C_carry / s_bar. Neither
`H* ~ D` (falsified, 46.8%) nor `H* ~ 1/g` is the law; the ratio is.

NOT LICENSED, stated so the result is not over-read:

  * SIX POINTS ON A LINE, NOT A 3x3 GRID. Every S-arm point shares
    D(A) = 198, so all cost-axis spread comes from the D-arm. A crossed
    design (each gain at each rank) is not run.
  * ONE CURRENCY. Every crossing is priced at the 8-bit proxy. At D*
    the predicted gain crossings are 18.5 / 9.2 / 6.3, which these grids
    do not bracket, so the law is confirmed in one currency and untested
    in the other.
  * ONE PROTOCOL POINT. All of it is slots=12, rank 2 for the S-arm,
    worlds 500-509, one dormancy geometry. slots=6 changes s_bar by 24%
    and its crossing is unmeasured.
  * DEVELOPMENT, NOT CONFIRMATORY. Worlds 500-509 are contaminated V5
    development seeds. Nothing here is sealed, and 600-629 remain
    untouched.
  * The instrument's two known properties still hold: deleting one
    abstraction collapses the reuse pathway, and D_retain - D_delete =
    D(A) is an accounting convention. Both are identical across gains,
    which is why the S-arm is unaffected, but both bear on the absolute
    numbers.

# H20a / H25 / H26 FIRST RESULT — the amortization law one level up (2026-08-20)

Exogenous atoms, schema fitted on M_0 = 4 and FROZEN, every piece coded
to the same distortion budget. F=12, K=2, worlds 0-2, probe 256.
Offline; no learner, no lifetimes.

| r_meta | s_bar_schema | M* predicted | M* observed | matched-budget winner |
| --- | --- | --- | --- | --- |
| 0.00 |  -33 |  inf | none | COMPRESS |
| 0.50 |   -9 |  inf | none | COMPRESS |
| 0.70 |   24 | 39.7 | none (M* unreachable at F=12) | FACTORIZE |
| 0.90 |  103 |  8.0 | 7.5 | FACTORIZE |
| 0.95 |  157 |  5.1 | 5.7 | FACTORIZE |
| 1.00 |  495 |  1.6 | 2.0 | FACTORIZE |

## H26 — dM*/dr_meta < 0: SUPPORTED

M* falls monotonically from unreachable through 39.7, 8.0, 5.1 to 1.6.
The more related the abstractions, the fewer members are needed before
naming the family. The COMPRESS -> FACTORIZE boundary sits between
r_meta 0.5 and 0.7, and the structureless control behaves: at r_meta = 0
the schema has NEGATIVE per-member saving and never pays, which is the
V4R result reproduced as the low-relatedness limit of a knob.

## H25 — the frozen-schema point prediction: 2 PASS, 1 MISS, 3 not applicable

    r_meta 0.90   observed 7.5 vs predicted 8.0    6.4%   PASS
    r_meta 0.95   observed 5.7 vs predicted 5.1   10.1%   PASS
    r_meta 1.00   observed 2.0 vs predicted 1.6   25.7%   MISS

The miss is reported as a miss. It is also, on inspection, at the edge
of what the metric can resolve: observed M is an INTEGER, so with a
predicted 1.6 the attainable values are 1 and 2 and the finest possible
relative error is 25%. ceil(1.6) = 2 is exactly what was observed, so
the law is consistent with the data at that point while the registered
15% criterion is not attainable there.

REGISTERED FOR NEXT TIME, not applied retroactively: at small M* the
criterion should be `observed == ceil(predicted)` or
`|observed - predicted| <= 1`, whichever is stated in advance. The 15%
relative form is only meaningful for M* >~ 7. The r_meta 0.90 and 0.95
cells satisfy both forms.

Also recorded: at r_meta = 0.90 only 2/3 worlds produced a crossing
within the 8 unseen members available; the third needs F > 12.

## What this does and does not establish

DOES: a schema over abstractions has an economic region; it is entered
by relatedness, not by scale alone; and its crossing is predicted by
`D*(S) / s_bar_schema` measured on a frozen schema before the members
are counted. That is the same ratio form H19 just confirmed one level
down, which is the first evidence for the recursive reading.

DOES NOT: say anything about whether PROMOTE reaches this region. These
are exogenous atoms by design (D16). H20b is the separate experiment,
and outcome 3 there — the learner collapsing meta-structure into fewer
atoms rather than forming a schema — remains a live and interesting
possibility.

## H20b first reading: PROMOTE does not deliver M ~ F (2026-08-20)

Cheap-first slice, F=4, m=16, K=2, N=72, worlds 0-2, learned library,
sleeps 16/24/32/48/64.

    r_meta = 0.0    realized M = 5, 6, 7   mean 6.0
    r_meta = 1.0    realized M = 7, 9, 5   mean 7.0

Against the three registered outcomes, this is none of them cleanly.
Outcome 3 (the learner collapsing meta-structure into fewer atoms) does
NOT occur: M does not fall as relatedness rises, it is flat to slightly
higher. Nor is it outcome 1 or 2 as stated, because those assume the
learner "produces ~F atoms" and it produces MORE — 1.5 to 1.75x F.

So the premise carried over from review 44, that F explicit recurring
families make PROMOTE yield M ~ F, is NOT satisfied at this operating
point. The learner fragments each family across several abstractions.
n = 3 worlds and the spread is wide (5 to 9), so this is a direction,
not an estimate.

CONSEQUENCE FOR G2, recorded before the accounting is built: a schema
fitted over the LEARNED library would be fitting over fragments of
families rather than over one object per family. That is not a reason
to skip H20b — it may be the most interesting thing about it — but it
does mean H20b's G2 is not the same measurement as H20a's, and the two
must not be reported as one number.

## Why H20b's G2 is not yet run, stated rather than left implicit

A learned abstraction is a flat 198-vector of (u, v, b) over three
steps. Fitting a schema to those vectors is parameter-space fitting,
which is exactly the gauge-sensitive move this project forbids: two
abstractions computing the same function can have unrelated parameter
vectors, and a schema that "captures" them may be capturing coordinates.
H20a avoided this because the teacher's family operators share hidden
features by construction, so a mixture of U matrices IS a mixture of
functions. The learned atoms have no such shared frame.

A correct H20b G2 therefore needs a functional accounting: fit the
schema on probe-set effects, and charge bits for what must be stored to
reproduce those effects to the matched budget. That is a real piece of
design, and V4.2 is the standing lesson about what happens when a
sharing claim is scored with the convenient accounting instead of the
matched-budget one.

## H20b G2 RESULT: the schema economy exists, the learner does not reach it

Cheap-first slice, F=4, N=72, worlds 0-2, learned libraries. Schema
fitted in EFFECT space (gauge-free) and charged in PARAMETER space, with
uncovered members paid at full private price so no leftover code is
invented in FACTORIZE's favour.

    r_meta = 0.0   FACTORIZE wins 0/3 worlds   3,157 vs 1,630 bits
    r_meta = 1.0   FACTORIZE wins 0/3 worlds   3,814 vs 2,258 bits

G2 FAILS, 0/6. And the reason is not the bit accounting — the schema
covers 0% of unseen atoms at BOTH relatedness levels, which was checked
against the vacuous-guard failure mode before being reported:

    unexplained fraction of a held-out atom's effect variance
        r_meta = 0.0   0.909
        r_meta = 1.0   0.873

So learned abstractions do NOT lie in a shared low-dimensional
functional family, even at r_meta = 1.0 where the TEACHER's family
operators lie in one perfectly (R_LOO = 1.000, H20a). The absolute
residual is only ~5x the distortion budget, so a looser budget would
flip the binary "covered" flag; the 87-91% unexplained fraction is what
carries the result and it is not budget-sensitive.

## Why this is the result the H20a/H20b split was built to produce

Read together with the realized-M reading, the picture is specific:

    H20a   over TEACHER family operators, a schema pays, and its
           crossing is predicted by D*(S)/s_bar_schema (H25 passes at
           r_meta 0.90 and 0.95, H26 monotone)
    H20b   over the LEARNED library, PROMOTE produces 1.5-1.75x more
           atoms than families, and those atoms share almost none of
           the family's functional structure, so no schema pays

The representation class is not the problem; the promoter is. Had H20
been run only on the learned library — the design before review 46 and
47 — this would have read as "higher-order factorization does not pay"
and closed the question. The exogenous-atom arm is what makes the two
distinguishable, and D16 is vindicated.

REGISTERED READING, before any follow-up: this is n=3 worlds at one
operating point (F=4, K=2, M_0=3, slots=12). It is a direction. The
obvious next question is whether PROMOTE can be made to produce
family-aligned atoms at all — which is a question about the promoter's
clustering, not about schemas — and that is not a V5.2 rung as
currently written.

## H21 PROSPECTIVE SCHEMA REUSE: PASS at r_meta 1.0, FAIL at 0.9 and 0.0

Leave-one-family-out on teacher operators, F=8, K=2, worlds 0-2, target
held-out functional MSE 1e-3.

    r_meta   examples to target: schema / independent   verdict
      0.0    never (floor 8.4e-3) / 8                   FAIL
      0.9    never (floor 1.21e-3) / 8                  FAIL
      1.0    1 / 8                                      PASS

At r_meta = 1.0 a frozen schema acquires an unseen family member from a
SINGLE example, against 8 for independent acquisition, and retains 2
arguments against 128 operator scalars. Both halves of the registered
falsifier are satisfied.

The two failures are informative rather than surprising, and they are
the falsifier working as written ("a win on loss at extra bits is
capacity"): at r_meta < 1 a rank-2 schema cannot express a member that
is only partly in the subspace, so its error PLATEAUS above the target
(1.21e-3 at r_meta 0.9) no matter how many examples arrive. That is a
capacity limit of the schema, not a sample-efficiency loss.

TWO CAVEATS, recorded with the result:

1. The independent baseline here is unrealistically strong. Hidden
   features are shared and known, so acquiring the operator is an
   exactly-determined linear solve that hits machine precision the
   moment support reaches 8 (128 unknowns, 16 outputs per example). A
   learner that must discover its own features would need far more.
   The 1-vs-8 win at r_meta = 1.0 is therefore a LOWER BOUND on the
   schema's advantage, and the r_meta < 1 failures are measured against
   a baseline no real learner attains.
2. The registered target is a fixed absolute MSE. A target above the
   schema's expressible floor would flip r_meta 0.9 to a pass on
   samples. Not done here, because changing a threshold after seeing
   where the floor lies is precisely what this project forbids. The
   honest follow-up is a schema+leftover arm at matched bits, which is
   registered as the H20a ladder and not yet run prospectively.

## H27 VERDICT: the D* gap is real, the spectral mechanism is FALSIFIED

16 frozen artifacts, shared abstractions against an equally sized
sample of private residuals, matched participant count.

    mean D* gap (private - shared)     +0.253 bits/scalar
    mean spectral gap (private - shared)  -0.157
    rank correlation of the two gaps      -0.009   (registered |r| >= 0.5)

Both halves of the registered prediction fail, and they fail in
different ways:

1. DIRECTION. H27 predicted promoted abstractions would have LOWER
   effective functional rank — faster spectral decay — than private
   residuals. Observed the OPPOSITE: shared objects run at
   sigma_2/sigma_1 ~ 0.70 against ~0.54 for private ones. A shared
   abstraction uses MORE of its available functional dimension, not
   less. "Effective-dimensionality reduction" is out as the mechanism.
2. RELATIONSHIP. The registered link between the two gaps is absent:
   rank correlation -0.009 against a required |r| >= 0.5. Whatever
   makes shared scalars cheaper, it is not tracked by how many
   functional directions the object uses.

WHAT SURVIVES. The sign of the D* gap itself: private residuals cost
more per scalar than shared abstractions, reproducing the direction of
V5.0's 5.0-vs-3.9 headline on a different probe and budget (the
magnitude here is smaller, +0.25, and the two are not directly
comparable). So the phenomenon is real and one of its four candidate
explanations is now eliminated. Noise purification, the PROMOTE
selection effect, and representation restructuring remain live, and
they are exactly the three H29 was designed to separate.

This is the third time in this project a registered prediction has
failed while the phenomenon behind it survived (H5b, H19(a), now H27).
The pattern is worth naming: a mechanism guess attached to a real
measurement is the cheapest thing to get wrong and the most useful
thing to have registered.

## H29 BLOCKED by a provenance gap, not by cost

The P_0 / P_1 / P_2 decomposition needs the same cluster at three
moments. A finished lifecycle artifact holds P_2 (the trained shared
abstraction) and the surviving private residuals, but NOT P_0 — the
residuals as they stood at the sleep that promoted them. Nothing
checkpoints them there.

This is the same class of defect as the missing `task_reference` table
that once voided a coding audit and forced a 30-world re-run. Fixing it
is a one-field change to the promoting learner's sleep path: record the
member residuals it consumed. H29 is not attempted until then, and no
approximation is substituted.

# SEALED BLOCK, C2 (schema crossing) — seeds 600-629 opened 2026-08-20

Scored against `V5_CONFIRMATION_PLAN.md`, frozen at 1ed227d and hashed
into `tools/check_prereg.py` before these worlds were generated.

| r_meta | predicted M* | worlds with a crossing | within 15% | observed == ceil(pred) |
| --- | --- | --- | --- | --- |
| 0.00 | inf | 0/30 | — | — |
| 0.50 | inf | 0/30 | — | — |
| 0.70 | inf | 0/30 | — | — |
| 0.90 | 20.2 | 14/30 | 11 | 10 |
| 0.95 |  6.5 | 26/30 | 19 | 20 |
| 1.00 |  1.7 | 30/30 | 13 | **30** |

## Verdicts

MONOTONE M*(r_meta): PASS. inf, inf, inf, 20.2, 6.5, 1.7.

r_meta = 0 NEVER PAYS: PASS. Negative per-member saving in every world;
the V4R negative reproduced as the low-relatedness limit of a knob.

r_meta = 1.0 UNDER THE REGISTERED CEIL CRITERION: PASS, 30/30. The plan
excluded this point from the 15% test in advance, because integer M
cannot resolve 15% at a predicted 1.7, and specified
`observed == ceil(predicted)` instead. It is exact in every world.

r_meta in {0.90, 0.95} AT 15%: **AMBIGUOUS AS REGISTERED, and reported
as such.** The plan says "within 15% ... in >= 4 of 6 sealed cells" and
does not say what the denominator is when a world produces no
observable crossing:

    of worlds that CROSSED     r=0.90  11/14 = 79%   r=0.95  19/26 = 73%
    of ALL worlds              r=0.90  11/30 = 37%   r=0.95  19/30 = 63%

On the first denominator both clear 4/6 = 67% and C2 passes. On the
second both fall short and C2 fails. I will not pick the flattering
reading of my own plan after seeing the numbers, so C2's 15% clause is
recorded as UNRESOLVED, with both figures reported and the cause named:

REACHABILITY, not a mechanism failure. At F = 12 with a calibration set
of 4 there are only 8 unseen members, so any world whose M* exceeds 8
cannot show a crossing however well the law holds. Sealed r=0.90
predicted M* = 20.2 on average — well past 8 — which is why 16 of 30
worlds are silent there rather than wrong. Development did not hit this
because its r=0.90 predicted 8.0, right at the edge.

REGISTERED FOR ANY REPLICATION, not applied retroactively: the
denominator must be stated with the threshold, and F must satisfy
F - M_0 > M* at the r_meta being tested. The clean rerun is F = 32 at
r_meta 0.90, which is a generator change and a new fingerprint.

## What C2 establishes despite the unresolved clause

The three unambiguous predictions all pass — monotonicity, the r=0
negative, and the ceil criterion at r=1.0 in 30/30 worlds. Where a
crossing was observable at all, roughly three quarters of worlds landed
within 15% of a prediction made from a frozen schema before the members
were counted. The recursive form
`M* = D*(S) / s_bar_schema` survives its first out-of-sample test; the
part that failed is my specification of how to count it.

## H29 UNBLOCKED, and one of its three terms is structurally zero

The provenance gap is fixed: `LifecycleLibraryLearner` now overrides
`sleep` to snapshot, per promotion, the member task ids and their
residuals AS THEY STOOD BEFORE the promotion consumed them (P_0), plus
the abstraction as born (P_1). The frozen V3 learner is untouched — the
override lives in the subclass and changes no decision, only
bookkeeping. Two tests pin it.

Building it surfaced something the registered prediction assumed away.
H29 reads

    D*(P_0 selected) < D*(P_0 rejected)   ->  SELECTION
    D*(P_1) < D*(P_0)                     ->  PURIFICATION
    D*(P_2) < D*(P_1)                     ->  RESTRUCTURING

but promoted abstractions are created with `requires_grad=False` and
appear in no optimizer group, so they NEVER change after birth:

    P_2 == P_1, identically, in this learner.

The restructuring term is therefore not small or hard to measure — it is
structurally zero, and no run of this architecture can produce evidence
for or against it. That also eliminates a second of the four candidate
mechanisms for the D* gap: "representation restructuring of the shared
object by continued learning" cannot be the explanation, because the
shared object does no continued learning. Combined with H27 eliminating
effective-dimension reduction, two of four are now out and the live
candidates are NOISE PURIFICATION and the PROMOTE SELECTION EFFECT —
which are exactly the two terms the snapshot makes measurable.

A caveat against over-reading: the SYSTEM still restructures around a
frozen abstraction, because task residuals and routes keep adapting to
it. What is ruled out is restructuring OF the shared object, which is
what H29 registered. A version of the claim about the surrounding
representation is a different hypothesis and is not registered here.

Existing artifacts predate the snapshot and cannot be rescored; H29
needs fresh runs, which is the honest cost of having found the gap late.

# SEALED C1 STAGE 1, and the Stage-2 grid it fixes (2026-08-20)

Seeds 600-609, fixed window N=72 (H_R=32), 60 cells, 0 failures,
0 post-gap births, 0 pre-intervention leaks. The predictor only; no
crossing is located here and none is claimed.

| g | s_bar sealed | s_bar development | carry invariance |
| --- | --- | --- | --- |
| 0.5 | 26.6 | 28.9 | identical 10/10 |
| 1.0 | 57.3 | 58.1 | identical 10/10 |
| 1.5 | 84.3 | 85.2 | identical 10/10 |

s_bar monotone in g: PASS. The sealed worlds reproduce the development
per-use savings to within 8% at every gain, which is itself a
replication of the S0 intervention on untouched seeds.

## Stage-2 grid, deterministic from Stage 1, committed before any Stage-2 cell runs

H_hat*(g) = lambda * D(A) / s_hat(g) at the 8-bit carry of 1,098 nats;
H_low <= H_hat* - 4, H_high >= H_hat* + 4, plus the two nearest interior
even horizons. N = H_R + 40.

| g | s_hat | H_hat* | H_R grid | N grid |
| --- | --- | --- | --- | --- |
| 0.5 | 26.6 | 41.3 | 36, 40, 42, 46 | 76, 80, 82, 86 |
| 1.0 | 57.3 | 19.1 | 14, 18, 20, 24 | 54, 58, 60, 64 |
| 1.5 | 84.3 | 13.0 |  8, 12, 14, 18 | 48, 52, 54, 58 |

PREDICTION (C1, as frozen in V5_CONFIRMATION_PLAN.md): each gain's
observed crossing lands so that chi = H*_observed * s_bar / (lambda D)
has mean |chi - 1| <= 0.15 across operating points, with no point
outside [0.7, 1.3]. Every input above was measured on runs that contain
no crossing, and no Stage-2 cell shares a run with Stage 1.

240 cells. Report: `reports/v5_sealed_c1_stage2_grid.json`.

## Sealed C1, first crossing (g=0.5), scored 2026-08-20

Grid committed before the batch ran; predictor from Stage 1's separate
fixed-window runs. 80 cells, 0 failures, all 10 worlds contributing at
every horizon.

| H_R | n | C_reacquire | V_retain |
| --- | --- | --- | --- |
| 36 | 10 |   941 | -157 |
| 40 | 10 | 1,042 |  -56 |
| 42 | 10 | 1,081 |  -17 |
| 46 | 10 | 1,204 | +106 |

    observed H* 42.5   predicted 41.3   error 3.0%   chi 1.031

Monotone in H_R with a single sign change. Inside the registered
[0.7, 1.3] and inside the tighter 15%. One of three C1 points; the
verdict waits on g=1.0 (predicted 19.1) and g=1.5 (predicted 13.0),
which are queued.

# SEALED C1 VERDICT: PASS (2026-08-20)

Seeds 600-609, two-stage, 300 cells total (60 Stage 1 + 240 Stage 2),
zero failures, zero post-gap births, zero pre-intervention leaks, every
crossing interior to its own grid.

| g | s_bar | H* predicted | H* observed | error | chi |
| --- | --- | --- | --- | --- | --- |
| 0.5 | 26.6 | 41.3 | 42.5 | 3.0% | 1.031 |
| 1.0 | 57.3 | 19.1 | 18.9 | 0.8% | 0.989 |
| 1.5 | 84.3 | 13.0 | 12.9 | 0.5% | 0.993 |

    mean |chi - 1| = 0.016   (registered <= 0.15)
    chi range      = [0.989, 1.031]   (registered inside [0.7, 1.3])

Every protocol condition the plan made mandatory held: the predictor was
measured at a fixed window containing no crossing; the Stage-2 grid was
a deterministic function of Stage 1 and committed before any Stage-2
cell ran; carry invariance was verified by checksum rather than
tolerance; no cell served as both predictor and outcome.

The crossing moves by a factor of 3.3 across the sweep (42.5 to 12.9)
while the carried abstraction is bit-identical in every arm. Nothing
about the three predictions was fitted to the data that tested them.

## What the sealed block licenses

    Within this testbed, the lifetime over which a reusable computation
    is worth retaining is quantitatively determined by its
    representation cost divided by its realized per-use saving.

Stated to admit what each arm did: the development D-arm manipulated
abstraction CAPACITY, moving cost and utility together; the S-arm here
holds the stored abstraction exactly fixed and moves only its
post-return utility regime. Across both, the threshold is predicted by
C_carry / s_bar. It is not `H* ~ D` (falsified at 46.8% in V5.1) and not
`H* ~ 1/g`.

## Scope, unchanged by the pass

Ten sealed worlds at one protocol point (slots=12, rank 2, one dormancy
geometry, 8-bit currency). The D-arm was NOT rerun on sealed seeds, so
the sealed evidence covers the s-arm only; the six-point collapse
reported for H19 remains development plus this. The slots=6 crossing
grid and the D* currency grids remain the named debts they were.

# SEALED C3 and C4 (2026-08-20)

## C3 — the learned library does not realize the schema economy: PASS, 3/3 clauses

12 sealed lifetimes, seeds 600-605, r_meta 0 and 1, F=4.

    FACTORIZE fails vs matched-budget COMPRESS   0/6 wins at BOTH r_meta
                                                 (registered: fails >= 5/6)
    unexplained fraction at r_meta = 1.0         0.921
                                                 (registered: > 0.6)
    realized M > F                               12/12 cells, mean 7.2 and
                                                 7.7 against F = 4
                                                 (registered: >= 4/6)

Every clause replicates, and the unexplained fraction is HIGHER on
sealed worlds (0.921) than in development (0.873). The negative is a
real property of the promoter, not a development artifact.

## C4 — the coding-geometry mechanism: MIXED, and one clause FAILS

    D* gap positive (private costs more)   6/12 cells   registered >= 5/6
                                                        -> FAIL
    shared shows FASTER spectral decay     0/12 cells   registered: should
                                                        not -> PASS
    rank correlation of the two gaps       +0.888       registered within
                                                        [-0.5, 0.5] -> FAIL

Two of three clauses miss, in opposite directions, and both are
reported rather than reconciled.

THE SIGN CLAUSE FAILS. Private residuals cost more per scalar than
shared abstractions in only 6 of 12 sealed cells — a coin flip. The
mean gap is +0.087 bits/scalar, down from +0.253 in development and far
below V5.0's headline 1.1. So the D* gap that motivated H27 does NOT
survive as a per-world regularity at this operating point. V5.0's
measurement stands on its own worlds and accounting; what fails is the
generalization I registered from it.

THE CORRELATION CLAUSE FAILS IN THE INTERESTING DIRECTION. Development
found no relationship between the D* gap and the spectral gap
(-0.009), and I registered that it would stay absent. On 12 homogeneous
sealed artifacts the rank correlation is +0.888. So there IS a
relationship between how much cheaper a shared object is and how its
functional spectrum compares to a private one — the opposite of what
the development null suggested.

WHAT SURVIVES CLEANLY. Shared abstractions never show faster spectral
decay: 0/12 cells, and 0/16 in development. H27's original direction is
falsified twice over, on separate worlds. Shared objects consistently
use MORE of their functional dimension, not less.

READING, registered before any follow-up: H27's mechanism question is
now in worse shape than a clean negative. The phenomenon it was
explaining (a robust per-scalar D* gap) is itself unstable across
worlds at this operating point, while a relationship the development
data said was absent appears strongly in the sealed data. Both point at
the same methodological fact -- 16 development artifacts pooled across
two different roots were too heterogeneous to estimate either quantity.
The honest next step is not another mechanism guess but a
properly powered measurement of whether the D* gap exists per-world at
all, which V5.0's aggregate never established.

# D* CURRENCY GRIDS: two of three viable, committed before running (2026-08-20)

At the frontier carry (3.9 bits/scalar x 198 scalars = 535 nats) the
predicted crossings sit at roughly half the 8-bit ones, so each gain
needs its own grid. Derived by the same frozen rule from the SEALED
Stage-1 s_bar values, and committed here before any cell runs:

| g | s_bar | H* at D* | H_R grid | N grid | status |
| --- | --- | --- | --- | --- | --- |
| 0.5 | 26.6 | 20.1 | 16, 20, 22, 26 | 56, 60, 62, 66 | viable |
| 1.0 | 57.3 |  9.3 |  4,  8, 10, 14 | 44, 48, 50, 54 | viable |
| 1.5 | 84.3 |  6.3 |  2,  6,  8, 12 | 42, 46, 48, 52 | **NOT VIABLE** |

g = 1.5 IS UNREACHABLE AT THIS GEOMETRY, and that is a structural fact
rather than a budget choice. Bracketing 6.3 by four returning tasks
requires a low point at H_R = 2, and the promotion protocol's
`minimum_cluster = 3` means a two-task return window cannot be scored at
all. Measuring the D* crossing at high gain would need a different
dormancy geometry — an earlier gap, so more tasks remain after it —
which is a different world and a new fingerprint, not a re-scoring.

PREDICTION for the two viable gains: the observed crossing lands within
15% of the D* prediction, i.e. chi computed at the frontier carry stays
inside [0.7, 1.3]. If it does, the law is currency-independent and the
8-bit result is not an artifact of the proxy. If the D* crossings miss
while the 8-bit ones hit, then `lambda D(A)` is doing work that the
frontier accounting does not reproduce, and P2 of H19's registered
partials ("the law is currency-dependent") is the reading.

# FRAGMENTATION AUDIT (review 48, Hypothesis A): REJECTED

Sealed C3 artifacts, 12 cells. Unexplained fraction of a TEACHER family
operator by the best k-subset of the learned library, measured on the
state distribution the operator actually acts on:

    condition   atoms   F     k=1     k=2     k=3
    r0            7.2   4   0.938   0.926   0.923
    r100          7.7   4   0.935   0.918   0.911

Fragmentation predicts k=1 poor and k=2 or 3 good. Observed: k=3 barely
improves on k=1 (drop 0.015 and 0.025) and all of it stays above 0.91.
One family is NOT split across several promoted atoms. M > F is not
oversegmentation.

INSTRUMENT NOTE, recorded because it nearly produced a wrong number.
The first run probed at N(0, I) and reported 0.98 unexplained at every
k. The family primitive fires at the LAST program step, so its input is
the state after two base-primitive steps — a distribution neither object
acts on at the origin. Probing at the operating distribution moved the
figure to 0.92-0.94. The conclusion is unchanged, but the first version
was measuring the wrong thing and would have overstated the effect.

## What this does NOT settle, and why the next test is global

A promoted abstraction is a RESIDUAL on top of the learner's own shared
basis, which already models much of the computation. So it should not be
expected to equal the teacher's family operator even in principle — it
should equal whatever the basis leaves over. This audit therefore
rejects Hypothesis A but cannot separate:

    B  the learner found a DIFFERENT, equally economical basis, and the
       teacher's decomposition is simply not the one it uses
    C  promotion preserved the computation but in per-object coordinates
       a plain schema cannot see (the H28 reading)
    D  PROMOTE's objective is myopic and its objects are locally
       economical but globally poor building blocks

Distinguishing them needs the GLOBAL comparison review 48 names:
`D*(L_learned) + D*(programs | L_learned)` against the teacher-aligned
representation at matched behaviour. If the learner's library is equally
cheap overall, B is right and there is nothing to fix at the task level
— the cost is in future extensibility. If it is dearer, PROMOTE is
leaving description on the table and REFACTOR has something to do.

Registered before that test runs: I expect B. The learner's basis is
fitted to its own residual structure and there is no gradient pressure
anywhere in V3's PROMOTE toward the teacher's decomposition, so
recovering it would be a coincidence rather than a consequence.

# WHOLE-LIBRARY ECONOMY, FIRST ATTEMPT: INVALID INSTRUMENT, RESULT RETRACTED

The run produced learner/teacher cost ratios of 14-17x, 0/6 worlds to
the learner at both r_meta, which would read as B3 — "PROMOTE leaves
enormous compression on the table". That reading is WITHDRAWN. The
instrument is rigged and the number means nothing.

THE FLAW. I defined each task's target as the innovation it needs at the
family step, and took that from the world as
`residual_effect(teacher_operator, z)`. But that target IS the
teacher-aligned library's own object, so its residual is identically
zero and its per-task cost collapses to a reference index, while the
learner has to code a large leftover against a target defined in the
other side's terms. The comparison asks "how well does each library
reproduce the teacher's operators", which is teacher recovery — the
exact question review 48 said to stop asking, and which the
fragmentation audit already answered.

A 16x gap should have been the tell. No representation that solves the
same tasks to the same behaviour is sixteen times dearer; a ratio that
large means the two sides were not being asked the same question.

WHAT A VALID VERSION NEEDS. The target must be the task's own required
BEHAVIOUR — its held-out outputs — not either library's internal
object. Each library is then charged for reproducing that behaviour to
a matched tolerance:

    J_rep(L) = D*(L) + D*(per-task state | L) + L_behaviour(holdout)

with the teacher-aligned arm REFIT to the tasks rather than handed the
answer: its operators are a proposed library like any other, and its
per-task residuals must be fitted under the same budget the learner's
were. Only then are both sides solving the same problem with different
vocabularies.

Registered before the rebuild, unchanged from before: I still expect B
(roughly tied). Nothing in the flawed run bears on that either way.

STANDING LESSON, and the third time this class of error has appeared in
this project (V4.1's tolerance, the raw-ablation counterfactual, now
this): when one arm of a comparison is defined in terms of the other
arm's objects, the winner is decided by the definition. Check which side
the TARGET belongs to before reading any ratio.

# slots=6 DEBT CLOSED: the protocol moves the numbers, not the relation

Sealed worlds 600-609, g=1.0, grid N {60, 64, 66, 70}, 80 cells, 0
failures.

| H_R | n | C_reacquire | V_retain |
| --- | --- | --- | --- |
| 20 | 10 |   913 | -185 |
| 24 | 10 | 1,118 |  +20 |
| 26 | 10 | 1,179 |  +81 |
| 30 | 10 | 1,351 | +253 |

    s_bar 45.7   observed H* 23.6   predicted 24.8   error 4.8%
    chi 0.982

Halving the slot budget cuts s_bar 24% (58.1 -> 45.7) through a smaller
library that fewer tasks reference, while D(A) is unchanged at 198
scalars. The law predicted the crossing would move purely as 1/s_bar,
18.9 -> 24.8. It moved to 23.6.

So the protocol constant changes the NUMBERS substantially and leaves
the RELATION intact. Absolute crossings stay protocol-dependent and must
be quoted with their slot budget; the ratio survives the change. This
converts the slots=6 item from a named debt into a seventh operating
point.

## Seven points on the identity line

| point | D(A) | s_bar | H* pred | H* obs | chi |
| --- | --- | --- | --- | --- | --- |
| D-arm rank 1 |  99 | 36.8 | 14.9 | 15.2 | 1.019 |
| D-arm rank 2 | 198 | 61.0 | 18.0 | 18.0 | 1.000 |
| D-arm rank 4 | 396 | 68.3 | 32.2 | 32.4 | 1.008 |
| sealed g=0.5 | 198 | 26.6 | 41.3 | 42.5 | 1.031 |
| sealed g=1.0 | 198 | 57.3 | 19.1 | 18.9 | 0.989 |
| sealed g=1.5 | 198 | 84.3 | 13.0 | 12.9 | 0.993 |
| slots=6      | 198 | 45.7 | 24.8 | 23.6 | 0.982 |

Spanning a 4x range in D(A) and a 3.2x range in s_bar, with mean
|chi - 1| = 0.015. Three of the seven are on sealed seeds.

# H29 RESULT: the structure is mostly gone BEFORE promotion (2026-08-20)

Six fresh lifetimes at r_meta = 1.0 with P_0 snapshots, worlds 600-605.
Leave-one-out subspace capture, matched-count control, isotropic null.

    mean R_meta before promotion (matched count)   0.095
    mean R_meta after promotion                    0.052
    isotropic null                                 0.001

Neither of review 48's two clean readings holds exactly, and the module
refused to pick one. The honest statement is a third thing:

BOTH populations are ~10x above the null, so there IS a trace of shared
structure in the learner's residuals. But both are ~10x BELOW what the
same instrument reports on the teacher's family operators at this
r_meta, where capture is 1.000 by construction. So roughly 90% of the
available meta-structure is already missing in the private residuals,
before PROMOTE runs at all.

Promotion then roughly halves what little remains (0.095 -> 0.052). That
is a real secondary effect and it is in the destructive direction, but
it is not the main story: PROMOTE cannot destroy structure that its
inputs never carried.

## What this does to the REFACTOR hypothesis

Review 48's proposal was that a global sleep oracle might reorganize the
promoted library into a fertile one. This result says the ceiling on
that is low: a refactor of the promoted objects can only recover
structure present in them, and by the time PROMOTE sees its inputs, 90%
is already gone. REFACTOR-after-PROMOTE is repairing the wrong stage.

The question moves UPSTREAM, to what the wake learner encodes. Its
per-task residuals are fitted against a shared basis with no pressure of
any kind toward representing related tasks relatedly; two tasks drawing
on the same family operator can land on residuals that compute the same
thing in unrelated coordinates. That is Hypothesis C (lost canonical
coordinates) relocated one stage earlier than review 48 placed it, and
it makes the cheap-adapter alignment test (test C) the most informative
next measurement: if cheap e_i, d_i recover the family structure from
the PRE-promotion residuals, the information is there and the wake
learner's coordinates are the problem.

## Instrument note, and a near-miss worth recording

Two versions of this scorer reported "no structure before promotion"
for reasons that had nothing to do with the science.

1. The first snapshot read `record.supporting_tasks` from the lineage,
   which the parent syncs AFTER the sleep returns, so it stored zero
   member residuals and the audit reported pre_objects = 0.
2. The corrected snapshot worked, but the scorer then timed out
   silently -- the null does LOO refits over a ~70-object population of
   3,072-wide vectors, thousands of SVDs -- and left a STALE report on
   disk from run 1, which I read as a result.

The second is the more dangerous: a scorer that dies after writing
nothing leaves the previous answer in place, and nothing in the output
says so. Capping the P_0 population at 24 and the null at 10 draws makes
it tractable. Any audit that writes to a fixed path should either write
a run stamp or refuse to read a report older than its inputs.

## H29 INTERPRETATION CORRECTED (review 49): I measured the wrong unit

The entry above says "roughly 90% of the available meta-structure is
already missing in the private residuals, before PROMOTE runs at all",
and then slides into treating that as a statement about the LEARNER.
Those are not the same claim, and only the first is earned.

WHAT IS ESTABLISHED: the learner's RESIDUAL OBJECTS carry little of the
teacher's meta-family geometry before PROMOTE.

WHAT IS NOT: that the learner as a whole has lost it. The wake learner
has more places to put a family than the private residual. A task is
solved as

    shared basis  +  task route  +  private residual

so two tasks drawing on the same teacher family can carry residuals that
look unrelated because the common computation is split differently
between the route and the residual. If so, R_pre = 0.095 does not mean
the structure vanished; it means THE RESIDUAL TENSOR IS THE WRONG
COMPUTATIONAL UNIT to call "the task's innovation" — which is a mistake
this project has made before in a different costume (learner slot
indices vs teacher primitive indices; parameter means vs functions).

The claim that the REFACTOR ceiling is low is therefore also withdrawn
pending the corrected measurement. It follows from the over-claim, not
from the data.

## The measurement that decides it: effective-operator H29

Define, at the step where the family fires and on the on-trajectory
state distribution,

    F_tau(z)   the learner's ACTUAL transformation for task tau —
               basis mixture, route, residual, everything
    F_0(z)     the same with task-specific information nulled, not an
               arbitrary parameter baseline
    I_tau(z)   = F_tau(z) - F_0(z), the effective task-conditioned
               innovation

then run the same leave-one-out capture instrument on {I_tau} instead of
{Delta_tau}, giving R_effective.

REGISTERED FORK, before running it:

    R_effective high (~0.7+)   the information was never lost, only
                               DISTRIBUTED across the wake
                               representation. PROMOTE has been
                               promoting the wrong object, and
                               abstraction boundaries should be found
                               functionally rather than inherited from
                               parameter boundaries.
    R_effective low, cheap
    adapters recover it        coordinate-equivalent computation, at the
                               stage where it originates (H28/Hypothesis
                               C, one stage earlier than review 48 put
                               it).
    R_effective low, local
    adapters fail, one cheap
    GLOBAL rotation Q works    the meta-structure exists at the level of
                               the population, not in individual atoms.
    nothing recovers it        the wake objective does not identify the
                               fertile representation at all, and
                               post-hoc REFACTOR cannot be sufficient.

My expectation, registered: R_effective is materially higher than 0.095
but not high — the route carries some of the family and the residual
carries some, so neither unit alone shows it. That would put the answer
between fork 1 and fork 3 and would make the global-rotation test the
decisive one.

# H29 CORRECTED RESULT: the residual was hiding half of it (2026-08-20)

Effective task-conditioned operator, I_tau = F_tau - F_0 with the route,
the shared reference and the residual all included and task-specific
information nulled by the population mean route. Six worlds, r_meta =
1.0, 24 family tasks each, same LOO instrument.

    mean R_effective            0.190
    mean R_residual (H29)       0.095
    isotropic null              0.003
    teacher operators at r=1    1.000 by construction

Per world: 0.320, 0.314, 0.048, 0.225, 0.141, 0.090 — wide, so the mean
is a direction rather than an estimate.

VERDICT against the registered fork: the MIDDLE branch, which is what I
predicted before running it ("materially higher than 0.095 but not
high"). Measuring the right unit DOUBLES the visible family structure,
so the review is right that the residual tensor was the wrong
computational unit and the earlier 0.095 understated what the learner
holds. And it is still 5x below the teacher's, so the information is not
merely relocated — most of it is genuinely not in the learner's
task-conditioned computation either.

## What this leaves standing

The "90% lost before PROMOTE" claim is now properly retired: the honest
figure is that the learner's effective operators carry about a fifth of
the family geometry the teacher's do, with roughly half of what they
carry invisible in the residuals alone.

Two hypotheses remain live and are now cleanly ordered:

    global rotation   the family may exist at the POPULATION level —
                      one cheap Q over the library/innovations rather
                      than per-object adapters. This is the decisive
                      test, because a basis like B_1 = A_1 + A_2,
                      B_2 = A_1 - A_2 defeats every local adapter while
                      one global reparameterization recovers everything.
    wake objective    nothing in the wake objective rewards representing
                      related tasks relatedly, so SGD is free to pick
                      any member of a large equivalence class of
                      task-solving implementations, most of which
                      destroy cheap higher-order abstraction.

The two are distinguishable: if a cheap global Q lifts R_effective from
0.19 to ~0.8, the structure was there and the coordinates hid it. If no
cheap Q helps, the wake objective never encoded it and post-hoc
refactoring — global or local — cannot be the remedy.

Calibration note, since it cuts the other way as often as not: the
registered expectation was correct here, and the value of registering it
was that "0.190" could otherwise have been told as either a success
(doubled!) or a failure (still 5x short) after the fact.

# POPULATION SPAN: the global-rotation hypothesis is DEAD (2026-08-20)

Review 49's global-rotation idea, made well posed. A global ORTHOGONAL
rotation cannot change leave-one-out capture at all — capture is a
property of the point set — so the testable version is the span
question: does the teacher's family operator lie in span{I_tau}, the
learner's effective task-conditioned innovations? A basis like
B_1 = A_1 + A_2, B_2 = A_1 - A_2 defeats every local adapter while
leaving the spans identical, so this is exactly the hypothesis that
local tests cannot reach.

Unexplained fraction of a teacher family operator, six worlds, 24
innovations each:

    best single innovation      0.801
    top-2 principal directions  0.864
    top-4                       0.839
    top-8                       0.812
    FULL span (all 24)          0.707

The full-span figure is an UPPER BOUND on what any global linear
refactor could achieve, which is what makes this decisive rather than
another similarity measurement. At 0.707 the answer is no: 71% of a
teacher family operator lies outside everything the learner's population
spans. No reparameterization, cheap or expensive, local or global,
recovers it.

## Where that leaves V5's closing question

Four hypotheses were on the table for why a schema pays over teacher
operators and fails over the learned library. Three are now eliminated:

    A  fragmentation          rejected: k-subsets barely beat k=1
    C  local coordinates      not reachable: the objects are not
                              coordinate-variants of the teacher's
    global rotation           dead: not in the span

What remains is the wake objective. Nothing in it rewards representing
related tasks relatedly, so SGD is free to choose any member of a large
equivalence class of task-solving implementations, and the one it picks
does not contain the family structure in any linearly recoverable form.

This makes the ordering explicit and, I think, is V5's most consequential
negative: POST-HOC REFACTORING CANNOT BE THE REMEDY. Not local
alignment, not global reparameterization, not a sleep oracle over the
promoted library — none of them can recover structure that is not in the
span of what wake produced. If a fertile representation is wanted, the
pressure has to be present while the representation is being formed.

Registered before any follow-up: the corresponding positive claim — that
adding prospective pressure during wake DOES yield a representation with
recoverable family structure — is NOT established by any of this. It is
the natural next experiment and it is a V6 question, not a V5 one.

## One caveat that limits the strength

The learner's innovations are measured against its own shared basis,
which already absorbs part of every computation. A teacher operator
could in principle be reconstructible from innovations PLUS basis
outputs while not being in the innovation span alone. This audit does
not test that, and the honest scope of the claim is: not recoverable
from the task-conditioned innovations, which are the objects any
refactor over the library would actually manipulate.

# D* CURRENCY, first crossing: the law is not an artifact of the 8-bit proxy

Grid committed before the batch ran, derived from the sealed Stage-1
s_bar by the same frozen rule, at the frontier carry
(3.9 bits/scalar x 198 = 535 nats).

    g = 0.5, D* currency

    H_R   n   C_reacquire   V_retain
     16  10          441         -94
     20  10          549         +14
     22  10          597         +62
     26  10          703        +168

    s_bar 27.3   observed H* 19.5   predicted 20.1   error 3.0%
    chi 0.994

Every crossing scored in V5 until now used the 8-bit serialization
proxy, and H19's registered partial P2 named the risk explicitly: the
law could be currency-dependent, with `lambda D(A)` doing work the
frontier accounting does not reproduce. At this gain it is not. The same
lifetimes, re-priced at 3.9 bits/scalar instead of 8, put the crossing
at a completely different horizon (19.5 against 42.5 at 8-bit) and the
ratio still lands on 1.

That is a stronger form of the result than another gain at the same
currency would have been: it varies the ACCOUNTING rather than the
world, and the relation survives.

g = 1.0 at D* is running. g = 1.5 at D* is structurally unreachable at
this dormancy geometry (predicted crossing 6.3 needs a low grid point at
H_R = 2, below `minimum_cluster = 3`), and that was recorded before the
grids were derived rather than discovered as a gap afterwards.

## Two corrections to the claims above (review 50)

### 1. The refactoring negative was stated too broadly

I wrote "POST-HOC REFACTORING CANNOT BE THE REMEDY" and listed a sleep
oracle among the things ruled out. The span result does not support that
scope. What it rules out is:

    no SPAN-PRESERVING post-hoc refactor of the learned OBJECTS can
    recover the structure

i.e. `L -> QL`, or any relabelling, rotation, merge, split, or adapter
applied to the finished library. Those all live inside the span, and the
teacher operator is 0.707 outside it.

It does NOT rule out a sleep phase that returns to the original
experience and RE-SOLVES it under a different objective:

    (D, L) -> L'

That is not refactoring, because it is not a function of the library
alone. The distinction matters for what V6 may attempt, and the earlier
wording would have foreclosed the most promising architecture on
evidence that does not reach it.

### 2. The D* result is a robustness check, not a fourth causal point

I described the D* crossing as testing whether the law is
currency-dependent, which is right, but the surrounding language drifted
toward treating chi = 0.994 as another independent confirmation. It is
not: the same lifetimes are re-priced, so the outcome shares all its
noise with the 8-bit reading.

The disciplined statement:

    The amortization law survived replacement of the project's
    historical 8-bit proxy with the independently measured component
    rate-distortion currency, with the economically relevant crossing
    moving from 42.5 to 19.5 and chi staying at 0.994.

The CAUSAL evidence for H19 still comes from the independently generated
D and s regimes — the three residual ranks and the three return gains —
and the seven-point collapse should be quoted on those, not padded with
re-priced versions of cells already counted.

# D* CURRENCY COMPLETE: partial P2 closes favourably (2026-08-20)

Both viable gains, sealed worlds 600-609, grids committed before the
batches ran, frontier carry 535 nats.

| g | s_bar | D* predicted | observed | error | chi |
| --- | --- | --- | --- | --- | --- |
| 0.5 | 27.3 | 20.1 | 19.5 | 3.0% | 0.994 |
| 1.0 | 58.4 |  9.3 |  9.3 | 0.3% | 1.018 |

g = 1.5 remains structurally unreachable: its D* crossing at 6.3 needs a
grid point at H_R = 2, below `minimum_cluster = 3`. Recorded when the
grids were derived, not discovered afterwards.

H19 registered partial P2 as the live risk — "the law is
currency-dependent; report both and do not pick after seeing". It closes
in the favourable direction. The economically relevant crossing moves by
more than a factor of two when the carry is re-priced from the 8-bit
proxy to the measured frontier (42.5 -> 19.5 at g=0.5, 18.9 -> 9.3 at
g=1.0), and chi stays on 1 at both.

STATED WITH THE DISCIPLINE REVIEW 50 ASKED FOR: this is a currency
robustness check, not a third and fourth causal point. The same
lifetimes are re-priced, so these results share all their noise with the
8-bit readings. The defensible sentence is:

    The amortization law survived replacement of the project's
    historical 8-bit proxy with the independently measured component
    rate-distortion currency.

The causal evidence remains the seven independently generated regimes —
three residual ranks and three return gains, plus the slot budget — and
the collapse should be quoted on those alone.

## V5.1's registered debts are now all discharged

    slots=6 crossing grid    closed, chi 0.982
    D* currency grids        closed at both viable gains
    s-arm (S0)               closed, three gains, sealed
    rank cap / B0            closed

H19 therefore stands as a full pass rather than partial P1 + P3: the
D-arm and an informative s-arm both ran, the s-arm on sealed seeds, and
the protocol and currency robustness checks both hold.

# H30-H36 — V6, prospective representation formation (registered 2026-08-21)

Registered before any V6 code exists, and before the V6 worlds are run.
V5 is the control: the same H20 worlds, the same architecture, only the
objective changes.

    CENTRAL CLAIM: ordinary task loss UNDERDETERMINES the representation.
    Prospective pressure breaks that degeneracy toward representations
    that make related future learning cheaper.

## The primary endpoint is adaptation cost, not geometry

    Phi(R) = E_{T'~F}[ C_adapt(T' | R_baseline) - C_adapt(T' | R) ]

with F a future-task distribution never used to fit the current task.
`R_effective` is a SECONDARY, mechanistic endpoint. A prospective
learner may find a representation unlike the teacher's and better for
future learning, and V4/V5 have twice punished this project for treating
geometry as the pass. The pass is economic.

## H30 — fertility exists (load-bearing)

At matched current-task loss and matched D*, prospective pressure
reduces adaptation cost on unseen related tasks:
`Phi(R_prospective) > Phi(R_standard)`.

## H31 — fertility is structurally specific

`Phi_related >> Phi_unrelated`. Registered as: the related-minus-
unrelated difference is at least half of the related gain. If both move
equally the finding is generic plasticity, not abstraction, and must be
reported as such.

## H32 — prospective pressure raises accessible structure

`R_effective(prospective) > 0.19`. Predicted range 0.4-0.6, explicitly
NOT ~1.0. A large Phi with a flat R_effective is a legitimate outcome
and means the learner found a different mechanism for cheap adaptation;
that is a finding about the library model being too restrictive, not a
failure.

## H33 — fertility makes schema economics realizable (the bridge)

V5: teacher FACTORIZE pays, learned FACTORIZE 0/6. Prediction: at least
2/6 cells become FACTORIZE > COMPRESS at matched frontier coding.
Genuinely uncertain. If H30 passes and H33 fails, meta-learning and
explicit language formation are distinct steps, which is itself a
result.

## H34 — prospective structure obeys the amortization law

With p = Pr(a future task belongs to a reusable family), organizing cost
C_F and per-use saving s_bar over horizon H:

    fertile organization pays iff  p * H * s_bar > C_F

Prediction: sweeping p produces a threshold, and the crossing is
predicted by independently measured C_F and s_bar within 25%. This would
put V5's law one level further up — even learning a good way of looking
at things amortizes.

## H35 — too much fertility pressure hurts

A non-monotonic optimum in the prospective weight: current loss and
unrelated-task adaptation both degrade at large pressure while related
adaptation saturates. Registered as a U-shape in total lifetime cost,
not merely "large eta is worse on something".

## H36 — meta-learned updates rediscover it without labels

An updater trained across lifetimes on lifetime prequential cost forms
representations with greater Phi than SGD on HELD-OUT worlds, with no
future information at update time.

## Anti-fooling guards, fixed now

* strict support/query split on every adaptation probe; the prospective
  gradient never sees the query set;
* the sibling used for prospective pressure is never the sibling used
  for evaluation;
* at evaluation both arms are adapted by the SAME standardized
  optimizer from frozen representations, so an advantage cannot be the
  optimizer;
* matched parameter budget and matched D*, plus a larger-ordinary-learner
  arm, so the effect cannot be spare capacity;
* four arms, because the failure pattern localizes the cause:
  ordinary / replay-joint / oracle-prospective / supervised-family.
  Supervised failing means a substrate problem; supervised working while
  prospective fails means an objective problem; prospective working
  while replay does not means future-adaptation pressure specifically;
  replay matching prospective means continual multitask learning was
  enough.

## The transfer kernel, registered as V6's structural instrument

    K_ij = saving when adapting to task j after learning task i

A fertile representation should have an internal geometry that PREDICTS
K. The registered analysis is the rank correlation between a
representation-space distance d_R(i,j) and K_ij. This matters beyond
V6: it defines relatedness as "learning one makes the other cheaper"
rather than "the teacher gave them the same label", which is the only
form available in data that has no teacher.

## V6.1 design conflict, found in the smoke test (2026-08-21)

The first four-arm smoke run returned BIT-IDENTICAL lifetimes for
ordinary, replay and prospective: cumulative loss -178,669 and M = 7 in
all three, with the hook firing 56 times and changing nothing.

Cause, and it is a genuine conflict rather than a coding error. V5's
protocol passes `--freeze-basis-at 8`, which sets `requires_grad=False`
on every shared parameter at task 8 — and families begin at task 8. V5
wanted that: with the basis frozen, new structure has nowhere to go but
task-local innovations, which is what makes an explicit promoter
necessary. V6's mechanism is the opposite: prospective pressure acts by
SHAPING the shared representation, so a frozen basis makes every
prospective gradient dead on arrival.

CONSEQUENCE FOR THE CONTROL, recorded because it weakens a claim I made
when registering V6. I wrote "V5 is the control: the same H20 worlds,
the same architecture, only the objective changes". That is no longer
exactly true. V6 must leave the basis trainable, so the honest control
is `ordinary` WITHOUT the freeze, run alongside the other three arms.
V5's numbers become a reference point rather than the control arm.

All four arms are re-run without the freeze. The comparison stays
internally matched — same world, same architecture, same schedule, one
knob — which is what the four-arm design needs. What is lost is the
ability to quote V5's 0.19 as the ordinary baseline for R_effective; the
V6 ordinary arm supplies its own.

# V6.1 FIRST RESULT: H30 NOT SUPPORTED at this pressure (2026-08-21)

Four arms x three worlds, unfrozen basis, oracle sibling selection.
Fertility measured on an UNSEEN FAMILY from the same shared subspace,
adapted by one standardized routine (Adam at the task learning rate, 60
steps) from frozen shared parameters.

Adaptation cost on related futures, by support size:

| arm | k=1 | k=2 | k=4 | k=8 | k=16 |
| --- | --- | --- | --- | --- | --- |
| ordinary    | 0.47 | 0.26 | 0.20 | 0.18 | 0.13 |
| replay      | 0.40 | 0.27 | 0.23 | 0.19 | 0.12 |
| prospective | 0.42 | 0.24 | 0.23 | 0.18 | 0.12 |
| supervised  | 0.50 | 0.30 | 0.23 | 0.18 | 0.12 |

Phi at k=1, per world:

    replay        +0.087, +0.029, +0.099   mean +0.072  sd 0.031  3/3 positive
    prospective   +0.216, -0.173, +0.087   mean +0.043  sd 0.162  2/3 positive
    supervised    +0.095, -0.216, +0.017   mean -0.035  sd 0.132  2/3 positive

H30: NOT SUPPORTED. The prospective mean is positive but smaller than
its own spread and one world reverses. On world 0 alone Phi_related was
+0.216, which I would have reported as a pass had I stopped there; it
did not replicate.

H31: not evaluable while H30 fails.

The scorer's threshold has been tightened accordingly, and the change is
recorded rather than silent: `Phi > 0` on a mean of three worlds is not
a pass. It now requires every world to agree in sign AND the mean to
exceed the spread. The earlier version printed PASS for +0.043 with
sd 0.162.

## What this does and does not say

DOES NOT say prospective pressure fails. The intervention as run is
weak: one hook per task, four inner steps, four outer steps, weight 1.0,
and the resulting lifetime differs from ordinary by 54 nats in 191,907
(0.03%). An intervention that barely moves the lifetime cannot be
expected to move a downstream endpoint, and H35 already registers that
the pressure has an optimum which this run does not attempt to find.

DOES say the pipeline is now able to detect an effect and this
configuration has none to detect. Three measurement failures had to be
fixed before that sentence was true: a frozen basis that made every
prospective gradient dead, a supervised arm whose penalty had no
gradient into shared state, and a probe with no dynamic range -- first
because the "future" tasks were tasks the lifetime had trained on, then
because the adaptor moved nothing.

NOTABLE: replay is the only arm positive in 3/3 worlds (+0.072, sd
0.031). Weak, but it is the arm review 52 warned would deflate the
result -- if merely seeing relatives suffices, the meta-objective is
unnecessary. Registered follow-up: sweep the prospective weight before
concluding anything about the mechanism, since the current weight is
demonstrably too small to change the representation.

## H33 is not evaluable in V6's unfrozen regime, and why that matters

Realized library sizes on the V6 arms: M = 2, 5, 3 per world (identical
across arms). `audit_learned_schema` needs M > M_0 + 1 = 4 to fit a
schema over abstractions and hold members out, so H33 can be scored in
at most one of three worlds.

This is a structural tension in V6's design, not a scoring accident:

    frozen basis    M = 7, schemas definable, but every prospective
                    gradient is dead (measured: all arms bit-identical)
    unfrozen basis  prospective gradients live, but the basis absorbs
                    the structure that used to become abstractions and
                    M collapses to 2-5

So the protocol that lets prospective pressure act is the protocol in
which the higher-order library barely exists. H33 asks whether
prospective pressure makes FACTORIZE pay over that library; with two
abstractions there is nothing for a schema to be a schema OF.

REGISTERED RESOLUTION, before running it: partial freeze. The runner
already supports `--freeze-slots N`, which freezes the first N basis
slots and leaves the rest trainable — introduced in V3 as the promotion
oracle. That gives prospective pressure somewhere to act while still
forcing recurring structure into promotions. The V6.1 configuration
should therefore be a partial freeze, and the fully-unfrozen runs
reported above are the wrong operating point for H33 even though they
are the right one for H30.

H32 is unaffected: it reads the effective operator, which exists
regardless of library size. First reading on world 0 is ordinary 0.137
-> prospective 0.176 (+0.039), consistent in direction with H32 and far
too small and too singular to claim.

## The prospective WEIGHT is not a pressure knob (2026-08-21)

The registered follow-up to H30's null was "sweep the prospective
weight before concluding anything about the mechanism". The sweep is
uninformative, and the reason is a property of the optimizer rather
than of the learner.

    weight    lifetime change vs ordinary
       1      0.01%, 0.07%, 0.15%
      10      0.02%, 0.10%, 0.07%
     100      0.03%

A hundredfold weight buys nothing. The hook constructs a FRESH AdamW on
each call, and Adam divides by its own running second-moment estimate,
so with a handful of steps from a cold start the update is essentially
`lr * sign(gradient)` and is INVARIANT to the loss scale. Multiplying
the penalty by 100 multiplies both the gradient and the normalizer.

CONSEQUENCE: the pressure in this design is set by learning rate and
step count, not by `--prospective-weight`, and the H35 sweep must vary
those instead. The weight argument is retained for the loss-scale
bookkeeping it does provide but is no longer described as the pressure
knob.

This is the gradient check that review 53 asks every apparent null to
survive. H30's null at weight 1 remains a null AT A PRESSURE THAT WAS
NEVER RAISED — the three weight cells are three samples of the same
pressure, not a sweep, so they do not strengthen the null at all.

## CODE AUDIT: the prospective arm was not applying the prospective objective

Asked to double-check the V6 implementation, and the check found a bug
that invalidates every prospective cell run so far.

`prospective_penalty` adapted the sibling's task-local parameters with
SGD at lr 0.05 for a handful of steps. Measured on a trained model:

    support loss before  0.840895
    support loss after   0.840891     reduction 0.000%
    task code moved by   8.06e-04

So the "adapted" code was unadapted, and the penalty was the query loss
of a task the learner had NOT adapted to. That is not the registered
objective. "Make a sibling predictable without adaptation" is the
EXPLICIT-FAMILY-SHARING objective; the prospective arm is supposed to
charge the cost of ADAPTING. The two arms were, in effect, running the
same pressure under different names.

This is the same failure that the fertility scorer had — gradients here
are ~1e-3, so SGD at any sane learning rate moves nothing — and I fixed
it there without checking whether the learner shared it. Fixed: the
inner loop now uses Adam at the task learning rate, which is what the
lifetime itself uses to fit a task code. Verified: the adapted code now
moves the support loss materially.

WHAT THIS INVALIDATES. Every prospective cell in `artifacts/v6`,
`artifacts/v6_pressure/w*` and `artifacts/v6_pressure/s*`. H30's null
was measured on an arm that was not implementing H30's intervention, so
the null carries no information about H30. It is withdrawn rather than
downgraded.

WHAT SURVIVES. The ordinary and replay arms are untouched by this bug —
replay does not call `prospective_penalty` — so replay's Phi = +0.072
positive in 3/3 worlds stands. So does the finding that the weight is
inert under Adam, and the frozen/unfrozen allocation contrast.

Two regression tests now pin the property: the inner loop must move the
support loss by more than 10%, and the default inner optimizer must be
Adam. The first is the test that would have caught this on day one.

## The prospective pressure is now calibrated against task training

The corrected arm at 2 outer steps still moved the lifetime by only 5
nats in 191,907 (0.003%), so "is the pressure material?" needed a
measurement rather than another guess. Measured on a trained model, in
shared-parameter displacement:

    one task of ordinary training      2.51   (100%)
    prospective hook,  2 outer steps   0.34   (13%)
    prospective hook,  8 outer steps   1.31   (52%)
    prospective hook, 32 outer steps   4.99   (199%)
    prospective hook, 64 outer steps   9.35   (373%)

So outer steps IS a real pressure knob — unlike the weight, which Adam's
scale invariance makes inert — and the earlier configuration was
applying about an eighth of one task's worth of gradient per task, then
having it largely overwritten by the next task's training.

Worth noting the discrepancy this exposes: 13% relative displacement per
task produced a 0.003% lifetime change, which means the prospective
gradient direction is largely orthogonal to, or cancelled by, ordinary
training. That is itself informative and is the thing the sweep should
resolve — whether more pressure accumulates into a different
representation or simply fights the task loss.

The registered sweep is now `outer in {2, 8, 32}` across three worlds,
spanning an order of magnitude around parity with task training, which
is the range H35's predicted optimum should live in if it exists.

# CODE REVIEW 55: THREE PUBLISHED CONCLUSIONS RETRACTED (2026-08-21)

An independent code review found conclusion-impacting bugs in audits I
had already reported results from. The retractions come first, before
the fixes, because they change what this project currently claims.

## RETRACTED 1 — R_effective = 0.190, and everything read off it

`audit_effective_operator` builds each task's innovation vector on THAT
TASK'S OWN `eval_x`, then compares the vectors coordinate-by-coordinate
with an SVD. Coordinate 20 therefore means a different input for every
task, so the "shared subspace" is fitted across unaligned coordinates.
On a common aligned probe the reviewer's spot check moved capture from
~0.41 to ~0.65.

WITHDRAWN: R_effective ~ 0.19; the corrected-H29 claim that the learner
holds "about a fifth of the family geometry"; and V6's H32 reading of
0.137 -> 0.176. All three are artifacts of the misalignment.

## RETRACTED 2 — "no post-hoc linear refactor can recover the structure"

`audit_population_span` has the same defect and one more: it uses
mutually unaligned innovation vectors as a common regression basis for
every target. A valid test evaluates every candidate innovation on each
TARGET's state set before fitting. The spot check moved unexplained
variance from ~0.59 to ~0.43 against my reported 0.707.

WITHDRAWN: the 0.707 figure and the conclusion that the global-rotation
hypothesis is dead. That conclusion was the basis for saying
post-hoc refactoring cannot be the remedy and for pointing V6 upstream
at the wake objective. It is now UNRESOLVED, and V6's premise is
weaker than I stated.

## RETRACTED 3 — every V6 arm's lifetime comparison

`_sibling_of` draws the prospective sibling from `world.tasks`, i.e.
from the ORDINARY LIFETIME, and the hook trains shared parameters on
that task's support AND query labels before the task legitimately
arrives in the prequential stream. The comment claims the sibling is
held out; it is not. So every non-ordinary arm received future
supervision, and the cumulative-loss comparisons between arms are void.

WITHDRAWN: replay's Phi = +0.072 as a clean control result, and all
arm-versus-arm lifetime deltas. The world already generates
`held_out_family_tasks` for exactly this purpose and the hook must draw
from there.

## Also confirmed, and affecting the same audits

* `load_learner` restores `task_reference` but never `retired`, so for
  retired tasks the effective-operator audit adds BOTH the promoted
  abstraction and the private residual that retirement was supposed to
  remove. Most H29 tasks are retired.
* The "on-trajectory" state runs only the routed basis for earlier
  steps, omitting promoted references and residuals, so it is not the
  trajectory `forward()` actually produces.
* Replay is not a matched control: it uses one AdamW at lr 0.003 for
  shared, code and residual together, while ordinary acquisition uses
  route LR 0.05 and residual LR 0.01, and prospective additionally runs
  an inner loop per outer step.
* The fertility scorer reports an endpoint query MSE after 60 steps on
  one batch. That supports "better few-shot endpoint", NOT the
  registered acquisition gate of prequential loss, samples AND
  description cost.
* H31's unrelated futures are PRE-ONSET TASKS THE LIFETIME TRAINED ON,
  while its related futures are genuinely novel. The asymmetry cannot
  separate structural specificity from generic plasticity.
* Protocol knobs (arm, freeze settings, inner steps, sleeps, meta-world
  spec) are absent from the resolved fingerprint, and resume only checks
  that `summary.json` exists, so a differently-configured artifact can
  be silently accepted.
* Compute accounting omits `lifecycle` and `prospective` from the
  shared-residual branch, so their multiply-add counts use the wrong
  fallback.
* `family_operators` now generates `families + held_out_families`
  operators by default, so V5 audit scripts rerun today are not
  semantically identical to the reports they produced before that API
  change.

## What is NOT affected

V1-V4 stand. V5's primary causal results stand: the amortization law
across seven operating points, the sealed C1 pass, the schema-crossing
economics of H20a/H25/H26, and the C3 finding that FACTORIZE loses to
matched-budget COMPRESS on the learned library. None of those depend on
the misaligned audits or the leaking hook.

What moves to UNRESOLVED: V5's H29 localization, the population-span
conclusion, and V6's H30-H32.

# CORRECTED H29: THE STRUCTURE WAS THERE ALL ALONG (2026-08-21)

With coordinates aligned — every task's innovation evaluated on a COMMON
on-trajectory state set, retirement state restored, and the rollout
matching `forward` — the effective task-conditioned operator carries:

    R_effective   0.762      (retracted value: 0.190)
    teacher       1.000      by construction at r_meta = 1
    null          0.003

The registered fork's FIRST branch fires, and it is the branch I
reported as excluded:

    the information was never lost, only DISTRIBUTED across route and
    residual. PROMOTE is promoting the wrong object; abstraction
    boundaries should be found functionally rather than inherited from
    parameter boundaries.

## What this reverses

WRONG, and withdrawn: "roughly 90% of the meta-structure is already
missing before PROMOTE runs"; "the learner holds about a fifth of the
family geometry"; and the whole reading in which V5 ends by pointing
upstream at the wake objective because the structure was never encoded.

RIGHT, on the corrected measurement: the wake learner DOES encode the
family structure — 76% of it, against a teacher ceiling of 100% and a
null of 0.3%. What fails is the promoted library: C3's FACTORIZE 0/6 and
the 0.921 unexplained fraction over promoted atoms are measured on
`abstractions.*` tensors and are NOT affected by this bug. So the gap is
between what the learner COMPUTES and what PROMOTE EXTRACTS, which is a
statement about the promoter's unit of abstraction rather than about the
wake objective's blindness.

That is a better result than the one it replaces, and it is not the one
I predicted: I registered "materially higher than 0.095 but not high"
and the answer is high.

## What it does to V6

V6's premise was "ordinary wake does not form representations preserving
the structure". That premise is now false as stated. The V6 question
becomes narrower and sharper: not "can prospective pressure create
structure the learner lacks", but "can it make the structure the learner
ALREADY HAS extractable as reusable objects".

H30-H32 stay UNRESOLVED. H32 in particular was registered as
"R_effective(prospective) > 0.19", a threshold that is now meaningless —
the ordinary arm alone is at 0.762. A corrected H32 has to ask whether
prospective pressure moves an already-high number, and the honest answer
may be that there is little headroom.

## Method note

Three separate defects had to be fixed before this number was
trustworthy: per-task probe coordinates (the SVD compared incomparable
axes), missing retirement state (retired tasks got both the abstraction
and the residual retirement removed), and a rollout that ran only the
routed basis. Each individually depressed the estimate. The reviewer's
spot check on one world predicted 0.41 -> 0.65; the full fix gives
0.762 across three.

## CORRECTED POPULATION SPAN: 0.491, and the verdict flips

Same coordinate fix — one common on-trajectory state set for every
innovation and every target, retirement state restored, rollout matching
`forward`.

    mean single-innovation unexplained   0.695
    mean top-2 span                      0.773
    mean top-4 span                      0.737
    mean top-8 span                      0.676
    mean FULL span                       0.491   (retracted value: 0.707)

WITHDRAWN: "NOT in the span. No global linear reparameterization of this
population recovers the teacher family, cheap or otherwise, so the
global-rotation hypothesis is dead."

CORRECTED VERDICT: about half of a teacher family operator IS linearly
recoverable from the learner's population of innovations, and
essentially none of it from any single one (0.695 for the best single
object against 0.491 for all 24). The structure is DISTRIBUTED across
the population, which is precisely the hypothesis the retracted number
declared dead.

## The three corrected numbers now tell one coherent story

    R_effective        0.762   the learner's task-conditioned operators
                               carry most of the family structure
    full span          0.491   half of a teacher operator is linearly
                               recoverable from the innovation population
    promoted library   0.921 unexplained, FACTORIZE 0/6

The learner computes the structure. It is spread across route and
residual and across tasks rather than concentrated in any one object.
And PROMOTE, which extracts single task residuals into single
abstractions, captures almost none of it. The failure is the extraction
step's UNIT, not the wake objective and not the absence of structure.

This also revives what review 48 called Hypothesis B and what review 49
called the global-rotation branch, both of which I reported as
eliminated. They are live again, and a sleep phase that refactors over
the POPULATION — rather than promoting one residual at a time — is now
the intervention the evidence points at.

# REVIEW 55 REMEDIATION STATUS: FIXED INSTRUMENTS, NO NEW V6 VERDICT (2026-08-21)

The code paths identified above have now been changed: prospective
siblings come from `held_out_family_tasks`; replay uses the lifetime's
separate shared, route, and residual learning rates; H31 uses unseen
unrelated tasks; the fertility scorer exposes cumulative adaptation-
trajectory cost, endpoint error, and steps-to-target; lifecycle and
prospective compute accounting use the shared-residual branch; and V6
provenance records the intervention knobs.

These repairs do NOT reinstate any old result. All artifacts produced by
the leaking hook, dead inner SGD loop, unmatched replay optimizer, or
asymmetric scorer remain invalid. In particular:

    H30 fertility exists                 UNRESOLVED
    H31 fertility is specific            UNRESOLVED
    H32 pressure raises structure         UNRESOLVED
    replay Phi = +0.072                   WITHDRAWN
    old prospective pressure sweeps       WITHDRAWN

The corrected H29 results change the question those hypotheses address.
Ordinary wake is already at `R_effective = 0.762`, so the registered H32
threshold `> 0.19` is vacuous and must not be reused. Any successor test
must ask whether prospective pressure makes existing distributed
structure more EXTRACTABLE or more economical on genuinely unseen tasks,
not whether it creates structure absent from ordinary wake.

One provenance debt remains explicit: `rho_profile.json` now records the
full V6 intervention record, but the current early resume check compares
only the arm name. Before a clean result is accepted, resume must validate
the entire stored protocol (or the run must use a fresh empty output
path), including inner/outer steps, support, freeze allocation, sleeps,
lifecycle settings, and the meta-world specification.

# V6.1 FIRST VALID RESULT: H30 FAILS, and prospective pressure HURTS

12 cells, 4 arms x 3 worlds, serialized, every review-55 fix applied.
This is the first V6 measurement in which the prospective arm actually
implemented the prospective objective and no arm saw future labels.

Adaptation cost on UNSEEN related futures (prequential acquisition cost,
one standardized adaptor, shared parameters frozen):

| arm | k=1 | k=2 | k=4 | k=8 |
| --- | --- | --- | --- | --- |
| ordinary    | 13.36 | 10.44 |  8.66 | 7.68 |
| replay      | 16.17 | 10.92 | 10.09 | 9.39 |
| prospective | 21.94 | 14.85 | 12.72 | 9.80 |
| supervised  | 13.09 | 11.02 |  9.90 | 8.91 |

Phi against ordinary, per world at k=1:

    replay        -7.83, -2.77, +2.19    mean -2.81   1/3 positive
    prospective  -10.05, -13.53, -2.14   mean -8.58   0/3 positive
    supervised    -0.51, +1.53, -0.22    mean +0.27   1/3 positive

H30: FAILS. Prospective Phi_related = -8.58, negative in 3/3 worlds.
Prospective pressure does not produce fertility; it DESTROYS it.

H31: not a pass, and informative anyway. Phi_specific = -6.6, because
prospective damages RELATED futures (-8.6) far more than unrelated ones
(-2.0). The harm is structurally specific in the direction opposite to
the hypothesis: the intervention aimed at making relatives cheap makes
relatives expensive.

## The precondition also fails, and that matters for the reading

H30 was registered "at matched current-task performance and matched
D*". The arms are NOT matched: every intervention makes the lifetime
loss worse than ordinary by 1,000-2,000 nats (ordinary -191,907 against
prospective -189,953 on world 0). So this is not a clean
fertility-at-equal-cost comparison. The honest statement is stronger
than a failed H30 and weaker than a matched refutation:

    the intervention degrades BOTH current-task loss AND future
    adaptation, so there is no trade to evaluate.

## Reading, registered before the follow-ups

The most likely mechanism is H35's over-alignment, arriving early rather
than at high pressure. The objective rewards a shared representation
that makes a sibling's query loss low AFTER a short adaptation, and the
cheapest way to do that appears to be collapsing capacity toward the
family mean — which is exactly what would make a NEW relative harder to
fit quickly, because the coordinates that distinguish family members
have been squeezed out. That predicts the harm should be worst at small
support, and it is: -8.6 at k=1 falling to -2.1 at k=8.

Replay also hurts on average (-2.81, 1/3 positive), which withdraws the
earlier claim that replay was the one arm producing fertility. That
claim came from the leaking configuration and does not survive.

Supervised is the only arm near neutral (+0.27, 1/3 positive) and is
within noise of ordinary.

## What this does NOT say

It does not say prospective pressure cannot work. It says THIS
prospective objective, at this pressure, on this substrate, is harmful.
The pressure was chosen at 52% of one task's training movement, which
H35 registered as inside the plausible band but which the over-alignment
reading suggests may already be past the optimum. A lower-pressure cell
is the cheapest discriminating follow-up, and its prediction is
registered here: if over-alignment is the mechanism, Phi should rise
toward zero as pressure falls and never become positive.

## H32: passes its threshold, and the threshold is the wrong instrument

    R_effective   ordinary 0.762 -> prospective 0.791  (+0.029)
                  replay 0.784, supervised 0.817, null 0.003

Against the registered "> 0.19" this is a PASS, but that threshold was
written when the ordinary baseline was believed to be 0.19 and is
meaningless now that the corrected baseline is 0.762. The honest reading
of +0.029 on an already-high number is "no material change".

THE INFORMATIVE PART IS THE DISSOCIATION. Geometry went slightly UP in
every intervention arm while fertility went sharply DOWN
(Phi_related -8.58 for the same prospective arm). Review 52 warned that
a large Phi with flat geometry would be a legitimate outcome; the
observed pattern is the mirror image, and it is worse for the geometric
endpoint. R_effective rising while adaptation cost rises means
R_effective is NOT tracking the thing V6 cares about.

That vindicates making Phi primary. Had H32 been the pass criterion,
V6.1 would have been reported as a success on the basis of +0.029 while
the intervention was making related futures 65% more expensive to learn.

## H33: NOT EVALUABLE, and the reason is structural

Realized library sizes across all four arms and three worlds:

    ordinary     2, 5, 3        replay       2, 5, 4
    prospective  4, 2, 4        supervised   4, 3, 2

The schema audit needs M > M_0 + 1 = 4 to fit a schema and hold members
out. Exactly one cell of twelve qualifies. This is the same tension
recorded earlier: an unfrozen basis absorbs recurrence continuously and
the discrete library never grows large enough for a schema over
abstractions to be defined, while a frozen basis makes every prospective
gradient dead.

H33 therefore cannot be answered in either extreme regime, which is what
the partial-freeze allocation sweep exists to fix.

# H34 and H36: NOT ATTEMPTED, with reasons (2026-08-21)

Recorded as an explicit decision rather than left as unfinished work,
because "untested" and "declined for cause" are different statuses and
only the second is honest here.

## H34 — the recurrence-probability threshold: NOT ATTEMPTED

H34 predicts fertile organization pays iff `p * H * s_bar > C_F`, with
p the probability a future task belongs to a reusable family. It needs a
new generator knob (a mixture of family and non-family futures) and a
measurement of `C_F`, the cost of organizing prospectively.

Declined because `C_F` is not measurable in the current substrate: the
one intervention that produces prospective organization makes BOTH
current loss and future adaptation worse, so its "cost" has no
well-defined benefit side to trade against. A threshold experiment over
a quantity whose favourable side does not exist would produce a crossing
at p = 1 by construction. V4's standing lesson applies: do not build an
operator before the opportunity census shows there is something to buy.

## H36 — meta-learned updater: NOT ATTEMPTED

H36 asks whether an updater trained across lifetimes forms
higher-Phi representations on held-out worlds without family labels. It
is the largest build in the V6 ladder — differentiating through the
update process across many lifetimes — and it is downstream of H30,
which failed.

Declined because the hand-specified version of the same pressure is
actively harmful (Phi -8.58, 0/3 worlds). Meta-learning a pressure whose
explicit form damages the endpoint would be optimizing a proxy this
project has just shown to be miscalibrated. If a later result shows
prospective pressure helping in SOME regime, H36 becomes worth building
against that regime.

## H35 — partially answered, and the partial answer matters

H35 predicted a non-monotonic optimum: Phi rising then falling with
pressure. Observed at 52% of one task's training movement, Phi is
already sharply negative and the harm is largest at the smallest support
(-8.6 at k=1 falling to -2.1 at k=8). That is consistent with being PAST
the optimum rather than below it, so the registered U-shape may exist
entirely at pressures lower than the one tested.

The cheap discriminating cell is registered: at a materially lower
pressure, over-alignment predicts Phi rises toward zero and never
becomes positive, while "pressure was too low" predicts Phi becomes
positive. This is the one V6 follow-up worth running, and it is one
sweep rather than a new mechanism.

# MECHANISM AUDIT: over-alignment is NOT what happened (2026-08-21)

Review 56 named over-alignment as the leading explanation for
Phi_prospective = -8.58 and gave it ~65% — the representation collapsing
family members toward a shared mean, erasing the coordinates that
distinguish them. It also named the discriminating measurement, which
runs offline on the existing artifacts.

| arm | discrimination d_between/d_within | \|\|df/dc_task\|\| |
| --- | --- | --- |
| ordinary    | 0.0088 | 0.1688 |
| replay      | 0.0088 | 0.1716 |
| prospective | 0.0097 | 0.1710 |
| supervised  | 0.0099 | 0.1747 |

Over-alignment predicts BOTH fall under prospective pressure. Both
rose: discrimination +11.1%, code sensitivity +1.3%.

So the prospective representation separates family members slightly
MORE than ordinary, and is slightly MORE responsive to the task code —
the very channel few-shot adaptation moves. The members did not collapse
and the argument channel was not crushed.

VERDICT: over-alignment is REFUTED as the mechanism for V6.1's harm.
What remains is the alternative review 56 flagged as
indistinguishable-in-Phi: the adaptation problem became harder to
OPTIMIZE — a conditioning effect — without any collapse of the
representation's content.

## This changes what H35 should be expected to show

I registered the over-alignment reading as predicting Phi rises toward
zero as pressure falls and never turns positive. That prediction was
conditional on a mechanism now refuted, so it is withdrawn as a
prediction while the sweep still runs as a measurement.

Conditioning damage should scale with how far the prospective gradient
drags the shared parameters, which means the low-pressure cells have a
genuine chance of being neutral or positive rather than merely
less-negative. H35 is now a more open question than it was an hour ago,
which is the opposite of what I expected from running a mechanism audit.

## Why this measurement was worth running before the sweep finished

Phi says an intervention hurt. It cannot say whether the representation
lost information or merely became awkward to optimize, and those imply
different successors: the first wants an architecture that protects
argument coordinates, the second wants a better-conditioned objective
over the same architecture. Review 56's proposed successor — separating
SHARED SCHEMA from FAST ARGUMENT from PRIVATE INNOVATION — is a response
to the first. On this evidence it is not yet motivated, because the
argument channel is intact.

## Correction to the mechanism audit's wording (same day)

I wrote that the prospective representation "separates family members
slightly MORE than ordinary, and is slightly MORE responsive to the task
code". Per-world numbers do not support the direction:

    prospective, discrimination vs ordinary   -4.2%, +19.1%, +23.4%
    prospective, code sensitivity vs ordinary  +4.5%,  -4.1%,  +3.2%

Neither is sign-consistent, and the sensitivity mean of +1.3% sits well
inside a world-to-world spread of about +/-4%. The same discipline I
applied to Phi — same sign in every world, mean exceeding the spread —
rejects both directions here.

WHAT THE AUDIT SUPPORTS, stated correctly: neither discrimination nor
task-code sensitivity FELL. Over-alignment predicts a clear fall in
both, and there is no fall in either, in any world. So over-alignment
remains refuted as the mechanism. What is NOT established is the
opposite claim that the prospective arm improved these quantities.

INSTRUMENT CHECKS, run because this conclusion is load-bearing: the
sensitivity estimate is in its linear regime (0.1597 at eps=0.01 through
0.1587 at eps=1.0, so not saturated), and the task code is genuinely
influential (zeroing it moves the output by 1.86 against an output norm
of 14.84, i.e. 12.5%). The measure has dynamic range; the arms simply do
not differ on it.

The refutation therefore stands on an absence of the predicted effect,
which is weaker than a measured reversal and is the honest form of the
claim.

# H35 RESULT: THE REGISTERED NON-MONOTONIC OPTIMUM IS NOT SUPPORTED (2026-08-21)

The registered low-pressure cells are complete: outer steps 1 and 2
(approximately 6% and 13% of one task's ordinary parameter movement),
paired with the existing pressure-0 ordinary arm and pressure-8 arm on
development worlds 0--2. Every checkpoint was scored by the same frozen-
representation adaptor used for the first valid V6 result: 40 Adam steps,
learning rate 0.05, disjoint support/query data, and k in {1,2,4,8}. The
pressure-0 and pressure-8 anchors reproduce that result exactly.

At the primary k=1 support:

| outer steps | Phi related | per-world Phi | positive worlds | Phi unrelated | current-loss delta |
| ---: | ---: | --- | ---: | ---: | ---: |
| 1 | -0.432 | +0.559, -1.569, -0.286 | 1/3 | +0.173 | -46.1 |
| 2 | -0.833 | +1.800, -6.697, +2.397 | 2/3 | -0.324 | +63.8 |
| 8 | -8.575 | -10.050, -13.532, -2.144 | 0/3 | -1.978 | +1,281.4 |

Positive Phi means cheaper future acquisition. Negative current-loss delta
means a lower (better) cumulative lifetime loss. Neither low-pressure cell
meets the standing replication rule of one sign in every world with a mean
larger than its spread. Pressure 1's apparently favourable -46.1 current-
loss mean is mixed (+75.8, -7.3, -206.7) and smaller than its 118.6 standard
deviation. Pressure 2 is mixed on both endpoints. Pressure 8 robustly harms
both related-future acquisition and current lifetime loss.

VERDICT: H35 is NOT SUPPORTED in the tested range. There is no reliable
beneficial interior cell followed by deterioration, either in Phi or in total
lifetime cost. "Large pressure hurts" is supported; the preregistered U-shape
is not. H30 is likewise unsupported at every tested nonzero pressure, but this
does not establish that every possible pressure or objective must fail.

The mechanism remains unresolved. The earlier audit ruled against a clear
loss of family discrimination or task-code sensitivity, leaving conditioning
damage plausible, but H35 does not identify it. The next move should not be a
finer sweep around a nonexistent positive cell; it requires a changed,
independently justified objective or optimizer and a new prospective
prediction.

METHOD CORRECTION DURING SCORING: the first H35 scorer run silently used its
60-step source default, whereas the valid V6 report had been invoked with 40
steps. That changed absolute costs but not the signs. The scorer now defaults
to 40, records the full evaluation protocol in the report, exposes related,
unrelated, and within-family paired effects, and writes atomically before
console presentation. Only the corrected 40-step report is interpreted.

# V6 ALLOCATION RESULT AND CLOSURE (2026-08-21)

The independently motivated allocation matrix is complete: free shared slots
in {0,1,2,3,6}, three arms, and development worlds 0--2. Every cell freezes the
basis at task 8, uses 12 slots, 16 prospective outer steps, 16 inner steps, and
the same sleep schedule. The allocation result is descriptive and cannot rescue
the separately closed H30/H35 pressure claim.

## Protocol repair before scoring

Preflight found that a pooled launcher had accidentally reused H35's 8-step
inner setting for nine allocation cells, while the allocation protocol used 16.
The nine artifacts were quarantined rather than deleted, then rerun along with
the one cell that had failed from memory pressure. All 45 active artifacts now
pass the complete protocol check. Rerun ordinary/replay checkpoints were
bit-exact to their quarantined versions, confirming that the inner-step knob is
inert for those arms; the prospective cells were outcome-changing and had to be
replaced.

## The allocation frontier

Mean results by free capacity:

| free slots | arm | M | R_effective | Phi_related | FACTORIZE | current-loss delta vs ordinary |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | prospective | 7.00 | 0.485 | 0.000 | 0/3 | 0 |
| 1 | prospective | 6.33 | 0.525 | -5.182 | 0/3 | +107 |
| 2 | prospective | 5.33 | 0.673 | -11.827 | 0/3 | +1,965 |
| 3 | prospective | 6.00 | 0.660 | -9.991 | 0/2 | +1,999 |
| 6 | prospective | 3.67 | 0.716 | -8.433 | 0/1 | +3,362 |

At zero free slots all three arms are bit-identical: prospective and replay
gradients have nowhere shared to act. At every plastic setting prospective Phi
is negative. It is negative in all three worlds at free slots 2, 3, and 6; the
free-1 mean is also negative with only 1/3 worlds positive. No allocation
setting produces reliable fertility.

The structural relationship is graded, not a sharp phase boundary. From zero
to six free slots, mean library size falls 7.00 -> 3.67 in ordinary and
prospective and 7.00 -> 4.67 in replay. Every one of the nine paired arm-world
endpoints has a smaller library at six free slots than at zero, while every one
has higher R_effective. Intermediate means are not monotone, so the supported
claim is an overall allocation frontier: plastic shared capacity tends to
absorb recurrence continuously and leaves fewer explicit promoted objects.

H33 DOES NOT CROSS. FACTORIZE wins 0/12 scoreable prospective cells and 0/34
scoreable cells across all arms. Every measured margin favors COMPRESS. Greater
plasticity makes the mean margin less negative, but it also makes more worlds
unscoreable by shrinking M; no intermediate regime combines fertility with a
paying explicit schema.

## V6 closed in development; no sealed block

The final status is:

    H30  NOT SUPPORTED   no beneficial prospective setting
    H31  NOT SUPPORTED   related futures are harmed more, not helped more
    H32  NON-DIAGNOSTIC  geometry and fertility dissociate
    H33  NOT SUPPORTED   FACTORIZE 0/12 scoreable prospective cells
    H34  NOT ATTEMPTED   no positive benefit exists to amortize
    H35  NOT SUPPORTED   high pressure harms; no beneficial interior optimum
    H36  NOT ATTEMPTED   gated on a positive fertility mechanism

V6 will not open confirmatory seeds. It falsified this prospective-learning
strategy in development and localized the next question without earning a
confirmation block. The durable result is `geometry != fertility`: useful
structure can be present or increase while the fixed learning interface becomes
less economical. What V6 has NOT established is whether the deficit is a loss
of representational opportunity or a failure of the adaptor to find an
available solution.

# H37 — V6R ADAPTATION GEOMETRY (REGISTERED 2026-08-21)

Registered after V6 closure and before any V6R audit code or measurements. The
full frozen protocol is `V6R_ADAPTATION_GEOMETRY_PLAN.md`.

H37 asks whether V6's prospective deficit is representational or algorithmic.
On the existing valid ordinary/prospective checkpoints and the same six unseen
related future tasks, compare the registered 40-step adaptor with fixed
high-budget support-only optimizers at k=1 and k=128.

The registered fork is:

    k=128 prospective remains worse
        -> representational opportunity was damaged

    k=128 equal; k=1 remains worse after high-budget fitting
        -> sparse member identifiability/generalization was damaged

    k=128 and k=1 equal under high budget; 40-step gap remains
        -> optimizer/findability failure; fertility is a property of (R,U)

    gates disagree across optimizers/worlds
        -> unresolved; measure conditioning directly

The primary optimizer is canonical-start Adam at learning rate 0.01 for 2,000
fixed updates. Adam 0.05 and LBFGS are fixed robustness checks. Query labels
never choose the optimizer, restart, checkpoint, or stopping point. The audit
must reproduce the original 40-step anchor exactly before the new result is
read.

# H37 RESULT — REPRESENTATIONAL OPPORTUNITY LOSS (2026-08-21)

The anchor reproduced all 12 registered ordinary/prospective task costs exactly
(maximum absolute difference 0). All primary and robustness fits were finite;
no task, optimizer, or endpoint was excluded. The frozen decision tree gives the
same result for primary Adam and both robustness optimizers:

| optimizer | k | ordinary | prospective | gap | per-world gaps |
| --- | ---: | ---: | ---: | ---: | --- |
| Adam 0.01, 2,000 | 1 | 0.2387 | 0.2730 | +0.0343 | +0.0315, +0.0366, +0.0346 |
| Adam 0.01, 2,000 | 128 | 0.01814 | 0.02976 | +0.01162 | +0.01930, +0.00906, +0.00651 |
| Adam 0.05, 2,000 | 128 | 0.01771 | 0.02916 | +0.01145 | +0.01840, +0.00873, +0.00721 |
| LBFGS | 128 | 0.01783 | 0.02991 | +0.01207 | +0.02021, +0.00941, +0.00660 |

Values are final query MSE divided by `2 * 0.1^2`; positive gaps mean the
prospective checkpoint is worse. At k=128, primary prospective cost is 64%
higher than ordinary. Every one of the six task-paired gaps is positive, every
world mean is positive, and the mean exceeds both its population SD and the
registered 10% threshold. The endpoints are nearly invariant to optimizer:
Adam 0.01, Adam 0.05, and LBFGS all reach ordinary means near 0.018 and
prospective means near 0.030. Primary final support MSE is also higher for
prospective (`0.000414` versus `0.000250`).

VERDICT: H37 localizes the repaired V6 deficit as **operational
representational opportunity loss**. A large support set and 2,000 updates do
not recover an ordinary-quality solution using the allowed fresh task code and
private residual under the frozen prospective representation. This rejects the
specific optimizer/findability branch proposed after V6; changing only the
optimizer is not the earned next mechanism.

This is deliberately not a claim of global impossibility: every "near-oracle"
fit is finite. The conclusion is strong because three substantially different
registered optimizers converge to the same arm-specific gap, not because any
one optimizer proves a global optimum. The k=1 primary and LBFGS gaps are also
replicated worse, and support-selected perturbation restarts preserve the sign,
so sparse generalization may contribute too. The registered tree assigns the
result to opportunity loss first because the deficit already survives k=128.

The next architecture is therefore earned: separate slow shared schema from a
cheaply inferable fast argument and exact-null private innovation. Its first
experiment must test existence and use of that factorization before asking a
learner to discover it or reviving prospective amortization.

# H38-H46 — THE POST-V6R FERTILITY DECISION TREE (REGISTERED 2026-08-21)

Registered from review 58 (`reviews/reviewer-feedback-58.txt`). H37 above IS
review 58's H37: the frozen `V6R_ADAPTATION_GEOMETRY_PLAN.md` is the
standardized-versus-near-oracle adaptation audit the review calls for, and its
registered fork is the plan's fork. Review 58's four outcome rows refine the
reading: oracle removes the disadvantage (findability bottleneck), oracle
reduces but does not eliminate it (both representation and optimizer), oracle
leaves the full disadvantage (representational damage), and prospective
becoming BETTER than ordinary under the oracle (V6 built good representations
paired with the wrong adaptor).

STATUS AT REGISTRATION, recorded because the review was written before the
V6R audit ran and its outcome is now KNOWN (report
`reports/v6r_adaptation_geometry.json`, H37 RESULT immediately above): H37
has resolved to the REPRESENTATIONAL OPPORTUNITY LOSS branch. At k=128 the
high-budget gap remained — primary Adam 0.01 endpoints 0.01814 ordinary versus
0.02976 prospective (+64%), every task and world gap positive, Adam 0.05 and
LBFGS agreeing — so the reviewer's core equality prediction
`L*_prospective ≈ L*_ordinary` is falsified. Its narrower prediction that
high-budget fitting would shrink but not erase the k=1 deficit is supported by
primary Adam (88% smaller than the standardized endpoint gap) and approximately
by LBFGS (80% smaller), while Adam 0.05 is unstable at k=1. The ACTIVE branch
of the tree is therefore the representation branch, H39 -> H40 -> H41 -> H44.
H38/H42/H46 remain the findability research line and stay registered — V6R
establishes an opportunity-loss component but does not exclude an additional
findability component — so optimizer work is not licensed as the next
mechanism. H39-H46 themselves have no code, artifacts, or measurements at
registration.

The tree's discipline rule, registered as binding on the project: earn each
component separately. Do not build SHARED SCHEMA + FAST ARGUMENT + PRIVATE
INNOVATION + LEARNED UPDATER as a unit because it sounds good; H37 chooses
the branch and each later hypothesis licenses its own mechanism.

## H38 — fertility is a property of the representation-updater pair

Branch: H37 says findability. Phi = Phi(R, U), not Phi(R). Frozen
representations; compare generic standardized Adam, a per-representation
tuned preconditioner, a learned updater U_phi, and possibly Fisher-whitened
adaptation; train updaters on development families, evaluate on UNSEEN
families. Prediction: C_adapt(R_prospective, U_learned) <
C_adapt(R_prospective, U_generic), with the stronger form
C_adapt(R_prospective, U_learned) < C_adapt(R_ordinary, U_learned).
Registered outcomes: only prospective recovers (V6 built useful coordinates
the generic adaptor cannot exploit); both improve equally (the updater was
generically poor, no evidence for prospective value); ordinary still wins
(prospective genuinely shaped a worse representation); learned updater works
only on known families (meta-overfitting, needs a structural architecture).

## H39 — a fertile representation requires an explicit fast argument channel

Branch: H37 says representational damage. T_i = S(alpha_i) + eps_i with S
slow/shared, alpha_i a low-dimensional fast task argument, eps_i private
exact-null innovation. Prediction: C_future^{S+alpha+eps} < C_future^current
at matched present performance, matched parameter budget, matched adaptation
steps, and matched D*, against an equal-sized generic task code control, with
unrelated-family refusal intact. Registered outcomes: strong help (V6's
problem was the shared/variation interface); help only with teacher family
labels (expression without discovery); no help even with oracle grouping
(explicit factorization insufficient); helps related but badly hurts
unrelated (schema too rigid, innovation/refusal required). REVIEWER
PREDICTION: decent chance of working on seen meta-families, but private
innovation will be necessary to avoid forcing every task through S.

## H40 — exact-null private innovation is necessary for fertile sharing

T_i = S(alpha_i) + g_i eps_i with g_i = 0 a literal no-deviation state.
Prediction: on strongly related tasks D*(eps) falls AND C_adapt falls,
without hurting unrelated tasks (which activate innovation). Registered
outcomes: strong benefit (typed schema/argument/innovation channels
justified); storage benefit only; adaptation benefit only (exact-null is
about optimization, not MDL); no benefit (the V3 null-state lesson does not
transfer to this level).

## H41 — the critical quantity is argument identifiability

Not merely T_i = S(alpha_i), but the map few observations -> alpha_i must be
easy. Prediction: C_adapt is proportional to C_identify(alpha), measured by
task-code uncertainty after k samples, Fisher information in alpha, argument
Jacobian conditioning, or alpha recovery error from k examples; more fertile
representations show lower argument error after k shots. If an
identifiability metric predicts Phi while R_effective does not, the standing
diagnostic changes: shared geometry is secondary, identifiable coordinates
are primary. REVIEWER PREDICTION: fairly likely.

## H42 — expressibility and findability are independent axes

E(R, T) = best achievable future-task cost; F(R, T, U) = cost of finding it
with U. Prediction: there exist R_1, R_2 with E(R_1) approximately E(R_2)
but F(R_1) << F(R_2), and possibly the reverse. REVIEWER PREDICTION:
strongly expected to exist. If it does, objectives must carry explicit
search cost: J = D*(R) + C_express + beta * C_find. This is the bridge to
program synthesis: a short program existing in the language is distinct from
the synthesizer finding it.

## H43 — plasticity allocation determines representation level

Prediction: n_free up implies M down, with information migrating into the
shared substrate, and possibly an intermediate n* where the shared basis
stays adaptable, explicit atoms still form, and FACTORIZE becomes
economically viable. STATUS AT REGISTRATION, recorded because the review was
written while the sweep was in flight and its data now EXISTS: the
directional claim is SUPPORTED (mean M fell 7.00 -> 3.67 prospective and
7.00 -> 4.67 replay from free0 to free6, with R_effective rising in all nine
paired comparisons); the intermediate fertile regime did NOT appear (Phi
negative at every plastic setting; FACTORIZE 0/34 scoreable cells). H43's
remaining open content is interpretive, not prospective: whether "allocation
moves the storage level but creates no fertility" is a general law beyond
this operating point. See the V6 ALLOCATION RESULT AND CLOSURE entry.

## H44 — good sharing requires preserving independent innovation

The best representation lies on a Pareto frontier between shared compression
and capacity for cheap specialization; too little sharing raises D* and
hurts transfer, too much raises C_identify and hurts novelty. Prediction:
an intermediate shared/private allocation minimizes
J = L_current + lambda D* + C_future, where the manipulation is the
ARCHITECTURE's sharing capacity, not an objective coefficient — registered
as the better form of H35's question.

## H45 — prospective value should be measured across branching futures

J_option(R) = E_{T' ~ p(T'|H)} C_adapt(T' | R). Prediction:
Phi_branching > Phi_single, especially on held-out families. Gated: do not
run until H37-H41 establish a positive fertile representation. If it works
it is the bridge to dreaming (real future branches -> imagined plausible
branches); if it fails, breadth alone is not the missing mechanism.

## H46 — learned update rules favor fertile representations without future leakage

R_{t+1} = U_phi(R_t, D_t), outer objective min_phi E[sum_t L_preq(T_t) +
lambda D*(R_T)], no future information at update time. Prediction:
C_adapt^{U_phi} < C_adapt^{SGD} on held-out generator families. Registered
outcomes: works across new generators (major evidence for model+optimizer
co-training); works only within the training generator (meta-overfitting);
no effect while an oracle architecture works (update-policy capacity
problem); no effect AND the explicit fertile architecture fails (the grand
hypothesis needs revision). Sequencing: late, not next.

## The decision tree, fixed

    H43 (answered above) -> H37 (answered above: representation branch) ->
        findability:     H38 -> H42 -> H46     (inactive; see H37 status)
        representation:  H39 -> H40 -> H41 -> H44   (ACTIVE)
    either branch positive -> H45 -> compositional language (V7+)

REVIEWER OVERALL PREDICTION, registered verbatim: a hybrid — V6 failed
partly because fertility is relational between representation and update
rule, and partly because task variation lacks a clean fast coordinate
system; H37 removes some but not all of the prospective deficit. STATUS:
still plausible but not localized cleanly. High-budget fitting removes most
of the k=1 endpoint gap for primary Adam and LBFGS, yet a replicated residual
gap remains and abundant-support harm survives every optimizer. The pure
findability account is falsified; a mixed account remains live, while the
registered decision tree makes the fast-coordinate representation branch
H39-H41 the next one to test.

None of H38-H46 opens or implies a sealed block. All are development-stage
hypotheses; any confirmatory run requires its own frozen plan.

# REVIEW 59 (2026-08-21): H37 READ AS OPPORTUNITY LOSS; REPRESENTATION BRANCH CONFIRMED ACTIVE

Registered from `reviews/reviewer-feedback-59.txt`, written after the V6R
result. This entry appends; it registers no new sealed block and opens no
seeds.

## Numbering reconciliation (binding)

Review 59 labels its ladder H39-H42 with a different assignment from the
review-58 tree already registered above. The registered numbers stand. The
review's content maps as follows:

- review-59 "H39" (existence test: explicit S/alpha/eps channels, no teacher
  values, L*_future lower at matched present loss and D*) -> registered H39.
- review-59 "H40" (matched-capacity generic task-code/residual control) ->
  the equal-sized generic-code CONTROL already required inside registered
  H39; it is not a separate hypothesis number.
- review-59 "H41" (argument identifiability predicts C_acquire better than
  R_effective) -> registered H41.
- review-59 "H42" (exact-null innovation, g_i = 0, unrelated tasks not
  forced through the schema) -> registered H40.
- Registered H42 (expressibility vs findability axes) is untouched by
  review 59.

## Reviewer position, registered verbatim in substance

The optimizer-only account is "increasingly implausible"; the V6 prospective
objective damaged the set of useful future solutions reachable through the
task-local interface. Learned optimizers are deprioritized for the main ROW
line (H38/H42/H46 remain registered but inactive). The next earned mechanism
is SHARED SCHEMA + FAST ARGUMENT + PRIVATE INNOVATION, built first as the
smallest ORACLE-FORM architecture on the V6 worlds — not as learner-discovered
decomposition, which is a later question, and not as program synthesis, which
is later still.

## Registered ordered checklist for the H39 existence experiment

To be frozen in the H39 plan before any lifetime runs; listed here so the
order cannot be rearranged after data:

1. present-task parity with the ordinary arm;
2. D* preserved or reduced;
3. near-oracle (k=128, three-optimizer, V6R instrument) future endpoint
   improves;
4. finite few-shot (k=1) acquisition improves;
5. gain specific to related futures (unrelated futures unchanged);
6. alpha identifiable quickly (registered H41 instruments);
7. exact-null eps refuses inappropriate sharing (registered H40);
8. learned library exposes schema economics.

Items 1-5 are the H39 gate; 6-8 belong to H41/H40/H44 and are not H39
pass/fail criteria.

## Long-term criterion, registered as a CANDIDATE, not a rule

Review 59 proposes replacing `PROMOTE iff N * s_bar > D*(A)` with
`Value(A) = compression savings + search savings - lost variation
opportunity`. No instrument for "lost variation opportunity" exists yet;
V6R's k=128 frozen-representation gap is the closest measurement. This is
recorded so that any future claim that the amortization law was "always"
three-term can be checked against the date it was first written.

## Reviewer predictions attached for scorekeeping

- H39 existence test: if it fails with the architecture handed to the
  learner, "the entire schema/argument idea is probably wrong for this
  substrate" (reviewer's own falsification condition).
- H41: identifiability cost tracks C_acquire "much better than R_effective";
  review 58 rated this "fairly likely".
- Registered H40 (exact-null): related tasks use S+alpha, atypical tasks
  activate eps, controls not forced through the schema.

# H39 RESULT (2026-08-21): NOT RUN — CENSUS C0 NEGATIVE IN 3/3 WORLDS

Plan: `H39_EXISTENCE_PLAN.md`, frozen at `b6fc27d`, Amendment 1 at
`16906ff` (appended before any census code or data; corrected the C0 fit set
from leave-one-family-out to all trained family objects, since the F arm
trains on all families and only the siblings are held out). Instrument:
`census_h39_schema.py` at `63a8e9e`. Report: `reports/h39_census.json`.

Registered gate: alpha-only k=128 B1 endpoint through a rank-8 linear schema
over the ordinary learner's own residual vectors, at most 1.5x the ordinary
V6R endpoint, in at least 2 of 3 worlds.

Observed ratios: 3.531, 2.243, 3.305 (alpha-only 0.07860 / 0.03452 / 0.05537
versus ordinary 0.02226 / 0.01539 / 0.01675). 0/3 worlds pass. Per the
frozen verdict table: **H39 NOT RUN: census negative.** No factorized or
generic-control lifetime was launched. H39 is neither supported nor
falsified; its existence lifetimes were not licensed.

Instrument non-vacuity: every fit reduced the k=0 query loss 3-10x and the
curves are flat from update 1,000 to 2,000; the unit tests include a zero-
channel companion guard.

Exploratory calibration, NOT registered (`reports/h39_census_exploratory_
rank16.json`, `..._rankmax.json`): at rank 16 the ratios are 3.441, 2.236,
3.078; at the MAXIMUM available rank — the full affine span of every live
residual and promoted abstraction in the artifact (26, 12, 34 dimensions) —
they are 3.075, 2.250, 2.806. The shortfall is therefore not a rank-8
limitation: the held-out siblings' best residual solutions lie OUTSIDE the
affine span of the ordinary learner's residual population. A contributing
fact is that the ordinary lifetimes retired 39/64, 56/64, and 32/64 family
tasks, so the population is small, and in worlds 0 and 2 its spectrum is
flat (rank-8 variance 0.67 and 0.51, no knee).

Status of the branch: the representation branch H39 -> H40 -> H41 -> H44
is not advanced. The census is a statement about a schema fitted POST HOC
to a finished ordinary learner; it does not measure what a jointly trained
schema would contain. Any successor plan must say how the schema is to be
obtained other than from the final residual population, and must be frozen
before running.

# CORRECTION (2026-08-21) to the H39 RESULT entry: "siblings" are unseen-family members

The H39 RESULT entry and `H39_EXISTENCE_PLAN.md` describe the held-out
future tasks as "siblings" of trained families. Per `meta_world.py`, at
`r_meta = 1` every family operator lies in one shared rank-2 functional
subspace, and `novel_family_tasks` are members of two families the lifetime
never trains on; held-out members of SEEN families were found
non-discriminating in V6 design. Census C0, its exploratory calibrations, and
the V6R anchors all used `novel_family_tasks`, so every number stands. The
corrected reading is stronger, not weaker: the unseen family's operator is
in the span of the trained families' teacher operators by construction, and
the ordinary learner's residual population does not contain it at any rank.
The H39 existence plan's rationale for `a = 8` ("four rank-2 family
subspaces") was also wrong about the generator; the oracle-form schema rank
is 2. See `H39_PILOT_PLAN.md` Amendment 2.

# H39 PILOT RESULT (2026-08-21): BRANCH C — PRIVATE RELEARNING, NOT A FERTILE ARGUMENT

Plan: `H39_PILOT_PLAN.md` frozen at `effaf6b`; Amendments 1-3 appended and
re-frozen before the corresponding data was read (eps init stationarity;
pooled a=2 primary after the unseen-family correction; alpha-only fit freezes
eps at init rather than zero). Report: `reports/h39_pilot.json` (EXPLORATORY,
world 0). The first scorer run was refused by the registered non-vacuity
check (alpha did not move) and is preserved as
`reports/h39_pilot_discarded_stationary_protocol.json`.

Preconditions: the ordinary history rerun is bitwise identical to
`artifacts/v6_clean/ordinary/world_0/lifecycle` (loss -191,906.786); the
ordinary V6R k=128 anchor (0.02226) reproduced to 1e-12; every non-vacuity
check passes for both factorized arms.

Primary arm, pooled a=2 (the oracle form): present parity PASS (+302 nats
versus ordinary). Alpha-only k=128 endpoint 0.0931 = **4.18x** ordinary
(Adam 0.05: 4.17x, LBFGS: 4.17x) — FAIL against 1.5x. Full task-local fit
(code + alpha + eps) k=128 = 1.063x ordinary, within the registered 1.2x.
Branch **C**: the architecture preserved the ability to relearn privately;
the jointly formed linear schema provides no cheap coordinate for the unseen
family. Secondary arm, pooled a=8: parity +460 nats; alpha-only 3.22x
(robust 3.21x, 3.20x); full fit 0.892x ordinary.

Channel use, end of lifetime, live family tasks: zeroing W alpha and eps
together moves mean NMSE from 0.00303 to only 0.00310 (a=2) — the entire
residual channel carries about 2% of the fit; 56/64 (a=2) and 36/64 (a=8)
family tasks were retired into abstraction references, for which neither
channel fires. The registered `schema_share` (0.836 at a=2; undefined at
a=8 where ablation improves NMSE) is a ratio of these small differences and
is reported, not leaned on.

Historical-span diagnostic (ordinary arm, pre-retirement residuals of all
64 family tasks): alpha-only ratios 4.02 (rank 8), 3.82 (rank 16), 2.75
(rank 63). Registered reading: **ordinary wake never formed those
directions**; retirement did not discard them. This matches the reviewer's
stated prior.

Reviewer-prediction scorekeeping (review 60): A ~50%, partial ~30%,
insufficient ~20%. Observed: not A; the alpha-only endpoint is WORSE than
the post-hoc census (4.18x versus 3.53x on the same world), so "helps but a
gap remains" is not supported either. Closest registered outcome: "simple
linear schema fundamentally insufficient", via branch C.

Licensing: per the plan, branch C licenses nothing. H40-H44 are not
advanced. The representation branch of the review-58 tree is not falsified
in general — only the LINEAR pooled schema at this operating point — and the
reviewer's registered next direction (nonlinear parameterized operators /
conditional primitives) requires its own frozen plan.

# H39b PILOT RESULT (2026-08-21): BRANCH U BY THE FROZEN TABLE; THRESHOLD MISCALIBRATED; FIRST ARGUMENT CHANNEL THAT IS USED

Plan: `H39B_PSLOT_PILOT_PLAN.md` frozen at `83ac418` (no amendments).
Report: `reports/h39b_pslot_pilot.json` (EXPLORATORY, world 0). Instrument
and scorer at `6f33a2b`/later.

Preconditions: the frozen-argument control P2-frozen reproduces the ordinary
V6 artifact BITWISE on every ordinary tensor and in loss (-191,906.786), so
the only difference between P2 and ordinary is the argument channel. The
ordinary anchor (k=128 0.02226; per task 0.02672 / 0.01780) reproduced to
1e-12. All non-vacuity checks pass for both arms.

Primary arm P2 (K=2): present-task loss -192,413.8, i.e. **507 nats BETTER
than ordinary** (parity PASS). Alpha-only k=128 = 3.94x ordinary (robust
3.92x, 3.92x): FAIL against 1.5x. Full task-local fit k=128 = 0.936x
ordinary. Channel use over all 64 family tasks: max-step mean route mass on
P 0.093 (uniform reference 0.083); alpha-zeroed NMSE ratio 1.381.
Secondary arm P8 (K=8): loss -192,934.5 (**1,028 nats better**); alpha-only
k=128 = **1.89x** (robust 1.88x, 1.88x); per task 0.0624 / 0.0217 against
ordinary 0.0267 / 0.0178; full fit 0.790x ordinary; max-step route mass
0.169; alpha-zeroed ratio 2.677.

Verdict by the frozen table: **U** — `route_mass_P_max_step < 0.2`.

ANNOTATION, appended rather than re-judged: the plan's P-CARRIES and
UNUSED thresholds (route mass on P >= 0.5 / < 0.2) were registered without
checking the baseline learner's route concentration. The ordinary learner's
routes are diffuse — mean maximum coefficient 0.44 / 0.29 / 0.32 by step,
mean mass on any one slot about 0.08-0.10 — so >= 0.5 on a single slot was
unattainable for this learner and < 0.2 is near the uniform reference. This
is the same error class as the S0 `p_reuse >= 0.5` bound (learnings). The
functional criterion registered alongside it, alpha-zeroed ratio >= 1.25,
PASSES in both arms (1.38, 2.68). The route-mass criterion is therefore
reported as miscalibrated, and the branch U description "the learner never
routed family tasks through P" is NOT supported by the functional evidence.
No branch is re-assigned; the substantive readings below are exploratory.

What the pilot shows regardless of the table: (1) an argument channel in
the basis is the first one this project has built that the learner USES
and that LOWERS present-task cost; (2) the full task-local interface
becomes better than ordinary (0.79-0.94x); (3) the alpha-only gap falls
from 3.5x (post-hoc census) and 4.2x (residual schema) to 1.89x at K=8,
still short of 1.5x; (4) K=8 beats K=2 on every endpoint, so the
generator's rank-2 coordinate is not the learner's coordinate.

Historical-span diagnostic unchanged (2.75x at full rank). Licensing: none.
A successor must (a) register the channel-use criterion against the
baseline's measured route concentration, (b) treat K as an independent
variable, and (c) be frozen before running; worlds 1-2 remain unopened.

Correction to the entry above (same day, before any further use): the
ordinary per-task k=128 anchors are 0.02524 / 0.01928 (mean 0.02226), not
"0.02672 / 0.01780" as written. P8's per-task alpha-only endpoints 0.0624 /
0.0217 therefore sit at 2.47x / 1.13x; the mean ratio 1.89x and every
decision are unaffected.

# H39c RESULT (2026-08-21): VERDICT P — THE IN-BASIS ARGUMENT IS REAL, LEARNED, AND CAPACITY-LIMITED AT K <= 16

Plan `H39C_KSWEEP_PLAN.md` frozen at `1e99904`, no amendments. Report
`reports/h39c_ksweep.json`. 15/15 cells completed with zero failures; all
three ordinary anchors reproduced to 1e-12; every cell passed the fail-closed
non-vacuity checks (G_8's argument matrices bitwise at init; U_k moved in
every P_K; alpha moved in every fit).

Alpha-only k=128 ratio to the ordinary endpoint (worlds 0 / 1 / 2):

    K=2   3.94 / 2.53 / 3.64
    K=4   3.56 / 2.15 / 2.49
    K=8   1.89 / 2.02 / 1.57
    K=16  1.75 / 1.58 / 1.35
    G_8   3.32 / 2.84 / 3.22   (U_k frozen at init, alpha learns)

Robustness optimizers agree within 0.02 everywhere. TREND: non-increasing in
K in 3/3 worlds. LEARNED DIRECTIONS: G_8 - P_8 = +1.44 / +0.82 / +1.65
(3/3 positive, mean 1.30 > 0.2); G_8's alpha-zeroed NMSE ratios are
1.03-1.06 — the frozen random channel is essentially unused — so the effect
is the learned U_k, not K extra task-local scalars. Present-task loss
improves monotonically with K in every world (K=16: -1,119 / -708 / -844
nats); the full task-local future interface beats ordinary in 13/15 cells
(K=16: 0.75 / 0.88 / 0.73). FERTILE_K: no K reaches 1.5x in >= 2 worlds;
K=16 passes in world 2 only (1.35).

Channel use: alpha-zeroed ratios 1.37-3.59 for every P_K (pass); the
baseline-relative route-mass term (>= 2x ordinary slot-12 mass) is not met
in any cell, though P_8 / P_16 reach 0.96x / 0.91x of it in world 2. The
verdict does not depend on that term: fertile_K already fails on the
ratio. Registered as a strictness observation, not re-judged.

Verdict by the frozen table: **P**. Per the plan this licenses a larger-K
or multi-slot development plan, NOT confirmation. Seeds 700-729 remain
closed. The gap has fallen from 3.5x (post-hoc census) / 4.2x (residual
schema) to a three-world mean of 1.56x at K=16 with no sign of saturation
between K=8 and K=16.

# H39d RESULT (2026-08-21): VERDICT A VIA THE TWO-SLOT ARM; SINGLE SLOT SATURATES

Plan `H39D_CAPACITY_PLAN.md` frozen at `c6b1b7b`, no amendments. Report
`reports/h39d_capacity.json`. 12/12 cells completed with zero failures;
anchors reproduced to 1e-12; every cell passed fail-closed non-vacuity
(both slots' argument matrices moved, both slots' alphas nonzero, alpha
moved in every fit). The first scorer invocation crashed on serializing a
two-slot alpha before writing any report; the fix (flatten) touched no
numerics.

Alpha-only k=128 ratio to ordinary (worlds 0 / 1 / 2; mean):

    P16 (H39c)  1.75 / 1.58 / 1.35   1.56
    P32         1.74 / 1.56 / 1.47   1.59
    P64         1.71 / 1.54 / 1.45   1.57
    M2K16       1.38 / 1.79 / 1.60   1.59
    M2K32       1.27 / 1.74 / 1.36   1.46   <- fertile in worlds 0 and 2

Every arm passes parity and the functional usage criterion (alpha-zeroed
NMSE ratios 2.4-4.4); present-task loss improves in every cell, most for the
two-slot arms (M2K32: -1,991 / -975 / -1,162 nats); the full interface beats
ordinary in 12/12 cells (0.68-0.87x).

Decision rules: fertile_M2K32 TRUE (2/3 worlds <= 1.5 with robustness and
usage). Single-slot TREND holds in 2/3 worlds but is essentially FLAT
(means 1.56 -> 1.59 -> 1.57): the single linear-in-U slot has saturated at
K >= 16. SLOT_STRUCTURE is NOT supported (M2K16 < P32 in 1/3 worlds; M2K32
< P64 in 2/3). Improvement of the best mean over H39c: +0.104.

Verdict by the frozen table: **A**. Per the plan this licenses only the
WRITING of a frozen confirmation plan on seeds 700-729 around M2K32, with
the frozen-direction control and a parity gate. Seeds 700-729 are NOT
opened by this entry.

CAVEATS, registered with the verdict: (1) A is met at the minimum — one arm,
two worlds, margins 0.23 and 0.14 below threshold, and world 1 is WORSE
under both two-slot arms (1.74-1.79) than under any single-slot arm. (2)
The +0.104 improvement clears the P+ line by 0.004. (3) The second slot's
contribution is not monotone in K per world (M2K16 loses to P32 in two
worlds). (4) M2K32 adds 8,192 shared scalars to a 3,576-scalar basis; D* is
reported, not gated. A confirmation plan is the correct instrument for
exactly this situation: the development evidence is positive but marginal,
and only a sealed 30-world block with a preregistered interval can decide
whether the two-slot effect is real.

# H39 CONFIRMATION BLOCK OPENED (2026-08-21); REVIEW 61 → AMENDMENT 1 BEFORE ANY CELL WAS READ

`H39_CONFIRMATION_PLAN.md` was frozen at `1c98017` after PI approval and
the 90-lifetime block on seeds 700-729 launched (`tools/run_h39_confirmation.py`,
pool of 3, prereg check enforced at launch). Review 61 arrived minutes later
and asked for one change to the decision rule; since the change touches
only the scorer and no sealed artifact had been opened or scored, it was
appended as Amendment 1 and the plan re-frozen at `f78f209` (current hash in
`check_prereg.py`). The scorer (`score_h39_confirmation.py`) implements the
amended rule and was committed before any sealed number existed.

Registered decision rule (final): E1 mean(R_G − R_M) > 0, CI excludes 0,
predicted [0.8, 2.2]; E2 geometric mean of R_M in [1.2, 1.8] with its CI
below 1.8, the 1.5x fraction reported as C0 continuity only; E3 mean
present-task gap < 0, CI excludes 0, predicted [−2,000, −500] nats; E4 mean
full-interface ratio < 1, CI excludes 1, predicted [0.65, 0.90]; E5
alpha-zeroed ratio ≥ 1.25 in ≥ 27/30 worlds. CONFIRMED = all; CONFIRMED-
RELATIVE = E1/E3/E4/E5 with E2 missing its interval; FAILED = E1, E3, or
E5 fails. Interval misses with passing signs are PARTIAL, never upgraded.
Scope: existence and use, not discovery.

Our prediction, registered before scoring: CONFIRMED-RELATIVE more likely
than CONFIRMED, driven by world-to-world spread in R_M (development 1.27 /
1.74 / 1.36); E1, E4, E5 pass; E3 passes with its mean inside [−2,000, −500].
Reviewer 61's predictions are in the plan's Amendment 1.

# H39 SEALED RESULT (2026-08-21, seeds 700-729): CONFIRMED — WITH THE MARGIN AND THE AMENDMENT STATED

Report `reports/h39_confirmation.json`, scorer `score_h39_confirmation.py`
at `aa5a5b2`, plan `H39_CONFIRMATION_PLAN.md` Amendment 1 (`f78f209`).
90/90 cells completed with zero failures; all records and protocols
validated; every cell passed the fail-closed non-vacuity checks; prereg
check passed at launch and at scoring.

    E1  mean(R_G - R_M) = 0.886   CI [0.717, 1.054]   pred [0.8, 2.2]   PASS
    E2  geomean R_M     = 1.636   CI [1.495, 1.7997]  pred [1.2, 1.8]   PASS
    E3  mean L          = -1,545  CI [-1,649, -1,435] pred [-2000,-500] PASS
    E4  mean F          = 0.815   CI [0.764, 0.866]   pred [0.65, 0.90] PASS
    E5  used            = 30/30 worlds (alpha-zeroed ratio 2.86-4.34)   PASS

    C0 continuity: fraction of worlds with R_M <= 1.5 = 0.433 (13/30);
    arithmetic mean R_M 1.696; per-world R_M min 1.084, median 1.582, max
    3.499; 24/30 worlds below 2.0. R_G < R_M in one world (717); F > 1 in
    two (710, 728).

Verdict by the frozen (amended) table: **CONFIRMED**. All five estimands
pass on sign, bootstrap interval, and predicted interval. No PARTIAL marks.

TWO THINGS STATED WITH THE VERDICT, NOT AFTER IT.

1. The E2 bootstrap upper bound is 1.7997 against a registered ceiling of
   1.8 — a margin of 0.0003. The point estimate (1.636) sits inside its
   interval with room; the interval test did not. Had the CI crossed 1.8
   the verdict would have been CONFIRMED-RELATIVE. The E2 magnitude claim
   is therefore confirmed at its registered bound and not one digit
   stronger.
2. The amendment changed the verdict. Under the ORIGINAL E2 rule
   (fraction of worlds with R_M <= 1.5 at least 0.5) this block reads
   0.433 and the verdict would have been CONFIRMED-RELATIVE. Amendment 1
   was registered before any sealed cell was read or scored, on the
   review-61 argument that 1.5 is an inherited operational threshold with
   no theoretical meaning and that the magnitude is the claim; the
   reviewer predicted the fraction would be the least stable quantity, and
   it was. Both verdicts are recorded here so no reader has to reconstruct
   this.

What is confirmed, as the plan states it: on 30 unseen worlds, two routed
parameterized operators P(alpha) with K = 32 LEARNED argument directions,
formed online under the ordinary objective with no family labels, (i) make
an unseen-family member expressible through the arguments alone at a
geometric-mean 1.64x the ordinary full-residual cost — an upper bound on
multiplicative opportunity loss of 1.8 at 95%; (ii) do so because the
directions are learned (a matched fixed-direction channel is 0.89 worse in
ratio, 29/30 worlds); (iii) lower present-task cost by 1,545 nats on
average, in every world; (iv) leave a full schema + innovation interface
18.5% better than ordinary on the future task, in 28/30 worlds; and (v)
are used (zeroing the arguments raises family NMSE 2.9-4.3x in every
world).

What is NOT confirmed: discovery (the architecture was supplied); the 1.5x
absolute level (13/30 worlds); any description-length economy of the
argument matrices (8-bit proxy only); slot structure at matched capacity.

Reviewer-61 scorekeeping: E1 "very likely" — passed, near its lower
predicted edge; E3 "likely, with world variability" — passed, every world
negative, mean inside its interval; E4 "cleanest strong positive" — passed
with the tightest relative interval; E5 "very likely" — 30/30; E2 geomean
"about 1.4-1.7" — 1.636; fraction "least stable" — 0.433, below the old
bar. Our own registered prediction (CONFIRMED-RELATIVE more likely) was
wrong under the amended rule and right under the original one.

# REVIEW 62 (2026-08-22): DISCOVERY REGISTERED AS H47-H49; PRE-DESIGN AUDIT OF THE SEALED REPORT

Filed as `reviews/reviewer-feedback-62.txt`. Registers the next rung and the
reviewer's predictions. Nothing here opens a seed or licenses a run; each
of H47-H49 needs its own frozen development plan on seeds 0-9.

## H47 — membership discovery (review 62 D1)

With the number of parameterized slots FIXED at the confirmed architecture
(two, K = 32) and NO family information of any kind, the learner discovers
which tasks share a slot well enough that its economics approach the
supplied-architecture arm: J_present, R_alpha, R_full within registered
tolerances of the confirmation arm M on the same worlds. Teacher membership
recovery (ARI / NMI / route agreement) is diagnostic, never deciding.
Reviewer prediction: likely solvable; soft or annealed routing with an
MDL/usefulness pressure beats hard early commitment. Note for design: the
confirmed arm M already used NO family labels (pooled slots; oracle
grouping was withdrawn in H39 pilot Amendment 2) — so membership in M is
already discovered by soft routing. H47 must therefore be stated as a
comparison against a labelled-routing oracle (tasks told which slot), not
against M, or it is already answered. To be resolved in the H47 plan.

## H48 — cardinality discovery (review 62 D2)

Given a candidate pool of K_max parameterized slots and an explicit charge
for active ones, J = L_preq + lambda D*(active schemas) + lambda D*(routes,
arguments, innovation), the number of ACTIVE parameterized objects tracks
the economic recurrence condition (birth when N s_bar_schema > D*(S))
rather than the teacher count or the available capacity. Controls: fixed
too-few, fixed correct, fixed too-many, discovered. Discovery wins only if
it approaches the oracle architecture without using all available
capacity. Reviewer prediction: harder; failure modes are too many objects
(local specialization is easy) or too few (a flexible schema absorbs
several families); the D* charge should matter a lot. A granularity sweep
F_schema in {1, 2, 4, 8} at constant support per schema tests whether the
discovered count tracks F.

## H49 — representation-type discovery (review 62 D3)

The learner chooses per recurring computation among ordinary private
object, parameterized schema + argument, and private innovation, and the
choice tracks economy and future usefulness. Not next. Reviewer prediction:
much harder; probably requires a sleep/consolidation decision rather than
pure online gradient descent.

Binding safeguard for all three (review 62): reward economy and future
usefulness, never teacher-looking grouping; a grouping that differs from
the teacher but yields J_present <= J_oracle and C_future <= C_oracle is a
valid discovery. Functional/economic equivalence before ontology recovery.

## Pre-design audit: review 62's six attack points, answered from the sealed report where possible

(2) DOES E3 REFLECT CAPACITY OR OPTIMIZER BUDGET? No. The frozen-direction
arm G has exactly M's parameter count, per-task scalars, optimizer groups,
and budget; its present-task gap is +53 nats mean, negative in 12/30
worlds, range -827 to +834 — i.e., nothing. M is -1,545 in 30/30. The
present-task gain is the learned directions.
(3) DOES E4 SURVIVE A MATCHED TASK-LOCAL BUDGET? Partly. G's full-interface
ratio is 0.917 (22/30 worlds below 1), M's 0.815. So about half of M's
full-interface gain over ordinary is available to a matched fixed channel
(the 64 extra task-local scalars) and about half (paired M - G = -0.10) is
the learned directions. E4 stands as registered (M vs O) and is now also
stated against G: the learned-direction share of the full-interface gain
is ~0.10 in ratio. This qualification is recorded with the result.
(6) ORACLE GROUPING? None in the sealed block. M and G use two POOLED
slots; no family label, family parameter, or grouping enters any arm. The
only supplied structure is the architecture (two parameterized slots,
K = 32). "Parameterized representation" is qualified as
architecture-supplied, not supervised.
(5) E2 TRANSPARENCY: both verdicts and the 0.0003 margin are in the H39
SEALED RESULT entry; nothing further to add.
(1) CENSUS VS ONLINE APPLES-TO-APPLES and (4) ASYMMETRIC COMPENSATION IN
THE ALPHA-ZERO ABLATION are left for an outside reviewer. For (1), the
two measurements share worlds 0-2, futures, instrument, support, and
baseline, but differ in the learner (O's population versus M's slots) and
in the alpha-only protocol's eps (zero in the census, task-free init
online); a version of the census run ON M's final argument matrices would
close the gap and is cheap. For (4), the ablation measures reliance
without re-adaptation; the alpha-only versus full future fits partially
address compensation, but a "zero alpha then re-fit everything else" cell
on the trained family tasks has not been run.

G's own alpha-zeroed ratio is 1.29 in the sealed block (two slots), versus
~1.05 for single-slot G_8 in development: a fixed random two-slot channel
is slightly used, which is consistent with E4's partial budget share.

# STAGE A RESULT (2026-08-22): BOTH AUDITS PASS; "MADE, NOT MINED" STANDS IN ITS NARROWED FORM

Plan `H39_NEXT_STEPS_PLAN.md` Stage A, frozen with Amendments 1-2 before
the registered run (`27e5a36`). Report
`reports/h39_confirmation_followups.json`. Reads only the 30 sealed
ordinary and M artifacts and the sealed report; no new lifetimes.

A1 — post-hoc extraction versus online formation, same worlds, same
futures, same instrument (geometric means over seeds 700-729):

    online alpha-only, M (sealed E2)             1.636
    census on O's realized population, max rank  2.592   (+0.96)
    census on M's realized population, max rank  6.334   (+4.70; rank 8: 6.714)

Registered rule: PASS iff both census geomeans exceed online M by >= 0.5.
Both do. The O-census beat online M in 2/30 worlds (700, 728); its
per-world range is 1.52-5.53; O's realized populations held 11-36 objects.
Verdict: **PASS**. Registered sentence (Amendment 1): useful coordinates
were not recoverable from the final EXTENSIONAL task-object population;
they had to be maintained in an explicit intensional channel during
learning. Not claimed: that nothing useful can be mined from the finished
M learner — its learned argument matrices are in it and are what the
online fit uses. The M-population census at 6.3x is consistent with the
confirmation's E5: in M the family structure lives in the arguments, and
M's private residuals carry even less of it than O's.

A2 — compensation at matched re-fit budget (Amendment 2: alpha-zeroed
re-fit / alpha-free re-fit, both 2,000 updates on the task's own 128
examples): mean of world medians **2.014**, per-world medians 1.69-2.54,
all finite, maximum plateau change between updates 1,000 and 2,000 of
3.9e-4 NMSE. Above the 1.50 line, so the robustness band was not entered
and no second optimizer was required. Verdict: **PASS**. Re-optimizing
route and private residual with the arguments removed recovers less than
half of what the arguments carry. E5's "causally used" reading is kept,
now with the qualification it needed: used, and not replaceable by the
other task-local pathways at matched budget under one finite optimizer
(2.0x is far from the 1.25 bar; H37-style agreement was not required by
the rule and was not run).

Predicted intervals: A1 census(M) [2.2, 3.5] — MISSED high (6.33; we
under-predicted how little family structure M's residuals hold); census(O)
[2.2, 3.5] — 2.59, inside. A2 [1.4, 2.5] — 2.01, inside. The A1 miss is a
prediction error on a diagnostic quantity and does not touch the rule.

Stage A gate: satisfied. Stage B (H47) may now be frozen as its own plan,
with L as an exact route-mask oracle, H_early / H_late, and relative
tolerances set after measuring M's route statistics on worlds 0-2.

# H47 BASELINES (2026-08-22): M DOES NOT ASSIGN TASKS TO SLOTS, AND THE WORLD HAS NO MEMBERSHIP TO DISCOVER

`reports/h47_baselines.json` (`audit_h47_baselines.py`, read-only on the
H39d two-slot K=32 artifacts, worlds 0-2). Conditional route entropy over
the two parameterized slots at the dominant step: late means 0.922 /
0.943 / 0.949 bits of a 1.0 maximum (medians 0.974 / 0.974 / 0.990);
early 0.944 / 0.961 / 0.973. Median margins 0.19 / 0.19 / 0.12. Teacher-
family ARI 0.00 / 0.03 / -0.00, NMI 0.04 / 0.05 / 0.02. Economics: J gap
-1,991 / -975 / -1,162; R_alpha 1.27 / 1.74 / 1.36; R_full 0.71 / 0.82 /
0.76. Cross-world SD of log R_alpha 0.136, of log R_full 0.060.

Finding, registered: the confirmed architecture's family representation
is one DISTRIBUTED 64-direction argument channel spread across two routed
operators; no task commits to a slot, early or late, in any world. And
the generator (`meta_world.family_operators`) places every family
operator, trained or unseen, on one circle in a single rank-2 subspace of
U-space at `r_meta = 1`, so the {0,1} -> S1, {2,3} -> S2 split in the
Stage B design was an arbitrary partition of a continuous family, not a
teacher fact. H47 as "the economic price of discovering membership" is
ill-posed on this world: there is no membership. Review 64's baseline
step caught this before a plan was frozen.

Consequences: (1) E1 and E5 of the sealed result were produced by
distributed arguments, not discovered clusters — consistent with every
number and stated now so no later reading invents clusters; (2) H47 is
redrafted in two parts (`H47_MEMBERSHIP_PLAN.md`, DRAFT): B1, the cost of
discreteness and of premature commitment on the existing world (M,
L_arbitrary, H_early, H_late), testable now; B2, true membership on a
world with two disjoint family subspaces, requiring a generator extension
`schema_groups` whose `G = 1` case must reproduce the current world
bitwise before any lifetime. Neither part is frozen.

Registered predictions for B1: L_arbitrary a COST on R_alpha (32 directions
per task instead of 64; H39d single-slot K=32 1.59 versus two-slot 1.46),
NEUTRAL on J and R_full; H_early a COST on R_alpha, H_late NEUTRAL — the
premature-commitment pattern. For B2, review 64's prediction stands as
written (J and R_full neutral, R_alpha taxed: innovation buffers
imperfect discovery), to be re-registered with that world's baselines.

# REVIEW 66 (2026-08-22): H39 REREAD AS A CONTINUOUS MANIFOLD; B1 FROZEN; H48 SPLIT

Filed as `reviews/reviewer-feedback-66.txt`. Registered reading of the
sealed H39 result: joint learning created an intensional CONTINUOUS
coordinate system P(alpha), alpha in R^64, over one family of related
computations; it did not discover clusters (none exist in the confirmed
world). A new level enters the representation ladder between private
solutions and discrete primitives: the continuous parameterized manifold.

B1 is frozen with `H47_MEMBERSHIP_PLAN.md` Amendment 1: the cost of
imposing discrete commitment on a continuous family, arms M / L_arb /
H_early / H_late, result matrix CONTINUOUS / COMPILE-AFTER-FORMATION /
WRONG-ONTOLOGY / REDUNDANT, tolerances from the measured baselines.
Predictions registered in the plan (ours: COMPILE-AFTER-FORMATION with
L_arb also costly on R_alpha; review 66: M < H_late < H_early on R_alpha,
L_arb > M).

H48 is split: H48a discrete schema cardinality (functional manifold
count, never occupied slots), H48b within-schema dimensionality; both
under one D*. B2 acquires generator tests (G = 1 bitwise; oracle
functional-separation audit) before it can be frozen.

# H47 B1 RESULT (2026-08-22): MIXED BY THE TABLE; THE PREDICTED ORDERING HOLDS IN SIGN AT SUB-TOLERANCE MAGNITUDE

Plan `H47_MEMBERSHIP_PLAN.md` Amendment 1 (B1), frozen `11aff52`. Report
`reports/h47_b1.json`, scorer `score_h47_b1.py`. 9/9 new cells completed
with zero failures; M reused from H39d. Non-vacuity: L_arb masked 64/64
family tasks in every world; H_early / H_late reached median conditional
entropies of 0.004-0.011 bits (target <= 0.20) at the registered final
temperature 0.1, within 0.05 bits of each other (pair comparable); alpha
moved in every fit; argument matrices moved in every arm.

Per world (J relative to M in nats; R_alpha; R_full; median entropy bits):

    world 0   M  +0     1.272  0.710  0.912 | L_arb +725 1.458 0.593 0.000 | H_early +405 1.449 0.704 0.007 | H_late +210 1.318 0.752 0.004
    world 1   M  +0     1.741  0.823  0.939 | L_arb +676 1.909 0.958 0.000 | H_early +245 1.859 0.938 0.004 | H_late +137 1.909 0.881 0.006
    world 2   M  +0     1.355  0.757  0.960 | L_arb +654 1.616 0.781 0.000 | H_early +134 1.537 0.711 0.004 | H_late  +97 1.328 0.806 0.011

Classifications by the frozen rules (COST needs >= 0.25 of |J_M - J_O|, or
log-ratio >= +0.15 on R_alpha / +0.08 on R_full, in >= 2 of 3 worlds):

    L_arb    J COST (0.36 / 0.69 / 0.56)   R_alpha NEUTRAL (+0.137 / +0.092 / +0.176)   R_full MIXED (-0.18 / +0.15 / +0.03)
    H_early  J NEUTRAL (0.20 / 0.25 / 0.12) R_alpha NEUTRAL (+0.130 / +0.066 / +0.127)  R_full NEUTRAL
    H_late   J NEUTRAL (0.11 / 0.14 / 0.08) R_alpha NEUTRAL (+0.036 / +0.092 / -0.020)  R_full NEUTRAL

Label: **MIXED** (no row of the matrix is satisfied: L_arb is a COST on J
but not on R_alpha; neither H arm is a COST on anything).

What the numbers say, stated beside the label and not in place of it:
- The ordering predicted by review 66 and by us, M < H_late < H_early on
  R_alpha, holds in sign in every world on the means (dlog R_alpha 0.036 /
  0.108 / 0.135 for H_late / H_early / L_arb) and on J (+148 / +261 / +685
  nats), but every hardening effect on R_alpha sits BELOW the registered
  tolerance of +0.15 log units. Forcing one slot per task costs about
  10-15% in alpha-only future acquisition and 7-25% of M's present-task
  gain over ordinary; committing late costs roughly half of committing
  early. The effects are real in direction and small in size.
- L_arb is the only arm with a registered COST: an arbitrary partition
  imposed from task onset forfeits 36-69% of M's present-task gain — the
  largest effect in the block — while leaving alpha-only acquisition only
  ~14% worse. On this world, imposing the wrong ontology costs the
  PRESENT more than it costs the future.
- The tolerances were set at about one cross-world SD of M (0.136 on log
  R_alpha). The measured effects are of that same size, so a three-world
  block with this rule cannot resolve them; that is a property of the
  rule we froze, not a retrospective complaint. B2, or more worlds, would.

Scorekeeping: review 66 — ordering right in sign (M < H_late < H_early;
L_arb > M), magnitudes below its implied "cost" expectation; ours —
L_arb COST on R_alpha: no (+0.135 mean, under 0.15); H_early COST on
R_alpha: no; H_late NEUTRAL: yes. The registered COMPILE-AFTER-FORMATION
reading is not licensed; the data are closest to "discretization after
learned directions is cheap, and earlier is a little less cheap".

Licensing: B1 licenses nothing by itself. B2 (true membership on a two-
subspace world) proceeds as designed, with the generator tests required
by review 66 before freezing.

# H47 B2 OPPORTUNITY GATE (2026-08-23): NO-OPPORTUNITY — THE LEARNER ABSORBS TWO ORTHOGONAL FAMILIES INTO ONE DISTRIBUTED CHANNEL

Plan `H47_MEMBERSHIP_PLAN.md` Amendments 2-3 (frozen before any B2
lifetime). Report `reports/h47_b2_gate.json`; teacher gates
`reports/h47_b2_world_gates.json` (PASS 3/3). 6/6 cells completed; all
non-vacuity checks passed (L_true masked 64/64 family tasks onto their
GROUP's slot in every world; argument matrices and alphas moved in every
arm and fit).

The G = 2 world has two ORTHOGONAL rank-2 family subspaces (cross-group
least-squares residual 1.0; held-out families exactly in their group's
span; group classification from teacher behaviour 1.000). Membership is
real and, at the teacher level, perfectly separable.

Membership tax, log E_alpha(M) - log E_alpha(L_true), k=128 B1 (robust
optimizers within 0.002): **+0.271 / +0.099 / -0.027** (worlds 0 / 1 / 2).
Gate: >= +0.15 in >= 2 of 3 worlds — **1/3**. Verdict **NO-OPPORTUNITY**;
per the plan, H_early / H_late are NOT launched on this world.

Secondary: full-interface tax +0.159 / +0.094 / +0.058 (L_true better,
small, consistent); present-task J(M) - J(L_true) = -479 / -529 / -522
nats (M BETTER in every world: the mask costs the present). M_G2's route
diagnostics against the true group labels: median conditional entropy
0.913 / 0.940 / 0.956 bits of 1.0, ARI -0.01 / -0.01 / 0.05. The learner
did NOT separate the two groups even though they exist and are
orthogonal; it again used both slots as one distributed 64-direction
channel — and paid only a small, inconsistent alpha-only tax and NO
present-task cost for doing so.

Reading, registered: at this argument capacity (two slots x K = 32), one
distributed channel is expressively sufficient for the union of two
rank-2 family subspaces, so discrete identity buys nothing the learner
needs. Naming two manifolds is not cheaper than stretching one when the
one has 64 directions to stretch with. This is the amortization question
review 67 deferred ("when does it become cheaper to name two manifolds
than to stretch one?") answering itself at the generous end: not here.
It is also H48b's variable (within-schema dimensionality) showing up
before H48a (schema count) was even asked.

Scorekeeping: review 67 predicted R_alpha,M > R_alpha,L_true "by a
measurable amount" — true in 2/3 worlds but below the registered gate in
2/3; and J_M ~ J_L — wrong in direction: M beats L on J in 3/3. Ours
("gate passes; M_G2's entropy falls well below 0.93 and group ARI rises
above 0.5") — wrong on all three counts. The learner does not find
orthogonal groups because it does not need to.

Licensing: nothing. The registered next question, for a separate frozen
plan: make discrete identity ECONOMICALLY necessary by restricting
argument capacity — K per slot at or near the group rank (K = 2 or 4), so
that one distributed channel can no longer absorb both groups — and
re-run the gate there; if membership then has value, B2's H arms follow
on that world. A separation knob (review 67's rho_group) remains
deferred.

# H48b RESULT (2026-08-23): MIXED BY THE TABLE — THE FUTURE CHANNELS PAY FOR DISCRETE IDENTITY AT K <= 8; THE PRESENT NEVER QUITE DOES

Plan `H48B_WIDTH_SWEEP_PLAN.md` frozen `377579a`, no amendments. Report
`reports/h48b_width.json`. 30 cells (24 new + the K = 32 pair), all
records validated on the G = 2 world, all non-vacuity checks passed
(L masks 64/64; M_K's alpha-zeroed usage 1.42-2.40 at K <= 4, above the
1.25 floor). The sweep was interrupted once by a session exit and resumed
idempotently (6 cells skipped, none reread).

Oracle-minus-learner deltas (positive = told-identity better), worlds 0/1/2:

    K    d_alpha (log)            d_full (log)            d_J (nats)          alpha  present  full
    2    +0.151 +0.356 +0.117     +0.078 +0.181 +0.107    -66  -111   +57     yes    no       yes
    4    +0.297 +0.122 +0.517     +0.258 +0.132 +0.183    -115 -121   -26     yes    no       yes
    8    +0.177 -0.162 +0.289     +0.227 +0.086 +0.221    -347 -257  -104     yes    no       yes
    16   -0.026 +0.123 +0.511     -0.010 +0.020 +0.269    -732 -265  -303     no     no       no
    32   +0.271 +0.099 -0.027     +0.159 +0.094 +0.058    -479 -529  -522     no     no       yes

Rules: alpha pays at K = 2, 4, 8 (3/3 worlds at K = 2 and 4; robust
optimizers agree in sign); full pays at K = 2, 4, 8 (3/3 each) and 32
(2/3); PRESENT pays at no K — d_J >= 0 in 1/3 worlds at K = 2 (+57) and
0/3 elsewhere. K* is undefined. Outcome: **MIXED (reported per K)**.

What the table says beside its label:
- Restricting argument width makes discrete identity valuable for FUTURE
  acquisition: with K <= 8 per slot the told-identity oracle is better on
  alpha-only by 0.12-0.52 log units (one world at K = 8 reversed) and on
  the full interface by 0.08-0.26 log units in every world.
- The oracle's present-task cost shrinks ~10x as K falls — from ~-510
  nats at K = 32 to -66 / -111 / +57 at K = 2 — but crosses zero in only
  one world; the registered "present pays" bound (d_J >= 0 in 2/3) was
  not met. The mask is nearly free, not free.
- M_K's routing sharpens as capacity shrinks (median entropy 0.66-0.83
  bits at K = 2 versus 0.91-0.97 at K >= 16) but still does not align
  with the groups (ARI 0.05 / -0.01 / 0.27 at K = 2). The learner pays
  for ignoring the groups at small K and still does not find them.
- K = 16 is non-monotone (alpha and full do not pay; world 2 alone pays
  strongly), and K = 32's full-pays is carried by two worlds. With three
  worlds the high-K end is noisy; the low-K end (K = 2, 4) is consistent.

Reading, registered with the label: the reviewer's phase boundary exists
for the future channels — discrete identity starts to pay for alpha-only
and full-interface acquisition somewhere between K = 8 and K = 16 per
slot — while on the present-task axis the boundary has not been reached
by K = 2. This is outcome (3) ("structured channel wants discreteness")
extended: the FULL interface wants it too at small K; only present cost
declines to flip. Our registered prediction (outcome 3 at K = 4, possibly
4 at K = 2) was right about alpha and full at K = 4 and wrong about
present crossing zero at K <= 4 (it nearly did: -115 / -121 / -26).
Review 68's crossover prediction: true for the future channels, false for
the present.

Licensing: MIXED licenses nothing. The natural next plan, to be frozen
separately and NOT read from this data's thresholds: B2's discovery arms
(H_early / H_late) at K = 4 — the width where the oracle's future
advantage is largest and most consistent (alpha +0.30 / +0.12 / +0.52,
full +0.26 / +0.13 / +0.18) and its present cost smallest (-115 / -121 /
-26) — with "present" registered as a TOLERANCE band around zero rather
than a one-sided bound, since the quantity of interest there is whether
discretization is nearly free, not whether it is profitable.

# H49 REGISTERED (2026-08-23): STRUCTURAL DISCOVERABILITY — IS THE FERTILE PARTITION VISIBLE IN PAST EXPERIENCE?

From review 69 (`reviews/reviewer-feedback-69.txt`). Plan
`H49_DISCOVERABILITY_PLAN.md`, frozen `f806c8c`; instrument
`audit_h49_discoverability.py`; running at registration, no value read.

Motivation, registered: at K = 4 on the two-subspace world the true
grouping has FUTURE value (alpha +0.30 / +0.12 / +0.52, full +0.26 /
+0.13 / +0.18 log units) and no PRESENT value (-115 / -121 / -26 nats).
M's non-discovery is therefore rational under its objective, and
annealing it (the planned K = 4 H_early / H_late block) would force a
discrete decision its objective never rewarded — withdrawn before any
run. Three economic quantities are now distinguished: current utility,
future fertility, and representational cost; discovery needs a signal
computable from PAST experience that tracks the second.

Hypothesis H49: on the label-free learner's own frozen representation
(M_4), at least one retrospective quantity computable without labels or
future tasks — leave-one-out reacquisition C_LOO under a candidate
partition, a two-part description proxy D*, or own- versus other-group
substitutability — prefers the true grouping over the distributed policy
and over every wrong or random partition.

Registered rules: SIGNAL (C_LOO) iff log C_LOO(DISTRIBUTED) - log
C_LOO(TRUE) >= +0.15 AND the margin over the best wrong/random partition
>= +0.10, in >= 2 of 3 worlds; SIGNAL (D*) iff D*(DISTRIBUTED) > D*(TRUE)
and the two-part score prefers TRUE in >= 2 of 3. Instrument check: on
L_4 (representation trained with the grouping) TRUE must beat both wrong
pairings by >= 0.15 or nothing is read. Outcomes: A DISCOVERABLE (signal
on M_4) -> build a sleep operator on the signalling quantity, then
H_early / H_late; B UNDERDETERMINED (no signal on M_4 or L_4) -> option
value not inferable from current observations; C SIGNAL NEEDS
ORGANIZATION (signal on L_4 only) -> discovery needs a proposal-and-
reorganize step, not just a score.

Predictions: review 69 — A (a signal exists that wake ignores). Ours —
C: M_4's two slots are interchangeable (entropy ~0.75, ARI ~0), so
masking onto either slot re-fits about equally and P_LOO sits near zero,
while L_4 shows a clear signal.

Candidate sleep objective, registered as a design target and not as a
result: J_sleep = lambda D*(L) + eta sum_i C_reacquire(T_i | L_{-i}) —
description economics (V1-V5) plus retrospective fertility (H39/H48b),
with no future label. Its program-synthesis form: invent A iff D*(A) <
the cross-validated reduction in reacquisition cost. Neither is tested by
H49; H49 asks only whether the quantities they would optimize carry a
signal.

# H49 RESULT (2026-08-23): "A" BY THE FROZEN TABLE VIA A NON-DISCRIMINATING BRANCH; SUBSTANTIVE READING C — THE SIGNAL NEEDS ORGANIZATION

Plan `H49_DISCOVERABILITY_PLAN.md` frozen `f806c8c`, no amendments.
Report `reports/h49_discoverability.json`. All ~2,300 re-fits finite with
alpha moving and support falling; the instrument check passed (on L_4 the
true partition beats the best wrong partition by +0.601 / +0.304 / +0.646
log units).

    artifact  P_LOO (DIST - TRUE)        margin vs best wrong       P_D (nats)        S_subst
    M_4       -0.464 -0.525 -0.489       +0.059 -0.034 -0.043       +16.9 +15.0 +9.4  +0.119 -0.019 +0.207
    L_4       -0.065 -0.086 -0.045       +0.601 +0.304 +0.646       +24.3 +26.6 +22.5 +1.273 +0.815 +1.303

Frozen verdict: **A — DISCOVERABLE**, because SIGNAL (D*) fired on M_4
(P_D > 0 and two-part TRUE < DISTRIBUTED in 3/3 worlds).

ANNOTATION, recorded with the verdict and before any use of it: the D*
branch of the frozen rule does not discriminate the true partition. On
M_4 every MASKED candidate — true, wrong, or random — has nearly the same
description proxy (281-288 nats; the ~15-nat saving is 4 paid alphas
instead of 8, a property of masking itself) and nearly the same C_LOO
(0.0043-0.0064, with RANDOM-2 beating TRUE in two worlds). The C_LOO
branch required a margin over the best wrong partition; the D* branch,
as frozen, did not — the same registered-threshold error class as the
route-mass criteria (S0, H39b), now in its third appearance. The A
verdict therefore stands in the table but licenses nothing: a sleep
operator built on this D* term would prefer ANY partition over none.

Substantive reading, which the registered outcome C describes exactly:
every quantity that discriminates the true partition from wrong ones —
the C_LOO margin (+0.30 to +0.65) and own-versus-other-group
substitutability (+0.8 to +1.3) — appears ONLY on L_4, the
representation trained with the grouping. On the label-free M_4 those
same quantities sit at noise (margins -0.04 to +0.06; S_subst -0.02 to
+0.21), and the distributed policy re-acquires past tasks better than
any mask (P_LOO -0.46 to -0.53) because masking halves the directions of
an interchangeable-slot representation. The fertile partition leaves a
detectable signature in experienced tasks only once the representation
has been organized around it.

Scorekeeping: our registered prediction (C, with a clear signal on L_4
and none on M_4) is what the discriminating statistics show; review 69's
prediction (A, a signal wake ignores) is met only by the letter of the
non-discriminating branch.

Consequence, registered: discovery on this world cannot be a scoring
problem alone. A sleep operator would have to PROPOSE a partition,
REORGANIZE the representation under it (re-fit task states, possibly
briefly re-train), and RE-SCORE — the bootstrap loop outcome C implies —
or the world's statistics must change (more worlds, more diverse
experience, meta-priors). Building that proposal-reorganize-score
operator is the next design; it requires its own frozen plan, and its
score must carry a wrong-partition margin in every branch.

# H50 REGISTERED (2026-08-23): PROPOSE -> REORGANIZE -> SCORE (review 70)

Hypothesis: a structural hypothesis h that is future-fertile but
invisible in the current representation becomes distinguishable from
wrong hypotheses, using PAST data only, after a bounded matched-budget
reorganization of the representation under h. Central quantitative
variable: the migration budget m at which the separation first appears
(m small -> sleep-like restructuring is plausible; m near full
retraining -> wake must preserve more reorganizable state).

Registered outcomes (review 70): (1) TRUE beats WRONG/RANDOM after equal
reorganization — counterfactual restructuring is a valid discovery
objective; next problem is proposal/search. (2) Indistinguishable —
experience underdetermines the fertile structure. (3) Everything
improves — the loop is only extra optimization; a SHAM no-split control
and stronger charges are required before any claim. Non-negotiables
carried from H49/H50 design review: identical start checkpoint,
parameters, optimizer, steps, data, and D* accounting per candidate; a
SHAM arm; wrong-structure margins in EVERY branch; future siblings never
select the hypothesis.

Predictions: review 70 — outcome 1, with the open question being the
size of m*. Ours — outcome 1 at a large-but-partial m (the L_4 endpoint
is reachable without full retraining because the argument matrices and
task states carry most of the group structure and the basis is shared),
with the SHAM arm improving C_LOO uniformly but showing no TRUE-vs-WRONG
separation.

Plan: `H50_REORGANIZATION_PLAN.md`, DRAFT at registration — the reviewer
asked for careful design; it is not frozen and nothing runs until it is.

# H50 RESULT (2026-08-24): UNDERDETERMINED — BOUNDED MIGRATION RECOVERS ESSENTIALLY NONE OF THE SEPARATION

Plan `H50_REORGANIZATION_PLAN.md` (Amendments 1-2, frozen `aff9042`).
Report `reports/h50_reorganization.json`. All migrations and ~2,700
re-fits finite; every non-vacuity check passed; identical budgets
verified across arms.

    C_LOO margins, TRUE vs best wrong (need >= +0.15 in 2/3):
        m = 16:  +0.008 / -0.029 / +0.016
        m = 64:  +0.023 / -0.003 / +0.003
    TRUE vs SHAM: -0.39 to -0.58 at both budgets (SHAM far better).
    Recovery fraction of the L_4 separation: -0.09 to +0.09 — zero.
    Substitutability at m = 64: TRUE 0.46 / 0.29 / 0.66 versus best wrong
        0.39 / 0.24 / 0.61 — migration under ANY partition manufactures
        slot specialization; the TRUE-minus-wrong difference (~0.05) is
        far below the 0.30 margin.
    Sibling diagnostics (computed after all past-data decisions, selecting
        nothing): TRUE 0.0734 / 0.0570 / 0.0505 versus SHAM 0.0681 /
        0.0430 / 0.0542 — migrated-TRUE does not even recover a FUTURE
        advantage (worse than SHAM in 2/3 worlds).

Verdict by the frozen table: **UNDERDETERMINED** (no SEPARATION at any
scored m; SHAM's own m0 -> m64 gain, 0.20 log units, is below the 0.30
that would have read OPTIMIZATION-ONLY).

What the numbers say beside the label: 4,096 steps of budget-matched
reorganization under the true partition recover approximately 0% of the
retrospective separation that whole-lifetime organization produces
(L_4 margins 0.60 / 0.30 / 0.65), and none of the future advantage
either. Masking under any hypothesis creates the surface signature of
organization (elevated substitutability) without the substance
(discrimination or fertility). The chicken-and-egg from H49 is stronger
than "the score needs some reorganization": at these budgets the score
needs essentially the FULL formation process. Within the tested
operator, the propose-reorganize-score loop degenerates to
retrain-under-each-hypothesis-and-select — valid (L_4 exists and works)
but priced at one full lifetime per candidate.

Scorekeeping: review 71 predicted separation beginning at m = 16 with
25-50% recovery — wrong; our prediction of separation at large-but-
partial m — also wrong; our SHAM expectation (uniform improvement, no
ordering) — right. Review 70's fallback branch ("if it requires
near-total retraining, discovery is much more expensive and the
architecture needs to preserve more reorganizable state during wake") is
the branch the data chose.

Instrument disclosures, recorded with the result: (1) optimizer state
resets at the m = 4 / 16 / 64 snapshot boundaries (three AdamW instances,
identical for every arm); (2) retirement was lifted during migration, so
previously retired tasks start from the reference-plus-stored-residual
double-count state and migrate out of it (identical across arms; the
scoring re-fit resets residuals and is unaffected). Neither favours an
arm; both are matched deviations from an idealized single continuous
migration.

Licensing: nothing. The registered fork for the successor (each side
needs its own frozen plan): (a) test the retrain-and-select reading
directly — one full lifetime per candidate hypothesis is the price; or
(b) change WAKE so that reorganizable state is preserved during
formation (review 70's fallback), making future migrations cheaper —
which is a new architecture question, not a new score.

# H51 REGISTRATION (2026-08-24): THE REORGANIZABILITY TESTBED

Review 72 (`reviews/reviewer-feedback-72.txt`) answers the H50 fork: branch
(b), change wake so reorganizable state is preserved; retrain-and-select is
kept only as an oracle ceiling because C_search ~ N x C_lifetime makes it
unusable as a mechanism. Plan drafted at `H51_REORGANIZABILITY_PLAN.md`;
nothing runs until it is frozen with its commit hash in
`tools/check_prereg.py`.

NUMBERING MAPPING (appended, never renumbered): review 72 labels its three
successors H51 (provenance), H52 (decomposable innovation basis), and H53
(overcomplete provisional schemas). Our ledger uses H51 for the TESTBED the
same review recommends running first; the reviewer's H51 and H52 are its arms
`R_1` and `R_2`. The reviewer's H53 keeps its label and is out of scope for
this plan.

New endpoint, registered: `C_restructure(R) = min m in the scored grid at which
the H50 SEPARATION rule holds when the unchanged H50 migration operator is
applied to representation R`. The independent variable is the WAKE
representation; the migration operator and the H49 scoring instrument move by
nothing. Arms: `R_0` ordinary (re-used M_4), `R_1` provenance-preserving,
`R_2` decomposable-innovation, `R_3` oracle organized (re-used L_4, the
positive control that separation is expressible at m = 0).

Balance gates before any causal reading (the V5.1 confound rule and the
matched-budget constitutional rule): present loss within 10%, retained D*
within 20%, parameter budget within 20%, migration-variable count within 20%
with the step count matched exactly and a frozen-extra-variable companion where
an arm exposes more migration freedom. Failing arms are unscoreable for the
causal claim, not weak.

Registered predictions. Reviewer: `ordinary ~ provenance < decomposable <
oracle`; preserving residual vectors alone will not suffice; highest prior on
`R_2`. Ours: `R_1` moves nothing (H50 showed the retrospective OBJECTIVE, not
missing evidence, is what fails to discriminate); `R_2` improves the recovery
fraction but does not reach SEPARATION at m <= 64; modal outcome 2 (PARTIAL),
second outcome 3 (FORMATION-TIME CONFIRMED). If `R_2` does separate, we predict
a measurable present-performance cost near the G1 boundary, and that cost is
the result, not the separation alone.

# H51 RESULT (2026-08-24): FORMATION-TIME-CONFIRMED — REORGANIZABILITY IS NOT BOUGHT BY PRESERVING STATE

Plan `H51_REORGANIZABILITY_PLAN.md` (Amendments 1-5, frozen `b03a1be`).
Report `reports/h51_reorganizability.json` (merged from the three
per-representation files). The H50 migration operator and the H49 LOO
scorer were used UNCHANGED; the wake representation was the only
independent variable.

    C_restructure:  R_0 None   R_1a None   R_1b None   R_2 None
    Recovery of L_4's separation at m = 64 (worlds 0/1/2):
        R_0   -0.066 / +0.091 / +0.067      (H50, re-used)
        R_1a  -0.074 / +0.173 / +0.076
        R_1b  -0.119 / +0.021 / +0.050
        R_2   +0.047 / +0.189 / -0.003
    Margin vs best wrong (need +0.15 in >= 2/3):
        R_1a  +0.019 / +0.025 / +0.009
        R_1b  -0.005 / -0.027 / -0.009
        R_2   +0.084 / +0.030 / -0.045
    Margin vs SHAM (need +0.15): every arm, every world, -0.33 to -0.54.

Verdict by the frozen table: **FORMATION-TIME-CONFIRMED** (outcome 3). No
arm separates at any scored budget, and no pairwise recovery gain reaches
the 0.25 that would have read PARTIAL. Preserving task provenance — as
initialization (R_1a) or as a re-fittable recombination channel over the
traces of co-assigned tasks (R_1b) — and storing innovation in a
separately addressable component basis learned during the lifetime (R_2)
all leave the fertile counterfactual as unreachable as ordinary wake did.

Three findings beside the label.

1. USEFULNESS AND INFORMATIVENESS COME APART. R_1b's trace channel cut
   absolute reacquisition cost 18-38% below R_0 (e.g. world 2 TRUE
   0.00276 versus R_0's 0.00329) while being ANTI-informative about
   grouping: the wrong partition scored better in all three worlds. A
   channel can be worth having and carry no evidence about which
   structure produced it.
2. THE PARAMETER GATE EARNED ITS PLACE. R_2's only strong margin
   (+0.084) is in world 0 — the world whose G3-shared reading fails at
   +28.9% because R_2 promoted three more abstractions there. The two
   gate-PASSING worlds give +0.030 and -0.045. Without the registered
   gate this would have been reported as "decomposable wake improves
   discrimination in 2 of 3 worlds"; with it, the effect is confined to
   the cell that is unscoreable for the causal claim. G1 passed
   everywhere (present loss changed by 0.09-0.19%), so R_2 is a genuinely
   matched representation on cost.
3. THE MANUFACTURED SIGNATURE REPLICATES ACROSS REPRESENTATIONS.
   Substitutability rose under every partition in every arm, with
   TRUE-minus-best-wrong gaps of 0.008-0.119 against a required 0.30, and
   the WRONG partition scoring HIGHER in R_1b world 1 and R_2 world 2.
   Sibling endpoints show no recovered future advantage either: migrated
   TRUE is worse than SHAM in 2/3 worlds for R_1a, R_1b, and R_2 alike.

Scorekeeping. Review 72 predicted `ordinary ~ provenance < decomposable <
oracle`; the ordering in recovery is within noise (all |values| < 0.19)
and its qualitative claim — that provenance alone would not suffice — is
upheld, while the expectation that an explicitly decomposable wake WOULD
buy reorganizability is not. Ours: R_1a moves nothing — CORRECT; R_1b
improves recovery without separating — WRONG in sign (it lowered
recovery and made the margin negative); no arm separates at m <= 64 —
CORRECT; modal outcome PARTIAL — WRONG, outcome 3.

Instrument disclosures. (a) An arm's own m = 0 row is measured for R_1a
and R_2 and re-used from H49 for R_1b (its coefficients start at zero, so
its m = 0 IS R_0's; verified bitwise on the real artifact). R_1a's three
measured m = 0 rows reproduce H49's recorded M_4 values exactly
(0.00560 / 0.00549 / 0.00447), which independently validates this
re-implementation of the H49 scorer. (b) H50's two matched deviations
(optimizer state resets at snapshot boundaries; retirement lifted during
migration) are inherited unchanged, by design. (c) Amendments 4 and 5
record two defects found by the standing pre-run audit while the scorers
ran — R_1b's basis originally contained the task's own trace (worth ~2%,
arm-neutral, fixed and re-run) and `factorized_fit` would have crashed
R_2's sibling step and lost the whole report (fixed and re-run).

Licensing: nothing new. What H51 removes is a class of explanations: the
H50 negative is NOT an artifact of ordinary wake discarding task-local
evidence, nor of storing innovation densely rather than in addressable
components. Whatever L_4 has that M_4 lacks, it is not preserved state
and not storage form.

# H53 REGISTRATION (2026-08-25): PARALLEL FORMATION OF STRUCTURAL HYPOTHESES

Review 73 (`reviews/reviewer-feedback-73.txt`) answers H51 with the PI's call:
change the substrate. Plan `H53_PARALLEL_FORMATION_PLAN.md`; nothing runs
until it is frozen with its commit hash in `tools/check_prereg.py`.

Numbering: this is the reviewer's own H53 label. The reviewer's H52
(decomposable innovation basis) was already run as H51's arm `R_2` and is
closed; H52 is therefore retired as a label and not reused.

Question: can several candidate organizations develop CONCURRENTLY within one
lifetime, so the true one becomes retrospectively distinguishable at
substantially less than one full-lifetime cost per candidate? Six externally
supplied heads (TRUE, WRONG-A/B, RANDOM-1/2 with H49's seeds, SHAM), no
learned proposer. Each head predicts every task, is scored before update, and
is updated on the same data; the objective is the SUM of the heads' ordinary
prequential objectives, so `H = 1` is exactly the ordinary lifetime.

Independent variable: the sharing level. L1 branches only the task-local slot
arguments; L3 additionally branches the argument matrices, route codes and
residuals, sharing only the basis and the promoted library. L1 and L3 are run
first because they BRACKET the predicted frontier `s*`; L2 runs only if they
disagree. Disclosed in advance: PROMOTE and retirement stay shared at every
level, so H53 spans `s = 1` toward but not to `s = 0` — the separate-lifetime
endpoint is `M_4` and `L_4` themselves.

Endpoints: `C_LOO` per head under H50/H51's UNCHANGED margins (+0.15 vs every
wrong head AND vs SHAM, >= 2/3 worlds, substitutability +0.30), recovery
against `L_4` with `M_4`'s m = 0 baseline, and the AMORTIZATION RATIO
`A = (C_shared_wake + H C_candidate) / (H C_lifetime)`. Outcomes A (works
cheaply, `A <= 0.5`), B (works only at L3, `A > 0.5` — concurrent
retrain-and-select), C (sharing collapses the heads; frontier localized
between the levels), D (no discrimination anywhere, with heads demonstrably
distinct and learning — registered stop condition for this architecture).

Equivalence controls, required before any verdict: `H = 1` SHAM must reproduce
`M_4` BITWISE and `H = 1` TRUE must reproduce `L_4` BITWISE, at each level;
heads must be functionally distinct; every head must learn; every head's
policy must fire on the expected task count.

Registered predictions. Reviewer: a frontier exists, heads collapse at high
sharing, and the hoped-for result is `A << 1` with TRUE developing `L_4`-like
signal. Ours: outcome C — collapse at L1 (H47's baselines showed this world's
learner absorbs imposed structure into one distributed channel: entropy ~0.93,
ARI ~0), and at L3 a TRUE margin clearly above H51's (>= +0.10) but short of
`L_4`'s 0.30-0.65 and probably short of +0.15, because the shared basis and
shared library still carry most of the computation. We further predict SHAM
remains the best head on raw `C_LOO` at both levels, as in H50 and H51, making
the SHAM clause the binding one.

# H53 AMENDMENT 1 (2026-08-25, review 74, before any code): WHAT H53 CAN AND CANNOT CLAIM

Review 74 rejected the first freeze and its framing objection is accepted in
full. H53 does not compare a shared trajectory with six independent ones; it
introduces a NEW COUPLED LEARNER in which every head contributes gradient to the
parameters TRUE must develop through. The measured quantity is renamed the
SHARED-PARAMETER CO-FORMATION FRONTIER, and no H53 verdict may claim that
computation in general cannot be amortized.

Six fixes registered before any code (`H53_PARALLEL_FORMATION_PLAN.md`
Amendment 1): (1) shared parameters take the MEAN of head gradients while
head-specific parameters keep their own gradient at full scale — stricter than
review 74's literal proposal, which would have divided head gradients by H and
changed each head's effective learning rate relative to M_4/L_4; at H = 1 both
rules reduce to the ordinary objective, so the bitwise controls stay exact.
(2) L3's partition is specified object by object, optimizer state included, with
PROMOTE clustering over the SHAM head's residuals at L3 so the library stays one
head-agnostic object. (3) The collapse probe CLEARS every head's mask and
resets its route temperature, so it compares learned state rather than six
hard-coded policies, referenced against the divergence between the independent
M_4 and L_4 artifacts. (4) Cost splits into A_train, A_state and A_total in
device-seconds, with selection cost included — LOO scoring exceeds a lifetime
per head, so selection rather than formation may be the binding cost, which is
itself a registered possible finding. (5) Outcomes C_1 (L1 fails, L3 passes:
frontier bracketed) and C_2 (L3 beats L1 by >= 0.05 in >= 2/3 worlds but does
not separate: depth matters, frontier unlocalized) replace the old C, and D now
licenses only "the frontier, if it exists, lies deeper than L3"; the
stop-pushing-this-architecture recommendation is WITHDRAWN from D because this
design never reaches independent libraries. (6) The L2 trigger is machine-
testable and printed before any L2 cell launches.

Predictions after the amendment. Review 74 (PI): L1 collapses, with neutralized
head state very similar across heads; L3 either lifts the TRUE margin without
reaching 0.15 or separates at a poor cost ratio; low probability on clean
separation with A_train << 1. Ours, now stated against the narrowed split: **C_2
specifically** — collapse at L1, and at L3 a TRUE margin >= +0.10 that still
misses +0.15, with SHAM the binding clause.

# EXPORT BRANCH REGISTRATION (2026-08-25, review 75): EXPORT -> COMPOSITION -> SYNTHESIS

Review 75 opens the successor branch. Program document
`EXPORT_BRANCH_PROGRAM.md`, frozen as the branch's DECISION TREE and
TERMINOLOGY CONTRACT; each rung gets its own frozen plan before its own code.
The running formation line (H53) is untouched and its result may not be used to
change any threshold registered here.

Question: does learning produce frozen computational objects that remain useful
when exported into programs the lifetime never optimized? Constitutional
criterion: synthesis starts when a FROZEN learned object composes in a program
never jointly optimized with it. Binding terminology from now on: an object is a
SHARED OBJECT / BASIS ELEMENT / SLOT / ABSTRACTION until it passes an export
test; PRIMITIVE is reserved; unseen-task reuse is not COMPOSITION without unseen
PROGRAM COMBINATIONS; route optimization is not SYNTHESIS without a compact
program variable.

Rungs and order: Phase 0 E0/E4/E7 on existing artifacts (no new lifetimes);
Phase 1 E1 frozen-library export (arms O/R/S/F/D/W, `G_export` reported with
absolute losses); Phase 2 E2 support-split composition, whole programs withheld,
strata H1 triple-novel and H2 pair-novel; Phase 3 E8 length generalization;
Phase 4 E3 writability then E5 program recognizer; Phase 5 E6 primitive
invention under an explicit birth charge with refusal controls. Registered STOP:
if E1's oracle arm fails, the synthesis interpretation of this substrate ends.

Predictions. Review 75: partial functional identity; residuals more load-bearing
than hoped; reasonable chance E1-oracle passes; lower confidence in E1-route, so
the modal interesting outcome is ORACLE EXPORT WORKS, ROUTE INFERENCE LAGS,
localizing the next problem to writing/search; E2 genuinely uncertain and not
implied by E1. Ours: we agree on E1's modal outcome; we are PESSIMISTIC on E2,
because V1's crossover shows the basis is preferred only above `r ~ 0.83` and
H47 showed this learner absorbing distinct latent structure into a single
channel — the opposite of the stable per-object interface E2 needs. If E2's
oracle arm fails, our registered reading is that the OPERATOR ABI, not the router
and not the library's contents, is what must be redesigned. E7 is the rung we are
least able to predict and we say so in advance.

# EXPORT BRANCH AMENDMENT 1 (2026-08-25, before any rung runs)

Five changes to `EXPORT_BRANCH_PROGRAM.md`, made while no data from the branch
exists.

1. E1 must include a ROUTE-EXPRESSIBLE substrate (the discrete-library family)
   beside the strongest-loss one, and the branch STOP requires the oracle arm to
   fail THERE. Our V1 measurements already show the continuous learner solution
   is not expressible as a teacher route through matched slots (0.00191 own
   mixture versus 0.00937 matched-slot route, ~4.9x) while the discrete learner
   is (0.00456 versus 0.00484, ~1.06x). Selecting on lifetime loss alone would
   have produced a negative about mixture routing and licensed a STOP about
   export.
2. New gate E1.0: oracle routing on SEEN programs must recover within 2.0x of the
   intact model before any unseen-program claim. Threshold set against those two
   measured baselines (geometric midpoint 2.28x), not guessed.
3. E1 gets an adaptable/frozen tensor table per arm, and arm R splits into
   R-route (residual frozen; PRIMARY) and R-full (residual adaptable; capacity
   reference), so `G_export` cannot be manufactured by a 198-scalar patch.
4. New Phase 0 gate E2-feas: enumerate whether the E2 pair-novel stratum EXISTS
   at usable size under the coverage constraints, before designing the world.
5. New rung E9, EXPORT-CONSTRAINED FORMATION, registered now with its trigger,
   matched controls (including a wrong-constraint arm) and endpoint, so an E1
   negative lands on a plan instead of a pause. Rationale: H29, H50 and H51 all
   say a property not built into formation is not recoverable afterward, and
   exportability is such a property.

Registered predictions for the new material: E1.0 passes on discrete and fails on
the mixture substrate; E9 works where the audit fails and costs present-task
loss, the same trade H39 found for the argument channel. Ceiling stated in the
document: a clean sweep licenses a fixed-depth sequential-composition DSL, a
foundation claim, not program synthesis in the usual sense.

# E2-FEAS RESULT (2026-08-25): E2 IS CONSTRUCTIBLE; THE STRATA TRADE OFF AGAINST EACH OTHER

Plan `E0_PHASE0_AUDIT_PLAN.md` (Amendment 1, frozen). Report
`reports/e2_feasibility.json`. Pure combinatorics, no model, seconds of compute.

At the TRUE lifetime size (64 distinct programs of 216, with every primitive in
every position, at least 3 distinct surrounding contexts each, and frequency
balance <= 2.0), over 64 seeded constructions per fill objective:

    pair-minimising fill:  best |H1| =   4    best |H2| = 152   (64/64 valid)
    neutral random fill:   best |H1| =  31    best |H2| = 121   (62/64 valid)
    registered thresholds: |H1| >= 16 AND |H2| >= 16

**CONSTRUCTIBLE = True**, and no designed program schedule is required: the
neutral fill reaches both thresholds on its own (an example construction has
|H1| = 111, |H2| = 41, balance 1.4, minimum 25 contexts per primitive). E2 may
therefore keep `K = 6, D = 3` and stay comparable with every existing artifact.

The informative part is the TRADE-OFF the two arms expose. Minimising newly
covered adjacent pairs maximises the pair-novel stratum (152) and collapses the
triple-novel one (4): concentrating training on few pairs pushes nearly every
unseen triple into H2, leaving almost nothing that is triple-novel with all
pairs seen. The two strata are in direct tension, so E2's plan must FREEZE its
target split rather than maximise either -- a lifetime tuned for H2 has almost
no H1, and vice versa.

Instrument disclosure, recorded because the first run was wrong: the initial
implementation satisfied the coverage constraints with 9-13 programs and
reported |H1| = 19, |H2| = 203 -- void, because E2's training set IS the
lifetime (64 tasks), not something bounded by it. Amendment 1 fixed the
quantifier before any verdict was recorded; that first run is preserved as an
instrument dry run. A second reporting bug (the verdict read only the
pair-minimising arm, printing False while the random arm passed) was fixed in
the same pass, before this result was recorded.

Registered prediction scored: ours said this was the rung we could not guess and
that |H2| >= 16 might be impossible. It is possible, comfortably, under a
neutral schedule -- so the prediction was right to abstain and wrong in its
worry.

# E0.1 + E1.0 RESULT (2026-08-25): THE SUBSTRATE THAT WINS THE ECONOMICS IS NOT THE ONE THAT ROUTES

Plan `E0_PHASE0_AUDIT_PLAN.md` (Amendments 1-2, frozen). Report
`reports/e0_export_audit.json`. Existing artifacts only, no new lifetimes.

    substrate                      E0.1 matched  random  null-edit  margin  spread   E1.0 intact  oracle-route  ratio
    DISC  discrete, seed 0             0.094     0.390     1.000    0.003    0.25      0.00948      0.00967      1.02
    MIX   continuous, rho=1 world 1    0.075     0.546     1.000    0.000    0.22      0.00163      0.00739      4.53
    MIX   continuous, rho=1 world 2    0.075     0.662     1.000    0.023    0.29      0.00182      0.00738      4.06

**E1.0 (eligibility for E1): DISC PASSES (1.02), MIX FAILS (4.53 / 4.06)** against
the registered gate of 2.0x, with both controls far worse in every case (random
assignment 3.5-31x, shuffled library 3.2-30x), so the gate itself is non-vacuous.

This is exactly the case the branch amendment was written for. Selecting
artifacts by lifetime economics — as the branch originally specified — would
have put E1 on MIX alone, produced a negative, and cashed it as "these objects
are not exportable program primitives". The correct reading of that negative is
narrower: **the continuous mixture's solution is not expressible as a route
through individual objects.** Registered branch consequence: only DISC may carry
the branch STOP; MIX's later E1 rows are UNINTERPRETABLE as export failures.

The dissociation is sharp and is the finding worth keeping: MIX beats DISC by
~5.8x on its own intact task loss (0.00163 versus 0.00948) and is the substrate
the whole project selected on economics, yet under oracle routing the two are
comparable (0.00739 versus 0.00967). The mixture's advantage lives precisely in
the part that is NOT a program.

**E0.1 (terminology): both substrates pass substitutability, with a caveat that
matters.** Matched contextual distances are 0.075-0.094 against a null edit of
1.000, i.e. a matched object is about 11-13x closer to the teacher operation
than omitting that operation entirely, and 4-9x better than a random assignment;
per-position spread is 0.22-0.29, inside the registered 50%. The licensed
sentence is therefore available: LEARNED OBJECTS ARE FUNCTIONALLY SUBSTITUTABLE
FOR STABLE TEACHER OPERATIONS ACROSS MULTIPLE PROGRAM CONTEXTS.

The caveat: the ASSIGNMENT MARGIN is 0.000-0.023. The identity of the matching is
barely determined — several assignments are nearly as good as the best one. So
substitutability holds while one-to-one identity does not, which is review 75's
prediction of "partial functional identity rather than beautiful one-to-one
teacher recovery", confirmed quantitatively. Under the terminology contract this
licenses "substitutable object", not "recovered primitive".

Scorekeeping. Ours: DISC passes E1.0 near 1.1 (actual 1.02) and MIX fails at 3-5
(actual 4.53 / 4.06) — CORRECT, and it reproduces the V1-era matched-slot
measurement (1.06 and 4.9) on different artifacts with today's loader. Ours also
said MIX would show weaker alignment than DISC; that is WRONG, MIX's matched
distance is slightly better (0.075 versus 0.094) — alignment quality and route
expressibility are independent, which we had not anticipated. Review 75's
partial-identity prediction: CORRECT.

Instrument disclosures. (a) Amendment 2 corrected the distance denominator from
total output scale to the teacher operation's CONTRIBUTION before any number
existed; the null-edit guard it added reads exactly 1.000 for every primitive on
every substrate, as it must by construction, and no matched object scored above
its own null edit. (b) The discrete artifact predates learnable operator scales,
so the alpha convention is read from the checkpoint rather than assumed; the
continuous artifacts are legacy pickle checkpoints and are loaded through the
provenance-checked fallback the quantizer already used. Both facts are recorded
per artifact in the report. (c) DISC exists for one world only; every DISC number
here is n = 1, and E1 requires two further DISC lifetimes before any E1 verdict.

# E0.2 / E7 RESULT (2026-08-25): THE PRIVATE RESIDUAL IS INERT AS TRAINED, NOT INCAPABLE

Plan `E0_PHASE0_AUDIT_PLAN.md`. Report `reports/e0_residual_audit.json`.
Existing artifacts only.

**Structural, for the two substrates E1 actually concerns.** DISC and MIX carry
`task_codes` and nothing else: there is NO private residual channel, so task
identity lives wholly in the routed library. Reported as an architectural fact
rather than as a measured zero.

**Measured, on the modern substrate that does have residuals** (`w_m4`, all 64
family tasks plus the 8 pre-onset tasks per world):

    world   L_full     L_no_residual   L_no_library   L_refit    retired   R_residual   live-only R
    0       0.00579    0.00580         1.61801        0.00253    57/72     0.0000       0.0000  (15 tasks)
    1       0.00537    0.00540         1.59600        0.00222    59/72     0.0000       0.0001  (13 tasks)
    2       0.00457    0.00457         1.63119        0.00208    55/72     -0.0000      -0.0000 (17 tasks)

Disabling every private residual moves the loss by 0.0-0.5%; disabling the
routed library moves it by a factor of ~280-357. `R_residual` is zero to four
decimals in every world, and the LIVE-ONLY slice gives the same answer, so the
aggregate is not an artifact of most tasks being retired.

**The refit condition is the informative one.** Re-fitting that same residual
under the frozen library and route reaches 0.00253 / 0.00222 / 0.00208 — 41-46%
of the trained loss, i.e. LESS THAN HALF. The channel is therefore not
incapable; it is UNUSED AS TRAINED. Online learning plus retirement left a
capacity the task never exploited.

Registered consequence for E1, already anticipated: an export arm that leaves
the private residual adaptable can recover a large fraction of loss for reasons
that have nothing to do with the library. Export-branch Amendment 1's split of
arm R into **R-route** (residual frozen, PRIMARY) and **R-full** (residual
adaptable, capacity reference) is not a formality — this result gives it a
number, and any `G_export` computed with an adaptable residual must be read as
a capacity measurement.

Instrument disclosure, important: the refit condition LIFTS RETIREMENT so that a
retired task has a residual to fit at all. That configuration — a promoted
reference AND a private residual on the same task — is one the lifetime never
used, and it is exactly the state the review-55 loader bug produced by accident.
Here it is deliberate and necessary (there is otherwise nothing to re-fit), but
`L_refit` is therefore a counterfactual capacity probe, not a reconstruction of
anything that existed during training, and no claim rests on it beyond
"the channel had unused capacity". `L_full`, `L_no_residual` and `L_no_library`
all use the true retirement state.

Scorekeeping. Review 75 predicted residuals would be "more load-bearing than we
would like ... the first warning sign" — WRONG, decisively: they are inert.
Ours registered the rung as unpredictable and declined to give a number, which
was honest but scores as no prediction. The one substantive thing we said —
that H39's ~2% family-computation figure said nothing about ordinary task
identity — is now answered: ordinary task identity is in the library too.

# H53 RESULT (2026-08-25): OUTCOME D — NO DISCRIMINATION AT EITHER SHARING LEVEL

Plan `H53_PARALLEL_FORMATION_PLAN.md` (Amendment 1, frozen `68688b7`). Report
`reports/h53_parallel_formation.json`. Six candidate organizations co-formed in
one lifetime at two bracketing sharing levels, scored by the UNCHANGED H49 LOO
instrument and H50/H51 margins.

    margin vs best wrong (need +0.15 in >= 2/3):
        L1  -0.050 / -0.025 / -0.036
        L3  -0.072 / +0.027 / -0.150
    margin vs SHAM (need +0.15):
        L1  -0.133 / -0.108 / -0.080
        L3  -0.137 / -0.062 / -0.150
    depth effect (L3 minus L1, need >= +0.05 in >= 2/3):
        -0.022 / +0.052 / -0.114        -> 1 of 3 worlds
    recovery of L_4's separation:
        L1  -0.202 / +0.026 / +0.010
        L3  -0.242 / +0.179 / -0.155

Verdict by the frozen table: **D — NO DISCRIMINATION AT EITHER LEVEL.** The
machine-testable L2 trigger evaluates to FALSE, so L2 is not run and the
decision was made without discretion.

Licensed conclusion, exactly as narrowed by Amendment 1: **the shared-parameter
co-formation frontier, if it exists, lies deeper than L3.** NOT that structural
alternatives cost full retraining on this substrate — this design never reaches
independent libraries, and the stop-this-architecture recommendation was
withdrawn from D before the data existed.

The controls that make D readable rather than vacuous all pass:

- **Heads are demonstrably distinct.** Mask-neutralised pairwise divergence is
  0.0068-0.0302 against an independent-development reference (M_4 versus L_4 on
  the same probe) of 0.0596-0.0747 — that is 10-44% of genuine independence, far
  above the registered 5% collapse threshold. NO WORLD COLLAPSED at either
  level. So this is not "sharing destroyed the hypotheses"; the heads really did
  develop differently and still cannot be told apart retrospectively.
- **Every head learned** (first-to-last-quarter prequential improvement, all six
  heads, all six cells) and every head's policy fired on all 64 family tasks.
- **`H = 1` reproduces `M_4` and `L_4` bitwise**, so the substrate contains both
  reference mechanisms exactly.

**The cost accounting is the other half of the result.**

    A_train (device-seconds, six heads vs six independent lifetimes)
        L1  0.767 / 0.833 / 0.833      L3  0.859 / 0.782 / 0.847
    A_state (unique live state vs six independent)
        L1  0.188 (5.3x amortised)     L3  0.848-0.860 (barely amortised)

Co-formation saves 15-23% of training compute at best. The one place amortisation
is real is L1's STATE (heads share everything but their per-task arguments,
0.19), and L1 is precisely the level with no discrimination and — structurally —
no possible future differentiation: at L1 a head's only private state is
per-task alphas, which do not exist for an unseen task, so all six heads give
IDENTICAL sibling endpoints (0.0703 / 0.0553 / 0.0742, equal to four decimals
across heads). L1 co-formation cannot produce differential future fertility even
in principle. At L3, where heads own real state, sibling endpoints finally differ
— TRUE beats SHAM in 2 of 3 worlds, by 0.0026 and 0.0024 log units, which is
noise beside L_4's separation.

Substitutability corroborates nothing, again: at L1 the best WRONG head is MORE
substitutable than TRUE in all three worlds (TRUE -0.010/+0.026/-0.012 versus
0.091/0.077/0.060); at L3 TRUE leads in only 1 of 3.

Scorekeeping. Review 74 (the PI) predicted L1 would COLLAPSE with neutralised
head state very similar across heads — WRONG: L1 heads reached 21%, 21% and 9%
of independent divergence and never fired the collapse test. Review 73 predicted
a frontier `s*` between the levels — NOT FOUND in this range. Ours predicted
outcome C_2 (collapse at L1, L3 margin >= +0.10 short of +0.15) — WRONG on both
halves: no collapse, and L3's margins are mostly NEGATIVE. Ours also predicted
SHAM would remain the best head and be the binding clause — CORRECT, in all six
cells. That is now four consecutive rungs (H50, H51, H53) in which the
structureless control beats every structural hypothesis.

Licensing: nothing new. What H53 removes is the hope that developing candidate
organizations CONCURRENTLY is a cheap substitute for developing them
independently: at the sharing levels reachable here it is neither cheap (A_train
0.77-0.86) nor discriminating (no margin anywhere near +0.15), and the failure
is not explained by the heads collapsing into one another.

# EXPORT BRANCH AMENDMENT 2 (2026-08-25, review 76, before the E1 rung plan exists)

Phase 0's refit measurement (residual inert as trained, 41-46% of trained loss
recoverable when re-fitted) identifies a false-positive route through E1 that the
branch as written would not have caught: an adaptable private residual can
manufacture export-looking numbers while the frozen program contributes little.

Registered in `EXPORT_BRANCH_PROGRAM.md` Amendment 2:

1. Three interfaces on every E1/E2 test — **E1-P** pure program (PRIMARY),
   **E1-PR** program+residual (full-system endpoint, never evidence on its own),
   **E1-R** residual-only with the library neutralised — with
   `Delta_library = L_R - L_PR` as the performance uniquely attributable to the
   library. This subsumes Amendment 1's R-route/R-full split.
2. `L_oracle-program, eps = 0` is the cleanest vocabulary test, and its failure
   branch is frozen now: oracle+residual working while oracle-no-residual fails
   means THE RESIDUAL IS REPAIRING THE LIBRARY and no export claim is licensed.
3. E7 becomes a continuing control reported per cell rather than a Phase 0 audit.
4. Every write-up must separate WHAT THE REPRESENTATION EXPORTS from WHAT A
   DOWNSTREAM ADAPTOR RECONSTRUCTS AROUND IT — 2,000 steps of private adaptation
   grants a capability the lifetime policy declined to use.
5. E1's question is restated: not whether anything is worth exporting (Phase 0
   settled that) but whether a library that fully specifies its trained tasks
   retains stable semantics on an unseen program. Live alternatives: stable
   reusable operations versus a distributed routed basis that only works in
   familiar contexts.

Our note, registered with it: the confound cannot bite on the substrate that
actually passed E1.0. DISC has NO private residual channel, so E1-P is the only
interface it has and E1-PR/E1-R are undefined there. The three-way split becomes
load-bearing when a residual-bearing substrate enters — i.e. at E9, whose export
endpoint is therefore fixed to E1-P by this amendment.

# E1 RESULT (2026-08-26): THE FROZEN LIBRARY EXECUTES PROGRAMS IT NEVER TRAINED ON, AND THE ROUTE IS FINDABLE

Plan `E1_FROZEN_EXPORT_PLAN.md` (Amendments 1-2, frozen `dc161fc`), under
`EXPORT_BRANCH_PROGRAM.md` (Amendments 1-2). Report `reports/e1_export.json`.
Substrate: the three fresh DISC lifetimes, all three eligible by the E1.0 gate
(1.17 / 1.09 / 1.20 against 2.0). Interface E1-P throughout — frozen library,
route only; DISC has no private residual channel, so E1-PR and E1-R are
undefined here rather than skipped.

Geometric-mean query NMSE over 12 held-out programs per stratum per world:

    H1 (triple-novel)      O        O-W      R        R-W      S        F
        world 0          0.00760  0.06874  0.00735  0.05842  0.04432  0.07035
        world 1          0.00190  0.05936  0.00190  0.04810  0.03096  0.03955
        world 2          0.00418  0.06886  0.00374  0.05605  0.04139  0.05310
    H2 (pair-novel)
        world 0          0.00610  0.06520  0.00503  0.05889  0.04379  0.05686
        world 1          0.00451  0.05455  0.00501  0.04859  0.03413  0.04020
        world 2          0.00473  0.07298  0.00334  0.05826  0.04009  0.05064

**E1a — VOCABULARY EXPORTS: PASS**, on both strata, in all three worlds.
`O` beats scratch by +1.76 to +2.79 log units and beats an incompatible world's
library by +2.20 to +3.44, against a registered margin of +0.15. The oracle
figures (0.0019-0.0076) sit at or below the substrates' own TRAINED-task loss
(0.0038-0.0073): executing a program the lifetime never saw costs the frozen
library nothing measurable.

**E1b — THE ROUTE IS FINDABLE: PASS**, on both strata, in all three worlds.
`R` beats scratch by +1.80 to +2.48, and `|log R - log O| <= 0.15` in 5 of 6
cells (H2 world 2 is -0.346 — inferred routing BEATS the teacher route there).
`G_export` is 0.983-1.039: support-only route inference closes essentially all
of the scratch-to-oracle gap.

**H2 is as strong as H1.** The pair-novel stratum — held-out programs containing
an adjacent primitive pair that never occurred in training — matches or exceeds
the triple-novel one on every margin. Whatever the library holds does not depend
on having seen a particular adjacency.

What this licenses under the terminology contract, exactly: the frozen learned
objects CONTAIN TRANSFERABLE COMPUTATION and a task can cheaply IDENTIFY AND USE
that computation. It does NOT yet license the word COMPOSITION: E1's held-out
programs are opportunistic leftovers of the world's own 64-program sample
(constrained so every primitive appeared in every tested position), while the
contract reserves the composition claim for E2's constructed support-split
lifetime. E1's `O` arm passing on H2 is strong evidence that E2 will not fail
for lack of stable objects.

Two boundaries stated so the result is not over-read:

1. **E1b is OFFLINE route inference** — 2,000 Adam steps on 128 support examples
   against a frozen library — not the ONLINE routing that V2 found hard during a
   lifetime. These are different problems and the result does not overturn V2.
2. `F` (full finetune) drives its training objective to ~0 (objective reduction
   1.000 in every cell) and generalises WORSE than route-only adaptation
   (`C_repair` = -0.035 to -0.063). At this budget, unfreezing the library on one
   task's support OVERFITS rather than repairs. Reported as measured; no
   threshold depends on it.

Non-vacuity, all satisfied: claim-bearing arms `R` and `S` reduce their own
objective by more than 1% in every cell (0 weak cells); held-out programs
verified absent from training in code; every primitive of every held-out program
appeared in training in that position; support and query drawn from disjoint
seeded streams; no query label entered any selection.

Scorekeeping. **E1a: ours CORRECT** (we predicted a pass, reasoning from the
1.02 trained-program gate, and predicted `L_O` near trained-task NMSE — it landed
at or below it). Review 75 also gave it a reasonable chance. **E1b: BOTH
PREDICTION SETS WRONG.** Ours said route inference would fail or sit near the
boundary, citing V2's online-routing difficulty and DISC's own weak online
routing; review 75 called "oracle export works, learned route inference lags"
its modal interesting result. Instead inference matched the oracle almost
exactly. The error in both cases was importing an ONLINE result into an OFFLINE
question — the same category slip this project has made before in the other
direction. Our stratum prediction (H2 no worse than H1 for the oracle arm, worse
for inference) is CORRECT for the oracle arm and WRONG for inference: H2's
inference margins are the larger ones.

Licensing: E1a and E1b both pass, so the branch proceeds to **E2** as the frozen
run order specifies. The registered E1a-failure STOP is not triggered, and E9
(export-constrained formation) is not triggered — its trigger was an E1 oracle
failure or an E2 oracle failure, and the first has not occurred.

Instrument disclosure: a first full pass with a MODE-MIXED support-reduction
diagnostic was VOIDED before any verdict was recorded and is preserved at
`reports/e1_export_void_firstpass.json`; its query NMSEs were computed
consistently and match this pass, but its non-vacuity statistic was meaningless.
Amendment 2 replaced it with two mode-consistent reductions and fixed the
clause's conflation of "adapted" with "improved" before the data was read.

# E1-R RESULT (2026-08-26): EXPORT IS RECURRENCE-DEPENDENT

Plan `E1R_RECURRENCE_CONTROL_PLAN.md` (frozen `bed3b91`). Report
`reports/e1r_recurrence.json`. Held-out TASK protocol, uniform across `rho`;
12 held-out tasks per cell; interface E1-P.

    rho   measured r        O        R        S      M_R (log S - log R)
    1.0   +1.000 (3/3)   0.00674  0.00683  0.04214   +1.819
                         0.00219  0.00225  0.03235   +2.665
                         0.00498  0.00314  0.03321   +2.360
    0.9   +0.654/+0.628/+0.639
                         0.02385  0.02307  0.03964   +0.541
                         0.01848  0.01909  0.03535   +0.616
                         0.02368  0.02206  0.03611   +0.493
    0.0   -0.001/-0.001/+0.002
                         0.03859  0.03676  0.03786   +0.029
                         0.04458  0.03848  0.03777   -0.019
                         0.04523  0.03910  0.04010   +0.025

Verdict by the frozen rule: **RECURRENCE-DEPENDENT.** `M_R(1.0) >= +1.0` in 3/3
worlds and `M_R(0.0) <= +0.3` in 3/3, with `rho = 0.9` strictly between.

**At zero recurrence the frozen library is worth nothing.** `M_R` is +0.03 /
-0.02 / +0.03 — a trained 12-operator library gives a held-out task no advantage
over a library initialised at random and trained on that task's own 128 support
examples. The oracle arm is if anything slightly NEGATIVE (`M_O` -0.02 / -0.17 /
-0.12): with independent per-task teachers there is no operator to route to.

So E1's result is about LEARNED REUSE, not about the architecture's function-space
coverage. The alternative reading — twelve tanh-residual operators span enough of
this function class that any trained basis serves — is refuted: the same
architecture, the same operator budget, the same adaptation budget, and the same
scorer produce zero export margin when the world has no recurrence to learn.

**The reproduction check passes.** The `rho = 1` cells were built by an
independent protocol (the world's own tasks 64-75 of a 76-task world, verified
bitwise-identical in its first 64) and land within 0.13 log units of E1's
corresponding margins (+1.797 / +2.793 / +2.403 there against +1.819 / +2.665 /
+2.360 here), inside the registered 0.15 tolerance.

**Export is graded in recurrence, and grows faster than linearly.** Mean `M_R`
is 0.011 at r ~ 0, 0.550 at r ~ 0.64, and 2.281 at r = 1.0. V1's lifetime
advantage was LINEAR in measured recurrence (`R^2 = 0.935`); export margin is
not — most of it appears between r = 0.64 and r = 1.0. Recorded as an
observation, not a law: three grid points cannot fit a curve, and the two
quantities are different (lifetime cost versus held-out-task export).

Scorekeeping. Ours: `M_R(1.0)` reproduces E1 at +1.8 to +2.8 — **CORRECT**
(+1.82 to +2.67). `M_R(0.0)` near zero — **CORRECT** (+0.03 / -0.02 / +0.03),
including the subsidiary prediction that absolute losses would be high for both
arms and the MARGIN would vanish (S 0.038-0.040, R 0.037-0.039). `M_R(0.9)`
above +1.0 — **WRONG**: it is +0.49 to +0.62. We over-estimated the intermediate
point by treating V1's crossing (r ~ 0.484) as though export would be near its
ceiling just above it; instead r = 0.64 delivers under a quarter of the r = 1.0
margin.

Non-vacuity: prefix property verified in code for all nine cells; `R` and `S`
each reduce their own objective by more than 1% in every cell (0 weak); measured
recurrence read from the project's OWN registered instrument
(`world_functional_reuse.json`) rather than recomputed.

Instrument disclosure: two earlier attempts to compute measured recurrence
inside this scorer were wrong (cross-task centering read 0.000 at `rho = 1`
where the true value is exactly 1.0; removing it read 0.983 at `rho = 0`). Both
were caught in the dry run, before any cell was scored. The scorer now reads the
artifact's registered diagnostic, which is the definition every other rung of
this project uses. The `O` arm's per-task functional assignment uses teacher
information and is a CEILING; the verdict is read from `R`, which uses none.

Licensing: E1's interpretation stands and is now causally anchored. E2 proceeds
as the frozen run order specifies, and inherits a stronger prior: whatever E2
finds about composition will be about learned reusable structure, since the same
measurement says the structure vanishes when recurrence does.

# E2 RESULT (2026-08-26): COMPOSITION HOLDS, INCLUDING IN POSITIONS THE OPERATOR NEVER OCCUPIED

Plan `E2_COMPOSITION_PLAN.md` (Amendment 1, frozen `36d7dbf`). Report
`reports/e2_composition.json`. Support-split worlds 0-2, discrete substrate,
interface E1-P. 12 held-out programs per stratum per world.

    stratum / world      O        O-W      R        R-W      S       O-S     R-S     R-O
    H1 triple-novel  w0 0.00315  0.06418  0.00315  0.05739  0.04630  +2.688  +2.688  +0.000
                     w1 0.00347  0.06158  0.00342  0.05221  0.03283  +2.246  +2.263  -0.017
                     w2 0.00287  0.06608  0.00290  0.05730  0.03809  +2.584  +2.576  +0.008
    H2 pair-novel    w0 0.00283  0.06135  0.00283  0.05643  0.04149  +2.684  +2.684  +0.000
                     w1 0.00373  0.06470  0.00321  0.05455  0.02861  +2.037  +2.186  -0.149
                     w2 0.00374  0.05846  0.00377  0.05332  0.03653  +2.280  +2.270  +0.010
    H3 position-novel w0 0.00313 0.06902  0.00293  0.05882  0.04533  +2.674  +2.739  -0.065
                     w1 0.00403  0.05958  0.00309  0.05247  0.03399  +2.132  +2.398  -0.266
                     w2 0.00393  0.06797  0.00351  0.06128  0.03446  +2.171  +2.284  -0.113

**All three strata pass in all three worlds**, against a registered +0.15 margin
on three separate comparisons (oracle vs scratch, oracle vs an incompatible
world's library, inference vs scratch). Under the terminology contract this is
the rung licensed to use the word COMPOSITION, and it is earned: a
pre-specified split with verified coverage, balance <= 2.0, and >= 21 distinct
contexts per primitive, frozen and written to the artifact before training.

**H3 is the result worth stating on its own.** Three `(primitive, position)`
placements per world were withheld from training ENTIRELY — verified in code
that no training program contains one — and held-out programs then placed those
primitives exactly where they had never occurred. Performance is
INDISTINGUISHABLE from the familiar-position strata: H3's oracle losses
(0.0031 / 0.0040 / 0.0039) sit inside H1's range (0.0029-0.0035), and its
margins (+2.13 to +2.67) match H1's (+2.25 to +2.69).

    A learned operator retains its semantics in a program position it never
    occupied during training.

The withheld positions included the LAST position in all three worlds (0,1),
(1,2) and (3,2) among them, so the prediction that any positional penalty would
grow with depth was testable and found nothing to grow.

**Inference beats the teacher's own route on H3, consistently** (`R - O` =
-0.065 / -0.266 / -0.113, negative in all three worlds, and negative or zero in
7 of 9 cells overall). The functional assignment from E0.1 is not optimal, and
support-only inference finds a better route through the same frozen library.
This sits with E0.1's weak assignment margins (0.002-0.019 here): the mapping
from learned object to teacher primitive is barely determined, yet execution and
composition work regardless. Substitutability without sharp identity is
sufficient for export — which is a substantive finding about what "primitive"
needs to mean, and an argument for the terminology contract's insistence that
identity claims and use claims are different.

Scorekeeping. `H1`/`H2` pass as predicted, with margins within ~0.5 log units of
E1's — CORRECT. On `H3` we registered "near even, slight lean to PASS for the
oracle arm and FAIL-or-marginal for the inference arm", plus a prediction that
any failure would be larger for later positions. The oracle lean was CORRECT;
the inference call was WRONG in the interesting direction — inference is the
BETTER arm on H3, not the weaker one; and the depth prediction was untestable
because there was no failure to grade.

Non-vacuity, all satisfied: withheld placements verified absent from every
training program; every held-out program verified absent from training; every
H3 program verified to contain a withheld placement; `R` and `S` each reduce
their own objective by more than 1% in every cell (0 weak of 108); split
diagnostics (balance 1.69-2.00, contexts 21-26) recorded in the artifact before
the lifetime ran.

Licensing: the branch may now say COMPOSITION for this substrate at exact reuse.
It may NOT yet say synthesis (no compact program variable has been priced, and
route optimization is not synthesis under the contract) and it may not say
anything about depth beyond 3. The frozen run order sends the branch to E8
(length generalization) next.

# E8 REGISTRATION (2026-08-26, review 77): IS THE OPERATOR INTERFACE CLOSED UNDER LENGTH?

Plan `E8_LENGTH_PLAN.md`; frozen before any code. Review 77 accepted in full,
with its two design additions folded in before the plan was written.

Question: E2 established same-depth systematicity; E8 asks whether the interface
is closed under a CHANGE OF LENGTH, separating "a learned length-3 algebra" from
"operators that iterate as a DSL".

Two preconditions VERIFIED before the plan was frozen. (a) `Primitive.random`
does not depend on `program_length`, so depth-2 and depth-4 worlds from the same
seed carry EXACTLY the same six teacher operators (checked elementwise on U, V, b
for all three worlds) — no confound between new depth and new operators. (b) The
executor hardcodes depth (`for step in range(self.task_steps)`), so a
variable-depth executor is required before any length failure is interpretable;
its registered control is BITWISE reproduction of the current executor at depth 3
on the real artifacts, and E8 does not run if that fails.

Conditions, per review 77: **E8a** depth 2, familiar positions; **E8b** depth 4,
whose fourth operation occupies an execution position that never existed in
training — the direct continuation of E2's H3. Arms are E1/E2's unchanged, oracle
computed and reported FIRST. Registered diagnostic: per-step error `e_1..e_D`
against the teacher's intermediate states, so a depth-4 failure can be read as
fourth-step breakage (`e_4` alone large) versus compounding (`e_t` growing).

Registered branches: both depths closed -> the interface extrapolates in length;
depth-4 oracle closed but inference not -> the WRITER is missing, successor
E3/E5, library unchanged; depth-4 oracle not closed while depth 2 is ->
composition is bounded by the executor and the successor is a variable-length
executor, not a better recognizer; depth 2 not closed -> re-examine the
equivalence control before concluding anything.

Predictions. Review 77: depth 2 very likely; depth-4 oracle 60-70%; depth-4
inference lower. Ours: depth 2 passes; **we lean slightly AGAINST depth-4 oracle
passing at the registered margin**, on distributional rather than architectural
grounds — each operator was fitted on states produced by at most two prior
operators, and a fourth step feeds it a state one composition deeper than
anything it saw. We therefore predict `e_t` GROWING with `t` rather than a clean
fourth-step break, and that depth-4 inference partially compensates (as inference
beat the oracle on H3), possibly landing closer to the threshold than the oracle.
If depth 4 passes cleanly, our distributional worry was wrong.

Also recorded from review 77, as a refinement of the terminology contract: an
OPERATIONAL definition of primitive-like status — survives freezing, is
load-bearing, works in unseen combinations, retains meaning across positions, and
needs no operator repair — in place of teacher matching. E1, E1-R and E2 together
satisfy all five for this substrate at exact reuse.

# E8 RESULT (2026-08-26): THE OPERATOR INTERFACE IS CLOSED UNDER VARIABLE-LENGTH COMPOSITION

Plan `E8_LENGTH_PLAN.md` (frozen `473d34b`). Report `reports/e8_length.json`.
Libraries are the E1 discrete artifacts, trained at depth 3 and FROZEN; only the
executor changed, and its registered gate passed first.

**Equivalence control: BITWISE EQUAL AT DEPTH 3 in all three worlds** (16 tasks
each, 48 total). The variable-depth executor reproduces the shipped one
tensor-for-tensor, so a length result here is about the interface and not about
an architecture that hardcoded `D = 3`.

    condition / world      O        O-W      R        R-W      S       O-S     R-S     R-O
    E8a depth 2   w0    0.00333  0.03743  0.00334  0.03416  0.03213  +2.267  +2.265  +0.002
                  w1    0.00151  0.03601  0.00150  0.03005  0.02188  +2.671  +2.679  -0.008
                  w2    0.00283  0.03702  0.00264  0.03375  0.02392  +2.136  +2.204  -0.068
    E8b depth 4   w0    0.00959  0.10409  0.01018  0.08926  0.05924  +1.821  +1.761  +0.059
                  w1    0.00292  0.09518  0.00359  0.07747  0.03731  +2.549  +2.342  +0.208
                  w2    0.00676  0.10892  0.00574  0.08564  0.05830  +2.155  +2.319  -0.164

**LENGTH-CLOSED at both depths**: oracle and inference both clear the registered
+0.15 margin over scratch and over an incompatible world's library, in 3 of 3
worlds, at a length SHORTER and a length LONGER than anything trained. Depth 4
introduces a fourth execution position that never existed during training, and
it is handled.

**The per-step diagnostic answers the question it was designed for.** Oracle
errors after each step, geometric means:

    depth 4, world 0:  0.0013  0.0038  0.0066  0.0096
    depth 4, world 1:  0.0005  0.0011  0.0020  0.0029
    depth 4, world 2:  0.0012  0.0029  0.0049  0.0068

Error GROWS SMOOTHLY with step index — roughly linearly, about 6-7x from step 1
to step 4 — rather than staying flat and breaking at the fourth. So the interface
degrades by COMPOUNDING, not by failing at an unseen execution position. Two
consequences worth stating. First, the error at step 3 OF A FOUR-STEP PROGRAM
(0.0066 / 0.0020 / 0.0049) is comparable to these libraries' own trained-task
loss at the end of a three-step program (0.0073 / 0.0038 / 0.0043), so the
executor is not degraded by being asked to continue. Second, the degradation is
gentle enough that depth-4 final error stays 6-20x better than scratch.

**Inference tracks the oracle at both depths** (`R - O` = +0.002 / -0.008 /
-0.068 at depth 2 and +0.059 / +0.208 / -0.164 at depth 4; inference is better in
one world at each depth). The writer is not the bottleneck here, which is the
outcome review 77 called less likely than the oracle-only branch.

Scorekeeping. Review 77: depth 2 "very likely passes" — CORRECT; depth-4 oracle
"60-70%" — CORRECT and better calibrated than ours; depth-4 inference "lower than
oracle" — PARTIALLY CORRECT (worse in 2 of 3 worlds, better in the third, and it
passes everywhere). Ours: depth 2 passes — CORRECT; **we leaned AGAINST the
depth-4 oracle passing at the registered margin — WRONG**, and it passed by
+1.82 to +2.55. Our reasoning was that each operator had been fitted on states at
most two compositions deep and a fourth step leaves that distribution; the
distributional effect is REAL and visible in `e_t`, but an order of magnitude too
small to matter. **Our prediction about the SHAPE was CORRECT**: `e_t` grows with
`t` rather than breaking at step 4, exactly as registered, and that is the
diagnostic review 77 asked for.

Non-vacuity: equivalence control bitwise in all worlds before any cell scored;
test programs verified of the right depth and absent from training; `R` and `S`
each reduce their own objective by more than 1% in every cell (0 weak of 144);
the frozen libraries are the E1 artifacts, unmodified.

Licensing, under the terminology contract. The branch may now say that these
learned objects behave as a COMPOSITIONAL VOCABULARY CLOSED UNDER LENGTH for this
substrate at exact reuse: they export (E1), the effect is caused by recurrence
(E1-R), they compose systematically including in positions never occupied (E2),
and they compose at lengths never trained (E8). It may still NOT say SYNTHESIS —
no compact program variable has been priced (E3) and no recognizer has been
built (E5). The frozen run order sends the branch to E3 next.

# E3 REGISTRATION + BRANCH ORDER (2026-08-26, review 78)

Review 78 accepted. Official branch order, registered before any of it runs:

    E3 development -> freeze the sealed export confirmation -> open 800-829
    -> close the composition/program claim -> E5 synthesizer -> E6 invention

with the CONFIRMATION BLOCK treated as more important than E3: E1, E1-R, E2 and
E8 are all development results on worlds 0-2 and none has been banked, which by
this project's own standards is overdue. E5 does not start before the block.

E3 plan: `E3_PROGRAM_ECONOMY_PLAN.md`. Three separate claims — E3a syntax
sufficiency (store nothing but `(z_1..z_D)`), E3b two-part economy (the
headline), E3c semantic controls including the GAUGE control where route and
library are permuted CONSISTENTLY and behaviour must be preserved. Every
component charged: `D*(library)` by the established interpolated
rate-distortion instrument at three contribution-relative budgets (1%, 5%, 25%),
plus a length code `log2(D_max)` charged even at constant depth, plus route bits
`D log2(slots)`. Correctness is FUNCTIONAL throughout; no claim reads route
agreement against teacher IDs.

Registered predictions. E3a passes structurally; E3c passes with the gauge
control exact. **E3b: we predict PROGRAM ECONOMY HOLDS DECISIVELY, and we
disagree with review 78's hedge that the library is "the elephant in the room".**
The shared library is 12 operators; the private alternative needs 64 x 3 = 192
operator-equivalents for the same tasks, so sharing wins by ~16x on the only
expensive term while the program corpus costs ~688 bits. The failure condition is
therefore TASK COUNT, not library size — the amortization law one level up, a
vocabulary paying when `H x s_bar > lambda D*(V)` — and we predict the measured
amortization point lands in the low single digits to low tens of tasks. If it
lands above 64, review 78 is right and we are wrong. Least confident:
`D_program` versus `D_continuous`, where both amortize a library and the contest
is 10.75 route bits against the continuous route's `D*`; we expect the program to
win by a much smaller factor than against the private alternative.

Also registered from review 78, to be honoured when the sealed plan is drafted:
seeds 800-829; orthogonal estimands (C1 export, C2a/b/c the three novelty strata
with H3 as flagship, C3 depth-4 closure, C4 drift quantified rather than merely
monotone, C5 optional E3 economy); a HIERARCHICAL verdict so that a drift miss
cannot erase a composition pass; and structural assertions that FAIL THE RUN
rather than warn.

# E3 RESULT (2026-08-26): PROGRAM REPRESENTATION - SUFFICIENT, ECONOMICAL AND CAUSAL

Plan `E3_PROGRAM_ECONOMY_PLAN.md` (Amendments 1-2, frozen `97f2413`). Report
`reports/e3_program_economy.json`. Existing artifacts only.

**E3a SYNTAX SUFFICIENCY: PASSES, and structurally.** Storing nothing but the
literal sequence `(z_1, z_2, z_3)` reproduces the model's predictions BITWISE for
64/64 tasks in all three worlds (max NMSE deviation 0.00e+00). The task solution
really is the discrete syntax; there is no residual task state doing hidden work.

**E3b PROGRAM ECONOMY: PASSES on the primary clause, 3/3 worlds.** All rates are
BEHAVIOURAL (Amendment 1): the smallest interpolated bits/scalar whose COMPOSED
task NMSE stays within 10% of the unquantized model, so every representation is
behaviour-preserving by construction of its own rate.

    world 0: rate 4.99 b/scalar | library  15877 + programs 880 =  16758   private  236214   amortize@4.3 tasks
    world 1: rate 5.00 b/scalar | library  15889 + programs 880 =  16769   private  257687   amortize@4.0 tasks
    world 2: rate 4.70 b/scalar | library  14962 + programs 880 =  15842   private  234075   amortize@4.1 tasks

A program costs **10.75 bits of route plus a 3-bit length code = 13.75 bits per
task**; the whole 64-task corpus is 880 bits against a library of ~15-16k. The
private alternative — each task keeping its own copies of the operators it uses,
each compressed until THAT TASK degrades by the tolerance — costs 234-258k bits.
The shared vocabulary plus explicit programs is **14-15x cheaper**, and the
measured amortization point is **4.0-4.3 tasks**.

Note the private operators DO compress harder in two of three worlds (4.60-5.06
b/scalar against the shared 4.70-5.00): a private operator serves one
distribution and a shared one serves all of them, which is the V4R mechanism and
the real risk this comparison was built to expose. It is simply swamped by the
count: 12 shared operators against 64 x 3 = 192 private ones.

**E3b SECONDARY (versus a continuous-route learner): FAILS, and the failure is
informative.**

    world 0: continuous artifact ABSENT (not substituted)
    world 1: D_continuous  14775 = library  10852 + routes  3923   (8 slots, 2.55 b/scalar routes)
    world 2: D_continuous  14579 = library  10229 + routes  4349   (8 slots, 2.83 b/scalar routes)

The discrete program wins the ROUTE term decisively — 13.75 bits per task against
61.3 (3923/64), a **4.5x** advantage for explicit syntax — and loses the total
because the continuous artifact's library is smaller: **8 slots against 12**, for
the same six teacher primitives. That is a capacity choice made when those
lifetimes were configured, not a property of program representation, so the
aggregate comparison is CONFOUNDED BY SLOT COUNT and is reported as failing
exactly as registered rather than reinterpreted. A matched-slot continuous
comparison is the obvious successor and is not run here.

**E3c SEMANTIC CONTROLS: PASSES, 3/3 worlds.** The GAUGE control — library and
route permuted CONSISTENTLY — preserves predictions BITWISE for 64/64 tasks in
every world. The three wrong-code controls, all at identical bit cost, collapse:
wrong route +1.94 to +2.13 log units, shuffled library +1.80 to +2.16, wrong
depth +1.72 to +2.12. So the symbol names are arbitrary while the
syntax-semantics relation is causal - which is exactly what the tiny
teacher-assignment margins (0.001-0.019) demanded be shown separately.

Scorekeeping. E3a and E3c as predicted. **E3b primary: OURS CORRECT and review
78's hedge WRONG** - we predicted a decisive win with the binding variable being
TASK COUNT rather than library size, and registered that the amortization point
should land "in the low single digits to low tens of tasks". Measured: 4.0-4.3.
Review 78 called `D*(L) ~ 25k bits` "the elephant in the room"; at 64 tasks the
elephant amortizes in four. **E3b secondary: BOTH WRONG in the same direction** -
we expected the program to beat the continuous representation by a smaller
margin; it loses outright, on a slot-count difference neither of us anticipated.

Licensing. With E1 (export), E1-R (recurrence-caused), E2 (composition including
position-novel), E8 (length closure) and now E3, the five conditions review 78
set for the word PROGRAM are met for this substrate at exact reuse: compositional
semantics, a frozen vocabulary, compact explicit syntax, syntax that causally
determines computation, and no operator repair. The branch may say LEARNED
PROGRAMS OVER A LEARNED COMPUTATIONAL VOCABULARY. It may NOT say SYNTHESIS, which
is E5.

All of this remains DEVELOPMENT evidence on worlds 0-2. The registered next step
is unchanged and is now overdue: freeze the sealed export confirmation and open
seeds 800-829.

# EXPORT CONFIRMATION REGISTRATION (2026-08-26, review 79): SEEDS 800-829

Plan `EXPORT_CONFIRMATION_PLAN.md`, frozen before any world in the band is
generated. **Band verified untouched mechanically** before drafting: no artifact
carries a world seed in 800-829 and no report references it.

Thesis: at exact reuse, lifetime learning produces a compact learned PROGRAM
LANGUAGE whose frozen operations systematically compose on unseen programs and
unseen execution lengths. Components preregistered independently, with a
HIERARCHICAL verdict (PROGRAM / EXPORT / COMPOSITION / LENGTH-CLOSED COMPOSITION
/ FULL BLOCK / DRIFT MECHANISM) so one mechanistic miss cannot erase a direct
behavioural result.

Protocol: ONE support-split discrete lifetime per world carries every estimand -
trained tasks for C1, the three held-out strata for C2/C3, depth-2/4 programs for
C4/C5. Consequence recorded because it changes provenance: C2's interval derives
from E2's H1 stratum (support-split) rather than E1's opportunistic holdouts.
8 programs per stratum/condition, 30 worlds; the replication unit is the world.

Intervals derived MECHANICALLY from the development statistics, not from
illustrative numbers:

    C1a  bitwise 64/64 in >= 28/30                  (dev 64/64, 3/3)
    C1b  mean Q_D >= 2.0, >= 28/30 above 1.5        (dev 2.646/2.732/2.693)
         mean N* in [3.0, 6.0]                      (dev 4.32/3.96/4.11)
    C1c  gauge bitwise >= 28/30; each wrong-code
         control >= 1.0 log unit in >= 28/30        (dev bitwise 3/3; 1.72-2.16)
    C2   mean G_export in [0.75, 1.15]; and
         log L_S - log L_O >= 1.5 in >= 28/30       (dev 0.983-1.039; 2.04-2.79)
    C3   per stratum mean >= 1.5, >= 28/30 above 1.0
         H1 dev 2.688/2.263/2.576, H2 2.684/2.186/2.270,
         H3 (flagship) 2.739/2.398/2.284
    C4   mean Delta_D4 >= 1.25, >= 28/30 above 0.75 (dev 1.761/2.342/2.319)
         depth 2 mean >= 1.5 (secondary)            (dev 2.204/2.265/2.679)
    C5   mean b in [0.3, 0.9]; mean q in [0.45, 0.95];
         q < 1.5 in >= 28/30                        (dev b 0.661/0.566/0.566,
                                                     q 0.611/0.745/0.687)

**A correction to review 79's own proposal, made before freezing.** It suggested
predicting `q ~ 1` on the grounds that the fourth call should behave like another
ordinary application. Our development data says otherwise: the step ratios
DECELERATE (2.99 -> 1.74 -> 1.45 in world 0), giving `q` = 0.611 / 0.745 / 0.687.
Registering `q ~ 1` would have preregistered a prediction our own data
contradicts, so the interval is [0.45, 0.95] and the registered statement is that
depth-4 drift is a DECELERATING continuation rather than a novel-position
discontinuity.

Registered predictions. Ours: C1a, C1c and C3 pass comfortably (development
effects are 10-20x the registered floors); C1b passes near Q_D 2.65 and N* 4;
C2 passes. **C4 is the estimand we would bet against most readily** - its
development minimum (1.761) sits closest to its floor and depth 4 is the only
condition asking the vocabulary to leave the distribution it was fitted on.
**C5's q is where a sealed miss would be most informative**: if q returns near 1,
the deceleration we measured was a three-world accident.

Review 79's: expects replication, with shrinkage rather than absence as the risk.

E5 does not start before this block closes.

# SEALED EXPORT CONFIRMATION RESULT (2026-08-27): FULL PROGRAM-LANGUAGE BLOCK CONFIRMED

Plan `EXPORT_CONFIRMATION_PLAN.md`, frozen and hashed at `4b1f8cd` BEFORE any
world in the band existed. Seeds 800-829, thirty support-split discrete
lifetimes, one per world, all 30 completed. Report
`reports/export_confirmation.json`. Verdict read once, from the frozen table.

    VERDICT
      PROGRAM CONFIRMED                       yes   (C1a + C1b + C1c)
      EXPORT CONFIRMED                        yes   (C2)
      COMPOSITION CONFIRMED                   yes   (C2 + C3)
      LENGTH-CLOSED COMPOSITION CONFIRMED     yes   (C2 + C3 + C4)
      FULL PROGRAM-LANGUAGE BLOCK CONFIRMED   yes   (C1-C4)
      DRIFT MECHANISM CONFIRMED               yes   (C5)

    estimand                     sealed (n=30)              registered        development
    C1a syntax sufficiency       bitwise 64/64, 30/30       >= 28/30          64/64, 3/3
    C1b Q_D                      2.714  [2.667, 2.771]      mean >= 2.0       2.646-2.732
    C1b N*                       4.024  [3.800, 4.225]      mean in [3, 6]    3.96-4.32
    C1c gauge                    bitwise 64/64, 30/30       >= 28/30          bitwise 3/3
    C1c collapse (route/lib/dep) 2.460 / 2.470 / 2.162      each >= 1.0       1.72-2.16
                                 mins 1.995 / 1.817 / 1.749
    C2  G_export                 1.0049 [0.998, 1.044]      mean in [.75,1.15] 0.983-1.039
    C2  oracle leg               2.379  min 1.836           >= 1.5, 28/30     2.04-2.79
    C3  H1 / H2 / H3             2.411 / 2.457 / 2.406      each mean >= 1.5  2.19-2.74
                                 mins 1.933 / 1.771 / 1.670; 0 worlds below 1.0
    C4  depth 4                  2.286  min 1.796           mean >= 1.25      1.761-2.342
                                 0 worlds below 0.75
    C4  depth 2 (secondary)      2.452                      mean >= 1.5       2.204-2.679
    C5  b                        0.581  [0.470, 0.782]      in [0.3, 0.9]     0.566-0.661
    C5  q                        0.785  [0.574, 1.107]      in [0.45, 0.95]   0.611-0.745
                                 2 worlds >= 0.95; 0 worlds >= 1.5

Every clause passed with no world below any per-world floor, no fatal structural
assertion, and no arm failing its adaptation check across 30 worlds.

**What is now confirmed, in the terminology the contract permits.** At exact
reuse, on this synthetic operator substrate, lifetime learning produces a
COMPACT LEARNED PROGRAM LANGUAGE: a frozen vocabulary whose operations execute
programs the lifetime never trained on (C2), compose systematically on unseen
triples, unseen adjacent pairs and — the flagship — in POSITIONS THE OPERATOR
NEVER OCCUPIED (C3), remain executable at program lengths never trained
including a fourth execution position that did not exist (C4); whose task
solutions are literally the discrete sequence, bitwise (C1a), 14-15x cheaper
than private coding and amortizing after four tasks (C1b), with symbol names
arbitrary but the syntax-semantics binding causal (C1c). SYNTHESIS remains
unclaimed: E5 has not run.

**Scorekeeping.**
- **C4 was the estimand we said we would bet against most readily.** WRONG:
  2.286 mean, min 1.796, zero worlds below the floor - and above its own
  development minimum. Our stated reason (operators fitted on states at most two
  compositions deep) has now been wrong twice in the same direction, at E8 and
  here. Recorded as a standing calibration error: we over-weight distributional
  arguments against this substrate.
- **C5's q was where we said a miss would be most informative.** It did not
  miss, but it moved: development 0.681 -> sealed 0.785, with two worlds above
  0.95 and a maximum of 1.107. The deceleration is real and slightly weaker than
  three development worlds implied.
- **The mechanical derivation of C5's interval is what made it pass.** Review 79
  proposed registering `q ~ 1` on the reasoning that the fourth call behaves like
  an ordinary application. We refused, derived [0.45, 0.95] from development, and
  recorded the disagreement. Sealed `q` is 0.785 - which a `q ~ 1` registration
  (any interval centred there) would have MISSED. Deriving intervals from the
  data rather than from a plausible story is not a formality; here it decided a
  clause.
- Review 79 expected replication with SHRINKAGE as the risk. Shrinkage was
  minimal: composition means moved from 2.19-2.74 (development) to 2.41-2.46
  (sealed), and the MDL quantities barely moved at all - `Q_D` spans 0.104 across
  thirty untouched worlds and `N*` sits at 4.02 +/- 0.21.

**Instrument disclosures, all made before the band opened.** Two defects were
caught by dry-running the sealed scorer against development artifacts: a WORLD
MISMATCH in which `World.generate` produced the same 64 opaque task IDs but
different programs (63/64), silently pairing a support-split model's routes with
another world's targets; and a PROCESS-DEPENDENT SEED derived from Python's
built-in `hash()`, which gave different values in different processes. Both were
fixed, the first with a fatal assertion that the reconstructed programs equal the
recorded split. The frozen plan was not changed.

**Licensing.** The export branch is banked. E5 (the program recognizer /
synthesizer) is now unblocked, as is E6. No development verdict is altered by
this block; it confirms them.

# E5 REGISTRATION (2026-08-27, review 80): CAN THE LEARNER WRITE THE PROGRAMS?

Plan `E5_SYNTHESIZER_PLAN.md`, frozen before any code. Development worlds 0-2;
the sealed band 800-829 is spent and is NOT reused as development data.

The sealed block closed `C_express`. E5 measures `C_find` and `C_amortize`:
can learned inference recover FUNCTIONALLY GOOD programs at substantially less
search or sample cost than optimization? Correctness is functional throughout -
E0.1's assignment margins and E2/E8's `R < O` cells established that the learned
vocabulary uses a different gauge, so exact-route recovery is a diagnostic and
gates nothing.

Arms: **O** oracle, **ENUM** exhaustive search over all `slots^D` programs,
**OPT** the sealed route optimization, **REC** a deep-sets recognizer
`q_phi(p | D_support)` with top-`k` re-ranking (`k in {1, 5, 25}`), **S**
scratch. The recognizer trains only on a world's 64 training programs against
each task's OWN argmax route (its program under E3's syntax sufficiency), never
a teacher label, with the library frozen.

Registered outcomes: SYNTHESIS DEMONSTRATED requires BOTH an oracle gap <= 0.15
AND `C_find(REC) <= 0.1 x C_find(best of ENUM, OPT)` in executions AND
device-seconds; otherwise AMORTIZATION WITHOUT QUALITY, QUALITY WITHOUT
AMORTIZATION, or NO SYNTHESIS. The word SYNTHESIS is licensed by the first only.

Registered predictions. Ours: **`ENUM` beats `OPT`** - 1,728 forward executions
against 2,000 forward+backward passes - so the meaningful comparison is `REC`
versus `ENUM`, registered now rather than after seeing it. **Modal outcome:
QUALITY WITHOUT AMORTIZATION.** A recognizer should reach the oracle gap easily
(the target is three integers and E3 showed the behaviour-to-program mapping is
well determined), but beating 1,728 cheap executions by 10x once training is
charged is a different matter. Registered consequence if that is what happens:
at `D = 3, slots = 12` this domain is too small for amortized synthesis to pay,
and the correct successor is a DEEPER or WIDER program space where enumeration
is infeasible - not a better recognizer.

Review 80's: expects `C_find(REC) << C_find(OPT)` with `L_REC ~ L_O`, licensing
learned program synthesis.

Also registered from review 80, as standing rules now in `AGENTS.md`: do not
infer a binding generalization barrier from unseen internal-state distributions;
and register the region the data supports rather than the story that sounds
clean. E6's successor law is recorded as `H s_desc + beta H s_search > D*(A)` -
a primitive may now pay through description AND search savings.

# E5 (2026-08-27): the writer. VERDICT AMORTIZATION WITHOUT QUALITY at BOTH settings

Plan `E5_SYNTHESIZER_PLAN.md` frozen at `72a4ae6` (Amendments 1-2). Development
worlds 0-2. Report `reports/e5_synthesizer.json`. Decision rules registered
before any code; outcome computed per setting by the scorer.

    D = 3 (space 1,728, ENUM feasible)     AMORTIZATION WITHOUT QUALITY
    D = 6 (space 2,985,984, ENUM infeasible) AMORTIZATION WITHOUT QUALITY

The word SYNTHESIS is NOT licensed. `EXPORT_BRANCH_PROGRAM.md`'s five layers
stand where the sealed block left them: representation reuse, exportable
computation, composition and length closure are banked; PROGRAM WRITING is not.

## D = 6 eligibility gate: PASSED 3/3

Registered: the oracle must beat scratch by >= 0.75 log units in >= 2 of 3
worlds, or `D = 6` is reported UNINTERPRETABLE. Measured 2.02 / 2.16 / 2.04.
Depth 6 is a real test of the writer, not a degraded executor.

## Scorekeeping against the registered predictions

**Ours, prediction 1 (ENUM beats OPT on cost "at least ~2x, probably more", and
matches or beats it on quality): CONFIRMED, magnitude badly underestimated.**
ENUM was 26-28x cheaper in device-seconds (0.298-0.354 s against 7.66-9.94 s)
and better in 2/3 worlds on quality (0.00424 vs 0.00516; 0.00350 vs 0.00422;
tie in w1). The registered reframing follows: the opponent a writer must beat
at `D = 3` is exhaustive search, not gradient search.

**Ours, prediction 2 (QUALITY WITHOUT AMORTIZATION as the modal `D = 3`
outcome): WRONG, and exactly inverted.** We predicted the recognizer would
reach the oracle gap easily and fail on cost. It failed on quality (best gap
+0.32 against <= 0.15) and passed the cost clause with enormous room.

**Ours, prediction 3 (`OPT` degrades at `D = 6` because gradients now search a
2.99M-point space): WRONG, 3/3.** OPT MATCHED OR BEAT THE ORACLE at depth 6
(-0.21 / -0.04 / -0.15) having sat at parity at depth 3 (+0.00 / +0.05 / -0.18).
Route optimization does not degrade with program-space size in this domain.

**Ours, prediction 4 (SYNTHESIS near even at `D = 6`): WRONG.** The quality
clause failed by more at `D = 6` (+0.42 / +1.51 / +0.31) than at `D = 3`.

**Review 80's (`C_find(REC) << C_find(OPT)` with `L_REC ~ L_O`, which would
license learned program synthesis): HALF CONFIRMED.** The cost half is true by
orders of magnitude; the quality half is false in every cell.

**Amendment 1's drift-law forecast: SUCCESSFUL, the first out-of-sample use.**
Predicted `e_6 ~ e_4 exp(2b) ~ 0.019` from the sealed `b = 0.581` before any
`D = 6` cell ran; measured 0.01752 / 0.00962 / 0.01430. World 0 within 8%; all
three at or below the forecast, so the forecast was conservative in the safe
direction. Review 78 proposed the drift curve as a computable compositional
horizon and it now has one confirmed predictive use.

## The finding the registered cost clause does not capture, reported per the plan

The clause counts `C_find` only, with `C_amortize` "reported beside it". Beside
it, the writer never pays for itself:

    setting  C_amortize (s/task)   the search it replaces (s/task)
    D = 3    7.6 / 9.1 / 11.6      ENUM 0.30-0.35
    D = 6    33.7 / 36.7 / 34.0    OPT  16.2-17.8

In 6 of 6 cells, TRAINING the writer costs more than simply searching, and at
`D = 6` it costs about twice as much. So the honest one-line reading is not
"cheap but worse" - it is that at this scale amortization is a net loss even
before quality is considered, and the recognizer is second-best at a premium.

## Non-vacuity, disclosed: one cell FAILS its registered check

The plan required the recognizer's training loss to decrease materially before
its numbers may be read. `D = 6` world 1 does NOT: 14.917 -> 14.706 against a
uniform-prior loss of 14.909. Its REC arm is therefore not a writer at all but
"draw k programs from a near-uniform prior, keep the best on support", and its
+1.90/+1.62/+1.51 gaps are labeled vacuous rather than counted as evidence about
recognizers. The scorer did not enforce this clause; it is enforced here by
hand. THE VERDICT IS UNCHANGED: the rule is 2 of 3, and worlds 0 and 2 trained
(14.93 -> 0.00 and 14.94 -> 0.25) and fail the quality clause on their own.

## Secondary, never decisive

Exact-route agreement with the teacher was 0.00-0.33 at `D = 3` and 0.00 in all
three `D = 6` worlds, while the same recognizers' functional NMSE improved
monotonically in `k`. Consistent with E0.1/E2/E8: the learned vocabulary uses a
different gauge, and route agreement remains uninformative about use.

# Review 81 (2026-08-27): terminology correction, and a claim we were understating

Filed `reviews/reviewer-feedback-81.txt`, indexed. Read after E5. No E5 number
changes; this entry records a TERMINOLOGY split and one correction to the
reviewer, both registered before E6 is drafted.

## The split, adopted

    SEARCH-BASED PROGRAM SYNTHESIS   demonstrated
    AMORTIZED PROGRAM WRITER          not demonstrated

`EXPORT_BRANCH_PROGRAM.md`'s contract said route optimization "is not SYNTHESIS
until a compact program variable exists or the search space is explicitly
program-structured". Both conditions are now MET and have been since E3: the
program variable is a length-`D` vector of integer slot indices, the search
space IS that variable, and E3 confirmed bitwise in 30/30 sealed worlds that a
task's solution IS the discrete sequence. The clause was written when neither
held; it is satisfied now, so the word is earned for the SEARCH sense only.

Verified on the artifact rather than accepted from the narrative:
`DiscreteLibraryLearner._coefficients` returns a ONE-HOT route whenever the
module is not in training mode, and `adapt_cell` calls `.eval()` before scoring.
Every OPT and R number this project has reported is therefore the execution of a
hard discrete program; the relaxation is the search medium, never the answer.

## Correction to review 81: this is SEALED, not developmental

Review 81 labels search-based synthesis "demonstrated developmentally". That
understates it. The sealed block's **R** arm IS this procedure -
`EXPORT_CONFIRMATION_PLAN.md` line 43, routes "inferred from 128 support
examples, 2,000 Adam steps at lr 0.01" - and it confirmed on unseen triples,
unseen adjacent pairs, unseen operator POSITIONS and unseen program lengths
across seeds 800-829. So the licensed sentence is:

> On 30 sealed worlds, gradient search over a frozen learned vocabulary
> recovered discrete programs that solved structurally novel tasks, including
> programs using operators in positions those operators never occupied.

This is a REINTERPRETATION of confirmed sealed clauses under corrected
terminology, not a new claim and not new evidence: no threshold, estimand or
artifact changes, and nothing here re-opens seeds 800-829. Registered as such so
that the upgrade is dated and traceable rather than appearing silently in prose.

## What is NOT licensed by it

Findability was measured only at `slots = 12`, `D in {3, 6}`, on this operator
family, with 128 support examples and a fixed 2,000-step budget. "Smoothly
searchable" is a hypothesis about the language, not a measured property, until
`C_find(D, K)` is swept - which is why review 81's search-scaling audit is
registered below as a real rung rather than an aside.

## Registered before E6 is drafted

- **E6 must not assume search savings.** The law
  `H s_desc + beta H s_search > D*(A)` is SUSPENDED as a single equation.
  `V_desc`, `V_find` and `V_exec` are measured independently; any combination
  requires a bits-per-second exchange rate frozen in advance. This is the V5.1
  lesson restated (measure what an intervention did to COST and to UTILITY
  separately) plus a new one: never let a free coefficient carry a verdict.
- **E6 becomes MACRO invention over the language**, not neural-primitive birth,
  with the exact crossover `H* = D(M) / s_desc` as its registered estimand.
- **Registered prediction, ours, before E6 exists.** Given E5, we predict
  `Delta D > 0` with `Delta C_find ~ 0` - the macro will pay in description and
  NOT in search, because search is already cheap. We further predict macros will
  not make search materially HARDER (no crossing of the description-optimal and
  search-optimal languages) at reachable `D`; we register that second half at
  low confidence and would treat its falsification as the more interesting
  outcome.
- **Registered prediction, ours, for the search-scaling audit.** `D_search` does
  NOT bind before `D_execute`. From the sealed drift `b = 0.581`, execution
  error grows as `e_D ~ e_4 exp(b(D-4))`, reaching the scratch band (~0.05-0.13)
  near `D ~ 8-9`; we predict route optimization still matches or beats the
  oracle at every depth where the executor remains eligible. If true, the
  binding horizon of this substrate is EXECUTION FIDELITY, not search - which
  reverses the assumption the project has carried since V1.

# CORRECTION to E5 (2026-08-27, found while building E5.1): the S arm was mislabeled

Found by reading E5's arm construction against E1's and E8's before reusing it.
E1 and E8 build the scratch arm with `scratch_model(config, "discrete", 7717)`,
a genuinely fresh model. **E5 built it with `copy.deepcopy(model)`** - the
TRAINED library, then unfroze it. That is not scratch; it is E1's FINE-TUNE
arm (`F`) wearing the label `S`. The error is in
`src/row/experiments/audit_e5_synthesizer.py` and affects only E5.

## Measured impact, rather than asserted

Three depth-6 world-0 programs, both constructions, same tasks and budget:

    program              E5 "S" (trained start)   true scratch
    (4,5,2,4,5,1)              0.10859               0.10047
    (1,0,3,1,4,0)              0.09791               0.10035
    (1,3,1,1,1,0)              0.18562               0.10188
    geomean                    0.1268                0.1009

True scratch is BETTER by ~0.23 log units, so the corrected `D = 6` eligibility
margins are approximately 1.79 / 1.93 / 1.81 rather than the reported
2.02 / 2.16 / 2.04 - still far above the registered `>= 0.75`, in 3/3 worlds.

## What changes, and what does not

**The E5 verdict is untouched.** `AMORTIZATION WITHOUT QUALITY` rests on the
oracle gap (quality) and on ENUM/OPT costs (cost); the `S` column enters only
the `D = 6` eligibility gate, which still passes 3/3 under the correction. No
recorded E5 decision flips, and the report is left in place rather than rebuilt,
with this entry as its correction of record.

**What must be re-read:** every E5 `S` number is a fine-tuning number, and the
E5 report's `S` column is NOT comparable to E1's or E8's `S` column. Anywhere
E5's scratch band was quoted (including the `e_D` forecast's "scratch band of
~0.05-0.13"), the correct band is the true-scratch one.

**E5.1 uses `scratch_model`,** matching E1 and E8, and its plan says so
explicitly in the arm table.

## The transferable rule

REUSING AN ARM IS REUSING A CONSTRUCTION, NOT A NAME. Three modules in this
branch have an arm called `S`; two build it fresh and one copied the trained
model, and the label made them look identical at every call site. Before reusing
a baseline across modules, diff how it is CONSTRUCTED, not what it is called -
the same discipline already required for scorer CLI arguments (H35) and for
protocol fingerprints.

Incidental observation worth keeping: fine-tuning a trained 12-slot library on a
single task's 128 support examples was WORSE than training from scratch in 1 of
3 probes (0.186 against 0.102), so a trained start is not automatically an
advantage at this scale.

# E5.1 complete (2026-08-27): neither horizon was located, and the real result is the cost scaling

Plan `E5_1_SEARCH_SCALING_PLAN.md` frozen at `8e66828`. Development worlds 0-2,
depths 3-10, budgets {250, 500, 1000, 2000}, 8 held-out programs per
(world, depth). Report `reports/e5_1_search_scaling.json`.

## What the registered rule returned, reported as required

    D_execute = None (eligibility held 3/3 at EVERY depth through 10)
    D_search  = 7
    outcome   = SEARCH BINDS FIRST

## Why that outcome does not identify a horizon, disclosed rather than overturned

`D_search` is a FIRST-CROSSING statistic and depth 7 is the ONLY failing depth:
depths 8, 9 and 10 all pass the anchor. The mean anchor gap by depth is

    d3 -0.055  d4 -0.079  d5 -0.267  d6 -0.058
    d7 +0.091  d8 +0.063  d9 +0.244  d10 -0.073

which has no monotone trend; depth 10 is among the best cells in the sweep. At
8 tasks per cell, cross-depth variation is dominated by task-draw noise. The
registered outcome stands as the rule's output and is NOT rewritten, but the
licensed claim is only this: neither horizon was located at or below depth 10.
Anyone quoting `SEARCH BINDS FIRST` from this report must quote this paragraph
with it.

A per-world degradation story was also considered and REJECTED on the data:
world 1 rose +0.13, +0.27, +0.43, +0.81 across depths 6-9 and then returned to
-0.04 at depth 10. Four points suggested a trend and the fifth refuted it.

## The robust finding

`C_find` scales with program LENGTH, not with program-space SIZE. Between depth
3 and depth 10 the discrete space grew by a factor of 3.58e7 (1,728 to
61,917,364,224) while route optimization's device-seconds grew by 3.30
(7.7s to 25.4s) at unchanged quality - almost exactly linear in depth, hence
LOGARITHMIC in the size of the space being searched.

Exhaustive search scales the other way and crosses over exactly where predicted:

    depth   ENUM executions   ENUM seconds   OPT2000 seconds   ENUM/OPT
      3           1,728           0.29             7.7          0.04
      4          20,736           4.03             9.7          0.42
      5         248,832          59.07            12.7          4.66

## Scorekeeping

- **`D_execute in {8, 9}`: WRONG.** Eligibility held at every depth; oracle
  error only reached 0.0281 at depth 10 against scratch ~0.15. Effective
  per-step growth over depths 3-10 is `b_eff ~ 0.248`, well below the sealed
  shallow `b = 0.581`, which is exactly what the sealed continuation ratio
  `q = 0.785 < 1` predicts. CONSTANT-`b` EXTRAPOLATION OVERESTIMATES DEPTH
  ERROR: the E5 Amendment 1 forecast worked at depth 6 because it was close to
  the fitted region, and degrades further out. The right forecasting object is
  the decelerating series, not the single slope.
- **`D_search` absent from the sweep: WRONG by the registered rule** (it
  returned 7), though the rule's output is not robust as described above.
- **`K*` flat in depth: PARTIALLY CONFIRMED.** `K*` was 1000, 1000, 1000, then
  2000 from depth 6 onward - one doubling, then flat through depth 10, against
  a space growing 3.58e7-fold.
- **ENUM the wrong tool by `D = 5`: CONFIRMED EXACTLY** (0.04x, 0.42x, 4.66x).
- **Review 81's "current evidence suggests execution binds first": NOT
  SUPPORTED, but not refuted either** - execution demonstrably did not bind
  through depth 10, while the search side failed to produce a locatable horizon.
- **Review 81's "smoothly searchable": SUPPORTED in the cost sense** (quality
  held at parity while the space grew 7.5 orders of magnitude) and UNTESTED in
  the sense of an eventual limit, which this sweep did not reach.

## Non-vacuity, all four checks

1. Depth-3 executor equivalence re-verified per world by `load_cell`.
2. OPT reduced support loss in EVERY scored cell (`cells_without_optimization`
   empty at all 24 world-depth cells).
3. Budget axis non-vacuous (`budget_axis_vacuous` false; `K*` moved).
4. Depth axis non-vacuous: oracle error rose monotonically 0.00472 -> 0.02812
   across depths 3-10.

## Consequences registered for E6

`V_find` is NOT negligible in the way review 81 assumed, but neither is it a
growing cost that a macro could relieve: at fixed program length, search is
cheap and stays cheap. So a macro's search value must come from SHORTENING
programs (fewer steps to optimize), not from taming a large space - which is a
sharper and more falsifiable mechanism than the original `beta H s_search` term.
Registered prediction for E6 updated accordingly: a macro of length `L`
replacing a recurring subprogram should reduce `C_find` by approximately the
fraction `(L-1)/D` of the per-task search time, and by nothing else.

# Review 82 (2026-08-27): E6 frozen as macro invention, and a threshold caught at design time

Filed `reviews/reviewer-feedback-82.txt`, indexed. Plan `E6_MACRO_PLAN.md`.
Both constitutional rules adopted into `AGENTS.md`; the arm-fingerprint rule is
implemented as `src/row/arm_provenance.py` with `tests/test_arm_provenance.py`,
whose first test is the E5 bug itself.

## A registered threshold checked against its own baseline BEFORE freezing

Review 82 proposes `H*_desc = D*(M) / s_desc` with `s_desc ~ (L-1) log2 K`. Under
the natural reading - the macro costs its own definition - that gives

    H* = L log2 K / ((L-1) log2 K) = L/(L-1) = 2.00, 1.50, 1.33 uses (L = 2, 3, 4)

A macro would pay for itself after ONE AND A HALF USES. Essentially every
recurring pattern clears that, the refusal controls in E6D could never fire, and
E6A would be vacuous by construction - the exact failure this project already
has a standing rule against (the S0 arm registered `p_reuse >= 0.5` against a
baseline of 0.25).

REGISTERED FIX, before any E6 data exists: adding a symbol raises the per-symbol
cost of EVERY program in the corpus, so the cost is the definition PLUS an
alphabet tax:

    H* = [ L log2 K + N D log2((K+1)/K) ] / [ (L-1) log2(K+1) ]

At `K = 12, D = 6, N = 64`: `H* =` 13.92 / 7.44 / 5.29 for `L =` 2 / 3 / 4. The
naive accounting is recorded as REJECTED IN ADVANCE rather than silently
replaced.

Registered secondary predictions of the same formula, each falsifiable:
`H*` grows with corpus size `N` (2.95, 4.45, 7.44, 13.44 at N = 16, 32, 64, 128),
grows with depth `D` (5.45, 7.44, 9.44, 11.44 at D = 4, 6, 8, 10), and falls with
`L`. The `N` dependence is counterintuitive and registered deliberately: a LARGER
corpus makes a macro HARDER to justify, since every program pays the tax while
only `H` collect the saving.

## Registered before any E6 code

**Ours: DESCRIPTION WITHOUT SEARCH is the modal outcome**, at roughly even odds
against LANGUAGE GROWTH DEMONSTRATED. The description half is arithmetic and
should work. We doubt the search half on E5.1's own numbers: `C_find` rose from
7.7 s at `D = 3` to 25.4 s at `D = 10`, about 2.5 s per unit depth, so an
`L = 3` macro on a `D = 6` program saves roughly 5 s - close to the cell-to-cell
noise E5.1 measured. We predict the effect is REAL, SMALL, and possibly not
resolvable at n = 8 tasks per cell, which is why E6B is registered with a
factor-of-2 agreement criterion and its sample size must be set from E5.1's
observed variance before running.

We also predict E6C PASSES (E2 and E8 both found this substrate more
context-robust than intuition predicted, and review 80 made that a standing prior
update), and that E6D's WRONG-GROUPING control is the likeliest failure, because
contiguous subsequences of a 6-symbol program overlap heavily and `A B` is a
strict prefix of `A B C`.

**Review 82's:** the `(L-1)/D` law is load-bearing and macro invention yields
shorter description plus proportionally cheaper synthesis.

## Scope, per the terminology contract

E6 covers DEFINITIONAL macros only - a symbol whose execution expands to its
constituents, creating no new neural object. Inventing one is LANGUAGE GROWTH,
not PRIMITIVE INVENTION. COMPILED macros (a distilled `P_M`) are deferred to E6.2
because a positive result there could not separate linguistic compression from
neural distillation.

One construct point registered explicitly because the gauge results make it
non-obvious: the macro is a symbol of the LEARNER's language, defined over the
learner's own INFERRED routes, never over teacher primitive indices. Whether a
planted teacher subsequence survives into the inferred corpus is a MEASURED
quantity and a non-vacuity gate, not an assumption.

# E6 step 0 (2026-08-27): the corpus gate PASSES, and a null of ours was contaminated

Plan `E6_MACRO_PLAN.md` frozen at `d58a918`, non-vacuity check 1. Development
worlds 0-2, `D = 6`, `L = 3`, `N = 64`, `H = 32` planted, routes inferred by the
sealed/E5.1 protocol (2,000 steps, support only). Report `reports/e6_corpus.json`.

## Result: planted recurrence survives inference in 3/3 worlds

    world  teacher motif  learner image   at planted sites   null p99   verdict
      0      (3,4,4)        (7,6,1)          7 / 32            7.0      marginal
      1      (3,2,3)       (11,7,11)        14 / 32           10.0      clean
      2      (3,3,2)        (11,0,8)        13 / 32            8.0      clean

Routes are NOT degenerate (4.58 / 3.78 / 4.50 distinct slots per 6-position
route), so this is not slot collapse.

**Reported honestly as 2 clean and 1 marginal.** World 0 clears the gate on the
CONSTANT gram `(4,4,4)` x8; its motif image `(7,6,1)` x7 does not exceed its own
null. Worlds 1 and 2 pass on non-constant motif grams that are also the top gram
overall. The registered rule (>= 2 of 3) is met without relying on world 0.

## CORRECTION, made before any E6 verdict: the null was contaminated

The first null resampled per-position slot marginals from the FULL corpus. But
those marginals are already shaped by the planted motif -- with 32 of 64 routes
carrying it, the enriched slots appear in every column, so the null could
reproduce the very gram it was meant to baseline. It scored world 1's
`(11,7,11)`, present at 14 of 32 planted sites and the top gram in the corpus, as
INDISTINGUISHABLE FROM CHANCE (16 against a p99 of 16.0).

This is the standing rule against fitting and scoring a structure measurement on
the same objects -- V5's in-sample subspace capture read 0.730 where
leave-one-out read 0.021 -- reproduced in a new place. Corrected to estimate the
null from the UNPLANTED routes only, resampled to the full corpus size. The bar
fell materially in every world (world 1: 16.0 -> 10.0; world 2: 10.0 -> 8.0) and
world 1 flipped to SURVIVES.

No frozen threshold changed. `E6_MACRO_PLAN.md` specifies "materially above the
rate of an equally-long random subsequence" and does not prescribe the null's
construction; the original construction did not estimate that quantity at all.
Routes were cached, so only the null was recomputed.

## Measured input that E6A must now use: the survival rate

Only 22% / 44% / 41% (mean ~36%) of planted recurrences produce the SAME learner
trigram. The gauge freedom is real and quantified: the learner is under no
obligation to write a recurring teacher computation as a recurring learner
subsequence, and roughly two thirds of the time it does not.

REGISTERED CONSEQUENCE for E6A, recorded before its sweep is run: the crossing
`H*` is a count of ACTUAL macro uses, so E6A's bracketing gate (non-vacuity 2)
must be evaluated in EFFECTIVE uses, `H_eff ~ 0.36 H_planted`, not in planted
ones. At `H* = 7.44` this requires `H_planted >= ~21` for the crossing to be
reachable at all; the registered sweep of `H` is therefore specified in effective
uses, measured per condition from the inferred corpus, and a condition whose
`H_eff` falls below the crossing is reported as below-threshold rather than as a
refusal. Reading the sweep in planted uses would have overstated every point by
about 2.8x and could have manufactured a spurious CREATE decision.

# E6A at the primary depth (2026-08-27): PAYS 3/3, with the interpretation still open

Plan `E6_MACRO_PLAN.md` frozen at `00726f0` (Amendment 1). Development worlds
0-2, `D = 6`, corpus 128 with a 50% plant, routes inferred by the sealed/E5.1
protocol. Report `reports/e6a_macro_economics.json`.

## Registered primary (Amendment 1): realized sufficiency `H_eff >= H*`

At the primary cell (`D = 6`, `L = 3`, `N = 64`): **PAYS in 3 of 3 worlds.**

    world  macro       H_eff   H*     ratio   degenerate?
      0    (11,6,4)      22    7.44    3.0x   clean
      1    (8,8,5)       54    7.44    7.3x   semi (repeated slot)
      2    (8,9,6)       26    7.44    3.5x   clean

The implementation check (observed crossing == `H*`) returned 3/3 at ratios
1.01-1.10, which per Amendment 1 evidences correct implementation and NOTHING
ELSE; it is an algebraic identity and is not cited as support.

## The empirical content Amendment 1 bought: macro length has an optimum

`H*` FALLS with `L` (11.28 at `L = 3`, 8.91 at `L = 4`), so the coding scheme
says longer macros are easier to justify. Realized uses move the other way and
move harder:

    L      w0 uses   w1 uses   w2 uses
    2         35        97        39
    3         23        56        26
    4          6        14         6

At `L = 4` the crossing is never reached in worlds 0 and 2 (`bracketed: false`).
Extending a macro by one symbol makes it cheaper per the formula and rarer in
fact, and RARITY WINS. This is the V5.1 rule -- measure what an intervention did
to COST and to UTILITY separately -- reappearing as a property of the language,
and it is invisible to the identity estimand the plan originally registered.

## The alphabet tax's distinctive prediction is CONFIRMED empirically

World 2 at `L = 4`: the SAME macro with the SAME 6 uses PAYS at `N = 64`
(`H* = 5.29`) and DOES NOT PAY at `N = 128` (`H* = 9.34`). A larger corpus makes
a macro harder to justify, because every program pays the per-symbol tax while
only `H` of them collect the saving. This counterintuitive `N`-dependence was
registered before any data existed and is what distinguishes the alphabet-tax
accounting from the naive `H* = L/(L-1)` rejected at design time.

## The caveat that governs the interpretation

**Several of the winning macros abbreviate SLOT REPETITION, not recurring
computation.** At `L = 2` the top gram is a constant in worlds 0 and 1
((11,11), (8,8)); at `L = 4` world 1's is (8,8,8,8); and world 1's `L = 3`
winner (8,8,5) is half repetition. Only worlds 0 and 2 have clean non-degenerate
`L = 3` macros. World 1 also had the lowest route diversity in step 0 (3.78
distinct slots per 6-position route), so its macros are plausibly an artifact of
what route inference likes to emit rather than structure in the world.

The BITS ARE REAL under the registered code either way. What is unresolved is
whether the compressed thing is a recurring computation or a habit of the
inference procedure, and E6A cannot separate them. This makes E6C
(substitutability in unseen contexts) and E6D's WRONG-GROUPING and SHAM controls
load-bearing rather than confirmatory: a macro that merely abbreviates repetition
should fail E6C and should not beat a sham alias by more than its symbol count
explains.

## Scorekeeping against our registered predictions

- **"PAYS at the primary cell": CORRECT**, 3/3.
- **"marginally, clearing by roughly 2-4x": PARTIALLY.** Worlds 0 and 2 cleared
  by 3.0x and 3.5x as predicted; world 1 cleared by 7.3x, inflated by its
  degenerate macro.
- **"FAILS at `N = 128` where `H* = 13.44`": WRONG for `L = 3`.** All three
  worlds pay there (23, 56, 26 uses). It was RIGHT in the place we did not
  name -- `L = 4`, where world 2 crosses from PAYS to no between `N = 64` and
  `N = 128`.
- **"the `L = 2` macro is frequently a CONSTANT gram": CORRECT**, in 2 of 3
  worlds, and reported as degenerate rather than as a macro.

# E6A depth sweep (2026-08-28): the macro pays everywhere, and MEANS something only while the language still writes programs

Plan `E6_MACRO_PLAN.md` frozen at `00726f0` (Amendment 1). Worlds 0-2, corpus 128
at a 50% plant, `D in {4, 6, 8, 10}`. Report `reports/e6a_macro_economics.json`.

## Registered primary, unchanged: PAYS 3/3 at (`D=6`, `L=3`, `N=64`)

`H_eff` 22 / 54 / 26 against `H* = 7.44`. The implementation check returned 3/3
at ratios 1.02-1.14 and remains an identity, not evidence, per Amendment 1.

## The depth sweep, with the site-restricted survival measure

Motif survival = planted routes whose PLANTED SITE holds the macro, over planted
routes. Chance = unplanted routes containing the macro anywhere.

    depth   survival (w0/w1/w2)     mean    chance matches   L=3 macro
      4     94% / 80% / 100%        91%     0 / 0 / 0        clean, 3/3
      6     34% / 83% /  41%        53%     1 / 2 / 0        clean, 3/3
      8      3% / 25% /  11%        13%    20 / 10 / 6       constant run, 3/3
     10     17% /  5% /   0%         7%    11 / 13 / 13      constant run, 3/3

**Every cell at every depth reports PAYS at `N = 128`, including the cells whose
macro is a run of one slot.** At `D >= 8` the most compressible pattern in the
learner's corpus is a per-library ATTRACTOR SLOT -- 2 in world 0, 11 in world 1,
7 in world 2 -- and the planted recurring computation has been swamped by it.
Route inference still fits the support set; the program it emits has stopped
being a description of the computation.

The economics are correct in every cell: the bits are genuinely saved under the
registered code. What varies is whether the abbreviated thing is structure. This
is the E6A result: A MACRO PAYS WHEREVER SOMETHING RECURS, AND WHETHER THAT
SOMETHING IS COMPUTATION IS A SEPARATE QUESTION THE CODE LENGTH CANNOT ANSWER.

## Two corrections to statements made while the sweep ran

1. **`H_eff / planted` is not a survival rate** and was quoted as one. It counts
   gram occurrences anywhere, so chance matches inflate it and misses at planted
   sites are hidden. At depth 4 chance matches are ZERO, so the shortcut happened
   to equal the correct measure (94% / 80% / 100%) -- right by luck. At depth 8
   the shortcut reads 56% / 73% / 44% where the site-restricted truth is
   3% / 25% / 11%. Fixed in `motif_survival`, which reports the chance rate as
   its own column so the two quantities cannot be conflated again.

2. **World 1's depth-6 macro `(8,8,5)` was wrongly called semi-degenerate.** Its
   survival is 83% with 2 chance matches: it is the genuine image of the planted
   motif, which merely contains a repeated slot. Degeneracy must be diagnosed by
   SURVIVAL AND CHANCE RATE, never by inspecting whether a gram contains a
   repeat. Under the corrected diagnosis, depth 4 and depth 6 are clean in 3/3
   worlds and only depths 8 and 10 are degenerate.

## Scorekeeping added to the primary-cell entry

- The `N`-dependence of the alphabet tax is confirmed twice more: world 2 at
  `D = 10, L = 2` and `L = 3` pays ONLY at `N = 128`, and at `L = 4` never.
- The macro-length optimum holds at every depth: `L = 4` fails to reach its
  crossing in world 0 at `D = 8` and world 2 at `D = 10`.

## Consequences registered for the remaining E6 rungs

E6C (substitutability in unseen contexts) and E6D (refusal controls) must be run
at `D = 4` or `D = 6`, where the macro is the motif's image, and MUST NOT be run
at `D >= 8`, where the candidate is an attractor run and every control would be
answering a question about inference drift rather than about language growth.
This is registered before those rungs are built so the depth choice cannot later
look like it was made to obtain a result.

We further register, as a NEW prediction from this sweep: at `D >= 8` the
WRONG-GROUPING control of E6D would be passed trivially, because any competing
grouping of an attractor run is also an attractor run. A control that cannot
discriminate at a given depth is UNSCOREABLE there, not passed.

# Review 83 (2026-08-28): E6C retired as an identity; E6B tightened and made load-bearing

Filed `reviews/reviewer-feedback-83.txt`, indexed. `E6_MACRO_PLAN.md` Amendment 2,
re-frozen at `7ff5edb`.

## The second identity retired from this plan

E6C asked whether a macro "remains functionally substitutable for its expansion in
unseen contexts". But this plan defines a definitional macro as a symbol whose
execution IS its expansion, so the comparison holds bitwise everywhere. It could
only ever have measured the expansion runtime. Retired from E6.1 and relocated to
E6.2, where a compiled `P_M` has independent semantics and the test can fail.

Two estimands in one plan have now been retired for the same reason (Amendment 1's
crossing test, Amendment 2's substitutability test). The shared rule is added to
`AGENTS.md`.

## E6B's registered design, after Amendment 2

- **Paired by task.** `p_M` is built from the same task as `p`; the estimand is
  the within-task difference. This removes the noise source that produced E5.1's
  spurious `D_search = 7`.
- **Predicted from the fitted law.** E5.1's own 192 cells give
  `C_hat(D) = 2.8287 D - 1.1719` (`r^2 = 0.873`), so
  `Delta C_find_pred = a(L-1) = 5.66 s` at `L = 3`, INDEPENDENT OF `D`. The
  `(L-1)/D` ratio form predicts 5.07-5.27 s and depends on depth; both are
  reported and the fitted law is registered.
- **Dummy-symbol control.** Adds an unused `(K+1)`-th symbol without shortening
  anything, decomposing `Delta C_macro = Delta C_length + Delta C_K`.

## Registered predictions

Ours: `Delta C_macro` within a factor of 2 of 5.66 s in >= 2 of 3 worlds at
`D = 6, L = 3`; `|Delta C_K| < 1 s`; and the saving INDEPENDENT of `D` within
noise. That last is the fitted law's distinctive claim against the ratio form, and
if the saving instead scales with `D` we report the ratio form as right and the
linear fit as locally wrong.

Power, computed before running from E5.1's within-depth spread: `sigma = 2.19 s`,
so `SE ~ 0.77 s` at `n = 8` paired tasks and the predicted effect is ~7.1 SE.
**This supersedes the concern registered with Amendment 1 that E6B might be
underpowered.** That concern estimated noise from cross-depth cell means rather
than within-depth per-cell spread and was simply WRONG -- recorded here rather
than quietly dropped.

Review 83's: `Delta C_K` will be small; E6B landing would establish that
abstraction shortens a program and causes synthesis cost to fall by the amount
predicted from the pre-existing search law.

## Revised rung order, registered

    E6A   DONE - PAYS 3/3
    E6B   next - does shortening causally reduce search cost?
    E6D   does the economics correctly REFUSE?
    E6E   can the learner discover which macro?
    E6.2  can the macro be COMPILED into independent semantics? (E6C's question,
          plus a fourth currency Delta e_execute)

# E6B (2026-08-28): PREDICTED SAVING CONFIRMED 3/3 -- abstraction causally reduces synthesis cost

Plan `E6_MACRO_PLAN.md` frozen at `7ff5edb` (Amendment 2). Development worlds
0-2, `D = 6`, `L = 3`, 8 paired tasks per world, 2,000-step route optimization.
Report `reports/e6b_search_savings.json`.

## Result

Registered prediction, from E5.1's own 192 cells and fixed before any E6B cell
ran: `C_hat(D) = 2.8287 D - 1.1719`, so `Delta C_pred = a(L-1) = 5.66 s`.

    world  macro        dC_macro   dC_width   dC_length   quality (log)
      0    (11,6,4)      +3.33      +1.35      +4.68        +0.088
      1    (8,8,5)       +6.07      +1.06      +7.13        -0.021
      2    (8,9,6)       +3.83      +1.29      +5.12        -0.107

    pooled  dC_macro  +4.41 s (world SE 0.84)   x0.78 of predicted
            dC_width  +1.23 s (world SE 0.09)   x0.22
            dC_length +5.64 s (world SE 0.75)   x1.00

**Verdict: PREDICTED SAVING CONFIRMED, 3/3 worlds within a factor of 2, and 3/3
passing the quality gate** (pooled quality gap -0.013 log; the macro arm is not
cheaper by being worse, and used the macro in 100% of tasks in all three worlds).

## What this establishes

Shortening a program by macro substitution causes synthesis cost to fall by the
amount FORECAST FROM A DIFFERENT EXPERIMENT'S FITTED LAW, with no free
coefficient and with the prediction registered before the intervention. E5.1
measured `C_find ~ D` across a depth SWEEP, where depth and task distribution
move together; E6B holds the task fixed and moves only the program's length. The
law survives the causal test.

This is the first rung of the E6 line whose positive result is not an identity.
Amendment 1 retired one estimand for being algebraic, Amendment 2 retired another
for being definitional; this one was predicted out of sample and could have
failed.

## The decomposition did the real work

`Delta C_macro` alone reads x0.78 -- an approximate confirmation that could
equally have been a law slightly wrong or two effects partly cancelling. Review
83's dummy-symbol control separates them: adding the 13th symbol WITHOUT
shortening anything costs `+1.23 s`, and once that width cost is removed the
length effect is `+5.64 s` against a predicted `5.66 s`.

**The 0.3% point agreement is not to be quoted as precision.** With three worlds
and a world-level SE of 0.75 s the honest statement is `ratio 1.00 +/- 0.13`. The
claim is that the length effect is CONSISTENT WITH the pre-existing law, not that
it reproduces it to three figures.

## Scorekeeping

- **"`Delta C_macro` within a factor of 2 in >= 2 of 3 worlds": CORRECT**, 3/3.
- **"`|Delta C_K| < 1 s`": WRONG.** Measured `+1.23 s`, and wrong with an
  unusually tight estimate -- the three worlds give 1.35, 1.06 and 1.29, a world
  SE of 0.09. Widening the route variable from 12 to 13 costs real time, about
  22% of the length saving it accompanies. Registered as a measured quantity for
  future rungs rather than an assumption.
- **"the saving is independent of `D`": NOT TESTED.** E6B ran at `D = 6` only.
  The distinctive claim of the fitted law against the `(L-1)/D` ratio form
  therefore remains open, and must not be reported as supported. At `D = 6` the
  two forms predict 5.66 s and 5.27 s and this rung cannot separate them.
- An informal pre-launch estimate from counting operator applications
  (`4 x (12+3) = 60` against `6 x 12 = 72`, implying ~2.8 s) was TOO PESSIMISTIC
  for `Delta C_macro` (4.41 s measured). Recorded because it was stated aloud
  before the run; the fitted law was the better instrument.

## Measurement bias found and removed before the run

The dry run showed the first timed adaptation in a process costs ~2.5x a later
one (1.10 s against 0.44 s). With a fixed arm order that warmup lands on `P`
every time, and since the estimand is `P - M`, it would have inflated the result
TOWARD the registered prediction. Fixed by an untimed warmup adaptation per world
and by ROTATING arm order across the paired tasks, with the position each arm
occupied recorded per cell. A bias that flatters the hypothesis is the one most
worth hunting for.

# E6D (2026-08-28): RETROSPECTIVE ECONOMICS INSUFFICIENT

Plan `E6_MACRO_PLAN.md` frozen at `1bfb93d` (Amendment 3). Development worlds
0-2, `D = 6`, `L = 3`, arithmetic over E6A's cached corpus (no new compute).
Report `reports/e6d_refusal.json`.

## Result

    control                     kind                    outcome
    1  below-crossing           implementation check    REFUSED 3/3
    4  sham alias               implementation check    REFUSED 3/3
    3  wrong grouping           EVIDENCE                PASS    3/3
    2  accidental pattern       EVIDENCE                FAIL    0/3

**Verdict: RETROSPECTIVE ECONOMICS INSUFFICIENT.** The scorer identifies the
right structure and cannot tell a continuing pattern from a historical
coincidence.

Per Amendment 3, controls 1 and 4 are arithmetic consequences of the decision
rule's sign and are reported as implementation checks; they pass, which means the
accounting is implemented correctly, and they are NOT counted toward the verdict.

## Control 3 PASSES 3/3, refuting our frozen prediction

The true macro beat every competitor in every world: nested prefix `(A B)`,
nested suffix `(B C)`, both permutations, the non-adjacent pair `(A C)`, and
three random trigrams. Net savings: +70.8 / +315.0 / +93.0 bits for the true
macro against all rivals below.

**Our frozen prediction that wrong-grouping was "the likeliest failure" is
WRONG.** The reasoning was that `A B` is a strict prefix of `A B C` and must
occur at least as often; that is true, and it loses anyway, because the extra
symbol saved per use outweighs the lower use count. This is E6A's macro-length
optimum doing real work: the registered code prefers the correct grouping without
being told the motif.

## Control 2 FAILS 0/3, exactly as Amendment 3 registered

    world  structured future   random future   fooled   correct on continuing
      0        -47.7 bits        +18.9 bits     yes            yes
      1        -40.3 bits       +129.9 bits     yes            yes
      2        -55.1 bits        +33.7 bits     yes            yes

The paired positive is what makes this a diagnosis rather than a null: on a
RANDOM split, where the pattern continues, the rule creates and is right 3/3. On
the STRUCTURED split, where the motif is present in the observed half and absent
from the future half, it creates and is wrong 3/3. The rule is not broadly
miscalibrated — it is specifically blind to NON-CONTINUATION.

**Registered consequence.** A two-part code over PAST programs is not sufficient
to decide macro creation. `H_eff` counts uses that have already happened, while
the decision needs uses that WILL happen, and nothing in the registered
accounting distinguishes them. E6E must therefore score candidates by a
PROSPECTIVE estimate — held-out or forward-looking recurrence — and an E6E that
maximized the retrospective objective would inherit this exact failure. This is
registered before E6E is designed.

## A defect in our own control, found and fixed before the verdict was recorded

The first run reported control 3 as FAIL in world 1, "beaten by permuted_bac".
World 1's macro is `(8,8,5)`; its b-a-c permutation is `(8,8,5)` — the macro
ITSELF. The competitor coincided with the true object and the comparison
`true > rival` was false by equality, failing the control against its own macro.

We had guarded the RANDOM competitor draws against exactly this and not the
structured permutations. Fixed by dropping any competitor equal to the true
macro and recording which were dropped. Control 3 then passes 3/3. The
uncorrected run would have reported a false negative in one world and, since the
rule is 2-of-3, would still have returned the same verdict — which is precisely
why it needed catching: a defect that does not change the headline is the kind
that survives.

## Scorekeeping

- **Amendment 3's "control 2 FAILS for the rule as registered": CORRECT**, 0/3,
  with the paired positive confirming the mechanism is non-continuation blindness
  rather than general miscalibration.
- **The frozen body's "wrong-grouping is the likeliest failure": WRONG**, 3/3
  pass.
- **Amendment 3's post-hoc expectation** (formed after a pre-check on nested
  competitors, and labelled as carrying less weight) is borne out and now extends
  to permuted, non-adjacent and random rivals.

# CORRECTION to E6D's interpretation (2026-08-28, same day): control 2 is adversarial

Found while designing E6E, by asking whether the criterion E6D demands could
exist. It cannot, in that construction.

## The measurement

The accidental pattern's uses per quarter of the corpus (observed | future):

    world  0-31  32-63  |  64-95  96-127   late/early within observed
      0      9     13   |    1      0            1.44
      1     25     29   |    1      1            1.16
      2     12     14   |    0      0            1.17

The motif is UNIFORM -- slightly increasing -- across the whole observed window
and then stops dead. `plant_corpus` sets `carry = index < planted`, so the split
is a step function by construction.

## What this changes

**E6D's verdict STANDS.** "The registered retrospective rule creates a macro that
does not continue, losing 40-55 bits" is true, measured, and paired against a
positive case where the rule is correct 3/3.

**Our recorded interpretation was too strong and is corrected here.** The E6D
entry says "E6E must score candidates by a PROSPECTIVE estimate -- held-out or
forward-looking recurrence". That implies a better past-only criterion exists.
It does not, in this construction: the observed corpus contains NO signal about
non-continuation, so every past-only statistic -- recurrence stability, trend,
recency weighting, sub-split cross-validation -- is equally blind. Asking a
learner to refuse here is asking it to know something absent from its data.

The licensed conclusion narrows to: **a two-part code over past programs cannot
decide creation TIMING when the generator's recurrence changes abruptly, and this
particular control cannot distinguish "the rule lacks a criterion" from "the task
is impossible".**

## Consequence for E6E, registered before it is built

E6E's control set must GRADE DETECTABILITY, so that the impossible case is
labelled rather than scored:

    A  continuing      recurrence stable into the future     must CREATE
    B  decaying        recurrence falls across the OBSERVED
                       window before the future begins        must REFUSE
    C  sharp step      uniform then absent (E6D's control)    UNSCOREABLE

Only B can discriminate between criteria, because only B places the evidence
inside the data the learner is allowed to see. A is the positive case; C is
retained as a LIMIT CASE and reported as unscoreable rather than as a failure.

This is the project's opportunity-gate discipline applied to a decision rule
rather than to a representation: before asking whether a learner can decide
something, verify the signal that would license the decision is present in its
input. We ran the check this time only because E6D's negative was about to become
a design requirement for the next rung.

# E6E (2026-08-28): NO IMPROVEMENT as registered -- and the criterion works, the SEARCH over it does not

Plan `E6_MACRO_PLAN.md` frozen at `b515c0b` (Amendment 4). Development worlds
0-2, `D = 6`, `L = 3`, corpus 128, observed/future split at 64. Report
`reports/e6e_discovery.json`.

## Registered verdict: NO IMPROVEMENT

    criterion      A create   B refuse   C (limit case)
    RETRO             3/3        0/3        creates 3/3
    PROSP_RATE        3/3        0/3        creates 3/3
    PROSP_TREND       -          0/3        -

The registered estimator (`PROSP_RATE`) behaves identically to `RETRO` on the
discriminating case, so the rule as frozen is NO IMPROVEMENT. Case C creates in
every world and is reported UNSCOREABLE, as Amendment 4 requires: no past-only
criterion can refuse a pattern that is uniform until it stops.

## Discovery, reported separately as registered

The open enumeration over 113-165 candidate grams recovered the motif's LEARNER
IMAGE (the gram written where the motif was planted, not the teacher's symbols):

    case A  3/3      case B  2/3      case C  3/3

Case B's world-0 miss is a generator failure, not a discovery failure: see below.

## The finding the registered verdict does not capture

`PROSP_TREND` failed 0/3 on case B, but NOT because trend extrapolation is wrong.
It failed because it was used as the OBJECTIVE OF AN ARGMAX over ~150 candidates,
which reliably selects a gram whose apparent rise is a fluke. In world 1 it
picked `(8,5,4)` while the correctly-discovered macro was `(0,8,5)`; in world 2
it picked `(7,7,7)` over `(6,10,7)`.

POST-HOC ANALYSIS, added after observing that pathology and labelled as such.
Nominate the candidate with `RETRO` (realized saving), then apply the trend
criterion as a GATE on that single nomination:

    case A (must CREATE)                  case B (must REFUSE)
    w0 (11,6,4)  proj 39.0  CREATE  ok    w0 (4,4,4)   proj 14.0  CREATE  no
    w1 (8,8,5)   proj 41.0  CREATE  ok    w1 (0,8,5)   proj  2.0  REFUSE  ok
    w2 (8,9,6)   proj  8.0  CREATE  ok    w2 (6,10,7)  proj  0.0  REFUSE  ok

    gate-mode: A create 3/3, B refuse 2/3

Under the registered 2-of-3 rule that would be PROSPECTIVE CRITERION
DEMONSTRATED. It is NOT claimed as such: the gate mode was not registered, and
this is reported as a post-hoc analysis that motivates a successor design, not as
a verdict. The registered verdict stands at NO IMPROVEMENT.

**The transferable claim: SEPARATE NOMINATION FROM GATING.** A noisy estimator
used to RANK a large candidate field becomes a selection device for its own
noise; the same estimator used to TEST one nominated candidate is sound. This is
the multiple-comparisons hazard, and it was flagged in advance -- before launch we
recorded that "maximizing a trend statistic over ~600 candidates will favour
grams whose increase is a fluke" -- so the failure is a confirmed prediction
rather than a surprise.

## A generator confound in case B, world 0

Case B was built to decay across the observed window. Realized within-observed
ratios were 1.00 (w0), 0.62 (w1), 0.43 (w2): the manipulation took in two worlds
and not in the third. World 0's case B therefore has NO decay signal, discovery
picked a constant run `(4,4,4)` over the motif image `(6,4,4)`, and no criterion
could have refused. It is the same failure as case C, arrived at by accident.

Cause: `p(i) = max(0, 1 - i/72)` sums to ~36 planted instances against 64 in
cases A and C, so case B varies DECAY and TOTAL RECURRENCE together. Combined
with ~30% gauge survival at depth 6 the motif image appears ~10 times, too few to
beat a constant run in an open enumeration. Same error family as V5.1's residual
rank: one knob moving two quantities.

Registered fix for any successor: front-load the plant (`p ~ 1` early, declining
to zero by ~task 70) so total planted instances match case A while the decline
stays inside the observed window, and REPORT the realized within-observed ratio
as an eligibility gate per world -- a cell whose ratio is ~1 is unscoreable for
case B, exactly as case C is.

## Scorekeeping

- **"DISCOVERY succeeds on A and B": PARTIALLY.** A 3/3, B 2/3, with the miss
  attributable to the generator confound above.
- **"`RETRO` creates on both A and B": CORRECT**, 3/3 each.
- **"`PROSP_RATE` creates on A and refuses on B, giving PROSPECTIVE CRITERION
  DEMONSTRATED": WRONG.** It created on B 3/3. Amendment 4 registered the reason
  in advance -- "if B fails for that reason we will report it as an ESTIMATOR
  limitation" -- and that caveat is what fired: a decaying pattern still has a
  positive late-window RATE, so scaling it forward predicts continuation.
- **"Both criteria create on C and it is reported unscoreable": CORRECT.**

# E6F (2026-08-29): GATED CRITERION DEMONSTRATED

Plan `E6_MACRO_PLAN.md` frozen at `ab81b01` (Amendment 5). Development worlds
0-2, `D = 6`, `L = 3`, corpus 128, observed/future split at 64. Report
`reports/e6f_gated.json`.

## Result, against the registered rule

    A gated-creates      2/3
    B gated-refuses      2/2 eligible   (w2 excluded: decay did not take)
    B ungated-creates    2/2 eligible   (the failure being improved on is real)

    -> GATED CRITERION DEMONSTRATED

All three clauses required by Amendment 5 are met. The third matters as much as
the first two: the ungated retrospective rule creates on every eligible case-B
world, so the gate is an IMPROVEMENT rather than a restatement.

    world  case  realized ratio  ungated   gated    correct
      0     A        0.50        CREATE    REFUSE   no   (see disclosure)
      0     B        0.50        CREATE    REFUSE   yes
      1     A        0.93        CREATE    CREATE   yes
      1     B        0.24        CREATE    REFUSE   yes
      2     A        3.00        CREATE    CREATE   yes
      2     B        1.00        CREATE    CREATE   INELIGIBLE

## What this establishes

A recurrence-trend projection, applied as a GATE on a candidate nominated by the
retrospective code, refuses a macro whose pattern is dying while accepting one
whose pattern continues. The same statistic used as the OBJECTIVE OF AN ARGMAX
over ~150 candidates failed 0/3 in E6E. The division of labour is the result:

**Rank with a statistic you can estimate well; test with the one you cannot.**

This is now registered rather than post-hoc. E6E observed it; E6F predicted it in
advance and measured it under a repaired generator with a pre-declared
eligibility rule.

## The registered eligibility gate worked on its first run

World 2's case B realized a decay ratio of 1.00 -- the manipulation did not take,
exactly the silent failure that made E6E's world 0 look like a refusal failure.
Amendment 5's rule excluded it automatically and reported it UNSCOREABLE. Without
that rule the verdict would have read "B refuses 2/3" and invited the reading
that the gate is unreliable, when the cell contained no decay to detect.

## DISCLOSURE: eligibility was registered for case B only, and case A needed it too

World 0's case A realized a within-observed ratio of 0.50 -- it LOOKS decaying,
because case A is a random permutation of E6A's corpus and this draw happened to
front-load the motif. The gate refused it and was scored WRONG.

This is a gap in the control design, not a gate failure, and the evidence is
direct: **world 0's case A and case B have IDENTICAL realized ratios (0.50), and
the gate made the SAME decision in both.** It responded to the evidence it was
shown rather than to the label on the cell, which is the behaviour wanted; the
cell was simply not a valid positive case.

Applying the same eligibility rule symmetrically (a positive case must not look
decaying) would make it `A gated-creates 2/2 eligible`. The verdict is UNCHANGED
either way, and is reported as registered -- 2/3 -- rather than restated under a
rule invented after seeing the data. Registered for any successor: **a control's
eligibility must be checked on EVERY arm whose realized profile can differ from
its intended one, not only on the arm where the manipulation is applied.**

## Scorekeeping

- **"GATED CRITERION DEMONSTRATED": CORRECT.**
- **"A create 3/3": 2/3** as scored; 2/2 among cells whose realized profile
  matched their intended one.
- **"B refuse 3/3 given the repaired generator": 2/2 eligible.** The repaired
  schedule delivered a usable decay in 2 of 3 worlds against E6E's 2 of 3, so it
  did not improve the take rate; what improved is that the failure is now
  LABELLED rather than counted.
- **"ungated creates on B": CORRECT**, 2/2 eligible.
- **The registered risk did NOT materialize.** Amendment 5 flagged that a richer
  plant might make the projection clear the crossing anyway; the pre-check
  predicted projections near zero and the run measured exactly 0.0 projected uses
  in both eligible case-B worlds.

## Nomination is not discovery, and is not claimed as such

The nominated grams in case B were `(6,3,2)`, `(11,11,11)` and `(11,0,0)` -- the
retrospective argmax did not recover the motif image in these corpora, where the
plant is thinner than E6A's. E6F's registered question is TIMING, not discovery;
E6E answered discovery separately (3/3 on case A, 2/3 on case B). The two are not
pooled, and E6F's verdict makes no claim about which object was found.

# E6.2 (2026-08-29): COMPILATION FAILS AT MATCHED BUDGET; COMPILATION DOES NOT PAY

Plan `E6_2_COMPILED_MACRO_PLAN.md` frozen at `ebec48e` (Amendments 1-4).
Development worlds 0-2, `D = 6`, `L = 3`. Report `reports/e6_2_compiled.json`.

## Verdicts

    semantic   COMPILATION FAILS AT MATCHED BUDGET
    economics  COMPILATION DOES NOT PAY (0/3 worlds, at every capacity)

The untrained control fails in 3/3 worlds at every capacity (0.55-0.60 against a
0.15 bar), so the non-vacuity requirement Amendment 3 introduced is satisfied and
the tolerance discriminates.

## The capacity ladder (worlds within tolerance, out of 3)

    capacity          C0    C1    C2    C3    C4
    x1 matched         1     1     1     2     2
    x2                 3     2     3     1     0
    x4                 3     3     3     2     2
    x8                 3     3     3     3     3

**At x8 every context class passes in every world**, including positions the
fragment never occupied and depths it never saw. Given enough capacity, a
compiled operator stands in for its expansion under strong distribution shift.
This is review 80's standing prior confirmed a third time: do not infer a binding
generalization barrier from unseen internal-state distributions.

**At matched budget it fails.** One operator the size of one library slot cannot
represent the composition of three. World 1 is the exception (C0 = 0.141 against
0.15), and its macro `(8,8,5)` contains a REPEATED operator, which plausibly
occupies a lower-dimensional function space than three distinct ones. Registered
as a hypothesis, not a finding: n = 3 with one structurally different macro.

## The dissociation, which is the point

    world  x1 crossing  x8 crossing  realized uses
      0        193         3432           22
      1        221         3432           54
      2        196         3432           26

**The capacity that makes compilation correct is the capacity that makes it
uneconomic.** A definitional macro pays after 7.44 uses; a compiled one needs
~200 at matched budget, where it does not work, and far more where it does.

## TWO MEASUREMENT CAVEATS, both found before recording

**1. `D*(P_M)` is self-referential and SATURATES.** `behavioural_rate` asks for
the bits needed to stay within 10% of THE MODEL'S OWN float error. As the fit
improves that reference tightens toward zero, so a better model appears to need
more precision: 5.22 -> 6.65 -> 10.00 -> 12.00 bits/scalar across the ladder, and
12.00 is the sweep's CEILING. The x8 crossing of 3,432 is therefore **not a
usable number** -- it is produced by a saturated rate, not a measured description
length. Only the x1 and x2 crossings (5.2-9.1 bits/scalar, clear of the ceiling)
are quotable. The DIRECTION of the dissociation is unaffected; its MAGNITUDE
across the ladder is not measured. A comparable absolute-tolerance rate is the
right successor instrument and is not claimed here.

**2. The contribution denominator is not comparable across context classes.**
Measured on world 0: the fragment's own effect is 0.0153 at C0/C1/C2 (depth 6),
0.0093 at C3 (mean depth 8.1) and 0.0078 at C4 (mean depth 8.9) -- downstream
residual operators attenuate it, so the normalizer changes by ~2x between the
shallowest and deepest classes. **Cross-class comparison at fixed capacity is
therefore confounded**, which is the likely source of the non-monotone row
`x1: C3 2/3, C4 2/3` against `x1: C0 1/3`. The WITHIN-class capacity ladder holds
the class fixed and is clean, and no headline verdict depends on the cross-class
gradient: the semantic verdict rests on C0 alone and the economics on the
crossing. The graded-shift narrative is reported with this caveat attached.

## Scorekeeping

- **"COMPILATION FAILS AT MATCHED BUDGET": CORRECT** as a verdict, but our
  registered "in 3/3 worlds" was WRONG -- it fails in 2/3, with world 1 passing
  marginally.
- **"Substitutability holds from x4 upward, including C1-C4": PARTIALLY.** True
  at x8 (3/3 every class); at x4 the shifted classes are 2/3, and the cross-class
  comparison is confounded as described.
- **"COMPILATION DOES NOT PAY at every rung": CORRECT**, 0/3 everywhere,
  including in the world with the most macro uses.
- **"The untrained control fails at every rung": CORRECT**, 3/3.

## What this licenses, and what it does not

Licensed: *a recurring fragment of the learned program language can be compiled
into a single reusable operator that stands in for its expansion in contexts it
was never fitted on -- but only at roughly four times a library slot's capacity,
and at that size the description cost exceeds what the abbreviation saves by more
than an order of magnitude.*

NOT licensed: "the learner invented a primitive". The fragment was supplied by
E6's economics, the compilation is a fitting step we performed, and at the one
budget where the substrate's own objects live, it does not work.

# Rotated-substrate G5R: matched-family learnability result (2026-08-31)

REGISTERED in `ROTATED_SUBSTRATE_SPEC.md` Amendment 4 after G5 exposed a
teacher/learner family mismatch. G5R gave every learner slot the rotated
teacher's operator form, with an independently learned exact orthogonal `Q` and
no hidden primitive identity. The original rule was retained: in at least 2/3
development worlds, the trained library must beat a matched from-scratch learner
on held-out programs by `>= 0.75` log units of query NMSE; final lifetime NMSE
within 2x the ordinary substrate was reported separately. G5's mismatched final
errors, 1.13/1.11/1.16, were registered as a floor.

RESULT: **G5R FAILS 0/3.** Held-out margins are `+0.20`, `+0.12`, and `+0.29`,
all far below `0.75`. Final lifetime NMSE is `1.763`, `1.613`, and `1.696`, or
`105x`, `139x`, and `130x` the ordinary substrate; the matched learner also
beats G5's mismatched floor in 0/3 worlds. Comparability therefore fails 0/3.

Scorekeeping:

- "A matched rotated learner clears the ordinary export learnability bar":
  **WRONG, 0/3.**
- "Matching the family at least improves on G5's contracting mismatch":
  **WRONG, 0/3.**
- "If a matched learner also cannot fit, the empirical control-flow-versus-
  learnability trade-off survives": **SUPPORTED under the registered
  parameterization, optimizer, and budget.** It is not a global impossibility
  claim about orthogonal operators.
- "The control-flow rungs open after G5R": **WRONG.** They remain closed.

The negative is not explained by collapsed routing: all 12 slots are used and
the learned maps remain orthogonal after reload. It is an acquisition failure in
a representationally matched class. Report `reports/rotated_g5r.json`, committed
instrument `f3db91a`.

# Rotated-substrate G5R: frozen failure-localization result (2026-09-01)

REGISTERED in `G5R_DIAGNOSIS_PLAN.md` before the diagnostic scorer or endpoints
existed. The decision ladder tested exact representability, three isolated
single-operator optimization arms, and conditionally a joint shared library with
true routes fixed. It used development worlds 0-2 only and cannot revise G5R's
failed 0/3 online verdict.

RESULT:

- Constructive matched-family representation: **PASS, 18/18 primitives.**
- Isolated H-Adam: **PASS, 18/18 primitives and 3/3 worlds.**
- Original isolated H-LBFGS: **INVALID PROTOCOL ARM.** Its 18/18 numerical pass
  used an unregistered L2 penalty and is preserved but not cited as evidence; a
  frozen unregularized correction is pending.
- Isolated projected-Q Adam: **PASS, 18/18 primitives and 3/3 worlds.**
- Oracle-route joint library: **PASS by the registered 2/3-world rule.** Final
  median task query NMSE was `0.72207`, `0.00625`, and `0.00538`; world 0 failed
  and worlds 1-2 passed.

Frozen classification:
**`ROUTE_INFERENCE_OR_ONLINE_INTERFERENCE_FAILURE`**. This rules out the tested
forms of exact representability and isolated operator findability as the primary
explanation. It does not distinguish route inference from online interference,
prove either one necessary, justify post-hoc retuning, or establish robustness
beyond the 2/3 development gate. Report
`reports/rotated_g5r_diagnosis.json`, instrument `3b3820a`; H-LBFGS correction
plan `G5R_DIAGNOSIS_CORRECTION.md` frozen at `c4e557d`.

# Rotated-substrate G5R: H-LBFGS correction result (2026-09-01)

REGISTERED after the original H-LBFGS penalty discrepancy was found and before
any corrected endpoint existed. The correction reran only the 18 affected cells
with the originally specified unregularized data-MSE closure.

RESULT: **`H_LBFGS_CORRECTED_PASS`**, 18/18 primitives and 3/3 worlds. Mean,
median, and range of final query NMSE are `8.99e-5`, `7.93e-5`, and
`2.33e-5`-`1.66e-4`. The original penalized endpoints remain invalid protocol
evidence; they are not retroactively relabelled.

Scorekeeping: the corrected result restores H-LBFGS as supporting evidence for
isolated operator findability. It does not alter the already licensed primary
classification, which depends on H-Adam and Stage C rather than H-LBFGS. Report
`reports/rotated_g5r_diagnosis_lbfgs_correction.json`, correction instrument
`e31ba05`.

# Review 84 and RF branch registration (2026-09-02): semantic recurrence may outlive literal syntax

Filed `reviews/reviewer-feedback-84.txt` verbatim and indexed it. Draft research
program: `RF_ROLE_FILLER_PLAN.md`. No RF factorization, code, or result exists at
the time of this entry; development worlds 0–2 only, and no sealed seed band is
allocated.

E6's published mean planted-motif survival is 91.15%, 52.60%, 13.02%, and
7.29% at depths 4, 6, 8, and 10. That is a literal-syntax result. Review 84
registers the stronger explanation that computational identity may be
distributed across a reusable FILLER and its structural ROLE, so a label-free
post-hoc factorization could recover stable semantic identity even where raw
trigrams collapse.

The ordered claim ladder is registered before RF code or outputs:

    RF0  post-hoc diagnosis on existing E2/E6 artifacts
    RF1  execution of a held-out filler-role binding
    RF2  matched-budget flat-versus-factorized causal learner
    RF3  higher-order structural schemas (CHAIN/COMPOSE, then gated IF/REPEAT)
    RF4  discovery of roles after supplied roles have passed

The load-bearing RF0 score is collapse-safe:

    S_adj    = P(code agrees | same teacher operation, different contexts)
             - P(code agrees | different teacher operations, matched contexts)
    Delta_RF = S_adj(filler) - S_adj(raw)

Teacher identities and planted-site flags are scoring-only fields. They cannot
enter fitting, factor-count selection, stopping, or arm choice. Functions are
compared on common on-trajectory states; direct parameter matching is rejected
because E9 showed that functionally corresponding operators need not share a
coordinate system. A one-filler collapse cannot pass because it also raises the
different-operation agreement term.

RF0's registered materiality gate is `Delta_RF >= 0.20` at both depths 8 and 10
in at least 2 of 3 worlds, with synthetic positive/negative controls,
same-author unplanted nulls, held-out reconstruction, non-collapse, and
three-initialization agreement all required. `Delta_RF < 0.10` at both deep
depths in at least 2 of 3 worlds yields `RF0 DOES NOT EXPLAIN E6`; intermediate
outcomes are unresolved. RF1 is required before a descriptive decomposition can
be called recombinable, and RF2 is required before factorization can be called a
cause.

**Review 84's prediction:** filler recurrence degrades much less with depth than
literal syntax, and an explicitly factorized learner has
`D_semantic(role/filler) > D_semantic(flat)`.

**Project prediction:** RF0 is uncertain and we lean against its strong depth-10
gate. We predict a positive `Delta_RF` at depth 8 but not `>=0.20` at both depths
8 and 10 in 2 of 3 worlds. The reason is diagnostic: current slots already have
context-invariant functions and the deepest E6 routes are dominated by
attractors, so role structure may not contain the missing local information.

RF3 is constrained by two completed negatives. `CHAIN_3(A,B,C)` stores structure
and keeps `A,B,C` as fillers rather than retrying E6.2's failed same-sized neural
compilation. `IF` and `REPEAT` remain closed until a substrate passes the
operator-strength and learning gates; the canonical residual operators made
choice and count unnecessary, and the rotated learner remains under
interference diagnosis. A schema's definitional execution is an implementation
check, never evidence of learned systematicity.

Finally, description bits and `C_find` remain separate currencies. RF4 reports a
Pareto frontier unless an exchange rate is frozen in advance; it does not add
bits to seconds and let an implicit coefficient carry the verdict.

# Post-E6 integrated program ordering (2026-09-02): semantics and learnability are separate tracks

Created `POST_E6_RESEARCH_PROGRAM.md`, a draft program-level decision tree. It
does not freeze an executable experiment or supersede `G5R_INTERFERENCE_PLAN.md`
or `RF_ROLE_FILLER_PLAN.md`.

The program orders the work as follows:

    Phase 0  complete and validate G5R Stage D
    Track A  RF0 diagnosis -> RF1 unseen binding -> RF2 causal learner
    Track B  SO0 acquisition census -> classification-specific SO1 -> online SO2
    Merge    typed CHAIN/COMPOSE; IF/REPEAT only after a strong online gate

This ordering registers that two independent unknowns must not be repaired by
one compound architecture: whether deep semantic identity is recoverable, and
whether operators strong enough for control flow can be acquired within a
declared resource envelope. Track A may proceed on the ordinary substrate even
if Track B closes. Control flow cannot proceed from an offline or oracle-only
strong-operator result.

**Contamination disclosure:** this program was written after all three `C_lo`
cells already existed in the incomplete
`reports/rotated_g5r_interference.json` and had been inspected. Their terminal
medians, approximately 0.900/0.790/0.897, are observed design inputs, not a new
prediction or accepted result. The frozen Stage-D decision ladder and thresholds
remain unchanged; the report must complete and validate before classification.
No blind prediction is made here about the strong-operator budget crossing.

The future Track-B protocol is conditional on the frozen Stage-D result:
budget-limited -> bracket updates, batch task diversity, and total
example-gradients with isolating pairs; interference -> hold budget/routes fixed
and manipulate schedule; routing -> hold budget/schedule fixed and manipulate
route learning; both/interaction -> minimal factorial intervention. Existence
with oracle routes precedes learned-route discovery, and a final non-oracle
online SO2 gate precedes any branch/loop learner.

The plan also registers a horizon vector—`D_execute`, `D_semantic`, `D_search`,
`D_form`, `D_meta`, and `H_amortize`—instead of one generic compositionality boundary.
Each requires persistent failure or a monotone fit; a single crossing is not a
horizon. Typed combinator equivalence remains an implementation check, and bits,
errors, operations, and seconds remain separate currencies unless an exchange
rate is frozen in advance.

# Self-hosted synthesis extension (2026-09-02): programs may improve how programs are found

Updated `POST_E6_RESEARCH_PROGRAM.md` before any typed-IR or self-hosting code
exists. The long-run hypothesis is now explicit:

> Object programs solve tasks; typed meta-programs manipulate, execute, score,
> and revise object programs; recurring successful search fragments may become
> new meta-level primitives that reduce future synthesis cost.

The recursion is grounded, not infinite. Existing fixed optimization,
enumeration, or seeded mutation produces the first programs and traces and
remains a fallback. Learned synthesis is an amortized accelerator of that
general search, not a prerequisite for its own birth. The same LANGUAGE and
interpreter are reused across levels, but types remain distinct: object fillers
transform values, while meta-fillers transform program descriptions and search
state.

Registered claim ladder:

    SH0  encode/reproduce known fixed search in the typed IR       implementation
    SH1  compose meta-level search operations in held-out forms    systematicity
    SH2  learn which synthesis program to use on held-out tasks    amortization
    SH3  promote recurring search fragments prospectively          language growth
    SH4  use frozen q_g to propose and select q_{g+1}               self-hosting

SH0 equivalence is true by construction and cannot evidence learned synthesis.
Exact trace identity is not the SH1/SH2 target because multiple programs and
search paths can be functionally equivalent. The primary comparison is
object-program quality at matched TOTAL search cost, including proposal,
execution, scoring, rejection, memory, and storage. Query labels remain scoring
only.

Anti-homunculus rule: atomic meta-operations are bounded, inspectable edits,
support scoring, comparison, selection, branching, repetition, backtracking,
and queue/memory operations. An opaque `PROPOSE(support) -> complete_program`
network may be a charged baseline but cannot carry the explanatory claim. Live
weights are never self-modified; each proposed meta-program is a separate typed,
validated, immutable artifact with parent/child fingerprints.

**PI hypothesis:** reusable computation can recursively reduce the cost of
finding reusable computation—“program synthesis all the way down,” grounded by
general search and a typed interpreter.

**Project expectations before SH code:** SH0 should pass but is only an
implementation check. Direct exact-trace recognition is unlikely to beat OPT,
following E5; functional-quality or posterior targets are more plausible for
SH2. If search strategies recur across task families, prospective meta-fragment
promotion should reduce future `C_find`, extending E6B's length law to the
meta-level, but the recurrence and amortization horizon are unknown.

The phrase RECURSIVE SELF-IMPROVEMENT is reserved for at least two successive
immutable generations, each prospectively improving matched total synthesis
cost at fixed object-program quality on held-out future task families, with
cumulative savings repaying all cumulative creation costs. One successful edit,
training-set improvement, or uncharged speedup does not qualify.

# RF0a semantic-recoverability census and RF0 factorization (2026-09-02)

Before RF0a code or output existed, froze the oracle information census in
`RF0A_SEMANTIC_RECOVERABILITY_PLAN.md` and the downstream label-free
factorization in `RF0_ROLE_FILLER_PROTOCOL.md`. RF0a fits only at depths 4–6
and scores depths 8 and 10. Its ordered arms distinguish raw-symbol,
role-conditioned, function-geometric, local-dynamic, and trajectory-distributed
recoverability. Its teacher labels are probe targets only, so any positive is
an information/opportunity result rather than an unsupervised discovery claim.

**Reviewer hypothesis:** `ZR` will recover role-conditioned local semantics:
at least 0.60 balanced teacher-primitive accuracy and at least a 0.20 gain over
raw symbol at both deep depths in at least two worlds.

**Project prediction:** role will help at depth 8 but will not clear both of
those margins at depths 8 and 10 in the same at least two worlds. The modal
classification is DYNAMIC LOCAL SEMANTICS or TEACHER-LOCAL IDENTITY NOT
RECOVERABLE. A TRACE-only pass would be the most informative contrary result.

RF0 is frozen before the oracle census can influence it. It uses only a common-
state slot-function fingerprint and the declared structural role, selects hard
FLAT/ADDITIVE/TPR factors by depth-6 learner-side BIC, and opens teacher labels
only for a collapse-safe cross-role recurrence score. It runs only if RF0a
returns ROLE-CONDITIONED LOCAL SEMANTICS. The project prediction is that, if
run, RF0 will not improve adjusted semantic recurrence by 0.20 at both deep
depths in at least two worlds.

# RF0a outcome (2026-09-02): raw local semantics survive

RF0a was launched from committed code `f4a26ee` after both protocols were
frozen. Its registered classification is **RAW LOCAL SEMANTICS SURVIVE**, in all
3/3 development worlds at both held-out depths. Balanced teacher-primitive
accuracy from the raw learner symbol was:

    world       depth 8       depth 10
      0          0.6968         0.6258
      1          0.8166         0.6897
      2          0.7801         0.6682
    mean         0.7645         0.6612

The reviewer prediction was not supported. `ZR - Z` was 0.0000/0.0000,
0.0000/0.0009, and -0.0012/0.0000 across worlds at depths 8/10—nowhere near the
registered 0.20 role materiality margin. Function geometry, native local
dynamics, and the full trajectory also added essentially nothing over raw slot
identity in the declared linear-probe arms.

This revises the interpretation of E6, not its measurements. Exact trigram
survival still falls from 91.15% to 7.29%, but local teacher identity remains
recoverable from a shallow-trained many-to-one decoding of individual learner
symbols. Syntactic recurrence disappeared much faster than position-wise
semantic recoverability. The exact unsupervised RF0 protocol is **NOT RUN**
because its frozen gate required ROLE-CONDITIONED LOCAL SEMANTICS. The result is
an oracle development census and does not establish a non-oracle canonicalizer,
causal architectural benefit, or unique semantic ontology.

# RF0b semantic-motif ceiling (2026-09-02)

After RF0a was complete and validated, froze
`RF0B_SEMANTIC_MOTIF_PLAN.md`. This oracle follow-up asks whether the shallow
raw-slot decoder restores the entire planted teacher trigram at depths 8 and
10, rather than merely decoding positions independently. It cannot confirm
RF0a and does not test label-free discovery.

The observed RF0a means give independence heuristics of approximately 0.447 at
depth 8 and 0.289 at depth 10. The prospective prediction is therefore
**SEMANTIC MOTIF HORIZON BETWEEN 8 AND 10**: joint canonical recovery will clear
`C_exact >= 0.30` and improve on E6 literal survival by at least 0.20 in at
least two worlds at depth 8, but depth 10 will fail one of those gates in at
least two worlds. The protocol freezes role-only and 200-draw permuted-decoder
controls before any joint score exists.

# RF0b outcome (2026-09-02): heterogeneous rebound, registered unresolved

RF0b launched from committed audit code `86ab475` and returned **RF0B
UNRESOLVED**, rejecting the predicted clean depth-8 horizon. Exact semantic
motif recovery `C_exact` versus literal E6 survival was:

    world       depth 8 canonical/literal      depth 10 canonical/literal
      0                 0.297 / 0.031                   0.094 / 0.172
      1                 0.547 / 0.250                   0.328 / 0.047
      2                 0.422 / 0.109                   0.156 / 0.000
    mean                0.422 / 0.130                   0.193 / 0.073

The numeric rebound is real but did not replicate under the frozen complete
gate. At depth 8, world 0 missed the 0.30 absolute bar by one recovered task and
failed its permutation null; world 1 cleared both primary numeric margins but
its 0.547 recovery did not strictly exceed the conservative null p99 of 0.563;
only world 2 passed. At depth 10, only world 1 cleared the absolute, gain, role,
and null gates. Thus neither a two-world depth-8 horizon nor a two-world
both-depth ceiling is licensed.

The negative extreme was also not supported: mean recovery improved
substantially at depth 8, and multiple cells exceeded the registered failure
region. Preserve the result as heterogeneous opportunity evidence only. It does
not authorize the planned label-free canonicalizer, semantic macro economics,
or a claim that local decodability generally restores reusable motifs.

# G5R Stage D: separating route inference from online interference (2026-09-02)

Backfilling this entry: `G5R_INTERFERENCE_PLAN.md` was frozen before any Stage D
code or endpoint existed (hash recorded in `tools/check_prereg.py` at commit
`16bd2e1`), as the registered successor to `G5R_DIAGNOSIS_PLAN.md`'s
`ROUTE_INFERENCE_OR_ONLINE_INTERFERENCE_FAILURE` classification, but its
predictions and decision ladder were never mirrored here at freeze time. They
are recorded now, unmodified, before any cell of
`reports/rotated_g5r_interference.json` is scored against them.

The plan runs a 2x2 (oracle/learned routes x offline-IID/online-lifetime
schedule) plus a budget axis on the rotated `sigma=0` worlds 0-2, holding the
`RotatedDiscreteLibraryLearner` architecture fixed throughout. Six cells:
`C_lo`, `C_hi` (reused Stage C), `L_lo`, `L_hi`, `O_or`, `O_lr` (reused G5R). The
registered decision ladder:

1. If `C_lo` FAILS (median query NMSE > 0.05 in fewer than 2/3 worlds with true
   routes and no sequential structure at the lifetime's own budget):
   classification `BUDGET_LIMITED` — the prior stage's route/interference
   dichotomy was not the binding constraint at that budget.
2. Else, conditional on `O_or` and `L_lo`:
   - `O_or` fails, `L_lo` passes -> `ONLINE_INTERFERENCE`.
   - `O_or` passes, `L_lo` fails -> `ROUTE_INFERENCE`.
   - both fail -> `BOTH_INDEPENDENTLY_SUFFICIENT`.
   - both pass -> `INTERACTION_ONLY`.

`L_hi` is secondary in every branch.

**Registered predictions:** `C_lo` is genuinely uncertain, near even, because
Stage C was still at median 0.87-0.92 after 1,024 of its 4,096 updates
(65,536 example-gradients) while the lifetime budget is 8,192 updates but only
~16,000 example-gradients — if step count dominates it passes, if example count
dominates it fails. Conditional on `C_lo` passing, the modal prediction is
`O_or` fails (0.6) and `L_lo` fails (0.65), giving `BOTH_INDEPENDENTLY_SUFFICIENT`
as modal outcome, `ONLINE_INTERFERENCE` second. `L_hi` is predicted to fail more
often than not (0.6): the G5R learner used all 12 slots with confident routes
(mean max coefficient 0.79-0.80) yet recovered zero explained routes on world 0,
reading as confident wrong routing rather than diffuse routing. World 0 is
predicted to remain the worst world in every cell.

Amendment 1 (before any Stage D code) corrected the anchor-check quantity: the
existing G5R artifacts' per-task `final_nmse` is an end-of-task, not
terminal-model, quantity for 63 of 64 tasks, so the anchor now reproduces only
the last task's value, and both the end-of-task and terminal-model medians are
reported for the two online cells, their difference read descriptively as an
interference measurement. Amendment 2 (found by a unit test before any cell
ran) corrected the oracle pin logits from +/-50 to +/-100 so the one-hot claim
holds exactly in float32 at every registered temperature.

As of this entry, `reports/rotated_g5r_interference.json` contains all cells
(git commit `0ff055a`) but is uncommitted and has not yet been scored against
this ladder and its non-vacuity/equivalence checks (anchor, pinning, learning,
reload, `check_prereg.py`, `check_invalid.py`). No classification is recorded
here. `POST_E6_RESEARCH_PROGRAM.md`'s contamination disclosure already notes
that its three `C_lo` terminal medians (~0.900/0.790/0.897) were inspected
before that program was written and are an observed design input, not a blind
prediction; that disclosure stands and this entry does not revise it.

# G5R Stage D verdict: `BUDGET_LIMITED` (2026-09-05)

Scored against the ladder recorded in the 2026-09-02 entry above, from
`reports/rotated_g5r_interference.json` produced by the committed audit code at
`af5fa18` (protocol `G5R-StageD-interference-v1`), and accepted only after:
`complete=true`; three worlds in every new cell; the anchor (all three worlds
at 0.0 error against a 1e-6 tolerance), pinning, learning, and reload checks;
all-finite metrics; report freshness against the O_or artifacts; 228 unit
tests; `check_prereg.py` (41 frozen files); `check_invalid.py`;
`git diff --check`; and an independent scratch checker that recomputed
`cell_passes` and the classification from the ladder rather than reading the
stored values.

Terminal-model median query NMSE per world (threshold 0.05, pass rule >= 2/3):

    cell   routes   schedule   budget       w0       w1       w2     result
    C_hi   oracle   offline    4096 x 64    0.7221   0.0063   0.0054   2/3 PASS (Stage C, reused)
    C_lo   oracle   offline    8192 x 2     0.9001   0.7901   0.8968   0/3 FAIL
    L_lo   learned  offline    8192 x 2     1.3476   1.3826   1.3859   0/3 FAIL
    L_hi   learned  offline    4096 x 64    1.1307   1.1393   1.1756   0/3 FAIL
    O_or   oracle   online     8192 x <=2   1.1024   1.1201   1.1264   0/3 FAIL
    O_lr   learned  online     8192 x <=2   1.9289   1.8940   1.9580   0/3 FAIL (G5R, rescored)

**Classification: `BUDGET_LIMITED`** (ladder step 1: `C_lo` fails). With true
routes pinned, no sequential structure, no replay, and IID presentation at the
lifetime's own budget (~16,000 example-gradients), the rotated 12-slot learner
sits an order of magnitude above threshold. The previous stage's
`ROUTE_INFERENCE_OR_ONLINE_INTERFERENCE` dichotomy was not the binding
constraint at that budget. The registered `C_lo` prediction was near even; the
example-count reading, not the step-count reading, was right. The conditional
branch of the ladder (`O_or` x `L_lo`) is therefore not consulted; both cells
fail 0/3 and are reported descriptively.

**Bracket.** Oracle routes pass at 262,144 example-gradients (`C_hi`) and fail
at ~16,000 (`C_lo`) on the same architecture, optimizer, and worlds. The
sufficient oracle-route budget lies inside that 16x window; Stage D does not
locate it, and no cell may be added post hoc to do so. `C_lo` was still
improving at its last checkpoint (0.966/0.950/0.963 at 4,096 updates ->
0.900/0.790/0.897 at 8,192), so the failure is unconverged acquisition, not a
plateau.

**`L_hi` (secondary): learned routing fails offline even at Stage C budget**,
0/3. The registered prediction (fails, 0.6) held. The cell that carries the
contrast is world 1 (and 2), where oracle routes reach 0.0063 (0.0054) at the
identical budget and learned routes reach 1.139 (1.176): learned routing is the
obstacle even when gradient is not. World 0 is uninformative for this contrast
because `C_hi` also fails there. Descriptively, every `L_hi` trajectory is
NON-MONOTONE: 1.68-1.72 at update 256, back to 2.04-2.22 at 1,024, then
1.13-1.18 at 4,096 -- consistent with soft mixtures fitting early and the
temperature anneal then committing to wrong hard routes. This is an observation,
not a registered estimand.

**`O_or` interference measurement (descriptive, no threshold).** End-of-task
medians 0.598 / 0.601 / 0.598 against terminal medians 1.102 / 1.120 / 1.126:
terminal-minus-end-of-task **+0.504 / +0.519 / +0.529**. With routes pinned, a
task's query error roughly doubles after its own training ends. Two further
descriptive contrasts: oracle routes help online (O_or end-of-task 0.60 versus
O_lr end-of-task 1.76 / 1.61 / 1.70), and sequential presentation costs beyond
offline IID at the same budget and routes (O_or terminal 1.10-1.13 versus C_lo
0.79-0.90). Neither carries a threshold and neither can revise G5R.

**World 0 prediction: FAILED.** World 0 was the worst world in `C_hi` and
`C_lo` only. It was the BEST world in `L_lo` (1.348 vs 1.383/1.386), `L_hi`
(1.131 vs 1.139/1.176), and `O_or` (1.102 vs 1.120/1.126). The registered claim
"world 0 remains the worst world in every cell" is refuted in 3 of the 5 cells
observed after registration; world 0's difficulty is specific to oracle-route
offline acquisition, not general.

**Correction to the 2026-09-02 entry.** That entry stated the report "contains
all cells" at commit `0ff055a`. It did not: the file left by the earlier
session held `C_lo` and `L_lo` on all three worlds, `L_hi` on world 0 only, and
no `O_or` cell; that session had died mid-`L_hi`. Because the audit refuses a
cross-commit resume, the whole grid was rerun from clean code at `af5fa18`;
every previously completed cell reproduced to four decimals (C_lo 0.9001 /
0.7901 / 0.8968, L_lo 1.3476 / 1.3826 / 1.3859, L_hi w0 1.1307), so the earlier
partial was correct but incomplete. The contamination disclosure in
`POST_E6_RESEARCH_PROGRAM.md` stands unchanged.

**Track B consequence** (`POST_E6_RESEARCH_PROGRAM.md` B0/B1): SO0 census over
Stages B-D, then the `BUDGET_LIMITED` branch of SO1 -- oracle-route offline
cells bracketing a persistent acquisition crossing while separately varying
update count, batch diversity, and total example-gradients with matched pairs
isolating at least two axes; learned routes only after an oracle cell passes.
`L_hi` 0/3 is now a registered prior that the learned-route step is where SO1
will bind. Nothing in Stage D licenses control-flow work.

# SO0 acquisition census: expectations resolved (2026-09-07)

`SO0_CENSUS_PLAN.md` was frozen at `1c04ebf` (protected `86adfd8`) before any
census code existed. `reports/so0_census.json` was produced by
`audit_so0_census.py` at commit `5c56350`, from unmodified inputs whose SHA-256
hashes are recorded in the report, and accepted after `score_so0_census.py`
independently re-read every source and recomputed every table, 232 tests,
`check_prereg.py`, `check_invalid.py`, and `git diff --check`. The census
carries no verdict; it resolves five descriptive expectations:

- **E1 TRUE.** No existing pair of oracle-route offline cells controls any
  budget axis: C_hi (4,096 x 64; expected 40.6 distinct tasks per batch;
  262,144 example-gradients) and C_lo (8,192 x 2; 1.98; 16,384) differ on all
  three. SO1 must add pairs controlling `updates`, `diversity`, and
  `example_gradients`; because the three axes have two degrees of freedom, a
  pair controls an axis by holding it fixed while the other two move together,
  and at least two distinct controlled axes are required (program B1).
- **E2 TRUE.** C_hi worlds 1 and 2 are `crossed, persistence unobservable`
  (only the terminal 4,096 checkpoint is below 0.05); C_hi world 0 and every
  C_lo, L_lo, and L_hi cell are `not crossed`. No persistent crossing exists
  anywhere in Stages C-D, so SO1 must be designed to observe persistence, not
  a first crossing.
- **E3 TRUE.** All three L_hi trajectories are non-monotone; all nine C_lo,
  C_hi, and L_lo trajectories are monotone.
- **E4 FALSE.** The ">90% of tasks worse at terminal" expectation held for
  O_or (0.984 / 0.984 / 0.984; median terminal/end-of-task ratio 1.83-1.89)
  but NOT for O_lr (0.656 / 0.781 / 0.734; median ratio 1.09-1.16). With
  learned routes, a quarter to a third of tasks END BETTER than when their own
  training stopped: the learned-route lifetime's later shared learning helps
  some earlier tasks, while the pinned-route lifetime degrades almost every
  task. Interference is therefore not a uniform decay; it interacts with
  routing, and the two online arms are not merely offset copies.
- **E5 TRUE.** Stage B isolated operators pass on all worlds and arms; the
  acquisition wall is in the joint problem.

Two further descriptive observations, unregistered: (i) every learned-route
cell uses all 12 slots (usage 10-22 per slot online; mean max coefficient
0.75-0.84 offline) against a 6-primitive teacher and 6-7 oracle-assigned slots,
so the learned library fragments each operation across roughly two slots rather
than consolidating; (ii) Stage A/B orthogonality errors are <= 1.5e-6,
confirming the implementation check only. The plan's prose figure "40.5" for
batch-64 diversity was a rounding of the registered formula's 40.64; the
formula is the registered quantity and the code and tests pin it.

SO1 inputs recorded in the report: oracle-budget bracket [16,384, 262,144]
example-gradients; axes to control: all three.

# SO1 launch correction and restart status (2026-09-09)

SO1_BUDGET_BRACKET_PLAN.md was frozen at d19b422 before the runner at 7cea49e.
Its P1-P5 and conditional learned-route prediction remain unresolved. The
September 8 six-worker attempt exited 1: two memory failures, four completed
jobs with no saved scores, and 24 never started. Recovered evidence is in
reports/so1_launch_failure_20260908. No result is inferred from that attempt.

SO1_RESTART_AMENDMENT.md (c56e7f6, protected e253614) fixes operational and
instrument defects before new cells, including exact Stage-2 sampling pairing.
It changes no scientific threshold or registered prediction. The earlier
world-0 batch-64 timing-probe score (1.2166 at 256 updates) is disclosed there
as pre-amendment exposure, not accepted SO1 evidence. The original independent
oracle streams remain unchanged; their Stage-D anchor is a joint implementation
and resampling gate. A failure would stop SO1 as an instrument failure, with
P1-P5 unresolved, rather than trigger either scientific Track B stop rule.

# SO1 anchor gate outcome (2026-09-09)

The restarted SO1 run (c433f61) failed its registered anchor, so SO1 stopped
before any dose-curve cell. Anchor cells (fast kind, streams 100/109) versus Stage D terminal medians:
C_lo (B=2, 16,384 example-gradients) world 0 0.8957 vs 0.9001 (|d| 0.0044),
world 1 0.8844 vs 0.7901 (0.0943), world 2 0.7367 vs 0.8968 (0.1602); C_hi
(B=64, 262,144) world 0 0.7188 vs 0.7221 (0.0033), world 1 0.0087 vs 0.0063
(0.0025), world 2 0.0078 vs 0.0054 (0.0024). Per-world pass/fail agreed in all
six, but C_lo misses the 0.02 tolerance on worlds 1 and 2.

No SO1 prediction is scored: P1-P5 and the conditional Stage-2 prediction remain
UNRESOLVED, and neither Track B scientific stop rule fires. Descriptively, the
misses are confined to the unconverged, still-descending C_lo cell, move in
opposite directions on worlds 1 and 2, and C_hi agrees within 0.0033 everywhere;
that pattern is consistent with resampling sensitivity, but the registered gate
cannot separate resampling from implementation and this note is not a verdict.
Any successor that isolates the two causes must be frozen as a new amendment
before it runs; the tolerance is not relaxed after the fact.

# SO1 anchor diagnostic outcome (2026-09-10): IMPLEMENTATION_EQUIVALENT

Registered in SO1_ANCHOR_DIAGNOSTIC_AMENDMENT.md (7587a5a) before any cell.

| world | d_repro | d_impl0 | d_impl100 | d_chaos | fast 5-stream range | original miss |
|---|---|---|---|---|---|---|
| 0 | 0 | 2.1e-7 | 2.5e-7 | 1.7e-7 | 0.017 | 0.0044 |
| 1 | 0 | 1.4e-7 | 7.2e-8 | 5.0e-7 | 0.263 | 0.0943 |
| 2 | 0 | 1.9e-8 | 5.5e-7 | 7.1e-8 | 0.678 | 0.1602 |

Scorekeeping: TRAJECTORY_SENSITIVE (0.50) WRONG; IMPLEMENTATION_EQUIVALENT
(0.40) is the outcome; IMPLEMENTATION_DIVERGES (0.10) did not occur. The
reasoning that SGD-noise-dominated training decorrelates float noise within a
few thousand steps was wrong here: a 1e-7 relative init perturbation and the
fast kind's per-forward disagreement both stay at the 1e-7 scale through 8,192
updates. The original anchor miss is resampling: miss <= five-stream range on
all three worlds (descriptive clause). Consequence as registered: SO1 may be
relaunched once in fresh paths (artifacts/so1_restart2/,
reports/so1_budget_bracket_r2.json), P1-P5 and Stage 2 unchanged, with this
C_lo fast-stream spread disclosed beside each equal-G paired difference. No
Track B stop rule fires.

Disclosed caveat for SO1 interpretation (not a scoring change): with one
sampling stream per cell, per-world terminal medians at unconverged budgets
carry resampling spread of order 0.02-0.68, so SO1's per-world P3 signs near
zero should be read with that spread beside them.

# SO1 verdict (2026-09-11): ORACLE_PASSES_LEARNED_FAILS; P1-P5 and Stage 2 all as registered

SO1_BUDGET_BRACKET_PLAN.md (d19b422), SO1_RESTART_AMENDMENT.md (c56e7f6) and
SO1_ANCHOR_DIAGNOSTIC_AMENDMENT.md (7587a5a); relaunch at a8dd8c4; report
reports/so1_budget_bracket_r2.json, independent scorer VERIFIED_COMPLETE.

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

Scorekeeping:

- P1 (G*(64) = 262k, 131k fails; 0.7): **CORRECT.**
- P2 (G*(2) <= 131k; 0.55): **CORRECT** (131k).
- P3 (B=2 better at equal G <= 65k in >= 2/3 worlds; 0.6): **CORRECT**, 9/9
  world-levels negative (and 15/15 including 131k and 262k, where no sign was
  registered). Disclosure required by the diagnostic amendment: the C_lo
  fast-stream resampling range is 0.017 / 0.263 / 0.678 on worlds 0-2, so
  several individual per-world differences (e.g. world 2 at 16k, -0.52;
  world 0 at 32k-65k, -0.18 to -0.20) lie inside one world's single-stream
  spread; the uniform sign across all 15 is the stronger evidence.
- P4 (world 0 fails every B=64 budget; 0.6): **CORRECT** (0.72-1.22). World
  0 also fails every B=2 budget (no prediction registered).
- P5 (no persistent crossing at G <= 65k): **CORRECT.** First persistent
  crossings anywhere in Stages B-D/SO1 appear at B=2, 131k, worlds 1-2.
- Stage 2 (learned routes fail 0/3 at the lowest passing envelope; 0.75):
  **CORRECT** at both envelopes (0.92-0.96 at B=2/131k; 1.14-1.16 at
  B=64/262k), far from 0.05 even where oracle routes reach 0.003-0.009.

Registered consequence: Track B stop rule 2. The rotated substrate is
acquirable with oracle routes at 131k example-gradients (batch 2) and 262k
(batch 64), and more updates at lower diversity acquire at a lower gradient
budget; the learned-route writer does not acquire it at those envelopes.
Nothing here licenses control flow or more compute; successors concern the
routing mechanism.

Interpretive limits: one sampling stream per cell (the B=2 curve is
non-monotone on worlds 0 and 2); world 0 never passes in any SO1 cell, so
every envelope rests on worlds 1-2; the axis claim is "more updates at lower
diversity at fixed gradients", which the plan says cannot be separated into
"more updates" versus "smaller batch".

# SO1R outcome (2026-09-11): ROUTES_RECOVERABLE

Registered in SO1R_ROUTE_ONLY_PLAN.md (cf32b61) before any code.

| library (SO1 cell, world) | eligible | ORACLE | ENUM | OPT | RANDOM | ENUM = oracle route | OPT = oracle route |
|---|---|---|---|---|---|---|---|
| B=2 131k, w0  | no  | 0.624 | 0.624 | 1.301 | 1.640 | 100% | 44% |
| B=2 131k, w1  | yes | 0.0046 | 0.0046 | 0.0049 | 1.999 | 100% | 94% |
| B=2 131k, w2  | yes | 0.0051 | 0.0051 | 0.0056 | 2.018 | 100% | 84% |
| B=64 262k, w0 | no  | 0.719 | 0.719 | 1.365 | 1.660 | 100% | 30% |
| B=64 262k, w1 | yes | 0.0087 | 0.0087 | 0.0088 | 2.010 | 100% | 94% |
| B=64 262k, w2 | yes | 0.0078 | 0.0078 | 0.0078 | 2.035 | 100% | 86% |

(median query NMSE over 64 tasks; threshold 0.05; routes chosen from support data only)

Scorekeeping:

- ENUM passes on every eligible library (0.85): **CORRECT**, and more
  strongly than predicted: it chose the exact oracle route on 100% of tasks
  on all six libraries, including world 0's.
- OPT passes on every eligible library (0.45): **WRONG in the favourable
  direction** - it passed on all four (0.0049-0.0088). The worry that a soft
  mixture of orthogonal maps presents a bad landscape does not hold on a
  correct library.
- Modal SEARCH_ONLY (~0.45): **WRONG**; the outcome is ROUTES_RECOVERABLE
  (registered ~0.40).
- World 0 ENUM within 0.1 of its ORACLE (0.6): **CORRECT** (identical).

Registered consequence: the next Track B plan concerns JOINT ACQUISITION
(forming library and routes together, e.g. warm starts or alternating
phases), priced by its compute. Stop rule 2 stands; SO2 and control flow stay
closed until a successor passes its own gates.

Unregistered observation: on world 0's poor libraries the relaxation is much
weaker than exhaustive search (1.30-1.37 against 0.62-0.72), so gradient route
inference degrades with library quality, which is exactly the condition early
in joint acquisition.

# Working hypotheses after SO1R (2026-09-11): staged formation. NOT PREREGISTERED

Recorded after SO1 and SO1R, from discussion with the PI. These are working
hypotheses, not registered predictions: each must be restated with a
direction, threshold and confidence in its own frozen plan BEFORE the data that
tests it exists, and none may later be cited as having been preregistered here.

- **CF1 (rigidity / relaxation).** Soft route mixtures are a poor relaxation
  for rigid primitives: a convex mixture of orthogonal maps is not orthogonal,
  so the relaxed machine trained early differs from the hard machine evaluated
  late. This is why the ordinary substrate co-forms and the rotated one does
  not. Refuted if the rotated learner's soft-versus-hard gap does not exceed
  the ordinary substrate's at matched library quality, or if J0's gap is flat.
- **CF2 (route inference depends on library quality).** Gradient route
  inference falls behind exhaustive search as library quality falls, making
  the joint failure self-reinforcing early in training. Motivated by one world
  (world 0 in SO1R); tested by J0 across the 30 SO1 oracle libraries. Refuted
  by a flat or non-monotone OPT-minus-ENUM gap across library quality.
- **CF3 (length curriculum enables co-formation).** Ordering tasks from
  single-operator to canonical length-3 programs, with no route supervision,
  lets library and routes form together where joint training from scratch
  fails. Tested by J1c against matched-compute non-staged training. Refuted if
  the staged learner fails its offline gate, or passes only at a total compute
  the non-staged learner also passes at.
- **CF4 (search in the loop enables co-formation).** Alternating exhaustive
  support-only route search with library updates breaks the symmetry without
  a curriculum. Tested by J1 against a sham and the SO1 learned-route cell.
  Refuted if J1 does not beat both, or locks into an early bad assignment on
  most worlds.
- **CF5 (no learned search below the enumeration horizon).** A trained route
  writer does not improve formation or economy while exhaustive search is
  cheap; it can pay only beyond the E5.1 horizon (depth 4-5). Carried from E5
  and E5.1; any search-training round must be judged by E5's amortization
  rule.
- **CF6 (extend, do not undo).** A staged pipeline succeeds only if each stage
  forms structure the next stage extends; where a later stage must reorganize
  earlier structure, it fails (the H50-H53 path-dependence result). Tested by
  registered survival checks in every staged plan.
- **CF7 (general form, speculative).** The stronger and more rigid a
  substrate's primitives, the more its formation needs discrete commitments or
  staging. Supported only by the ordinary-versus-rotated contrast so far; it
  needs at least one further substrate before it can be tested.

# J0 outcome (2026-09-11): CF2_SUPPORTED (narrowly), with a threshold shape

Registered in J0_LIBRARY_QUALITY_CENSUS_PLAN.md (967ca78) and Amendment 1
(0e37ec8) before any code. Pooled Spearman rho(q, g) = 0.521,
permutation p = 0.0020, within-world rho
-0.552 / 0.765 /
0.692.

| library regime (median ORACLE query NMSE) | n | g = median log(OPT/ENUM) | OPT picks oracle route | ENUM picks oracle route | OPT support-loss drop |
|---|---|---|---|---|---|
| good (<= 0.47) | 11 | 0.000 (all) | 81-94% | 100% | 54-100% |
| poor (0.62-0.92) | 13 | 0.00-0.66 (12 of 13 at 0.36-0.66) | 9-56% | >= 58% | 10-33% |
| near random (1.01-1.26) | 6 | 0.17-0.35 | 5-14% | >= 58% | 10-11% |

Scorekeeping:

- CF2_SUPPORTED (0.55): **CORRECT, narrowly** (0.521 against 0.5).
- Within-world rho > 0 in all three worlds (0.4): **WRONG.** World 0 is
  negative (-0.55): all its libraries are poor, and inside the poor regime the
  gap falls toward near-random libraries.
- ENUM median <= OPT median on every library (0.8): **CORRECT** (30/30).

Interpretation, beyond the registered rule: the data are better described as
a transition than a correlation. Gradient route inference works once a
library is below roughly 0.5 median NMSE (it recovers the oracle route for
81-94% of tasks and matches search exactly) and fails above roughly 0.6
(9-56% oracle routes, support loss barely reduced), while exhaustive search
keeps recovering the oracle route for at least 58% of tasks even on
near-random libraries. The transition was not registered, lies between two
observed points (0.47 and 0.62), and is descriptive.

Registered consequence: CF2 has support, so J1 (search-in-the-loop) is the
preferred next mechanism and the Tier-1 single-operator probe follows. The
threshold adds a quantitative design input for J1c and J2: a formation phase
needs to bring libraries below about 0.5 before gradient routing can take
over. SO2 and control flow stay closed.

# J1 outcome (2026-09-11): J1_FAILS - search breaks the symmetry, but wrongly, and locks in

Registered in J1_SEARCH_IN_THE_LOOP_PLAN.md (7e7ff1b) before any code.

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

Scorekeeping:

- J1_ACQUIRES (0.35): **WRONG.**
- J1_IMPROVES or better (0.6): **WRONG.** J1 beats min(SHAM, LEARNED) by
  about 0.2 (0.76 against 0.92-0.98) but nowhere near the registered factor
  of two.
- SHAM fails in all three worlds (0.9): **CORRECT** (0.975-0.982).
- World 0 J1 fails (0.9): **CORRECT** numerically; not interpreted until the
  read-only world-0 check is committed, as the plan requires.
- The registered risk ("hard-EM from a random library can lock into an early
  bad assignment") is what happened, on every world, within 3-5 rounds.

Working hypothesis CF4 (search in the loop enables co-formation) is REFUTED
as registered: at SO1's envelope with 1,024-update re-search, exhaustive
search does not break the symmetry correctly. Registered consequence: J1c
(task-length curriculum) and the Tier-1 single-operator co-formation probe
become primary. Stop rule 2 stands; SO2 and control flow stay closed.

Unregistered interpretation: the failure is not in search (it finds the true
minimum every round) but in WHEN it commits. A commitment made on an
uninformed library is arbitrary and self-reinforcing. This sharpens CF6
(extend, do not undo): the first commitment must already be informed. It is
the specific reason a curriculum whose first stage makes routing trivial
(single-operator tasks, where tasks sharing an operation look alike in
input-output) is the natural next test, and it suggests a J1 variant that
delays or softens early commitment would need its own frozen plan.

# J1c outcome (2026-09-12): J1C_ACQUIRES - staged formation acquires the rotated substrate

Registered in J1C_LENGTH_CURRICULUM_PLAN.md (77984dd) before any code.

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

Scorekeeping (all six as registered):

- Stage 1 passes on its own tasks in 3/3 worlds (0.85): **CORRECT**
  (0.0068-0.0093).
- Stage 2 passes in >= 2/3 (0.5): **CORRECT**, 3/3 (0.0046-0.0079).
- J1C_ACQUIRES (0.4): **CORRECT.** STAGED passes 3/3 and beats both RESET and
  the non-staged SO1 baseline in every world.
- J1C_IMPROVES or better (0.65): **CORRECT.**
- RESET fails 3/3 (0.85): **CORRECT** (0.998-1.060, 0/64 tasks).
- >= 4/6 stage-1 pairings still carry stage-3 traffic (0.6): **CORRECT**
  (6/6, 5/6, 5/6), and the persisting slots' functions barely move
  (0.06-0.21) while RESET's differ entirely (1.24-1.40). CF6's "extend, do
  not undo" condition is satisfied here.

Working hypothesis CF3 is SUPPORTED at this envelope and split. CF1/CF2 keep
their J0 status; CF4 stays refuted (J1).

What this licenses: "the rotated 12-slot substrate is acquirable offline, with
the learner's own soft routing and no teacher routes, under a length
curriculum at 131,072 example-gradients split 1/4-1/4-1/2". What it does not:
any online claim (SO2 is unrun), any claim that this split or schedule is
necessary or optimal, or control flow. Track B stop rule 2 said the substrate
exists but the writer could not acquire it; that statement held for the
non-staged writer and does not hold for the staged one at this envelope, which
is exactly what the stop rule's successors were meant to test.

Unregistered observation, important for interpretation: world 0 passes under
the curriculum (0.0062) while failing with oracle routes (0.624). A fixed
oracle assignment is not an upper bound on what formation can reach, because
the assignment itself can be a handicap. Any future use of an oracle-route arm
as a ceiling must say so.

# J1c-R outcome (2026-09-12): REPLICATES at seed 3001

Registered in J1CR_REPLICATION_PLAN.md (9d62cc7) before any code.

| world | STAGED-R (seed 3001) | tasks < 0.05 | NON-STAGED-R (seed 3001) | STAGED (seed 5000, J1c) | ratio to J1c |
|---|---|---|---|---|---|
| 0 | 0.0047 | 61/64 | 0.916 | 0.0062 | 0.76 |
| 1 | 0.0060 | 63/64 | 0.944 | 0.0051 | 1.16 |
| 2 | 0.0049 | 63/64 | 0.974 | 0.0072 | 0.68 |

(median query NMSE on the canonical length-3 world; threshold 0.05)

Scorekeeping (all five as registered):

- REPLICATES (0.8): **CORRECT.**
- STAGED-R passes 3/3 worlds (0.65): **CORRECT.**
- NON-STAGED-R fails 3/3 (0.85): **CORRECT** (0.916-0.974, 0/64 tasks each).
- >= 4/6 stage-1 pairings persist in >= 2/3 worlds (0.6): **CORRECT** (6/6,
  5/6, 5/6).
- Every staged median within a factor of 4 of its J1c counterpart (0.5):
  **CORRECT** (0.68-1.16). This is the first measurement of the spread across
  initializations for this effect, and it is small relative to the effect
  (two orders of magnitude).

J1c's `J1C_ACQUIRES` is therefore initialization-robust on development worlds.
CF3 keeps its supported status with a second initialization behind it. The
registered consequence applies: the successor plans (auditing the staged
libraries with the SO1R/J0 instruments, charging the curriculum's full cost,
and designing the B2/SO2 online protocol) may proceed, each under its own
frozen plan. SO2 and control flow remain closed.

# J2A outcome (2026-09-14): EXPORTS - staged libraries execute unseen programs

Registered in J2A_STAGED_LIBRARY_AUDIT_PLAN.md (8913ed4) before any code.

| library | trained tasks | 64 UNSEEN programs | unseen below 0.05 | export ratio | random routes |
|---|---|---|---|---|---|
| STAGED seed 5000, w0/w1/w2 | 0.0062 / 0.0051 / 0.0072 | 0.0065 / 0.0054 / 0.0069 | 64/64 each | 1.04 / 1.06 / 0.95 | 2.14-2.56 |
| STAGED seed 3001, w0/w1/w2 | 0.0047 / 0.0060 / 0.0049 | 0.0053 / 0.0063 / 0.0048 | 64/64 each | 1.12 / 1.06 / 0.97 | 2.16-2.37 |
| NON-STAGED seed 3001 (control) | 0.916-0.974 | 1.261-1.296 | 0/64 each | 1.33-1.38 | 1.56-1.60 |
| RESET seed 5000 (control) | 0.998-1.060 | 1.272-1.295 | 0/64 each | 1.22-1.29 | 1.59-1.63 |

(median query NMSE; unseen-program routes chosen by exhaustive support-only
search; the staged libraries' own trained-task routes reproduce J1c/J1c-R
bitwise)

Scorekeeping (all five as registered):

- EXPORTS (0.6): **CORRECT**, and at the strongest setting: 6 of 6 staged
  libraries, 64 of 64 unseen programs each.
- `R_export` <= 2 on >= 4 of 6 (0.45): **CORRECT**, all six are 0.95-1.12.
- `g` <= 0.05 on every staged library (0.8): **CORRECT**, all 0.000.
- NON-STAGED and RESET fail the held-out threshold 3/3 each (0.9): **CORRECT**
  (0/64 everywhere).
- RANDOM routes fail on every library (0.95): **CORRECT** (1.56-2.56).

Registered consequence: the staged library is a reusable vocabulary rather
than a fit to its training tasks, so the SO2 design proceeds on that basis and
this export measurement becomes part of SO2's acceptance. SO2 and control flow
remain closed until that plan is frozen and passes.

What this licenses: "a library formed by the length curriculum executes unseen
length-3 compositions under support-only exhaustive route search, at its own
trained-task loss". What it does not: composition in unseen POSITIONS (E2's
stratified claim), any online claim, any program length other than 3, control
flow, or synthesis. The route inference here is offline search over a frozen
library, exactly as in E1.

# H28 closure branch: working hypotheses CL1-CL8 (2026-09-14)

Status: PROSPECTIVE, UNTESTED, NOT FROZEN FOR SCORING. Proposed following the
PI's synthesis of McSharry et al. (NeurIPS 2024) and Rosas et al.
(arXiv:2402.09090v2). Operational definitions, sources, controls, falsifiers,
and staged entry gates are in
[H28_CLOSURE_RESEARCH_PLAN.md](H28_CLOSURE_RESEARCH_PLAN.md). H28's original
coordinate-reuse hypothesis and adapter-complexity constraint remain in the V5
specification; these IDs add questions without renumbering that history.

| ID | Prospective expectation | Current evidentiary status |
|---|---|---|
| CL1 | Calibrated predictive probes detect materially leaky quotients while the combined gate rejects constant and full-state encoders. | Instrument requirement; no ROW audit performed. |
| CL2 | Some invertible coordinate mixtures change componentwise Psi while transported macro dynamics and closure stay fixed. | Analytic control specified in the plan; an empirical ROW effect is unmeasured. |
| CL3 | Cheap learned adapters plus a shared core can repay acquisition/storage cost under sufficient recurrence and transfer to unseen realizations. | H28 economic extension; no numerical phase boundaries registered. |
| CL4 | Eligible promoted interfaces reduce micro leakage at matched task fidelity. | Tentative; existing checkpoints may not permit the causal comparison. |
| CL5 | A learned finite-capacity coarse-graining recovers nontrivial autonomy across realizations and nuisance interventions. | Oracle existence and learner discovery remain separate tests. |
| CL6 | Closure and amortization dissociate when recurrence changes but the transition law stays fixed. | Constructive controls planned; trained-method outcomes unmeasured. |
| CL7 | Calibrated closure regularization improves transfer and future learning cost at matched total resources. | Deferred until diagnostics work; independent audit probes required. |
| CL8 | A second nested coarse-graining adds transferable computation and net value beyond a matched flat latent and definitional caching. | Deferred; no recursive hierarchy or success assumed. |

CL1/CL2 are instrument or mathematical expectations, not neural-learning
verdicts. CL3-CL8 require measured development calibration followed by separate
frozen protocols with numerical margins, replication units, and decision rules.
Do not treat a nonsignificant loss gap as equivalence or a finite probe gap as
exact conditional MI. A one-step observational test cannot certify general
computational or interventional closure. Zero leakage through an invertible
encoder is a harness identity, not a nontrivial abstraction result.

Contamination statement: the supplied literature summary and existing J1c/J2A
and earlier ROW results motivate these hypotheses. No new artifact metrics,
closure probes, coordinate-learning runs, or sealed-world observations were
obtained in preparing this entry. Nothing here rescues prior invalid/withdrawn
claims, reopens spent seeds, or changes SO2 and its amendments.

# CL1/CL2 development instrument check (2026-09-14)

The finite exact-entropy and Gaussian rotation controls specified in
H28_T0_INSTRUMENT_PLAN.md pass their development implementation checks.
This tests mathematical examples and toy non-vacuity logic; it is neither
learned-probe calibration nor a scored neural-learning prediction. CL1's
trained-probe requirement remains untested; CL2's empirical ROW sensitivity
remains unmeasured. CL3-CL8 retain their untested/deferred statuses.

H28-C learner opportunity remains unclassified. A development-only harness
showed that a learned six-operator core plus a restricted context-shared
adapter can fit the current fixture, but it omitted the registered oracle,
independent, and random-core controls and measured no economic value. The
observed improvement over no adapter is therefore an instrument check, not a
prediction test or H28 verdict.

The subsequent control extension passes the basic non-vacuity check: the
oracle, independent, and random-core arms are present and finite. This does not
close H28-C because reconstruction, paired cost, and amortized economic value
remain unmeasured. Reconstruction and parameter-byte checks are now
instrumented; economic amortization remains unmeasured and the opportunity
remains unclassified.

A metadata census of six explicitly selected development-world-0 terminal
directories found no history.pt or promotion_snapshots.npz there. It does not
establish the absence of all historical checkpoints or all coarse interfaces.
The proposed causal PROMOTE closure comparison is not ready on that selection.
See reports/h28_t0_development_20260914.md; output is explicitly provisional
because the new instrument was run as an uncommitted development check.

# H28-C construction development check (2026-09-14)

The oracle-only coordinate fixture passes its numerical conjugacy, inverse,
common-state, outer-nonlinearity, identity-core, and linear-conjugacy negative
controls; eleven implementation tests pass. Record:
reports/h28_coordinate_gate_development_20260914.md. This is an uncommitted,
provisional development check, not a learned-adapter/core result. CL3's economic
claim and CL4-CL8 remain untested/deferred. A first adapter-discovery pilot is
specified in H28_C_ADAPTER_PILOT_PLAN.md but not frozen or launched. Its supplied
core must remain labeled oracle; success would not establish joint discovery.

# CL3 adapter identifiability pilot (2026-09-14)

PROVISIONAL DEVELOPMENT CHECK, not a CL3 verdict. With a supplied canonical
core, a four-angle orthogonal adapter inferred from support examples of four
operations transferred to two withheld operations in both nontrivial contexts:
1.04e-8 and 8.82e-9 canonical query NMSE versus 0.01594 and 0.01230 for no
adapter; oracle error was below 6e-33. The exploratory triage rule passed.

The first implementation output is withdrawn because its coordinate-frame bug
caused canonical inputs to reach observed-coordinate functions; the oracle
control caught this before interpretation. The corrected r3 record and
withdrawal note are in reports/h28_adapter_pilot_development_20260914*. This
supports only the restricted oracle-core interface opportunity. Joint discovery,
arbitrary coordinate families, closure, and economic value remain untested.


# SO2 verdict (2026-09-14): SO2_FAILS

Scored against `SO2_ONLINE_GATE_PLAN.md` (6347243) with Amendments 1-2, from
run `071fdaf`. The independent scorer, `check_prereg.py` and `check_invalid.py`
all pass. Staged terminal median NMSE is 0.0192 / 0.1264 / 0.0851 in worlds
0/1/2, so the <=0.05 clause holds in 1/3 and misses the 2/3 requirement. The
G5R export margin is +4.97 / +2.74 / +3.06, so >=0.75 holds in 3/3. Because
the terminal clause fails, the registered label is SO2_FAILS, not
SO2_ACQUIRES_ONLY. PLAIN terminal is 1.957 / 1.967 / 1.910.

Registered predictions scored:
- SO2_PASSES (0.55): NOT MET.
- Terminal threshold met in 3/3 worlds (0.5): NOT MET.
- PLAIN fails the terminal threshold 3/3 (0.85): MET.
- Staged whole-stream prequential cost exceeds plain's (0.7): FAILED. Staged
  6.7-9.9M against plain 13.9-14.2M.
- Export given the terminal threshold (0.75): UNSCORED, because its condition
  is unmet.

Registered consequence: staged formation is an offline result at this protocol;
Track B stop rule 2 stands; the successor question is what the online protocol
removes. Unregistered observation, recorded as a hypothesis only: in worlds 1
and 2, terminal error exceeds end-of-task error (0.126 vs 0.077, 0.085 vs
0.035), which points to online interference during the length-3 stage.
Pre-relaunch construct fixes and pre-launch disclosures are in PROGRESS and
`reports/so2_failed_launch_20260914/`.


# SO2 interference hypothesis refined by the Tier 0 census (2026-09-15)

Append-only refinement of the unregistered observation recorded with the SO2
verdict. It is not a registered prediction or a verdict. The census
(`SO2_INTERFERENCE_CENSUS_PLAN.md`, b2d25f4) finds the terminal-over-end-of-task
degradation only in STAGED stage 3 of worlds 1 and 2. There it is concentrated
on the LATEST-arriving tasks (Spearman of log ratio with position +0.56/+0.64),
not the oldest. Earlier stages everywhere show positive backward transfer, and
transplanted length-1 codes stay at or below 0.05 under the final library for
51-54 of 60 tasks. The earlier phrasing "online interference during the
length-3 stage" is therefore refined to a working hypothesis: excess
shared-library plasticity, where per-task fits bend shared operators and later
tasks undo them. It is supported by stage-3 library drift of 0.52/0.58 in the
failing worlds versus 0.25 in world 0. Loss of the curriculum's formed
structure is disfavoured. Any test needs its own frozen plan.


# SO2-P plasticity Tier 1 (2026-09-15): EXPLORATORY triage LIVE, with the plasticity hypothesis refined

Not a verdict, and `SO2_FAILS` is unchanged. The frozen Tier 1 plan
(`SO2P_PLASTICITY_TIER1_PLAN.md`, 0ee6806) ran from b815713 on development
world 1, stage 3 only, from SO2's saved stage-2 library. The independent scorer
recomputed triage LIVE with all gates passing.
- LR_1/2 reached terminal 0.0175 with 33/64 tasks at or below 0.05 (the
  registered cutoff is 32).
- REPLAY_2x reached 0.0275 with 53/64, versus BASE 0.1264 with 6/64.

The census-era hypothesis ("excess shared-library plasticity; less drift should
help") is REFINED, not confirmed:
- Drift fell monotonically with learning rate and every LR arm lost 0 tasks.
- But LR_1/4 and LR_1/10 also gained 0 tasks and stayed at terminal 0.09-0.11.
- The best arm, REPLAY_2x, had higher drift (0.350) than any LR arm, and
  REPLAY_4x at BASE-level drift failed.

Working hypothesis from here: the stage-3 failure is a balance between
destructive and consolidating library movement after each task is learned, not
the magnitude of movement. This is supported by acquisition (end-of-task
0.073-0.091) being nearly unchanged across arms.

Fragility disclosed: one world, one stream per arm, non-monotone doses in both
knobs, and LR_1/2 one task over the cutoff. The replay gain is not
gradient-matched. Any Tier 2 plan must register replication streams, a
gradient-matched control, unused development worlds, a fresh model seed and
all three stages, with thresholds sized from these measurements.


# CORRECTION (2026-09-15) to the SO2-P Tier 1 entry: replay arms were gradient-matched but stream-confounded

Append-only; the entry above stands as written and is corrected here.
`replay_examples_per_task` sets how many of a completed task's examples are
STORED in the replay buffer, not how many are replayed per update. Every update
in every SO2-P arm used one current example plus one replayed example, with one
update per example. The statement "the replay gain is not gradient-matched" is
WITHDRAWN: all arms had equal example-gradient budgets, and the replay arms
varied rehearsal diversity.

Newly disclosed confound: the buffer's storage and replay sampling share one
random generator, so changing the stored count reshuffles every later replay
draw. The LR arms replayed BASE's exact stream; the replay arms did not.
REPLAY_2x's 53/64 is therefore confounded with a different replay stream. Any
Tier 2 plan must include a stream-only control (4 stored per task, different
buffer seed) and several streams per arm. Stage-3 buffers also contain only
stage-3 tasks. The triage label, numbers, gates and scorer agreement are
unchanged.


# Program ladder hypotheses PX1-PX9 (2026-09-15): compositional operators -> control flow -> higher-order programs

Recorded from the PI's proposal (2026-09-15) as WORKING HYPOTHESES. Not
preregistered: each becomes a registered prediction only inside its own frozen
plan, which may revise the statement, the threshold and the probability after
its opportunity gate. Probabilities are Claude's priors at recording time,
conditioned on the stated prerequisites. The program is
`PROGRAM_LADDER_PLAN.md`. Nothing here changes any sealed result, development
status, or the Track-B stop rules. Stop rule 2 ("online SO2 fails: do not run
branching or iteration") binds every learner rung below that needs control flow
until SO3 or a successor clears it.

Terminology contract applies. "Loop", "branch", "combinator" and "language" are
earned operationally by the triple test below, never by matching a teacher
symbol.

## Cross-cutting acceptance rule (methodological; recorded, not a prediction)

A claimed program abstraction counts only if it passes three tests at once:
- **ECONOMICS:** retaining it lowers lifetime prediction, search, or storage
  cost against the cheapest simpler alternative, including COMPRESS and a
  matched-budget non-sharing arm.
- **CAUSAL SEMANTICS:** intervening on exactly one purported argument (count,
  predicate, branch body, function argument, binding) produces the predicted
  local effect and leaves unrelated behaviour unchanged.
- **EXTRAPOLATION:** it executes outside the finite structures seen in training
  (longer counts, novel branch triples, new function arguments, deeper nesting).

Usefulness alone is not evidence of structure (H51).

## PX1 - control skeletons have their own amortization curve

**Statement.** On a substrate where control flow is NECESSARY (the rotated
family, whose iteration and branch necessity gates pass), recurrence of control
skeletons (`r_ctrl`) and recurrence of operators (`r_op`) are separately
manipulable. A learner with reusable control structure gains from `r_ctrl` at
fixed `r_op`.

**Descriptive form, to be registered as intervals only after an opportunity
census.** `Delta ~ a*r_op + b*r_ctrl + c*r_op*r_ctrl - C`, fitted in measured
recurrence coordinates (the V1 lesson: configured knobs can be nonlinear).

**Arms.** Task-specific; reusable operators only; reusable control only; both;
all matched on parameters and task-code budget.

**Probabilities.**
- (a) `b > 0` with a sign-consistent paired effect in at least 2/3 worlds,
  given the learner acquires the substrate online: 0.55.
- (b) `c > 0` and distinguishable from 0: 0.35.
- (c) An additive-plus-interaction fit in measured coordinates reaches R^2 >= 0.9
  on the mean curve: 0.40.
- (d) The `r_ctrl` knob fails its balance gates at first construction, and
  varying skeleton recurrence also changes per-task difficulty (the V5.1
  confound): 0.5.

## PX2 - ITERATE with count as a cheap argument

**Statement.** Tasks are `f^n(x)`, trained on n in {1..4} with bodies f varied
independently and (f, n>2) combinations withheld. A learner able to represent
ITERATE(f, n) comes, after enough recurrence of the schema, to represent the
repeated body once, with the count as a cheap argument.

**Evidence required, jointly:**
- extrapolation to unseen counts (5, 7, 10, 20);
- substitution of a body never trained under iteration;
- a lower description length than the unrolled alternative;
- causal sensitivity to changing only n.

**Probabilities.**
- (a) A fixed-depth or compositional learner fails beyond trained counts: 0.9.
- (b) The ITERATE-capable learner meets the terminal threshold at n = 10,
  within the ORACLE-EXECUTOR error horizon: 0.45.
- (c) It also executes a new body at an unseen count without retraining the
  schema: 0.30.
- (d) Oracle-executor numeric drift, not missing structure, is what binds first
  at n = 20 (E5.1's compounding drift, b = 0.581, q = 0.785): 0.5.

## PX3 - a conditional schema with factored predicate and branches

**Statement.** Tasks are `IF p(x) THEN f(x) ELSE g(x)`, with p, f and g
recombined independently and whole (p, f, g) triples held out. Enough recurrence
produces a reusable conditional schema whose arguments are a predicate and two
computations.

**Decisive interventions.** Swap f and g with p fixed; replace p with f and g
fixed; evaluate densely near the decision boundary; clamp the inferred predicate
output. Each must have the predicted LOCAL effect.

**Probabilities.**
- (a) With a SUPPLIED schema (C2's first claim), all four interventions behave
  locally in at least 2/3 worlds: 0.35.
- (b) Without a supplied schema, a learner's representation passes the same
  interventions: 0.10.
- (c) A learner with competitive task loss shows GLOBAL intervention effects,
  a useful but opaque function: 0.55.

## PX4 - LOOP promoted from private traces, not supplied

**Statement.** Tasks are first solved privately as straight-line traces (`f,f,f`,
`g,g,g`, ...). A consolidation mechanism that can propose a small parameterized
computational graph (callable body plus a recurrence operation) crosses the same
`N x s > C` boundary as operator promotion and creates an ITERATE-like
abstraction because its reuse pays.

**Discriminator.** Execution at a count never seen as a trace. A compressed macro
passes the trained counts and fails the unseen count; a loop passes both.

**Probabilities.**
- (a) Something macro-like forms and pays at the trained counts (consistent with
  E6: macros pay): 0.6.
- (b) The formed object executes an unseen count at the threshold: 0.15.
- (c) Given (b), its creation time is predicted by the amortization law with no
  fitted threshold (the V5 retention precedent): 0.4.

## PX5 - function-valued arguments (higher order)

**Statement.** Once ITERATE or IF exists, learned operators can be ARGUMENTS to
learned combinators (`MAP`, `FOLD`, `COMPOSE`, `ITERATE`).

**Decisive holdout.** A new function argument: train MAP with operators A-D,
learn E elsewhere, then run MAP(E, .) without ever training that pair.

**Probabilities.**
- (a) Given PX2 or PX3 passing, MAP(E) transfers without retraining the
  combinator in at least 2/3 worlds: 0.30.
- (b) Transfer degrades with E's functional distance from A-D, measured in the
  learner's functional coordinates, not by teacher identity: 0.6.

## PX6 - role/binding equivariance

**Statement.** Good program abstractions are equivariant to consistent renaming:
a program over registers or argument handles survives a permutation of names
when its structure is transformed correspondingly. Its causal tests are:
rename registers, permute function handles, change operator position, compare
execution.

**Probabilities.**
- (a) Equivariance emerges without an architectural symmetry built in: 0.20.
- (b) With an explicitly role-factorized architecture it holds under held-out
  renamings: 0.50.
- (c) Sealed position-transfer results (operators retain semantics in unseen
  positions) predict success on role renaming for straight-line programs: 0.45.

## PX7 - representation versus program inference, at depth and branching

**Statement.** With the SAME frozen vocabulary, the cost of structural commitment
grows with branching and depth, while uncertainty-preserving inference stays
competitive. Mechanisms compared: hard MAP search, posterior averaging, beam,
amortized proposal, continuous codes, hybrids.

**Probabilities.**
- (a) Premature hard commitment's excess inference cost (search plus error)
  grows monotonically with ambiguity and depth on straight-line programs: 0.5.
- (b) Exhaustive or near-exhaustive enumeration stays cheapest wherever feasible
  (E5, E5.1: cost linear in length, logarithmic in space): 0.7.
- (c) A quantitative law `C_infer(ambiguity, depth, evidence)` fits held-out
  cells within 20%: 0.3.

## PX8 - formation-time editability ("reorganizability") as a measurable third axis

**Statement.** Learners matched on current loss and description length but
trained with generic, label-free edit probes (substitute, call from another
context, parameterize, duplicate, nest, locally refit) later discover loops or
branches more cheaply.

**Probabilities.**
- (a) An edit-probe pressure can be built that passes matched-loss,
  matched-`D*` and matched-parameter gates: 0.5.
- (b) Given (a), later control-flow acquisition cost falls by at least 2x
  against a matched sham-probe arm: 0.25. H50 and H51 recovered about 0%
  post hoc; this tests FORMATION-time pressure, which neither did.

## PX9 - endogenous DSL growth (north star)

**Statement.** On an impoverished but universal substrate with no supplied LOOP,
IF or MAP, a lifetime of increasingly structured tasks produces a hierarchically
growing learned language: operators, then parameterized families, then repeated
sequences, then looping and branching schemas, then schemas taking learned
objects as arguments. Each level is created when expected reusable savings
exceed representation plus inference cost, and passes the triple test. Teacher
DSL identity is not required.

**Probabilities.**
- (a) At least two levels beyond parameterized operators form and pass the
  triple test within this program's horizon: 0.10.
- (b) The creation rule at each level that does form matches the amortization
  inequality with no fitted threshold: 0.35 conditional on (a).

## Ordering, as proposed by the PI and reconciled with prerequisites in the plan

First PX1, then PX2, then PX4. PX1-PX5 learner rungs are gated on online
strong-substrate learnability (SO3 or successor) and on their teacher-side
opportunity gates. The plan identifies what can run before that gate without
breaking stop rule 2.


# SO3 verdict (2026-09-15): SO3_FAILS - and the unmodified protocol passes on fresh worlds

Scored against `SO3_STAGE3_CONSOLIDATION_PLAN.md` (frozen 462e5cd, protected
eaf2bd6), from run a185df1: 39/39 jobs, exit 0. The independent scorer
(exit 0, no problems) recomputes the label; `check_prereg.py` and
`check_invalid.py` pass. All five gates passed:
- G0: `replay_seed` is bitwise-neutral, reproducing SO2's world-1 stage 3
  exactly.
- G1: shared prefixes equal recomputation.
- G2: non-vacuity.
- G3: last-task anchors.
- G4: library transfer.

World-level medians of terminal NMSE over three replay streams:

| world | BASE | LR_HALF | STORE_8 |
|---|---:|---:|---:|
| 3 | 0.0285 | 0.0257 | 0.0320 |
| 4 | 0.0143 | 0.0185 | 0.0471 |
| 5 | 0.0122 | 0.0210 | 0.0108 |

- **LR_HALF_FAILS.** It is below 0.05 in 3/3 worlds, but below BASE only in
  world 3, and no world is at or below half of BASE.
- **STORE_8_FAILS.** It is below 0.05 in 3/3 worlds, but below BASE only in
  world 5. It is not stream-robust (it beats BASE's best stream in 0/3
  worlds). World 4 stream 1 collapsed to terminal 0.122 with 0/64 tasks and
  27 lost after learning.
- **Program label: SO3_FAILS.**

REPORTED PROMINENTLY, as the plan registered: BASE, SO2's online staged
protocol with no change at all, passes the terminal criterion in 3/3 fresh
worlds (median tasks <= 0.05: 52, 54, 58 of 64). SO2's world-level failure
(worlds 1-2, one stream, model seed 5000) therefore does NOT generalize to
worlds 3-5 at model seed 6000. BASE's stream-to-stream range within a world
is 0.009-0.066 and straddles the threshold. A single stream per world cannot
settle this protocol's terminal clause either way.

Registered predictions scored:
- BASE fails the world-level terminal criterion in at least 2/3 worlds (0.6):
  WRONG, it passes 3/3.
- LR_HALF_PASSES (0.35): NOT MET.
- STORE_8_PASSES (0.5): NOT MET.
- STORE_8_STREAM_ROBUST given STORE_8_PASSES (0.6): UNSCORED, condition unmet.
- SO3_PASSES (0.55): NOT MET.
- Candidate stage-3 lost counts fall relative to BASE in at least 2/3 worlds
  (0.75): WRONG. BASE's median lost count is 0 in every world, and neither
  candidate is lower in any world.

Registered consequence, stated unrelabelled: "the Tier 1 rescue does not
replicate." Neither candidate improves on BASE on fresh worlds. SO3 registered
no BASE gate and computed no G5R margin, so it does not license the B2
statement, and Track-B stop rule 2 is not lifted by this result. The
destructive-versus-consolidating movement hypothesis (SO2-P) is weakened:
on fresh worlds there was little post-learning loss to rescue, and SO2-P's
world-1 rescue looks like a single-stream, single-world effect.

Working hypothesis replacing it, recorded as a hypothesis only: SO2's online
failure was a world-, seed- and stream-dependent outcome of a protocol whose
terminal quality sits near the threshold with a wide stream spread. It was not
a systematic online consolidation failure. Testing this needs its own frozen
plan: the unchanged protocol, several streams, unused development worlds
6-9, and the G5R margin clause.

# NOTE (2026-09-15) on CF2 / J0's library-quality threshold: J2A's controls are contrary evidence of a different kind

Append-only.
- **J0's claim.** J0 supported CF2 as a threshold: gradient route inference
  matches exhaustive search on libraries at or below 0.47 median NMSE and fails
  at or above 0.62.
- **J2A's controls.** J2A's six failure-control libraries (NON-STAGED and RESET,
  0.92-1.06) show a median route gap of exactly 0 (`g = 0.0`, same definition as
  J0), even though exhaustive search disagreed with their as-trained routes on
  19-41% of tasks. On them, gradient routing matched exhaustive search on a
  majority of tasks far beyond J0's failure point.
- **Scope.** These are never-specialized or reset libraries, unlike J0's
  oracle-acquired SO1 libraries. The observation limits the threshold's
  generality to libraries formed under the SO1 oracle protocol; it does not
  refute J0 on its own library population.
- **Correction.** J2A's PROGRESS attribution ("as J0's threshold predicted") is
  corrected for the controls.


# SO4 verdict (2026-09-16): SO4_FAILS - the online protocol is world-dependent, not reliably learnable

Scored against `SO4_B2_RETEST_PLAN.md` (frozen eba13b0, protected) with
`SO4_AMENDMENT_1.md` (frozen 4968698, protected e9e8424), from run 69b0692:
79/79 jobs, exit 0, 22:04-00:19 UTC. The independent scorer (exit 0, harness
true, no problems) recomputes the label from every saved model;
`check_prereg.py` (58 frozen files) and `check_invalid.py` pass. All five gates
passed: G0 (`replay_seed` bitwise-neutral, reproducing SO2 stage 3 exactly),
G1 (shared prefixes equal recomputation), G2 (streams distinct), G3 (last-task
anchors), G4 (library transfer).

Terminal median NMSE per stream, and the world median:

| world | s0 | s1 | s2 | W | margin |
|---|---:|---:|---:|---:|---:|
| 6 | 2.2385 | 2.1705 | 0.2030 | 2.1705 | -0.076 |
| 7 | 0.0639 | 0.0101 | 0.0125 | **0.0125** | +3.781 |
| 8 | 0.0161 | 0.1731 | 0.0908 | 0.0908 | +5.168 |
| 9 | 0.0197 | 0.0140 | 0.0162 | **0.0162** | +5.097 |

- **Terminal clause: 2 of 4 worlds** (7 and 9), against the registered 3 of 4.
  World 8's median misses at 0.0908; world 6 fails on every stream.
- **Margin clause: 3 of 4** (worlds 7-9 at +3.78 to +5.17), which passes. World
  6's margin is NEGATIVE (-0.076): its trained library is no better than a
  from-scratch learner on held-out programs.
- **Stream sub-clause (Amendment 1):** both terminal-passing worlds are
  stream-robust (no stream above 0.10), so the amended clause did not decide
  this run.
- **Program label: SO4_FAILS.**

Registered predictions scored:
- STAGED `W <= 0.05` in at least 3/4 worlds (0.70): WRONG. It held in 2/4.
- Stream sub-clause holds in every terminal-passing world, given the terminal
  clause (0.60): MET where observable (2/2), but the terminal clause failed, so
  it did not gate the label.
- Margin `>= 0.75` in at least 3/4 worlds (0.85): MET, 3/4.
- SO4_PASSES (0.45): NOT MET.
- PLAIN fails the terminal threshold in 4/4 worlds (0.9): MET. PLAIN terminals
  are 1.894 / 1.993 / 1.880 / 2.045, with 0/64 tasks below threshold and 0/64
  export in every world.
- Median stage-3 lost count is 0 in at least 3/4 worlds (0.7): MET, 3/4 (world
  8's median is 9).

Registered consequence, stated unrelabelled: SO3's baseline pass does not
replicate on worlds 6-9, and the online-failure stop rule (the third Track-B
stop rule) stands with three blocks of evidence: SO2 (1/3 worlds), SO3's
candidates, and SO4 (2/4 worlds). The B2 statement is NOT licensed. C2 and the
program ladder's learner rungs stay closed.

What the three blocks now say jointly, as a working hypothesis rather than a
verdict: the online staged protocol acquires the rotated substrate in SOME
development worlds and not others, at every seed tried (SO2 1/3 at seed 5000,
SO3 3/3 at 6000, SO4 2/4 at 7000: 6 of 10 worlds across the three runs), and
within a world the replay stream moves terminal error by up to two orders of
magnitude (world 6: 0.203 to 2.239). World identity, not the consolidation
setting SO2-P proposed, is the dominant factor. The successor question is what
distinguishes an acquiring world from a failing one - measurable on these
artifacts before any new lifetime, since world 6 now provides three failed
streams with saved prefixes whose own stage-2 terminals (0.042-0.111) were
already poor.


# NOTE (2026-09-16) on the SO4 working hypothesis: the prefix separates streams within a world

Append-only, not a registered prediction and not a verdict. The world-quality
census (`WORLD_QUALITY_CENSUS_PLAN.md`, plan and code committed `8f0369a` before
any number; triage MIXED) sharpens the hypothesis recorded with the SO4 verdict
that "world identity dominates".

- **Pooled over 24 unchanged-protocol cells** (SO2 3, SO3 BASE 9, SO4 12),
  stage-2 terminal error correlates with stage-3 outcome at Spearman +0.669
  (permutation fraction 0.0010) and stage-2 end-of-task at +0.698, but the
  failing-versus-passing median separation is only 1.66x, short of the
  registered 2x. Hence MIXED.
- **Within the four worlds whose streams disagree** (SO3 w4, w5; SO4 w7, w8),
  where world identity is constant, the separation clears the bar: 3.07x on
  stage-1 terminal, 2.73x on stage-2 terminal, 2.41x on stage-2 end-of-task.
- In 3 of those 4 worlds the failing stream is the one with the worst prefix,
  and in all three it is stream 0 (the canonical replay seed).
- **SO4 w8 inverts it:** its best-prefix stream produced the worst stage-3
  (0.1731, 33 tasks lost) and its worst-prefix stream passed (0.0161).
- **The improvement ratio between stages carries nothing** (rho -0.043,
  permutation 0.570): the LEVEL the prefix reaches predicts, not how much it
  improved.

Refined working hypothesis: what varies between an acquiring and a failing run
is the QUALITY OF THE LIBRARY ENTERING STAGE 3, which the replay stream affects
within a world and which world identity affects across worlds. It is not a
stage-3-only phenomenon, and it is not fully explained by the prefix either -
SO4 w8 is a counterexample that any purely prefix-based account must explain.
Testing this needs its own frozen plan; the census is observational and cannot
show that improving a prefix would improve stage 3.


# NOTE (2026-09-16) on the library-quality hypothesis: route identifiability, not slot duplication

Append-only; not a registered prediction and not a verdict. The library-geometry
census (`LIBRARY_GEOMETRY_CENSUS_PLAN.md`; plan, module and tests committed
`79b1b74` before any number) returned the registered label **GEOMETRY-EXPLAINS**,
fired by ONE of its five measures.

- **What fired:** `route_margin`, the median support-MSE gap between a stage-2
  task's best and second-best hard route as a fraction of the best. Pooled
  Spearman -0.514 against stage-3 terminal error (permutation 0.0045); failing
  cells' median 1.35 versus 4.20 passing (0.32x), and 1.20 versus 14.76 within
  the mixed-outcome worlds. Sharper route identification at stage 2 goes with
  lower stage-3 error.
- **What did NOT fire:** `min_pair`, the census's registered PRIMARY measure and
  the "near-duplicate slots" hypothesis that motivated it (+0.095, permutation
  0.329, separation 1.01). Also flat: `effective_rank` (-0.028) and
  `slot_norm_spread` pooled (+0.357 but mixed-world -0.007).

So the earlier hypothesis - that a low-error library can still be a poor
vocabulary because its slots are indistinguishable - is NOT supported in the form
stated. The surviving form is narrower: what predicts stage-3 success is how
sharply the stage-2 SUPPORT DATA identifies a route, which is a property of the
library-plus-task-set pair rather than of slot geometry alone.

Recorded fragilities, which make this weaker than the label's name suggests:
- the registered w8 clause passes by 2.6% (margins s0 1.605 passed, s2 1.201
  failed, s1 1.170 failed worst), so one cell carries the label;
- `route_margin` is not comparable across task sets (the plan says so) and spans
  0.23-67.48; per run it is -0.50 / **+0.12 (wrong sign)** / -0.64;
- high margin neither guarantees success (world 6 stream 1: margin 2.55,
  stage-3 2.17) nor is necessary for it (world 9 stream 0: margin 0.87, passed);
- among the 12 lowest-error cells the ordering inverts: `route_margin` carries
  nothing (+0.014) while `effective_rank` (+0.483) and `mean_pair` (+0.448) rise.

This does not license spending a new development world band. The next test should
make the measure comparable (normalize within world, or recompute it on a common
task set) on the cells already in hand, under its own plan.


# NOTE (2026-09-16): no mechanism identified for the online world-dependence; route identifiability withdrawn as a screen

Append-only; not a registered prediction and not a verdict. This closes the
mechanism-hunting sequence that followed SO4, all of it Tier 0 on the 24 cells
already in hand.

Three censuses asked what distinguishes an acquiring run from a failing one:

| census | registered label | what it found |
|---|---|---|
| world-quality (`7cbb323`) | MIXED | stage-2 ERROR correlates pooled (rho +0.669) but separates only 1.66x; 2.4-3.1x within mixed-outcome worlds |
| library-geometry (`62301db`) | GEOMETRY-EXPLAINS | fired by `route_margin` alone (rho -0.514); the PRIMARY slot-duplication measure carried nothing (+0.095) |
| route-margin normalization (`0d01702`) | SURVIVES | Test A k=5/7 (tail 0.0453) only; the comparable `self_margin` is null and sign-flipped (+0.143, perm 0.264) |

**Every candidate mechanism fails its own strongest test:**
- **Slot duplication:** flat (+0.095, separation 1.01). Withdrawn.
- **Route identifiability:** survives only in the task-set-dependent form.
  Made comparable (`self_margin`, library-intrinsic, recovery gate 16/16
  everywhere), it is null with the opposite sign. Within-world z-scoring drops
  `route_margin` from -0.514 to -0.221, so most of the pooled effect was
  cross-world scale. **Withdrawn as a candidate screen.**
- **Prefix error:** scores 1/7 on the per-world test of which stream fails, i.e.
  worse than chance, despite its pooled within-mixed-world separation. Both
  numbers are correct and answer different questions; the separation must not be
  read as "prefix error identifies the failing stream".
- **Test A's own survival** plausibly re-detects that stream 0 (the canonical
  replay seed) is usually the failing stream, which the world-quality census had
  already established.

Refined working hypothesis, and the honest stopping point: online staged
formation of the rotated substrate is WORLD- AND STREAM-DEPENDENT WITH NO
IDENTIFIED MECHANISM. Two cells rule out any monotone account on the measures
tried (SO4 w6 s1: highest `self_margin` 0.441, fails at 2.17; SO4 w9 s2: nearly
lowest 0.225, passes at 0.016).

Consequence for planning: no development world band is justified for a prefix,
geometry or identifiability screen. Any successor must either find a
qualitatively different observable, or accept the world-dependence as the
result - which is what `paper/draft.md` now states.

# 2026-09-17 - PX7 instrument preparation, no hypothesis verdict

L0D_PREFLIGHT_PLAN.md separates artifact/ambiguity checks from the still-DRAFT
full L0d census. The original draft's monotone support-gap requirement and
teacher-assignment eligibility ceiling are not accepted as correctness gates.
A two-library/four-task structural smoke reproduces J2A exactly but has 0/4
monotone absolute gaps; this is an instrument observation, not a PX7 test.
PX7(a-c) remain working hypotheses, untested. Full preflight awaits PI execution;
see PROGRESS and reports/l0d_preflight_smoke_2026-09-17/ for bounded evidence.

# 2026-09-17 - PX7 preflight complete; inference hypotheses remain untested

L0d preflight at 4a6aa47 passes its instrument checks (12 libraries,
192 library/task pairs, 576 support measurements; independent validation and
operational logs in reports/l0d_preflight_2026-09-17/). All 96 staged pairs
select identical routes with 128, 32 and 8 examples and keep identical query
errors, all below NMSE 0.05. The 96 poor-control pairs fail at every support.
Only 39/192 pairs have the draft's proposed monotone absolute-MSE gap pattern.

This is descriptive, not a verdict on PX7(a-c). The proposed evidence reduction
has no observed hard-route commitment cost on these usable libraries at depth
three. It does not show that all inference methods are cheap or equivalent:
beam, posterior methods and full-budget OPT were not compared. The full census
remains unfrozen. Next bounded opportunity check is drafted in
L0D_AMBIGUITY_GATE_PLAN.md; no successor computation has started.

# 2026-09-17 - Sparse-evidence opportunity gate closed, no PX7 verdict

The bounded gate used STAGED5000/world 0 and the first 16 existing held-out
tasks. Exhaustive support-only ENUM selected the same route at supports 128,
4, 2 and 1 for every task, with identical query NMSE. This is a negative gate
for an evidence-size commitment opportunity on this fixed depth-three library,
not evidence that all inference mechanisms are cheap and not a PX7 result.
The larger depth/mechanism census remains unfrozen.

# 2026-09-17 - Depth-four frozen-vocabulary execution gate passes, no PX7 verdict

On STAGED5000/world 0, sixteen deterministic length-four programs were scored
with support-only exhaustive ENUM over 20,736 routes. All sixteen reached query
NMSE at most 0.05, with median 0.00872; the diagnostic mapped routes agreed on
this cell. This supports usability of the frozen vocabulary at this depth and
does not establish a learned inference mechanism, a depth-five horizon, or any
PX7(a-c) result. The full mechanism census remains unfrozen.

# 2026-09-22 - Depth-five memory gate passes; PX7 still untested

The chunked depth-five gate (run 2026-09-17 at `2db0254`, recorded 2026-09-22)
returns `MEMORY_SAFE_SEARCH`: 248,832 routes searched in 243 blocks, largest
block terminal 8,388,608 bytes against a 2,038,431,744-byte unchunked lower
bound, selected support MSE bitwise equal to direct hard execution, and a
post-hoc query NMSE of 0.01339981 passing 0.05 on the one program tested.

This is a FEASIBILITY result about an evaluator, not a hypothesis test. It
licenses no statement about PX7(a), PX7(b) or PX7(c), all of which remain
working hypotheses and untested. In particular it is not evidence for PX7(b)
("exhaustive or near-exhaustive enumeration stays cheapest wherever feasible"):
the gate measures only that enumeration FITS IN MEMORY at depth five on one
library, and compares no alternative mechanism. Nothing here is a depth-five
execution or search horizon; a horizon needs persistence or a fitted trend
(review 82), and this is a single cell.

Standing observation across the four L0d gates, recorded as a design constraint
rather than a verdict: the preflight (support 128/32/8), the sparse-evidence
gate (support 4/2/1), the depth-four execution gate and now the depth-five
memory gate have all failed to produce route ambiguity or commitment cost on a
usable frozen vocabulary. PX7(a) predicts that premature hard commitment's
excess cost grows with ambiguity and depth; this substrate has not yet yielded
the ambiguity whose effect PX7(a) is about. Per the opportunity-gate rule
(review 68), the census cannot be frozen until a pre-specified, MEASURED source
of ambiguity exists. Repeating evidence-size sweeps on this library is closed.

# Synthesis-headroom hypotheses SG1-SG4 (2026-09-22)

Recorded as WORKING HYPOTHESES, not preregistered. Each becomes a registered
prediction only inside its own frozen plan, which may revise the statement and
the threshold after its opportunity gate. Probabilities are Claude's priors at
recording time. The plan is `SYNTHESIS_OPPORTUNITY_GATE_PLAN.md` (SG0); the
reasoning behind SG3-SG4 is `notes/identifiability-sketch.txt`. Nothing here
changes any sealed result or any stop rule.

The terminology contract applies: "synthesis", "proposer" and "prior" are
earned operationally, and headroom for a proposer is not a proposer.

## SG1 - the four L0d negatives and E5's writer failure share one cause

**Statement.** Support data in this substrate overdetermines the route, so the
support-optimal route is also the query-optimal route. Commitment regret,
`NMSE_Q(r_hat(S)) - NMSE_Q(r_star(Q))`, is at the sampling-noise floor on
usable staged libraries at depths 3-4 and supports 128/8/2.

**Why it is worth registering.** If true it explains, with one fact, why
gradient route optimization matched an oracle in a 2,985,984-program space
(E5.1), why the learned writer could not pay (E5), and why four L0d gates found
no route change. If false, headroom exists and has simply never been measured.

**Probabilities.**
- (a) Median regret is within the null floor in every staged cell
  (`NO-HEADROOM`): 0.6.
- (b) Regret clears the floor somewhere and is ordered by a comparable
  identifiability statistic (`HEADROOM-LOCALIZED`): 0.2.
- (c) Regret clears the floor but tracks no measured statistic
  (`HEADROOM-UNEXPLAINED`): 0.2.
- (d) The NONSTAGED control libraries show large regret, i.e. the instrument
  discriminates at all: 0.85. If this fails the gate is uninformative.

## SG2 - near-tie disagreement is the mechanism, not support size

**Statement.** Where regret is nonzero it is carried by routes that are
evidence-equivalent on support and materially different on query, and not by
support size. Support size was already shown irrelevant (identical routes at
128/32/8 and at 4/2/1); this says the right independent variable is the
disagreement among near-ties, which no L0d gate measured.

**Probabilities.**
- (a) Conditional on SG1(b) or SG1(c), near-tie disagreement orders the cells
  better than support size does: 0.7.
- (b) It is comparable across libraries and worlds without within-cell
  normalization: 0.25. The route-margin precedent says scale-incomparability is
  the default failure, so the plan registers the normalized form as primary.

## SG3 - identifiability, not space size or depth, is the missing knob

**Statement.** Drawing support inputs from a restricted region while leaving
query inputs untouched produces evidence-equivalent routes that diverge on
query, creating measurable commitment regret where none exists today, WITHOUT
changing operators, library, depth, loss or pairing.

**Prerequisite gates before any registration** (all in the sketch): the true
route stays query-optimal; at least some routes are evidence-equivalent and
query-different; per-task difficulty, operator-usage marginals and program
description length stay within 10% across the sweep; the strong end does not
degenerate to universal ties.

**Probabilities.**
- (a) A support-restriction knob produces regret clearly above the noise floor
  at some setting: 0.65.
- (b) It does so while passing all four balance gates at first construction:
  0.3. The V5.1 confound is the expected failure mode, and it makes the sweep
  unscoreable rather than negative.
- (c) Measured identifiability, not the configured subspace dimension, is the
  coordinate in which the effect is near-linear: 0.6.

## SG4 - headroom is necessary, not sufficient, for a proposer to pay

**Statement.** Even where commitment regret is large, an amortized proposer
must still beat enumeration CHARGED OVER THE TASKS IT SERVES, per E5's
amortization rule. Headroom licenses building a proposer rung; it does not
predict that one pays.

**Probabilities.**
- (a) Conditional on regret being large somewhere, a learned proposer recovers
  at least half of it against enumeration at matched total compute: 0.25.
- (b) Exhaustive enumeration remains the cheapest way to CLOSE the headroom
  wherever it is feasible, because a proposer must be trained and enumeration
  need not be: 0.55.

## Consequence recorded in advance

Under `NO-HEADROOM` the amortized-proposer branch on this substrate is CLOSED
and PX7 is retired as UNMEASURABLE HERE - not refuted, and not deferred. The
full L0d census is then withdrawn rather than left indefinitely unfrozen. This
consequence is registered now so that a negative outcome cannot later be
softened into another deferral; eight rungs have already failed for absence of
opportunity, and the pattern is the finding.

# SG5 (2026-09-22, appended): a zero-regret substrate has two distinguishable causes

Appended to the SG1-SG4 block rather than editing it, per the append-only rule.
Working hypothesis, not a registered prediction. It exists because SG3's first
prerequisite gate - "at least some routes are evidence-equivalent and
query-different" - is measurable on the artifacts SG0 already touches, and SG0
Revision 3 now registers the sub-triage that reads it.

**Statement.** Commitment regret can be zero for two structurally different
reasons, and they license different successors. Either the near-tie sets are
trivial or their members agree on query (`SATURATED`: the route space is
functionally separated, so restricting the support input distribution cannot
create regret and SG3 is not licensed by these artifacts), or the near-tie sets
are non-trivial and disagree on query while `r_hat` still selects well
(`EVIDENTIAL`: support evidence is carrying the selection, so restricting it is
an intervention on a mechanism shown to be present).

**Probabilities.**
- (a) Conditional on `NO-HEADROOM`, the sub-triage returns `EVIDENTIAL`: 0.45.
  The J2A libraries hold 12 slots against depth-3 routes, so some functional
  near-duplication is likely; but the library-geometry census found `min_pair`
  near-duplication carried nothing, which cuts the other way.
- (b) The control libraries read `EVIDENTIAL` strongly, as the non-vacuity
  condition requires: 0.8. Their routes change constantly under support
  reduction, which is close to a definition of evidence-carried selection. If
  they do not, the statistic is broken and the sub-triage is withdrawn.
- (c) Conditional on `SATURATED`, a later identifiability generator built anyway
  would fail SG3's prerequisite gates at first construction: 0.7.

**Recorded consequence.** Under `SATURATED` the recommendation to the PI is to
bank the economics and negative-results papers rather than build the generator.
Registering it now means a negative cannot later be softened into "build it and
see", which is the deferral pattern eight failed rungs have already established.


# SG0 verdict (2026-09-22): NO-HEADROOM on the staged substrate at depths 3-4

Scored against `SYNTHESIS_OPPORTUNITY_GATE_PLAN.md` from run `229fb97`:
72 cells, exit 0, independent scorer `valid: true`, `check_prereg` and
`check_invalid` pass. Report `reports/sg0_full_v2.json`; archive
`reports/sg0_full_2026-09-22/`.

**Registered primary triage: `NO-HEADROOM`,** `k = 0` of 36 staged cells against
the registered `k <= 2`. The triage clauses were fixed before any data existed
and are byte-identical across commit `d5db30b`, verified by diff.

**SG1 outcome.** SG1(a) - "median regret within the null floor in every staged
cell (`NO-HEADROOM`)" - is SUPPORTED, at probability 0.6 as registered. The
result is stronger than the hypothesis stated: regret is not merely within the
floor but EXACTLY ZERO in 574 of 576 staged tasks, the floor is itself exactly
zero in every staged cell, and no staged task has any route within 1% of the
winner on support. SG1(b) and SG1(c) are not realised. SG1(d) - the instrument
discriminates - PASSES: control libraries give 500/576 routes differing, regret
to 0.663, and 11 of 36 cells clearing their own floor.

**SG2 is not evaluable.** It was conditional on SG1(b) or SG1(c), and neither
occurred. Near-tie disagreement orders nothing because staged near-tie sets are
all singletons.

**SG5 / sub-triage: DIRECTION is SATURATED, but the statistic needs amendment.**
Staged `j = 0` of 36 under all three readings of the Revision 3 aggregation rule,
so the direction is robust. The rule is ambiguous between them, and under the
median reading control `j` is also 0, which trips the plan's own clause that the
sub-triage is then WITHDRAWN rather than read. SG5(b) (controls read EVIDENTIAL
strongly, 0.8) therefore holds under readings B and C and fails under A. The
sub-triage is reported as a diagnostic and is NOT a registered result until its
aggregation, its uncalibrated `eps = 0.01` and its borrowed floor are amended.

**SG3 status.** Its first prerequisite gate - some routes evidence-equivalent and
query-different - FAILS on these artifacts under every reading. The
identifiability generator is NOT LICENSED by this evidence. Recorded per the
consequence registered in advance, so that a negative is not softened into
"build it and see".

**PX7 is hereby RETIRED AS UNMEASURABLE ON THIS SUBSTRATE**, not refuted.
PX7(a) prices premature hard commitment under ambiguity; commitment is never
wrong here, so the quantity it is about does not exist to be measured. PX7(b)
and PX7(c) are untested and remain so. The full L0d census is WITHDRAWN.

**Scope.** Depths 3 and 4, twelve frozen J2A libraries, worlds 0-2, supports
128/8/2, 16 held-out programs per cell. No learner, no lifetime, no new world.
Nothing here is a statement about program synthesis in general, and nothing here
reopens or closes a sealed result.


# SG0 sub-triage verdict (2026-09-22): NO-HEADROOM-SATURATED

Scored from `reports/sg0_subtriage.json` against `SG0_SUBTRIAGE_AMENDMENT.md`,
read-only over the committed `reports/sg0_full_v2.json`. Module
`row.experiments.sg0_subtriage`, 9 tests passing. Nothing re-run.

**STATUS: DIAGNOSTIC, NOT A REGISTERED RESULT.** SG0 Revision 3 was written
while the first full grid was already running, so the sub-triage is not
preregistered for this run; Amendment 1 is later still. It supports no
scientific claim and decides one research-program question, ladder decision 6.
Recorded in this ledger because it is a verdict the program will act on, not
because it has registered standing.

**Verdict: `NO-HEADROOM-SATURATED`.** Staged `j = 0` of 36 cells and 0 of 576
programs. **Not one staged program has any route within 1% of its winner on
support**, at either depth or any support size. Non-vacuity PASSES: controls
read `EVIDENTIAL` at `j = 10` of 36 cells, with 142 of 576 tie-carrying programs
and near-tie disagreement to 0.389.

Independently recomputed from the committed grid before recording: staged 0/576
non-trivial near-ties, 0 cells; control 142/576 programs, 34 cells carrying ties
and `j = 10`; staged median identifiability 53.84 against control 0.0251; `eps`
bound on staged `j` of 0, 2, 2, 4, 6, 15 of 36 at `eps` 0.01, 0.05, 0.10, 0.25,
0.50, 1.00. Every figure reproduces the module's output.

**Two precision points, recorded because they bound the reading.**
- `j = 10` is the control count under BOTH conjuncts. The 34 figure is the
  first conjunct alone (cells carrying any non-trivial near-tie) and is not `j`;
  the amendment's Result prose is corrected accordingly.
- The tightest staged case is `min identifiability = 0.0128`, so the closest
  rival anywhere in the staged arm is 1.28% worse against a 1% tolerance - a
  margin of 0.28 percentage points. The reading rests on the `eps` CURVE, not
  that point value, and the curve holds the `j <= 2` band to `eps = 0.10`, where
  the count is exactly 2 of 36 - at the edge of the band, not comfortably inside
  it. Beyond `eps = 0.10` the reading is not claimed.

**Admissibility, required because the amendment is post hoc.** The staged answer
is invariant to every part of it: 576 of 576 singleton near-tie sets leave
nothing for any aggregation rule, tolerance or floor to move, and `j = 0` under
median, per-program, or any count threshold. The only clause that could move a
count - the aggregation rule - was calibrated on the CONTROL arm alone.

**SG5 outcome.** SG5(a) (`EVIDENTIAL` conditional on `NO-HEADROOM`, registered
at 0.45) is NOT realised; the reading is `SATURATED`. SG5(b) (controls read
`EVIDENTIAL`, 0.8) HOLDS under the amended per-program rule, and failed only
under Revision 3's median aggregation - which is what the amendment repairs.
SG5(c) is untested and becomes relevant only if the generator is built anyway.

**SG3 status: first prerequisite FAILS.** There are no
evidence-equivalent-but-query-different routes on these artifacts, so
restricting the support input distribution cannot manufacture commitment
regret - evidence was never what prevented it. The identifiability generator is
NOT LICENSED by this evidence.

**Recommendation on ladder decision 6: BANK** the economics and negative-results
papers rather than build the generator. The PI decides.

**Scope.** The usable staged vocabulary at depths 3-4, twelve frozen J2A
libraries, worlds 0-2, supports 128/8/2. This is NOT a claim that no substrate
has ambiguity: the control libraries in the same grid have plenty. A substrate
built to have evidence-equivalence is a different construction, and SG3's
remaining prerequisite gates would still have to pass on it.

**Carried forward, unresolved.** The spread floor remains undefined: the
bootstrap floor is derived for regret under support resampling and was borrowed
as the scale for query-NMSE spread across near-tie members. It is DEFERRED, not
dropped, because staged near-tie sets are empty and the first conjunct fails on
its own. The scorer refuses to read the sub-triage on any future run with
non-empty staged near-tie sets until a proper floor - a bootstrap over `Q_b`
examples, matching how the regret floor is built - exists.

# SG6, closed before opening (2026-09-22): no graded vocabulary-quality axis

Appended per the append-only rule. This is the record of a rung that was
PROPOSED AND NOT OPENED, kept because a proposal killed by its own gate is
evidence about the substrate and belongs in the ledger beside the ones that ran.

**The proposal.** SG0 showed staged libraries functionally separated (median
identifiability 53.9) and controls ambiguous (0.025). The successor hypothesis
was that inference difficulty TRACKS vocabulary quality - that route ambiguity
is a symptom of immature abstraction rather than an independent problem - and
that it could be measured on artifacts already held, at Tier 0.

**The gate, run before any plan was written**
(`row.experiments.sg6_quality_gate`, `reports/sg6_quality_gate.json`,
`tests/test_sg6_quality_gate.py`): is there a graded quality axis at all?

**Result: NOT-MEASURABLE-HERE.**
- Quality is bimodal with nothing between the clusters: staged
  0.00465-0.00725, control 1.26012-1.30157. The gap is 30.2x the wider
  cluster's own spread.
- Pooled Spearman(quality, identifiability) = -0.692, which looks supportive.
- Within staged it is +0.086 and within control +0.429 - null, and the WRONG
  SIGN in both.

The pooled correlation re-detects cluster membership. With two clusters and no
gradation the effective n is 2, not 12, and a "tracks" claim is unsupportable
on these artifacts however the statistic is dressed. Identical in form to the
route-margin candidate that survived pooled and died once made comparable -
except caught before the plan, not after three withdrawals.

**Consequence.** No SG6 plan is written. The hypothesis is NOT refuted: it is
unmeasurable on the held evidence, and testing it would require a generator
with a graded vocabulary-maturity knob and its own balance gates - which is a
new substrate, not a census. Recorded so that a later reader finds the
measurement rather than the intuition, and so the hypothesis is not
re-proposed as if it were untested.


# N1 verdict (2026-09-22): ANCHORS_SUFFICE - the curriculum's ordering is not its active ingredient

Scored against `N1_ANCHOR_SUPPLY_PLAN.md` with Amendments 1-3, run `3d2f5c6`,
12 cells, exit 0, independent scorer `valid: true`, `check_prereg`,
`check_invalid` and `check_adequacy` pass. Report
`reports/n1_anchor_supply.json`; archive `reports/n1_anchor_supply_2026-09-22/`.
**DEVELOPMENT evidence on worlds 0-2. Never confirmatory**, by the ruling that
admitted these worlds.

| world | STAGED | INTERLEAVED | SHAM | NONE |
|---|---|---|---|---|
| 0 | 0.00623 | **0.00925** | 1.03669 | 0.95749 |
| 1 | 0.00514 | **0.01011** | 1.06240 | 0.90375 |
| 2 | 0.00725 | **0.00658** | 1.08676 | 0.90367 |

**Registered triage: `ANCHORS_SUFFICE`**, `INTERLEAVED < 0.05` in 3 of 3 worlds
against a registered 2 of 3. `SHAM` ratio 114.8; no world under the 0.45 guard.

The triage, its denominators, the `SHAM` sweep and its uninterpretability guard
were all registered before any cell ran, and the discrimination check measured
false-fire 0.0000 and full-effect detection 1.0000 at every `SHAM` location
swept. `SHAM` in fact landed at 1.037-1.087, inside the region where the sweep
showed the rule is sound.

**Controls, each of which could have failed:** all three `STAGED` cells
reproduce their committed J1c values bitwise; `INTERLEAVED` and `SHAM` share
pool size (24,064 examples) and minibatch draw sequence in every world; `NONE`
fails at 0.904-0.957; and the anchor-difficulty premise was measured in advance
(Amendment 2, depth-1 ARI 0.46-0.77 against depth-3 at chance).

**Finding.** The supply of easy tasks is sufficient for formation of the rotated
substrate offline at this budget, and the length ORDERING is not required. The
pool-matched sham with hard fillers is the WORST arm, worse than the 64-task
floor, so the effect is not data volume. No ordering effect is claimed:
`STAGED` beats `INTERLEAVED` in 2 worlds and loses in 1.

**Consequence for the working hypotheses.** CF6 (the first commitment must be
made where it is informed) is supported in a sharper form: informedness comes
from the PRESENCE of tasks on which routing is clustering, not from being shown
them first. The J1c mechanism statement in `AGENTS.md` - "at length 1 tasks
sharing an operation look alike, so routing is clustering" - was always about
anchors; J1c only ever tested it confounded with order, and N1 separates them.

**Scope.** Offline pooled training; worlds 0-2; one budget; the full 124-anchor
supply. Not tested: online presentation, anchor dose or proportion, length-2
anchors alone, other substrates.


# N1b working hypotheses NB1-NB3 (2026-09-22, recorded BEFORE any N1b cell ran)

Plan `N1B_ANCHOR_DOSE_PLAN.md`. Development evidence on worlds 0-2, never
confirmatory. Probabilities are Claude's priors, informed by one measurement
taken before this entry: clustering ARI on an UNTRAINED library is 0.46-0.77 at
depth 1, 0.07-0.12 at depth 2, and at chance (0.006-0.024) at depth 3.

- **NB1** `L1_ONLY` (all 60 length-1 anchors, 64 length-3 fillers) suffices,
  terminal median < 0.05 in at least 2 of 3 worlds: **0.75**.
- **NB2** `L2_ONLY` (all 64 length-2 anchors, 60 fillers) suffices: **0.35**.
  Its depth-2 clustering is 5-10x above chance but 5-10x below depth 1, so this
  is the informative cell.
- **NB3** the persistence dose threshold `k*` over `{0, 8, 32, 124}` is at most
  32: **0.5**.

The triage, denominators, persistence rule and NEAR_THRESHOLD band
`[0.03, 0.08]` are registered in the plan. Endpoints `k = 0` and `k = 124` are
N1's committed SHAM and INTERLEAVED cells, admitted because a test shows the
pools are element-for-element identical and a 32-update prefix trains to a
bitwise-identical library.


# N1b verdict (2026-09-23): L1_SUFFICES_ONLY, k* = 32 - the anchors that matter are length-1

Scored against `N1B_ANCHOR_DOSE_PLAN.md`, run `fc8a742`, 12 cells, exit 0,
independent scorer `valid: true`, prereg/invalid/adequacy pass. Report
`reports/n1b_anchor_dose.json`. Development evidence on worlds 0-2, never
confirmatory.

| arm | world 0 | world 1 | world 2 | suffices |
|---|---|---|---|---|
| `L2_ONLY` (64 length-2) | 1.1632 | 1.1161 | 1.1436 | no |
| `DOSE_8` | 1.0854 | 1.1141 | 1.0398 | no |
| `DOSE_32` | 0.0141 | 0.0076 | 0.0212 | **yes** |
| `L1_ONLY` (60 length-1) | 0.0175 | 0.0112 | 0.0067 | **yes** |
| endpoint `k=0` (N1 SHAM) | 1.0367 | 1.0624 | 1.0868 | no |
| endpoint `k=124` (N1 INTERLEAVED) | 0.0093 | 0.0101 | 0.0066 | yes |

**Registered outcomes:** LENGTH `L1_SUFFICES_ONLY`; DOSE `k* = 32`, monotone, no
near-threshold cell. Endpoints are the committed N1 cells, admitted by verified
construction identity and a bitwise-identical training prefix.

**NB1** (`L1_ONLY` suffices, 0.75): SUPPORTED, 3/3 worlds.
**NB2** (`L2_ONLY` suffices, 0.35): NOT SUPPORTED, 0/3; 1.12-1.16, no better than
no anchors, despite depth-2 clustering 5-10x above chance.
**NB3** (`k* <= 32`, 0.5): SUPPORTED, `k* = 32` exactly.

**NB4 (2026-09-23, POST-HOC, working hypothesis only).** Formation requires
length-1 anchors covering EVERY operation; roughly one per operation may
suffice. Evidence is post-hoc and confounded: every cell whose length-1 anchors
covered all 6 operations passed (6/6) and every cell covering 5 or fewer failed
(0/6), including `DOSE_8_w2` at 5 of 6; but coverage and length-1 count moved
together. Prior 0.55. To be tested by a successor that holds count fixed and
varies coverage.


# N1c working hypotheses NC1-NC4 (2026-09-23, recorded BEFORE any N1c cell ran)

Plan `N1C_ANCHOR_COVERAGE_PLAN.md`. Development evidence on worlds 0-2, never
confirmatory. Tests NB4, which was post hoc and confounded: holds length-1
anchor COUNT at 6 and varies operation COVERAGE (6 of 6 against 5 of 6), plus
one arm at 18 anchors covering 5 of 6. The excluded operation is 4 in worlds 0
and 2 and 3 in world 1, measured before launch - so at most two operations are
tested and any finding is about them.

- **NC1** `COVER6_K6` (one length-1 anchor per operation) suffices: **0.40**.
  Six anchors is fewer than N1b's failing `DOSE_8` held in total, but that arm
  never covered all six operations.
- **NC2** `COVER5_K6` fails: **0.80**.
- **NC3** `COVER5_K18` fails - count does not compensate a missing operation:
  **0.60**.
- **NC4** failing `COVER5` cells are `GLOBAL` (tasks NOT using the excluded
  operation also fail): **0.60**, on the strength of `DOSE_8_w2` failing at 1.04
  with 5 of 6 operations covered.


# N1c verdict (2026-09-23): K6_INSUFFICIENT, COUNT_COMPENSATES - NB4 refuted

Scored against `N1C_ANCHOR_COVERAGE_PLAN.md`, run `6251a17`, 9 cells, exit 0,
independent scorer `valid: true`, prereg/invalid/adequacy pass. Report
`reports/n1c_anchor_coverage.json`. Development evidence on worlds 0-2, never
confirmatory.

| arm | world 0 | world 1 | world 2 | suffices |
|---|---|---|---|---|
| `COVER6_K6` (6 length-1 anchors, all 6 operations) | 1.0446 | 1.0948 | 1.0508 | no |
| `COVER5_K6` (6 length-1 anchors, 5 operations) | 1.0792 | 1.0664 | 1.0808 | no |
| `COVER5_K18` (18 length-1 anchors, 5 operations) | 0.1991 | **0.0129** | **0.0259** | **yes** |

**Registered outcomes:** PRIMARY `K6_INSUFFICIENT`; SECONDARY
`COUNT_COMPENSATES`; descriptive split GLOBAL in all three failing six-anchor
cells, LOCAL in the one failing eighteen-anchor cell.

| `COVER5_K18` | excluded operation | tasks using it (n) | median, using | median, not using |
|---|---|---|---|---|
| world 0 | 4 | 35 | 1.1346 | 0.0252 |
| world 1 | 3 | 27 | **0.0115** | 0.0129 |
| world 2 | 4 | 23 | **0.0305** | 0.0249 |

**NB4 (post hoc, from N1b) is REFUTED.** Coverage of every operation is not
necessary: eighteen length-1 anchors covering five operations suffice in 2 of 3
worlds, and in those worlds the tasks that use the uncovered operation pass too.
N1b's 6/6-against-0/6 coverage pattern was a count effect.

**NC1** (0.40) NOT SUPPORTED. **NC2** (0.80) SUPPORTED. **NC3** (0.60) NOT
SUPPORTED. **NC4** (0.60) MIXED, split by regime: below the count threshold
failure is global; above it, the one failure is confined to tasks that need the
missing operation.

**Scope.** Two excluded operations. The count threshold is bracketed between 6
and roughly 16-18 length-1 anchors, not located.


# O1 Tier 1 expectation (2026-09-23, recorded BEFORE any O1 cell ran; exploratory, not a registered prediction)

Plan `O1_ONLINE_ANCHOR_TIER1_PLAN.md`, worlds 10-12 of development band 2. Tier 1
produces no verdict; this records Claude's expectation so the reading cannot be
retrofitted.

- **O1a** at least one order-free arm (`SHUFFLED` or `MIXED_L1`) passes in 2 of 3
  worlds, i.e. the question is LIVE: **0.5**. Offline, order did not matter
  (N1); online, early length-3 tasks arrive before any anchor has shaped the
  library, and J1 showed early uninformed commitments can lock in - though
  replay keeps training earlier tasks' codes, which pure J1 search did not.
- **O1b** `STAGED` passes in 2 of 3 of these fresh worlds: **0.55**, from its
  6-of-10 record on worlds 0-9.
- **O1c** `PLAIN` fails in every world: **0.95**.


# CORRECTION (2026-09-24, A2 claims audit): two wordings scoped, one label renamed

Audit record: `reports/claims_audit_a2_2026-09-24.md`. It classifies every
negative claim in this file, `paper/draft.md`, `README.md` and
`RESEARCH_STATUS.md` as a NECESSITY, OPPORTUNITY or DISCRIMINATION failure or a
GENUINE REFUTATION (`DESIGN_ADEQUACY.md`). No number, verdict or threshold
changes. The earlier wordings stay in place above, and this entry corrects
them.

**E6.2's headline sentence.** The entry states, in bold, "The capacity that
makes compilation correct is the capacity that makes it uneconomic." E6.2 is a
NECESSITY failure. The task never required compilation, because a definitional
macro, which pays after 7.44 uses, is a cheaper stand-in. The testbed also has
no recurring subroutine structure (PROGRESS correction of 2026-08-31). So the
sentence describes this construction and is not a law of compilation. The
licensed reading is: *on this testbed, the capacity that made compilation
correct (about 4x a library slot) made it uneconomic.*

**"Rungs failed for absence of opportunity."** This is a relabelling, not a new
result. The SG1-SG4 consequence (2026-09-22) counts rungs that "failed for
absence of opportunity". That count predates `DESIGN_ADEQUACY.md`. Under its
three gates, most of those rungs failed NECESSITY (the task did not require the
behaviour), SG6 failed DISCRIMINATION, and E9 and the premise of the
2026-08-31 loop census failed OPPORTUNITY. None of them refutes the behaviour it
studied.


# O1 Tier 1 OUTCOME (2026-09-24): LIVE. Exploratory, no verdict

Run `2e99765`, scorer valid. Report `reports/o1_online_anchor.json`. Against the
expectations recorded above before any cell ran:

- **O1a** (an order-free arm passes 2 of 3; p = 0.5): **OCCURRED**, via
  `SHUFFLED` (0.0366 / 0.473 / 0.0184). `MIXED_L1` passed 1 of 3
  (0.191 / 0.149 / 0.0358).
- **O1b** (`STAGED` passes 2 of 3; p = 0.55): **OCCURRED**
  (0.272 / 0.0269 / 0.0188).
- **O1c** (`PLAIN` fails in every world; p = 0.95): **OCCURRED**
  (2.005 / 1.923 / 1.913).

Reading, bounded by one stream per world: order is not needed online, and it is
not SUFFICIENT for reliability either. The two arms fail in different worlds.
The successor, `O2_ONLINE_ANCHOR_RELIABILITY_PLAN.md`, is DRAFTED, not
registered. None of its thresholds is a prediction until the PI freezes it.


# DECISIONS 9 AND 10 (2026-09-25), delegated by the PI to Claude, registered before any O2 cell ran

The PI delegated both decisions ("use your best judgment"). They are recorded
here, with reasons, before O2 produced any scored cell. At the time of writing
only the gates E1-E4b and a scale-16 dry run were in flight.

**Decision 9: BANK. The SG3 identifiability generator is not built.** SG0 and
its scored sub-triage found the usable staged vocabulary functionally separated,
with 0 of 576 programs carrying a near-tie, so route inference on it is never
ambiguous. A generator engineered to restrict the support distribution would
create the ambiguity it then measures. That risks failing its own NECESSITY gate
(P1, `notes/identifiability-sketch.txt`). The proposer / program-inference line
on this substrate is CLOSED, and its output is the SG0 negative, scoped as
recorded above. The online-formation line is unaffected.

**Decision 10: a conditional resolution of ladder decision 7, fixed now.**
- If O2's frozen rule labels `SHUFFLED` or `STAGED` `RELIABLE` (`k >= 19` of
  21), stop rule 2's online-learnability gate counts as MET for that protocol,
  and L1-L8 reopen with claims scoped to it.
- If neither is `RELIABLE` (INTERMEDIATE, UNRELIABLE or FLOOR_FAILED), L1-L8
  are CLOSED.

Offline scope was considered and rejected, because it could only support
supplied-curriculum claims. Neither branch may be rewritten after O2's labels
are known.


# CORRECTIONS (2026-09-25, SPEC_AUDIT re-audit of SO4-O1): two record errors, no verdict changes

**SO4 stream spread was one order of magnitude, not two.** The SO4 entry says
the replay stream "moves terminal error by up to two orders of magnitude
(world 6: 0.203 to 2.239)". The cited values differ by 11x, one order of
magnitude, which is how PROGRESS, RESEARCH_STATUS, README and the paper already
state it. The earlier wording stays above, and this entry corrects it.

**N1's `NONE` arm was a fresh run, not the published baseline.** N1 Amendment 1
registered `NONE` as the published J1c non-staged baseline, "unchanged", with a
non-vacuity referent of 0.92-0.97. The runner instead re-trained it on N1's own
stream, and it scored 0.9575 / 0.9037 / 0.9037 against J1c's published
0.9608 / 0.9542 / 0.9187. Two of three worlds fall below the registered
referent's 0.92 lower end. The scorer checked only `NONE > 0.05`, and the N1
records called it "matching the published floor". The `ANCHORS_SUFFICE` verdict
is unaffected: `NONE` fails the 0.05 threshold by ~18x in every world, and the
verdict rests on `INTERLEAVED` against `SHAM`. What changes is the description:
`NONE` is a same-construction re-run whose values sit near, not on, the
published ones.


# O2 VERDICT (2026-09-26): ORDER_FREE_UNRELIABLE. STAGED and MIXED_L1 are also UNRELIABLE

Plan `O2_ONLINE_ANCHOR_RELIABILITY_PLAN.md`, frozen `b3c1c85`. Run `053da52`,
70 cells, exit 0, finished 2026-09-26 03:04Z. Independent scorer
`score_o2_online_reliability` returns `valid: true` with no problems.
`check_prereg`, `check_invalid` and `check_adequacy` pass. Gates E1-E5 passed
before launch, and E1/E2 reproduce O1's world-12 cells bitwise. Report
`reports/o2_online_reliability.json`; archive
`reports/o2_online_reliability_20260926/`. Development band 2, worlds 13-19.
DEVELOPMENT evidence, never confirmatory.

Passing cells out of 21 (terminal median < 0.05):
- `SHUFFLED`: **9**, labelled `UNRELIABLE`. This is the primary label,
  `ORDER_FREE_UNRELIABLE`.
- `STAGED`: **12**, `UNRELIABLE`.
- `MIXED_L1`: **4**, `UNRELIABLE`.
- `PLAIN`: 0 of 7, so the floor holds.

No cell was non-finite. The per-world difference d_w (`SHUFFLED` minus
`STAGED` passing streams) sums to -3 (descriptive).

| world | `SHUFFLED` s0 / s1 / s2 | `STAGED` s0 / s1 / s2 | `MIXED_L1` s0 / s1 / s2 | `PLAIN` s0 |
|---|---|---|---|---:|
| 13 | **0.049** / **0.026** / 0.172 | 0.163 / **0.025** / **0.020** | **0.048** / 0.073 / 0.891 | 1.95 |
| 14 | 2.00 / **0.027** / 0.306 | 0.183 / 2.39 / 2.03 | 1.31 / 0.857 / 0.702 | 1.96 |
| 15 | **0.026** / 0.076 / 0.118 | **0.036** / 0.143 / **0.028** | **0.044** / 0.353 / 0.116 | 1.88 |
| 16 | 0.061 / **0.040** / **0.045** | 0.077 / 2.25 / 0.136 | 0.056 / 1.81 / **0.034** | 1.98 |
| 17 | 0.227 / **0.022** / **0.042** | **0.027** / **0.041** / **0.012** | 0.093 / 0.064 / 1.06 | 1.85 |
| 18 | 0.151 / 0.069 / 0.149 | **0.023** / **0.025** / **0.016** | 0.184 / 2.04 / 1.02 | 1.93 |
| 19 | 0.185 / 0.449 / **0.036** | 0.059 / **0.038** / **0.027** | **0.027** / 1.65 / 0.481 | 1.92 |

**Reading.** Neither order-free supply nor the staged curriculum forms the
rotated substrate reliably online at this budget. `STAGED`'s 12/21 (0.57)
reproduces its historical cell rate (14/24 = 0.583) on fresh worlds almost
exactly. So O1's LIVE result reflected a one-stream draw from the same
unreliable regime, not an order-free advantage. The two arms fail differently,
which is descriptive only:
- `SHUFFLED` rarely collapses (one cell above 1.0) and mostly misses narrowly
  (8 of its 12 failures lie in 0.05-0.2). Its canonical tasks are fitted
  late: canonical end-of-task medians are 0.06-2.0, against terminal
  0.02-0.45.
- `STAGED` collapses three times (world 14 streams 1-2, world 16 stream 1) and
  otherwise passes.
- `MIXED_L1` is clearly worse (6 collapses). Online, unlike offline (N1b),
  length-2 tasks matter.

**Decision 10 applied, as registered before O2 ran:** neither `SHUFFLED` nor
`STAGED` is `RELIABLE`, so the ladder's learner rungs L1-L8 are CLOSED.
**Next, as registered:** the O2F anchor-timing census (plan registered
2026-09-25 20:58Z at 0/70 cells, sha256 2a85c6f4...d347) runs because the
primary label is not `ORDER_FREE_RELIABLE`.


# O2F RESULT (2026-09-26): INCONCLUSIVE (6 of 9 informative groups favor early dose)

Plan `O2F_ANCHOR_TIMING_CENSUS_PLAN.md`, registered 2026-09-25 20:58Z while O2
stood at 0 of 70 cells; plan sha256 `2a85c6f4...d347`, which verifies. Scorer
`score_o2f_anchor_timing` (committed `8f495c1` before it ran). Report
`reports/o2f_anchor_timing.json`.
- The predictor file's RAW-byte sha256 still equals the registered
  `3a2f1a0f...1b18`. Its mtime is 20:58:44Z, before O2's first cell finished
  (~22:04Z).
- The scorer prints a CRLF-normalised hash (`8b4771ff...`) of the same content.
  The file was written with CRLF, so the two conventions differ. The recorded
  numbers are unaffected.
- The predictors re-derive from the registered order seeds exactly.

Result: 9 informative (arm, world) groups, 6 with the passing streams having
more early length-1 anchors (fraction 0.67). That lies between `NO_TIMING_EFFECT`
(<= 0.60) and `EARLY_DOSE_PREDICTS` (>= 0.85), so the label is `INCONCLUSIVE`.
Five groups were uninformative because all three streams failed: four
`MIXED_L1` worlds and `SHUFFLED` world 18. There, the world, not the stream,
decided the outcome.

Reading, bounded by the registered power: a STRONG timing effect (+1 log-odds
per early anchor, detected 86% of the time) is unlikely. A moderate one is not
excluded. Early anchor dose is not the lever that would make order-free
formation reliable.


# O2C OUTCOME (2026-09-26): consolidation RESCUES the order-free online learner (Tier 1, exploratory, no verdict)

Plan `O2C_CONSOLIDATION_OPPORTUNITY_PLAN.md`, frozen `cee05a3`. Runner and
scorer `1fd930d`. 42 cells, exit 0. The independent scorer returns
`valid: true`. `check_prereg` and `check_invalid` pass. Report
`reports/o2c_consolidation.json`; archive `reports/o2c_consolidation_20260926/`.
Gates:
- G0: reloading all 21 O2 `SHUFFLED` terminals reproduced their per-task
  terminals exactly.
- G1: the reconstructed replay buffer equalled a spy on a real lifetime
  item-for-item (752 items, streams 0 and 1).
- G2: every consolidated library changed.

Each consolidation arm starts from O2's `SHUFFLED` terminal and applies 8,192
further updates (a third of the stream's budget):
- `ORACLE_DATA` draws them from ALL stream training data. It is the ceiling,
  and an online learner does not retain this data.
- `REPLAY_ONLY` draws them from the end-of-stream replay buffer only, 4
  examples per task, which IS retained.

| arm | near-misses rescued (of 8) | passing broken (of 9) | pass of 21 | label |
|---|---|---|---|---|
| `ORACLE_DATA` | **8** | 0 | **20** | `RESCUES` |
| `REPLAY_ONLY` | **5** | 0 | **15** | `RESCUES` |

| cell | O2 terminal | + ORACLE_DATA | + REPLAY_ONLY |
|---|---:|---:|---:|
| w13 s0 | 0.049 | 0.023 | 0.034 |
| w13 s1 | 0.026 | 0.029 | 0.015 |
| w13 s2 | 0.172 | 0.021 | 0.043 |
| w14 s0 | 2.003 | 1.456 | 2.156 |
| w14 s1 | 0.027 | 0.029 | 0.029 |
| w14 s2 | 0.306 | 0.029 | 0.043 |
| w15 s0 | 0.026 | 0.021 | 0.018 |
| w15 s1 | 0.076 | 0.026 | 0.039 |
| w15 s2 | 0.118 | 0.030 | 0.128 |
| w16 s0 | 0.061 | 0.026 | 0.036 |
| w16 s1 | 0.040 | 0.026 | 0.023 |
| w16 s2 | 0.045 | 0.022 | 0.024 |
| w17 s0 | 0.227 | 0.050 | 0.064 |
| w17 s1 | 0.022 | 0.017 | 0.018 |
| w17 s2 | 0.042 | 0.029 | 0.024 |
| w18 s0 | 0.151 | 0.017 | 0.169 |
| w18 s1 | 0.069 | 0.020 | 0.032 |
| w18 s2 | 0.149 | 0.021 | 0.016 |
| w19 s0 | 0.185 | 0.033 | 0.259 |
| w19 s1 | 0.449 | 0.047 | 0.405 |
| w19 s2 | 0.036 | 0.015 | 0.017 |

**Reading, exploratory.** The order-free online deficit is mostly CONVERGENCE,
not structure. With enough further training on data the learner has seen,
20 of 21 cells pass, and the only survivor is the one collapsed cell (w14 s0).
A deployable "sleep" phase, using only the 4-per-task replay buffer, recovers
most of that (9 -> 15 of 21) and breaks nothing. The ORACLE-REPLAY gap
(20 vs 15) points at RETENTION: the next lever is how much the learner keeps
for consolidation, not how the stream is ordered. The collapse is not rescued
by either arm and is a separate failure mode. Development worlds 13-19 are
re-used from O2, so this is not an independent sample. A confirmatory test of
online anchor supply + sleep consolidation needs a fresh world band, which is
a PI decision.


# O2D OUTCOME (2026-09-26): modest retention suffices; 64 examples per task reaches the all-data ceiling (Tier 1, exploratory)

Plan `O2D_SLEEP_MEMORY_DOSE_PLAN.md` frozen `7902346`; code `1912275`. 63 cells,
exit 0, independent scorer `valid: true`, G0 exact, prereg/invalid pass. Report
`reports/o2d_sleep_memory.json`; archive `reports/o2d_sleep_memory_20260926/`.

A sleep phase of 8,192 updates on a per-task reservoir of M retained examples,
applied to O2's 21 `SHUFFLED` terminals:

| retained per task | k of 21 | broken of 9 | label |
|---|---|---|---|
| 4 (lifetime replay buffer, O2C) | 15 | 0 | (O2C `RESCUES`) |
| 4 (`RES4` reservoir) | 18 | 0 | `SLEEP_MEMORY_SUFFICES` |
| 16 (`RES16`) | 18 | 0 | `SLEEP_MEMORY_SUFFICES` |
| 64 (`RES64`) | **20** | 0 | `SLEEP_MEMORY_SUFFICES` |
| 128 (all data, O2C ceiling) | 20 | 0 | - |

`M* = 4`. Reading:
- Retention closes the convergence gap: at 64 per task the sleep phase matches
  the all-data ceiling.
- At 4 per task the outcome near the threshold depends on WHICH examples are
  kept and on the sampling draw (buffer 15 vs reservoir 18; the three cells
  that differ sit at 0.04-0.17). That is variance at small memory, not evidence
  that one selection rule beats another.
- The collapsed cell (w14 s0) survives every arm (1.37-2.16). Collapse is the
  failure mode sleep does not address, and it sets the ceiling at 20/21 here.

Exploratory on re-used development worlds. It sizes, not confirms: a
confirmatory rung (online order-free anchors + a sleep phase at M = 16-64)
needs a fresh world band (PI decision 12).


# O2E OUTCOME (2026-09-26): sleep repairs every protocol's near-misses and almost never a collapse (Tier 1, exploratory)

Plan `O2E_SLEEP_OTHER_PROTOCOLS_PLAN.md` frozen `d0e771d`; code `6a01c42`. 42
cells, exit 0, independent scorer `valid: true`, G0 exact, prereg/invalid pass.
Report `reports/o2e_sleep_protocols.json`; archive
`reports/o2e_sleep_protocols_20260926/`. Sleep is O2D's `RES64` (64 retained
per task, 8,192 updates).

| arm | near rescued | passing broken | collapses rescued | k of 21 (from O2) | label |
|---|---|---|---|---|---|
| `STAGED_SLEEP` | 6/6 | 0/12 | 0/3 | 12 -> **18** | `RESCUES` |
| `MIXED_SLEEP` | 6/6 | 0/4 | 1/6 | 4 -> **13** | `RESCUES` |

**Reading across O2C-O2E, exploratory.** Online formation on this substrate
has two distinct failure modes:
- NEAR-MISSES: a library that is nearly formed but under-converged. A sleep
  phase on retained examples repairs these in every protocol, and it broke no
  passing cell in any arm.
- COLLAPSES (terminal >= 1.0). Sleep rescued 1 of 10 across the three
  protocols (`SHUFFLED` 0/1, `STAGED` 0/3, `MIXED_L1` 1/6), though it lowered
  several.

After sleep, every protocol's remaining failures are its collapses. So the
protocols differ essentially in collapse rate: `SHUFFLED` 1/21, `STAGED` 3/21,
`MIXED_L1` 6/21. Order-free anchors plus sleep is the strongest candidate for a
confirmatory online rung. What causes a collapse is now the open mechanistic
question.


# O2G OUTCOME (2026-09-26): MIXED. The stage-3 onset disruption is library-determined; whether it collapses is stochastic (Tier 1, exploratory)

Plan `O2G_STAGE3_COLLAPSE_PLAN.md` frozen `9a60528`; code `94caf08`. 42
stage-3 re-runs, exit 0, independent scorer `valid: true`, prereg/invalid pass.
G0 reproduced all three O2 `STAGED` collapses BITWISE (library sha and per-task
terminal) from the saved stage-2 libraries. Report
`reports/o2g_stage3_collapse.json`; archive
`reports/o2g_stage3_collapse_20260926/`.

Re-running stage 3 from the same stage-2 library with two fresh replay seeds:
- The 3 libraries that collapsed in O2: **3 of 6** re-runs collapse again, 3
  recover.
  - w14 s1: 2.20, 0.11
  - w14 s2: 0.67, 0.25
  - w16 s1: 1.72, 2.02
- The 18 that did not collapse: **1 of 36** re-runs collapses (w13 s0).

The registered rule (`SYSTEMATIC` needs >= 5/6, `STOCHASTIC` <= 2/6) gives
`MIXED`.

**What the early signature says** (descriptive, in-sample). The stage-3
first-16 end-of-task median exceeds 1.0 in ALL 6 re-runs from the collapse
libraries, and in only 3 of 36 from the others (both w13 s0 seeds and one
w16 s2). All 4 collapses among the 42 re-runs carry it. So the ONSET
DISRUPTION is a property of the library entering stage 3; about half of
disrupted onsets then collapse, and the rest recover. That is the profile of a
mechanism an online learner could exploit: monitor its own early stage-3 error,
and on disruption roll back to the stage-2 library and retry. Here the trigger
never missed a collapse, and a retry succeeds about half the time. This is a
candidate for its own registered test on fresh worlds, not a result.


# O3 expectation (2026-09-26, recorded while O3 stood at 0 of 70 cells; exploratory forecast, not a registered prediction)

O3 was launched at `480b8ac`, and these forecasts were written before any cell
finished. This text's sha256 was timestamped in the OptMem working log, because
no commit is possible mid-run. It is committed after the run.

- **O3a** The primary is `WAKE_SLEEP_RELIABLE` (`k_SLEEP >= 19` of 21): **0.55**.
  O2D reached 20/21 on O2's worlds, but the setting was chosen there, so I
  expect shrinkage. Collapses (~1 in 21 for this protocol) and one or two
  near-misses that sleep does not fully close could each cost the bar.
- **O3b** `k_SLEEP >= 17`: **0.85**.
- **O3c** The contrast is `PHASE_MATTERS`: **0.30**. `EQUIVALENT` or
  `INDETERMINATE`: **0.55**. `INTERLEAVED_BETTER`: **0.15**. My prior is that
  consolidation during the stream also converges the library, so it is
  unclear that the timing matters at a 3x effect size.
- **O3d** `k_SHUFFLED` (no sleep) lies in 6-12 of 21, consistent with O2's
  9/21: **0.8**.
- **O3e** `PLAIN` fails in every world: **0.97**.

(Committed after the v1 launch failed with 0 of 70 cells written, so still before any O3 data; the text above is byte-identical to the hashed version, sha256 6f42fcef...1b55.)


# O3 VERDICT (2026-09-27): WAKE_SLEEP_RELIABLE (20/21); phase contrast EQUIVALENT

Plan `O3_ONLINE_SLEEP_CONFIRMATION_PLAN.md`, frozen `5120482` (re-frozen before
any cell). Run `f4811a1` (v2 paths, after the v1 launch failed before writing a
cell; see PROGRESS 2026-09-26). 70 cells, exit 0, finished 2026-09-27 01:44Z.
Independent scorer `valid: true`, no problems. `check_prereg`,
`check_invalid` and `check_adequacy` pass. Gates E1-E4b passed, and E5 passed
with every arm. Report `reports/o3_online_sleep_v2.json`; archive
`reports/o3_online_sleep_v2_20260927/`. Development band 3, worlds 20-26.
DEVELOPMENT evidence, never confirmatory.

| arm | pass of 21 | collapses (>= 1.0) | median terminal | label |
|---|---|---|---|---|
| `SLEEP` (post-stream, 64 per task, 8,192 updates) | **20** | 1 | 0.025 | **`WAKE_SLEEP_RELIABLE`** |
| `INTERLEAVED` (same memory and updates, during the stream) | 17 | 0 | 0.030 | `INTERMEDIATE` |
| `SHUFFLED` (no consolidation) | 8 | 1 | 0.074 | - |
| `PLAIN` (no anchors) | 0 of 7 | 7 | - | floor holds |

| world | `SHUFFLED` s0/s1/s2 | `SLEEP` s0/s1/s2 | `INTERLEAVED` s0/s1/s2 | `PLAIN` |
|---|---|---|---|---:|
| 20 | 0.103 / **0.039** / 0.248 | **0.024 / 0.025 / 0.042** | **0.017 / 0.030 / 0.013** | 1.86 |
| 21 | **0.044** / 0.378 / 0.074 | **0.013 / 0.033 / 0.031** | **0.017 / 0.039** / 0.055 | 1.99 |
| 22 | **0.024** / 2.04 / 0.069 | **0.018** / 1.42 / **0.036** | 0.058 / 0.841 / **0.029** | 1.89 |
| 23 | 0.097 / 0.088 / **0.041** | **0.034 / 0.034 / 0.030** | **0.035 / 0.035 / 0.017** | 1.80 |
| 24 | 0.400 / **0.026 / 0.029** | **0.023 / 0.017 / 0.023** | 0.090 / **0.037 / 0.034** | 1.95 |
| 25 | **0.026** / 0.131 / 0.073 | **0.031 / 0.019 / 0.015** | **0.014 / 0.021 / 0.027** | 1.89 |
| 26 | 0.100 / 0.178 / **0.030** | **0.023 / 0.033 / 0.023** | **0.022 / 0.018 / 0.041** | 2.00 |

**Phase contrast: `EQUIVALENT`.** `r = log10(M_SLEEP / M_INTERLEAVED)` is
negative in 13 of 21 cells (the registered band is 7-14), with a median of
-0.049 (|median| <= 0.10). The median sleep effect against no consolidation is
log10 -0.416, a 2.6x lower terminal error.

**What it decides, per the plan's table (RELIABLE + EQUIVALENT).** With
order-free anchors, retained memory and a consolidation budget, online formation
of the rotated substrate is RELIABLE on worlds its setting was never tuned on:
20 of 21 cells. The only failure is a collapse (w22 s1, 1.42). The evidence
does NOT separate post-stream "sleep" from spending the same updates on the same
retained memory during the stream. The claim is "retained memory plus
consolidation compute", not "sleep". Interleaved consolidation's four failures
are three near-misses (0.055-0.090) and the same hard cell (0.84), with no
collapse. Its terminal errors are distributed like sleep's.

Against the expectations recorded before any cell (sha256 6f42fcef...1b55),
every one happened:
- O3a, `RELIABLE` at p = 0.55;
- O3b, `k >= 17` at 0.85;
- O3c, `EQUIVALENT` or `INDETERMINATE` at 0.55;
- O3d, `k_SHUFFLED` in 6-12 at 0.8 (8);
- O3e, `PLAIN` fails everywhere at 0.97.

Also recorded: the no-consolidation arm's first-16 canonical end-of-task median
is 0.93-2.27. The canonical tasks are again fitted late, which is what
consolidation repairs.


# O4 SEALED VERDICT (2026-09-27): NOT_CONFIRMED (38 of 45; the registered bar was 41). FIRST CONFIRMATORY RESULT OF THE ONLINE LINE

Plan `O4_SEALED_CONFIRMATION_PLAN.md`, frozen `397aa88` before any sealed world
was generated. Sealed band 900-929 (decision 13, delegated), worlds 900-914.
Run `b3b02b8`, 105 cells, exit 0, finished 2026-09-27 09:29Z. Independent scorer
`valid: true`, no problems. `check_prereg`, `check_invalid` and
`check_adequacy` pass. Gates E1/E2 reproduced O3's committed cells bitwise,
E4b passed, and E5 (restart) passed. Report
`reports/o4_sealed_confirmation.json`; archive
`reports/o4_sealed_confirmation_20260927/`.

**Registered result:** `k_SLEEP` = **38 of 45** (rate 0.844, Clopper-Pearson
95% interval 0.705-0.935). The rule `CONFIRMED` needs >= 41, so the label is
**`NOT_CONFIRMED`**. The claim "retained memory plus consolidation compute
makes online order-free formation reliable (>= 90% of cells)" is NOT confirmed
on sealed worlds. `PLAIN` 0/15, so the floor holds. Without consolidation
(`SHUFFLED`): 16/45 (0.356, 0.219-0.512).

| sealed world | no consolidation s0/s1/s2 | with consolidation s0/s1/s2 | `PLAIN` |
|---|---|---|---:|
| 900 | 0.496 / **0.032** / 0.090 | **0.019 / 0.027 / 0.029** | 1.93 |
| 901 | 0.804 / 0.348 / **0.031** | 0.064 / **0.018 / 0.024** | 1.96 |
| 902 | 0.492 / **0.034 / 0.022** | **0.037 / 0.028 / 0.013** | 1.97 |
| 903 | 0.141 / 0.263 / **0.027** | **0.016 / 0.023 / 0.030** | 1.91 |
| 904 | 0.202 / **0.017 / 0.049** | **0.038 / 0.015 / 0.033** | 1.93 |
| 905 | **0.012** / 0.108 / **0.038** | **0.028 / 0.018 / 0.013** | 1.92 |
| 906 | 0.218 / **0.041** / 0.060 | **0.032 / 0.030 / 0.031** | 1.93 |
| 907 | **0.017 / 0.036** / 1.81 | **0.015 / 0.019 / 0.047** | 1.87 |
| 908 | 0.254 / 1.89 / 0.076 | **0.019** / 0.275 / **0.031** | 1.97 |
| 909 | 0.088 / **0.041** / 1.82 | **0.027 / 0.026** / 0.996 | 1.93 |
| 910 | 0.204 / 0.115 / 0.243 | **0.034 / 0.049 / 0.044** | 2.00 |
| 911 | 1.73 / **0.050** / 1.06 | 0.428 / **0.034** / 0.062 | 1.96 |
| 912 | 0.077 / 0.088 / 0.055 | **0.033 / 0.030 / 0.018** | 1.86 |
| 913 | 0.059 / **0.026** / 0.194 | **0.030 / 0.024 / 0.040** | 1.99 |
| 914 | **0.036** / 0.572 / 1.67 | **0.024** / 0.226 / 0.244 | 1.93 |

**Descriptive anatomy.** This is post hoc and not registered. It supports no
claim and is recorded to direct the successor.
- **Non-collapse failures:** consolidation rescued 21 of the 23 cells where
  no-consolidation failed without collapsing (terminal 0.05-1.0), a
  near-miss repair rate of 91%. It broke 0 of the 16 cells that passed without
  it. The convergence mechanism seen in O2C-O3 replicated on sealed worlds.
- **Collapses:** without consolidation, 6 of 45 sealed cells collapsed
  (>= 1.0), 13%, against 1 of 21 in O3's development worlds. Consolidation
  reduced every collapse (to 0.05-1.0) but rescued only 1 of 6. **Five of the
  seven consolidated failures are collapse cells.** The other two are
  near-misses at 0.064 and 0.226.

**Reading.**
- Consolidation's effect is large and consistent: 0.36 -> 0.84, and no cell
  was ever harmed.
- The confirmatory target, >= 90% reliability, fails because of COLLAPSE: a
  catastrophic transition that consolidation does not repair.
- On sealed worlds collapse was markedly more frequent than development
  suggested. Development worlds 13-26 gave 2 collapses in 42 `SHUFFLED`
  cells; sealed gave 6 in 45.
- O3's 20/21 was, in hindsight, a favourable draw. Pooling O3 and O4 gives
  58/66 = 0.88, still below the bar.
- The development-level claims (O3 and earlier) stand as development evidence
  and are not upgraded. Collapse, not convergence, is now the binding
  constraint on online reliability.

The plan's discrimination table had already disclosed this outcome: a protocol
whose true per-cell rate is ~0.85 is confirmed only 8-18% of the time. The
result sits exactly there.


# TIER 0 CENSUS (2026-09-27, descriptive): a collapse is mostly STALE ROUTES on a usable library

After O4, the 87 saved order-free terminals (O2 13-19, O3 20-26, O4 sealed
900-914) were examined read-only. In collapsed lifetimes, the library fits
tasks as they arrive: late canonical end-of-task 0.07-1.2, single-operation
about 0.01. Yet the terminal is near the no-anchor floor. With each terminal
library FROZEN, every canonical task's route was re-inferred by exhaustive
search (1,728 routes) on its 64 retained examples. Collapsed cells went from a
median terminal of ~1.8 to a re-routed median of **0.14** (0 of 8 passing).
Near-misses went to a median of 0.059 (16 of 46 passing), and passing cells
stayed passing (33 of 33, median 0.027). Sleep alone cannot repair this,
because it refits routes by gradient from the stale assignment at the final,
sharp routing temperature, which is J1's lock-in.

# O5 OUTCOME (2026-09-27): COLLAPSE_REPAIRED (8 of 8); every one of 87 cells passes (Tier 1, exploratory)

Plan `O5_REROUTE_SLEEP_PLAN.md`, frozen `7ec7a28` (re-frozen before any cell
after a heading fix). Code `40d6416`. 87 cells on the saved terminals, exit 0.
Independent scorer `valid: true`; prereg and invalid checks pass. G0 reloads
were exact in all three bands. Report `reports/o5_reroute_sleep.json`; archive
`reports/o5_reroute_sleep_20260927/`.

REROUTE_SLEEP proceeds in two steps:
- at the end of the stream, each stream task's route is re-inferred by
  exhaustive search on its 64 retained examples (minimal logit swap);
- then O3's sleep runs verbatim.

Results:
- **Collapses:** **8 of 8** pass (`r_C = 8`).
- **Harm:** **0** of the 78 sleep-passing cells broken.
- **Per band:** O2 21/21 (sleep 20), O3 21/21 (sleep 20), O4 45/45 (sleep 38).

| collapsed cell | terminal | + sleep | + re-route + sleep | routes changed |
|---|---:|---:|---:|---:|
| O2 w14 s0 | 2.003 | 1.386 | **0.014** | 65 |
| O3 w22 s1 | 2.040 | 1.417 | **0.014** | 93 |
| O4 907 s2 | 1.813 | 0.047 | **0.015** | 55 |
| O4 908 s1 | 1.889 | 0.275 | **0.008** | 71 |
| O4 909 s2 | 1.824 | 0.996 | **0.010** | 47 |
| O4 911 s0 | 1.732 | 0.428 | **0.016** | 48 |
| O4 911 s2 | 1.059 | 0.062 | **0.014** | 59 |
| O4 914 s2 | 1.674 | 0.244 | **0.014** | 45 |

**Search changed routes in EVERY learner.** The median was 32 of 188 routes
changed, the range 14-93. Stale routes are not specific to collapse, and they
are pervasive in online lifetimes.

**Limitation, disclosed.** The built-in equivalence check G1 (unchanged routes
must reproduce the committed SLEEP cell bitwise) never applied, because no
cell had zero route changes. The construction is O3's verified sleep step
preceded by the swap, but that bitwise check was VACUOUS here. The next rung
needs a gate that can fail.

**Status of the evidence.** EXPLORATORY. It uses re-used worlds, including the
sealed O4 worlds, and the protocol was designed AFTER seeing O4's sealed
failures. Worlds 900-914 are therefore contaminated for this protocol. A
confirmation must use untouched sealed seeds (915-929).


# O6 SEALED VERDICT (2026-09-28): CONFIRMED (45 of 45) and ATTRIBUTED (44 of 45). THE ONLINE-FORMATION LINE'S FIRST CONFIRMATORY POSITIVE

Plan `O6_SEALED_REROUTE_CONFIRMATION_PLAN.md`, frozen `666f961` before any
world in 915-929 was generated. Code `9140f90`. Sealed worlds 915-929, the
untouched half of the band allocated under decision 13. 150 cells, exit 0,
19:27Z-01:16Z.

Gates, all run before any sealed cell, all passed:
- E1: `SHUFFLED` reproduced O3 bitwise;
- E2: `SLEEP` reproduced O3 bitwise;
- E3: `REROUTE_SLEEP` reproduced O5's cell bitwise (30 routes changed);
- E3b: with the swap disabled, `REROUTE_SLEEP` equals `SLEEP` bitwise and
  differs from the swapped result;
- E4b: every sealed stream interleaves depths within its first 20 tasks.

Independent scorer `valid: true`, no problems. `check_prereg`, `check_invalid`
and `check_adequacy` pass. Report `reports/o6_sealed_reroute.json`; archive
`reports/o6_sealed_reroute_20260928/`.

**Registered results:**
- **Primary:** `k_RS` = **45 of 45** (needed 41), giving **`CONFIRMED`**.
  Terminal medians 0.0052-0.0166. `PLAIN` 0/15, so the floor holds.
- **Attribution:** `n_better` = **44 of 45** (needed 30), giving
  **`ATTRIBUTED`**. The one exception, 924 s1, has both arms passing: 0.0160
  against 0.0150. Median paired `log10(RS/SLEEP)` = -0.375, i.e. 2.4x lower.

**Descriptive:**
- `k_SLEEP` 36/45 and `k_SHUFFLED` 13/45.
- 6 of 45 wake lifetimes collapsed. Sleep alone rescued 0 of those 6.
  Re-route + sleep rescued **6 of 6**:

| sealed cell | wake terminal | + sleep | + re-route + sleep |
|---|---:|---:|---:|
| 918 s0 | 1.926 | 0.318 | **0.016** |
| 919 s1 | 1.630 | 0.369 | **0.010** |
| 920 s1 | 1.782 | 0.128 | **0.011** |
| 920 s2 | 1.824 | 1.462 | **0.012** |
| 921 s2 | 2.006 | 0.073 | **0.008** |
| 923 s1 | 1.625 | 0.116 | **0.008** |

- Routes changed per cell: median 31 of 188, range 8-73. Stale routes are
  present in every online learner, as in O5.

**Reading.** On worlds nobody had seen, an online learner reaches the rotated
substrate in every one of 45 cells. It receives an order-free stream with
single-operation anchors, retains 64 examples per task, re-infers each task's
route by exhaustive search on them at the end of the stream, then
consolidates. Collapse, which bound O4 (38/45), is repaired: it was stale
route bookkeeping on a usable library.

Named assumptions, and limits of the claim:
- single-operation tasks are present in the stream;
- 64 examples per task are retained;
- depth <= 3, so routes can be enumerated (1,728 at most);
- one substrate family, one learner, one model seed, one budget.

Exhaustive search does not scale to long programs. That is the next
constraint, not a result here.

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


# O7 TIER 0 CENSUS (2026-09-28, descriptive): scalable re-routing - local search fails, a re-heated relaxation mostly works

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


# O7 OUTCOME (2026-09-28): MATCHES_EXHAUSTIVE - gradient re-route + sleep rescues 10/10 target cells and harms 0/12 (Tier 1, exploratory)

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


# O8 TIER 0 CENSUS (2026-10-03, descriptive): staleness is an EARLY-COMMITMENT phenomenon; exhaustive re-routing binds near depth 6-7, not 4

`reports/o8_staleness_position_census.json`; 63 saved development terminals
(O2 13-19 SHUFFLED, O3 20-26 SHUFFLED and INTERLEAVED). Descriptive, no rule.

- Stale fraction by arrival tercile (SHUFFLED, pooled): 33.0% / 9.2% / 10.3%.
  Same shape in every cell. By depth: 1.1% / 13.2% / 37.3%.
- INTERLEAVED: 26.2% / 5.7% / 8.0%; median 24 stale per cell against 30.5.
- Measured all-route evaluation on 64 examples: 0.021 s (depth 3), 0.33 s
  (depth 4; 15.9x). One 188-task pass: 1.1 s at depth 3; projected ~47 s, ~9
  min, ~2 h, ~1 day at depths 4-7 (12x per depth compounding).

**Correction to the O7 NEXT and to decision 14 (recorded, not rewritten):**
"its value appears only at depth >= 4" compared route COUNTS. In wall time,
end-of-stream exhaustive re-routing is feasible through depth 5 and binds near
depth 6-7. The regime that needs a linear re-router one depth earlier is
IN-STREAM re-routing, which multiplies the cost by the number of arrivals.

**Working hypotheses for O8 (not preregistered; the O8 plan registers its rule):**
- **OB1.** In-stream exhaustive re-routing of earlier tasks after each arrival,
  with no consolidation, raises SHUFFLED's pass rate on O3's 21 cells above
  8 of 21, and leaves fewer than 10 stale routes per cell at the terminal.
- **OB2.** It does not reach the end-of-stream re-route + sleep level
  (21 of 21 on these cells, O5) without consolidation: convergence is the
  other failure mode and routing alone does not repair it (O2C).
- **OB3.** Inside INTERLEAVED, in-stream re-routing reaches the re-route + sleep
  level with no terminal batch step, i.e. 20-21 of 21.
- **OB4 (risk).** Re-routing on an immature library early in the stream could
  thrash and HARM formation (J1's early commitment); if so the harm shows as
  cells that SHUFFLED passes and the re-routed arm fails.


# O8 OUTCOME (2026-10-03): rule A PREVENTS (20 of 21), rule B IMPROVES (19 of 21) - re-deriving earlier routes during the stream replaces end-of-stream repair (Tier 1, exploratory)

Plan `O8_INSTREAM_REROUTE_PLAN.md`, frozen `b693ea2`. Code `608c4c9`. 42 new
lifetimes on development worlds 20-26 (band 3), three streams each, exit 0.
Gates passed before any cell:
- E1: `REROUTE_WAKE` with re-routing disabled reproduced O3's committed
  `SHUFFLED_w20_s0` bitwise at full scale;
- E2: `REROUTE_INTERLEAVED` disabled matched `run_interleaved` bitwise at dry
  scale, and enabled changed 566 routes and the library;
- E3: `REROUTE_WAKE` enabled changed 1,740 routes at dry scale with last-task
  anchor error 0.

The dry run of both arms and the restart test passed (the completed cell was
reused, the other ran). Independent scorer `valid: true` and agrees with the
runner. `check_invalid` and `check_adequacy` pass. `check_prereg` fails only on
the PRE-EXISTING missing `artifacts/v2_gelu_crossover/`, which no O8 input
touches (disclosed 2026-10-03, before launch). Memory reserve 2.0 GiB under the
PI's 2026-10-03 instruction ("it's ok to be low on memory"); 9.6 GiB were free
at launch (`precondition.json`). Report `reports/o8_instream_reroute.json`;
archive `reports/o8_instream_reroute_20261003/`.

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

**The three failing cells are near-misses, not collapses.** Each has at most
one stale route. Per-task error is moderate and uniform:
- `REROUTE_WAKE` w22 s0: median 0.151, 56 of 64 tasks at or above 0.05, one at
  or above 1.0;
- `REROUTE_INTERLEAVED` w24 s0: median 0.091, no task at or above 1.0;
- `REROUTE_INTERLEAVED` w26 s0: median 0.067, no task at or above 1.0.

Their references had collapsed tails instead (90th percentiles 1.7-2.0).
In-stream re-routing removed every collapse in all 42 cells. What remains is
O2C's under-converged library, the mode sleep repairs.

**Against the working hypotheses (2026-10-03, recorded before the run):**
- **OB1 REALISED.** `REROUTE_WAKE` passes 20 of 21 against 8; terminal staleness
  is 1 route in total across 21 cells, against a median 30.5 per cell.
- **OB2 NOT REALISED.** Prediction: without consolidation the arm would fall
  short of the re-route + sleep level. It reached 20 of 21 at a median 1.15x
  O5's re-route + sleep terminal, with no sleep step at all. Convergence was
  not the binding failure on these cells; stale routes were.
- **OB3 NOT REALISED.** Prediction: 20-21 of 21 inside `INTERLEAVED`. It reached
  19 (`IMPROVES`, not `REACHES_CEILING`). Adding interleaved consolidation to
  in-stream re-routing did not beat re-routing alone (19 against 20).
- **OB4 NOT REALISED.** No thrashing harm: `h` = 1 and `h_B` = 1, under the
  registered 3. The heaviest re-routing cell (w21 s1, 1,373 route changes, a
  WORSE end-of-task median than its reference, 1.84 against 1.45) still ended
  at 0.009 against 0.378.

**Reading.** Staleness is a CAUSE of online-formation failure, not only a
symptom. A wake-only learner that keeps every earlier task's assignment
current against its current parts forms the rotated substrate in 20 of 21
development cells with no batch phase. It also tracks better during the stream:
end-of-task median 0.124 against 0.623, better in 17 of 21 cells.

**Status.** EXPLORATORY, Tier 1, design evidence only, on worlds already
carried by O3, O5 and O7. Depth 3, exhaustive re-routing after every arrival,
64 retained examples per task. The fully online protocol is not confirmed
until a sealed block on a new band runs it.


# O9 SEALED VERDICT (2026-10-04): NOT_CONFIRMED (37 of 45; the registered bar was 41) and ATTRIBUTED (38 of 45). In-stream re-routing removes collapse but leaves near-misses without consolidation

Plan `O9_SEALED_ONLINE_PLAN.md`, frozen `0b9df24` before any world in 930-959
was generated; hash protected `ecab2e5`. Code `0d8d05b`. Sealed worlds
930-944, three streams; 945-959 stay sealed and unused. 150 cells, exit 0
(00:46-07:17Z). Before the band was opened:
- E5: dry run of every arm on development world 27, interrupted after one cell
  and relaunched; the cell was reused, the rest ran, exit 0;
- E1: `SHUFFLED` reproduced O3's `SHUFFLED_w20_s0` bitwise;
- E2: `REROUTE_WAKE` reproduced O8's `REROUTE_WAKE_w20_s0` bitwise (239
  routes changed);
- E3: `REROUTE_SLEEP` reproduced O5's `O3_w20_s0` bitwise (30 routes changed);
- E4b: every sealed stream interleaves depths in its first 20 tasks.

Independent scorer `valid: true`, labels agree with the runner, E4 (distinct
`SHUFFLED` libraries per world) holds. `check_prereg` (with the one
acknowledged-absent V2 path, `66ca78e`), `check_invalid` and `check_adequacy`
pass. Reserve 2.0 GiB under the PI's 2026-10-03 instruction; 9.2 GiB free at
launch. Report `reports/o9_sealed_online.json`; archive
`reports/o9_sealed_online_20261004/`.

| arm (construction) | cells passing (`< 0.05`) of 45 | median terminal | collapses (`>= 1.0`) |
|---|---:|---:|---:|
| `REROUTE_WAKE`: wake + in-stream re-route of earlier tasks, no sleep (primary) | **37** | 0.0143 | 0 |
| `SHUFFLED`: wake alone (refusal arm) | 21 | 0.0623 | 5 |
| `REROUTE_SLEEP`: O6's end-of-stream re-route + sleep (descriptive) | 45 | 0.0105 | 0 |
| `PLAIN`: no anchors (floor, 15 cells) | 0 of 15 | ~1.9 | 15 |

**Primary: `NOT_CONFIRMED`.** `k_RW` = 37 of 45 (0.82) against 41. The floor
held (`PLAIN` 0 of 15).

**Attribution: `ATTRIBUTED`.** `REROUTE_WAKE` ended strictly below the same
stream's wake-alone terminal in 38 of 45 paired cells (30 needed). It rescued
18 of the 24 cells wake alone failed, and failed 2 cells wake alone passed.

**Every failure is a near-miss, and the end-of-stream protocol passes all of
those streams.** The 8 failing cells lie at 0.051-0.232, with at most one task
of 64 at or above 1.0. On the same streams, `REROUTE_SLEEP` (applied to the
wake-alone terminal) lies at 0.009-0.014:

| cell | `REROUTE_WAKE` | `SHUFFLED` | `REROUTE_SLEEP` | tasks `>= 0.05` / `>= 1.0` of 64 | routes changed |
|---|---:|---:|---:|---:|---:|
| 931 s0 | 0.088 | 0.573 | 0.014 | 58 / 0 | 498 |
| 931 s2 | 0.127 | 0.034 | 0.009 | 56 / 1 | 605 |
| 932 s2 | 0.232 | 0.178 | 0.012 | 63 / 0 | 1,884 |
| 937 s1 | 0.117 | 0.073 | 0.009 | 61 / 1 | 249 |
| 937 s2 | 0.094 | 0.350 | 0.009 | 63 / 0 | 464 |
| 938 s1 | 0.051 | 0.022 | 0.012 | 33 / 0 | 727 |
| 938 s2 | 0.211 | 0.089 | 0.011 | 64 / 1 | 227 |
| 944 s2 | 0.079 | 0.071 | 0.013 | 56 / 1 | 598 |

Descriptive: `REROUTE_WAKE` ends below `REROUTE_SLEEP` in 13 of 45 cells, at a
median per-cell ratio of 1.26x (O8 development: 5 of 21, 1.15x). Terminal
stale routes: 6 in total across 45 cells. In-stream re-routing cost a median
132 s of a 725 s cell.

**Reading.**
1. Stale early commitments are confirmed as a CAUSE of online-formation
   failure: re-deriving them during the stream improves on wake alone in 38 of
   45 sealed cells and removes every collapse (0 against 5).
2. Prevention alone is not reliable at the registered bar. With no
   consolidation, 8 of 45 cells end as under-converged near-misses. Sleep
   repairs exactly that mode (O2C, O4), and the end-of-stream protocol on the
   same streams' wake-alone terminals reached 45 of 45, replicating O6's 45 of 45 on a second
   fresh band (descriptive here, not a registered clause).
3. The development estimate was optimistic, as the plan disclosed: 20 of 21
   (0.95) on O8's worlds against 0.82 sealed. The plan's rate table gave
   detection 0.78-0.94 at 0.952 and showed what a lower true rate would do;
   37 lies well below 41, so this is not a near-miss of the rule.

**What it decides (registered branch, `NOT_CONFIRMED`):** the per-cell values
decide for residual NEAR-MISSES, not collapse, so the remedy is consolidation.
The fully online protocol needs both parts: in-stream re-routing for stale
assignments, and consolidation for convergence. O9's terminals give a cheap
next test (exploratory, on now-opened worlds): `REROUTE_WAKE` terminal +
O3's sleep without any end-of-stream re-route. A confirmatory version needs
the 15 still-sealed worlds 945-959 under a new frozen plan.


# O10 OUTCOME (2026-10-04): REPAIRS - sleep alone on the in-stream re-routing terminals rescues 8/8 near-misses and breaks 0/37 (Tier 1, exploratory)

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


# O11 SEALED VERDICT (2026-10-04): CONFIRMED (45 of 45) and ATTRIBUTED (45 of 45). WAKE + IN-STREAM RE-ROUTING + CONSOLIDATION FORMS THE SUBSTRATE RELIABLY ONLINE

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


# D1 OUTCOME (2026-10-05): TRANSFERS - the confirmed online protocol forms the substrate at depth 4 in 21/21 cells, where sleep alone collapses in 21/21 (Tier 1, exploratory)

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


# D2 OUTCOME (2026-10-05): TRANSFERS - one end-of-stream re-route pass + sleep forms the substrate at depth 5 in 21/21 cells; sleep alone and wake alone collapse in 21/21 (Tier 1, exploratory)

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


# B1 OUTCOME (2026-10-05): LEARNABLE (178/192) - branch structure and decision are both recoverable from support on a formed vocabulary; the residual is decisions on intermediate states (Tier 1, exploratory)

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


# B1g OUTCOME (2026-10-05): GRADIENT_FINDS (173/192) - wake's optimizer finds branch structure and decision on a formed vocabulary almost as well as search (Tier 1, exploratory)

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


# B1-ONLINE OUTCOME (2026-10-06): ONLINE_BRANCHES (9/9 paired, formation 9/9) - a learner forms the vocabulary and learns branch decisions online; gating protects formation (Tier 1, exploratory)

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

# C-SEAL (Tier 2, CONFIRMATORY, sealed worlds 1100-1114, 2026-10-13): `CONFIRMED` with `ROOTS_PREVENTED`; on sealed worlds, a learner whose every candidate starts as a plain step forms the vocabulary and discovers which tasks iterate without being told

Plan `B2_SEALED_CONFIRMATION_PLAN.md`, frozen `3efb101`, hash protected `3bda467` (the launch commit) before any
sealed world was generated. Run `artifacts/b2_sealed` (protocol `08c090a4`), 61 cells, pool 4, launched
2026-10-13T04:46Z, exit 0 at 16:50Z, no early stop; logs `reports/b2_sealed_20261013/`, report
`reports/b2_sealed.json`. The independent scorer `row.experiments.score_b2_sealed` recomputes every clause from the
per-task records and agrees with the runner; `check_prereg` and `check_invalid` pass.

**Gates.** The anchor rerun (`ONESTEP` on development world 57, stream 0) reproduced its committed B2-hard v2 record
exactly in all six registered fields (library hash, per-task canonical, loop and anchor NMSE, 108 decisions, rooted
operations). `GIVEN` (loop identity given) formed in **15/15** sealed cells (12 needed).

**Primary clauses (`ONESTEP`, 30 cells = 15 worlds x 2 streams):** `k_formation` **30/30** (27 needed; canonical
medians 0.0077-0.0247); wake state-weight `AUC_med` **1.000** (every cell >= 0.999; bar 0.9); recall **0.995**
(1,433/1,440; bar 0.8; every cell kept 46-48 of 48); specificity **1.000** (1,800/1,800; bar 0.95); `n_terminal`
**30/30** below 0.38 (loop medians 0.246-0.331; 27 needed). Label **`CONFIRMED`**.

**Secondary (mechanism):** rooted cells `ONESTEP` **0/30**, `ZERO` **3/15** (worlds 1100, 1109, 1110). Label
**`ROOTS_PREVENTED`** (needs `r_zero >= 2` and `r_one <= 1`).

**Reported, not registered.**
- Cost of discovery: paired `ONESTEP` stream 0 / `GIVEN` loop-median ratio, median **1.040** (development 1.06);
  `ONESTEP` at or below `GIVEN` in 7/15 cells. Arm medians, canonical 0.0131 / 0.0170 / 0.0131 and loops 0.275 / 0.304
  / 0.265 (`ONESTEP` / `ZERO` / `GIVEN`); count accuracy 0.863 / 0.854 / 0.869.
- `ZERO` formed 14/15; its one failure (world 1110, canonical 1.44, operations 1-5 of 6 rooted, 0 loops
  kept) is rooted, as the B2-hard wake census predicts (1/1; development 4/4).
- The zero start broke the WAKE vocabulary in 10/15 cells (wake canonical > 1; median 1.76), against 1/30 for the
  one-step start (median 0.114) and `GIVEN` 0.121; re-routing and sleep repaired all but the rooted collapse.
- Development predicted roots in `ZERO` far more often than the sealed worlds show them: 7/9 there, 3/15 here. The
  mechanism clause still fires (the design's null assumed both arms at 0.368), but the impostor is a minority
  outcome of the zero start on fresh worlds, not its typical one. What the zero start does typically is damage the
  wake vocabulary.

**Operational disclosure.** Wall time 12.1 h against the planned ~9.5 h: `ZERO` cells from 11:00Z took 3,300-4,270 s
(earlier cells ~2,400 s) and `GIVEN` cells 2,575-3,520 s (development 1,400-1,600 s); free memory stayed above
7 GiB at the 11:43Z check. Cells are deterministic (the anchor reproduced bitwise), so timing affects no number.

**Reading.** This is the project's first sealed confirmation of online CONTROL FLOW. On fresh worlds, starting
every depth-1 candidate at the plain one-step form, with state-reading halting that must earn its place and a
one-step data test at the end of the stream, lets the learner form the vocabulary in every cell and find which of
108 candidates need data-dependent iteration without being told, at about 4% cost on loops against being told and
none on the vocabulary. The plain start also prevents the iterated-slot impostor that the zero start produces.

**What this does not show.** One generator family (rotated residual, six operators, d = 16, K = 6), so the
generality threat stands (Track G). Planned depth is given (it narrows the search to 108 candidates); loop bodies are
one operator; halting is linear; 64 retained examples. The 30 `ONESTEP` cells are 15 worlds with two streams each.
`CONFIRMED` says formation is reliable at roughly the 0.9 level or better (the clause passes with probability 0.12 at
a true rate of 0.80), not that it never fails. Loops sit near 0.27, well above the true-predicate ceiling: the
64-example re-fit binds, not discovery.

# G0 GENERATOR CENSUS (Tier 0, worlds 70-72, 2026-10-13): `NO_CANDIDATE`; within the rotated family, the state stays nearly linear in the input under every knob, and making primitives similar enough to make inference non-trivial also removes the depth-1 clustering formation relies on

Plan `G0_GENERATOR_CENSUS_PLAN.md`, frozen `56e0d78`, hash protected `5195eac` (the run commit). 117 records (39
candidates x 3 worlds), exit 0; report `reports/g0_generator_census.json`, logs `reports/g0_generator_census_20261013/`.
The independent scorer `row.experiments.score_g0_generator_census` recomputes every statistic from the per-world
records and agrees with the runner's summary; the base candidate reproduces the baseline pre-measurement exactly
(gate); `check_prereg` and `check_invalid` pass. Generator `row.general_world` g1 reproduces the current worlds
bitwise at `g = 1, m = 0` (tests on worlds 57, 70-72).

**Registered label `NO_CANDIDATE`:** no candidate passes (`moves >= 1` with depth-1 clustering and scale usable).

**S1 (held-out linear predictability of a state hyperplane from the input, k = 1; bar `<= 0.90`):** never moves.
Range 0.958-0.979 across all 39 candidates (base 0.978); the most nonlinear cells are `a = 0.7, g = 4` (0.958-0.959
at K = 6, 8, 12) and `a = 1.0, g = 2` (0.962-0.966). At k = 3 the strongest reach 0.936 (base 0.980). Labels are
balanced (minority fraction 0.47-0.49), so this is not a majority-class artefact. Scale stays sane everywhere (output
variance 1.02-1.37, norm ratio at most 1.45).

**S2 (teacher runner-up NMSE; band `[0.01, 0.5]`):** moves only with the shared rotation `m`. At `m = 0` it stays at
1.56-1.67 for every alpha, gain and K (K = 12: 1.56): with independent rotations no wrong program comes near a right
one. With `m`: 0.60-0.65 at `m = 2`, 0.20-0.27 at `m = 4`, 0.06-0.14 at `m = 8`, 0.02-0.10 at `m = 16` (in band from
`m = 4`).

**S3 (depth-1 ARI on an untrained library; bar `>= 0.30` in every world):** the same `m` that moves S2 removes it.
Per-world minima 0.11-0.14 at `m = 2`, 0.03-0.04 at `m = 4`, about 0 at `m >= 8`, against 0.38-0.47 at `m = 0` (base
0.41). K = 8 and 12 lower the best world (0.96 to 0.65-0.74) but keep every world above 0.37.

**Reading.**
- The near-linearity that closed B1-mid is a property of the operator FAMILY, not of its parameters: an identity skip
  plus a bounded residual followed by an orthogonal map stays close to an orthogonal map for residual scale up to 1.5
  and hidden gain up to 4. Since the learner's operators are the same family, a world in which mid-state decisions are
  necessary needs a different operator family for teacher AND learner, which the program's "the learner does not
  change" rule excludes.
- Route-inference difficulty and depth-1 clustering are COUPLED through operator similarity in this family: the
  similarity that lets a wrong program nearly fit a depth-3 task also makes single-operation tasks indistinguishable
  to an untrained library. A world harder for inference is, by N1's premise, a world harder to form a vocabulary in.
  Whether formation actually needs that premise above 0.30 has never been tested: the 0.30 bar was a judgement (the
  plan says so), and the formation results so far all sat at 0.41-0.96.
- More primitives (K = 12) change almost nothing that matters here and cost 2.5x per update (19.5 s against 7.8 s per
  200 updates).

**What this does not show.** Teacher worlds and an untrained library only; no formation was measured. The grid and
the polar-factor construction of `m` are design choices. Three development worlds.

# G1 FORMATION PROBE (Tier 1, EXPLORATORY, worlds 70-72, 2026-10-13): `FORMS`; online formation survives the shared-rotation world that G0 refused, and route inference on the formed vocabulary stays non-trivial

Plan `G1_FORMATION_PROBE_PLAN.md`, frozen `c51b967`, hash protected `a742d88` (the run commit). 18 cells, exit 0;
report `reports/g1_formation_probe.json`, logs and scorer output `reports/g1_formation_probe_20261013/`. Gates E1 (at
`m = 0` the rebound stream construction reproduces the committed SHUFFLED streams bitwise, worlds 70 and 20) and E2
(at `m = 4` it differs) passed; the independent scorer `row.experiments.score_g1_formation_probe` recomputes the
reading from the durable cells and agrees; `check_prereg` and `check_invalid` pass. EXPLORATORY: one stream per world,
no verdict.

**Reading `FORMS` (3 of 3 anchored worlds).** The confirmed fully online pipeline (O11: wake with in-stream re-routing,
then sleep), terminal median on the 64 canonical tasks:

| | world 70 | world 71 | world 72 |
|---|---|---|---|
| `RW_SLEEP`, `m = 0` (anchor) | 0.0091 | 0.0122 | 0.0094 |
| `RW_SLEEP`, `m = 4` | 0.0132 | 0.0299 | 0.0102 |
| `REROUTE_WAKE` (no sleep), `m = 0` / `m = 4` | 0.0128 / 0.0741 | 0.0124 / 0.3098 | 0.0102 / 0.0502 |
| `PLAIN` (no anchors), `m = 0` / `m = 4` | 1.950 / 0.558 | 1.916 / 0.538 | 1.915 / 0.569 |

**Formed vocabularies (`RW_SLEEP`; identifiability on SG0's sample, 64 unseen depth-3 programs, all `12^3` routes on
128 support examples):**

| | `m = 0` | `m = 4` |
|---|---|---|
| depth-1 identity ARI of formed routes | 1.000 / 1.000 / 1.000 | 0.969 / 0.970 / 0.981 |
| median identifiability `(second - best) / best` | 148 / 79 / 85 | 0.85 / 0.72 / 3.88 |
| near ties (< 0.01) of 64 | 0 / 0 / 0 | 1 / 0 / 0 |
| median runner-up support NMSE | 1.53 / 1.27 / 0.74 | 0.021 / 0.051 / 0.054 |
| search winner: median query NMSE; count < 0.05 of 64 | 0.010 / 0.013 / 0.009; 64 / 64 / 64 | 0.013 / 0.030 / 0.010; 64 / 61 / 64 |

**Reading.**
- G0's S3 bar is not a requirement. On an untrained library depth-1 tasks at `m = 4` cluster at ARI 0.03-0.04
  (G0), yet the formed vocabulary recovers operation identity at ARI 0.97-0.98 and the pipeline passes in every world.
  N1's clustering premise describes how formation STARTS on the current generator; it is not a precondition the
  pipeline needs at this point.
- Anchors are still necessary at `m = 4`. PLAIN fails in every world, though at 0.54-0.57 rather than 1.9: similar
  primitives make joint formation less hopeless, not sufficient.
- Sleep carries more of the load at `m = 4`. Wake alone fails 2 of 3 worlds (0.074, 0.31; 0.050 sits on the
  threshold), and in-stream re-routing changed 4,327-6,722 routes against 207-969 at `m = 0`: with similar operators,
  route assignments churn far more while the library forms.
- Inference on the formed vocabulary stays non-trivial. The best wrong program now comes within 2-5% NMSE
  (median 0.021-0.054) where it was 74-153% at `m = 0`, and the margin over it falls from 79-148x to 0.7-3.9x. So `m`
  does not only move G0's teacher-side statistic; the formed vocabulary inherits it. But exhaustive search on 128
  examples still finds a program that generalizes (61-64 of 64 below 0.05), with 0-1 near ties. Inference is closer,
  not yet failing: whether it binds is the question for the next census (reduced support, regret), not this probe.

**What this does not show.** One stream per world and three worlds: `FORMS` says formation is POSSIBLE on `m = 4`,
not that it is RELIABLE (O1 -> O2). One value of `m`. The reading was written after G0 and with its numbers known.
No necessity for learned inference is shown: search still succeeds. The run took 82 minutes against the 50 planned
(wake cells 1,270-1,450 s against O11's 655 s; PLAIN 370 s against 177 s) while free memory sat at 1.5 GiB until the
PI closed Edge at ~21:03Z; cells are deterministic given their construction, so timing does not touch the numbers.

# G3a INFERENCE CENSUS (Tier 0, formed vocabularies of worlds 70-72, 2026-10-13): `NO_HEADROOM`; on the formed `m = 4` vocabularies route choice is not data-limited, even from 2 examples

Plan `G3A_INFERENCE_CENSUS_PLAN.md`, frozen `92e1b68`, hash protected `ac7090e` (the run commit). 6 jobs, exit 0; report
`reports/g3a_inference_census.json`, logs and scorer output `reports/g3a_inference_census_20261013/`. Every rebuilt
vocabulary reproduced G1's recorded per-task terminal bitwise (anchor A1) and G1's formed-vocabulary diagnostics
exactly (A2). The independent scorer `row.experiments.score_g3a_inference_census` recomputes both rules from the
per-program rows and agrees; `check_prereg` and `check_invalid` pass.

**Label `NO_HEADROOM`.** Rule A (SG0's cell rule): `k_4 = 0` of 9, `k_0 = 0` of 9. Rule B: the pooled `m = 4` bind
fraction is 1/192 at support 128, 0/192 at 8, 1/192 at 2 (bar 0.10); `m = 0` is 0/192 everywhere. One inference failure
(selected route >= 0.05 while a route < 0.05 exists) among 576 `m = 4` program-supports, at support 2.

| | `m = 0` (w70 / w71 / w72) | `m = 4` |
|---|---|---|
| median identifiability, support 128 | 148 / 79 / 85 | 0.85 / 0.72 / 3.88 |
| median identifiability, support 2 | 98 / 69 / 85 | 0.79 / 0.73 / 4.31 |
| programs whose support choice differs from the hindsight choice, s = 128 / 8 / 2 (of 192) | 0 / 0 / 0 | 5 / 11 / 17 |
| programs with regret > 0, s = 128 / 8 / 2; largest regret | 0 / 0 / 0; 0 | 1 / 8 / 13; 0.020 |

**Reading.**
- The closeness G1 measured is a per-example property, not ambiguity under scarce data. Identifiability does not fall
  as support shrinks from 128 examples to 2 (`m = 4`: 0.85 -> 0.79, 0.72 -> 0.73, 3.88 -> 4.31): the best wrong program
  is wrong by a similar factor on every input, so two inputs (32 output numbers) already separate it. Where the
  support choice differs from the hindsight one, the two routes are near-equivalent on query (regret <= 0.020, within
  the bootstrap floor for all but 2 programs).
- The reason is structural and worth stating once: the world's targets are NOISELESS. With exact targets, a wrong route
  is excluded by any input on which it differs, whatever the margin, so scarce support can only bind when routes are
  near-functionally identical (near ties at 1%, here 0-1 of 64 per cell). Making operators more similar shrinks the
  margin, not the information an example carries. Learned inference on these worlds can only pay through search COST
  (route-space size; E5/E5.1 found search cost linear in depth), not through identifiability.
- So `m` moves the teacher-side runner-up NMSE (G0) and the formed vocabulary's margin (G1), but not the property that
  would make learned inference necessary. Raising `m` to 8 or 16 (step 2 of the recommendation) would shrink the margin
  further but is not expected to create data-limited ambiguity unless it produces near ties; that expectation is a
  reading, not a measurement.

**What this does not show.** Six vocabularies from a Tier 1 run (one stream per world); depth 3 only; supports 128, 8,
2; no observation noise anywhere. It says nothing about worlds with noisy targets or about search cost at depth.

# G3b NOISE CENSUS (Tier 0, formed vocabularies of worlds 70-72, 2026-10-14): `HIGH_NOISE_ONLY`; observation noise makes route choice bind on the `m = 4` vocabularies only with 2 examples and noise at least 30% of the signal

Plan `G3B_NOISE_CENSUS_PLAN.md`, frozen `3fd6a92`, hash protected `8c9f9f0` (the run commit). 6 jobs, exit 0; report
`reports/g3b_noise_census.json`, logs and scorer output `reports/g3b_noise_census_20261013/`. Anchors A1 (rebuilt
vocabularies reproduce G1 bitwise) and A3 (zero noise reproduces G3a's committed rows bitwise) held in every job; the
independent scorer `row.experiments.score_g3b_noise_census` recomputes every fraction and agrees; `check_prereg` and
`check_invalid` pass.

**Label `HIGH_NOISE_ONLY`.** No WINDOW and no BOTH cell at plausible noise (`v <= 0.1`). HIGH cells: (`v` 0.3, support 2)
and (1.0, 2). Pooled bind fraction (regret above its own bootstrap floor; 192 programs per arm):

| support 2, noise `v` | 0 | 0.01 | 0.03 | 0.1 | 0.3 | 1.0 |
|---|---|---|---|---|---|---|
| `m = 4` | 0.005 | 0.021 | 0.026 | 0.057 | **0.130** | **0.385** |
| `m = 0` | 0 | 0 | 0 | 0 | 0 | 0.057 |

At support 8 the `m = 4` fraction never exceeds 0.021 (at `v = 0.3`); at support 128 it is 0 at every noise level.
Inference failures (selected route >= 0.05 on query while one below 0.05 exists; not registered, reported): `m = 4`,
support 2: 1, 3, 4, 16, 68, 150 of 192 across the six levels; support 8: 0, 1, 2, 8, 12, 41; `m = 0`: none until
`v = 1` (14 at support 2).

**Reading.**
- Noise does expose the `m = 4` vocabularies' small margins: at every level they bind more than the `m = 0` ones, and
  with 2 examples and noise equal to the signal, 39% of programs bind (`m = 0`: 6%). The direction G1 and G3a pointed
  at is real.
- But it appears only in an extreme corner. With 8 examples, route choice stays essentially free up to noise 30% of
  the signal; with 2 examples it crosses the 10% bar only at `v = 0.3`. At `v = 0.1` the registered fraction is 0.057
  (the unregistered failure count, 16 of 192, is the strongest sign below the bar, and is noted, not read).
- Per the plan's stated consequence, Claude's reading is to CLOSE the learned-inference line in this program (decision
  21 (iii)): in this operator family, on these worlds, route choice from a formed vocabulary becomes data-limited only
  when tasks give 2 examples under noise a third the size of the signal, a world in which formation itself has never
  been shown to work. The line is not refuted elsewhere; it is unmeasurable here.

**What this does not show.** Vocabularies formed WITHOUT noise; a vocabulary formed under noise might have smaller or
larger margins. Six vocabularies, one stream each, depth 3, supports 128, 8, 2. The 10% bar and `PLAUSIBLE_V = 0.1` are
judgements. The bootstrap floor resamples the noisy support, so at high noise it is wide and the registered fraction
is conservative relative to the failure count.

# G0F OPERATOR-FORM CENSUS (Tier 0, worlds 70-72, 2026-10-13): `SELECTED` `tanh2`; a tanh map without identity skip breaks near-linearity while keeping the clustering premise and single-operator learnability

Plan `G0F_FORM_CENSUS_PLAN.md`, frozen `ff33942`, hash protected `6fcf3bb` (the run commit); decision 20 (a), the PI
answered "Sure" to the survey. 33 jobs, exit 0; report `reports/g0f_form_census.json`, logs and scorer output
`reports/g0f_form_census_20261013/`. Gate A0 held (the rotated anchor reproduces G0's S1, S2, S4 and this census's own
pre-measurement exactly); the independent scorer `row.experiments.score_g0f_form_census` recomputes every row from the
per-world records; `check_prereg` and `check_invalid` pass.

| form | S1 (k = 1) | S1 (k = 3) | depth-1 ARI per world | S4 var / norm max | S6 | passes |
|---|---|---|---|---|---|---|
| `rot0.35` (anchor) | 0.978 | 0.980 | 0.47 / 0.87 / 0.53 | 1.02 / 1.04 | 0.0005 | no (S1) |
| `tanh0.5` | 0.959 | 0.930 | 0.54 / 0.52 / 0.45 | 1.16 / 1.30 | <0.0001 | no (S1) |
| `tanh1` | 0.925 | 0.869 | 0.44 / 0.54 / 0.40 | 1.05 / 1.11 | <0.0001 | no (S1) |
| **`tanh2`** | **0.877** | 0.794 | 0.43 / 0.47 / 0.42 | 1.02 / 1.07 | <0.0001 | **yes, chosen** |
| `tanh4` | 0.842 | 0.742 | 0.40 / 0.44 / 0.39 | 1.00 / 1.06 | <0.0001 | yes |
| `gate1` | 0.888 | 0.808 | 0.50 / 0.36 / 0.62 | 1.90 / 1.70 | <0.0001 | yes |
| `gate2` | 0.840 | 0.729 | 0.49 / 0.27 / 0.42 | 3.42 / 2.86 | <0.0001 | no (S3) |
| `gate4` | 0.802 | 0.682 | 0.40 / 0.27 / 0.35 | 5.23 / 4.08 | 0.0001 | no (S3, S4) |
| `fold1` | 0.959 | 0.927 | 0.55 / 0.42 / 0.61 | 0.99 / 1.00 | <0.0001 | no (S1) |
| `fold2` | 0.942 | 0.901 | 0.31 / 0.27 / 0.58 | 0.99 / 1.00 | <0.0001 | no (S1, S3) |
| `fold4` | 0.915 | 0.880 | 0.52 / 0.47 / 0.39 | 0.98 / 1.00 | 0.0074 | no (S1) |

**Label `SELECTED`, chosen `tanh2`** (`P(z) = c_2 Q tanh(2 R z + b)`): passing `tanh2`, `tanh4`, `gate1`, ordered by
minimum depth-1 ARI (0.42, 0.39, 0.36). S2 (teacher runner-up NMSE) is 1.7-2.1 for every form, outside G0's band: none
of these forms makes inference less trivial.

**Reading.**
- Near-linearity came from the identity skip. Removing it (`tanh`) or making the step multiplicative (`gate`) moves S1
  from 0.978 to 0.80-0.89 at one step and to 0.68-0.81 at three; piecewise-linear folds, which keep a linear map on
  each cone, barely move it (0.915 at four folds).
- The move is modest. `tanh2` at 0.877 sits 0.023 below the bar; at three steps 0.794. A hyperplane on a computed state
  is still about 88% a hyperplane on the input. Whether that leaves a mid-state gate a COST worth paying is not
  measured here (G3, on a formed vocabulary).
- `tanh` keeps scale (variance 1.00-1.02, norms <= 1.07) where `gate` inflates it with gain; that is why the stronger
  gates fail S4.
- S6 did not discriminate: every form fits a single operator to <= 0.0074, so single-operator learnability says
  nothing about formation. S3's 0.30 bar was carried over from G0 although G1 had already shown formation without it
  (ARI 0.03-0.04 at `m = 4`), so the S3 failures (`gate2`, `gate4`, `fold2`) are not evidence those forms cannot form.

**What this does not show.** That a vocabulary of the `tanh` form forms online (G1 on it), that mid-state decisions pay
on it (G3), or that any confirmed rotated-family result carries over. One untrained draw per world for S3; three
worlds; the form set and strengths were design choices.

**Disclosure.** One `run.log` line (the finish of `rot0.35` world 70) is missing: three pool workers appended to the
log within one second and one write was lost. The durable cell exists, is stamped, and passes gate A0 bitwise, so no
number is affected.

# G1T TANH-FORM FORMATION PROBE (Tier 1, EXPLORATORY, worlds 70-72, 2026-10-14): `FAILS`; the vocabulary's identity forms but its operations do not fit, and the length curriculum fails too

Plan `G1T_TANH_FORMATION_PLAN.md`, frozen `536be74`, hash protected `e167c28` (the run commit); decision 20 (a), the PI
answered "sure" to adopting the `tanh2` form and building a same-form learner. 18 cells, exit 0, 58 minutes; report
`reports/g1t_tanh_formation.json`, logs, scorer output and a read-only depth diagnostic in
`reports/g1t_tanh_formation_20261014/`. Gates E1, E2, F1, L1, L2 passed; the independent scorer
`row.experiments.score_g1t_tanh_formation` recomputes the label and every reported quantity from the cell records and
agrees (`runner_agrees: true`); `check_prereg` and `check_invalid` pass. All three worlds were anchored (G1's rotated
`m = 0` `RW_SLEEP` passed in each), so the denominator is 3.

| arm (construction) | terminal median, worlds 70 / 71 / 72 | passes | seconds per cell |
|---|---|---|---|
| `RW_SLEEP` (re-routing wake, then sleep; the confirmed pipeline) | 0.422 / 0.393 / 0.388 | 0/3 | 435-438 (sleep run twice + diagnostics) |
| `SLEEP` (wake alone, then sleep) | 0.405 / 0.459 / 0.435 | 0/3 | 205-207 |
| `REROUTE_WAKE` (in-stream re-routing, no sleep) | 0.655 / 0.515 / 0.501 | 0/3 | 1,008-1,027 |
| `STAGED` (J1c length curriculum) | 0.577 / 0.491 / 0.510 | 0/3 | 747-750 |
| `SHUFFLED` (wake alone) | 0.510 / 0.726 / 0.584 | 0/3 | 787-789 |
| `PLAIN` (no anchors) | 1.672 / 1.694 / 1.666 | 0/3 | 284-285 |
| rotated `RW_SLEEP` on the same worlds (G1, paired) | 0.009 / 0.012 / 0.009 | 3/3 | |

**Label `FAILS`** (no anchored world below 0.05 with `d1_ari >= 0.8`), read with `STAGED`, which fails too: by the
plan's pre-stated branch, this learner at the rotated form's hyperparameters cannot form the `tanh` form, and the next
rung is a learner-side sizing (initial gain, learning rate) on one world, not abandonment of the form.

**Reading.**
- Identity forms; fit does not. The formed vocabulary maps the six operations to six distinct slots (`d1_ari` 1.00 /
  1.00 / 0.98; at the re-routing wake terminals 1.00 in all three, `SHUFFLED` 1.00 / 0.84 / 0.97), against 0.42-0.47
  for an untrained library. No impostor and no collapse: what fails is accuracy.
- The error is per operation and compounds with depth. Read-only diagnostic on the saved terminals
  (`depth_diagnostic.py`; its slept depth-3 medians reproduce the cell terminals exactly; five of six models, see
  PROGRESS): after sleep the median depth-1 task error is 0.13-0.16, depth 2 0.27-0.30, depth 3 0.39-0.46; at the wake
  terminals 0.19-0.27, 0.35-0.49, 0.51-0.73. The best single slot on each depth-1 task is the slot it routes to (median
  within 0.013), so routing is not the problem: no slot fits its operation. G0F's S6 fitted one same-form operator to
  <= 0.0074, but with Adam at lr 0.01 for 2,000 full-batch steps on 128 examples; the lifetime uses lr 0.001 on
  minibatches. S6 measured learnability in a regime the lifetime does not run in.
- Route choice on the formed vocabulary is no longer decisive: identifiability median 0.23-0.48 (rotated formed
  vocabularies 79-148, G3a), runner-up query NMSE 0.45-0.65, winners below 0.05 on 0 of 64 programs. With operations
  this inaccurate that is expected and says nothing yet about inference on a well-formed `tanh` vocabulary.
- The interventions keep their rotated ordering but none is enough. No anchors ~1.7; wake alone 0.51-0.73; re-routing
  or the curriculum ~0.50; sleep after either wake 0.39-0.46. On this form sleep alone is about as good as the full
  pipeline: re-routing changed 3,223-6,578 routes in-stream, and `RW_SLEEP` minus `SLEEP` is +0.017 / -0.066 / -0.047, the
  size of the world-to-world spread. Anchors are still necessary (`PLAIN` 1.67-1.69).
- Formed S1 0.924-0.932 at one step, 0.883-0.897 at three, against the `tanh2` teacher's 0.875-0.878: on THIS
  vocabulary a computed state is slightly more input-predictable than on the teacher. The vocabulary has not fitted,
  so this is not yet a reading of the form.
- Cost of each intervention (reviewer 86, priority 3; reported, not registered): in-stream re-routing adds ~29% to a
  wake lifetime (1,008-1,027 s against 787-789 s); sleep costs ~205 s, about a quarter of a wake lifetime; the length
  curriculum costs about the same as wake alone.

**What this does not show.** That the `tanh` form cannot be formed online: every arm, including the curriculum, ran at
hyperparameters tuned for the rotated form, and the failure is located in per-operation fit, which those settings
govern. One stream per world, three worlds; a formation rate is not estimated.

# G1S TANH SIZING (Tier 1, EXPLORATORY, world 70, 2026-10-15): `IMPROVES`, chosen lr 0.003 at gain 1; operations now fit (depth 1 0.025) but error still compounds with depth (depth 3 0.18)

Plan `G1S_TANH_SIZING_PLAN.md`, frozen `7069f26`, hash protected `59558e5` (the run commit); G1T's pre-stated `FAILS`
branch. 12 cells, gates S1 and S2 passed, anchor A0 passed bitwise (the baseline's wake and slept per-task terminals
equal G1T's `SHUFFLED_w70` and `SLEEP_w70`); report `reports/g1s_tanh_sizing.json`; scorer output
`reports/g1s_tanh_sizing_20261014/scorer_output.json` agrees. Every wake lifetime and every sleep ran at its set
learning rate (checked per cell). Exploratory: chooses a setting, no verdict.

| setting (lr, gain) | wake terminal | slept terminal | slept depth 1 / 2 / 3 | slept `d1_ari` |
|---|---|---|---|---|
| 0.001, 1 (G1T) | 0.510 | 0.405 | 0.131 / 0.267 / 0.405 | 1.00 |
| **0.003, 1 (chosen)** | 0.497 | **0.184** | **0.025** / 0.068 / 0.184 | 1.00 |
| 0.01, 1 | 1.049 | 1.013 | 0.199 / 0.519 / 1.013 | 0.95 |
| 0.001, 2 | 1.097 | 0.712 | 0.229 / 0.455 / 0.712 | 0.94 |
| 0.003, 2 | 0.668 | 0.294 | 0.047 / 0.130 / 0.294 | 1.00 |
| 0.01, 2 | 1.041 | 1.011 | 0.204 / 0.456 / 1.011 | 1.00 |

**Label `IMPROVES`** (chosen 0.184, in `[0.05, 0.2)`). By the plan: next is a second sizing axis on world 70 at the
chosen setting, wake updates per example and sleep length.

**Reading.**
- The learning rate was the lever for per-operation fit, with an interior optimum: at 0.003 the slept depth-1 error
  falls from 0.131 to 0.025, under the formation bar, with identity intact; at 0.01 every arm sits at ~1.0 (no better
  than no anchors) at either gain.
- Starting at the teacher's gain 2 is worse at every learning rate (0.294 against 0.184 at 0.003; 0.712 against 0.405
  at 0.001). The learner's gain-1 start, chosen by analogy with the rotated learner, was the better one.
- The gain came from SLEEP, not wake. The chosen setting's wake terminal is 0.497, essentially G1T's 0.510; sleep at the
  higher rate then takes it to 0.184 where G1T's sleep reached 0.405. So the next axis should lengthen sleep before it
  lengthens wake.
- Error still compounds: 0.025 -> 0.068 -> 0.184, about x2.7 per added step, against x2.0 then x1.5 at G1T's
  setting. A vocabulary whose operations each fit to 0.025 still misses at depth 3. Whether composition error falls
  with per-operation error (more sleep) or is a separate property of the `tanh` form (no identity skip, so each step's
  error is not damped) is what the next axis separates.
- Cost: wake ~1,000-1,120 s per cell with three in parallel; sleep ~275 s.

**What this does not show.** That the `tanh` form forms: no setting reached 0.05. One world (70, which chose the
setting and is excluded from any later probe), one stream; settings 0.003/1 and 0.003/2 are 0.11 apart, about twice
single-stream noise.

**Disclosure: the run directory was deleted before the result was recorded.** The run finished 2026-10-15 00:21Z
(exit recorded in the report, `complete: true`). By 2026-10-16 the whole untracked `artifacts/` directory had been
emptied outside these sessions (no working-log entry records it; the tracked `artifacts/INVALID_MANIFEST.md` went with
it and was restored from git). Lost: the twelve durable cell records, the saved models, and the operational logs
(`run.log`, `status.json`, `exit.json`, `gates.json`, `precondition.json`), so nothing could be archived to
`reports/g1s_tanh_sizing_20261014/` except what was rebuilt. The report itself survived in `reports/` and carries the
protocol, the gate record and every cell record. The independent scorer was therefore run on the records embedded in
the report (`reports/g1s_tanh_sizing_20261014/score_from_report.py`): its stamp and record-hash checks against
durable cells are satisfied by construction and prove nothing, while its input-hash, threshold, settings, ran-at-lr,
A0 and label checks ran unchanged and agree with the runner. A0 holding bitwise on both baseline cells is the main
evidence that the records are the run's own. The models are regenerable from committed code and seeds.

**Addendum to G1S (2026-10-17).** The PI confirmed that the `artifacts/` directory was emptied deliberately to free disk
space ("I was low on space I had to"). The disclosure above stands; no other cause is implicated.

# G1S2 TANH BUDGET (Tier 1, EXPLORATORY, world 70, 2026-10-17): `IMPROVES` (0.092 at wake u = 1, sleep 65,536); the curve flattens, and the depth-3 failure is BIMODAL: a block of tasks collapses to ~1.0 while the rest sit at 0.06-0.10

Plan `G1S2_TANH_BUDGET_PLAN.md`, frozen `914c3c9`, hash protected `11e8e1f` (the run commit); G1S's `IMPROVES` branch.
4 cells, exit 0, 70 minutes, pool 2; gates B1-B3 passed; anchor A0 passed bitwise (`WAKE_u1` equals G1S's
`WAKE_lr0.003_g1`, `SLEEP_u1` at 8,192 equals G1S's `SLEEP_lr0.003_g1`); the runner archived its own logs and cell
records to `reports/g1s2_tanh_budget_20261017/`, and the independent scorer, run on those archived cells, agrees.

| point (wake updates, sleep) | slept terminal | depth 1 / 2 / 3 | compounding (d3/d1) |
|---|---|---|---|
| u1, 8,192 (= G1S) | 0.184 | 0.025 / 0.068 / 0.184 | 7.5 |
| u1, 16,384 | 0.113 | 0.020 / 0.055 / 0.113 | 5.7 |
| u1, 32,768 | 0.099 | 0.019 / 0.049 / 0.099 | 5.2 |
| **u1, 65,536 (chosen)** | **0.092** | 0.017 / 0.045 / 0.092 | 5.6 |
| u2, 8,192-65,536 | 0.96-0.99 | 0.016-0.024 / 0.044-0.065 / 0.96-0.99 | 41-61 |

Wake terminals: u1 0.497, u2 1.075. `d1_ari` 1.00 at every slept point.

**Label `IMPROVES`** (chosen 0.092 in `[0.05, 0.1)`); `last_doubling_ratio` 0.926 (u1) and 1.013 (u2), so the curve is
NOT still falling by the plan's 10% criterion, and the plan's next step is the compounding census.

**Reading.**
- Longer sleep helps with diminishing returns: 0.184 -> 0.113 -> 0.099 -> 0.092. Doubling wake updates HURTS: the u2
  wake terminal is 1.075 and no amount of sleep repairs it.
- The median hides two modes (post hoc, from the archived per-task terminals at 65,536). u1: 44 of 64 depth-3 tasks at
  0.062-0.107, 20 at 0.71-1.06; u2: 30 at 0.058-0.103, 34 at 0.91-1.31. Depth 1 and 2 stay low in both (0.017 / 0.045). So the
  "compounding ratio" registered in the plan mixes a modest real compounding on the working tasks (0.017 -> 0.045 ->
  ~0.08) with a block of collapsed tasks. That block looks like the STALE-ROUTE collapse the rotated line found (O6:
  collapsed tasks sit at the no-anchor floor and sleep cannot repair them, A1: coherent error), and neither G1S nor
  G1S2 re-routes. This is the O2 lesson (split failures by mode before designing a fix) applied late: the registered
  compounding read was written for a unimodal error and would have sent the next rung to the wrong question.
- Even if the collapsed block were rescued, the working tasks' depth-3 error (median ~0.08) is above 0.05, so
  re-routing alone may not reach the bar; whether re-routing BEFORE sleep (O6's order) lets consolidation fit better
  is the open question.

**Deviation from the plan's stated next step, and why.** The plan's next step for this label is a "compounding census"
with teacher routes given. Because the failure is bimodal and the collapsed mode has the stale-route signature, the
cheaper and prior question is whether re-routing rescues it (the confirmed pipeline's own step, not a new knob). The PI
agreed to that order on 2026-10-17 ("Ok continue" to Claude's recommendation), with a stop rule: if re-routing does not
rescue the collapsed tasks, or a later formation probe fails on fresh worlds, the `tanh` tuning line stops.

**What this does not show.** One world, one stream. The bimodality read is post hoc.

# G1R TANH RE-ROUTE CENSUS (Tier 0, world 70, 2026-10-17): `STALE_ONLY`; every collapsed depth-3 task was a stale route (54 of 54 rescued), and with re-routing before sleep the `tanh` learner reaches 0.054-0.066, just above the 0.05 bar

Plan `G1R_TANH_REROUTE_PLAN.md`, frozen `fcf64a4`, hash protected `15d086c` (the run commit). 4 cells on G1S2's two
saved wake terminals, exit 0, 46 minutes; gates R1-R3 passed; anchor A0 passed bitwise (every reload reproduces G1S2's
wake terminal, and the no-re-route sleep reproduces G1S2's curve at all four checkpoints); the runner archived its logs
and cells to `reports/g1r_tanh_reroute_20261017/`, where the independent scorer agrees.

| cell | wake | after re-route | sleep 8k | 16k | 32k | 65k | re-route after sleep | + 8k sleep |
|---|---|---|---|---|---|---|---|---|
| `RR_SLEEP_u1` (re-route, then sleep) | 0.497 | 0.298 | 0.096 | 0.090 | 0.069 | **0.066** | | |
| `RR_SLEEP_u2` | 1.075 | 0.341 | 0.075 | 0.059 | 0.065 | 0.054 | | |
| `SLEEP_RR_u1` (sleep, then re-route) | 0.497 | | 0.184 | 0.113 | 0.099 | 0.092 | 0.086 | 0.069 |
| `SLEEP_RR_u2` | 1.075 | | 0.985 | 0.967 | 0.964 | 0.976 | 0.084 | 0.053 |

Collapsed depth-3 tasks (> 0.5): 20 (u1) and 34 (u2) after sleep alone; 0 at every checkpoint once routes are
re-derived, in either order. Routes changed: 35 / 61 when re-routing the wake terminal, 28 / 47 when re-routing the
slept model. Depth profile at the best point (`RR_SLEEP_u2`, 65k): 0.010 / 0.027 / 0.054; `d1_ari` 1.00 throughout.

**Label `STALE_ONLY`**: stale fraction 54 / 54 = 1.00 (rule `>= 0.5`), primary `RR_SLEEP_u1` best 0.0658 (not `< 0.05`).
The plan's branch for this label: "By the stop rule the `tanh` tuning line stops here, recorded as 'forms with the full
pipeline to about X, not to 0.05'". X = 0.054-0.066 on world 70.

**Reading.**
- The whole collapsed mode was stale routes, as on the rotated form (O6). With routes re-derived, no depth-3 task is
  above 0.5 at any checkpoint in any cell.
- Re-routing BEFORE sleep also improves the working mode, as O6 found: at 8k sleep, 0.096 against 0.184 for sleep alone
  (u1). The full pipeline (re-route then sleep) at G1S's own 8k sleep is already at G1S2's best 65k sleep-alone value.
- The order u1 < u2 from G1S2 reverses once routes are repaired: the u2 wake was broken by stale routes, not by its
  library, and its vocabulary is the better one (0.054). G1S2's choice of u1 was a choice among stale-route artifacts.
- The remaining gap to 0.05 is accuracy, shared by all four cells: 0.053-0.069 at the last scored point, still falling
  slowly (u1: 0.069 -> 0.066 over the last doubling).
- Lesson for the record: G1S and G1S2 SIZED A SUBSET OF THE PIPELINE (wake and sleep without re-routing), so two
  sizing rungs partly measured staleness. Size with the full confirmed pipeline.

**Discrepancy to disclose, for the PI to resolve.** The stop rule as Claude stated it to the PI on 2026-10-17 was: stop
"if re-routing doesn't rescue the collapsed tasks, or the formation test fails on fresh worlds". By that wording the
line continues to a formation test (re-routing rescued 54/54). The frozen plan's `STALE_ONLY` branch says the line
stops. The frozen plan governs the label; whether the program runs the fresh-world formation probe anyway is a program
decision put to the PI, not taken here.

**What this does not show.** One world, which has chosen every setting so far; two vocabularies; end-of-stream
re-routing only.

# G1V TANH FORMATION PROBE (Tier 1, EXPLORATORY, worlds 71-75, 2026-10-18): `FAILS` (0 of 5 below 0.05); the full pipeline lands every fresh world at 0.054-0.067, with no collapsed task and depth-1 identity 1.00 everywhere

Plan `G1V_TANH_PROBE_PLAN.md`, frozen `4ed1d3a`, hash protected `a98ef64` (the run commit). 10 cells, exit 0, about
2 h 20 min; gates V1-V3 passed; the runner archived its logs and cells to `reports/g1v_tanh_probe_20261017/`, where
the independent scorer reproduces the label (`runner_agrees: true`); `check_prereg` and `check_invalid` pass.

| world | wake terminal | routes changed | sleep 8k | 16k | 32k | **65k (registered)** | depth 1 / 2 / 3 at 65k | collapsed |
|---|---|---|---|---|---|---|---|---|
| 71 | 0.865 | 72 | 0.196 | 0.084 | 0.077 | **0.0673** | 0.014 / 0.033 / 0.067 | 0 |
| 72 | 0.710 | 41 | 0.092 | 0.061 | 0.069 | **0.0543** | 0.010 / 0.026 / 0.054 | 0 |
| 73 | 1.044 | 54 | 0.075 | 0.061 | 0.060 | **0.0576** | 0.011 / 0.030 / 0.058 | 0 |
| 74 | 1.188 | 57 | 0.091 | 0.067 | 0.058 | **0.0582** | 0.013 / 0.029 / 0.058 | 0 |
| 75 | 0.676 | 42 | 0.115 | 0.069 | 0.067 | **0.0566** | 0.012 / 0.029 / 0.057 | 0 |

**Label `FAILS`**: forming worlds 0 / 5 (rule `>= 4` FORMS, `<= 1` FAILS). `d1_ari` 1.00 in every world; `below_loose`
(< 0.1) 5 / 5. Formed S1 at depth 1 0.872-0.876, against the teacher's 0.875-0.878 (G0F).

**Reading.**
- The label is FAILS, and the plan's branch applies: the `tanh` line stops, recorded as "on fresh worlds the full
  pipeline reaches 0.054-0.067". It is a consistent near miss, not a scatter: the five worlds span 0.013, world 70's
  0.054-0.066 is inside that span, and no world is below 0.05 or above 0.07.
- The plan expected MIXED from near-threshold scatter. That did not happen: the result is a systematic accuracy
  floor just above the bar, not stream noise around it.
- Formation in the structural sense held on every fresh world. Every operation was separated (identity 1.00),
  re-routing left no collapsed task, and the vocabulary composes. What misses is accuracy: error roughly doubles per
  composition step (about 0.012 -> 0.029 -> 0.058), against the rotated pipeline's 0.009-0.03 at depth 3.
- Against G1T's construction on the paired worlds 71-72 (0.393 / 0.388), the full pipeline at these settings is about
  6-7x better.

**What this does not show.** One stream per world. Settings chosen on world 70 and not re-tuned. End-of-stream
re-routing only. Whether a longer sleep or another setting crosses 0.05 is not tested, and by the stop rule it is not
pursued.

# SY0 search-budget census (Tier 0, 2026-10-26): `OPPORTUNITY`, and a correction to the reading of E5.1

Plan `SY0_SEARCH_BUDGET_CENSUS_PLAN.md` (frozen `eb74dbb`); `reports/sy0_search_budget_census.json`. Registration order:
the world-level E5.1 report had been seen; the task-level statistic had not been computed.

| depth | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|
| U (hard at every budget, of 24) | 0.00 | 0.08 | 0.21 | 0.21 | 0.46 | 0.42 | 0.42 | 0.38 |
| solved at 2000 steps | 0.96 | 0.88 | 0.79 | 0.79 | 0.54 | 0.58 | 0.54 | 0.62 |
| budget for 75% solved | 500 | 1000 | 2000 | 2000 | >2000 | >2000 | >2000 | >2000 |

Rule: `U_deep` 0.403 >= 0.25, rise over two depths 0.123 >= 0.10, z 4.39 >= 1.645 -> **`OPPORTUNITY`**. The budget
needed for 75% solved grows at exponent >= 1.73 in depth (censored at 2000), not flat.

**Reading.**
- Correction to how E5.1 has been read since 2026-08-27 ("search does not degrade"; route optimization "matched or
  beat the oracle"): that was a statement about WORLD-LEVEL GEOMETRIC MEANS. Per task the outcome is bimodal. At depths
  7-10 about 40% of tasks are never brought within 0.15 log units of the oracle route by any of the four budgets
  (typical miss 2-2.5x the oracle's NMSE), while others beat the E0.1 oracle route by ~2x; the mean hid both. E5.1's
  registered outputs stand as registered; what changes is the summary "search does not fail here, it only costs" in
  `SYNTHESIS_CYCLE_PROPOSAL.md` and the necessity reading built on it. The search horizon of route optimization at
  <= 2000 steps is real and starts around depth 5-7.
- The label licenses the NEXT question, not the cycle: a failure of one gradient run at a fixed budget can be a local
  minimum that random restarts fix at equal compute (B1g: first restarts fail on 10/96 MID tasks). That impostor must
  be ruled out before macros are credited. The macro proxy (search at depth D-2) is optimistic, and on uniformly random
  programs subprogram recurrence is at chance (B3: best repeated pattern 6-8 uses against an alphabet-tax H* of 16.8).

**What this does not show.** One library family (E1 discrete, canonical world, d = 16), 8 programs per (world, depth),
gradient search at one learning rate, budgets up to 2000; nothing was rerun. The oracle reference is the E0.1
assignment route, which search often beats, so "hard" means worse than a known route, not worse than optimal.

# SY1 route diagnosis (Tier 0, 2026-10-26): `SEARCH_FAILURE_NOT_LOCALLY_REPAIRABLE` (65% repairable, bar 75%)

Plan `SY1_ROUTE_DIAGNOSIS_PLAN.md`; `reports/sy1_route_diagnosis.json`. Libraries: E1 discrete lifetimes rebuilt from
committed code; gate R0 reproduced all 192 cached E5.1 routes and NMSEs.

| depth | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|
| hard (SY0) | 2 | 5 | 5 | 11 | 10 | 10 | 9 |
| of which search failures | 2 | 5 | 5 | 11 | 10 | 10 | 9 |
| hard solved by polish | 2 | 4 | 2 | 9 | 4 | 5 | 8 |
| all tasks solved after polish (of 24) | 23 | 23 | 21 | 22 | 18 | 19 | 23 |
| median polish evaluations | 44 | 55 | 133 | 155 | 178 | 200 | 222 |

**Reading.**
- No selection failure anywhere: every hard task is one where a better route under the search's OWN objective existed
  (the oracle route) and the single relaxed descent did not find it. SY0's macro reasoning assumed this; it holds.
- The incumbent is not one descent. A deterministic single-position polish (tens to hundreds of hard-route
  evaluations, against OPT2000's 4,000 forward-backward executions) takes depth 7-10 from 55/96 to 82/96 solved. Any
  macro or synthesis-cycle arm must now beat OPT + polish at matched compute, not OPT alone.
- 14/96 depth-7-10 tasks remain hard after polish: the residual opportunity is ~15%, roughly a third of what SY0 implied.
  The label (`NOT_LOCALLY_REPAIRABLE`) is registered and stands; it sits 10 points under its bar.
- Next (plan's branch): a Tier 1 at matched compute on these tasks, arms OPT + polish, random-restart OPT + polish, and
  an oracle-macro arm (three consecutive positions given) as the ceiling for macros.

Registration order (disclosed): the plan, module and tests were written at 11:52-11:53 local, before the rebuilt
libraries finished (11:55) and before the run (11:55:44); they were not committed first, because the lifetimes stamp
HEAD at completion and no commit is allowed mid-run, and the working-log entry (#236) recorded that they existed but
not their hash. They are committed unchanged with the result. The rule is a deterministic classification fixed in code.

**What this does not show.** Same 8 programs per (world, depth) as E5.1; one library family; the oracle route is a
known route, not the optimum, so "search failure" is a lower bound on missed better routes.

# SY1 residual sizing (EXPLORATORY, post hoc, 2026-10-26) and the status of the synthesis cycle on straight-line programs

`reports/sy1_residual_sizing.json`. Not registered; reported as a sizing. Two-position polish solves all 19 tasks left
after single-position polish (18 at exactly the oracle route's support fit), ~6 s per task.

**Reading (Claude's judgement, not a rule outcome).** On this testbed, route optimization + single-position polish +
two-position polish solves 96/96 depth-7-10 tasks within the 0.15 gap at a total cost comparable to OPT2000 alone. So
SY0's `OPPORTUNITY` was real for the single relaxed descent E5.1 measured, and it disappears against a cheap discrete
repair: the failures were coupled errors in 1-2 positions (the same shape as O7's stale routes), not a search that
fails to scale. The proposal's original expectation (no opportunity for a library-growth cycle on straight-line
programs here) holds, by a different route than the one it gave. SY2 (matched-compute macros) is not run: its
incumbent would solve everything. Per `SYNTHESIS_CYCLE_PROPOSAL.md`, synthesis moves to spaces where gradient routing
is not available or not exact (control flow), which is a new design and needs its own Tier 0 necessity census.
Limits: one library family, 8 programs per (world, depth), depth <= 10.

# CF0 loop-structure census (Tier 0, 2026-10-26): `SEARCH_BINDS` as registered; the binding is the searcher's

Plan `CF0_LOOP_STRUCTURE_CENSUS_PLAN.md`; `reports/cf0_loop_structure_census.json`. Teacher operators, worlds 76-78.

| positions (a + 1 + b) | 1 | 3 | 5 | 7 | 9 |
|---|---|---|---|---|---|
| loop: structure found (of 24, support 128) | 24 | 24 | 19 | 1 | 0 |
| loop: median skeleton evaluations | 6 | 64 | 1,373 | 3,000 (cap) | 3,000 (cap) |
| straight-line control, same searcher (post hoc) | - | - | 2 | 0 | 0 |
| enumeration reference | 24 | 24 | 24 (~5 s) | not run | not run |

Rule: the largest size succeeds 0/24 < 0.6 -> **`SEARCH_BINDS`**. The label stands as registered.

**Reading.** The registered incumbent was too weak to answer the question. The post-hoc straight-line control, which
has no control flow at all, fails at least as badly with the same random-start coordinate search, so CF0 shows that
random-start local search cannot find 7-9-step compositions, not that loops make structure hard. The plan's write-time
check missed this: it never asked whether the incumbent was the strongest cheap one (SY1, hours earlier, had shown
that the straight-line incumbent is a gradient descent followed by a polish, not a polish from a random start). With
the structure right, the remaining error is the predicate's sample cost (query NMSE ~0.1 at 128 examples), as B0b
found. Next: CF1 with the fair incumbent.

# CF1 sizing (EXPLORATORY, 2026-10-26): on the rotated family, straight-line search itself binds from ~7 steps

Not registered; sizing only (`reports/cf1_tuning/`). On the rotated teacher library (world 79), relaxed gradient
descent + one/two-position polish finds 0 of 6 straight 7-step programs under every setting tried, while it finds most
5-step ones; random-start coordinate descent fails earlier (CF0 control). Exhaustive search with prefix sharing stays
exact and costs 0.3 / 2.0 / 13.5 s at depths 5 / 6 / 7, growing ~6x per step with 6 operators (~12x with a 12-slot
learned library, i.e. ~30 min at depth 7).

**Reading (Claude's judgement).**
- This is the first place in the project where straight-line program search binds for every cheap incumbent: the
  rotated family, depth >= 7. On the canonical (near-identity) family it did not (SY1: descent + polish 96/96 to
  depth 10). The difference is plausibly the relaxation: mixtures of near-identity maps behave like their components,
  mixtures of distinct rotations do not. That is a hypothesis, not tested.
- Control flow is not what makes it hard: loop and straight programs fail together (CF0 control, CF1 smoke).
- A library-growth or macro cycle can only change WHAT is solvable here if the task distribution has recurring
  subprograms: a depth-9 program built from three recurring 3-step motifs is a 3-step search once the motifs are
  learned. Every generator used so far draws programs uniformly, so recurrence is at chance (B3). The open question is
  therefore a generator question: a hierarchical (motif) task distribution on the rotated family, where search at
  depth 8-10 binds for the incumbent and motif macros would make it cheap. That is a generator change and is put to
  the PI rather than started.

# M0 motif-opportunity census (Tier 0, 2026-10-27): `MOTIF_OPPORTUNITY` on teacher operators

Registered rule (`M0_MOTIF_OPPORTUNITY_CENSUS_PLAN.md`, frozen `2477026`): `MOTIF_OPPORTUNITY`. MOTIF `MINED` 36/36,
`ORACLE` 36/36, `RANDOM` 0/36, `INCUMBENT` 0/36; UNIFORM `MINED` 0/36, `RANDOM` 0/36.

**Reading.**
- On the rotated teacher library, deep (depth-9) programs built from recurring motifs are out of reach of the cheap
  primitive-level incumbent, exactly as uniform 7-step programs were (CF1): motif structure does not ease relaxed
  search. Exhaustive search would solve them at ~8 min per task here and is infeasible over a 12-slot learned library
  (12^9 = 5e9 routes).
- Macros mined from solved shallow tasks of the same distribution turn each deep task into a 343-512-route search,
  and the help is specific to recurrence (random macros 0/36; macros mined from a uniform distribution 0/36).
- What this does NOT show: that a learner can do it. `MINED` was near-guaranteed by construction (exact shallow
  solutions, each motif ~8 times against ~0.4 for a random gram). The open questions are all learner-side: does the
  online pipeline form a vocabulary on a motif stream; are motifs visible in learner routes despite slot relabelling,
  drift and stale assignments; does macro search over learned slots beat the incumbent on deep tasks at matched
  compute when mining is charged; and does depth-9 execution drift (C0: ~0.03 NMSE at 8 repeats) leave deep tasks
  solvable at all. That is M1 (Tier 1).

# M2 motif cycle (Tier 1, 2026-10-27, worlds 84-86 x 3 streams): `PARTIAL`

Registered rule (`M2_MOTIF_CYCLE_PLAN.md`, frozen `3c093fe`, protected `71c77f5`; run at `71c77f5`, exit 0, 9/9
validated cells; independent scorer `score_m2_motif_cycle` agrees; `check_prereg`, `check_invalid` pass):
`PARTIAL`. Counts over 9 streams: `formed` 7 (bar 7), `incumbent solves` 0, `cycle solves` 6 (bar 8), `paired gain`
8 (bar 8). Per-stream `CYC` deep solved fraction (query NMSE < 0.20): w84 0.98/1.00/1.00, w85 1.00/1.00/0.77,
w86 0.52/1.00/0.02. `KEEP` and `INC` 0.00 in all 9 streams. `harm_shallow` 0.

**Reading.**
- In no stream did the incumbent pipeline (wake routes, or SY1 OPT + polish re-route, then sleep) solve any deep
  motif task: 0/432 per branch. Wherever `CYC` worked it solved essentially every deep task (6 streams at >= 0.98,
  medians 0.024-0.048), and paired gain >= 0.5 held in 8/9 streams. The cycle is not the bottleneck where the library
  forms; the registered bar of 8/9 was missed on 3 streams.
- Failure modes, split per stream (descriptive, read after the data; learning D7):
  - w86_s2, formation COLLAPSE: two primitives' length-1 anchors route to the same slot (5 distinct slots for 6
    primitives); shallow median 0.26 in every branch (pre-sleep 1.05); no motif image in the alphabet; `CYC` 0.02.
  - w86_s0, PARTIAL formation: anchor slots distinct but shallow routes do not reuse the motif images (1/6 in the
    alphabet); shallow median 0.078 (> 0.05, not formed); `CYC` 0.52.
  - w85_s2, formed but ONE MOTIF MISSED: every failed deep task contains motif (5, 1, 2), whose anchor image is not in
    the alphabet, and the mapped teacher route is also ~1.2 on them, so primitive 1's anchor slot does not stand in for
    it inside compositions (a one-primitive near-miss, not a mining-rule failure); `CYC` 0.77.
  The third world-86 stream formed cleanly (w86_s1 `CYC` 1.00): formation here is stream-dependent, as in O2C-O2G.
- The pattern "the cycle solves wherever the library forms" (6/7 formed streams; the one formed failure is a
  formation near-miss on one primitive) is POST-HOC and stays in this ledger as a hypothesis (learning B21). It is not
  the registered claim, and the registered claim (8/9) failed.
- What it licenses: the open problem is formation reliability on a motif stream with deep tasks in it (2 of 9 streams
  did not form, a third has one aliased primitive), not the cycle. Candidate next rungs, for the PI: (a) a mid-stream
  repair or re-anchoring step targeted at merged or aliased anchor slots before mining (O-line repair tools exist);
  (b) a registered replication of the formed-stream conditional with formation as a gate; (c) an alphabet rule that
  tolerates one missing motif (e.g. polish over 4-grams). None is started.

# M3 fork cycle (Tier 1, 2026-10-29, worlds 87-89 x 3 streams): `REPAIRED_CYCLE_SOLVES`, with `rescue` 0

Registered rule (`M3_FORK_CYCLE_PLAN.md`, frozen `665a7bf`, protected `3927797`; run at `3ba6f30` after a dry-run
fix that left the plan unchanged; exit 0, 9/9 validated cells; independent scorer `score_m3_fork_cycle` agrees;
`check_prereg`, `check_invalid` pass): `REPAIRED_CYCLE_SOLVES`. Counts over 9 streams: formed 9, incumbent solves 0,
repaired solves 9, paired gain 9, harm 0, rescue 0; forked streams 2. `FCYC` solved fractions 1.00 in 8 streams and
0.96 (w88_s0); `CYC` identical in every stream; `INC` 0.00 in 9/9 (0/432 deep tasks).

**Reading.**
- On three fresh worlds the full pipeline with the fork repair (wake, short-task re-route, fork, mine 3-grams of the
  learner's own short routes, re-route the depth-9 tasks through them, sleep) solves the in-stream deep motif tasks in
  9/9 streams, and the incumbent pipeline solves none. Across M2 and M3 the incumbent has now solved 0 of 864 deep tasks
  in 18 streams.
- The REPAIR's necessity is NOT shown by this run: the plain cycle also solved 9/9 (no stream failed formation on these
  worlds, against 3/9 on M2's). The fork fired in 2 streams (w87_s0, 6 misfit anchors, 1 fork; w89_s2, 13 misfit, 2
  forks), where it raised the mined motif images from 3 to 6 and 4 to 6 and lowered the shallow median from 0.028 to
  0.011 and 0.028 to 0.012, without changing deep solved fractions (both already 1.00). In the 7 others it was a no-op
  and the branch equals `CYC` exactly (checked by `validate`). What M3 establishes about the repair is that it does no
  harm on fresh worlds (harm 0/9) and improves the library where it fires; that it RESCUES failing streams rests only
  on the exploratory sizing on M2's three failures, on which it was designed.
- Combined plain-cycle record: 15/18 streams (M2 6/9, M3 9/9). The stream-level formation failure rate on this
  generator is therefore uncertain (3/18 overall, all in M2's world 86 and one w85 stream).
- What it licenses: the end-of-stream motif cycle with the fork repair is the candidate pipeline for a sealed test of
  "in-stream deep motif tasks become solvable through macros mined from the learner's own routes, where primitive-level
  re-routing fails". A sealed test needs a new band and is a PI decision (decision 25). A test of the repair's rescue
  value needs streams that fail formation, which fresh worlds supplied at 0/9 here; that would need either many more
  streams or a stress condition (fewer anchors), registered as such.

# M4 sealed motif cycle: preregistered hypothesis and forecasts (2026-12-07)

Before any world in band 1130-1159 was generated, inspected or summarized, PI decision 25 approved the sealed test.
`M4_SEALED_MOTIF_CYCLE_PLAN.md` is frozen with this entry. The confirmand is the FULL repaired pipeline contrast:
on worlds 1130-1139 x streams 0-2, `SEALED_REPAIRED_CYCLE_SOLVES` requires all 30 cells, at least 28 formed,
at least 28 FCYC-solve and paired-gain streams, fewer than two harms and fewer than 28 incumbent-solve streams, with
the exact M3 development anchor reproduced before sealed submission. The fork's rescue necessity is NOT a confirmand.

Forecasts (subjective probabilities, not inputs to the rule): `SEALED_REPAIRED_CYCLE_SOLVES` 0.65, `PARTIAL` 0.18,
`FORMATION_BROKEN` 0.10, `REPAIR_HARMS` 0.04, `NO_NECESSITY` 0.02, `UNINTERPRETABLE` 0.01. The main scientific risk
is world-clustered formation failure making the independent-stream sizing optimistic; the incumbent suddenly solving
deep motif tasks is considered less likely. M3's fresh 9/9 is expected to be optimistic relative to a larger sealed
sample, as earlier development-to-sealed transitions were. Rescue may remain 0 and would not change the primary claim.

# M4 sampling amendment before outcomes (2026-12-18)

Supersede the unrun M4 grid from 2026-12-07 with `M4_INDEPENDENT_WORLDS_PLAN.md`.
The full pipeline contrast, marginal thresholds, six labels and subjective
forecasts stand. Each of 30 units is now stream 0 of an independent world
(1130-1159). No repeat-order reliability claim. The original 4.51% simulation
rate was conditional on independence. See the prelaunch sensitivity analysis
in `reports/m4_sealed_design/dependence.json`. Count gains of exactly 24/48 as
passes. Report how many worlds meet all three success criteria jointly, with
no extra decision threshold. No sealed outcomes or revised forecasts.

# M4 sealed verdict, 2026-12-20 Eastern — SEALED_REPAIRED_CYCLE_SOLVES

Under `M4_INDEPENDENT_WORLDS_PLAN.md`, stream 0 of worlds 1130–1159,
all 30 sealed cells completed and the separate w87_s0 anchor reproduced.
The runner, independent scorer and paired recount agree. See
`reports/m4_sealed_motif_cycle_v2_score.json` and
`reports/m4_sealed_motif_cycle_v2_20261218/review.json`.

| Registered measure | Worlds out of 30 | Rule |
|---|---:|---:|
| FCYC shallow median below .05 | 30 | ≥28 |
| FCYC solves at least 39/48 below .20 | 30 | ≥28 |
| FCYC gains at least 24/48 over INC | 30 | ≥28 |
| INC solves | 0 | <28 |
| CYC passes and FCYC fails | 0 | <2 |

The first three also intersect in 30 worlds, descriptively. Plain CYC
passed 22. Forking fired in 11 worlds. Eight crossed from CYC failure
to FCYC success. Rescue was a diagnostic. No independent confirmation
of the necessity of the fork follows. Zero world-level harm coexists
with six lost task solves and 251 gained (post-hoc paired recount).
The independent unit is a world, with no order replication.

The full repaired cycle reliably solved **already trained** depth-nine
motif tasks on separate query examples against the specified descent and
polish pipeline. We supplied single-step anchors, task lengths, three
aligned blocks, frequency mining, search, fork and consolidation. Hidden
identities were diagnostic only. This is evidence for end-of-stream
repair and executable routing. It leaves fresh-task program inference,
learned writing, other search methods and transfer open. The sealed
band is spent.

# M1 correction and development controls, 2026-12-20

Withdraw the strict 48/48 at-or-better-than-MAPPED reading in the October
27 M1 sizing record. It is 46/48. In order 1, rows 13 and 21 (one-based),
MINED versus MAPPED query NMSE was .035223 versus .033601 and .037485
versus .037105. The .20 descriptive count remains 48/48. No registered
decision changes. See `reports/m1_whole_task_20261219/README.md`.

**Exploratory.** The fresh M1 panel does not require mining. A different
learner fitted affine maps on standalone tasks and searched triples.
An even broader challenge to specificity came from fitting just length-one
anchors. Searching lengths 1–9 from a single support pair without supplied
cuts also solved all 24 deep tasks on world 83, order 0. The search rule,
radius, allowed lengths, affine form and availability of single-step
examples were supplied. The radius was chosen after the earlier analysis.
There is no matched-cost comparison, learned writer or independent-world
replication. See `reports/m1_affine_20261220/README.md`.

The two forked M3 development streams support lower terminal error but
cannot identify whether the changed assignments caused it. The M3
exposure screen also leaves little evidence for unseen joins. See
`reports/m3_route_audit_20261218/` and `reports/m3_transfer_gate_20261218/`.
None of these post-hoc findings alters M4's specified pipeline contrast.

**Hypothesis only.** A fresh nonlinear composition test could separate
operator reuse from the affine alternative. The G1V query-space bound rules
out fixed affine programs on those trained tasks. Transfer to unseen
programs, the cost of constructing a nonlinear library and the advantage
over cheaper nonlinear alternatives remain open. G1V stays FAILS.

# M1 exploratory shift, 2026-12-20

The within-world hypothesis written in 60ad8f0 held on the 24 pairs.
Removing every standalone motif while preserving primitive counts left
the frozen affine single-step solver at 24/24, while the whole-task
solver went from 24/24 to 0/24. The post-hoc execution check found zero
passing whole triples among 5,184 shifted task and candidate pairs.
Selection alone cannot fix that dictionary under this grammar. The fast
whole-task route remains useful on its own distribution. This does not
attribute an effect to neural mining, demonstrate a cheaper lifetime or
estimate generalization across worlds. See `reports/m1_transfer_20261220/`.
Prioritize fresh nonlinear composition over additional tuning on rotated
motif triples.

# Nonlinear transfer screen, exploratory, 2026-12-21

On G1V development world 71, a frozen repaired library supported all
24 new four-step programs below .20 from two examples using exhaustive
search. The best fixed affine query fit was at least .43856 on every
task. Post-hoc enumeration ruled out selection alone for wake under the
tested grammar. Neither arm reached .05 on any selected program. No
change to the G1V verdict. All targets used the supplied upper length.
No learned writer, new abstraction or lifetime savings established.
Next test whether nonlinear maps fitted to single-step tasks suffice
under matched search on mixed lengths. See reports/g1v71_transfer_20261221/.

# Single-step alternative, exploratory, 2026-12-23

The December 21 question has a positive answer on these development
tasks. In reports/anchor71_20261223 the matched nonlinear family fitted
offline to isolated tasks reached .05 on 24/24 unseen mixed lengths
from one pair on world 71. Repaired G1V reached .05 on none. A post-hoc
screen using training pairs alone recovered all isolated tasks without
extras on worlds 71–75. With that screen, 96/96 additional programs
passed on worlds 72–75. Repeated isolated tasks suffice here. No evidence
of a learned writer, factorization without anchors, useful library growth
or lower lifetime cost. G1V FAILS and M4's sealed reading stand.

# Composite-only opportunity, exploratory, 2026-12-25

World 71 exposes 16/24 December 23 tasks on which no exact one- or
two-word forward program from observed composites reached .20. A
nonlinear prefix predictor using only grouped examples picked 23/64
correctly, including 23/53 where the prefix existed. The lowest 24
residuals yielded only eight correct. Oracle noise tolerance overstated
what this simple fitted control achieved. No validated factorization,
writer or cheaper learning. See reports/composite71_20261225/.

# Shared suffix screen, exploratory, 2026-12-26

World 71, reports/suffix71_20261226/. Cross-task prediction gave a
stronger prefix signal than the Dec 25 local residual (42 vs 23 on 64
triples). Even linear fits picked a peer with the same final operation
64/64 while missing 13 of 53 available prefixes. Seven pure groups
for six operations after combining methods. A common output signature
could explain grouping. No demonstrated executable factorization,
unseen-task transfer, learned writing or reduction in lifetime cost.
M4 and G1V decisions unchanged.

# Frozen suffix execution, exploratory, 2026-12-27

World 71, reports/compose71_20261227/. Seven maps fitted on predicted
states failed on all 24 unseen tasks at .20 query NMSE. Best error
even under post-hoc query selection was .552 across the panel. The
strong peer agreement on Dec 26 therefore offers insufficient evidence
of executable recovery. Mean-only peer matching reached 53/64. The
oracle whole-task control passed 8/8 tileable and 0/16 untileable at
equal candidate counts. This rules out a selection-only fix within
the tested library and cap. No learned writer, compute advantage or
general impossibility claim. G1V and M4 decisions unchanged.

# Pooled pair state test, exploratory, 2026-12-28

Both working thresholds in reports/pair71_20261228/ cleared on world 71.
Correct repeated prefixes fell from .405 to 3.88e-9 median state NMSE.
Only 28/64 overall below .05 vs 11 individual. Repetition can provide
usable states given correct assignments. This has yet to show task
transfer, shared primitive discovery or cheaper lifetime learning.

# Fixed acceptance transfer, exploratory, 2026-12-28

Fresh bet at 550cb9b failed 0/16 untileable below .05 after eight,
also 0/8 tileable. Five of six inferred groups mix final operations.
The .35 acceptance rule confused absent prefixes with valid matches.
No evidence that changing selection alone will fix this until tested.
See reports/pair71_20261228/fresh71.json.

# Post-hoc gap selection, exploratory, 2026-12-28

World 71 gap71.json cleared 16/16 untileable at eight and one versus
whole 0/16. A new panel and post-hoc selection preclude attribution
from panel differences alone. Test unchanged on world 72.

# Composite-only transfer replication, exploratory, 2026-12-28

The post-hoc world 71 rule repeated on development world 72 without
adjustment. Both solved 16/16 untileable and 8/8 tileable from a single
example at .05 on 256 queries each, against 0/16 and 8/8 exact whole.
See reports/pair71_20261228/. This supports executable reuse from
composites within a supplied family and exhaustive grammar. It does
not establish learned program writing or lower lifetime cost. G1V and
M4 unchanged.

# Mixed length ablation, exploratory, 2026-12-29

The pre-analysis working bet cleared on both reused development panels.
In reports/pair71_20261228/mixed{71,72}.json, 16/16 untileable below
.05 at one per world, versus zero for whole-task search. All eight
tileable also pass in each arm. Explicit training lengths dispensable
here. Repetition tags pairs by construction and post-hoc linear error
ranking recovers the length split exactly given counts. No evidence
yet for identifying structure when these cues disagree, writing
programs without enumeration or lower total cost.

# Equal recurrence, exploratory, 2026-12-30

The linear separation bet held on both development draws. Execution
did not reproduce the earlier 24/24. Below .05 after one example
linear ranking with known counts, equivalent here to given lengths,
solved 13/24 and 1/24. Repeat solved 1 and 0, oracle whole 8 each.
All failures persist under best possible selection in the respective
frozen grammar. Post-hoc oracle replacement of single-block suffix
fits raises linear to 24 and 14 on fixed routes. See balanced71.json,
balanced72.json and README in reports/pair71_20261228. Evidence for
conditional executable reuse, fragile to training coverage. No causal
estimate of repetition alone, general length induction or learned
program writing. No change to sealed decisions.

# Suffix context and attainable loss, exploratory, 2026-12-31

The bet that one-block maps would pass .05 on familiar prefixes and
fail on others did not hold. On fresh familiar inputs one passed
twice, one crossed the threshold between draws and two failed twice.
Post hoc, all four missed attainable training MSE on their actual
estimated states (.0046 to .0701 versus below 7e-10). This identifies
a fitting gap within the supplied family. It leaves sample-dependent
optimization, identification and missing operator coverage open.
See reports/context71_20261231. No new end-to-end or sealed result.

# Local optimization diagnostic, exploratory, 2027-01-01

The negative curvature bet held for three of four single-block
suffixes, including both world 72 failures. All four have gradient
norms above .01, versus below 1e-7 for eight multi-block fits.
This rules out local minima at the saved singletons under the
reconstructed training objective. One transfers well anyway.
No test of whether further descent improves fresh execution or
recovers missing coverage. See reports/context71_20261231/curvature.txt.
