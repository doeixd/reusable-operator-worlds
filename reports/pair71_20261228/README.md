# Can recurring pair examples recover executable intermediate states?

Tier 0 exploratory, December 28, world 71 stream 0. Bet before scoring:
pooling repeats will bring median state NMSE below .20 on the 40 correct
Dec 27 choices and beat the individual median by at least 25% on correct
repeated choices. Check both on a second input draw. Otherwise stop for
the PI. These are working thresholds, not a confirmatory rule.

Run pairs.py then verify.py from the root with Python 3.14, one OpenBLAS,
MKL and OMP thread. Use --smoke on pairs.py for timing only. The cache
under artifacts/pair71_20261228 is commit-specific. For reruns use the
source commit in rows.json. Verification alone needs no cache.

Supply boundaries, pair/triple partition and fixed linear mutual choices
from Dec 26. Fit the 64 pair tasks individually or merge mutually good
linear predictors (both cross-NMSE below .8, require equivalence). No
isolated tasks. Both arms take 400 full passes over the same 8192 rows,
with shared singleton fits. Supply two width-16 tanh stages, biases, linear
output, soft scaled-orthogonality penalty, output ICA, polar initialization
and Adam. No labels for grouping or fitting. No cross-pair weight tying.
Evaluate frozen pair functions at common Gaussian inputs to each triple
against its true two-step output, repeating the Dec 27 draw and adding
a new one. Score labels only after fitting. Correct selection conditions
on a diagnostic subset. Triples can reuse a pair, draws share models.

This isolates state fidelity, not fresh program transfer. No search or
online learning here. Prefix selection costs are inherited and excluded.
Report training work and storage, not a lifetime or speed comparison.

# Recount at 409c33e

Both processes exited 0. The symmetric cross-prediction test matched
all 64 evaluation memberships (27 groups, 17 repeated). Of 40 correct
prefix choices, median fresh NMSE linear / individual / pooled was
.35446 / .36174 / 7.61e-9, then .35428 / .38656 / 7.45e-9. For the 25
correct repeated choices, individual / pooled was .40450 / 3.88e-9,
then .39430 / 3.88e-9. Pool won 25/25 both times. No pooling possible
on the other 15. At .05 the counts on all 64 were 0 / 11 / 28 on
each draw, including 0/24 for every method on wrong selections.
Overall pooled medians .35042 and .34731. No claim of broad recovery.

Each arm processes 3,276,800 examples. At 800 float64 coefficients
per function the individual library uses 409600 bytes, pooled 172800,
excluding assignment lists and optimizer. Summed cell timestamps
58.27 / 25.18 seconds include setup in the first single fit, count ten
shared singleton timings in both arms and omit grouping and scoring.
They are not a controlled timing comparison.

# Fresh transfer bet after the state test

On world 71, expect at least 12/16 untileable new tasks below .05 at
eight support examples. If reached, repeat once unchanged on 72.
Otherwise localize the failure. Run transfer.py 71 then score_transfer.py
71, substituting 72 only after a pass. World 71 reuses saved repeated
fits. World 72 fits only recurrent groups. Omit singletons by construction.
Predict states on triple training rows with every recurrent pair. Choose
least linear output residual and retain below .35 (exploratory, informed
by the earlier exact/noisy controls). Cluster readouts by farthest-first
into six supplied groups, fit anchor71.fit on each and freeze. No oracle
corrections. No use of Dec 26 peer links or earlier prefix decisions.

Test eight untileable triples, eight untileable quadruples and eight
tileable quadruples. Same 8 support and 256 independent query cases per
task across arms. Exhaust lengths 1–4 vs exact whole seen composites
including all pair-pair joins, filling by length to 1554 candidates.
This oracle control gets true functions and boundaries. Only candidate
count is matched. Search selects by cumulative SSE, reselects after each
pair. Score online before updating from zero at first example with
sigma .1. Query predictions come from frozen selected programs.

# Fixed rule failed. Separate post-hoc selection check

fresh71.json preserves the failed .35 rule. Training residuals split
at .1512 to .3217. Change only triple acceptance to the largest gap
between successive sorted best residuals, taking the lower cluster.
This rule was proposed after seeing errors and counts. No labels enter
its computation. Same pair models and suffix fitting procedure. Retest
on 24 further tasks excluding the first panel. Same 12/16 working bar
at eight. Only a pass triggers unchanged replication on 72. No scaling.

# Replication and cost ledger

Run transfer.py and score_transfer.py each with 71 --gap or 72 --gap.
Both pairs of commands exited 0. At bce0403 and d5b87bd respectively,
the 17 and 18 recurrent groups matched all repeated pairs. Largest
training residual gaps were .15121–.32170 and .14744–.31633. Accepted
31/64 and 30/64 triples, all available recurrent prefixes, all correct.
Each fitted group had a single final identity in evaluation. Verification
independently reranked training candidates and every support prefix,
executed saved maps transposed, and reconstructed prequential loss.
PowerShell recount against prior saved keys found zero overlap against
96 and 24 previous task keys respectively. Both are development worlds.

| Report | Learned / whole below .05 after one | Worst learned NMSE after one | Learned / whole support nats |
| --- | --- | --- | --- |
| fresh71 | 0 / 8 of 24 | 1.65274 | 117038.61 / 191424.24 |
| gap71 | 24 / 8 of 24 | 1.18e-7 or less | 14879.71 / 195525.00 |
| gap72 | 24 / 8 of 24 | 6.13e-5 or less | 15902.14 / 192340.41 |

Counts hold through support eight. Nats sum over all eight examples of
24 tasks including the first zero prediction, not over the query set.
Every whole success was tileable. Panels differ across rows. The fixed
rule failed despite lower aggregate nats than whole. The gap rule was
developed after seeing world 71 results. No causal attribution to the
rule from different panels. World 72 reused code without adjustment.

Per world the learner consumes 64 pair and 64 triple tasks of 128
examples each. Pooling and filtering use training examples only.
54 / 49 pair tasks enter 400 passes (2,764,800 / 2,508,800 row visits).
Temporary pair parameters cost 108800 / 115200 bytes in float64.
World 71 reuses the earlier fits (see timing above, including the extra
individual comparison), world 72 took 25.40 s through pair readiness
including stream construction. Rank 17 / 18 candidates on each triple.
The six suffix fits used 448 / 417 L-BFGS function evaluations in all,
5.77 / 1.69 s including selection. Deployment stores 6 x 528 float32
coefficients (12672 bytes, doubled when executed as float64), excluding
metadata. No subsequent repair. Search and evaluation together with
panel construction took 3.08 / 2.90 s for both arms combined. Eight
support rows are evaluated in parallel with causal cumulative selection.
The learner uses 1554 prefix extensions per support input, the oracle
uses 1554 whole-word candidates with varying expansion cost. No price
assigned to oracle access. No claim of net compute or lifetime savings.

The test supplies segmentation into tasks, pair/triple length bands,
nonlinearity, width, six suffix groups, straight-line grammar and cap.
No isolated training examples or teacher identities enter fitting or
search. It establishes functional composition with offline learning and
exhaustive selection in this setting. It leaves open task segmentation,
inference without training lengths, learned writing, control flow and
whether growing a library pays on a shifted distribution.

# Removing training lengths, exploratory, December 29

The bet logged before analysis was to keep 16/16 untileable below
.05 at support one in each development world, else localize the
dependence on supplied structure. Same gap panels, no new independent
test population. From the root use the thread settings above and
`python reports/pair71_20261228/mixed.py 71 --score`, then 72.
To regenerate omit --score at 570ba74 (71) or c96ac93 (72) in a
clean main checkout without later results. Each fit is atomic under
artifacts/pair71_20261228/mixed<seed>. Run cues.py for the post-hoc check.

The evaluator omits isolated tasks. The learner gets 128 shuffled
blocks of paired arrays only. It clusters all blocks as before and
fits two stages to each repeated group. All singleton blocks compete
in the largest-gap procedure with six suffix groups. No length split,
example alignment across tasks, teacher identities or previous fits
enter learning. Search still enumerates lengths 1–4. The length-given
and exact whole controls are the archived gap rows, re-executed by
score_transfer via --score. Equal candidate cap, unequal work.

| World | Repeated groups | Singletons | Accepted | Mixed gap endpoints | Solved mixed / given / whole |
| --- | ---: | ---: | ---: | --- | --- |
| 71 | 17 | 74 | 31 | .15121 to .22998 | 24 / 24 / 8 |
| 72 | 18 | 79 | 30 | .14744 to .23598 | 24 / 24 / 8 |

Both refits exactly reproduced the baseline pair and suffix parameter
arrays, route choices, query errors and online costs above. Scorer
also recomputes singleton choices via Torch and least squares, checks
the gap and accepted partition and independently executes both arms.
All 16 untileable per world passed at every support size, whole zero.
Pair training, suffix fitting, deployed storage and search counts
unchanged. Directed grouping comparisons rise from 4096 to 16384,
prefix regressions from 1088 to 1258 and 1152 to 1422 respectively.
Elapsed seconds through pair readiness / suffix freeze increment /
panel and learned scoring increment were 22.74 / 1.54 / .96 and
22.98 / 1.64 / .84. No repair or writer training.

Two shortcuts limit interpretation. In g1t_tanh_formation.form_stage_setup
pairs use replacement, triples use unique programs. Repetition therefore
identifies a pair by construction. Further, cues.py fits linear maps
on 96 rows and predicts the remaining 32 in four folds. Ranking by
out-of-fold NMSE with supplied equal counts selects all 64 pairs in
each world (max pair vs min triple .43117 vs .46206 and .40104 vs
.46432). This post-hoc control needs no recurrence. Each world has
only 64 distinct training input matrices across 128 blocks because
general_world._tasks reuses index seeds across stages. No independent
task-level inference. Neither shortcut establishes general program
structure induction. These data cannot distinguish knowing the length
split from cheaply reconstructing it.

# Matched recurrence and independent inputs, December 30

Tier 0 exploratory. Bet before the audit was that linear error would
still separate lengths. For each length 2 and 3 draw 32 distinct
programs uniformly, show 16 once and 16 three times, shuffle all 128
tasks, draw independent 128 by 16 normal inputs per task. Same tanh
teachers, new development draws. This changes exposure, diversity and
inputs together. No causal comparison across nights. No draw replaced.

Run matched.py 71 at 6a2086b and 72 at f5abeb7 as above, single thread
in a clean checkout before the corresponding output exists. Atomic
per-fit cache under artifacts/pair71_20261228/balanced<seed>. Verify
saved reports with check_matched.py 71 and 72 separately. Each
rebuilds inputs, checks all repeat groups and folds, recomputes
least-squares decisions, accepted sets, chosen routes, query errors
and online nats. Both runners and scorers exited zero. Scoring uses
the same panel generator and independently checks exclusions and tiling.

Repeat applies the Dec 29 method unchanged to all repeated groups and
singleton targets. Linear ranks four-fold linear prediction NMSE and
takes the lower 64 as pairs, a supplied count. Max pair / min triple
.41410 / .47072 on 71 and .39995 / .47063 on 72. The length-given
control reduces exactly to the same 16 recurrent prefix groups and
64 triple targets in the same order, verified before scoring and by
independent least squares. One shared computation, no extra replication.
Both learners see arrays only. Oracle whole executes exact training
words. Same fresh panel format, cap, online convention and thresholds
as gap above. No repair, hidden labels, or queries used to fit maps.

| World | Method | Correct / accepted blocks | Untileable <.05 /16 | Tileable <.05 /8 | All <.20 /24 at one | 8-example nats, 24 tasks |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 71 | Linear or given | 33/33 | 9 | 4 | 24 | 23540.46 |
| 71 | Repeat | 6/6 | 1 | 0 | 2 | 144444.43 |
| 71 | Oracle whole | — | 0 | 8 | 8 | 195948.00 |
| 72 | Linear or given | 24/24 | 0 | 1 | 9 | 135453.59 |
| 72 | Repeat | 6/6 | 0 | 0 | 9 | 135607.48 |
| 72 | Oracle whole | — | 0 | 8 | 8 | 194132.79 |

Counts below .05 hold from support one through eight, 256 separate
queries per task. The linear matches represent 15 and 12 distinct
triple programs. Repeat gets six singleton targets accepted on each.
All 32 recurrent fits shared across the analysis, 400 updates each.
Standalone linear needs 16 fits (2,457,600 row visits, 102400 bytes of
temporary coefficients), repeat 32 (twice each), plus grouping. Linear
adds 512 fold regressions. Both rank 1024 candidate-target pairs.
Linear suffix calls 415/409, repeat 496/499. Deployed size as above.
Elapsed for both learners, oracle and panels combined 38.54/38.01 s
from report timestamps, excluding independent verification. Cap equals
1554 per input, unequal total compute. No writer or lifetime comparison.

## Where the failure occurs

Post hoc, run matched_coverage.py at 1547c95. For each frozen library
and query set, reject a route early only if partial SSE divided by
full centered target energy already exceeds .05 plus rounding slack.
Check all remaining routes on all queries. Opposite-end blocks and
transposed execution agree on every passing set. Exact synthetic
route and shifted controls pass. In both learned arms the tasks with any
passing route equal those solved from one example, including failures
with all 1554 candidates available. A different basis was allowed.

As an oracle diagnostic only, label each fitted group by the common
last operation of its accepted training programs. Replace only groups
supported by one task block with exact teacher functions. Retain the
original one-example choices, even if suboptimal. Linear swaps two
of six functions per world, repeat all six. Below .05, linear goes
13 to 24 and 1 to 14. Repeat goes 1 to 13 and 0 to 14. On 72 both
libraries lack a group ending in operation 1, and neither substitution
solves any of the nine tasks using it. Of the other 15, one remains
unsolved per arm. On 71 linear has all six labels but all eleven
failures involve operation 1. Repeat lacks operation 3.

This localizes errors to the functions available for execution within
the supplied grammar. The swap cannot separate amount of data,
prefix state quality, and optimization. Labels alone cannot establish
that a function is missing. The exhaustive functional check matters.
