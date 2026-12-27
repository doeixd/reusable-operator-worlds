# Can a matched final operation run in a new program?

Tier 0 exploratory, G1V development world 71 stream 0 only. The seven
groups found on Dec 26 did not yield a usable library by this method.
All 67,200 candidate-task combinations missed .20 query NMSE. Even
allowing the evaluator to pick a different winner on the query set,
the best of all 24 minima was .55184. Better selection alone cannot
rescue this library within the supplied grammar.

## What went into the library

Use the same 64 pair and 64 triple training groups of 128 examples,
with boundaries and lengths supplied. No single-step demonstrations.
Take connected components of both unshifted peer graphs in
../suffix71_20261226/rows.json. For each triple use its linear mutual
winner's least-squares pair map to predict states from the triple inputs.
Pool these states and triple outputs by component. Fit one two-layer
tanh map per group with anchor71.fit (ICA initialization and L-BFGS).
Freeze all seven, including the split group. No oracle correction,
individual task adaptation or joint repair. All labels, true states
and teacher functions are restricted to evaluation and the oracle arm.

Nearest training output mean matched the final operation on 53/64,
centered covariance by Frobenius distance on 12/64, uniform other
peer expectation 15.92%, mutual selection 64/64. Both simple rules
are invariant to row permutation. A mean signature could support much
of the grouping. This does not identify what the mutual rule used.

## Fresh tasks and costs

Sample without replacement outside the stream, four novel probes,
Dec 21 and Dec 23 panels. Give both searches identical eight support
pairs and 256 separate queries per task. Enumerate 2,800 candidates
per arm. Select by cumulative support SSE after each pair. No task
length or tiling flag in search. Predict support one as zero and
each later support from the preceding winner. Sum Gaussian nats
(sigma .1) across the eight tasks in each row.

| Stratum | Learned passes / 8 | Whole passes / 8 | Median query NMSE learned / whole | Support nats learned / whole |
|---|---:|---:|---:|---:|
| Three steps, untileable | 0 | 0 | .899 / 1.912 | 49,118 / 89,868 |
| Four steps, untileable | 0 | 0 | .830 / 1.986 | 52,774 / 87,549 |
| Four steps, tileable | 0 | 8 | .972 / 0 | 54,421 / 5,088 |

Medians after eight pairs. Pass counts identical at all eight budgets.
Learned search covers all lengths 1–4. The oracle executes 91 distinct
observed composite functions exactly, then 2,709 two-word routes by
increasing expanded length, including every pair+pair. The latter
can include redundant programs and longer distractors. Whole failures
describe selection under that cap. Only learned coverage was audited
exhaustively on queries. Tileability is structural. The control has
privileged access and no charged training. Candidate counts match,
execution work and acquisition costs differ.

Each search caches prefixes, evaluating 22,400 word applications per
task on support. Each oracle word costs two or three teacher steps.
The learned maps store 3,696 scalars plus route codes. Fitting used
64 linear regressions and 581 closure calls across seven fits, in
addition to the Dec 26 graph acquisition (two real grids, see its
README for costs including controls). The full probe after imports
took about 11 s including stream construction and evaluation. The
post-hoc coverage check took 33 s. No lifetime savings estimate.

## Where execution failed

Post-hoc on 256 new Gaussian inputs per triple, even the 40 correct
pair choices had intermediate NMSE .322–.387 (median .354), versus
1.571–1.900 (median 1.799) for the 24 wrong. On 1,024 shared fresh
inputs only one of six teacher operators had any single learned map
below .20. This last diagnostic alone would miss a different working
basis. The full query enumeration tests that possibility directly
within the cap. No unique causal attribution to prefix noise, wrong
assignments or inadequate suffix fitting.

## Checks

From the repository root use Python 3.14 and set OPENBLAS_NUM_THREADS,
MKL_NUM_THREADS and OMP_NUM_THREADS to 1 for these processes. Run
verify.py and recount.py in this directory by relative path. Preserve
raw LF JSON bytes for SHA checks. probe.py at bb72b5f and coverage.py
at e394605 are single-use producers with clean-tree and overwrite guards.
Both analyses fit within a minute and restart from scratch on interruption.
The verifier shares panel construction and candidate lists, re-executes
saved maps and oracle words, ranks every support prefix directly, checks
tiling, query scores, nats and operator errors. Synthetic signal and
shifted null passed. The coverage positive recovers a generated route.
recount.py independently rules out .20 via the first 128 query errors
over full target energy using a breadth-first expansion. It rechecks
winning errors and the 64 state errors with least squares.
