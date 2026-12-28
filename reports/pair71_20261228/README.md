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
