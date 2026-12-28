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
