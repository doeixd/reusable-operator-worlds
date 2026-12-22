# Frozen nonlinear composition on development world 71

Exploratory, 2026-12-21 Eastern. G1V stays closed as FAILS. The .20
screen follows the M1 transfer diagnostic. No new confirmatory rule.

# Reconstruction

At db65d8a run python -m row.experiments.replay_g1v71 with the original
G1V wake artifact. The first Python 3.13 launch failed on import (error.log).
Python 3.14 PID 78056 ran 18:06:29–19:04:09 ET, exit 0. See retry.log,
manifest, complete, status and exit JSON. A timing pass measured 3.94 s
for updates 13–96 after startup. Replay used the original single-thread
implementation, 72 reroutes and 65,536 sleep updates, no tuning. All six
points matched archived fields except elapsed time. The reload check
separately recovered both library hashes and both sets of 64 terminal
scores including the original task codes. The terminal tensor file lives
under artifacts/replay_g1v71. Reproduction needs the untracked wake or
its bitwise regeneration. A new serialization may have a different file
hash, so the library and score checks matter.

# Paired transfer

At 542a66c python -m row.experiments.g1v71_transfer wrote rows.json
(19:06:54–19:07:08 ET). Run python -m row.experiments.score_g1v71_transfer
to recount. One development teacher, 24 distinct uniformly sampled
four-step programs without replacement. The 188 training tasks used
depths 1–3 and learned_lifetime's novel probes use configured depth 3.
The test excludes those complete programs by length. Subprograms may
recur. The key encodes the program for evaluation only.

Both libraries got identical 8 Gaussian support pairs and 256 disjoint
query pairs per task. Each prefix chose the minimum cumulative squared
support error among all 12 + 144 + 1728 + 20736 straight-line routes.
The support tensor is batched, but each prefix sum uses only its rows.
An independent NumPy float64 scorer expanded in reverse nesting order,
reselected every route from its prefix, checked all 384 query scores,
recomputed online cost and verified the affine projection by QR. It
shares the panel generator and frozen parameters. Synthetic one- and
four-step targets were recovered and a corrupted route was rejected.

| Frozen library | Below .20 at 1 / 2 / 8 | Median NMSE at 1 / 2 / 8 | Online nats | Search seconds |
|---|---|---|---|---|
| Wake | 0 / 0 / 0 | 1.510 / 1.384 / .784 | 152103 | 2.003 |
| Reroute then sleep | 21 / 24 / 24 | .109 / .108 / .106 | 30846 | 1.956 |

Counts out of 24. Worst repaired error at two pairs .19780. Five routes
changed from one to two pairs. No selected program cleared .05. Nats sum
Gaussian negative log densities (sigma .1) over 24 x 8 examples, predicting
zero first and using the preceding prefix thereafter. This excludes the
V1 precision charge and training. Timings cover batched search only.
Each arm evaluates 22,620 prefixes x 8 support rows per task and stores
12 frozen operators (A, b, c, Q, 6,348 float32 entries in the search
view) plus route indices. Original G1V cell times were 1,803 s wake and
2,427 s additional repair including diagnostics. Replay is verification
overhead. This evidence does not establish a lifetime cost advantage.

# Is selection the bottleneck?

At 71788e9 python -m row.experiments.g1v71_coverage wrote coverage.json.
Post-hoc evaluation of all candidates on every query matched selected
errors within tolerance. No wake candidate passed on any task (minimum
.45805). Repaired slots offered one passing route on 21 tasks and two
on three. No shorter route passed for either arm. Even allowing an
affine fit to all query labels gives a minimum error of .43856 across
tasks. This is a finite-set lower bound for fixed affine programs only.

The test supplies the tanh family, training lengths, replay, repair,
candidate slots, grammar, four-step cap and exhaustive search. All
targets hit the cap. It cannot establish length discovery, control flow,
a learned writer, mining benefit, or superiority to simpler nonlinear
estimators. Rerouting and sleep are bundled. Next compare a library fit
only to single-step examples under the same search on fresh mixed
lengths, with separate construction, storage and search costs.
