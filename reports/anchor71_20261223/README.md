# Fitting single steps in isolation, exploratory, 2026-12-23

At ae33135 run python -m row.experiments.anchor71 followed by
python -m row.experiments.score_anchor71. Requires the original G1V wake
and replay described in reports/g1v71_transfer_20261221. Both commands
exited 0 (18:06:28–18:06:58 ET including imports and independent check).
rows.json records hashes, versions, timestamps, fits and every choice.

World 71, stream 0. Offline alternative given the 60 single-step tasks
from 188, with 128 training pairs each. Fit a linear map to each, group
by farthest-first centers in coefficient space (six supplied), split
each group in stream order to give 12 slots. Each slot used 256–1,024
pairs. Whiten the outputs and estimate independent axes by 32 symmetric
fourth-moment iterations. Initialize the input map by least squares and
fit a width-16 tanh network by full-batch L-BFGS. No hidden identity,
teacher weights, query labels or gain enter fitting. This deliberately
supplies a closely matched nonlinear family and exploits noiseless data.

Excluding training programs, four novel probes and the December 21 panel,
sample 12 unique triples and 12 unique quadruples. Both libraries use
the identical exhaustive search over lengths 1–4 (22,620 routes, eight
support examples, cumulative squared error, shortest first on ties).
Evaluate each prefix on the same 256 separate queries. The scorer refits
from scratch, checks all 48 rows and 384 prefix choices in slot-major
order with the same float32 kernel, then independently executes in NumPy
float64 and checks NMSE, both thresholds and predict-before-update cost.
The best in-sample affine query fit had NMSE at least .37130 on every task.

| Library | Depth | Below .20 at 1 / 2 | Below .05 at 1 / 2 | Median NMSE at 1 | Online nats | Search s |
|---|---|---|---|---|---|---|
| Repaired | 3 | 11 / 12 | 0 / 0 | .06240 | 12251 | .907 |
| Repaired | 4 | 9 / 12 | 0 / 0 | .11329 | 15696 | .896 |
| Anchor | 3 | 12 / 12 | 12 / 12 | 7.16e-12 | 7562 | .917 |
| Anchor | 4 | 12 / 12 | 12 / 12 | 1.13e-11 | 7383 | .866 |

Counts out of 12. All selected lengths matched at every prefix. Worst
anchor query error across all prefixes was 2.88e-11 or less. Gaussian
nats use sigma .1 over eight predictions per task, zero first and the
preceding choice thereafter, excluding precision and library acquisition.
Both search views store 6,348 float32 values plus route indices. Anchor
construction took 5.65 s including grouping. Search times exclude query
evaluation. Original G1V wake and repair cost 1,803 and 2,427 s including
diagnostics. The original learner also handled online prediction and
longer training tasks. No matched lifetime or total compute comparison.

This supplies a strong simpler baseline for functional composition in
one world. It does not establish a learned writer, library growth, or
transfer to different operators. G1V stays closed as FAILS.

# Post-hoc removal of length labels

At 772abe9 run python -m row.experiments.anchor71_screen. Both passes
matched except timing. Given 188 groups of 128 training pairs per world,
fit each task by linear least squares without an intercept. Sort residual
NMSE and take everything below the largest adjacent gap. No supplied quota
or length labels. Independent QR projection checked scores. This selected
exactly the original 60 single-step groups in stream order on worlds
71–75, including the identical fitting input for the paired comparison.
Using nearest-neighbor distance between linear maps instead selected
114, 109, 112, 108 and 112 groups respectively, retaining all anchors
but also many longer tasks. See screen.json.

At 0ce13f5 run python -m row.experiments.anchor71_extra. Exit 0,
18:10:44–18:11:29 ET. Each extra file records times, fits, choices,
per-prefix query errors and costs. The learner receives grouped pairs
only. Same fit and search after the linear screen. Same 12+12 design
per world, excluding training and four probe routes. No repaired arm
on these four worlds. Every one of 96 choices after one pair passed
.05 and matched length. All 768 prefixes passed the separate selection
and execution check before writing. The scorer shares fits and data
generation. Largest NMSE after one pair 1.832e-11 or less.

| World | Selection and fit s | Search s | Online nats |
|---|---|---|---|
| 72 | 6.716 | 1.974 | 15766 |
| 73 | 2.276 | 1.923 | 15208 |
| 74 | 2.038 | 1.855 | 15569 |
| 75 | 2.350 | 2.215 | 15013 |

First fit includes optimizer startup. Selection includes computing both
diagnostics. The offline method has access to 24,064 training pairs
per world, including repeated isolated functions. Tasks share teachers,
and these are previously studied development worlds. The tiny errors
are numerical diagnostics, not a precision guarantee. No claim that
the method can decompose composite-only experience.
