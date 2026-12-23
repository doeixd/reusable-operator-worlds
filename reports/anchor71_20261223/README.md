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
