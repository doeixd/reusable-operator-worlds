# One example selects a working program on the M1 development tasks

Exploratory Tier 0 reanalysis, 2026-12-20, checkout 343a0f2. M1 development
world 83 only. No new worlds, M4 outcomes or changes to frozen decisions.
This is a new comparison on previously examined data. The methods and
thresholds were chosen with knowledge of the generator and M1 findings.

**A simple affine library suffices here, even without mined motifs.**
With one input-output pair and a supplied maximum length of nine, a
search over repeated applications of fitted single-step maps solved all
24 held-out M1 tasks. Its worst query NMSE was .004083. Removing
standalone three-step training tasks or hiding boundaries alone therefore
looks unlikely to make motif discovery necessary on this family.

## Whole-task alternative

We gave the learner the 65 standalone length-three tasks from M1 in their
original order, 64 of the 128 training pairs per task, and the three-block
grammar. We fitted a 16-output affine regression to each task. We retained
a fit when its expected squared difference from each retained function on
standard normal inputs exceeded .20 times that function's expected squared
output. Six survived in each order. Among discarded fits the largest
nearest ratio was .001042 or less. The smallest accepted ratio after the
first fit exceeded 1.77. No teacher labels entered selection.

We enumerated 216 ordered triples of these maps, including repetitions.
After each support example the learner selected the minimum cumulative
squared-error program. The first choice persisted for all 128 examples
on all 24 tasks in both orders. Each task has 256 separate query pairs.
The two orders share those same 24 tasks, including one repeated program.
Use 23 distinct programs and **one independent world** when interpreting
these numbers. The .20 query threshold comes from later motif work.

| Method | Solved after 1 / 8 / 64 / 128 | Median query NMSE at 1 | Median at 128 | New-task nats at 128 |
|---|---:|---:|---:|---:|
| Diverse, order 0 | 24 / 24 / 24 / 24 | .00321 | .00321 | 230,505 |
| Diverse, order 1 | 24 / 24 / 24 / 24 | .00333 | .00333 | 230,770 |
| First six, order 0 | 8 / 8 / 8 / 8 | 1.79040 | 1.64989 | 3,039,220 |
| First six, order 1 | 11 / 11 / 11 / 11 | 1.90549 | 1.62723 | 2,487,333 |
| Direct fit on the new task | 0 / 0 / 24 / 24 | .94917 | .00276 | 482,949 |

First six stores the first six whole-task fits, duplicates allowed.
It uses the same search and has a smaller extraction cost. Direct fit
uses minimum-norm least squares after each prefix. Its strong result at
64 and 128 demonstrates why late accuracy alone obscures the early value
of reuse. This does not establish an advantage over optimized regularized
regression. Direct fit can be unstable near the interpolation threshold.

## Removing the motif grammar

A follow-up used only the first 64 examples of each of 60 length-one
tasks in order 0. The same diversity filter retained six maps. For each
test task, the solver took one pair, tried **every length 1–9** with
repetition and joined forward and inverse states near the midpoint.
It screened by distance within .16 times target norm, chose the best
forward fit among hits and froze that executable sequence. The radius
was picked after seeing the whole-task results. Each test produced one
hit. A cyclic shift of the deep tasks' first output vectors gave no hits
and 0/24 solves with the identity fallback.

| Actual length | Tasks | Distinct programs | Chose correct length | Solved | Median query NMSE |
|---|---:|---:|---:|---:|---:|
| 3 | 65 | 6 | 65 | 65 | .00120 |
| 4 | 64 | 41 | 64 | 64 | .00157 |
| 5 | 63 | 55 | 63 | 63 | .00184 |
| 9 | 24 | 23 | 24 | 24 | .00339 |

The shorter tasks belonged to the original neural training stream. They
were withheld from this affine estimator. Only the 24 deep tasks were
fresh for both. Their selection used one pair per task, with no query
feedback, repair or shared updates. Scoring tested the resulting
functions, allowing a different internal basis. This shows example-based
length and route selection within a supplied straight-line grammar.
We supplied the anchor filter, map family, diversity test, allowed depths,
inverse search and tolerance. It says nothing about learned writing,
branching, discovery without anchors or cross-family transfer.

## Cost and checks

New-task nats sum predict-before-update costs over 24 × 128 examples,
16 outputs, first prediction zero, Gaussian sigma .1 and the project's
1/256 precision correction. The flat search scored 230,870 nats.
The raw Gaussian values, which can be negative, are in the verification
files. Library acquisition cost in nats for a full lifetime was **not**
measured. These are conditional costs of serving the new tasks.

| Method | Setup seconds | Deep search / fit seconds | Scoring seconds | Persistent numeric payload |
|---|---:|---:|---:|---|
| Diverse 0 / 1 | .015 / .011 | .131 / .148 | .012 / .014 | 13,056 bytes plus 470,016 cached |
| First six 0 / 1 | .002 / .003 | .131 / .121 | .012 / .012 | same |
| Direct | <.001 | .260 | .011 | no shared library |
| Flat | .033 | 2.886 | .016 | 26,112 bytes including inverses |

Times are observations on a busy host for these particular implementations.
Search includes 128 prefix predictions for whole-task and direct methods.
Flat searches once and charges the remaining predictions to scoring.
Flat search across all 216 tasks took 23.68 seconds excluding setup and
scoring. No repair or writer was used. Storage excludes runtime structures,
support buffers, code, metadata and task-local selections. Input reconstruction
and verification are outside the timers. The methods consume different parts
of the original stream. There is no matched total cost or break-even claim.

Independent checks used the project stream builder, pseudoinverse fits,
sequential execution, a second search using a 3-coordinate projection
with full-distance filtering, and independent query and log-loss formulas.
Both checks passed. Reviewing the construction caught a scope issue with
the shorter tasks and a cost difference between the search timers, both
disclosed above. The original M1 sizing results remain separate. This
audit never reloads or modifies historical neural weights.

## A family where this shortcut must fail

For each of the 320 archived G1V development tasks, the part of the query
target outside the span of the inputs and a constant column already costs
at least .35458 NMSE. Any single fixed composition of affine maps stays in
that span, independent of how it was found. The calculation in bound.md
uses no fitted predictor. Two projections, QR on augmented inputs and SVD
on centered inputs, agree within 1e-11. See bound.json.

| G1V world | Minimum affine error bound | Median bound | Neural median | Neural tasks below .20 |
|---|---:|---:|---:|---:|
| 71 | .35459 | .37295 | .06732 | 63/64 |
| 72 | .35922 | .37322 | .05426 | 64/64 |
| 73 | .36204 | .37524 | .05759 | 64/64 |
| 74 | .35459 | .37715 | .05821 | 64/64 |
| 75 | .35802 | .37526 | .05656 | 64/64 |

The archived RR_SLEEP terminal beats its task-specific bound on all
320 query sets. Its one miss at .20 had NMSE .293. This is a descriptive
comparison with **trained depth-three tasks** in a different generator.
It does not establish fresh composition. G1V still failed the registered
.05 formation criterion in all five worlds. No change to the closure.
The .20 reference here helps interpret the M1 shortcut only. Nonlinear
features or input-dependent selection can escape this bound.

## Reproduction and decision

From the main checkout use the same ROW installation with NumPy and SciPy.
Each method file contains one executable Python block. The two scoring
checks read the supplied JSON. Run the following in PowerShell 7.

```powershell
$dir = 'reports/m1_affine_20261220'
$inputs = 'reports/m1_whole_task_20261219/inputs'
foreach ($name in 'audit','verify','flat','verify_flat','bound') {
    $code = ((Get-Content -Raw "$dir/$name.md") -split '\x60\x60\x60')[1] -replace '^python',''
    $extra = @()
    if ($name -eq 'verify') { $extra = @("$dir/result.json") }
    if ($name -eq 'verify_flat') { $extra = @("$dir/flat.json") }
    $code | python -B - $inputs @extra
    if ($LASTEXITCODE -ne 0) { throw $name }
}
```

The first and third blocks emit fresh equivalents of result.json and
flat.json to stdout. Timings vary. The other two emit verified.json and
verified_flat.json equivalents, binding each to its raw result digest.
The last block emits bound.json. The input digests assume the original
file bytes including line endings (CRLF on the two M1 source reports and
LF on G1V). The archived input snapshots and result bytes are pinned.

**Next test.** For a separate development design, assess fresh depth-three
compositions on a frozen nonlinear library, starting with a verified
reconstruction of one G1V terminal if available. Exclude every trained or
probed program. Check execution first with an evaluation-only reference,
then let ordinary search select among learned slots using nested supports.
Include a simple nonlinear predictor from scratch. Compare at common cost,
charging training, storage, search and repair. If execution fails, stop
before testing more difficult synthesis. If ordinary search saturates, a
writer needs a total-cost advantage. This is a proposal, with no new plan,
seed allocation or reopening of the failed G1V formation test.
