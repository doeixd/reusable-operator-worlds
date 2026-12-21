# Does a library still help when the motifs disappear?

Exploratory Tier 0 follow-up on development world 83, order 0. The
affine controls and their radius were fixed in 1d56f21 after inspection
of M1. This is a within-world change of the task distribution. No new
world, neural training or sealed data. No confirmation or population
inference is possible. This is separate from M4 and G1V.

## Comparison chosen before scoring the new panel

Use 24 new ordered triples of three distinct M1 motifs, sampled without
replacement. For each, shuffle the nine primitive indices until every
three-step window differs from all standalone motifs. Exclude all
recorded nine-step programs and the separate probe in M2 sizing, which
also excludes the first 24 M1 tasks. Require 48 unique programs. Use
SeedSequence [6450,83] for the panel and [6451,83,pair index] for each
paired 128 support and 256 query inputs. Pairing fixes the counts of
individual operations, not order effects. The generator and scorer alone
see hidden programs. The held-out pairs do not change either library.

Hypothesis for exploration only. Whole three-step functions may suffice
on new compositions but lose coverage when motifs disappear. If the
flat alternative remains accurate on the same paired inputs, prioritize
a test requiring nonlinear execution. If both methods fail, check flat
execution separately from search before attributing a role to motifs.

Both methods get one labeled example, no repair and one fixed executable
program per task. The whole library enumerates triples of six functions.
Flat search tries lengths one through nine using the original radius.
The reported conditional costs sum 128 predict-before-update losses per
task (zero first prediction, then no more learning, sigma .1, precision
1/256). Count query NMSE below .20 descriptively and report the full
distribution. Primary comparisons are **within solver** across the shift.
The solvers have different setup, search and storage costs. The task
budget, grammar and dictionaries stay fixed across sides for each.
There is no matched-compute comparison between solvers.

## Checks

The two sides need not differ functionally. The support choice can miss,
and a different sequence can succeed on queries. A structural exclusion
alone gives no functional verdict. The original methods both gave 24/24
on the original M1 tasks. With one reused world, there is no discrimination
claim. No threshold here licenses a new run. Before the panel, repeat all
48 archived choices and synthetic cases for lengths 1, 4, 9, empty search
and an exact macro. The check took about 2.5 seconds from local timestamps.
The archived flat search needed 2.89 seconds for 24 deep tasks. Reuse the
precomputed whole functions and inverse maps and keep search single-threaded.
A single short foreground calculation writes one atomic result and refuses
an existing one. An interruption before publication retries from the start.

Run `python -B reports/m1_transfer_20261220/transfer.py --gates` from the
repo root. For reproduction, run without --gates at the original clean
implementation commit, before transfer.json existed. The independent
`score.py` reads transfer.json from this directory, screens all offsets,
re-executes programs on every input, checks the whole support minimum and
the selected flat state match. It does not prove completeness of the range
search. The earlier M1 audit compared two implementations of that search.

## Outcome, December 20, 2026 Eastern

The one-world exploratory run at 60ad8f0 took 6.42 seconds including
gates, from 21:28:44.745 to 21:28:51.164 local. Independent scoring
completed at 21:28:52.090. Each of 24 pairs shared inputs and primitive
counts. Each method used its first pair of input and output vectors to
choose an executable program and made no further changes.

| Library and distribution | Solved | Median query NMSE | Conditional nats | Search seconds |
|---|---:|---:|---:|---:|
| Whole tasks, motif triples | 24/24 | .00315 | 230,162 | .00306 |
| Whole tasks, reordered | 0/24 | 1.92725 | 4,771,787 | .00331 |
| Single steps, motif triples | 24/24 | .00333 | 230,413 | 1.770 |
| Single steps, reordered | 24/24 | .00328 | 230,371 | 1.739 |

The single-step search found one radius hit on each task. Whole-task
predictions were cheap where the required blocks recurred. The search
costs above omit the original map fits (see ../m1_affine_20261220),
compilation, verification and scoring. The whole cache and maps used
483,072 numeric bytes, the single-step bank and inverses 26,112.
The difference in search time precludes an equal-cost claim. Even the
two banks came from different anchor lengths. The paired shift tells
us about coverage of two fixed solvers, without isolating the causal
value of block size.

A post-hoc check in coverage.py evaluated all 216 fixed whole-task
triples on each query set. Across the 24 reordered cases none of 5,184
candidates cleared .20, and even the smallest error was 1.560 rounded.
The positive side had 24 passing candidates across 24 tasks. This is a
finite-set execution bound, never an additional inference method. The
solver never sees these scores. A different search over exactly those
same triples cannot repair these misses. Other program forms remain open.

The write-time review checked task exclusions, seeds, fresh state, 48
original choices, negative controls and denominators. It found that
rechecking the selected flat hit does not establish uniqueness. Reported
hit counts come from transfer.py. The independent score verifies the
chosen trajectory, radius and metrics. The original archive's separate
range-search comparison covered the earlier panel only. The input digests
were added to the scorer during review. Run test_transfer.py, score.py and
coverage.py with Python from this folder's paths at the repository root.
The output files are transfer.json, score.json and coverage.json.
