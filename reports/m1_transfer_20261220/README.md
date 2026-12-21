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
