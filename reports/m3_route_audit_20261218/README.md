# What changed when M3 forked a slot?

Exploratory development audit, 2026-12-18, at c4cc4b2. Keep separate from
M4. Reproduce from the main checkout with
`python reports/m3_route_audit_20261218/audit.py` and
`python reports/m3_route_audit_20261218/verify.py -v`. The output is `audit.json`.
Both archived reports passed their independent scorers again, with matching
protocol fingerprints and exit records. Reproduced byte for byte on
2026-12-20 after M4, including two independent verification tests.
The raw input hashes use LF for the M2 and M3 aggregate JSON on this host.

## Findings

Only w87_s0 and w89_s2 of nine M3 streams actually forked. Every one of their
96 paired tasks was below the .20 deep query NMSE bar in both branches.
Repaired NMSE was lower on all 96. The other seven streams matched exactly
in recorded deep routes and deep errors. There was no threshold rescue.

| Development stream | Distinct programs | Median FCYC/CYC error ratio | Routes changed | Median ratio on changed / unchanged routes |
|---|---:|---:|---:|---:|
| w87_s0 | 43 | .444 | 43/48 | .422 / .673 |
| w89_s2 | 44 | .372 | 40/48 | .293 / .600 |

Within each stream, the largest ratio on a changed route was below the
smallest on an unchanged route (.585 vs .618 and .525 vs .529). The 13
unchanged routes improved too. Assignment to these groups was endogenous.
Both branches subsequently updated the library and task codes during sleep,
so the observed separation cannot isolate the contribution of a route edit.

## What the route records can show

A conflict means one teacher operation appears twice within a single deep
program and has different learner slots in the two positions of its recorded
pre-sleep route. No fixed operation-to-slot function can encode such a route.
There were 78/96 conflicts in the plain cycle, 51 even at the same offset
within a three-step motif. The repaired branch had zero conflicts and all
96 routes agreed with the assignment from its length-one anchors, up from
13/96. Different slots could implement equivalent functions.

As a descriptive test, take the first task per distinct program in each
affected stream, leaving 87. Hold out one entire program and predict its
nine slot indices by majority vote on other programs in the same stream,
with lexicographic ties. Whole motifs seen only at other motif positions
predicted 79/87 plain routes exactly, including 67/71 with conflicts. A
primitive-only lookup predicted 11/87 and a primitive plus within-motif
offset lookup predicted 10/87. These diagnostics use teacher labels after
the fact. The original learner trained on all tasks. This is route decoding,
not a generalization experiment. Even a perfect label match cannot establish
functional equivalence or the routes used after sleep.

The pattern varies. Across all nine M2 streams 148/350 solved CYC tasks
had conflicts. For M3 the counts were 111/430 CYC and 33/430 FCYC. Repeated
programs and streams within each world are dependent. No task-level
significance or population reliability claim is warranted.

## Testable next question

Does repair improve reuse outside the six mined motifs? On development
worlds, reproduce paired post-sleep models behind exact hashes. Freeze them,
log their actual hard routes, and compare on fresh inputs for matched
length-three programs inside and outside the motif set with equal route
search and no repair. Check exposure in training windows and match primitive
frequencies. Establish that the non-motif panel really is unseen before
calling it export. The archived pre-sleep routes alone cannot answer this.
