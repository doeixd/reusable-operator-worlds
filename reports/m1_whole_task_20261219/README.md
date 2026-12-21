# Whole short tasks cover every winning M1 route

Exploratory Tier 0 audit, 2026-12-19. Development records only. Source code
470a8e8, sizing reports 1465cb6. Audited at 343a0f2 during M4. No training,
model reload, new examples, sealed outcomes or changes to a frozen protocol.

**M1 tested a real but limited form of fresh-task inference.** In development
world 83 a frozen library executed new nine-step tasks from 128 support pairs
each. Every training task and the separate probe were at most five steps.
Both six-step joins were therefore unseen within a task. We supplied the
operator family, anchors, training depths, three aligned blocks of length
three, search and refinement. Search chose slot sequences. This leaves
learning a writer, segmentation and transfer to a new family open.

## Query correction

Two orders shared 24 test instances, including 23 distinct programs. The
generator uses the same program and example seeds across orders. Each
instance has 256 query examples. The counts below describe repeated
evaluations in one world. The .20 cutoff comes from later motif work and
is descriptive here. Compare the archived query NMSE values directly.

| Order | MINED median | MAPPED median | MINED lower / equal / higher | MINED below .20 | RANDOM and INCUMBENT each below .20 |
|---|---:|---:|---:|---:|---:|
| 0 | .041354 | .041354 | 0 / 24 / 0 | 24/24 | 0/24 |
| 1 | .033388 | .033611 | 6 / 16 / 2 | 24/24 | 0/24 |

PROGRESS.md lines 9719–9721 overstate the result. In order 1, rows 13 and
21 (one-based) had higher query error by .001622 and .000380. Their support
MSE was also higher. All eight changes replaced the diagnostic anchor image
(11,11,3) of motif 332 with (10,4,4) wherever that aligned motif occurred.
The first was absent from the mined menu. A direct swap needs three slot
changes. Enumeration plus one- and two-position polish left every selected
route unchanged. This does not establish a general advantage for either
basis. MAPPED uses hidden programs and is an evaluation reference only.

## What a whole-task dictionary could express

Count post-sleep learner routes of length-three tasks only, require at least
three occurrences and take the first six by decreasing count then ascending
numeric slot tuple. The cap of six uses generator knowledge and was chosen
post hoc. No teacher labels would be needed to implement this competitor.
We used teacher diagnostics to **bound** its contents because the saved
hard_routes.json files are from wake. They include an extra five-step probe,
which we verified and excluded.

Both orders have 65 standalone tasks. The top six whole routes after sleep
must equal the first six mined blocks as a set. For order 0 every one of the
192 shallow routes equals the anchor mapping. For order 1 the bound follows
from four recorded facts.

1. Of 192 shallow tasks, 31 differ from their anchor mapping. Of the 29
   containing 332 anywhere, at most three can match because its image was
   omitted from the 20 most frequent windows and the last count was three.
   Hence at most five mismatches lie outside those 29.
2. The other five standalone motifs have 8–12 standalone tasks apiece. Each
   retains at least three mapped whole routes even if all five outside
   changes fell on that motif.
3. The alternate (10,4,4) occurs 29 times. It contains slots absent from the
   anchor mapping and cannot overlap itself within five steps. Those are
   29 distinct mismatches. At most 20 are in longer tasks containing 332
   and at most five in other tasks. At least four are whole routes on the
   nine standalone 332 tasks.
4. Only two mismatches can lack the alternate. Thus any extra standalone
   route apart from (11,11,3) occurs at most twice. That image can occur
   at most three times and loses a numeric tie to every one of the six.

An independent enumeration checked all 60 feasible aggregate allocations
under these relaxed constraints. Each of the 48 recorded enumeration winners
belongs to the resulting 216-candidate set. Since it is a subset of the
original 1,728, the minimum support MSE is unchanged under identical
arithmetic. **A tied minimum could select a different executable program.**
The archive lacks runner-up scores. No independent whole-task solver was run.
Using wake routes instead covers just 5 and 6 winners. Restricting to the
first five mined entries covers 15 and 15. These are membership checks only.

## Cost and interpretation

The two runs logged 2,057 and 2,075 seconds through formation, including wake,
short rerouting and sleep. Wake cumulative Gaussian costs were 62.94M and
55.74M nats. MINED search plus polish over 24 tasks took 102.61 and 101.17
seconds versus 527.72 and 527.53 for incumbent descent plus polish. Mining
and query scoring fall outside those arm timers. MINED evaluated 125,928
polish candidates per order without a route change. A six-entry menu has
216 leaves versus 1,728 and 72 versus 144 payload bits at four bits per slot,
excluding metadata, library, replay and codes. Enumeration shares prefixes.
These counts cannot price end-to-end speed or amortization. Fresh support
prequential costs are unavailable. No matched-total-cost verdict follows.

## Checks and preservation

From the checkout root in PowerShell 7, run the following with this directory
as $dir. Both source and snapshot modes reproduced the same JSON on this host.
Hashes record raw Windows file bytes. Preserve original line endings.

```powershell
$dir = 'reports/m1_whole_task_20261219'
& "$dir/audit.ps1" -Snapshot
& "$dir/verify.ps1"
& "$dir/panel.ps1" -Snapshot
node "$dir/verify_panel.mjs"
```

audit.ps1 checks raw report and program digests, fingerprints, task identity,
probe, denominators, logs, support, routes, query values and controls. Omit
-Snapshot for the original untracked input files. verify.ps1 rebuilds all
216 candidates and checks the count bound separately. The sizing archive
has stdout and empty stderr, with no independent exit or post-sleep model
record. Keep this exploratory. See PANEL.md for the harder comparison.
The correction is appended to PROGRESS.md and PREDICTIONS.md on December 20.
The separate affine control in reports/m1_affine_20261220 uses fitted
whole-task functions rather than the neural route dictionary.
