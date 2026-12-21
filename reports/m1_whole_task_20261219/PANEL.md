# Can a fresh task require parts that never appeared alone?

Exploratory design screen, 2026-12-19. Use a shallow-only training stream
like M1. This is a count of possible panels on existing development program
lists. It creates no worlds, training data, held-out examples or verdicts.

**There is room for a harder test, with a strong shortcut.** Each development
world supplies 57–96 disjoint pairs satisfying the strict screen below, enough
for a 24-pair pilot. Every eligible embedded block also occurred as a prefix
or suffix of a short program. Even with zero credit for internal windows,
a large enough dictionary can represent the same targets. The meaningful
question is what selection buys at a fixed budget.

## Construction and bounds

Take the 316 length-one through length-five tasks from each development
stream 0 in M2 sizing and M2/M3, worlds 83–89. The world 83 multiset agrees
with the original M1 training programs. Exclude the 48 recorded deep programs
and separate nine-step probe per world from both sides. These exclusions
avoid repeated full programs. Novel joins here are relative to a **new
shallow-only lifetime**. A model trained on M2/M3 could already have seen
the joins. It would answer a different question.

- The reference is an ordered triple of three different standalone
  length-three programs. Each world has six possible blocks.
- The challenge is an ordered triple of three different embedded blocks.
  Each block occurs in at least three distinct length-four or length-five
  programs, counting a program once even when its tasks or windows repeat.
  No standalone three-step program may occur at any offset within the
  resulting nine steps. This also blocks shifted alignment with whole triples.
- Pair by exact multiset of all nine primitive IDs. Each multiset forms a
  complete bipartite graph. Take the smaller side's count, sum over multisets,
  and use each program at most once. The JSON stores example matchings.
  Matching does not equalize order effects, execution drift or frequency.
  A world is the independent unit.

| World | Pairs, all windows in ≥3 distinct programs | Multisets | Pairs, edges in ≥3 distinct programs | Blocks | Edge hits at equal block count | Optimistic pairs at M1 cap |
|---|---:|---:|---:|---:|---:|---:|
| 83 | 57 | 8 | 0 | 18 | 11–14 | 12 |
| 84 | 82 | 17 | 62 | 25 | 13–24 | 13 |
| 85 | 72 | 10 | 24 | 21 | 13–16 | 20 |
| 86 | 96 | 14 | 0 | 25 | 17–24 | 12 |
| 87 | 78 | 16 | 0 | 17 | 4–12 | 4 |
| 88 | 61 | 13 | 38 | 21 | 14–17 | 14 |
| 89 | 85 | 12 | 14 | 22 | 14–21 | 5 |

The first two pair counts allow separate matchings. The edge-only column
requires recurrence as an endpoint in three distinct programs. The block
count is the number of eligible embedded types before assembling pairs.
The edge hits column ranks all 68–80 non-standalone endpoint types by
distinct programs and retains the 17–25 types allowed by the Blocks column. It counts eligible
types retained, with worst and best ties at count two. These are structural
counts in teacher coordinates. No learner received these menus.

The last column is a different sensitivity check. Suppose all short routes
follow a fixed one-to-one slot map. Rank all windows by total occurrence
as in M1. Whole triples take the first six places. Admit **every tie** for
place 12, even if this exceeds capacity, and allow repeated source programs.
Even this relaxation supplies fewer than 24 matched pairs per world. M1
stream 0 had the required mapping. Its actual six additional entries allow
ten strict pairs. The bound need not hold with another basis. Additional
18-entry sensitivity and unrestricted counts are in panel.json. Counts with
ties are sets of possibilities, never observed learner performance.

## Next decision, unregistered

1. After M4 releases the checkout, first reproduce the M1 post-sleep state
   on development data. Require agreement with the historical diagnostics,
   routes, support losses and query scores. Record the missing post-sleep
   routes, parameters, tied minima and independent solver results. Check
   whole-task enumeration on the original panel and isolate any differences.
2. For a prospective pilot choose matched pairs independently of the learner.
   Freeze all learned state before fresh tasks. Supply lengths and boundaries,
   hide task type and all teacher information, and reset task state. Compare
   full-window and edge-only extraction from learner routes, a whole-task
   dictionary with spare budget for primitive search, random blocks, and
   descent plus one- and two-position repair. Give every method the same
   mixed panel, shared support prefixes and total compute. Include a cheaper
   method that screens a larger set with one example before refining.
3. Score the first proposal and subsequent predictions before updates.
   Record held-out NMSE after 1, 2, 8 and 64 supports, predict-before-update
   nats, formation and extraction, search, repair, scoring and storage.
   Compare new tasks solved per total cost with failures included. Measure
   execution difficulty on both sides using a separate reference. Check for
   functional alternatives even when the exact sequence is absent.
4. If endpoints or ordinary search match at equal total cost, drop the
   claim that interior mining helps. If all methods and the execution reference
   fail, revisit task difficulty. A positive result would still concern a
   deliberately recurrence-rich target distribution with supplied grammar.
   Since eligibility itself uses window frequency, recovering these blocks
   by counting cannot establish general abstraction discovery. Test another
   distribution before making a transfer claim.

This screen complements the reserved-join design in reports/m3_transfer_gate_20261218.
It changes the block distribution and removes deep training altogether.
No seeds allocated. No preregistration. Thresholds and costs need sizing.

## Verification

panel.ps1 reads existing development lists and checks their raw digests
against the M3 census or pinned M2 sizing inputs. Its -Snapshot mode uses the
compact source lists embedded in panel.json. Both paths matched. The
independent JavaScript reconstruction in verify_panel.mjs checks membership,
counts, collisions, exclusion, multiset equality and non-reuse, and evaluates
the equal-size edge baseline. Its calculation ran in V8 on the saved JSON.
The Node wrapper reproduced verified_panel.json on December 20. The M1
stream-0 diagnostic menu comes from the sizing report in the PowerShell
check. The JavaScript recount uses that supplied menu.
