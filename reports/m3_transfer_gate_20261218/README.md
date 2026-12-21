# Can M3 test composition on new programs?

Exploratory Tier 0 audit of development records, 2026-12-18 at 343a0f2. At the time of the audit M4 was reserved. No change to its hypothesis, code, search or decision rule. No sealed outcome was read.

**Recommendation. Reserve motif pairs before training.** The current streams give ample unused programs but very few in which both joins are unfamiliar. A simpler competitor can store whole solved length-three tasks because the generator presents every motif that way. Test that competitor before claiming an advantage from discovering subprograms.

# What was available to learn

Each development world has six motifs. Every one appeared alone in the stream, between 4 and 16 times per motif across the six worlds. The learner receives the length of each task. It never needs teacher IDs to collect the routes of standalone length-three tasks. The extent to which those routes suffice is unmeasured.

Below, a join is a pair of motifs in execution order. A join counts as familiar if its six primitive IDs occur together at **any** offset within one previously presented program. The audit excludes complete programs from the stream and the separate novel-composition probe, and also includes the probe when counting window exposure. This is a conservative syntactic screen. The probe adapts only task state. Teacher labels here describe the evaluation set and play no role in learner decisions.

| Development world | Distinct deep programs in stream | Unseen with 0 new joins | 1 new | 2 new | Matched trios |
|---|---:|---:|---:|---:|---:|
| M2 84 | 45 | 147 | 24 | 0 | 7 |
| M2 85 | 45 | 149 | 20 | 2 | 0 |
| M2 86 | 45 | 136 | 34 | 1 | 10 |
| M3 87 | 43 | 108 | 58 | 7 | 11 |
| M3 88 | 43 | 139 | 32 | 2 | 10 |
| M3 89 | 44 | 150 | 20 | 2 | 0 |

The denominator is 216 possible ordered triples per world, with replacement. Count each world once because its three orders use identical tasks. Of 518 unused M3 programs, 397 have two familiar joins and only 11 have two new joins. In worlds 85 and 89 every two-new-join program repeats one motif three times. Even a weaker comparison fails there. The last column counts unordered trios of three distinct motifs with two unused permutations, one containing exactly one new join and the other none. For a separate length-three export test, the number of motifs admitting an entirely unseen reordering with the same primitive multiset is 4/6, 4/6 and 3/6 in M3. Some reorderings are shared. See `worlds.*.unseen_permutations`.

# How much did search refinement change the recorded routes?

In `m2_motif_cycle.choose_cyc`, enumeration takes the first strict minimum on 64 retained examples. Polish starts with the same arithmetic and only accepts strict improvements. If the wake route was rejected and the final support MSE exactly equals the enumerated minimum, the stored pre-sleep route is the enumerated winner. Restricting the alphabet to its first k entries preserves that winner whenever all three aligned blocks survive. This also preserves the relative order of any tied candidates. The argument is conditional on deterministic execution of the same arithmetic. A failed check leaves the alternative unresolved.

| Record | Tasks | Terminal solves | Same route certified at k=5 | k=6 | k=12 | Solves among k=12 matches | Full streams matched at k=12 |
|---|---:|---:|---:|---:|---:|---:|---:|
| M2 CYC | 432 | 350 | 228 | 324 | 369 | 346 | 5/9 |
| M3 CYC | 432 | 430 | 235 | 397 | 429 | 429 | 7/9 |
| M3 FCYC | 432 | 430 | 235 | 417 | 430 | 430 | 8/9 |

All 430 M3 FCYC tasks below .20 terminal query NMSE already had their recorded pre-sleep route after enumeration. Both exceptions are w88_s0, deep indices 22 and 28 (zero-based), both above the solve bar. One kept its wake route. All 13 additional misses at k=6 are w88_s1, where rank seven matters. The five-entry check and M2 failures demonstrate that this test can fail. The k values were inspected post hoc. The six-entry cap uses researcher knowledge of generator size.

FCYC spent 2,266,704 recorded polish candidate evaluations in M3, following 746,496 enumerated leaves. These counts have different costs because enumeration shares prefixes. They are not timings. The counterfactual result concerns **route selection before sleep**. A different assignment on even one task can alter the shared library during sleep. No solve rate, wall-time saving, fork effect or transfer gain is established for a cheaper learner. The 48 deep tasks in each stream were already trained on. Neither the length-nine grammar, three aligned blocks, nor search was learned.

# Proposed development test, unregistered

The following construction was checked structurally against the six archived motif sets only. It requires a new training stream. No examples were generated and no learner was evaluated on it.

1. Index the six motifs cyclically. For this feasibility check only, use lexical order. In a prospective design fix a seeded permutation independently of outcomes and rerun the exposure checks before training. All indices and offsets are hidden from learners.
2. For each start index, train on the eight triples with one step from {0,3} and one from {4,5} in either order, modulo six. These give 48 distinct training programs.
3. Test the four ordered step pairs in {1,2} squared per start. Pair each program A B C with C B A, preserving internal motif order. All 48 evaluation programs are absent from training. Within each pair the motifs and primitive counts are identical. Each motif occurs eight times per training position and four times per position on each evaluation side. In all six checks each forward join occurred zero times in the proposed deep stream, including off-boundary windows. Each reverse join occurred four times. Short tasks have length at most five. Exclude future tests from all probes and check actual examples, IDs and windows again. Changing order can change intrinsic execution difficulty. Report a paired execution reference and retain every failure.
4. First freeze the entire learned library, including any repairs, before new tasks. Supply depth and segmentation in this first test. Give an opaque ID, fresh state and identical nested support sets. Compare exact enumeration of mined motifs against a dictionary of rerouted whole length-three tasks with the same count cutoff and cap, a random dictionary of matched size, and primitive descent with one- and two-position polish. Include enumeration alone. No search may use evaluation labels. A diagnostic oracle can assess execution separately. If whole tasks suffice, remove standalone examples in a separate matched design before pursuing a claim about mining.
5. Measure paired query NMSE and the number below .20 after 1, 2, 8 and 64 examples on disjoint queries. Score each incoming example before using its label. Charge wake, short rerouting, fork, sleep, extraction, search, any refinement, and storage separately. Compare at equal total compute including setup, with actual timings and stored bits. Use worlds as independent units. Size the budget and decision rule on development data before freezing anything. This tests example-based selection and transfer under a supplied grammar. Learned writing and inference of boundaries remain separate questions.

# Evidence and checks

Run `& ./reports/m3_transfer_gate_20261218/census.ps1` in PowerShell 7 from the checkout root to print JSON. Compare parsed records with `census.json` ignoring object key order. The census needs the saved M2/M3 work folders, durable cells, reports and the source digests in `reports/m3_route_audit_20261218/audit.json`. It checks archive exits, score agreement flags, durable records, task identities, common programs across orders and exposure. Inputs and per-stream exceptions are in the JSON. No new scorer was run for a verdict. An independent recount from durable cells and program files used substring membership, rank lookup and enumeration of all 216 triples to verify the counts and proposed split. The two study implementations were unchanged from their respective run commits.

Double-checking found that M2 w86_s0 has two alphabet entries absent from the recorded top-20 frequency dictionary. The miner breaks ties lexically and the diagnostic counter uses encounter order. Unknown counts are null, never zero. Prefix membership uses the actual stored ordered alphabet. The audit also includes synthetic checks for a missing word, wake ties, strict improvements and off-boundary windows.

Reproduced from local development artifacts on December 20. The separate model replay proposal remained unexecuted and contributes no evidence. The M1 affine audit tests a different learner. See reports/m1_affine_20261220/README.md.
