# M4 verification, 2026-12-20 Eastern

The nightly supervisor ran commit 343a0f283c9b76842586996def6ef98aed05be87
from December 18 to 20. See M4_INDEPENDENT_WORLDS_PLAN.md and its incorporated
protocol. This archive includes the full cells, operational files, the
restart proof under dry/, and a post-run review. The aggregate and registered
score are the sibling files m4_sealed_motif_cycle_v2.json and
m4_sealed_motif_cycle_v2_score.json.

From the repository root in PowerShell, write a fresh score to a separate
location. The scorer compares each durable cell and the exit to the
aggregate before recomputing the rule.

```powershell
$a = 'reports/m4_sealed_motif_cycle_v2_20261218'
python -m row.experiments.score_m4_sealed_motif_cycle --root $a --out artifacts/m4_recheck.json
python "$a/review.py"
```

review.py is a post-run check specific to this complete positive archive.
It checks the interrupted file, dry reproduction, anchor, single submissions,
pairing, integer thresholds and joint count. It does not replace the frozen
scorer. review.json was generated with --work, which additionally requires
the untracked original lifetime folders. It checks the resolved fingerprints,
timestamps, finite tensor-only wake states, library parameter digests, program
and task IDs, and every cumulative wake cost from the online records. Only
the wake has a saved model. This review did not reconstruct post-sleep weights
or regenerate sealed worlds. Preserve the bytes of the dry cell files.

The registered scorer rerun was byte-identical. Both manifests' 7 input
and 12 implementation digests matched at launch commit review. The tests
in test_m4_sealed_motif_cycle.py and the preregistration, adequacy and
invalid-artifact guards passed. Operational pauses after 13 and 27 cells
include the anchor. The ETA used the total completed count since inception
against elapsed time since resume, so use the timestamps in run.log.
The third night's last cell was submitted at 00:36 UTC and the runner
exited at 02:03 UTC on December 21. Supervisor completion was 21:03 Eastern
on December 20. No early stop.

## Interpreting the result

All 30 independent worlds formed, solved and gained together. A solve is
at least 39 of 48 deep tasks below .20 query NMSE. Each task was trained.
The 8 rescues and 0 harms are world-level threshold transitions. For the
task-level comparison, join CYC and FCYC by deep ID within world and count
strict transitions across .20. There were 251 gains and 6 losses. FCYC
missed 6 tasks in w1130, 5 in w1140 and 4 in w1153. The 1,440 tasks are
dependent. See PREDICTIONS.md for scope and PROGRESS.md for cost details.
