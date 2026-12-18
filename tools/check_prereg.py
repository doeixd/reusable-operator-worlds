"""Preregistration-as-code: verify the audit trail mechanically.

Checks:
1. Every file listed in FROZEN has no changes since its freeze commit.
2. Every artifact/report path cited in a STATUS annotation of the V2 spec
   exists on disk (or is explicitly marked as external).

Run from the repository root: `python tools/check_prereg.py`.
Exit code 0 = trail verifies; 1 = violation (printed).
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

# Freeze commit = the commit after which the file may no longer change.
# EXPERIMENT_PLAN.md was a living document during development by design;
# its invariant is stillness from the last pre-confirmation edit (d655ce0,
# which precedes the confirmation freeze e0b0552) onward. The checker's
# first run caught exactly this distinction and the manifest was corrected
# with this justification (PROGRESS.md, 2026-08-18).
FROZEN = {
    "neural_library_learning_v1_experimental_spec.md": "e1be00a",
    "EXPERIMENT_PLAN.md": "d655ce0",
    "CONFIRMATION_PLAN.md": "e0b0552",
    "V2_CONFIRMATION_PLAN.md": "085b1a3",
    "V3_CONFIRMATION_PLAN.md": "bcc8319",
    "V4R_CONFIRMATION_PLAN.md": "2aec65c",
    "V5_CONFIRMATION_PLAN.md": "1ed227d",
    "V6R_ADAPTATION_GEOMETRY_PLAN.md": "4c1bfaa",
    "H39_EXISTENCE_PLAN.md": "16906ff",
    "H39_PILOT_PLAN.md": "108df94",
    "H39B_PSLOT_PILOT_PLAN.md": "a6f9b4a",
    "H39C_KSWEEP_PLAN.md": "061b912",
    "H39D_CAPACITY_PLAN.md": "05ccaa0",
    "H39_CONFIRMATION_PLAN.md": "5ee3f5d",
    "H39_NEXT_STEPS_PLAN.md": "eec41b2",
    "H47_MEMBERSHIP_PLAN.md": "1d3902a",
    "H48B_WIDTH_SWEEP_PLAN.md": "525baac",
    "H49_DISCOVERABILITY_PLAN.md": "5302c92",
    "H50_REORGANIZATION_PLAN.md": "0b1b5e9",
    "E5_SYNTHESIZER_PLAN.md": "72a4ae6",
    "E5_1_SEARCH_SCALING_PLAN.md": "8e66828",
    "E6_MACRO_PLAN.md": "ab81b01",
    "E6_2_COMPILED_MACRO_PLAN.md": "ebec48e",
    "E9_PARTIAL_COVERAGE_PLAN.md": "bc121b0",
    "ROTATED_SUBSTRATE_SPEC.md": "9c4c136",
    "G5R_DIAGNOSIS_PLAN.md": "7c9fd8f",
    "G5R_DIAGNOSIS_CORRECTION.md": "c4e557d",
    "G5R_INTERFERENCE_PLAN.md": "16bd2e1",
    "EXPORT_CONFIRMATION_PLAN.md": "4b1f8cd",
    "E3_PROGRAM_ECONOMY_PLAN.md": "97f2413",
    "E8_LENGTH_PLAN.md": "473d34b",
    "E2_COMPOSITION_PLAN.md": "36d7dbf",
    "E1R_RECURRENCE_CONTROL_PLAN.md": "bed3b91",
    "E1_FROZEN_EXPORT_PLAN.md": "dc161fc",
    "E0_PHASE0_AUDIT_PLAN.md": "bc744a2",
    "EXPORT_BRANCH_PROGRAM.md": "336309c",
    "H53_PARALLEL_FORMATION_PLAN.md": "68688b7",
    "H51_REORGANIZABILITY_PLAN.md": "15c252b",
    "RF0A_SEMANTIC_RECOVERABILITY_PLAN.md": "0a787d2",
    "RF0_ROLE_FILLER_PROTOCOL.md": "0a787d2",
    "RF0B_SEMANTIC_MOTIF_PLAN.md": "ded346e",
    "SO0_CENSUS_PLAN.md": "1c04ebf",
    "SO1_BUDGET_BRACKET_PLAN.md": "d19b422",
    "SO1_RESTART_AMENDMENT.md": "c56e7f6",
    "SO1_ANCHOR_DIAGNOSTIC_AMENDMENT.md": "7587a5a",
    "SO1R_ROUTE_ONLY_PLAN.md": "cf32b61",
    "J0_LIBRARY_QUALITY_CENSUS_PLAN.md": "967ca78",
    "J0_AMENDMENT_1.md": "0e37ec8",
    "J1_SEARCH_IN_THE_LOOP_PLAN.md": "7e7ff1b",
    "J1C_LENGTH_CURRICULUM_PLAN.md": "77984dd",
    "J1CR_REPLICATION_PLAN.md": "9d62cc7",
    "J2A_STAGED_LIBRARY_AUDIT_PLAN.md": "8913ed4",
    "SO2_ONLINE_GATE_PLAN.md": "6347243",
    "SO2_AMENDMENT_1.md": "77412e8",
    "SO2_AMENDMENT_2.md": "14a71b4",
    "SO3_STAGE3_CONSOLIDATION_PLAN.md": "462e5cd",
    "SO4_B2_RETEST_PLAN.md": "eba13b0",
    "SO4_AMENDMENT_1.md": "4968698",
    "O2_ONLINE_ANCHOR_RELIABILITY_PLAN.md": "b3c1c85",
    "O3_ONLINE_SLEEP_CONFIRMATION_PLAN.md": "5120482",
    "O4_SEALED_CONFIRMATION_PLAN.md": "397aa88",
    "O6_SEALED_REROUTE_CONFIRMATION_PLAN.md": "666f961",
    "O8_INSTREAM_REROUTE_PLAN.md": "b693ea2",
    "O9_SEALED_ONLINE_PLAN.md": "0b9df24",
    "O10_REROUTE_WAKE_SLEEP_PLAN.md": "264abd1",
    "O11_SEALED_INSTREAM_SLEEP_PLAN.md": "a517af7",
    "D1_DEPTH4_FORMATION_PLAN.md": "f930710",
    "D2_DEPTH5_FORMATION_PLAN.md": "89f72bc",
    "B1_BRANCH_2X2_PLAN.md": "0e61c5e",
    "B1G_GRADIENT_BRANCH_PLAN.md": "d511b7c",
    "B1_ONLINE_PLAN.md": "721f185",
    "B2_ONLINE_PLAN.md": "3eb82d6",
    "B2_ONLINE_V2_PLAN.md": "50aea61",
    "B2_HARD_PLAN.md": "1f50c1a",
    "B2_HARD_V2_PLAN.md": "ee18fa5",
    "B1_HARD_PLAN.md": "f896445",
    "B2_DEPTH2_PLAN.md": "223b1d1",
    "SC0_ANCHOR_DOSE_PLAN.md": "68f994d",
    "SC0B_ANCHOR_THRESHOLD_PLAN.md": "8402b2b",
    "B2_SEALED_CONFIRMATION_PLAN.md": "3efb101",
    "G0_GENERATOR_CENSUS_PLAN.md": "56e0d78",
    "G1_FORMATION_PROBE_PLAN.md": "c51b967",
    "G3A_INFERENCE_CENSUS_PLAN.md": "92e1b68",
    "G3B_NOISE_CENSUS_PLAN.md": "3fd6a92",
    "G0F_FORM_CENSUS_PLAN.md": "ff33942",
    "G1T_TANH_FORMATION_PLAN.md": "536be74",
    "G1S_TANH_SIZING_PLAN.md": "7069f26",
    "G1S2_TANH_BUDGET_PLAN.md": "914c3c9",
    "G1R_TANH_REROUTE_PLAN.md": "fcf64a4",
    "G1V_TANH_PROBE_PLAN.md": "4ed1d3a",
    "SY0_SEARCH_BUDGET_CENSUS_PLAN.md": "eb74dbb",
    "SY1_ROUTE_DIAGNOSIS_PLAN.md": "43c3cfb",
    "CF0_LOOP_STRUCTURE_CENSUS_PLAN.md": "33f25ae",
    "M0_MOTIF_OPPORTUNITY_CENSUS_PLAN.md": "2477026",
    "M2_MOTIF_CYCLE_PLAN.md": "3c093fe",
    "M3_FORK_CYCLE_PLAN.md": "665a7bf",
    "M4_SEALED_MOTIF_CYCLE_PLAN.md": "52cbefe",
    "M4_INDEPENDENT_WORLDS_PLAN.md": "25a586a",
}

#: STATUS-cited paths acknowledged ABSENT from this disk, each with its reason. The module
#: docstring has always allowed "explicitly marked as external"; this is that mark. Every entry is
#: printed on every run, so an absence can never pass silently, and a path listed here that DOES
#: exist is reported too (the entry is stale and should be removed).
ACKNOWLEDGED_ABSENT = {
    "artifacts/v2_compiler/": (
        "untracked V2 directory deleted by the PI on 2026-10-04 to free disk space (confirmed by the PI 2026-10-05); results stand in row_v2_experimental_spec.md STATUS and the tracked reports; regenerable from committed code and seeds"),
    "artifacts/v2_consolidation/": (
        "untracked V2 directory deleted by the PI on 2026-10-04 to free disk space (confirmed by the PI 2026-10-05); results stand in row_v2_experimental_spec.md STATUS and the tracked reports; regenerable from committed code and seeds"),
    "artifacts/v2_consolidation_gate2/": (
        "untracked V2 directory deleted by the PI on 2026-10-04 to free disk space (confirmed by the PI 2026-10-05); results stand in row_v2_experimental_spec.md STATUS and the tracked reports; regenerable from committed code and seeds"),
    "artifacts/v2_hyper_rho09/": (
        "untracked V2 directory deleted by the PI on 2026-10-04 to free disk space (confirmed by the PI 2026-10-05); results stand in row_v2_experimental_spec.md STATUS and the tracked reports; regenerable from committed code and seeds"),
    "artifacts/v2_gelu_crossover/": (
        "untracked V2 H6 GELU sweep (runs 2026-08-18); found missing from disk 2026-10-03, before "
        "that day's cleanup; results recorded in row_v2_experimental_spec.md H6 STATUS and SPEC_AUDIT.md; "
        "produced by CLI lifetime runs whose arguments are not in the repo, so not regenerated"),
}

STATUS_PATH_PATTERN = re.compile(
    r"(?:artifacts|reports)/[A-Za-z0-9_./-]+"
)


def frozen_files_unchanged() -> list[str]:
    violations = []
    for path, commit in FROZEN.items():
        result = subprocess.run(
            ["git", "diff", "--stat", commit, "HEAD", "--", path],
            capture_output=True,
            text=True,
            check=True,
        )
        if result.stdout.strip():
            violations.append(
                f"FROZEN FILE CHANGED since {commit}: {path}\n{result.stdout}"
            )
    return violations


def status_paths_exist() -> list[str]:
    violations = []
    spec = Path("row_v2_experimental_spec.md").read_text(encoding="utf-8")
    blocks = re.findall(r"\*\*[^*]*STATUS[^*]*\*\*[^#]*?(?=\n\n|\Z)", spec)
    cited: set[str] = set()
    for block in blocks:
        for match in STATUS_PATH_PATTERN.findall(block):
            cited.add(match.rstrip(".,;:)"))
    for path in sorted(cited):
        if path in ACKNOWLEDGED_ABSENT:
            note = "now EXISTS (stale entry)" if Path(path.rstrip("/")).exists() else "absent"
            print(f"acknowledged {note}: {path} - {ACKNOWLEDGED_ABSENT[path]}")
            continue
        candidate = Path(path.rstrip("/"))
        if candidate.suffix in ("", "/"):
            if not candidate.exists():
                violations.append(f"STATUS cites missing directory: {path}")
        elif not candidate.exists():
            base = candidate if candidate.suffix else candidate.parent
            if not base.exists():
                violations.append(f"STATUS cites missing path: {path}")
    return violations


def main() -> int:
    violations = frozen_files_unchanged() + status_paths_exist()
    if violations:
        print("PREREGISTRATION CHECK FAILED")
        for violation in violations:
            print(" -", violation)
        return 1
    print(
        f"prereg check OK: {len(FROZEN)} frozen files unchanged; "
        f"all STATUS-cited paths exist except {len(ACKNOWLEDGED_ABSENT)} acknowledged absent"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
