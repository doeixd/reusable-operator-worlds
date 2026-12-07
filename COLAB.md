# Running ROW experiments on Google Colab

Last checked against Google’s official documentation: 2026-12-07.

This guide is for the Reusable Operator Worlds (ROW) repository. It covers Google AI Ultra compute units, runtime
selection, clean-commit launches, durable checkpoints, resume after VM loss, result retrieval, and the current limits
of GPU acceleration. The M4 commands apply only after M4 has been frozen, committed, protected in
`tools/check_prereg.py`, and pushed. This is a runbook, not a claim that M4’s exact anchor has already passed on a
Colab VM. The executable gate notebook is `notebooks/M4_Colab.ipynb`; open it from GitHub at
https://colab.research.google.com/github/doeixd/reusable-operator-worlds/blob/master/notebooks/M4_Colab.ipynb.

# 1. Google AI Ultra: CCUs are the Colab budget

Google’s Ultra benefits page says Google AI Ultra members receive **1,000 or 2,000 Colab compute units (CCUs),
depending on the Ultra tier**, plus longer background execution and premium GPU access [2]. The Colab FAQ describes
these as a monthly allotment, deposited according to the Google AI plan entitlement date [1].

Keep two balances conceptually separate:

- **Colab compute units (CCUs):** the budget shown by Colab for runtimes and accelerators.
- **Generic AI credits:** Google’s help page describes these for products such as Gemini, Flow, and Antigravity [3].
  Do not assume the number on that page is the Colab runtime balance.

Check the current Colab balance and plan under Colab’s paid-products/subscription UI. The pricing page is
https://colab.research.google.com/signup [4]. A Colab-native subscription and a Google AI plan can coexist, and their
compute-unit grants are added to the same Colab balance [1].

Important limitations:

- Benefits require an eligible paid plan; Google says they are not included with storage-only plans or trial
  memberships [1, 2].
- Ultra’s Colab benefit is web-only, for users at least 18, and Google’s page restricts it to Google One family plan
  managers [2]. Regional eligibility also applies [1].
- Hardware, usage limits, idle timeouts, and VM lifetime remain dynamic. Paid resources are not guaranteed or
  unlimited [1].
- An exhausted paid balance reverts to free-tier policies and restrictions [1].
- Colab Pro+ explicitly advertises up to 24 hours of continuous execution with sufficient units [1]. Ultra’s page says
  “longer background execution” but does not state the same number; do not assume a 24-hour Ultra runtime.
- Pay-As-You-Go units are shown as expiring after 90 days [4]. Do not infer that every subscription grant has the same
  expiry rule; check the account’s own grant terms.

# 2. Choose the right runtime for THIS codebase

## Existing ROW experiments: use CPU

The current ROW runners construct models and tensors on CPU. There is no CUDA device-placement path in the M3/M4
construction. Selecting a GPU therefore does **not** make these experiments GPU experiments.

For the current code, choose:

1. **Runtime > Change runtime type**.
2. **Hardware accelerator: None** (CPU).
3. A high-memory machine only if the run needs it and the account offers one.

The new Colab UI used on 2026-12-07 showed **Runtime type: Python 3** and High-RAM, but no accelerator dropdown.
In that UI, connect to the Python 3 backend and verify `torch.cuda.is_available()` is `False`; the observed CPU backend
reported 12.67 GB RAM and 225.83 GB disk. Do not switch to a GPU merely to find the missing dropdown.

This avoids spending accelerator CCUs on a device the code does not use. ROW’s small operators and large Python/search
loops are often CPU- or interpreter-bound, so a GPU is not automatically the faster option even after a port.

Ultra provides premium GPU **access subject to availability**, not a particular guaranteed GPU [1, 2]. Check the CCU
rate shown by the account/runtime before choosing a premium accelerator; do not budget from an old third-party rate
table.

## Background execution

Enable Colab’s background-execution option when starting a long run, if the account UI offers it. Closing a browser
is not a persistence strategy by itself: the VM is still deleted when idle or when it reaches its enforced lifetime
[1]. Durable cells and one-way Drive archives below are the recovery mechanism.

Do not use SSH, a remote desktop, or multiple notebooks as a distributed worker pool. Colab restricts remote control
and distributed workers, especially without a positive paid balance [1]. ROW’s ordinary `ProcessPoolExecutor` inside
one runtime is the supported pattern used here.

# 3. Launch only from a clean, exact commit

A sealed or registered run must start from the commit that contains its frozen plan, runner, independent scorer, and
preregistration hash. Do not edit code, plans, launch configuration, or files hashed by the run while it is active.

Clone the public repository and substitute the full intended commit SHA:

```bash
!git clone https://github.com/doeixd/reusable-operator-worlds.git
%cd reusable-operator-worlds
ROW_COMMIT = "REPLACE_WITH_FULL_COMMIT_SHA"
!git checkout "$ROW_COMMIT"
!python -m pip install -e . psutil
!python -m pip check
!git status --short
```

The final `git status --short` must be empty before launch. `psutil` is named explicitly because the runners use it
for host preconditions although it is not currently listed in `pyproject.toml`; Colab often preinstalls it.

Record the actual environment, not just the requested one:

```python
import sys, torch, numpy, scipy, yaml, psutil, matplotlib
print("python", sys.version)
print("torch", torch.__version__)
print("numpy", numpy.__version__)
print("scipy", scipy.__version__)
print("PyYAML", yaml.__version__)
print("psutil", psutil.__version__)
print("matplotlib", matplotlib.__version__)
print("cuda available:", torch.cuda.is_available())
```

For a registered experiment, run its targeted tests and the protocol checks before the dry run:

```bash
!python tools/check_prereg.py
!python tools/check_adequacy.py
!python tools/check_invalid.py
```

Do not treat installation success as evidence of numerical equivalence.

# 4. Optional: attempt the M4 reference CPU environment

The Windows reference stack used while preparing M4 is:

- Python 3.14.0
- `torch 2.13.0+cpu`
- NumPy 2.3.5
- SciPy 1.16.3
- PyYAML 6.0.3
- psutil 7.2.1
- Matplotlib 3.10.8

For an M4 attempt, the following CPU-wheel setup is a closer starting point than an arbitrary Colab upgrade. Run it
instead of the generic install above:

```bash
!python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.13.0
!python -m pip install jedi
!python -m pip install --index-url https://download.pytorch.org/whl/cpu torchvision==0.28.0
!python -m pip install numpy==2.3.5 scipy==1.16.3 PyYAML==6.0.3 psutil==7.2.1 matplotlib==3.10.8
!python -m pip install --no-deps -e .
!python -m pip check
```

On the first real Colab attempt (Python 3.13.18), `pip check` initially failed for two environment reasons:
IPython needed `jedi`, and preinstalled `torchvision 0.29.1+cpu` required Torch >=2.14. The CPU index did not offer
0.28.1; `torchvision 0.28.0+cpu` was the compatible available release and produced `No broken requirements found.`
These are environment repairs, not changes to ROW's protocol.

**Restart the session after installing or downgrading packages, then rerun validation.** Before restart, the notebook
kernel reported cached NumPy 2.4.6 / psutil 5.9.5 / Matplotlib 3.10.0 while a fresh terminal interpreter correctly
reported the pinned 2.3.5 / 7.2.1 / 3.10.8. A new subprocess uses the newly installed stack, but the already-running
kernel can retain old imports.

Colab’s Python version may differ from 3.14.0. Even with identical package versions, OS, BLAS, and floating-point
implementation differences can change bits. **M4’s exact M3 anchor is the gate that decides whether the environment is
acceptable. Never weaken, skip, or regenerate that anchor merely to make Colab proceed.** If it fails, M4 stops before
sealed submission; move the reference run back to the reference environment or design a separately versioned protocol
through the normal amendment process.

# 5. General run pattern: local live cells, one-way Drive archive

Run live code and artifacts under `/content`, not directly in Drive. Google notes that Drive operations can be slow,
time out, or hit quotas; it recommends local archives rather than many small Drive reads/writes [1].

Mount Drive only after deciding which notebook code should have that access:

```python
from google.colab import drive
drive.mount('/content/drive')
```

Use this helper for one-way archives. It excludes `work/`: completed durable cells are sufficient for resume, while an
unfinished cell is restarted from initialization by the runner. It copies operational records and any available report
JSON, not transient in-process models.

```python
from pathlib import Path
import json, shutil, time

REPO = Path('/content/reusable-operator-worlds')
DRIVE_ROOT = Path('/content/drive/MyDrive/ROW_runs')

def sync_run(run_name, report_names=()):
    """One-way VM -> Drive archive; never use a shared Drive directory as a live run root."""
    src = REPO / 'artifacts' / run_name
    dst = DRIVE_ROOT / run_name
    if src.exists():
        for path in src.rglob('*'):
            if not path.is_file():
                continue
            rel = path.relative_to(src)
            if 'work' in rel.parts:
                continue
            target = dst / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    for name in report_names:
        src_report = REPO / 'reports' / name
        if src_report.exists():
            target = DRIVE_ROOT / 'reports' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_report, target)

def monitor(run_name, report_names=(), poll_seconds=300):
    root = REPO / 'artifacts' / run_name
    while True:
        sync_run(run_name, report_names)
        status_path = root / 'status.json'
        if status_path.exists():
            status = json.loads(status_path.read_text())
            print(status, flush=True)
        if (root / 'exit.json').exists():
            sync_run(run_name, report_names)
            print(json.loads((root / 'exit.json').read_text()), flush=True)
            break
        time.sleep(poll_seconds)
```

Start a runner as a background OS process with unbuffered output:

```python
import os, subprocess, sys, time
from pathlib import Path

REPO = Path('/content/reusable-operator-worlds')
run_name = 'm4_sealed_motif_cycle'
run_root = REPO / 'artifacts' / run_name
old_exit = run_root / 'exit.json'
if old_exit.exists():
    old_exit.rename(run_root / f'exit.previous-{int(time.time())}.json')
log_path = REPO / 'artifacts' / f'{run_name}.console.log'
log_path.parent.mkdir(parents=True, exist_ok=True)
env = os.environ.copy() | {'PYTHONUNBUFFERED': '1'}
log = log_path.open('a')
process = subprocess.Popen(
    [sys.executable, '-m', 'row.experiments.m4_sealed_motif_cycle'],
    cwd=REPO, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True,
)
print('parent PID:', process.pid)
```

Any stale `exit.json` from an earlier attempt is renamed, not deleted, so the monitor cannot mistake it for the new
run’s exit. Then monitor in a later cell:

```python
monitor('m4_sealed_motif_cycle', (
    'm4_sealed_motif_cycle.json',
    'm4_sealed_motif_cycle_score.json',
))
```

Use one notebook/runtime as the sole writer for a given run. Do not point two notebooks at the same run root, and do
not use Drive as a shared live filesystem. Independent experiments need distinct run roots and their own protocol
fingerprints.

# 6. M4 runbook (after the protected M4 commit is pushed)

M4 uses development world 99 for its dry run and sealed worlds 1130-1139 for confirmation. The dry run does not open
the sealed band. Its full-scale first step reruns M3 development cell w87_s0 and refuses to submit sealed cells unless
every non-timing field reproduces the committed M3 record.

## 6.1 Targeted checks

```bash
!python -m unittest discover -s tests -p 'test_m4_sealed_motif_cycle.py' -v
!python tools/check_prereg.py
!python tools/check_adequacy.py
!python tools/check_invalid.py
!git status --short
```

## 6.2 Dry run and restart test

The intentional `--stop-after 1` exit code is 3. Kill any workers left by the interrupted parent before relaunching:

```python
import json, psutil, subprocess, sys
from pathlib import Path

REPO = Path('/content/reusable-operator-worlds')
command = [sys.executable, '-m', 'row.experiments.m4_sealed_motif_cycle', '--dry-run', '--stop-after', '1']
result = subprocess.run(command, cwd=REPO)
assert result.returncode == 3, result.returncode
run_pid = json.loads((REPO / 'artifacts/m4_sealed_motif_cycle_dry/run.pid').read_text())['pid']
for child in psutil.process_iter(['pid', 'ppid', 'name']):
    try:
        if child.ppid() == run_pid:
            print('killing orphan', child.pid, child.name())
            child.kill()
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass
```

Relaunch without the stop flag. The completed dry cell must be reused, the other cell must run, and both must reproduce
M3’s dry records under the registered non-timing comparison:

```python
result = subprocess.run(
    [sys.executable, '-m', 'row.experiments.m4_sealed_motif_cycle', '--dry-run'], cwd=REPO,
)
assert result.returncode == 0, result.returncode
dry = json.loads((REPO / 'artifacts/m4_sealed_motif_cycle_dry/report.json').read_text())
assert all(dry['dry_reproduces'].values()), dry['dry_reproduces']
print(dry['dry_reproduces'])
```

Check `artifacts/m4_sealed_motif_cycle_dry/run.log` for `reused validated cell`; the assertion and printed
`dry_reproduces` map are the equivalence evidence. A protocol mismatch must be resolved by investigating the mismatch
or retiring the dry path, never by editing the frozen plan or deleting integrity checks.

## 6.3 Full sealed run

Use the background-process and `monitor(...)` cells above. M4 first runs its serial development anchor, then up to 30
sealed cells at pool 3. Its measured development-cost estimate is roughly 9-14 hours for those cells plus about 1.5
hours for the anchor; actual Colab time must be measured rather than assumed.

Futility stops can end a negative run early. There is no early positive stop. An anchor mismatch produces
`UNINTERPRETABLE` without generating a sealed world.

After exit, run the independent scorer and checks:

```bash
!python -m row.experiments.score_m4_sealed_motif_cycle
!python tools/check_prereg.py
!python tools/check_adequacy.py
!python tools/check_invalid.py
```

Inspect `reports/m4_sealed_motif_cycle.json`, `reports/m4_sealed_motif_cycle_score.json`, the run’s `exit.json`, and
`run.log`. Exit code 0 alone is not the scientific verdict. Run `sync_run(...)` once more after scoring so the
independent score and final operational records reach Drive.

## 6.4 Resume after VM loss

On a fresh VM, clone and install the **same full commit**, mount the same Drive archive, and restore the durable cells
and operational records to the identical relative run root:

```python
from pathlib import Path
import shutil

REPO = Path('/content/reusable-operator-worlds')
DRIVE_ROOT = Path('/content/drive/MyDrive/ROW_runs')
run_name = 'm4_sealed_motif_cycle'
src = DRIVE_ROOT / run_name
dst = REPO / 'artifacts' / run_name
assert src.exists(), src
for path in src.rglob('*'):
    if path.is_file():
        rel = path.relative_to(src)
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
```

Relaunch the exact same command. The runner must validate completed-cell hashes and protocol identity, reuse those
cells, and restart unfinished cells from initialization. A plan/config/commit/implementation mismatch is a stop, not a
request to force resume.

# 7. Bring results back into the scientific record

After independent scoring and all checks pass, preserve at least:

- `reports/m4_sealed_motif_cycle.json` and its independent score;
- `artifacts/m4_sealed_motif_cycle/cells/`;
- `run.log`, `status.json`, `manifest.json`, `precondition.json`, `exit.json`, and any `error.json`;
- the console log and dry-run reproduction records;
- the exact commit and package-version printout.

The runner also copies operational records into `reports/m4_sealed_motif_cycle_20261207/`. Archive that directory when
present. Download the Drive archive to the main checkout, review it, and commit verified milestones from the main
checkout. Do not put GitHub credentials or other secrets into the public notebook or repository.

Disconnect and delete the runtime only after the archive is verified. This stops unnecessary compute use and resets the
VM; it does not delete Drive archives.

# 8. When a GPU port is justified

Treat CUDA support as a new versioned implementation, not a runtime checkbox:

1. Profile an existing cell first. Confirm that tensor operations, rather than Python route search, dominate.
2. Add an explicit device configuration and move every model and input consistently. Preserve CPU generators and
   other state where their construction is part of the protocol.
3. Handle process-pool CUDA behavior and memory explicitly; do not blindly share one CUDA context among workers.
4. Add switch-recovers-baseline tests and compare real saved artifacts, not only a smoke world.
5. Require the relevant bitwise equivalence gate, or register a numerically different implementation at the next plan
   boundary. M4’s existing anchor must not be bypassed.
6. Measure end-to-end time and CCU cost against the CPU incumbent before using a premium GPU for a batch.

A useful diagnostic is:

```python
import torch
print('cuda available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('device:', torch.cuda.get_device_name(0))
!nvidia-smi
```

This proves availability, not that ROW is using CUDA. Model/parameter and input devices must also be checked by the
versioned implementation.

# 9. Budgeting and troubleshooting

## Estimate CCUs from a measured rate

Let `R` be the effective CCU/hour rate for the selected runtime and `H` the measured end-to-end hours:

```text
estimated CCUs = R * H
effective R = (CCU balance before - CCU balance after) / measured runtime hours
```

Use the rate displayed by the account when available; otherwise estimate effective `R` from the balance delta over a
timed dry cell, keeping other runtimes closed. Use a dry cell or the serial anchor to estimate `H`, then include the
remaining cells, archive overhead, and a margin for termination/restart. Do not convert M4’s 9-14-hour development estimate into CCUs without the account’s current
`R`. A failed dry run or anchor is cheaper than discovering an environment problem halfway through the sealed batch.

## Common failures

- **Colab asks for Terms of Service or warns that the notebook was not authored by Google:** these are expected
  first-run dialogs. Review and decide on the terms yourself; do not automate acceptance. After that, the clone cell
  should return `CompletedProcess(..., returncode=0)`.
- **`pip check` says IPython requires `jedi`:** install `jedi`, then rerun `pip check`.
- **`torchvision 0.29.1+cpu` requires Torch >=2.14:** with the M4 Torch 2.13 reference, install
  `torchvision==0.28.0` from the CPU wheel index. The first attempt found that 0.28.1 was unavailable; do not keep
  retrying that patch version.
- **The notebook reports old package versions after installation:** restart the session and validate again. Fresh
  terminal interpreters had the correct pinned packages while the pre-restart kernel still reported cached versions.
- **`ModuleNotFoundError: No module named tests.test_m4_sealed_motif_cycle`:** use discovery,
  `python -m unittest discover -s tests -p 'test_m4_sealed_motif_cycle.py' -v`. The direct package-style test name
  worked in the main checkout but failed in the fresh Colab clone.
- **Runtime restart or reconnect stalls:** wait for the connection indicator, then use Runtime > Manage sessions to
  reconnect to the existing session or start a fresh one. Do not start a second writer for the same run; restore the
  durable cells and verify the manifest before resume.
- **The GPU is idle:** expected for current ROW code. Use CPU or implement the versioned CUDA path above.
- **M4 anchor does not reproduce:** stop. No sealed cells should exist. Investigate package/platform differences; do
  not edit the expected M3 record or comparison function.
- **Protocol mismatch on resume:** verify the full commit, paths, plan hashes, and restored manifest. Retire a broken
  path rather than overwriting it.
- **Drive is slow or raises I/O errors:** reduce sync frequency, keep live writes on `/content`, copy archives rather
  than many small files, and follow Google’s Drive quota guidance [1].
- **Notebook closes or VM terminates:** restore durable cells on a fresh VM and resume. Never resume a partial optimizer
  state that the runner does not explicitly validate.
- **Tests depending on old local artifacts fail:** six historical O2/O3/O4 loader tests require terminals deleted in
  the earlier local cleanup. M4’s targeted tests and the three protocol checkers are the relevant preflight here; the
  full-suite record is `reports/m4_sealed_design/full_tests_20261207.txt`.
- **CCU balance reaches zero:** paid restrictions and availability can revert to free-tier policies [1]. Archive and
  resume later rather than weakening the protocol.

# Official sources

1. Google Colab, **Frequently Asked Questions** — resource limits, runtime lifetimes, Drive behavior, paid-plan and
   background-execution behavior: https://research.google.com/colaboratory/faq.html
2. Google One Help, **Use Google AI Ultra benefits** — Ultra’s 1,000/2,000 CCU allotment, premium GPU access,
   background execution, and eligibility: https://support.google.com/googleone/answer/16286513?hl=en
3. Google One Help, **Manage your AI credits with Google One** — generic AI-credit balances, usage history, and
   eligibility: https://support.google.com/googleone/answer/16287445?hl=en
4. Google Colab, **Paid Services Pricing** — plan UI, Pay-As-You-Go terms, and account balance:
   https://colab.research.google.com/signup

Colab features and limits change. Recheck these official pages before a long or sealed launch.
