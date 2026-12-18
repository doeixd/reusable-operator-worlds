"""One-shot local M4 launch. Start detached with --commit FULL_SHA --start LOCAL_ISO_TIME."""
import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path

import psutil


ROOT = Path('artifacts/m4_sealed_motif_cycle_v2')
DRY = ROOT.with_name(ROOT.name + '_dry')
STATUS = ROOT / 'launch_status.json'
RUN = ['-m', 'row.experiments.m4_sealed_motif_cycle']


def status(stage, **details):
    record = dict(stage=stage, pid=os.getpid(), updated=datetime.now().isoformat(), **details)
    tmp = STATUS.with_suffix('.tmp')
    tmp.write_text(json.dumps(record, indent=2), encoding='utf-8')
    tmp.replace(STATUS)
    print(json.dumps(record), flush=True)


def verify_checkout(commit):
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    if head != commit or subprocess.check_output(['git', 'status', '--porcelain']):
        raise RuntimeError('M4 requires the scheduled commit and a clean checkout')


def step(stage, args, expected=0):
    status(stage, command=args)
    code = subprocess.run([sys.executable, '-u', *args]).returncode
    if code == 4 and args[:len(RUN)] == RUN:
        status('paused', resume_stage=stage)
        raise SystemExit(4)
    if code != expected:
        raise RuntimeError(f'{stage} exited {code}, expected {expected}')


def checks():
    for script in ('check_prereg', 'check_adequacy', 'check_invalid'):
        step(script, [f'tools/{script}.py'])


def launch(commit, start):
    verify_checkout(commit)
    status('waiting', start=start.isoformat(), commit=commit)
    while (remaining := (start - datetime.now()).total_seconds()) > 0:
        time.sleep(min(60, remaining))
    if datetime.now() > start + timedelta(hours=3):
        raise RuntimeError('missed the scheduled start window')
    verify_checkout(commit)
    for proc in psutil.process_iter(['name', 'cmdline'], ad_value=None):
        if (proc.info['name'] or '').lower().startswith('python') and 'row.experiments.' in ' '.join(
                proc.info['cmdline'] or []):
            raise RuntimeError(f'ROW process {proc.pid} is already running')
    if psutil.virtual_memory().available < 2 * 2**30:
        raise RuntimeError('below the registered 2 GiB reserve')
    step('tests', ['-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_m4_sealed_motif_cycle.py', '-v'])
    checks()
    if not (DRY / 'interrupted_cell.json').exists():
        step('interrupt dry', RUN + ['--dry-run', '--stop-after', '1'], 3)
    step('resume dry', RUN + ['--dry-run'])
    verify_checkout(commit)
    if not any((ROOT / 'cells').glob('*.json')):
        step('development anchor', RUN + ['--anchor-only'])
    verify_checkout(commit)
    jobs = 3 if psutil.virtual_memory().available >= 6 * 2**30 else 2
    step('sealed', RUN + ['--jobs', str(jobs)])
    step('score', ['-m', 'row.experiments.score_m4_sealed_motif_cycle'])
    checks()
    status('scored, pending review', commit=commit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--commit', required=True)
    parser.add_argument('--start', type=datetime.fromisoformat, required=True)
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parents[1])
    ROOT.mkdir(parents=True, exist_ok=True)
    # Keep the waiting process lightweight. Importing torch here would hold
    # its memory throughout the workday and the entire batch.
    try:
        launch(args.commit, args.start)
    except Exception:
        status('failed', traceback=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
