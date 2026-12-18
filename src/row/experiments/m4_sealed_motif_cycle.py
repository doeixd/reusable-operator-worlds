"""M4 (Tier 2, SEALED): confirm M3's repaired end-of-stream motif cycle on untouched worlds.

Every cell is M3's frozen `m3_fork_cycle.run_cell`, unchanged: WAKE / INC / CYC / FCYC on one motif stream.
The development anchor M3_w87_s0 must reproduce every non-timing field before any sealed cell is submitted.
Amendment 1: worlds 1130-1159, stream 0 only. One independent world per cell.

Registered futility stops never permit an early positive: three formation, FCYC, or paired-gain failures make
SEALED_REPAIRED_CYCLE_SOLVES impossible; two fork harms determine REPAIR_HARMS; 28 incumbent-solve streams
determine NO_NECESSITY. A positive requires all 30 sealed cells.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import psutil
import torch

from row.experiments import m3_fork_cycle as m3
from row.experiments.audit_rotated_g5r_diagnosis import require_clean_code
from row.experiments.so1_storage import atomic_json, digest, fingerprint, log_line, now, writer_lock

PLAN = Path('M4_INDEPENDENT_WORLDS_PLAN.md')
ORIGINAL_PLAN = Path('M4_SEALED_MOTIF_CYCLE_PLAN.md')
ROOT = Path('artifacts/m4_sealed_motif_cycle_v2')
DRY_ROOT = Path('artifacts/m4_sealed_motif_cycle_v2_dry')
OUTPUT = Path('reports/m4_sealed_motif_cycle_v2.json')
REPORT_DIR = Path('reports/m4_sealed_motif_cycle_v2_20261218')
DEV_REPORT = Path('reports/m3_fork_cycle.json')
DEV_DRY_CELLS = Path('reports/m3_fork_cycle_20261029/dry_cells')
DRY_REFERENCE_FILES = (DEV_DRY_CELLS / 'w99_s0.json', DEV_DRY_CELLS / 'w99_s1.json')
DISCRIMINATION_REPORT = Path('reports/m4_sealed_design/discrimination_v2.json')
WORLDS = tuple(range(1130, 1160))
STREAMS = (0,)
ANCHOR = (87, 0)
BRANCHES = m3.BRANCHES
SOLVED, FORMED = m3.SOLVED, m3.FORMED
NEED_FORMED, NEED_INC, NEED_SOLVE, HARM_MAX = 28, 28, 28, 2   # streams out of 30
FAILURES_TO_STOP = 30 - NEED_SOLVE + 1
JOBS = 3
MIN_FREE_GIB = 2.0
DRY_WORLD, DRY_SCALE = m3.DRY_WORLD, m3.DRY_SCALE
TIMING_FIELDS = frozenset(('seconds', 'wake_seconds', 'search_seconds'))
LABELS = ('UNINTERPRETABLE', 'FORMATION_BROKEN', 'NO_NECESSITY', 'REPAIR_HARMS',
          'SEALED_REPAIRED_CYCLE_SOLVES', 'PARTIAL')


def key_of(w, s):
    return f'w{w}_s{s}'


def sealed_keys(worlds=WORLDS):
    return [key_of(w, s) for w in worlds for s in STREAMS]


def cells(worlds=WORLDS):
    return [ANCHOR] + [(w, s) for w in worlds for s in STREAMS]


def without_timings(value):
    """Exact anchor comparison excludes only measured wall-clock durations."""
    if isinstance(value, dict):
        return {k: without_timings(v) for k, v in value.items() if k not in TIMING_FIELDS}
    if isinstance(value, list):
        return [without_timings(v) for v in value]
    return value


def reproduces(new, old):
    return without_timings(new) == without_timings(old)


def solved_fraction(rec, branch):
    return m3.solved_fraction(rec, branch)


def stream_values(rec):
    shallow = {b: float(np.median(list(rec['branches'][b]['shallow'].values()))) for b in BRANCHES}
    hits = {b: sum(x < SOLVED for x in rec['branches'][b]['deep'].values()) for b in BRANCHES}
    solved = {b: n / m3.m2.N_DEEP for b, n in hits.items()}
    return {'formed': shallow['FCYC'] < FORMED,
            'incumbent_solves': solved['INC'] >= 0.8,
            'fcyc_solves': solved['FCYC'] >= 0.8,
            'paired_gain': 2 * (hits['FCYC'] - hits['INC']) >= m3.m2.N_DEEP,
            'harm': solved['CYC'] >= 0.8 and solved['FCYC'] < 0.8,
            'rescue': solved['CYC'] < 0.8 and solved['FCYC'] >= 0.8,
            'solved_fraction': solved, 'shallow_median': shallow}


def stop_reasons(rows):
    """All currently determined reasons, including ties and stops reached before a restart."""
    rows = list(rows)
    reasons = []
    if sum(not r['formed'] for r in rows) >= FAILURES_TO_STOP:
        reasons.append('formation')
    if sum(r['harm'] for r in rows) >= HARM_MAX:
        reasons.append('harm')
    if sum(r['incumbent_solves'] for r in rows) >= NEED_INC:
        reasons.append('incumbent')
    if any(sum(not r[field] for r in rows) >= FAILURES_TO_STOP for field in ('fcyc_solves', 'paired_gain')):
        reasons.append('primary')
    return reasons


def validate_cell(record, w, s, scale):
    if (record['world'], record['stream'], record['scale']) != (w, s, scale):
        raise ValueError(f'{key_of(w, s)}: cell identity or scale mismatch')
    if len(record['deep_ids']) != m3.m2.N_DEEP or not np.isfinite(record['prequential']):
        raise ValueError(f'{key_of(w, s)}: invalid task list or prequential cost')
    m3.validate(record)
    deep = set(record['deep_ids'])
    shallow = set(record['branches']['WAKE']['shallow'])
    for b in BRANCHES:
        br = record['branches'][b]
        if (set(br['deep']) != deep or set(br['shallow']) != shallow or shallow & deep
                or (b != 'WAKE' and set(br['deep_routes']) != deep)):
            raise ValueError(f'{key_of(w, s)}: {b} unpaired tasks')


def registered_label(counts, complete, done, anchor_ok):
    """The single registered label rule, shared by real records and the fast design sampler."""
    formation_broken = done - counts['formed'] >= FAILURES_TO_STOP or (complete and counts['formed'] < NEED_FORMED)
    if not anchor_ok:
        return 'UNINTERPRETABLE'
    if formation_broken:
        return 'FORMATION_BROKEN'
    if counts['incumbent_solves'] >= NEED_INC:
        return 'NO_NECESSITY'
    if counts['harm'] >= HARM_MAX:
        return 'REPAIR_HARMS'
    if complete and counts['fcyc_solves'] >= NEED_SOLVE and counts['paired_gain'] >= NEED_SOLVE:
        return 'SEALED_REPAIRED_CYCLE_SOLVES'
    return 'PARTIAL'


def summarize(records, dev_anchor, worlds=WORLDS):
    keys = sealed_keys(worlds)
    rows = {k: stream_values(records[k]) for k in keys if k in records}
    counts = {name: sum(row[name] for row in rows.values())
              for name in ('formed', 'incumbent_solves', 'fcyc_solves', 'paired_gain', 'harm', 'rescue')}
    complete = len(rows) == len(keys)
    anchor_ok = key_of(*ANCHOR) in records and reproduces(records[key_of(*ANCHOR)], dev_anchor)
    label = registered_label(counts, complete, len(rows), anchor_ok)
    return {'label': label, 'denominator_streams': len(keys), 'cells_complete': len(rows),
            'anchor_reproduces': anchor_ok, 'counts': counts,
            'forked_streams': sum(bool(records[k]['branches']['FCYC']['fork']['forks']) for k in rows),
            'per_stream': rows}


def _synthetic(rng, n, p_formed, p_work, q_work, q_inc, p_cyc_given_work, p_harm):
    return m3._synthetic(rng, n, p_formed, p_work, q_work, q_inc, p_cyc_given_work, p_harm)


DISCRIMINATION_SCENARIOS = {
    # name: (p_formed, p_work, q_work, q_inc, p_cyc_given_work, p_harm)
    'null_half_streams': (1.0, 0.5, 0.97, 0.0, 0.7, 0.0),
    'null_two_thirds': (1.0, 2 / 3, 0.97, 0.0, 0.7, 0.0),
    'null_point_eight': (1.0, 0.8, 0.97, 0.0, 0.7, 0.0),
    'null_incumbent_also': (1.0, 1.0, 0.97, 0.9, 1.0, 0.0),
    'null_formation_point_eight': (0.8, 1.0, 0.97, 0.0, 0.7, 0.0),
    'null_harm_point_three': (1.0, 0.7, 0.97, 0.0, 0.7, 1.0),
    'effect_sizing': (1.0, 1.0, 1.0, 0.0, 0.7, 0.0),
    'effect_point_nine_five': (1.0, 0.95, 0.97, 0.0, 0.7, 0.0),
    'effect_point_nine': (1.0, 0.9, 0.97, 0.0, 0.7, 0.0),
    'effect_tasks_point_nine': (1.0, 1.0, 0.9, 0.0, 0.7, 0.0),
}


def discrimination(draws=20000, seed=2713):
    """Apply `registered_label` to exact binomial synthetic complete sets of 30 streams.

    This is distribution-identical to `_synthetic`: independent Bernoulli task successes are binomial in count.
    Vectorizing those counts avoids constructing millions of per-task dictionaries during design. Futility stops
    preserve whether SEALED_REPAIRED_CYCLE_SOLVES is reachable, so complete-set simulation gives exact false-fire
    and detection rates for that confirmand. A primary stop can truncate later evidence about negative mechanism
    labels; those other-label rates are complete-set references, not stopped-run rates.
    """
    rng = np.random.default_rng(seed)
    n = len(WORLDS) * len(STREAMS)
    out = {}
    for name, (p_formed, p_work, q_work, q_inc, p_cyc, p_harm) in DISCRIMINATION_SCENARIOS.items():
        formed = rng.random((draws, n)) < p_formed
        work = rng.random((draws, n)) < p_work
        cyc_work = rng.random((draws, n)) < np.where(work, p_cyc, p_harm)
        tasks = m3.m2.N_DEEP
        fcyc = rng.binomial(tasks, np.where(work, q_work, 0.0))
        inc = rng.binomial(tasks, q_inc, size=(draws, n))
        cyc = rng.binomial(tasks, np.where(cyc_work, q_work, 0.0))
        fcyc_solves = fcyc >= 0.8 * tasks
        inc_solves = inc >= 0.8 * tasks
        cyc_solves = cyc >= 0.8 * tasks
        counts = {
            'formed': formed.sum(axis=1), 'incumbent_solves': inc_solves.sum(axis=1),
            'fcyc_solves': fcyc_solves.sum(axis=1), 'paired_gain': (2 * (fcyc - inc) >= tasks).sum(axis=1),
            'harm': (cyc_solves & ~fcyc_solves).sum(axis=1),
            'rescue': (~cyc_solves & fcyc_solves).sum(axis=1),
        }
        labels = Counter(registered_label({k: int(v[i]) for k, v in counts.items()}, True, n, True)
                         for i in range(draws))
        out[name] = {label: labels[label] / draws for label in LABELS}
    return out


def protocol(root=ROOT, scale=1, worlds=WORLDS):
    base = m3.protocol(root, scale, worlds)
    input_paths = (PLAN.as_posix(), ORIGINAL_PLAN.as_posix(), m3.PLAN.as_posix(), 'configs/v1.yaml', DEV_REPORT.as_posix())
    input_paths += tuple(path.as_posix() for path in DRY_REFERENCE_FILES)
    return base | {
        'id': 'm4-sealed-motif-cycle-v2', 'plan': PLAN.as_posix(), 'tier': 2, 'exploratory': False,
        'streams': [0, 1] if scale == DRY_SCALE else list(STREAMS),
        'anchor': list(ANCHOR), 'timing_fields_excluded_from_anchor': sorted(TIMING_FIELDS),
        'need_streams': [NEED_FORMED, NEED_INC, NEED_SOLVE, HARM_MAX],
        'failures_to_stop': FAILURES_TO_STOP,
        'construction_plan': m3.PLAN.as_posix(),
        'input_sha256': {p: digest(Path(p)) for p in input_paths},
        'implementation_sha256': base['implementation_sha256'] | {
            'm4': digest(Path(__file__)), 'scorer': digest(Path(__file__).with_name('score_m4_sealed_motif_cycle.py'))},
    }


def _status(root, state, done, total, running, started, note=None):
    eta = None if not done else (time.time() - started) / done * (total - done)
    atomic_json(Path(root) / 'status.json', {'state': state, 'cells_done': done, 'cells_total': total,
                                             'running': running, 'pid': os.getpid(), 'updated_utc': now(),
                                             'eta_seconds': None if eta is None else round(eta), 'note': note})


def require_dry_restart(root=DRY_ROOT):
    """Check the interrupted file byte-for-byte and recompare both cells before full-scale work."""
    sha = fingerprint(protocol(root, DRY_SCALE, (DRY_WORLD,)))
    proof = json.loads((root / 'interrupted_cell.json').read_text())
    report = json.loads((root / 'report.json').read_text())
    exit_info = json.loads((root / 'exit.json').read_text())
    keys = {path.stem for path in DRY_REFERENCE_FILES}
    if (exit_info['exit_code'] != 0 or not exit_info['complete'] or not report['complete']
            or report['protocol_sha256'] != sha or fingerprint(report['protocol']) != sha
            or proof['key'] not in keys or set(report['cells']) != keys
            or proof['sha256'] != digest(root / 'cells' / (proof['key'] + '.json'))):
        raise ValueError('missing or mismatched dry restart evidence')
    for path in DRY_REFERENCE_FILES:
        cell = json.loads((root / 'cells' / path.name).read_text())
        if (cell['stamp'] != {'protocol_sha256': sha} or not cell['complete']
                or fingerprint(cell['record']) != cell['record_sha256']
                or cell['record'] != report['cells'][path.stem]
                or not reproduces(cell['record'], json.loads(path.read_text())['record'])):
            raise ValueError(f'{path.stem}: dry reference mismatch')


def run(todo_cells, root=ROOT, output=OUTPUT, jobs=JOBS, scale=1, stop_after=None,
        worlds=WORLDS, anchor_record=None, reference=None, anchor_only=False, submit_until=None):
    if anchor_only and (todo_cells != [ANCHOR] or anchor_record is None):
        raise ValueError('anchor-only requires exactly the development anchor')
    if scale == 1 and (anchor_record is None or (not anchor_only and todo_cells != cells(worlds))):
        raise ValueError('full scale requires the anchor and the registered cell list')
    root, output = Path(root), Path(output)
    (root / 'cells').mkdir(parents=True, exist_ok=True)
    expected = protocol(root, scale, worlds)
    sha = fingerprint(expected)
    manifest = {'protocol': expected, 'protocol_sha256': sha}
    started = time.time()
    with writer_lock(root / 'launcher.lock'):
        extra = {p.stem for p in (root / 'cells').glob('*.json')} - {key_of(*c) for c in todo_cells}
        if extra:
            raise ValueError(f'unexpected cells: {sorted(extra)}')
        if stop_after is not None and any((root / 'cells').glob('*.json')):
            raise ValueError('restart test already started; resume without --stop-after')
        if (root / 'manifest.json').exists() and json.loads((root / 'manifest.json').read_text()) != manifest:
            raise ValueError('protocol mismatch; retire the path rather than overwrite it')
        atomic_json(root / 'manifest.json', manifest)
        atomic_json(root / 'run.pid', {'pid': os.getpid(), 'started_utc': now()})
        free = psutil.virtual_memory().available / 2 ** 30
        atomic_json(root / 'precondition.json', {'free_gib': free, 'required_gib': MIN_FREE_GIB,
                                                 'passes': free >= MIN_FREE_GIB, 'jobs': jobs, 'checked_utc': now()})
        if free < MIN_FREE_GIB:
            raise RuntimeError(f'host precondition failed: {free:.1f} GiB free')
        records, todo, stopped = {}, [], []
        try:
            for w, s in todo_cells:
                key = key_of(w, s)
                path = root / 'cells' / f'{key}.json'
                if path.exists():
                    saved = json.loads(path.read_text())
                    if (saved.get('stamp') != {'protocol_sha256': sha} or not saved.get('complete')
                            or fingerprint(saved['record']) != saved['record_sha256']):
                        raise ValueError(f'cell integrity failure: {key}')
                    validate_cell(saved['record'], w, s, scale)
                    records[key] = saved['record']
                    log_line(root / 'run.log', f'reused validated cell {key}')
                else:
                    todo.append((w, s))
            total = len(todo_cells)
            log_line(root / 'run.log', f'LAUNCH {sha} todo={len(todo)} reused={len(records)} scale={scale} '
                                       f'jobs={jobs} free={free:.1f}GiB')
            _status(root, 'running', len(records), total, [], started)
            finished = 0

            def execute(batch, pool_jobs, allow_stops):
                nonlocal finished
                if not batch or stopped:
                    return
                with ProcessPoolExecutor(max_workers=pool_jobs) as pool:
                    futures = {}
                    waiting = iter(batch)
                    deferred = False

                    def fill():
                        nonlocal deferred
                        while len(futures) < pool_jobs and not stopped and not deferred:
                            cell = next(waiting, None)
                            if cell is None:
                                break
                            if submit_until is not None and datetime.now() >= submit_until:
                                deferred = True
                                log_line(root / 'run.log', f'PAUSE: submission deadline {submit_until}, draining workers')
                                break
                            futures[pool.submit(m3.run_cell, *cell, str(root), scale)] = cell
                            log_line(root / 'run.log', f'cell submitted {key_of(*cell)}')
                        _status(root, 'running', len(records), total,
                                [key_of(*c) for f, c in futures.items() if not f.cancelled()], started,
                                note=('stopped: ' + ','.join(stopped)) if stopped else None)

                    def check_stops():
                        if not allow_stops:
                            return
                        rows = [stream_values(r) for k, r in records.items() if k in sealed_keys(worlds)]
                        for reason in stop_reasons(rows):
                            if reason not in stopped:
                                stopped.append(reason)
                                cancelled = sum(f.cancel() for f in futures)
                                log_line(root / 'run.log', f'EARLY STOP: {reason}; {cancelled} pending cells cancelled')

                    fill()
                    while futures:
                        live = {f: c for f, c in futures.items() if not f.cancelled()}
                        if not live:
                            break
                        done = next(as_completed(live))
                        w, s = futures.pop(done)
                        key = key_of(w, s)
                        record = done.result()
                        validate_cell(record, w, s, scale)
                        atomic_json(root / 'cells' / f'{key}.json',
                                    {'stamp': {'protocol_sha256': sha}, 'complete': True, 'record': record,
                                     'record_sha256': fingerprint(record), 'finished_utc': now()})
                        records[key] = record
                        finished += 1
                        log_line(root / 'run.log', f"cell finished {key} {record['seconds']:.0f}s " + ' '.join(
                            f"{b}: deep {solved_fraction(record, b):.2f} shallow "
                            f"{np.median(list(record['branches'][b]['shallow'].values())):.4f}" for b in BRANCHES)
                            + f" forks {record['branches']['FCYC']['fork']['forks']}")
                        check_stops()
                        if stop_after is not None and finished >= stop_after:
                            atomic_json(root / 'interrupted_cell.json',
                                        {'key': key, 'sha256': digest(root / 'cells' / f'{key}.json')})
                            log_line(root / 'run.log', f'STOP after {finished} cells (restart test)')
                            raise SystemExit(3)
                        fill()
                    if deferred and not stopped:
                        # Operational interruption only. Do not create a scientific report or exit record.
                        raise SystemExit(4)

            if anchor_record is not None:
                anchor_key = key_of(*ANCHOR)
                if records and anchor_key not in records:
                    raise ValueError('sealed cells without development anchor')
                execute([] if anchor_key in records else [ANCHOR], 1, False)
                if anchor_key not in records or not reproduces(records[anchor_key], anchor_record):
                    if len(records) > 1:
                        raise ValueError('sealed cells with failed development anchor')
                    stopped.append('anchor')
                    log_line(root / 'run.log', 'EARLY STOP: development anchor did not reproduce; no sealed cells submitted')
                    todo = []
                else:
                    log_line(root / 'run.log', 'ANCHOR REPRODUCES')
                    todo = [(w, s) for w, s in todo if (w, s) != ANCHOR]
                    stopped = stop_reasons([stream_values(r) for k, r in records.items() if k != anchor_key])
                    if stopped:
                        log_line(root / 'run.log', f'EARLY STOP on resume: {stopped}')
                if anchor_only:
                    _status(root, 'anchor_checked', 1, 1, [], started, note='mismatch' if stopped else 'exact')
                    atomic_json(root / 'anchor_check.json', {**manifest, 'reproduces': not stopped,
                                                            'finished_utc': now()})
                    if stopped:
                        raise ValueError('UNINTERPRETABLE: development anchor mismatch')
                    return
            execute(todo, jobs, anchor_record is not None)
            report = {**manifest, 'complete': not stopped, 'early_stop': stopped, 'cells': records,
                      'finished_utc': now()}
            if reference is not None:
                report.update(reference(records, stopped))
            atomic_json(output, report)
            if 'dry_reproduces' in report and not all(report['dry_reproduces'].values()):
                raise ValueError('M4 dry reproduction failed')
            _status(root, 'complete', len(records), total, [], started,
                    note=('stopped: ' + ','.join(stopped)) if stopped else None)
            atomic_json(root / 'exit.json', {'exit_code': 0, 'complete': True, 'early_stop': stopped,
                                             'finished_utc': now()})
            if scale == 1 and root == ROOT:
                REPORT_DIR.mkdir(parents=True, exist_ok=True)
                for name in ('run.log', 'status.json', 'manifest.json', 'precondition.json', 'exit.json'):
                    shutil.copy2(root / name, REPORT_DIR / name)
        except SystemExit as exc:
            if exc.code == 4:
                log_line(root / 'run.log', 'PAUSED until next work window, all running cells saved')
                _status(root, 'paused', len(records), total, [], started, note='submission deadline')
            else:
                _status(root, 'interrupted', len(records), total, [], started, note='restart test')
            raise
        except BaseException:
            _status(root, 'failed', len(records), total, [], started)
            atomic_json(root / 'exit.json', {'exit_code': 1, 'complete': False, 'finished_utc': now()})
            atomic_json(root / 'error.json', {'traceback': traceback.format_exc(), 'finished_utc': now()})
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true')
    mode.add_argument('--anchor-only', action='store_true', help='run or verify only development cell w87_s0')
    mode.add_argument('--discrimination', action='store_true', help='write the registered design simulation')
    parser.add_argument('--draws', type=int, default=20000)
    parser.add_argument('--stop-after', type=int, default=None)
    parser.add_argument('--jobs', type=int, default=JOBS, help='pool size (does not change results)')
    args = parser.parse_args()
    if args.stop_after is not None and (not args.dry_run or args.stop_after != 1):
        parser.error('--stop-after 1 is only for the dry restart test; use --anchor-only for w87_s0')
    if args.jobs not in (2, 3):
        parser.error('M4 requires 2 or 3 jobs')
    torch.set_num_threads(1)
    if args.discrimination:
        DISCRIMINATION_REPORT.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(DISCRIMINATION_REPORT, discrimination(draws=args.draws))
        print(f'M4 discrimination report: {DISCRIMINATION_REPORT}')
        return
    require_clean_code(OUTPUT)
    deadline = os.environ.get('ROW_SUBMIT_UNTIL')
    submit_until = datetime.fromisoformat(deadline) if deadline else None
    if args.dry_run:
        dry_cells = [(DRY_WORLD, 0), (DRY_WORLD, 1)]
        olds = {key_of(w, s): json.loads((DEV_DRY_CELLS / f'{key_of(w, s)}.json').read_text())['record']
                for w, s in dry_cells}

        def dry_reference(records, stopped):
            return {'dry_reproduces': {key: key in records and reproduces(records[key], old)
                                       for key, old in olds.items()}}

        run(dry_cells, root=DRY_ROOT, output=DRY_ROOT / 'report.json', jobs=1 if args.stop_after else 2, scale=DRY_SCALE,
            stop_after=args.stop_after, worlds=(DRY_WORLD,), reference=dry_reference, submit_until=submit_until)
        checks = json.loads((DRY_ROOT / 'report.json').read_text())['dry_reproduces']
        print('M4 dry reproduction:', checks)
        return
    require_dry_restart()
    dev_anchor = json.loads(DEV_REPORT.read_text())['cells'][key_of(*ANCHOR)]
    if args.anchor_only:
        run([ANCHOR], jobs=1, anchor_record=dev_anchor, anchor_only=True, submit_until=submit_until)
        print('M4 development anchor reproduced')
        return
    run(cells(), jobs=args.jobs, anchor_record=dev_anchor, submit_until=submit_until,
        reference=lambda records, stopped: {'summary': summarize(records, dev_anchor)})
    print(f'M4 sealed report: {OUTPUT}')


if __name__ == '__main__':
    main()
