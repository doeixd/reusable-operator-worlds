"""Independent scorer for M4 Amendment 1 (`M4_INDEPENDENT_WORLDS_PLAN.md`).

Recomputes the registered rule from raw per-task query NMSE, independently verifies the M3 development anchor,
checks every futility stop, and refuses an incomplete report that could still become positive. It does not import
M4's summary or early-stop functions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
from pathlib import Path

REPORT = Path('reports/m4_sealed_motif_cycle_v2.json')
DEV_REPORT = Path('reports/m3_fork_cycle.json')
OUT = Path('reports/m4_sealed_motif_cycle_v2_score.json')
WORLDS = tuple(range(1130, 1160))
STREAMS = (0,)
ANCHOR_KEY = 'w87_s0'
CELLS = {f'w{w}_s{s}' for w in WORLDS for s in STREAMS}
N_DEEP, N_SHALLOW = 48, 192
SOLVED, FORMED, BAR, GAIN = 0.20, 0.05, 0.8, 0.5
NEED_FORMED, NEED_INC, NEED_SOLVE, HARM_MAX = 28, 28, 28, 2
FAILURES_TO_STOP = 3
TIMING_FIELDS = frozenset(('seconds', 'wake_seconds', 'search_seconds'))
STOP_REASONS = frozenset(('anchor', 'formation', 'harm', 'incumbent', 'primary'))


def sha(value):
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def check_archive(report, root):
    """Bind the aggregate to the run that actually exited and its atomic cell files."""
    manifest = json.loads((root / 'manifest.json').read_text())
    exit_info = json.loads((root / 'exit.json').read_text())
    if manifest != {k: report[k] for k in ('protocol', 'protocol_sha256')}:
        raise ValueError('run manifest and report disagree')
    if (exit_info['exit_code'] != 0 or exit_info['complete'] is not True
            or exit_info['early_stop'] != report['early_stop']):
        raise ValueError('run exit and report disagree')
    files = {p.stem: p for p in (root / 'cells').glob('*.json')}
    if set(files) != set(report['cells']):
        raise ValueError('durable cell set and report disagree')
    for key, path in files.items():
        cell = json.loads(path.read_text())
        if (cell['stamp'] != {'protocol_sha256': report['protocol_sha256']} or cell['complete'] is not True
                or cell['record_sha256'] != sha(cell['record']) or cell['record'] != report['cells'][key]):
            raise ValueError(f'{key}: durable cell and report disagree')


def without_timings(value):
    if isinstance(value, dict):
        return {k: without_timings(v) for k, v in value.items() if k not in TIMING_FIELDS}
    if isinstance(value, list):
        return [without_timings(v) for v in value]
    return value


def score(report, dev_report):
    p = report['protocol']
    if sha(p) != report['protocol_sha256']:
        raise ValueError('protocol fingerprint mismatch')
    if (p['id'] != 'm4-sealed-motif-cycle-v2' or p['plan'] != 'M4_INDEPENDENT_WORLDS_PLAN.md'
            or p['worlds'] != list(WORLDS) or p['streams'] != list(STREAMS) or p['anchor'] != [87, 0]
            or (p['solved'], p['formed'], p['need_streams'], p['failures_to_stop'], p['scale'])
            != (SOLVED, FORMED, [NEED_FORMED, NEED_INC, NEED_SOLVE, HARM_MAX], FAILURES_TO_STOP, 1)):
        raise ValueError('report protocol differs from the registered M4 rule')
    stopped = report.get('early_stop', [])
    if not isinstance(stopped, list) or len(set(stopped)) != len(stopped) or not set(stopped) <= STOP_REASONS:
        raise ValueError('unknown or duplicate early-stop reason')
    if report.get('complete') != (not stopped):
        raise ValueError('complete flag and early-stop record disagree')
    cells = report['cells']
    if set(cells) - CELLS - {ANCHOR_KEY}:
        raise ValueError('unexpected cell key')
    missing = CELLS - set(cells)
    if missing and not stopped:
        raise ValueError('sealed cells are missing without a registered early stop')
    if ANCHOR_KEY not in cells or ANCHOR_KEY not in dev_report['cells']:
        raise ValueError('development anchor is absent')
    anchor_ok = without_timings(cells[ANCHOR_KEY]) == without_timings(dev_report['cells'][ANCHOR_KEY])
    if ('anchor' in stopped) == anchor_ok:
        raise ValueError('anchor stop and anchor reproduction disagree')
    if not anchor_ok and len(cells) != 1:
        raise ValueError('sealed cells after failed anchor')

    per = {}
    for key in sorted(CELLS & set(cells)):
        cell = cells[key]
        if f"w{cell['world']}_s{cell['stream']}" != key or cell['scale'] != 1:
            raise ValueError(f'{key}: wrong cell identity or scale')
        branches = cell['branches']
        ids = set(cell['deep_ids'])
        shallow_ids = set(branches['WAKE']['shallow'])
        if len(cell['deep_ids']) != N_DEEP or ids & shallow_ids or not math.isfinite(cell['prequential']):
            raise ValueError(f'{key}: invalid task list or prequential cost')
        row = {}
        hits = {}
        for branch in ('WAKE', 'INC', 'CYC', 'FCYC'):
            b = branches[branch]
            if (set(b['deep']) != ids or set(b['shallow']) != shallow_ids
                    or (branch != 'WAKE' and set(b['deep_routes']) != ids)):
                raise ValueError(f'{key} {branch}: unpaired tasks')
            deep = list(branches[branch]['deep'].values())
            shallow = list(branches[branch]['shallow'].values())
            if len(deep) != N_DEEP or len(shallow) != N_SHALLOW or not all(map(math.isfinite, deep + shallow)):
                raise ValueError(f'{key} {branch}: wrong count or non-finite score')
            hits[branch] = sum(v < SOLVED for v in deep)
            row[branch] = {'solved': hits[branch] / N_DEEP,
                           'shallow_median': statistics.median(shallow)}
        row['forks'] = len(branches['FCYC']['fork']['forks'])
        row['formed'] = row['FCYC']['shallow_median'] < FORMED
        row['incumbent_solves'] = row['INC']['solved'] >= BAR
        row['fcyc_solves'] = row['FCYC']['solved'] >= BAR
        row['paired_gain'] = hits['FCYC'] - hits['INC'] >= GAIN * N_DEEP
        row['harm'] = row['CYC']['solved'] >= BAR and row['FCYC']['solved'] < BAR
        row['rescue'] = row['CYC']['solved'] < BAR and row['FCYC']['solved'] >= BAR
        per[key] = row

    counts = {name: sum(row[name] for row in per.values())
              for name in ('formed', 'incumbent_solves', 'fcyc_solves', 'paired_gain', 'harm', 'rescue')}
    done = len(per)
    required_stops = set()
    if not anchor_ok:
        required_stops.add('anchor')
    if done - counts['formed'] >= FAILURES_TO_STOP:
        required_stops.add('formation')
    if counts['harm'] >= HARM_MAX:
        required_stops.add('harm')
    if counts['incumbent_solves'] >= NEED_INC:
        required_stops.add('incumbent')
    if (done - counts['fcyc_solves'] >= FAILURES_TO_STOP
            or done - counts['paired_gain'] >= FAILURES_TO_STOP):
        required_stops.add('primary')
    if set(stopped) != required_stops:
        raise ValueError(f'early-stop record {stopped} does not match determined stops {sorted(required_stops)}')

    complete = not missing
    formation_broken = done - counts['formed'] >= FAILURES_TO_STOP or (complete and counts['formed'] < NEED_FORMED)
    if not anchor_ok:
        label = 'UNINTERPRETABLE'
    elif formation_broken:
        label = 'FORMATION_BROKEN'
    elif counts['incumbent_solves'] >= NEED_INC:
        label = 'NO_NECESSITY'
    elif counts['harm'] >= HARM_MAX:
        label = 'REPAIR_HARMS'
    elif complete and counts['fcyc_solves'] >= NEED_SOLVE and counts['paired_gain'] >= NEED_SOLVE:
        label = 'SEALED_REPAIRED_CYCLE_SOLVES'
    else:
        label = 'PARTIAL'
    if label == 'SEALED_REPAIRED_CYCLE_SOLVES' and stopped:
        raise ValueError('positive verdict cannot use an early stop')
    expected = {'label': label, 'denominator_streams': len(CELLS), 'cells_complete': done,
                'anchor_reproduces': anchor_ok, 'counts': counts,
                'forked_streams': sum(r['forks'] > 0 for r in per.values())}
    summary = report['summary']
    agrees = all(summary.get(k) == v for k, v in expected.items())
    expected_rows = {}
    for key, row in per.items():
        branches = ('WAKE', 'INC', 'CYC', 'FCYC')
        expected_rows[key] = {**{k: row[k] for k in counts},
                              'solved_fraction': {b: row[b]['solved'] for b in branches},
                              'shallow_median': {b: row[b]['shallow_median'] for b in branches}}
    agrees &= summary.get('per_stream') == expected_rows
    by_world = {}
    for w in WORLDS:
        rows = [per[f'w{w}_s{s}'] for s in STREAMS if f'w{w}_s{s}' in per]
        by_world[str(w)] = {'completed': len(rows), 'cyc_solves': sum(r['CYC']['solved'] >= BAR for r in rows),
                            **{name: sum(r[name] for r in rows) for name in counts}}
    return {'label': label, 'denominator_streams': len(CELLS), 'cells_complete': done,
            'anchor_reproduces': anchor_ok, 'counts': counts, 'per_stream': per,
            'per_world': by_world, 'cyc_solves': sum(r['cyc_solves'] for r in by_world.values()),
            'formed_solved_and_gained': sum(r['formed'] and r['fcyc_solves'] and r['paired_gain']
                                             for r in per.values()),
            'early_stop': stopped, 'runner_label': summary.get('label'), 'agrees_with_runner': agrees,
            'report_protocol_sha256': report['protocol_sha256']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', default=str(REPORT))
    parser.add_argument('--dev-report', default=str(DEV_REPORT))
    parser.add_argument('--out', default=str(OUT))
    parser.add_argument('--root', type=Path, default=Path('artifacts/m4_sealed_motif_cycle_v2'))
    args = parser.parse_args()
    report = json.loads(Path(args.report).read_text(encoding='utf-8'))
    check_archive(report, args.root)
    result = score(report, json.loads(Path(args.dev_report).read_text(encoding='utf-8')))
    out = Path(args.out)
    tmp = out.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(result, indent=1), encoding='utf-8')
    os.replace(tmp, out)
    print(result['label'], result['counts'], 'agrees' if result['agrees_with_runner'] else 'DISAGREES')
    if not result['agrees_with_runner']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
