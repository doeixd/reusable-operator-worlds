"""Post-run verification for the complete M4 archive only. Run from the repo root.

Pass --work to check untracked wake artifacts at the original local paths too.
No training, scoring on examples, or world generation.
"""
import argparse
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median

BASE = Path(__file__).resolve().parent
RUN = 'm4_sealed_motif_cycle_v2'
COMMIT = '343a0f283c9b76842586996def6ef98aed05be87'
STAMP = '5f01ac46a0b611324c26b41767dc0cf8896bfbdcc2afddb024daefc3b6b91fec'


def read(path):
    return json.loads(path.read_bytes())


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def canonical(data):
    return sha256(json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def stable(obj):
    if isinstance(obj, dict):
        return {k: stable(v) for k, v in obj.items() if k not in ('wake_seconds', 'seconds', 'search_seconds')}
    if isinstance(obj, list):
        return [stable(x) for x in obj]
    return obj


def work_check(key, rec, finished):
    import torch
    import yaml
    from row.provenance import build_fingerprint
    folder = Path('artifacts') / RUN / 'work' / key / 'lifetime'
    cfg = yaml.safe_load((folder / 'config.yaml').read_bytes())
    require(read(folder / 'fingerprint.json') == build_fingerprint(cfg, 'rotated_discrete_fast', COMMIT), key)
    require((folder / 'git_commit.txt').read_text().strip() == COMMIT, key)
    w = cfg['world']
    require((w['seed'], w['examples_per_task'], w['evaluation_examples']) == (rec['world'], 128, 256), key)
    require(cfg['rotated_discrete_fast_model']['seed'] == 5000, key)
    model = folder / 'model.pt'
    stamp = model.stat().st_mtime
    require(finished - rec['seconds'] - 60 < stamp <= finished, key + ' model freshness')
    state = torch.load(model, weights_only=True, map_location='cpu')['model_state_dict']
    require(all(torch.isfinite(v).all() for v in state.values()), key)
    params = b''.join(t.numpy().tobytes() for k, t in state.items() if k.startswith('library.'))
    require(sha256(params).hexdigest() == rec['wake_library_sha256'], key)
    stream = read(folder / 'world_programs.json')
    progs = {t['task_id']: t['primitive_ids'] for t in stream}
    require(len(stream) == len(progs) == 364, key)
    require({k for k, p in progs.items() if 3 <= len(p) <= 5} == set(rec['branches']['WAKE']['shallow']), key)
    require([progs[k] for k in rec['deep_ids']] == rec['deep_programs'], key)
    require({k for k, p in progs.items() if len(p) == 9} == set(rec['deep_ids']), key)
    total, index = 0., 0
    with (folder / 'metrics.jsonl').open(encoding='utf8') as f:
        for line in f:
            if '"record_type": "prequential"' not in line:
                continue
            row = json.loads(line)
            i, j = divmod(index, 128)
            require(row['task_id'] == stream[i]['task_id'] and row['n_seen'] == j, key)
            total += row['nll']
            require(total == row['cumulative_nll'], key)
            index += 1
    require(index == 364 * 128 and total == rec['prequential'] ==
            read(folder / 'summary.json')['cumulative_prequential_gaussian_log_loss'], key)
    return sha256(model.read_bytes()).hexdigest()


def main(work):
    if work:
        import torch
        torch.set_num_threads(1)
    report = read(BASE.parent / (RUN + '.json'))
    score = read(BASE.parent / (RUN + '_score.json'))
    supervisor = read(BASE / 'supervisor_m4.json')
    require(supervisor['commit'] == COMMIT and supervisor['exit'] == 0 and supervisor['stage'] == 'scored', RUN)
    require(report['complete'] and not report['early_stop'] and report['protocol_sha256'] ==
            canonical(report['protocol']) == STAMP, RUN)
    require(read(BASE / 'exit.json')['exit_code'] == 0 and read(BASE / 'status.json')['cells_done'] == 31, RUN)
    require(read(BASE / 'anchor_check.json')['reproduces'] and
            stable(report['cells']['w87_s0']) ==
            stable(read(BASE.parent / 'm3_fork_cycle.json')['cells']['w87_s0']), 'anchor')
    dry = BASE / 'dry'
    proof = read(dry / 'interrupted_cell.json')
    require(sha256((dry / 'cells' / (proof['key']+'.json')).read_bytes()).hexdigest() == proof['sha256'], 'reuse')
    require(read(dry / 'exit.json')['exit_code'] == 0, 'dry exit')
    for s in (0, 1):
        filename = f'w99_s{s}.json'
        require(stable(read(dry / 'cells' / filename)['record']) ==
                stable(read(BASE.parent / 'm3_fork_cycle_20261029/dry_cells' / filename)['record']), filename)
    keys = ['w87_s0'] + [f'w{w}_s0' for w in range(1130, 1160)]
    require(set(keys) == set(report['cells']) == {p.stem for p in (BASE / 'cells').glob('*.json')}, 'keys')
    log = (BASE / 'run.log').read_text()
    end = datetime.fromisoformat(report['finished_utc'])
    rows, models = {}, {}
    for key in keys:
        require(log.count('cell submitted '+key) == log.count('cell finished '+key+' ') == 1, key)
        cell = read(BASE / 'cells' / (key+'.json'))
        rec = cell['record']
        require(cell['complete'] and cell['stamp'] == {'protocol_sha256': STAMP} and
                canonical(rec) == cell['record_sha256'] and rec == report['cells'][key], key)
        finished = datetime.fromisoformat(cell['finished_utc'])
        require(finished <= end and rec['scale'] == 1 and rec['stream'] == 0 and
                key == f"w{rec['world']}_s0" and rec['trained_tasks'] == rec['stream_tasks'] == 364, key)
        if work:
            models[key] = work_check(key, rec, finished.timestamp())
        if key == 'w87_s0':
            continue
        arms = rec['branches']
        ids = set(rec['deep_ids'])
        shallow = set(arms['WAKE']['shallow'])
        require(len(ids) == 48 and len(shallow) == 192 and ids.isdisjoint(shallow), key)
        counts = {}
        for arm in ('WAKE','INC','CYC','FCYC'):
            a = arms[arm]
            require(set(a['deep']) == ids and set(a['shallow']) == shallow, key)
            require(all(math.isfinite(v) and v >= 0 for v in [*a['deep'].values(),*a['shallow'].values()]), key)
            if arm != 'WAKE':
                require(set(a['deep_routes']) == ids and a['library_sha256_before_sleep'] != a['library_sha256'], key)
                require(all(len(r['route']) == 9 and all(0 <= j < 12 for j in r['route'])
                            for r in a['deep_routes'].values()), key)
            counts[arm] = sum(x < .2 for x in a['deep'].values())
        n = len(arms['FCYC']['fork']['forks'])
        if not n:
            for field in ('shallow','deep','deep_routes','library_sha256'):
                require(arms['FCYC'][field] == arms['CYC'][field], key)
        f, c, i = counts['FCYC'], counts['CYC'], counts['INC']
        row = dict(formed=median(arms['FCYC']['shallow'].values()) < .05, incumbent_solves=i >= 39,
                   fcyc_solves=f >= 39, paired_gain=f-i >= 24, harm=f < 39 <= c, rescue=c < 39 <= f)
        require(all(v == score['per_stream'][key][k] for k,v in row.items()), key)
        passed = {b: {i for i in ids if arms[b]['deep'][i] < .2} for b in ('FCYC','CYC')}
        rows[key] = dict(**row, forks=n, hits=counts, joint=row['formed'] and f >= 39 and f-i >= 24,
                         gained=len(passed['FCYC'] - passed['CYC']), lost=len(passed['CYC'] - passed['FCYC']))
    totals = {k: sum(r[k] for r in rows.values()) for k in ('formed','incumbent_solves','fcyc_solves',
                                                           'paired_gain','harm','rescue')}
    joint = sum(r['joint'] for r in rows.values())
    require(totals == score['counts'] and joint == score['formed_solved_and_gained'], 'summary')
    require(totals['formed'] >= 28 and totals['incumbent_solves'] < 28 and totals['harm'] < 2 and
            min(totals['paired_gain'],totals['fcyc_solves']) >= 28 and
            report['summary']['label'] == score['label'] == 'SEALED_REPAIRED_CYCLE_SOLVES', 'positive rule')
    print(json.dumps(dict(protocol=STAMP, counts=totals, joint=joint,
                          fork_histogram=Counter(r['forks'] for r in rows.values()),
                          hits={a:sum(r['hits'][a] for r in rows.values()) for a in ('WAKE','INC','CYC','FCYC')},
                          gained=sum(r['gained'] for r in rows.values()), lost=sum(r['lost'] for r in rows.values()),
                          rows=rows, local_wake_files=models), indent=1))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', action='store_true')
    main(parser.parse_args().work)
