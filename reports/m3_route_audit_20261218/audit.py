"""Tier 0 exploratory route diagnostics. Run from the repo root. No training.

The archived routes precede sleep. Terminal query scores follow sleep. Teacher
tokens are diagnostic labels only. Hold out all copies of the target program
when reconstructing its route from the remaining deep-task records.
"""
import json
import hashlib
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from row.experiments import score_m2_motif_cycle as m2, score_m3_fork_cycle as m3

OUT = Path(__file__).resolve().parent


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def data(scorer, date):
    source = scorer.REPORT
    folder = source.parent / (source.stem + '_' + date)
    doc = json.loads(source.read_bytes())
    protocol = json.dumps(doc['protocol'], sort_keys=True, separators=(',', ':')).encode()
    check(hashlib.sha256(protocol).hexdigest() == doc['protocol_sha256'], 'protocol')
    exit_info = json.loads((folder / 'exit.json').read_bytes())
    manifest = json.loads((folder / 'manifest.json').read_bytes())
    check(exit_info['exit_code'] == 0 and exit_info['complete'] and
          manifest['protocol_sha256'] == doc['protocol_sha256'], 'archive')
    rescored = scorer.score(doc)
    check(rescored['agrees_with_runner'] and rescored == json.loads(scorer.OUT.read_bytes()), 'rescore')
    return doc['cells']


def consistent(p, r):
    """Whether ANY function primitive -> slot could encode the entire route."""
    return len(set(zip(p, r, strict=True))) == len(set(p))


def tokens(p, r, model):
    if model == 'primitive':
        return [(t, (v,)) for t, v in zip(p, r, strict=True)]
    if model == 'phase':
        return [((i % 3, t), (r[i],)) for i, t in enumerate(p)]
    if model == 'motif':
        return [(p[i:i+3], r[i:i+3]) for i in (0, 3, 6)]
    raise ValueError(model)


def predict(training, p, model, cross_position=False):
    """One vote per observed token, lexicographic ties. Missing tokens abstain."""
    counts = defaultdict(Counter)
    for q, s in training:
        check(p != q, 'leakage')
        for i, (key, val) in enumerate(tokens(q, s, model)):
            counts[key][i, val] += 1
    answer = []
    for i, (key, _) in enumerate(tokens(p, (0,)*9, model)):
        votes = Counter()
        for (j, value), n in counts[key].items():
            if not cross_position or j != i:
                votes[value] += n
        if not votes:
            return None
        answer.extend(min(votes, key=lambda a: (-votes[a], a)))
    return tuple(answer)


def analyze(cell, branch):
    b = cell['branches'][branch]
    meta = b['mining'] if 'mining' in b else cell['mining']
    ids = cell['deep_ids']
    check(len(ids) == len(set(ids)) == 48 and set(ids) == set(b['deep_routes']) == set(b['deep']), 'task pairing')
    samples = []
    for tid, prog in zip(ids, cell['deep_programs'], strict=True):
        p = tuple(prog)
        r = tuple(b['deep_routes'][tid]['route'])
        check(len(p) == len(r) == 9 and all(prog[i:i+3] in cell['motifs'] for i in (0, 3, 6)), 'motifs')
        check(all(0 <= x < 12 for x in r) and math.isfinite(b['deep'][tid]), 'route')
        samples.append((p, r))
    rows = []
    for tid, (p, r) in zip(ids, samples, strict=True):
        train = [(q, s) for q, s in samples if q != p]
        label = b['deep'][tid] < .2
        mapped = tuple(meta['slot_of'][str(t)] for t in p)
        row = dict(id=tid, program=p, pre_sleep=r, terminal_nmse=b['deep'][tid], solved=label,
                   anchor_exact=r == mapped, conflict=not consistent(p, r),
                   phase_conflict=not consistent(tuple((i%3, t) for i,t in enumerate(p)), r),
                   in_alphabet=all(list(r[i:i+3]) in meta['alphabet'] for i in (0, 3, 6)))
        for method in ('primitive', 'phase', 'motif', 'other_positions'):
            pred = predict(train, p, 'motif' if method == 'other_positions' else method,
                           cross_position=method == 'other_positions')
            row[method] = None if pred is None else pred == r
        rows.append(row)
    return rows


def summarize(rows):
    out = {'n': len(rows)}
    for key in ('solved', 'conflict', 'phase_conflict', 'anchor_exact', 'in_alphabet', 'primitive', 'phase', 'motif', 'other_positions'):
        out[key] = sum(row[key] is True for row in rows)
        if any(row[key] is None for row in rows):
            out[key+'_missing'] = sum(row[key] is None for row in rows)
    if rows:
        out['median_nmse'] = median(row['terminal_nmse'] for row in rows)
    return out


def summary(rows):
    return {name: summarize(subset) for name, subset in (
        ('all', rows), ('solved', [r for r in rows if r['solved']]),
        ('failed', [r for r in rows if not r['solved']]),
        ('solved_conflict', [r for r in rows if r['solved'] and r['conflict']]))}


def distinct(rows):
    # Take first generated ID per program, irrespective of route or outcome.
    unique = {}
    for row in rows:
        unique.setdefault(row['program'], row)
    result = []
    for p, row in unique.items():
        train = [(q, x['pre_sleep']) for q, x in unique.items() if q != p]
        copy = dict(row)
        for method in ('primitive', 'phase', 'motif', 'other_positions'):
            pred = predict(train, p, 'motif' if method == 'other_positions' else method,
                           cross_position=method == 'other_positions')
            copy[method] = None if pred is None else pred == row['pre_sleep']
        result.append(copy)
    return result


def ratios(pairs):
    vals = [y['terminal_nmse']/x['terminal_nmse'] for x, y in pairs]
    return dict(n=len(vals), improved=sum(v < 1 for v in vals),
                minimum=min(vals), median=median(vals), maximum=max(vals)) if vals else {'n':0}


def main():
    out = {'status': 'exploratory, development only', 'script_sha256': digest(Path(__file__)),
           'inputs': {}, 'streams': {}, 'paired': {}, 'totals': {}}
    groups = defaultdict(list)
    for scorer, date, name in ((m2, '20261027', 'M2'), (m3, '20261029', 'M3')):
        cells = data(scorer, date)
        out['inputs'][str(scorer.REPORT)] = digest(scorer.REPORT)
        for key, cell in sorted(cells.items()):
            check(key == "w%d_s%d" % (cell['world'], cell['stream']), 'key')
            stream = out['streams'][key] = {}
            for b in (['CYC', 'FCYC'] if name == 'M3' else ['CYC']):
                rows = analyze(cell, b)
                unique = distinct(rows)
                stream[b] = {'tasks': rows, 'summary': summary(rows), 'distinct': summary(unique)}
                groups[name+'_'+b].extend(rows)
                groups[name+'_'+b+'_distinct'].extend(unique)
            if name == 'M2':
                continue
            before, after = (stream[b]['tasks'] for b in ('CYC', 'FCYC'))
            forked = bool(cell['branches']['FCYC']['fork']['forks'])
            if not forked:
                check(before == after, 'unforked branch mismatch')
            else:
                pairs = list(zip(before, after, strict=True))
                check(all(x['id'] == y['id'] and x['program'] == y['program'] for x, y in pairs), 'pair')
                out['paired'][key] = dict(
                    improved=sum(y['terminal_nmse'] < x['terminal_nmse'] for x,y in pairs),
                    distinct_programs=len(set(x['program'] for x,y in pairs)),
                    same_route=ratios([(x,y) for x,y in pairs if x['pre_sleep']==y['pre_sleep']]),
                    changed_route=ratios([(x,y) for x,y in pairs if x['pre_sleep']!=y['pre_sleep']]),
                    gained=sum(y['solved'] and not x['solved'] for x,y in pairs),
                    lost=sum(x['solved'] and not y['solved'] for x,y in pairs),
                    median_paired_ratio=median(y['terminal_nmse']/x['terminal_nmse'] for x,y in pairs))
                groups['forked_CYC'].extend(before)
                groups['forked_FCYC'].extend(after)
                groups['forked_CYC_distinct'].extend(distinct(before))
                groups['forked_FCYC_distinct'].extend(distinct(after))
    out['totals'] = {key: summary(rows) for key, rows in groups.items()}
    tmp = OUT/'audit.json.tmp'
    tmp.write_text(json.dumps(out, indent=1, allow_nan=False)+'\n', encoding='utf8')
    tmp.replace(OUT/'audit.json')
    print(out['paired'])
    for k, v in out['totals'].items():
        print(k, v['all'], v['solved_conflict'])


if __name__ == '__main__':
    main()
