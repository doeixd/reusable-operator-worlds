"""Exploratory paired transfer of archived affine libraries. Development w83 only."""
from hashlib import sha256
from itertools import permutations, product
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import scipy
from scipy.spatial import cKDTree

from row.metrics import gaussian_nll, nmse
from row.rotated_world import rotated_library
from row.world import Program, WorldConfig

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'm1_affine_20261220'
PANEL = ROOT.parent / 'm1_whole_task_20261219/panel.json'
N = 24


def check(ok, message):
    if not ok:
        raise ValueError(message)


def checked(path, digest, normalize=False):
    raw = path.read_bytes()
    if normalize:
        raw = raw.replace(b'\r\n', b'\n')
    check(sha256(raw).hexdigest() == digest, path)
    return json.loads(raw)


def libraries():
    whole = checked(SOURCE / 'result.json', '782317216264c8c92dbdfdf5dd9b3c4724598d941ce9e997e72bcd62a809f685')
    flat = checked(SOURCE / 'flat.json', '4984e38de2a64b89eadd9c147f75c13bcf7c9205b04817080d7d82e060c61b43')
    banks = {'whole': np.asarray(whole['orders'][0]['arms']['diverse']['maps']),
             'flat': np.asarray(flat['bank'])}
    for m in banks.values():
        check(m.shape == (6, 17, 16) and np.isfinite(m).all(), 'library')
        m.setflags(write=False)
    return banks


def pairs():
    # Evaluation side only. Never pass words, sides or lengths to either solver.
    data = checked(PANEL, 'bc4b74d165e9d1e103388095db72550fb59444063b3d111ffd69627277c2163b', True)
    src = data['inputs'][0]
    check(src['world'] == 83 and len(src['words']) == 364, 'development exposure')
    seen = set(src['words']) | {src['probe']}
    blocks = sorted({w for w in seen if len(w) == 3})
    check(len(blocks) == 6, 'menu')
    pool = [''.join(p) for p in permutations(blocks, 3) if ''.join(p) not in seen]
    rng = np.random.default_rng([6450, 83])
    result = []
    for i in rng.permutation(len(pool))[:N]:
        a = pool[i]
        for _ in range(10000):
            b = ''.join(rng.permutation(list(a)))
            if b not in seen and not any(g in b for g in blocks):
                break
        else:
            raise ValueError('no match')
        result.append((a, b))
        seen.update((a, b))
    check(len(result) == N and len({w for pair in result for w in pair}) == 2*N, 'duplicates')
    return result


def execute(bank, route, x):
    for k in route:
        x = x @ bank[k, :16] + bank[k, 16]
    return x


def compile_whole(bank):
    mats = [np.c_[m, np.eye(17)[:, -1]] for m in bank]
    return np.stack([(a @ b @ c)[:, :16] for a, b, c in product(mats, repeat=3)])


def whole_choice(cache, x, y):
    values = cache.transpose(0, 2, 1) @ np.r_[x, 1.]
    best = int(np.argmin(np.sum((values-y)**2, axis=1)))
    return [best//36, (best//6)%6, best%6]


def backward(bank):
    inv = np.linalg.inv(bank[:, :16])
    return np.concatenate((inv, -bank[:, 16:17] @ inv), axis=1)


def states(x, bank, depth):
    out = [x[None, :]]
    for _ in range(depth):
        out.append((out[-1] @ bank[:, :16] + bank[:, None, 16]).reshape(-1, 16))
    return out


def flat_choice(bank, inverse, x, y):
    f = states(x, bank, 4)
    b = states(y, inverse, 5)
    best = None
    count = 0
    for d in range(1, 10):
        l = d//2
        hits = cKDTree(b[d-l]).query_ball_point(f[l], .16*np.linalg.norm(y), workers=1)
        for i, neighbors in enumerate(hits):
            for j in neighbors:
                route = [i//6**p % 6 for p in range(l)] + [j//6**p % 6 for p in reversed(range(d-l))]
                candidate = (float(np.sum((execute(bank, route, x)-y)**2)), route)
                count += 1
                if best is None or candidate < best:
                    best = candidate
    return (best[1] if best else []), count


def evaluate(bank, route, x, y, q, v):
    # Commit once after example one. All remaining predictions are open-loop.
    pre = np.concatenate((np.zeros((1,16)), execute(bank, route, x[1:])))
    return {'route': route, 'query_nmse': nmse(execute(bank, route, q), v),
            'gaussian_nats': gaussian_nll(pre, y)}


def gates():
    banks = libraries()
    flat = banks['flat']
    inv = backward(flat)
    x = np.arange(16, dtype=float)-8
    for length in (1, 4, 9):
        route = list(range(6))[:length] + [0]*max(0,length-6)
        target = execute(flat, route, x)
        check(flat_choice(flat, inv, x, target)[0] == route, 'route decoder')
    check(flat_choice(flat, inv, np.zeros(16), np.full(16, 100.)) == ([], 0), 'empty search')
    w = banks['whole']
    check(whole_choice(compile_whole(w), x, execute(w,[0,3,5],x)) == [0,3,5], 'whole decoder')
    for a,b in pairs():
        check(sorted(a) == sorted(b), 'pair composition')
    # Reproduce all archived deep one-example choices before using new inputs.
    source = json.loads((SOURCE/'result.json').read_bytes())['orders'][0]['arms']['diverse']['tasks']
    frozen = json.loads((SOURCE/'flat.json').read_bytes())['rows'][-24:]
    old = json.loads((ROOT.parent/'m1_sizing/w83_s0.json').read_bytes())['deep_test']['deep']
    teacher = rotated_library(WorldConfig(seed=83))
    cache = compile_whole(w)
    for i, (r,s,t) in enumerate(zip(source, frozen, old, strict=True)):
        z = np.random.default_rng([6402,83,1,i]).normal(size=(1,16))
        target = Program(tuple(t['program'])).execute(teacher,z)[0]
        choice = whole_choice(cache,z[0],target)
        check(choice[0]*36+choice[1]*6+choice[2] == r['choices'][0], 'whole anchor')
        check(flat_choice(flat,inv,z[0],target)[0] == s['route'], 'flat anchor')


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--gates', action='store_true')
    args = ap.parse_args()
    gates()
    if args.gates:
        print('controls and archived choices passed')
        return
    check(not subprocess.check_output(['git','status','--porcelain']), 'clean checkout required')
    commit = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    dest = ROOT/'transfer.json'
    check(not dest.exists(), 'existing result')
    banks = libraries()
    teacher = rotated_library(WorldConfig(seed=83))
    setup = {}
    cache = {}
    for name, fn in [('whole',compile_whole), ('flat',backward)]:
        t = perf_counter()
        cache[name] = fn(banks[name])
        setup[name] = dict(seconds=perf_counter()-t, bytes=banks[name].nbytes+cache[name].nbytes)
    rows = []
    for i, pair in enumerate(pairs()):
        rng = np.random.default_rng([6451,83,i])
        x = rng.normal(size=(128,16))
        q = rng.normal(size=(256,16))
        for side, word in zip(('motif','shift'),pair,strict=True):
            prog = Program(tuple(map(int,word)))
            y,v = prog.execute(teacher,x),prog.execute(teacher,q)
            row = dict(pair=i, side=side, program=word)
            for name,bank in banks.items():
                start = perf_counter()
                if name == 'whole':
                    route, hits = whole_choice(cache[name],x[0],y[0]), None
                else:
                    route, hits = flat_choice(bank,cache[name],x[0],y[0])
                seconds = perf_counter()-start
                score_start = perf_counter()
                row[name] = evaluate(bank,route,x,y,q,v)
                row[name].update(hits=hits, search_s=seconds, scoring_s=perf_counter()-score_start)
            rows.append(row)
    report = dict(status='exploratory',commit=commit,world=83,order=0,setup=setup,rows=rows,
                  python=sys.version,numpy=np.__version__,scipy=scipy.__version__,
                  code_sha256=sha256(Path(__file__).read_bytes().replace(b'\r\n',b'\n')).hexdigest())
    tmp = dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(report,indent=1,allow_nan=False)+'\n',encoding='utf8')
    tmp.replace(dest)


if __name__ == '__main__':
    main()
