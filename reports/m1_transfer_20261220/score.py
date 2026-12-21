"""Recount the development transfer panel without importing the runner."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import median

import numpy as np
from row.rotated_world import rotated_library
from row.world import WorldConfig

HERE = Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_bytes())


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def screen(rows, seen):
    blocks = {x for x in seen if len(x)==3}
    require(len(rows)==48 and len({r['program'] for r in rows})==48 and len(blocks)==6, 'panel')
    for i in range(24):
        a,b = rows[2*i:2*i+2]
        require(a['pair']==b['pair']==i and (a['side'],b['side'])==('motif','shift'), 'identity')
        u,v = a['program'],b['program']
        require(len(u)==len(v)==9 and Counter(u)==Counter(v) and set(u)<=set('012345'), 'match')
        require(u not in seen and v not in seen, 'exposure')
        require(len({u[:3],u[3:6],u[6:]} & blocks)==3, 'positive')
        require(all(v[j:j+3] not in blocks for j in range(7)), 'shift')


def apply(z, route, bank):
    value = np.atleast_2d(z)
    for k in route:
        require(type(k) is int and 0<=k<6, 'index')
        value = np.c_[value,np.ones(len(value))] @ bank[k]
    return value


def check_metrics(row, bank, x,y,q,v):
    route = row['route']
    pred = apply(q,route,bank)
    err = float(np.sum((pred-v)**2)/np.sum((v-v.mean(0))**2))
    pre = apply(x,route,bank).copy()
    pre[0] = 0
    nats = float(50*np.sum((pre-y)**2)+1024*math.log(2*math.pi*.01))
    np.testing.assert_allclose([row['query_nmse'],row['gaussian_nats']],[err,nats],rtol=1e-10)
    require(0<row['search_s']<3600 and 0<row['scoring_s']<3600, 'timers')
    return err,nats


def score(doc):
    impl = (HERE/'transfer.py').read_bytes().replace(b'\r\n',b'\n')
    require(doc['code_sha256']==hashlib.sha256(impl).hexdigest(), 'stale code')
    require((doc['world'],doc['order'],doc['status'])==(83,0,'exploratory'), 'scope')
    raw = (HERE.parent/'m1_whole_task_20261219/panel.json').read_bytes().replace(b'\r\n',b'\n')
    require(hashlib.sha256(raw).hexdigest() == 'bc4b74d165e9d1e103388095db72550fb59444063b3d111ffd69627277c2163b', 'panel digest')
    panel = json.loads(raw)['inputs'][0]
    rows = doc['rows']
    screen(rows, set(panel['words']+[panel['probe']]))
    aff = HERE.parent/'m1_affine_20261220'
    for filename,ref in [('flat','verified_flat'),('result','verified')]:
        require(hashlib.sha256((aff/(filename+'.json')).read_bytes()).hexdigest() ==
                read(aff/(ref+'.json'))['verified'], 'changed fit')
    maps = {'flat':np.array(read(aff/'flat.json')['bank']),
            'whole':np.array(read(aff/'result.json')['orders'][0]['arms']['diverse']['maps'])}
    teacher = rotated_library(WorldConfig(seed=83))
    out = {}
    for row in rows:
        g = np.random.default_rng(np.random.SeedSequence([6451,83,row['pair']]))
        z = g.standard_normal((384,16))
        x,q = z[:128],z[128:]
        for j in row['program']:
            z = teacher[int(j)](z)
        y,v = z[:128],z[128:]
        for arm,bank in maps.items():
            obj = row[arm]
            r = obj['route']
            require(len(r)==3 if arm=='whole' else 0<=len(r)<=9, 'length')
            e,n = check_metrics(obj,bank,x,y,q,v)
            if arm=='whole':
                # Exact minimum among all 216 expressions, evaluated sequentially.
                scores = [(np.linalg.norm(apply(x[0],[i,j,k],bank)-y[0]),[i,j,k])
                          for i,j,k in np.ndindex(6,6,6)]
                require(min(scores)[1]==r, 'whole choice')
            elif r:
                require(obj['hits']>=1, 'flat hit')
                l = len(r)//2
                mid = y[0]
                for k in reversed(r[l:]):
                    mid = np.linalg.solve(bank[k,:16].T,mid-bank[k,16])
                require(np.linalg.norm(apply(x[0],r[:l],bank)-mid)<=.16*np.linalg.norm(y[0]), 'radius')
            else:
                require(obj['hits']==0, 'fallback')
            out.setdefault(arm+'_'+row['side'],[]).append((e,n,obj['search_s'],obj['scoring_s']))
    summary = {}
    for key,vals in out.items():
        errs,nats,search,scoring = zip(*vals)
        summary[key] = dict(n=len(vals),solved=sum(x<.20 for x in errs),median=median(errs),
                            worst=max(errs),best=min(errs),mass_nats=sum(nats)+len(vals)*2048*math.log(256),
                            search_s=sum(search),scoring_s=sum(scoring))
    return summary


if __name__=='__main__':
    print(json.dumps(score(read(HERE/'transfer.json')),allow_nan=False,indent=2))
