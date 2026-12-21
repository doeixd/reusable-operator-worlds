# Independent mixed-length check

Regenerate M1 development data, refit the library, and use a separate
range search on the first three coordinates with an exact 16-coordinate
filter. Repeat the deep search with the next task's first output as a
negative control. These verification probes are post hoc.

```python
import json,sys,hashlib,math
from pathlib import Path
from collections import Counter
import numpy as np
import psutil
from scipy.spatial import cKDTree

def check(b):
    if not b:
        raise ValueError('flat verification failed')

check(psutil.virtual_memory().available>3*2**30)
from row.experiments.motif_stream import build_stream
raw=Path(sys.argv[2]).read_bytes()
rec=json.loads(raw)
_,_,tasks,plan,shallow,deep,_=build_stream(83,0)
anchors=[t for t in tasks if plan[t.task_id]==1]
check(len(anchors)==60 and len(shallow)==192 and len(deep)==24)
check(len(set(t.task_id for t in anchors+shallow+deep))==276)
kept=[]
mats=[]
for i,t in enumerate(anchors):
    m=np.linalg.pinv(np.c_[t.train_x[:64],np.ones(64)])@t.train_y[:64]
    if all(np.linalg.norm(m-b)**2>.20*np.linalg.norm(b)**2 for b in mats):
        mats.append(m)
        kept.append(i)
check(rec['selected']==kept)
np.testing.assert_allclose(rec['bank'],mats,rtol=0,atol=1e-12)
k=len(mats)
ops=np.array([np.c_[m,np.eye(17)[:,-1]] for m in mats])
inverse=np.linalg.inv(ops)

def expand(z,op,depth):
    out=[np.r_[z,1.][None,:]]
    for _ in range(depth):
        out.append(np.einsum('ij,ajk->iak',out[-1],op).reshape(-1,17))
    return out

def digits(i,n):
    return [i//k**j%k for j in reversed(range(n))]

def forward(x,route):
    z=np.c_[x,np.ones(len(x))]
    for i in route:
        z=z@ops[i]
    return z[:,:-1]

def verify_search(x,y):
    front=expand(x,ops,4)
    end=expand(y,inverse,5)
    radius=.16*np.linalg.norm(y)
    counts=[]
    wins=[]
    for j in range(1,10):
        l=j//2
        f,b=front[l],end[j-l]
        # A full-dimensional hit cannot be farther in projection.
        pairs=cKDTree(f[:,:3]).sparse_distance_matrix(cKDTree(b[:,:3]),radius,output_type='coo_matrix')
        hit=np.sum((f[pairs.row]-b[pairs.col])**2,axis=1)<=radius**2
        counts.append(int(hit.sum()))
        for a,c in zip(pairs.row[hit],pairs.col[hit]):
            r=digits(int(a),l)+digits(int(c),j-l)[::-1]
            wins.append((np.linalg.norm(forward(x[None],r)-y)**2,r))
    return (min(wins)[1] if wins else []),counts

def error(t,r):
    return float(np.sum((forward(t.eval_x,r)-t.eval_y)**2)/np.sum((t.eval_y-t.eval_y.mean(0))**2))

for t,row in zip(shallow+deep,rec['rows'],strict=True):
    route,hits=verify_search(t.train_x[0],t.train_y[0])
    check(route==row['route'] and hits==row['matches'] and len(t.program.primitive_ids)==row['length'])
    p=forward(t.train_x,route)
    p[0]=0.
    nll=np.sum((p-t.train_y)**2)*50+p.size*.5*math.log(math.pi*.02)
    np.testing.assert_allclose([error(t,route),nll],[row['nmse'],row['nats']],rtol=1e-9,atol=1e-11)

negative=[]
for i,t in enumerate(deep):
    route,hits=verify_search(t.train_x[0],deep[(i+1)%24].train_y[0])
    negative.append(dict(route=route,hits=sum(hits),query=error(t,route)))
summary=[]
for d in (3,4,5,9):
    rows=[r for r in rec['rows'] if r['length']==d]
    vals=[r['nmse'] for r in rows]
    nats=sum(r['nats'] for r in rows)
    summary.append(dict(length=d,n=len(rows),solved=sum(v<.20 for v in vals),
                        right_length=sum(len(r['route'])==d for r in rows),
                        distinct_programs=len(set(t.program.primitive_ids for t in shallow+deep if len(t.program.primitive_ids)==d)),
                        median=float(np.median(vals)),worst=max(vals),nats=nats,
                        mass_nats=nats+len(rows)*128*16*math.log(256),hits=Counter(sum(r['matches']) for r in rows),
                        search_s=sum(r['search_s'] for r in rows),scoring_s=sum(r['scoring_s'] for r in rows)))
print(json.dumps(dict(verified=hashlib.sha256(raw).hexdigest(),by_length=summary,
                      wrong_label_solved=sum(r['query']<.2 for r in negative),negative=negative),allow_nan=False,indent=2))
```
