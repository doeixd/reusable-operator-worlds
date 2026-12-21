# Where does the affine alternative break?

Exploratory diagnostic on the archived G1V development tasks, worlds
71–75. No new programs, training or inference, no change to the frozen
G1V result. This is a mathematical bound on the finite query set. It
is never a fitted learner's performance estimate.

For a single task let X contain the 256 query inputs with an extra
constant column. Let Q be an orthonormal basis for its columns.
Every fixed affine program produces an output in that column space,
because any composition of affine maps is affine. The component of Y
orthogonal to Q contributes irreducible squared error. Divide its squared
norm by the centered squared norm of Y to give a lower bound in ROW NMSE.
Compute Q from X alone and check with an independent centered SVD.
A fixed program means the chosen route cannot vary across query inputs.
Branching on the input and nonlinear features lie outside this bound.

```python
from pathlib import Path
import hashlib,json
import numpy as np
from row.world import WorldConfig
from row.form_world import generate_form_world

def check(b):
    if not b:
        raise ValueError('bound verification failed')

def sha(b):
    return hashlib.sha256(b).hexdigest()

def digest(o):
    return sha(json.dumps(o,sort_keys=True,separators=(',',':'),allow_nan=False).encode())

def bound(x,y):
    a=np.c_[x,np.ones(len(x))]
    q,r=np.linalg.qr(a)
    check(np.min(np.abs(np.diag(r)))>1e-6)
    z=y-y.mean(axis=0)
    s=np.sum(z*z)
    check(s>0)
    val=float(np.sum((y-q@(q.T@y))**2)/s)
    u=np.linalg.svd(x-x.mean(axis=0),full_matrices=False)[0]
    alt=1-np.sum((u.T@z)**2)/s
    check(abs(val-alt)<1e-11 and 0<=val<=1+1e-11)
    return val

base=Path('reports/g1v_tanh_probe_20261017')
b=Path('reports/g1v_tanh_probe.json').read_bytes()
check(sha(b)=='ce623f90de87c787aa04d27f053ff6814beb82285192c44b04d10c5a019b86bf')
doc=json.loads(b)
manifest=json.loads((base/'manifest.json').read_bytes())
exit_info=json.loads((base/'exit.json').read_bytes())
check(exit_info['exit_code']==0 and exit_info['complete'] and doc['complete'])
check(manifest=={k:doc[k] for k in ('protocol','protocol_sha256')})
check(digest(doc['protocol'])==doc['protocol_sha256'])
check(doc['protocol']['worlds']==list(range(71,76)) and doc['protocol']['registered']==65536)
check(json.loads((base/'score_stdout.txt').read_bytes())['label']=='FAILS')
out=dict(source=sha(b),worlds=[])
for w in range(71,76):
    key='RR_SLEEP_w'+str(w)
    cell=json.loads((base/'cells'/(key+'.json')).read_bytes())
    r=doc['cells'][key]
    check(cell['complete'] and cell['stamp']=={'protocol_sha256':doc['protocol_sha256']})
    check(cell['record']==r and digest(r)==cell['record_sha256'] and r['world']==w and r['scale']==1)
    scores=r['terminal_per_task']
    check(scores==r['curve']['65536']['terminal_per_task'] and np.median(list(scores.values()))==r['terminal_median'])
    ts=generate_form_world(WorldConfig(seed=w),'tanh',2.).tasks
    check(len(ts)==64 and {t.task_id for t in ts}==set(scores))
    check(all(t.eval_x.shape==(256,16) for t in ts))
    x=ts[0].eval_x
    check(bound(x,x+1)<1e-20 and bound(x,x*x)>.5)
    lower={t.task_id:bound(t.eval_x,t.eval_y) for t in ts}
    check(all(np.isfinite(v) and v>=0 for v in scores.values()))
    out['worlds'].append(dict(world=w,affine_lower=lower,min_bound=min(lower.values()),
        median_bound=float(np.median(list(lower.values()))),below_bar_possible=sum(v<.2 for v in lower.values()),
        g1v_median=r['terminal_median'],g1v_below=sum(v<.2 for v in scores.values()),
        g1v_below_bound=sum(scores[k]<v for k,v in lower.items()),g1v_worst=max(scores.values())))
print(json.dumps(out,allow_nan=False,indent=2))
```
