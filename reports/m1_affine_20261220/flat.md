# Follow-up on the M1 affine control

Post hoc, exploratory development calculation on world 83, order 0 only.
Use the 60 length-one tasks, each with its first 64 examples. No other task
trains the library. Reuse the .20 diversity rule from audit.md. Do not tell
the search which length is correct. Search all lengths 1 through 9 on the
first support pair, splitting each length roughly in half for efficiency.
Join forward states and inverse states within .16 times target norm using
a Euclidean range query. Recheck candidates in the forward direction and
minimize squared support error. If none qualify, emit the identity and count
the miss. This is approximate search. The radius is a heuristic chosen
after seeing the whole-task fit on these data. No teacher information
enters the estimator. All predictions following the first use a fixed
program. Test all 192 previously shallow tasks and 24 M1 deep tasks
individually with fresh state. Only deep tasks were held out in M1 itself.
This tests a different learner on archived examples, never M1 or M4 weights.

```python
import json,hashlib,time,sys,itertools
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from row.metrics import nmse,gaussian_nll
from row.world import WorldConfig,Program,_draw_opaque_task_ids
from row.rotated_world import rotated_library
from row.curriculum_world import CurriculumWorldConfig,generate_curriculum_world

def check(ok):
    if not ok:
        raise ValueError('check failed')

def read(path,sha):
    b=path.read_bytes()
    check(hashlib.sha256(b).hexdigest().upper()==sha)
    return json.loads(b)

def data():
    archive=read(Path(sys.argv[1])/'w83_s0/world_programs.json',
                 'DF215A25ED21F16B223CD4F679116CDFB2AD170D2FAFFD524286450B32236CE5')
    rec=read(Path('reports/m1_sizing/w83_s0.json'),
             '33D85F0CC0F66D84547AF86A4215F74333EC28F571609C58B8F346F932FA808B')
    cfg=WorldConfig(seed=83,program_length=5)
    teacher=rotated_library(cfg)
    anchors=generate_curriculum_world(CurriculumWorldConfig.from_world(
        cfg,program_length=1,tasks=60,stage='length-1')).tasks
    by={t.task_id:t for t in anchors}
    source=[by[t['task_id']] for t in archive if len(t['primitive_ids'])==1]
    check(len(source)==60 and len(set(t.task_id for t in source))==60)
    ids=_draw_opaque_task_ids(np.random.default_rng([6403,83]),216,
            {t['task_id'] for t in archive if len(t['primitive_ids'])<=2})
    progs={t['task_id']:t['primitive_ids'] for t in archive}
    tests=[]
    for k,ps in enumerate(([progs[i] for i in ids[:192]],[r['program'] for r in rec['deep_test']['deep']])):
        for j,p in enumerate(ps):
            f=Program(tuple(p))
            g=np.random.default_rng([6402,83,k,j])
            x,q=g.normal(size=(128,16)),g.normal(size=(256,16))
            tests.append((x,f.execute(teacher,x),q,f.execute(teacher,q),len(p)))
    check(len(tests)==216)
    return [(t.train_x[:64],t.train_y[:64]) for t in source],tests

def library(train):
    bank,chosen=[],[]
    for i,(x,y) in enumerate(train):
        m=np.linalg.lstsq(np.c_[x,np.ones(len(x))],y,rcond=None)[0]
        if all(np.sum((m-b)**2)>.20*np.sum(b*b) for b in bank):
            bank.append(m)
            chosen.append(i)
    check(2<=len(bank)<=7) # bound work, never truncate
    return np.array(bank),chosen

def run(x,route,bank):
    for j in route:
        x=x@bank[j,:16]+bank[j,16]
    return x

def layers(z,bank,n):
    out=[z[None,:]]
    for _ in range(n):
        out.append((out[-1]@bank[:,:16]+bank[:,None,16]).reshape(-1,16))
    return out

def decode(i,n,k):
    return [(i//k**j)%k for j in range(n)]

def search(x,y,bank,back):
    f=layers(x,bank,4)
    b=layers(y,back,5)
    radius=.16*np.linalg.norm(y)
    best=None
    matches=[]
    for d in range(1,10):
        l=d//2
        hits=cKDTree(b[d-l]).query_ball_point(f[l],radius,workers=1)
        matches.append(sum(map(len,hits)))
        for i,j in ((i,j) for i,js in enumerate(hits) for j in js):
            route=decode(i,l,len(bank))+decode(j,d-l,len(bank))[::-1]
            loss=float(np.square(run(x,route,bank)-y).sum())
            if best is None or (loss,route)<best:
                best=(loss,route)
    return (best[1] if best else []),matches

def main():
    train,tests=data()
    start=time.perf_counter()
    bank,chosen=library(train)
    inv=np.linalg.inv(bank[:,:16])
    back=np.concatenate((inv,-bank[:,16:17]@inv),axis=1)
    info=dict(selected=chosen,bank=bank.tolist(),setup_s=time.perf_counter()-start,
              raw_bytes=bank.nbytes+back.nbytes,rows=[])
    check(np.allclose(run(run(np.eye(16),[1,0],bank),[0,1],back),np.eye(16)))
    check(search(np.zeros(16),np.ones(16)*100,bank,back)[0]==[])
    for x,y,q,v,d in tests:
        start=time.perf_counter()
        r,hits=search(x[0],y[0],bank,back)
        duration=time.perf_counter()-start
        start=time.perf_counter()
        pre=np.concatenate((np.zeros((1,16)),run(x[1:],r,bank)))
        error=nmse(run(q,r,bank),v)
        loss=gaussian_nll(pre,y)
        info['rows'].append(dict(length=d,route=r,matches=hits,nmse=error,nats=loss,
                                 search_s=duration,scoring_s=time.perf_counter()-start))
    print(json.dumps(info,allow_nan=False))

if __name__=='__main__':
    main()
```
