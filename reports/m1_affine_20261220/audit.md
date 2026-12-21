# M1 affine control on archived development examples

2026-12-20. Exploratory Tier 0, world 83 only, at 343a0f2. No sealed
data, model loading, training job or changes to project code. Reconstruct
examples deterministically from the archived programs and M1 seeds. This
is an offline recalculation on the original tasks. Read only the first 64
examples of each standalone length-three task for the library. We supply
the task lengths and the three-block form. No label, input, program or
identifier of a future task enters library construction.

Before running, the question is whether M1's .20 descriptive solve bar
can distinguish neural mining from whole-task reuse. Fit affine maps
including bias by least squares. Keep the first fit. Keep a later fit if
its squared coefficient distance to each stored map exceeds .20 times
that stored map's squared norm. This ratio uses expected squared function
difference on standard normal input. No motif count supplied. Limit this
small calculation to eight maps and abort if exceeded. As a control,
keep the first six fits with no diversity test (six supplied here). Also
fit each deep task directly on its own examples. Use no polish. Success
for this shortcut would weaken the specificity of M1's endpoint. Failure
would require checking the affine execution floor and search separately.

For each fresh task, use a zero prediction at support zero. Predict each
subsequent output with the previous support minimum before including its
label. Use Gaussian sigma .1. Score on separate queries at fixed prefixes.
Report direct regression at the same prefixes. Times here are descriptive.
The new-task costs exclude the rest of the historical lifetime. Do not
claim a matched-cost win or a V1 prequential result.

```python
from pathlib import Path
import hashlib, itertools, json, time, sys
import numpy as np
from row.world import WorldConfig, Program, _draw_opaque_task_ids
from row.rotated_world import rotated_library
from row.metrics import nmse, gaussian_nll

def require(ok, key):
    if not ok:
        raise ValueError(key)

def digest(b):
    return hashlib.sha256(b).hexdigest()

def rng(*keys):
    return np.random.default_rng(np.random.SeedSequence(keys))

prefixes = (0,1,2,8,64,128)
base = Path(sys.argv[1])
source = {}
def read(path, sha):
    b = path.read_bytes()
    require(digest(b).upper() == sha, path)
    source[path.name + ':' + sha[:8]] = digest(b)
    return json.loads(b)

def examples(s):
    name = 'w83_s'+str(s)
    r = read(Path('reports/m1_sizing')/(name+'.json'),
             ['33D85F0CC0F66D84547AF86A4215F74333EC28F571609C58B8F346F932FA808B',
              '0633827D9EF62F6279A6BCBA91D46605E72CCB99AB18B25A6BFAF0EAB11A4862'][s])
    archive = read(base/name/'world_programs.json',
             ['DF215A25ED21F16B223CD4F679116CDFB2AD170D2FAFFD524286450B32236CE5',
              '4AE7768BC6FE82015DA67DFCE67F65669E246CA84A6D2F5D0D9C7EC92D1109B9'][s])
    lib = rotated_library(WorldConfig(seed=83,program_length=5))
    ids = _draw_opaque_task_ids(rng(6403,83),216,
              {t['task_id'] for t in archive if len(t['primitive_ids']) <= 2})
    order = rng(6404,83,*([s] if s else [])).permutation(316)
    require(len(archive)==316 and len(set(t['task_id'] for t in archive))==316, 'archive')
    train, tests = [], []
    for i,t in zip(order,archive,strict=True):
        p=t['primitive_ids']
        if i<124:
            require(len(p) in [1,2], 'anchor')
            continue
        j=int(i)-124
        require(t['task_id']==ids[j] and 3<=len(p)<=5,'index')
        if len(p)==3:
            x=rng(6402,83,0,j).normal(size=(64,16))
            train.append((x,Program(tuple(p)).execute(lib,x)))
    for j,row in enumerate(r['deep_test']['deep']):
        prog=Program(tuple(row['program']))
        require(len(prog.primitive_ids)==9,'test length')
        g=rng(6402,83,1,j)
        x,q=g.normal(size=(128,16)),g.normal(size=(256,16))
        tests.append((x,prog.execute(lib,x),q,prog.execute(lib,q)))
    require(len(train)==65 and len(tests)==24,'sizes')
    return train,tests

def add(x):
    return np.column_stack((x,np.ones(len(x))))

def fit(x,y):
    return np.linalg.lstsq(add(x),y,rcond=None)[0]

def build(train,mode):
    maps,chosen,gaps=[],[],[]
    for j,(x,y) in enumerate(train):
        a=fit(x,y)
        if maps and mode=='diverse':
            gap=min(float(np.sum((a-b)**2)/np.sum(b*b)) for b in maps)
            gaps.append(gap)
            if gap<=.20:
                continue
        maps.append(a)
        chosen.append(j)
        require(len(maps)<=8,'work cap')
        if mode=='first6' and len(maps)==6:
            break
    return maps,chosen,gaps

def candidates(maps):
    # Compose once. The last homogeneous coordinate is always one.
    mats=np.array([np.column_stack((m,np.eye(17)[:,-1])) for m in maps])
    return np.stack([(a@b@c)[:,:16] for a,b,c in itertools.product(mats,repeat=3)])

def solve(bank,x,y):
    losses=np.zeros(len(bank))
    pred=np.zeros_like(y)
    choices=[]
    t=time.perf_counter()
    for i,z in enumerate(add(x)):
        values=bank.transpose(0,2,1)@z
        if i:
            pred[i]=values[choices[-1]]
        losses+=np.sum((values-y[i])**2,axis=1)
        choices.append(int(np.argmin(losses)))
    return choices,pred,time.perf_counter()-t

def direct(x,y):
    t=time.perf_counter()
    fits=[np.zeros((17,16))]+[fit(x[:i],y[:i]) for i in range(1,len(y)+1)]
    pred=np.array([a@b for a,b in zip(add(x),fits[:-1],strict=True)])
    return fits,pred,time.perf_counter()-t

def evaluate(train,tests,mode):
    start=time.perf_counter()
    info={}
    if mode!='direct':
        maps,chosen,gaps=build(train,mode)
        bank=candidates(maps)
        info.update(indices=chosen,gaps=gaps,candidates=len(bank),library_bytes=sum(a.nbytes for a in maps),
                    cache_bytes=bank.nbytes,maps=[a.tolist() for a in maps])
    info['setup_s']=time.perf_counter()-start
    info['tasks']=[]
    for x,y,q,v in tests:
        if mode=='direct':
            fits,pred,seconds=direct(x,y)
            choices=[]
        else:
            choices,pred,seconds=solve(bank,x,y)
        start=time.perf_counter()
        def selected(n):
            if mode=='direct':
                return fits[n]
            return bank[choices[n-1]] if n else np.zeros((17,16))
        query=[nmse(add(q)@selected(n),v) for n in prefixes]
        nats=[gaussian_nll(pred[:n],y[:n]) for n in prefixes]
        info['tasks'].append(dict(query=query,nats=nats,choices=choices,search_s=seconds,
                                  scoring_s=time.perf_counter()-start))
    return info

def fingerprint(rows):
    return digest(b''.join(a.astype('<f8').tobytes() for r in rows for a in r))

def main():
    result=dict(study='M1 development affine alternative',numpy=np.__version__,world=83,
                sources=source,prefixes=prefixes,orders=[])
    for s in (0,1):
        train,tests=examples(s)
        key=fingerprint(tests)
        if s:
            require(key==result['test_hash'],'different tests')
        result['test_hash']=key
        arms={mode:evaluate(train,tests,mode) for mode in ('diverse','first6')}
        if s==0:
            result['direct']=evaluate([],tests,'direct')
        result['orders'].append(dict(train_hash=fingerprint(train),arms=arms))
    print(json.dumps(result,allow_nan=False))

if __name__=='__main__':
    main()
```
