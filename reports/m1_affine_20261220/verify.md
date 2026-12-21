# Independent M1 check

Use the original stream builder directly, with a memory check before import.
Refit using a pseudoinverse, enumerate by executing the three maps separately
and recompute prefix losses and prequential scores. Run with the original
JSON result as the second argument. No model checkpoint or optimizer.

```python
import sys,json,hashlib,math,itertools
from pathlib import Path
import numpy as np
import psutil

def check(ok):
    if not ok:
        raise ValueError('verification failure')

check(psutil.virtual_memory().available>3*2**30)
from row.experiments.motif_stream import build_stream
def close(a,b):
    np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-9)
def sha(b):
    return hashlib.sha256(b).hexdigest()
def fingerprint(rows):
    return sha(b''.join(a.astype('<f8').tobytes() for r in rows for a in r))
def mapfit(x,y):
    return np.linalg.pinv(np.c_[x,np.ones(len(x))])@y
def execute(x,m):
    return x@m[:-1]+m[-1]

raw=Path(sys.argv[2]).read_bytes()
result=json.loads(raw)
p=[0,1,2,8,64,128]
check(result['prefixes']==p and result['world']==83 and len(result['orders'])==2)
output={'verified':sha(raw),'checks':[]}
def verify(mode,arm,train,tests):
    maps=[]
    if mode!='direct':
        selected=[]
        gaps=[]
        for i,(x,y) in enumerate(train):
            m=mapfit(x,y)
            if maps and mode=='diverse':
                gap=min((np.linalg.norm(old-m)/np.linalg.norm(old))**2 for old in maps)
                gaps.append(gap)
                if gap<=.2:
                    continue
            selected.append(i)
            maps.append(m)
            if mode=='first6' and i==5:
                break
        check(arm['indices']==selected and len(maps)**3==arm['candidates'])
        close(arm['maps'],maps)
        close(arm['gaps'],gaps)
        check(arm['library_bytes']==len(maps)*17*16*8 and arm['cache_bytes']==len(maps)**3*17*16*8)
    errors=[]
    costs=[]
    stable=0
    for row,t in zip(arm['tasks'],tests,strict=True):
        x,y,q,v=t.train_x,t.train_y,t.eval_x,t.eval_y
        if mode=='direct':
            fits=[np.zeros((17,16))]+[mapfit(x[:n],y[:n]) for n in range(1,129)]
            online=np.vstack([execute(x[j],fits[j]) for j in range(128)])
            query=[execute(q,fits[j]) for j in p]
        else:
            def options(z):
                for a in maps:
                    za=execute(z,a)
                    for b in maps:
                        zb=execute(za,b)
                        for c in maps:
                            yield execute(zb,c)
            pred=np.array(list(options(x)))
            totals=np.cumsum(np.mean(np.square(pred-y),axis=2),axis=1)
            win=np.argmin(totals,axis=0)
            check(win.tolist()==row['choices'])
            stable+=int(len(set(win))==1)
            online=np.zeros_like(y)
            online[1:]=pred[win[:-1],np.arange(1,128)]
            actions=list(itertools.product(maps,repeat=3))
            query=[np.zeros_like(v)]
            for n in p[1:]:
                z=q
                for m in actions[win[n-1]]:
                    z=execute(z,m)
                query.append(z)
        scores=[float(np.mean((v-z)**2)/v.var(axis=0).mean()) for z in query]
        nll=[float(.5*np.sum((online[:n]-y[:n])**2)/.01 + n*8*math.log(2*math.pi*.01)) for n in p]
        close(scores,row['query'])
        close(nll,row['nats'])
        errors.append(scores)
        costs.append(nll)
    check(len(errors)==24)
    return dict(arm=mode,stable=stable if maps else None,solved=(np.array(errors)<.2).sum(0).tolist(),
                medians=np.median(errors,axis=0).tolist(),worst=np.max(errors,axis=0).tolist(),
                gaussian_nats=np.sum(costs,axis=0).tolist(),
                mass_nats=(np.sum(costs,axis=0)+24*16*np.log(256)*np.array(p)).tolist())
for s in (0,1):
    _,_,tasks,plan,_,tests,_=build_stream(83,s)
    train=[(t.train_x[:64],t.train_y[:64]) for t in tasks if plan[t.task_id]==3]
    target=[(t.train_x,t.train_y,t.eval_x,t.eval_y) for t in tests]
    check(len(train)==65 and len(tests)==24 and len(tasks)==316)
    check(fingerprint(train)==result['orders'][s]['train_hash'])
    check(fingerprint(target)==result['test_hash'])
    check(len({t.task_id for t in tasks+tests})==340)
    check(len({t.program.primitive_ids for t in tests})==23)
    check(all(len(t.program.primitive_ids)<=5 for t in tasks))
    for name in ('diverse','first6'):
        output['checks'].append(dict(order=s,**verify(name,result['orders'][s]['arms'][name],train,tests)))
    if s==0:
        output['checks'].append(verify('direct',result['direct'],[],tests))
print(json.dumps(output,indent=2,allow_nan=False))
```
