"""Post-hoc evaluator only. No fitting or feedback to the learner."""
import json

import numpy as np
from matched import ROOT, data, cases, require, probe, execute
from verify import error


def passing(lib, routes, x, y, reverse):
    # Partial SSE lower-bounds full SSE. Never normalize on the partial block.
    energy = np.square(y-y.mean(0)).sum()
    require(energy>0,"constant")
    ids = np.arange(len(x))
    if reverse:
        ids = ids[::-1]
    cache = {():x[ids[:16]]}
    winners = []
    for r in routes:
        cache[r] = lib[r[-1]](cache[r[:-1]])
        bound = np.square(cache[r]-y[ids[:16]]).sum()/energy
        require(np.isfinite(bound),"finite")
        if bound <= .05+1e-10:
            loss = error(execute(lib,r,x),y)
            require(np.isfinite(loss) and loss>=bound-1e-10,"bound")
            if loss<.05:
                winners.append(r)
    return winners


def audit(seed):
    cfg,w,tasks,keys,_,_ = data(seed)
    tests = cases(seed,cfg,w,tasks,keys)[1]
    r = json.loads((ROOT/f"balanced{seed}.json").read_text())
    routes = probe.candidates(6)
    require(len(set(routes))==1554,"routes")
    for name,arm in r["arms"].items():
        models = arm["models"]
        lib = probe.library(models)
        labels = []
        single = set()
        for i,m in enumerate(models):
            group = [keys[arm["targets"][j]] for j in m["group"]]
            require(len(set(k[-1] for k in group))==1,"mixed")
            labels.append(group[0][-1])
            if len(group)==1:
                single.add(i)
        oracle = [w.library[label] if i in single else f for i,(label,f) in
                  enumerate(zip(labels,lib))]
        # Transposed execution check, different query rows for rejection.
        def transpose(m):
            a,b,q = map(np.asarray,m["params"])
            return lambda x:(q.T @ np.tanh(a @ x.T+b[:,None])).T
        other = [transpose(m) for m in models]
        results = []
        for (key,_,x,y),row in zip(tests,r["rows"],strict=True):
            require(row["key"]==list(key),"key")
            x,y = x[8:],y[8:]
            score = row["scores"][name]
            route = tuple(score["routes"][0])
            wins = passing(lib,routes,x,y,False)
            require(wins==passing(other,routes,x,y,True),"second execution")
            require((route in wins)==(score["errors"][0]<.05),"selected")
            replacement = error(execute(oracle,route,x),y)
            z = x
            for j in route:
                z = w.library[labels[j]](z) if j in single else other[j](z)
            np.testing.assert_allclose(replacement,error(z,y),atol=1e-11,rtol=0)
            results.append((int(set(key)<=set(labels)),int(bool(wins)),
                            int(route in wins),int(replacement<.05)))
        print(seed,name,labels,sorted(single),"represented,any,one,swap")
        for ok in (0,1):
            rows = [a for a in results if a[0]==ok]
            print(len(rows),np.sum(rows,axis=0))
        a = tests[0][2][8:]
        require(routes[-1] in passing(lib,routes,a,execute(lib,routes[-1],a),False),"positive")
        require(not passing(lib,routes,a,np.roll(execute(lib,routes[-1],a),1,0),False),"shift")


if __name__=="__main__":
    for seed in (71,72):
        audit(seed)
