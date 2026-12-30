"""Independent training decisions and numerical execution checks."""
import itertools
import json
import math
import sys
import numpy as np
from matched import data, cases, cue, ROOT, require, git, v, probe
from verify import forward, error


def check(seed, smoke):
    cfg, world, tasks, keys, x, y = data(seed)
    words, tests = cases(seed,cfg,world,tasks,keys)
    exclude = set(keys) | {tuple(t.program.primitive_ids) for t in tasks}
    for path in [ROOT/f"gap{seed}.json"] + ([ROOT/"fresh71.json",
        ROOT.parent/"compose71_20261227/rows.json"] if seed==71 else
        [ROOT.parent/"anchor71_20261223/extra72.json"]):
        exclude.update(tuple(r["key"]) for r in json.loads(path.read_text())["rows"])
    require(len(set(k for k,*_ in tests)-exclude)==24,"overlap")
    require(len({a.tobytes() for a in x})==128 and len(words)==64,"inputs")
    for d in (2,3):
        require(sorted(keys.count(k) for k in words if len(k)==d)==[1]*16+[3]*16,"balance")
    pred = np.empty_like(y)
    for i in range(128):
        for start in range(0,128,32):
            keep = (np.arange(128)//32 != start//32)
            pred[i,~keep] = x[i,~keep] @ np.linalg.lstsq(x[i,keep],y[i,keep],rcond=None)[0]
    losses = [error(a,b) for a,b in zip(pred,y)]
    np.testing.assert_allclose(losses,cue(x,y),atol=1e-11,rtol=0)
    require(set(np.argsort(losses)[:64])=={i for i,k in enumerate(keys) if len(k)==2},"split")
    if smoke:
        a = tests[0][2]
        lib = [lambda z:z+1,lambda z:z*2]
        b = 2*(a+1)
        require(probe.score(lib,probe.candidates(2),a,b)["errors"]==[0.]*8,"positive")
        require(min(probe.score(lib,probe.candidates(2),a,np.roll(b,1,0))["errors"])>.2,"shift")
        return
    record = json.loads((ROOT/f"balanced{seed}.json").read_text())
    p = record["protocol"]
    require(p["seed"]==seed and p["steps"]==400 and p["data"]==
            v.fingerprint([x.tolist(),y.tolist()]),"data")
    require(not git("diff",p["commit"],"--","src",str(ROOT/"*.py"),
                    str(probe.ROOT/"probe.py")),"code")
    np.testing.assert_allclose(losses,record["cue"],atol=1e-11,rtol=0)
    truth = sorted({tuple(j for j,b in enumerate(keys) if b==k)
                    for k in keys if keys.count(k)>1})
    cells = record["cells"]
    require([tuple(c["group"]) for c in cells]==truth,"groups")
    active = ["whole"]
    for name in ("linear","repeat"):
        arm = record["arms"][name]
        ids = [i for i,g in enumerate(truth) if name=="repeat" or len(keys[g[0]])==2]
        t = [i for i,k in enumerate(keys) if (len(k)==3 if name=="linear" else keys.count(k)==1)]
        require(arm["ids"]==ids and arm["targets"]==t,"arm")
        z = [forward(cells[i],x[t].reshape(-1,16)).reshape(x[t].shape) for i in ids]
        choices = []
        for j,i in enumerate(t):
            vals = [error(a[j] @ np.linalg.lstsq(a[j],y[i],rcond=None)[0],y[i]) for a in z]
            choices.append((int(np.argmin(vals)),min(vals)))
        vals = sorted(a for _,a in choices)
        lo,hi = max(zip(vals,vals[1:]),key=lambda q:q[1]-q[0])
        take = [j for j,(_,a) in enumerate(choices) if a<hi]
        correct = [keys[t[j]][-1] for j in take
                   if keys[truth[ids[choices[j][0]]][0]]==keys[t[j]][:-1]]
        print(name,lo,hi,len(take),len(correct),sorted(set(correct)))
        if len(take)<6:
            require(not arm["models"] and not arm["choices"],"abstain")
            continue
        active.append(name)
        for (i,a),r in zip(choices,arm["choices"],strict=True):
            require(i==r["pair"] and abs(a-r["loss"])<1e-11,"rank")
        require(len(arm["models"])==6 and sorted(j for m in arm["models"]
                for j in m["group"])==take,"accepted")
        print([[keys[t[j]][-1] for j in m["group"]] for m in arm["models"]])
    for arm in active:
        models = record["arms"][arm]["models"] if arm!="whole" else None
        routes = ([p for d in range(1, 5) for p in itertools.product(range(6), repeat=d)]
                  if arm != "whole" else probe.control(words, 1554))
        require(len(set(routes)) == 1554, "budget")

        def apply(a, p):
            for i in p:
                if arm == "whole":
                    for j in words[i]:
                        a = world.library[j](a)
                else:
                    b, c, q = map(np.array, models[i]["params"])
                    a = (q.T @ np.tanh(b @ a.T + c[:, None])).T
            return a

        for (k, tile, a, b), row in zip(tests, record["rows"], strict=True):
            require(k not in exclude and list(k) == row["key"] and tile == row["tile"], "key")
            if arm == "whole":
                require(tile == any(sum((words[i] for i in p), ()) == k for p in routes), "tile")
            require(set(row["scores"])==set(active),"arms")
            r = row["scores"][arm]
            pred = np.stack([apply(a[:8], p) for p in routes])
            online = np.zeros_like(b[:8])
            for n in range(1, 9):
                j = int(np.square(pred[:, :n]-b[:n]).sum((1, 2)).argmin())
                require(list(routes[j]) == r["routes"][n-1], "search")
                if n < 8:
                    online[n] = pred[j, n]
                val = error(apply(a[8:], routes[j]), b[8:])
                np.testing.assert_allclose(val, r["errors"][n-1], atol=1e-11, rtol=0)
            nats = 50*np.square(online-b[:8]).sum()+128*math.log(.1*math.sqrt(2*math.pi))
            np.testing.assert_allclose(nats, r["nats"], atol=1e-8, rtol=0)
        for i in range(0, 24, 8):
            rows = [r["scores"][arm] for r in record["rows"][i:i+8]]
            e = np.array([r["errors"] for r in rows])
            require(np.isfinite(e).all(), "finite")
            print(arm, i, "under .05", (e < .05).sum(0), "under .20", (e < .2).sum(0),
                  "median", np.median(e[:, -1]), "nats", sum(r["nats"] for r in rows))


if __name__=="__main__":
    for seed in ([int(sys.argv[1])] if "--smoke" not in sys.argv else [71,72]):
        check(seed,"--smoke" in sys.argv)
