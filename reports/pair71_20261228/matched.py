"""Tier 0 matched recurrence. Teacher functions stay in data generation and scoring."""
import itertools
import json
import sys
import numpy as np
from transfer import (setup, execute, ROOT, CACHE, require, git, v, cluster, fit,
                      STEPS, infer, probe, panel, anchor71, anchor71_extra)


def data(seed):
    require(seed in (71, 72), "development")
    cfg, w, tasks, _ = setup(seed)
    rng = np.random.default_rng([seed, 20261230])
    keys = []
    for d in (2, 3):
        pool = list(itertools.product(range(6), repeat=d))
        ids = rng.choice(len(pool), 32, replace=False).tolist()
        keys.extend(pool[i] for i in ids + ids[:16]*2)
    rng.shuffle(keys)
    x = rng.normal(size=(128, 128, 16))
    y = np.stack([execute(w.library, k, a) for k, a in zip(keys, x)])
    return cfg, w, tasks, keys, x, y


def cue(x, y):
    pred = np.empty_like(y)
    for test in np.split(np.arange(128), 4):
        a, b = np.delete(x, test, 1), np.delete(y, test, 1)
        pred[:, test] = x[:, test] @ (np.linalg.pinv(a) @ b)
    return ((pred-y)**2).sum((1,2)) / (128*y.var(1).sum(1))




def cases(seed, cfg, w, tasks, keys):
    # Recreate earlier exclusion sets, then remove the new training dictionary.
    used = set(keys) | {tuple(t.program.primitive_ids) for t in tasks}
    used.update(v.ll._novel_data(w, cfg, i)[0] for i in range(4))
    if seed == 71:
        used.update(tuple(np.unravel_index(k, (6,)*4)) for k, _, _ in anchor71.base.panel(w.library))
        orig = {tuple(t.program.primitive_ids) for t in tasks}
        orig.update(v.ll._novel_data(w, cfg, i)[0] for i in range(4))
        orig.update(tuple(np.unravel_index(k, (6,)*4)) for k, _, _ in anchor71.base.panel(w.library))
        used.update(k for k, _, _ in anchor71.panel(w.library, orig))
        used.update(k for k, *_ in probe.fresh(cfg,w,tasks)[1])
        used.update(k for k, *_ in panel(seed,cfg,w,tasks)[1])
    else:
        used.update(k for k, *_ in anchor71_extra.fresh(seed,tasks,cfg,w))
    used.update(k for k, *_ in panel(seed,cfg,w,tasks,True)[1])
    rng = np.random.default_rng([seed, 20261230, 1])
    words = sorted(set(keys), key=lambda k:(len(k),k))
    rows = []
    for d,tile in ((3,False),(4,False),(4,True)):
        pool = [k for k in itertools.product(range(6), repeat=d)
                if k not in used and (k[:2] in words and k[2:] in words)==tile]
        for i in rng.choice(len(pool),8,replace=False):
            x = rng.normal(size=(264,16))
            rows.append((pool[i], tile, x, execute(w.library,pool[i],x)))
    return words, rows


def learn(x,y,protocol):
    losses = cue(x,y)
    lower = set(losses.argsort()[:64])
    groups = cluster(x,y)
    cells = []
    for i,g in enumerate(groups):
        if g[0]!=i or len(g)==1:
            continue
        path = CACHE / f"balanced{protocol['seed']}" / f"{i}.json"
        if not path.exists():
            start = v.now()
            m = fit(x[g].reshape(-1,16),y[g].reshape(-1,16),STEPS)
            cell = dict(group=g,params=m)
            v.atomic_json(path,dict(protocol=protocol,cell=cell,start=start,
                                    end=v.now(),digest=v.fingerprint(cell)))
        r = json.loads(path.read_text())
        require(r["protocol"]==protocol and r["cell"]["group"]==g
                and r["digest"]==v.fingerprint(r["cell"]),"cache")
        cells.append(r["cell"])
    arms = {}
    for name in ("linear","repeat"):
        ids = [i for i,c in enumerate(cells)
               if name=="repeat" or set(c["group"])<=lower]
        targets = [i for i,g in enumerate(groups)
                   if (len(g)==1 if name=="repeat" else i not in lower)]
        start = v.now()
        try:
            choices,models = infer([cells[i] for i in ids],x[targets],y[targets],True)
        except ValueError as exc:
            if str(exc)!="insufficient accepted triples":
                raise
            choices,models = [],[]
        arms[name] = dict(ids=ids,targets=targets,choices=choices,models=models,
                          start=start,end=v.now())
    return dict(cue=losses.tolist(),cells=cells,arms=arms)


def main(seed):
    start = v.now()
    cfg,w,tasks,keys,x,y = data(seed)
    dest = ROOT / f"balanced{seed}.json"
    protocol = dict(seed=seed,commit=git("rev-parse","HEAD"),steps=STEPS,
                    data=v.fingerprint([x.tolist(),y.tolist()]))
    if dest.exists():
        require(json.loads(dest.read_text())["protocol"]==protocol,"stale")
        return
    require(not git("status","--porcelain"),"dirty")
    r = learn(x,y,protocol)
    frozen = v.now()
    require(sorted(r["arms"]["linear"]["targets"])==
            [i for i,k in enumerate(keys) if len(k)==3],"given reduction")
    words,tests = cases(seed,cfg,w,tasks,keys)
    libs = {n:(probe.library(a["models"]),probe.candidates(6))
            for n,a in r["arms"].items() if a["models"]}
    libs["whole"] = ([lambda x,p=p:execute(w.library,p,x) for p in words],
                     probe.control(words,1554))
    rows = [dict(key=k,tile=t,scores={n:probe.score(lib,routes,a,b)
            for n,(lib,routes) in libs.items()}) for k,t,a,b in tests]
    require(protocol["commit"]==git("rev-parse","HEAD"),"drift")
    v.atomic_json(dest,dict(start=start,protocol=protocol,frozen=frozen,rows=rows,
                            finish=v.now(),**r))


if __name__=="__main__":
    with v.writer_lock(CACHE/"balanced.lock"):
        main(int(sys.argv[1]))
