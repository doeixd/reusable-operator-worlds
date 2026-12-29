"""Tier 0 length ablation. Use only examples in original mixed task order."""
import json
import sys
import numpy as np
from transfer import (ROOT, CACHE, setup, v, require, git, cluster, fit, STEPS,
                      infer, panel, probe)
from verify import forward, error
from score_transfer import check


def split(x, y):
    groups = cluster(x, y)
    return ([g for i, g in enumerate(groups) if g[0] == i and len(g) > 1],
            [i for i, g in enumerate(groups) if len(g) == 1])


def learn(x, y, protocol, cache):
    groups, single = split(x, y)
    require(groups and len(single) >= 6, "no recurrence contrast")
    cells = []
    for g in groups:
        path = cache / f"{g[0]}.json"
        if not path.exists():
            start = v.now()
            p = fit(x[g].reshape(-1, 16), y[g].reshape(-1, 16), STEPS)
            cell = dict(group=g, params=p)
            v.atomic_json(path, dict(start=start, finish=v.now(), protocol=protocol,
                                     cell=cell, digest=v.fingerprint(cell)))
        saved = json.loads(path.read_text())
        cell = saved["cell"]
        require(saved["protocol"] == protocol and cell["group"] == g and
                saved["digest"] == v.fingerprint(cell), "stale fit")
        cells.append(cell)
    ready = v.now()
    choices, models = infer(cells, x[single], y[single], True)
    return dict(cells=cells, single=single, choices=choices, models=models,
                ready=ready, frozen=v.now())


def main(seed, score):
    require(seed in (71, 72), "development only")
    start = v.now()
    cfg, w, tasks, _ = setup(seed)
    mixed = [t for t in tasks if len(t.program.primitive_ids) > 1]
    x, y = [np.stack([getattr(t, k) for t in mixed]) for k in ("train_x", "train_y")]
    require(x.shape == y.shape == (128, 128, 16), "inventory")
    src = ROOT / f"gap{seed}.json"
    dst = ROOT / f"mixed{seed}.json"
    protocol = dict(seed=seed, data=v.fingerprint([x.tolist(), y.tolist()]),
                    baseline=v.digest(src), steps=STEPS, commit=git("rev-parse", "HEAD"))
    if score:
        r = json.loads(dst.read_text())
        protocol["commit"] = r["protocol"]["commit"]
        require(r["protocol"] == protocol and not git("diff", protocol["commit"], "--",
                str(ROOT/"mixed.py")), "source")
        verify(seed, mixed, x, y, r, json.loads(src.read_text()))
        return
    if dst.exists():
        require(json.loads(dst.read_text())["protocol"] == protocol, "stale")
        return
    require(not git("status", "--porcelain"), "dirty")
    r = learn(x, y, protocol, CACHE / f"mixed{seed}")
    lib = probe.library(r["models"])
    routes = probe.candidates(6)
    require(len(set(routes)) == 1554, "cap")
    _, cases = panel(seed, cfg, w, tasks, True)
    rows = [dict(key=k, tile=t, learned=probe.score(lib, routes, a, b)) for k,t,a,b in cases]
    require(git("rev-parse", "HEAD") == protocol["commit"], "drift")
    v.atomic_json(dst, dict(start=start, protocol=protocol, rows=rows, finish=v.now(), **r))


def verify(seed, mixed, x, y, r, old):
    # Evaluation only. Check the reduction to the previous paired experiment.
    keys = [tuple(t.program.primitive_ids) for t in mixed]
    pairs = [i for i,k in enumerate(keys) if len(k) == 2]
    triples = [i for i,k in enumerate(keys) if len(k) == 3]
    single = r["single"]
    cells = r["cells"]
    require(single == [i for i,k in enumerate(keys) if keys.count(k)==1], "singletons")
    for m, base in zip(cells, old["cells"], strict=True):
        require(m["group"] == [pairs[i] for i in base["group"]] and
                m["params"] == base["params"], "pair changes")
    z = [forward(m, x[single].reshape(-1,16)).reshape(x[single].shape) for m in cells]
    losses = []
    for j, (i, c) in enumerate(zip(single, r["choices"], strict=True)):
        vals = [error(a[j] @ np.linalg.lstsq(a[j], y[i], rcond=None)[0], y[i]) for a in z]
        require(int(np.argmin(vals)) == c["pair"], "rank")
        np.testing.assert_allclose(min(vals), c["loss"], atol=1e-11, rtol=0)
        losses.append(min(vals))
    vals = sorted(losses)
    lo, hi = max(zip(vals, vals[1:]), key=lambda p:p[1]-p[0])
    accepted = sorted(j for m in r["models"] for j in m["group"])
    require(accepted == [j for j,a in enumerate(losses) if a < (lo+hi)/2], "gap")
    print("groups, singles, accepted, gap", len(cells),len(single),len(accepted),lo,hi)
    for m, base in zip(r["models"], old["models"], strict=True):
        require([single[i] for i in m["group"]] == [triples[i] for i in base["group"]]
                and m["params"] == base["params"], "suffix changes")
    require(r["rows"] == [{k:v for k,v in row.items() if k != "whole"}
                          for row in old["rows"]], "execution changes")
    check(seed, True)


if __name__ == "__main__":
    if sys.argv[1] == "--smoke":
        x = np.random.default_rng(29).normal(size=(4,128,16))
        y = x.copy()
        y[2] *= -1
        y[3] = np.roll(x[3],1,1)
        require(split(x,y) == ([[0,1]],[2,3]), "split")
        require(split(x,-x) == ([[0,1,2,3]],[]), "constant")
        _,_,_,(a,b,_,_) = setup(71)
        print(v.now())
        fit(a[0],b[0],16)
        print(v.now())
        fit(a[0],b[0],16)
        print(v.now())
    else:
        with v.writer_lock(CACHE / "mixed.lock"):
            main(int(sys.argv[1]), "--score" in sys.argv)
