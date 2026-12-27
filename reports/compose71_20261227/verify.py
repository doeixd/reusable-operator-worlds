"""Re-execute saved models, independently rank every support prefix and recount."""
import json
import math
import sys
import numpy as np
from probe import (DEST, SOURCE, v, torch, require, neighbors, score, control,
                   candidates, fresh, git)


def smoke():
    a = np.random.default_rng(27).normal(size=(264, 16))
    lib = [lambda x: x+1, lambda x: x*2]
    b = lib[1](lib[0](a))
    good = score(lib, candidates(2), a, b)
    require(good["errors"] == [0.]*8 and good["routes"][0] == (0, 1), "signal")
    bad = score(lib, candidates(2), a, np.roll(b, 1, axis=0))
    require(min(bad["errors"]) > .2, "null")
    y = np.stack([a, a*2, a[::-1], a[::-1]*2])
    require(neighbors(y)["cov"] == [2, 3, 0, 1], "covariance")
    print("smoke OK")


def verify():
    data = json.loads(DEST.read_text())
    require(data["source"] == v.digest(SOURCE), "source")
    require(not git("diff", data["commit"], "--", str(DEST.parent/"probe.py")), "drift")
    torch.set_num_threads(1)
    v.gr.use_reroute_form(2)
    cfg, world, tasks, _, _ = v.o2.build_stream("SHUFFLED", 71, 0)
    triples = [t for t in tasks if len(t.program.primitive_ids) == 3]
    old = json.loads((DEST.parent.parent/"composite71_20261225/census.json").read_text())["data"]
    keys = [list(t.program.primitive_ids) for t in triples]
    require(keys == [r["key"] for r in old["prefixes"]], "order")
    labels = np.array(keys)[:, -1]
    print("chance", np.sum(np.bincount(labels)*(np.bincount(labels)-1))/(64*63))
    for arm, func in (("cov", lambda a: np.cov(a.T)), ("mean", lambda a: a.mean(0))):
        m = np.stack([func(t.train_y) for t in triples])
        idx = [min(set(range(64))-{i}, key=lambda j: np.sum((a-m[j])**2))
               for i, a in enumerate(m)]
        require(idx == data["peers"][arm], "peer")
        print(arm, sum(labels == labels[idx]))
    models = data["models"]
    require(sorted(i for m in models for i in m["group"]) == list(range(64)), "partition")
    def run(x, p, arm):
        for i in p:
            if arm == "whole":
                for k in words[i]:
                    x = world.library[k](x)
            else:
                a, b, q = map(np.asarray, models[i]["params"])
                x = (q.T @ np.tanh(a @ x.T+b[:, None])).T
        return x
    def error(a, b):
        return np.mean((a-b)**2)/b.var(0).mean()
    probe = np.random.default_rng([71, 27]).normal(size=(1024, 16))
    mat = [[error(run(probe, [i], "learned"), op(probe)) for op in world.library]
           for i in range(7)]
    np.testing.assert_allclose(mat, data["matrix"])
    print("operator minima", np.min(mat, axis=0))
    words, cases = fresh(cfg, world, tasks)
    require(len(data["rows"]) == len(set(k for k, *_ in cases)) == 24, "inventory")
    require(not set(k for k, *_ in cases).intersection(tuple(r["key"]) for r in old["checks"]), "repeat")
    for arm, routes in (("learned", candidates(7)), ("whole", control(words, 2800))):
        require(len(set(routes)) == 2800, "budget")
        for (k, tile, x, y), r in zip(cases, data["rows"]):
            require(list(k) == r["key"] and tile == r["tile"] and k not in words, "panel")
            if arm == "whole":
                require(tile == any(sum((words[i] for i in p), ()) == k for p in routes), "tiling")
            pred = np.stack([run(x[:8], p, arm) for p in routes])
            online = np.zeros_like(y[:8])
            for n in range(1, 9):
                i = np.square(pred[:, :n]-y[:n]).sum((1, 2)).argmin()
                p = routes[i]
                require(list(p) == r[arm]["routes"][n-1], "ranking")
                if n < 8:
                    online[n] = pred[i, n]
                err = error(run(x[8:], p, arm), y[8:])
                np.testing.assert_allclose(err, r[arm]["errors"][n-1], atol=1e-12)
            nats = 50*np.square(online-y[:8]).sum()+128*math.log(.1*math.sqrt(2*math.pi))
            np.testing.assert_allclose(nats, r[arm]["nats"])
        for i in range(0, 24, 8):
            rows = [r[arm] for r in data["rows"][i:i+8]]
            e = np.array([r["errors"] for r in rows])
            require(np.isfinite(e).all(), "finite")
            print(arm, i, (e < .2).sum(0), np.median(e[:, -1]), sum(r["nats"] for r in rows))


if __name__ == "__main__":
    smoke()
    if "--smoke" not in sys.argv:
        verify()
