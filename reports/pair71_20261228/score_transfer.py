"""Rebuild prefix decisions, re-execute both libraries and check online scores."""
import itertools
import math
import sys
import json
import numpy as np
from transfer import ROOT, setup, panel, require, v, probe, git
from verify import forward, error


def check(seed, gap):
    record = json.loads((ROOT / (f"gap{seed}.json" if gap else f"fresh{seed}.json")).read_text())
    cfg, world, tasks, (x, y, u, target) = setup(seed)
    protocol = record["protocol"]
    require(protocol["seed"] == seed and v.fingerprint([x.tolist(), y.tolist()]) == protocol["data"], "data")
    require(not git("diff", protocol["commit"], "--",
                    str(ROOT/"pairs.py"), str(probe.ROOT/"probe.py")), "implementation")
    if gap:
        require(not git("diff", protocol["commit"], "--", str(ROOT/"transfer.py")), "gap code")
    if gap and seed == 71:
        prior = json.loads((ROOT/"fresh71.json").read_text())
        require(prior["cells"] == record["cells"] and prior["choices"] == record["choices"], "pair drift")
    pairs, triples = [[tuple(t.program.primitive_ids) for t in tasks if len(t.program.primitive_ids) == d]
                      for d in (2, 3)]
    cells = record["cells"]
    truth = sorted({tuple(j for j, b in enumerate(pairs) if b == k) for k in pairs if pairs.count(k) > 1})
    observed = [tuple(m["group"]) for m in cells]
    print("repeats", len(observed), "true", len(truth), "exact", observed == truth)
    states = [forward(m, u.reshape(-1, 16)).reshape(u.shape) for m in cells]
    accepted = []
    limit = .35
    if gap:
        vals = sorted(r["loss"] for r in record["choices"])
        lo, limit = max(zip(vals, vals[1:]), key=lambda p: p[1]-p[0])
        print("gap", lo, limit)
    correct = 0
    for i, r in enumerate(record["choices"]):
        losses = [error(z[i] @ np.linalg.lstsq(z[i], target[i], rcond=None)[0], target[i]) for z in states]
        np.testing.assert_allclose(min(losses), r["loss"], atol=1e-11)
        require(int(np.argmin(losses)) == r["pair"], "choice")
        if r["loss"] < limit:
            accepted.append(i)
            correct += int(pairs[observed[r["pair"]][0]] == triples[i][:2])
    models = record["models"]
    require(len(record["choices"]) == 64 and len(models) == 6 and
            sorted(i for m in models for i in m["group"]) == accepted, "partition")
    print("accepted", len(accepted), "correct", correct, "available",
          sum(k[:2] in {pairs[g[0]] for g in truth} for k in triples))
    print("final labels", [[triples[i][-1] for i in m["group"]] for m in models])
    words, cases = panel(seed, cfg, world, tasks, gap)
    require(len(set(k for k, *_ in cases)) == 24, "panel")
    old = [ROOT.parent / "compose71_20261227/rows.json"] if seed == 71 else [
        ROOT.parent / f"anchor71_20261223/extra{seed}.json"]
    exclude = {tuple(t.program.primitive_ids) for t in tasks}
    if gap and seed == 71:
        old.append(ROOT/"fresh71.json")
    for path in old:
        exclude.update(tuple(r["key"]) for r in json.loads(path.read_text())["rows"])
    for arm in ("learned", "whole"):
        routes = ([p for d in range(1, 5) for p in itertools.product(range(6), repeat=d)]
                  if arm == "learned" else probe.control(words, 1554))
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

        for (k, tile, a, b), row in zip(cases, record["rows"], strict=True):
            require(k not in exclude and list(k) == row["key"] and tile == row["tile"], "key")
            if arm == "whole":
                require(tile == any(sum((words[i] for i in p), ()) == k for p in routes), "tile")
            r = row[arm]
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
            rows = [r[arm] for r in record["rows"][i:i+8]]
            e = np.array([r["errors"] for r in rows])
            require(np.isfinite(e).all(), "finite")
            print(arm, i, "under .05", (e < .05).sum(0), "under .20", (e < .2).sum(0),
                  "median", np.median(e[:, -1]), "nats", sum(r["nats"] for r in rows))


if __name__ == "__main__":
    a = np.random.default_rng(28).normal(size=(264, 16))
    lib = [lambda z: z+1, lambda z: z*2]
    b = 2*(a+1)
    require(probe.score(lib, probe.candidates(2), a, b)["errors"] == [0.]*8, "positive")
    require(min(probe.score(lib, probe.candidates(2), a, np.roll(b, 1, 0))["errors"]) > .2, "negative")
    if sys.argv[1] != "--smoke":
        check(int(sys.argv[1]), sys.argv[2:] == ["--gap"])
