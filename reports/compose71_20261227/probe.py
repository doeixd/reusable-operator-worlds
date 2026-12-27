"""Exploratory offline functional test. Run from repository root with BLAS threads=1."""
import itertools as it
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from row.experiments.anchor71 import fit, base, panel, require, v
from row.experiments.composite71 import execute
from row.metrics import nmse, gaussian_nll

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "suffix71_20261226/rows.json"
DEST = ROOT / "rows.json"
now = lambda: datetime.now(timezone.utc).isoformat()
git = lambda *args: subprocess.check_output(["git", *args], text=True).strip()


def neighbors(y):
    mu = y.mean(1)
    z = y - mu[:, None]
    cov = z.transpose(0, 2, 1) @ z / (y.shape[1]-1)
    out = {}
    for name, a in (("mean", mu), ("cov", cov.reshape(len(y), -1))):
        d = np.linalg.norm(a[:, None]-a, axis=-1)
        require(np.isfinite(d).all(), "distance")
        np.fill_diagonal(d, np.inf)
        out[name] = d.argmin(1).tolist()
    return out


def build(x, y, u, target, links):
    ids = np.arange(len(u))
    for arm in ("features0", "linear0"):
        for i, row in enumerate(links[arm]):
            ids[ids == ids[i]] = ids[row["peer"]]
    groups = [np.flatnonzero(ids == i).tolist() for i in np.unique(ids)]
    require(len(groups) == 7, "graph drift")
    maps = np.stack([np.linalg.lstsq(a, b, rcond=None)[0] for a, b in zip(x, y)])
    z = u @ maps[[r["pair"] for r in links["linear0"]]]
    models = []
    for g in groups:
        a, b = (t[g].reshape(-1, 16) for t in (z, target))
        params, loss, calls = fit(a, b)
        models.append(dict(group=g, loss=loss, calls=calls,
                           params=[p.numpy().tolist() for p in params]))
        print(now(), len(g), calls, flush=True)
    return models


def library(models):
    def make(a, b, q):
        return lambda x: np.tanh(x @ a.T + b) @ q
    return [make(*map(np.array, m["params"])) for m in models]


def fresh(cfg, world, tasks):
    # Evaluation only. No identities or lengths returned to the searcher.
    used = {tuple(t.program.primitive_ids) for t in tasks}
    words = sorted((p for p in used if len(p) > 1), key=lambda p: (len(p), p))
    used.update(v.ll._novel_data(world, cfg, i)[0] for i in range(4))
    used.update(tuple(np.unravel_index(k, (6,)*4)) for k, _, _ in base.panel(world.library))
    used.update(k for k, _, _ in panel(world.library, used.copy()))
    rng = np.random.default_rng([71, 20261227])
    rows = []
    for depth, tile in ((3, False), (4, False), (4, True)):
        pool = [p for p in it.product(range(6), repeat=depth) if p not in used
                and (p[:2] in words and p[2:] in words) == tile]
        for i in rng.choice(len(pool), 8, replace=False):
            x = rng.normal(size=(264, 16))
            rows.append((pool[i], tile, x, execute(world.library, pool[i], x)))
    return words, rows


def candidates(n):
    return [p for d in range(1, 5) for p in it.product(range(n), repeat=d)]


def control(words, budget):
    # Include every pair+pair. Then fill by increasing total length.
    two = sorted(it.product(range(len(words)), repeat=2),
                 key=lambda ij: sum(len(words[i]) for i in ij))
    return ([(i,) for i in range(len(words))]+two)[:budget]


def search(lib, routes, x, y):
    cache = {(): x}
    for p in routes:
        cache[p] = lib[p[-1]](cache[p[:-1]])
    costs = np.square(np.stack([cache[p] for p in routes])-y).sum(2).cumsum(1)
    require(np.isfinite(costs).all(), "costs")
    return [routes[i] for i in costs.argmin(0)]


def score(lib, routes, x, y):
    choices = search(lib, routes, x[:8], y[:8])
    pred = [execute(lib, p, x) for p in choices]
    online = np.vstack([np.zeros(16)]+[pred[i-1][i] for i in range(1, 8)])
    return dict(routes=choices, nats=gaussian_nll(online, y[:8]),
                errors=[nmse(a[8:], y[8:]) for a in pred])


def main():
    torch.set_num_threads(1)
    start, commit = now(), git("rev-parse", "HEAD")
    require(not git("status", "--porcelain") and not DEST.exists(), "dirty or existing")
    v.gr.use_reroute_form(2)
    cfg, world, tasks, plan, _ = v.o2.build_stream("SHUFFLED", 71, 0)
    x, y, u, target = [np.stack([getattr(t, a) for t in tasks if plan[t.task_id] == d])
                       for d in (2, 3) for a in ("train_x", "train_y")]
    links = json.loads(SOURCE.read_text())["data"]
    peers = neighbors(target)
    require(neighbors(np.roll(target, 1, axis=1)) == peers, "order")
    models = build(x, y, u, target, links)
    lib = library(models)
    fitted = now()
    words, cases = fresh(cfg, world, tasks)
    oracle = [lambda x, p=p: execute(world.library, p, x) for p in words]
    routes = candidates(len(lib))
    baseline = control(words, len(routes))
    require(len(routes) == len(baseline) == 2800, "budget")
    rows = []
    for key, tile, a, b in cases:
        rows.append(dict(key=key, tile=tile, learned=score(lib, routes, a, b),
                         whole=score(oracle, baseline, a, b)))
    probe = np.random.default_rng([71, 27]).normal(size=(1024, 16))
    matrix = [[nmse(f(probe), g(probe)) for g in world.library] for f in lib]
    record = dict(start=start, fitted=fitted, finish=now(), commit=commit,
                  source=v.digest(SOURCE), peers=peers, models=models, rows=rows, matrix=matrix)
    json.dumps(record, allow_nan=False)
    require(git("rev-parse", "HEAD") == commit, "commit")
    v.atomic_json(DEST, record)


if __name__ == "__main__":
    main()
