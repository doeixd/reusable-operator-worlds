"""Exploratory G1V development audit. Exact functions are oracles only."""
import itertools
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from row.experiments.anchor71 import OUT, base, panel, require, v
from row.metrics import nmse


def execute(lib, route, x):
    for j in route:
        x = lib[j](x)
    return x


def passing(lib, routes, x, y):
    # Partial SSE over full centered energy is a lower bound.
    energy = np.square(y-y.mean(0)).sum()
    require(energy > 0 and np.isfinite(energy), "target")
    first = np.stack([execute(lib, a, x[:32]) for a in routes])
    lower = np.square(first-y[:32]).sum((1, 2))/energy
    require(np.isfinite(lower).all(), "nonfinite")
    hits = []
    for i in np.flatnonzero(lower <= .200001):
        err = nmse(execute(lib, routes[i], x), y)
        require(np.isfinite(err), "execution")
        if err < .20:
            hits.append(routes[i])
    return hits, int((lower <= .200001).sum())


def rank(z, y):
    # Only candidate states and training outputs.
    scores = [nmse(a @ np.linalg.lstsq(a, y, rcond=None)[0], y) for a in z]
    require(np.isfinite(scores).all(), "scores")
    q = np.linalg.qr(z)[0]
    delta = y-q @ (q.transpose(0, 2, 1) @ y)
    check = (delta**2).sum((1, 2))/((y-y.mean(0))**2).sum()
    np.testing.assert_allclose(check, scores, atol=1e-10, rtol=0)
    return int(np.argmin(scores)), min(scores)


def audit(tasks, lib):
    pairs = [t for t in tasks if len(t.program.primitive_ids) == 2]
    triples = [t for t in tasks if len(t.program.primitive_ids) == 3]
    require(len(pairs) == len(triples) == 64, "composites")
    keys = [tuple(t.program.primitive_ids) for t in pairs]
    maps = np.stack([np.linalg.lstsq(t.train_x, t.train_y, rcond=None)[0] for t in pairs])
    rng = np.random.default_rng(20261225)
    rows = []
    for t in triples:
        key = tuple(t.program.primitive_ids)
        x, y = t.train_x, t.train_y
        exact = np.stack([execute(lib, k, x) for k in keys])
        noise = rng.normal(size=exact.shape)
        noise *= np.sqrt(exact.var(1).mean(1) / (noise**2).mean((1, 2)))[:, None, None]
        choices = {}
        for name, z in [('linear', x @ maps), ('exact', exact),
                        ('noise05', exact + np.sqrt(.05)*noise),
                        ('noise20', exact + np.sqrt(.20)*noise)]:
            i, score = rank(z, y)
            choices[name] = dict(index=i, correct=keys[i] == key[:2],
                                 score=score, state_error=nmse(z[i], exact[i]))
        rows.append(dict(key=key, available=key[:2] in keys, choices=choices))
    return keys, rows

def main():
    torch.set_num_threads(1)
    git = lambda *a: subprocess.check_output(["git", *a], text=True).strip()
    require(not git("status", "--porcelain"), "dirty")
    path = Path("reports/composite71_20261225/census.json")
    now = lambda: datetime.now(timezone.utc).isoformat()
    start, commit = now(), git("rev-parse", "HEAD")
    v.gr.use_reroute_form(2)
    cfg, world, tasks, _, _ = v.o2.build_stream("SHUFFLED", 71, 0)
    used = {tuple(t.program.primitive_ids) for t in tasks}
    words = {k for k in used if len(k) > 1}
    used.update(v.ll._novel_data(world, cfg, i)[0] for i in range(4))
    used.update(tuple(np.unravel_index(k, (6,)*4)) for k, _, _ in base.panel(world.library))
    routes = sorted(words | {a+b for a in words for b in words})
    old = json.loads((OUT/"rows.json").read_text())
    keys = [r["key"] for r in old["rows"] if r["arm"] == "anchor"]
    require(len(keys) == 24, "panel")
    pairs, rows = audit(tasks, world.library)
    counts = {}
    for d in (3, 4):
        pool = set(itertools.product(range(6), repeat=d))-used
        counts[d] = [len(pool), len(pool.intersection(routes))]
    print(now(), "prefix audit complete", len(routes), flush=True)
    checks = []
    for key, x, y in panel(world.library, used):
        require(list(key) == keys[len(checks)] and key not in used, "panel drift")
        hits, n = passing(world.library, routes, x[8:], y[8:])
        tiled = any(key[:i] in words and key[i:] in words for i in range(1, len(key)))
        require(tiled == (key in routes) and (not tiled or key in hits), "tiling")
        checks.append(dict(key=key, tiled=tiled, hits=hits, full=n))
    require(len(checks) == 24 and git("rev-parse", "HEAD") == commit, "incomplete")
    record = dict(commit=commit, pairs=pairs, prefixes=rows, coverage=counts,
                  words=len(words), routes=len(routes), checks=checks)
    if path.exists():
        cached = json.loads(path.read_text())
        require(cached["data"] == json.loads(json.dumps(record)), "stale")
    else:
        path.parent.mkdir(exist_ok=True)
        json.dumps(record, allow_nan=False)
        v.atomic_json(path, dict(start=start, finish=now(), data=record))
    print(now(), counts, sum(bool(r["hits"]) for r in checks), flush=True)


if __name__ == "__main__":
    main()
