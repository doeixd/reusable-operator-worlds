"""Tier 0 development comparison of offline anchor fits with G1V repair."""
import itertools
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from row.experiments import g1v71_transfer as base
from row.experiments.replay_g1v71 import require, v
from row.models.tanh_form import FrozenTanhLibrary

OUT = Path("reports/anchor71_20261223")


def groups(x, y):
    # Complete-link separation is checked after nearest-center assignment.
    maps = np.stack([np.linalg.lstsq(a, b, rcond=None)[0].ravel() for a, b in zip(x, y)])
    d = np.linalg.norm(maps[:, None] - maps, axis=-1)
    centers = [0]
    while len(centers) < 6:
        centers.append(int(d[centers].min(0).argmax()))
    ids = d[centers].argmin(0)
    same = ids[:, None] == ids
    require(d[same].max() < d[~same].min(), "ambiguous anchor grouping")
    return [np.flatnonzero(ids == i) for i in range(6)]


def fit(x, y):
    # Symmetric fourth-moment ICA for output axes, then unconstrained
    # two-layer regression. No teacher weights, gain or labels.
    x, y = map(torch.from_numpy, (x, y))
    z = y - y.mean(0)
    _, s, vt = torch.linalg.svd(z, full_matrices=False)
    white = vt.T * (len(z)**.5 / s)
    z = z @ white
    w = torch.eye(16, dtype=z.dtype)
    for _ in range(32):
        u, _, vt = torch.linalg.svd(3*w - z.T @ (z @ w)**3 / len(z))
        w = u @ vt
    q = torch.linalg.inv(white @ w).contiguous()
    a = torch.linalg.lstsq(x, y @ white @ w, driver="gels").solution.contiguous()
    b = torch.zeros(16, dtype=x.dtype)
    params = [p.requires_grad_() for p in (a, b, q)]
    opt = torch.optim.LBFGS(params, max_iter=80, tolerance_change=1e-13,
                            tolerance_grad=1e-10, line_search_fn="strong_wolfe")

    def loss():
        return ((torch.tanh(x @ a + b) @ q - y)**2).mean()

    def closure():
        opt.zero_grad()
        value = loss()
        value.backward()
        return value

    opt.step(closure)
    return [p.detach().float() for p in (a.T, b, q)], loss().item(), opt.state[a]["func_evals"]


def build(x, y):
    chunks = [part for g in groups(x, y) for part in np.array_split(g, 2)]
    require(all(len(i) for i in chunks), "empty split")
    runs = [fit(x[i].reshape(-1, 16), y[i].reshape(-1, 16)) for i in chunks]
    lib = object.__new__(FrozenTanhLibrary)
    lib.A, lib.b, lib.Q = map(torch.stack, zip(*(r[0] for r in runs)))
    lib.c = torch.ones(12)
    return lib, [dict(tasks=i.tolist(), mse=m, calls=n) for i, (_, m, n) in zip(chunks, runs)]


def data():
    libs, teacher = base.load()
    cfg, world, tasks, plan, _ = v.o2.build_stream("SHUFFLED", 71, 0)
    anchors = [t for t in tasks if plan[t.task_id] == 1]
    x, y = [np.stack([getattr(t, k) for t in anchors]) for k in ("train_x", "train_y")]
    require(x.shape == y.shape == (60, 128, 16), "anchors")
    excluded = {tuple(t.program.primitive_ids) for t in tasks}
    excluded.update(v.ll._novel_data(world, cfg, i)[0] for i in range(4))
    excluded.update(tuple(np.unravel_index(k, (6,)*4)) for k, _, _ in base.panel(teacher))
    return libs["sleep"], x, y, teacher, excluded


def panel(teacher, excluded):
    rng = np.random.default_rng([71, 20261223])
    for depth in (3, 4):
        pool = [p for p in itertools.product(range(6), repeat=depth) if p not in excluded]
        for i in rng.choice(len(pool), 12, replace=False):
            x = rng.normal(size=(264, 16))
            y = x
            for j in pool[i]:
                y = teacher[j](y)
            yield pool[i], x, y


def measure(lib, x, y):
    start = time.perf_counter()
    routes = base.search(lib, x[:8], y[:8])
    elapsed = time.perf_counter() - start
    preds = [base.execute(lib, r, x) for r in routes]
    online = np.vstack([np.zeros(16)] + [preds[i-1][i] for i in range(1, 8)])
    return dict(routes=routes, seconds=elapsed, nats=base.gaussian_nll(online, y[:8]),
                errors=[base.nmse(p[8:], y[8:]) for p in preds])


def main():
    git = lambda *args: subprocess.check_output(["git", *args], text=True).strip()
    require(not git("status", "--porcelain"), "dirty")
    path = OUT / "rows.json"
    commit = git("rev-parse", "HEAD")
    if path.exists():
        require(json.loads(path.read_text())["commit"] == commit, "existing analysis")
        return
    now = lambda: datetime.now(timezone.utc).isoformat()
    start = now()
    sleep, x, y, teacher, excluded = data()
    tick = time.perf_counter()
    anchor, fits = build(x, y)
    elapsed = time.perf_counter() - tick
    rows = [dict(key=key, arm=name, **measure(lib, a, b))
            for key, a, b in panel(teacher, excluded)
            for name, lib in (("sleep", sleep), ("anchor", anchor))]
    report = dict(start=start, finish=now(), commit=commit, model=v.digest(base.MODEL),
                  torch=str(torch.__version__), numpy=np.__version__, fits=fits,
                  construction_seconds=elapsed, rows=rows)
    json.dumps(report, allow_nan=False)
    OUT.mkdir(exist_ok=True)
    v.atomic_json(path, report)


if __name__ == "__main__":
    main()
