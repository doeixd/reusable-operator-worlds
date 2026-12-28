"""World 71 exploratory state diagnostic. One atomic cell per unique fit."""
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import torch
from row.experiments.anchor71 import require, v
from row.experiments.composite71 import execute
from row.metrics import nmse

ROOT = Path(__file__).resolve().parent
LINKS = ROOT.parent / "suffix71_20261226/rows.json"
OLD = ROOT.parent / "compose71_20261227/coverage.json"
CACHE = Path("artifacts/pair71_20261228")
OUT = ROOT / "rows.json"
git = lambda *a: subprocess.check_output(["git", *a], text=True).strip()
STEPS = 400


def stream():
    v.gr.use_reroute_form(2)
    _, world, tasks, plan, _ = v.o2.build_stream("SHUFFLED", 71, 0)
    pairs, triples = [[t for t in tasks if plan[t.task_id] == n] for n in (2, 3)]
    x, y = [np.stack([getattr(t, attr) for t in pairs]) for attr in ("train_x", "train_y")]
    require(x.shape == y.shape == (64, 128, 16) and len(triples) == 64, "inventory")
    return x, y, world, pairs, triples


def cluster(x, y):
    maps = [np.linalg.lstsq(a, b, rcond=None)[0] for a, b in zip(x, y)]
    near = np.array([[nmse(a @ m, b) < .8 for a, b in zip(x, y)] for m in maps])
    joint = near & near.T
    require(joint.diagonal().all() and np.array_equal(joint @ joint, joint), "ambiguous")
    return [np.flatnonzero(row).tolist() for row in joint]


def fit(x, y, steps):
    # Output axes from symmetric fourth moments, input axes from linear regression.
    x, y = map(torch.from_numpy, (x, y))
    z = y - y.mean(0)
    _, s, vt = torch.linalg.svd(z, full_matrices=False)
    white = vt.T * (len(z)**.5 / s)
    z = z @ white
    eye = torch.eye(16, dtype=x.dtype)
    w = eye
    for _ in range(32):
        u, _, vt = torch.linalg.svd(3*w - z.T @ (z @ w)**3 / len(z))
        w = u @ vt
    q = torch.linalg.inv(white @ w)
    u, _, vt = torch.linalg.svd(x.T @ z @ w)
    zero = torch.zeros(16, dtype=x.dtype)
    params = [p.clone().contiguous().requires_grad_() for p in (u @ vt, zero, eye, zero, q)]
    a, b, c, d, e = params
    opt = torch.optim.Adam(params, lr=.025, foreach=False)
    for i in range(steps):
        if i == 3*steps//4:
            opt.param_groups[0]["lr"] *= .2
        opt.zero_grad()
        pred = torch.tanh(torch.tanh(x @ a + b) @ c + d) @ e
        loss = (pred-y).square().mean()
        for m in (a, c, e):
            gram = m.T @ m
            loss = loss + (gram / gram.diag().mean() - eye).square().mean()
        loss.backward()
        opt.step()
    return [p.detach().numpy().tolist() for p in params]


def run(params, x):
    a, b, c, d, e = map(np.array, params)
    return np.tanh(np.tanh(x @ a + b) @ c + d) @ e


def score(world, pairs, triples, groups, models):
    rng = np.random.default_rng([71, 20261227, 1])
    indices = [r["pair"] for r in json.loads(LINKS.read_text())["data"]["linear0"]]
    old = json.loads(OLD.read_text())["states"]
    rows = []
    for t, i, anchor in zip(triples, indices, old, strict=True):
        x = rng.normal(size=(256, 16))
        key = tuple(t.program.primitive_ids[:2])
        target = execute(world.library, key, x)
        p = pairs[i]
        linear = nmse(x @ (np.linalg.pinv(p.train_x) @ p.train_y), target)
        correct = key == tuple(p.program.primitive_ids)
        require(correct == anchor["correct"] and abs(linear-anchor["error"]) < 1e-10, "anchor")
        errors = [nmse(run(models[tuple(g)]["params"], x), target) for g in ([i], groups[i])]
        rows.append(dict(pair=i, correct=correct, linear=linear, single=errors[0], pool=errors[1]))
    return rows


def main(smoke):
    torch.set_num_threads(1)
    x, y, world, pairs, triples = stream()
    if smoke:
        xx = np.stack([x[0], x[1], x[2]])
        yy = xx.copy()
        yy[2] *= -1
        require(cluster(xx, yy) == [[0, 1], [0, 1], [2]], "group control")
        g = max(cluster(x, y), key=len)
        for ids in ([g[0]], g):
            print(v.now(), ids, flush=True)
            model = fit(x[ids].reshape(-1, 16), y[ids].reshape(-1, 16), 32)
            require(np.isfinite(run(model, xx)).all(), "finite")
            print(v.now(), flush=True)
        return
    require(not git("status", "--porcelain", "--untracked-files=no"), "dirty")
    start = v.now()
    protocol = dict(commit=git("rev-parse", "HEAD"), links=v.digest(LINKS), old=v.digest(OLD),
                    torch=str(torch.__version__), numpy=np.__version__, steps=STEPS,
                    data=v.fingerprint([x.tolist(), y.tolist()]))
    groups = cluster(x, y)
    models = {}
    for g in [[i] for i in range(64)] + groups:
        if tuple(g) in models:
            continue
        path = CACHE / ("-".join(map(str, g)) + ".json")
        a, b = (t[g].reshape(-1, 16) for t in (x, y))
        if not path.exists():
            begin = v.now()
            params = fit(a, b, STEPS)
            cell = dict(group=g, begin=begin, end=v.now(), params=params,
                        train=nmse(run(params, a), b))
            v.atomic_json(path, dict(protocol=protocol, cell=cell, digest=v.fingerprint(cell)))
        saved = json.loads(path.read_text())
        cell = saved["cell"]
        require(saved["protocol"] == protocol and cell["group"] == g
                and saved["digest"] == v.fingerprint(cell), "stale cell")
        models[tuple(g)] = cell
    rows = score(world, pairs, triples, groups, models)
    require(git("rev-parse", "HEAD") == protocol["commit"], "HEAD")
    result = dict(protocol=protocol, groups=groups, rows=rows, models=list(models.values()))
    if OUT.exists():
        require(json.loads(OUT.read_text())["result"] == result, "stale report")
    else:
        v.atomic_json(OUT, dict(start=start, end=v.now(), result=result))


if __name__ == "__main__":
    with v.writer_lock(CACHE / "writer.lock"):
        main(sys.argv[1:] == ["--smoke"])
