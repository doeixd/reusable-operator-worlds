"""Exploratory cross-triple prediction, G1V development stream only."""
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from row.experiments.composite71 import require, v


ROOT = Path(__file__).parent
OLD = ROOT.parent / "composite71_20261225"


def states(x, y, inputs, nonlinear):
    if nonlinear:
        w = np.random.default_rng(20261225).normal(size=(16, 512)) / 2
        p = np.tanh(x @ w)
        pt = p.transpose(0, 2, 1)
        maps = pt @ np.linalg.solve(p @ pt + np.eye(x.shape[1]), y)
        return np.stack([np.tanh(a @ w) @ maps for a in inputs])
    maps = np.stack([np.linalg.lstsq(a, b, rcond=None)[0] for a, b in zip(x, y)])
    return np.stack([a @ maps for a in inputs])


def select(z, y):
    # z[triple, pair, example, dimension]. E[i,j] uses readout j on states i.
    n, k, m, d = z.shape
    require(n >= 2 and y.shape == (n, m, d), "shape")
    a = z.reshape(-1, m, d)
    at = a.transpose(0, 2, 1)
    g = at @ a
    h = (z.swapaxes(-1, -2) @ y[:, None]).reshape(-1, d, d)
    b = np.linalg.solve(g, h)
    gram = b @ b.transpose(0, 2, 1)
    energy = np.repeat(np.square(y-y.mean(1, keepdims=True)).sum((1, 2)), k)
    raw = np.repeat(np.square(y).sum((1, 2)), k)
    flat = lambda x: x.reshape(len(x), -1)
    left = np.concatenate((flat(g), -2*flat(h)), axis=1)
    right = np.concatenate((flat(gram), flat(b)), axis=1)
    own = ((left*right).sum(1)+raw)/energy
    rows = []
    for t in range(n):
        s = slice(t*k, (t+1)*k)
        f = (left[s] @ right.T + raw[s, None])/energy[s, None]
        r = (right[s] @ left.T + raw)/energy
        score = (f+r)/2
        require(np.isfinite(score).all(), "nonfinite")
        score[:, s] = np.inf
        i, j = map(int, np.unravel_index(score.argmin(), score.shape))
        q = int(own[s].argmin())
        rows.append(dict(pair=i, peer=j//k, other=j%k, mutual=float(score[i, j]),
                         residual=q, loss=float(own[s][q])))
    return rows


def check(z, y, rows):
    # Independent direct execution for all selected transfers.
    def fit(t, i):
        return np.linalg.lstsq(z[t, i], y[t], rcond=None)[0]

    def err(t, i, b):
        return np.square(z[t, i] @ b-y[t]).sum()/np.square(y[t]-y[t].mean(0)).sum()

    for t, row in enumerate(rows):
        i, u, j, q = (row[key] for key in ("pair", "peer", "other", "residual"))
        require(t != u, "self")
        score = (err(t, i, fit(u, j))+err(u, j, fit(t, i)))/2
        np.testing.assert_allclose([score, err(t, q, fit(t, q))],
                                   [row["mutual"], row["loss"]], rtol=1e-9)


def main():
    torch.set_num_threads(1)
    git = lambda *args: subprocess.check_output(["git", *args], text=True).strip()
    now = lambda: datetime.now(timezone.utc).isoformat()
    start, commit = now(), git("rev-parse", "HEAD")
    dest = ROOT / "rows.json"
    require(not git("status", "--porcelain") and not dest.exists(), "dirty or existing")
    v.gr.use_reroute_form(2)
    tasks = v.o2.build_stream("SHUFFLED", 71, 0)[2]
    groups = [[t for t in tasks if len(t.program.primitive_ids) == d] for d in (2, 3)]
    arrays = lambda ts: [np.stack([getattr(t, a) for t in ts]) for a in ("train_x", "train_y")]
    x, y = arrays(groups[0])
    inputs, targets = arrays(groups[1])
    data = {}
    for name in ("features", "linear"):
        z = states(x, y, inputs, name == "features")
        for shift in (0, 1):
            out = np.roll(targets, shift, axis=1)
            rows = select(z, out)
            check(z, out, rows)
            data[name+str(shift)] = rows
            print(now(), name, shift, flush=True)
        del z
    # Labels enter only after all four rankings.
    old = json.loads((OLD/"census.json").read_text())["data"]
    ids = [[list(t.program.primitive_ids) for t in ts] for ts in groups]
    require(ids == [old["pairs"], [r["key"] for r in old["prefixes"]]], "order")
    require(len(set(map(tuple, ids[1]))) == 64, "repeated triples")
    for i, anchor in enumerate(json.loads((OLD/"features.json").read_text())):
        for shift, key in enumerate(("index", "shifted")):
            require(data["features"+str(shift)][i]["residual"] == anchor[key], "anchor")
    require(commit == git("rev-parse", "HEAD"), "commit")
    v.atomic_json(dest, dict(start=start, finish=now(), commit=commit, data=data))


if __name__ == "__main__":
    main()
