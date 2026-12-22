"""Exploratory frozen-slot transfer on 24 unseen length-four programs, development w71."""
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from row.experiments.replay_g1v71 import ROOT, WAKE, REFERENCE, require, v
from row.metrics import gaussian_nll, nmse

MODEL = ROOT / "model.pt"
OUT = Path("reports/g1v71_transfer_20261221")
SHA = "3452679b3ec25aded9b85bf616e4abeb1da34d0076a66c4316a515a4108ed52e"


def load():
    torch.set_num_threads(1)
    v.gr.use_reroute_form(2)
    require(v.digest(MODEL) == SHA or
            json.loads((ROOT / "complete.json").read_text())["model"] == v.digest(MODEL), "model")
    cfg, m, tasks, canonical = v.o3.load_shuffled_terminal(WAKE, 71, 0)
    require(cfg.world.program_length == 3 and len(tasks) == 188, "exposure")
    ref = json.loads(REFERENCE.read_text())["record"]
    libs = {}
    for arm, point in (("wake", ref["wake"]), ("sleep", ref["curve"]["65536"])):
        if arm == "sleep":
            m.load_state_dict(torch.load(MODEL, weights_only=True), strict=True)
            m.set_training_progress(1.0)
        m.eval()
        require(v.o3.library_sha(m) == point["library_sha256"], arm)
        result = v.score(m, v.SimpleNamespace(tasks=canonical))
        require(result["per_task"] == point["terminal_per_task"], "64 reload scores")
        libs[arm] = v.FrozenTanhLibrary(m)
    return libs, tasks[0].teacher_library


def panel(teacher):
    rng = np.random.default_rng(np.random.SeedSequence([71, 20261221, 4]))
    for key in rng.choice(6**4, 24, replace=False):
        x = rng.normal(size=(264, 16))
        y = x
        for op in np.unravel_index(key, (6,) * 4):
            y = teacher[op](y)
        yield int(key), x, y


def search(lib, x, y):
    # Each prefix row has its own running sum. Only support examples enter here.
    z = torch.tensor(x, dtype=torch.float32)
    layers = []
    for _ in range(4):
        z = lib.candidates(
            z.reshape(-1, 16)).reshape(-1, 8, 12, 16).transpose(1, 2).reshape(-1, 8, 16)
        layers.append(z)
    pred = torch.cat(layers).numpy()
    best = np.square(pred-y).sum(2).cumsum(1).argmin(0)
    return [decode(int(i)) for i in best]


def decode(i):
    for n in range(1, 5):
        if i < 12**n:
            return list(map(int, np.unravel_index(i, (12,) * n)))
        i -= 12**n
    raise ValueError(i)


def execute(lib, route, x):
    z = torch.tensor(x, dtype=torch.float32)
    for i in route:
        z = lib.candidates(z)[:, i]
    return z.numpy()


def run():
    libs, teacher = load()
    rows = []
    for key, x, y in panel(teacher):
        a = np.c_[x[8:], np.ones(256)]
        floor = nmse(a @ np.linalg.lstsq(a, y[8:], rcond=None)[0], y[8:])
        for name, lib in libs.items():
            start = time.perf_counter()
            routes = search(lib, x[:8], y[:8])
            seconds = time.perf_counter()-start
            preds = [execute(lib, route, x) for route in routes]
            online = np.vstack([np.zeros(16)] + [preds[i-1][i] for i in range(1, 8)])
            rows.append(dict(key=key, arm=name, routes=routes, seconds=seconds,
                             nats=gaussian_nll(online, y[:8]), affine_floor=floor,
                             errors=[nmse(p[8:], y[8:]) for p in preds]))
    return rows


if __name__ == "__main__":
    require(not subprocess.check_output(["git", "status", "--porcelain"]), "dirty")
    require(not (OUT / "rows.json").exists(), "existing report")
    rows = run()
    v.atomic_json(OUT / "rows.json", dict(rows=rows, model=v.digest(MODEL),
                  commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()))
