"""Exploratory extension to four additional development teachers. No paired repair arm."""
import itertools
import json
import subprocess
import time
from datetime import datetime, timezone

import numpy as np
import torch

from row.experiments.anchor71 import OUT, build, measure, require, v
from row.experiments.anchor71_screen import select, split
from row.experiments.score_anchor71 import check


def fresh(w, tasks, cfg, world):
    used = {tuple(t.program.primitive_ids) for t in tasks}
    used.update(v.ll._novel_data(world, cfg, j)[0] for j in range(4))
    rng = np.random.default_rng([w, 20261223, 1])
    for d in (3, 4):
        pool = sorted(set(itertools.product(range(6), repeat=d)) - used)
        for i in rng.choice(len(pool), 12, replace=False):
            x = rng.normal(size=(264, 16))
            y = x
            for j in pool[i]:
                y = world.library[j](y)
            yield pool[i], x, y


def learn(x, y):
    picks = split(select(x, y)["linear"])
    lib, fits = build(x[picks], y[picks])
    return picks, lib, fits


def main():
    torch.set_num_threads(1)
    v.gr.use_reroute_form(2)
    git = lambda *a: subprocess.check_output(["git", *a], text=True).strip()
    commit = git("rev-parse", "HEAD")
    now = lambda: datetime.now(timezone.utc).isoformat()
    for w in range(72, 76):
        path = OUT / f"extra{w}.json"
        start = now()
        cfg, world, tasks, _, _ = v.o2.build_stream("SHUFFLED", w, 0)
        x, y = [np.stack([getattr(t, k) for t in tasks]) for k in ("train_x", "train_y")]
        tick = time.perf_counter()
        picks, lib, fits = learn(x, y)
        elapsed = time.perf_counter()-tick
        examples = list(fresh(w, tasks, cfg, world))
        if path.exists():
            record = json.loads(path.read_text())
            require(record["picks"] == picks and record["fits"] == fits, "construction")
        else:
            dirty = git("status", "--porcelain")
            require(all(line.startswith("?? reports/anchor71_20261223/extra") for line in dirty.splitlines()), "dirty")
            rows = [dict(key=list(k), **measure(lib, a, b)) for k, a, b in examples]
            record = dict(world=w, commit=commit, start=start, construction=elapsed,
                          picks=picks, fits=fits, rows=rows)
        require(record["world"] == w and len(record["rows"]) == len(examples) == 24, "panel")
        for (key, a, b), row in zip(examples, record["rows"]):
            require(list(key) == row["key"], "key")
            check(lib, a, b, row)
        if not path.exists():
            record["finish"] = now()
            json.dumps(record, allow_nan=False)
            v.atomic_json(path, record)
        errors = np.array([r["errors"] for r in record["rows"]])
        print(w, now(), "below .05", (errors < .05).sum(0), "max", errors.max(), flush=True)


if __name__ == "__main__":
    main()
