"""Post-hoc evaluation only. Never send query winners or labels back to fit."""
import json
import numpy as np
from probe import (DEST, SOURCE, v, torch, require, fresh, library, candidates,
                   execute, nmse, git, now)


def minimum(lib, routes, x, y):
    # Bound memory by batching 64 routes. Score every query in full.
    best = (float("inf"), None)
    energy = np.square(y-y.mean(0)).sum()
    require(energy > 0, "constant")
    for i in range(0, len(routes), 64):
        pred = np.stack([execute(lib, r, x) for r in routes[i:i+64]])
        scores = np.square(pred-y).sum((1, 2))/energy
        require(np.isfinite(scores).all(), "finite")
        j = int(scores.argmin())
        best = min(best, (float(scores[j]), routes[i+j]))
    return best


def main():
    torch.set_num_threads(1)
    start = now()
    path = DEST.with_name("coverage.json")
    require(not path.exists() and not git("status", "--porcelain"), "dirty or existing")
    data = json.loads(DEST.read_text())
    require(data["source"] == v.digest(SOURCE), "stale")
    require(len(data["rows"]) == 24 and len(data["models"]) == 7, "inventory")
    lib = library(data["models"])
    routes = candidates(len(lib))
    v.gr.use_reroute_form(2)
    cfg, world, tasks, _, _ = v.o2.build_stream("SHUFFLED", 71, 0)
    pairs, triples = [[t for t in tasks if len(t.program.primitive_ids) == n] for n in (2, 3)]
    links = json.loads(SOURCE.read_text())["data"]["linear0"]
    # New inputs disjoint from training and the composition panel.
    rng = np.random.default_rng([71, 20261227, 1])
    states = []
    for task, link in zip(triples, links, strict=True):
        pair = pairs[link["pair"]]
        key = tuple(task.program.primitive_ids[:2])
        x = rng.normal(size=(256, 16))
        y = execute(world.library, key, x)
        b = np.linalg.pinv(pair.train_x) @ pair.train_y
        states.append(dict(correct=tuple(pair.program.primitive_ids) == key, error=nmse(x @ b, y)))
    rows = []
    for (k, _, x, y), old in zip(fresh(cfg, world, tasks)[1], data["rows"], strict=True):
        require(list(k) == old["key"], "panel")
        val, route = minimum(lib, routes, x[8:], y[8:])
        require(val <= min(old["learned"]["errors"])+1e-10, "subset")
        np.testing.assert_allclose(val, nmse(execute(lib, route, x[8:]), y[8:]))
        rows.append(dict(key=k, minimum=val, route=route))
    x = rng.normal(size=(256, 16))
    require(minimum(lib, routes, x, execute(lib, routes[-1], x))[0] == 0, "positive")
    out = dict(commit=git("rev-parse", "HEAD"), start=start, finish=now(),
               source=v.digest(DEST), rows=rows, states=states)
    json.dumps(out, allow_nan=False)
    v.atomic_json(path, out)
    print("best", min(r["minimum"] for r in rows))
    for flag in (True, False):
        errors = [r["error"] for r in states if r["correct"] == flag]
        print(flag, len(errors), min(errors), np.median(errors), max(errors))


if __name__ == "__main__":
    main()
