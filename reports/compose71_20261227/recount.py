"""Independent partial-SSE rejection and least-squares state check."""
import json
import numpy as np
from probe import DEST, SOURCE, v, torch, require, fresh

torch.set_num_threads(1)
v.gr.use_reroute_form(2)
cfg, world, tasks, plan, _ = v.o2.build_stream("SHUFFLED", 71, 0)
data = json.loads(DEST.read_text())
check = json.loads(DEST.with_name("coverage.json").read_text())
require(check["source"] == v.digest(DEST), "source")
params = [tuple(map(np.asarray, m["params"])) for m in data["models"]]
require(len(params) == 7 and len(check["rows"]) == 24, "counts")
for (key, _, x, y), row in zip(fresh(cfg, world, tasks)[1], check["rows"], strict=True):
    require(list(key) == row["key"], "panel")
    y = y[8:]
    z = x[8:136].T[None]
    energy = y.var(0).sum()*len(y)
    for depth in range(4):
        z = np.concatenate([q.T @ np.tanh(a @ z + b[:, None]) for a, b, q in params])
        lower = np.square(z-y[:128].T).sum((1, 2))/energy
        require(len(z) == 7**(depth+1) and lower.min() > .20, "not ruled out")
    pred = x[8:].T
    for i in row["route"]:
        a, b, q = params[i]
        pred = q.T @ np.tanh(a @ pred+b[:, None])
    np.testing.assert_allclose(np.square(pred.T-y).sum()/energy, row["minimum"])

links = json.loads(SOURCE.read_text())["data"]["linear0"]
pairs, triples = [[t for t in tasks if plan[t.task_id] == n] for n in (2, 3)]
rng = np.random.default_rng([71, 20261227, 1])
for t, link, state in zip(triples, links, check["states"], strict=True):
    p = pairs[link["pair"]]
    i, j, _ = t.program.primitive_ids
    require(state["correct"] == ((i, j) == tuple(p.program.primitive_ids)), "label")
    x = rng.normal(size=(256, 16))
    y = world.library[j](world.library[i](x))
    pred = x @ np.linalg.lstsq(p.train_x, p.train_y, rcond=None)[0]
    np.testing.assert_allclose(np.mean((pred-y)**2)/y.var(0).mean(), state["error"])
print("24 panels rejected at .20, 64 state errors verified")
