"""Post-hoc task selection diagnostic. Only examples enter the selectors."""
import json
import time

import numpy as np
import torch

from row.experiments.anchor71 import OUT, require, v


def split(values):
    order = np.argsort(values)
    i = 1 + np.diff(values[order]).argmax()
    return np.sort(order[:i]).tolist()


def select(x, y):
    maps = np.stack([np.linalg.lstsq(a, b, rcond=None)[0] for a, b in zip(x, y)])
    errors = ((x @ maps - y)**2).sum((1, 2)) / ((y-y.mean(1, keepdims=True))**2).sum((1, 2))
    flat = maps.reshape(len(x), -1)
    nearest = np.array([np.partition(np.linalg.norm(flat-f, axis=1), 1)[1] for f in flat])
    return {"linear": errors, "neighbor": nearest}


def main():
    torch.set_num_threads(1)
    v.gr.use_reroute_form(2)
    records = {}
    for world in range(71, 76):
        _, _, tasks, plan, _ = v.o2.build_stream("SHUFFLED", world, 0)
        x, y = [np.stack([getattr(t, k) for t in tasks]) for k in ("train_x", "train_y")]
        start = time.perf_counter()
        scores = select(x, y)
        picks = {name: split(s) for name, s in scores.items()}
        elapsed = time.perf_counter()-start
        truth = [i for i, t in enumerate(tasks) if plan[t.task_id] == 1]
        require(len(tasks) == 188 and len(truth) == 60, "stream")
        # Independent check of linear residuals by orthogonal projection.
        q, _ = np.linalg.qr(x)
        resid = y - q @ (q.transpose(0, 2, 1) @ y)
        np.testing.assert_allclose(scores["linear"], (resid**2).mean((1, 2))/y.var(1).mean(1))
        records[world] = dict(seconds=elapsed, truth=truth, picks=picks,
                              scores={k: s.tolist() for k, s in scores.items()})
        print(world, elapsed, [(k, len(p), len(set(p) & set(truth))) for k, p in picks.items()])
    path = OUT / "screen.json"
    if path.exists():
        prior = json.loads(path.read_text())
        for w, r in records.items():
            r["seconds"] = prior[str(w)]["seconds"]
        require(json.loads(json.dumps(records)) == prior, "reproduction")
    else:
        v.atomic_json(path, records)


if __name__ == "__main__":
    main()
