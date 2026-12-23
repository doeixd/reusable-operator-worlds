"""Independent slot-major selection and float64 execution, same frozen fits and panel."""
import json

import numpy as np
import torch

from row.experiments.anchor71 import OUT, base, build, data, panel, require, v


def check(lib, x, y, row):
    # Same batched kernel as search to resolve near-identical fitted slots.
    z = torch.tensor(x[:8], dtype=torch.float32)
    losses = []
    for _ in range(4):
        z = lib.candidates(z).transpose(0, 1).contiguous().view(-1, 16)
        losses.append(((z.numpy().reshape(-1, 8, 16) - y[:8])**2).sum(-1))
    scores = np.vstack(losses)
    a, b, c, q = [t.numpy().astype(float) for t in (lib.A, lib.b, lib.c, lib.Q)]
    online = np.zeros((8, 16))
    require(len(row["routes"]) == len(row["errors"]) == 8, "prefixes")
    for n, path in enumerate(row["routes"], 1):
        require(1 <= len(path) <= 4 and all(0 <= i < 12 for i in path), "grammar")
        idx = sum(12**k for k in range(1, len(path))) + sum(i*12**k for k, i in enumerate(path))
        costs = scores[:, :n].sum(1)
        require(costs[idx] <= costs.min() + 1e-18, "selection")
        pred = x
        for i in path:
            pred = c[i] * np.tanh(pred @ a[i].T + b[i]) @ q[i]
        if n < 8:
            online[n] = pred[n]
        err = np.linalg.norm(pred[8:] - y[8:])**2 / np.linalg.norm(y[8:] - y[8:].mean(0))**2
        saved = row["errors"][n-1]
        np.testing.assert_allclose(err, saved, atol=2e-6 if saved > 1e-6 else 1e-10)
        for bar in (.05, .20):
            require((err < bar) == (saved < bar), "threshold")
    np.testing.assert_allclose(50*((online-y[:8])**2).sum()+128*np.log(.1*np.sqrt(2*np.pi)),
                               row["nats"], atol=.02)


def main():
    report = json.loads((OUT / "rows.json").read_text())
    require(report["model"] == v.digest(base.MODEL), "model")
    sleep, x, y, teacher, excluded = data()
    anchor, fits = build(x, y)
    require(fits == report["fits"], "fit changed")
    rows = report["rows"]
    pairs = {(tuple(r["key"]), r["arm"]): r for r in rows}
    require(len(pairs) == len(rows) == 48, "pairs")
    seen = set()
    floors = []
    for key, a, b in panel(teacher, excluded):
        require(key not in seen | excluded, "exposed")
        seen.add(key)
        design = np.c_[a[8:], np.ones(256)]
        floors.append(base.nmse(design @ np.linalg.lstsq(design, b[8:], rcond=None)[0], b[8:]))
        for name, lib in (("sleep", sleep), ("anchor", anchor)):
            check(lib, a, b, pairs[key, name])
    print("minimum affine floor", min(floors), "fit seconds", report["construction_seconds"])
    for name in ("sleep", "anchor"):
        for depth in (3, 4):
            subset = [r for r in rows if r["arm"] == name and len(r["key"]) == depth]
            require(len(subset) == 12, "balance")
            errors = np.array([r["errors"] for r in subset])
            print(name, depth, "below .20", (errors < .20).sum(0), "below .05",
                  (errors < .05).sum(0), "median", np.median(errors, axis=0)[[0, 1, 7]],
                  "max", errors.max(), "nats", sum(r["nats"] for r in subset),
                  "search seconds", sum(r["seconds"] for r in subset),
                  "length", [sum(len(r["routes"][j]) == depth for r in subset) for j in range(8)])


if __name__ == "__main__":
    main()
