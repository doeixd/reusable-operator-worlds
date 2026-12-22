"""Independent float64 enumeration and scoring for the w71 exploratory screen."""
import json

import numpy as np

from row.experiments.g1v71_transfer import OUT, load, panel, require, v, MODEL


def check(lib, x, y, row):
    a, b, c, q = [u.numpy().astype(float) for u in (lib.A, lib.b, lib.c, lib.Q)]
    c = c.reshape(12)

    def op(i, z):
        return c[i] * np.tanh(z @ a[i].T + b[i]) @ q[i]

    # Slot-major expansion, opposite to the runner's parent-major ordering.
    z = x[:8][None]
    paths = [()]
    candidates, losses = [], []
    for _ in range(4):
        z = np.concatenate([op(i, z) for i in range(12)])
        paths = [p+(i,) for i in range(12) for p in paths]
        candidates.extend(paths)
        losses.append(((z-y[:8])**2).sum(-1))
    scores = np.vstack(losses)
    online = np.zeros_like(x[:8])
    for n in range(1, 9):
        route = candidates[scores[:, :n].sum(1).argmin()]
        require(list(route) == row["routes"][n-1], "selection")
        pred = x
        for i in route:
            pred = op(i, pred)
        if n < 8:
            online[n] = pred[n]
        error = np.linalg.norm(pred[8:]-y[8:])**2 / np.linalg.norm(y[8:]-y[8:].mean(0))**2
        np.testing.assert_allclose(error, row["errors"][n-1], atol=2e-6)
        require((error < .2) == (row["errors"][n-1] < .2), "threshold")
    nats = 50*((online-y[:8])**2).sum()+128*np.log(.1*np.sqrt(2*np.pi))
    np.testing.assert_allclose(nats, row["nats"], atol=.02)
    u = np.linalg.qr(x[8:]-x[8:].mean(0))[0]
    centered = y[8:]-y[8:].mean(0)
    bound = 1-(np.linalg.norm(u.T@centered)/np.linalg.norm(centered))**2
    np.testing.assert_allclose(bound, row["affine_floor"])


def main():
    report = json.loads((OUT / "rows.json").read_text())
    require(report["model"] == v.digest(MODEL), "model changed")
    libs, teacher = load()
    rows = report["rows"]
    indexed = {(r["key"], r["arm"]): r for r in rows}
    require(len(indexed) == len(rows) == 48, "pairs")
    for key, x, y in panel(teacher):
        for arm, lib in libs.items():
            check(lib, x, y, indexed[key, arm])
    print("minimum affine floor", min(r["affine_floor"] for r in rows))
    for arm in libs:
        subset = [r for r in rows if r["arm"] == arm]
        errors = np.array([r["errors"] for r in subset])
        print(arm, (errors < .2).sum(0), np.median(errors, axis=0),
              sum(r["nats"] for r in subset), sum(r["seconds"] for r in subset),
              [sum(len(r["routes"][i]) == 4 for r in subset) for i in range(8)])


if __name__ == "__main__":
    main()
