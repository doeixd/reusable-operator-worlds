"""Post-hoc finite-query execution census. No fitted route is returned to a learner."""
import json

import numpy as np
import torch

from row.experiments.g1v71_transfer import OUT, load, panel, require, v


def errors(lib, x, y):
    total = np.zeros(22620)
    for j in range(0, 256, 8):
        z = torch.tensor(x[j:j+8], dtype=torch.float32)
        offset = 0
        for n in range(1, 5):
            z = lib.candidates(z.reshape(-1, 16)).view(-1, 8, 12, 16).transpose(1, 2).reshape(-1, 8, 16)
            total[offset:offset+12**n] += ((z.numpy()-y[j:j+8])**2).sum((1, 2))
            offset += 12**n
    return total/((y-y.mean(0))**2).sum()


def index(route):
    return sum(12**d for d in range(1, len(route))) + np.ravel_multi_index(route, (12,)*len(route))


if __name__ == "__main__":
    require(not (OUT / "coverage.json").exists(), "stale output")
    rows = json.loads((OUT / "rows.json").read_text())["rows"]
    libs, teacher = load()
    results = []
    for key, x, y in panel(teacher):
        for arm, lib in libs.items():
            row, = [r for r in rows if r["key"] == key and r["arm"] == arm]
            e = errors(lib, x[8:], y[8:])
            require(np.isfinite(e).all(), "nonfinite")
            np.testing.assert_allclose(e[list(map(index, row["routes"]))], row["errors"], atol=2e-6)
            results.append(dict(key=key, arm=arm, best=float(e.min()), short=float(e[:1884].min()),
                                passes=int((e < .2).sum()), closest=float(abs(e-.2).min())))
    v.atomic_json(OUT / "coverage.json", results)
    for arm in libs:
        subset = [r for r in results if r["arm"] == arm]
        print(arm, min(r["best"] for r in subset), min(r["short"] for r in subset),
              min(r["closest"] for r in subset), [r["passes"] for r in subset])
