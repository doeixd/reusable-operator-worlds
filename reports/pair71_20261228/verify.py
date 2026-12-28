"""Independent numerical recount, including a second input draw."""
import json
from datetime import datetime
import numpy as np
import torch
from pairs import OUT, LINKS, OLD, require, v


def error(a, b):
    return float(np.sum((a-b)**2) / (len(b)*np.var(b, axis=0).sum()))


def forward(model, x):
    a, b, c, d, e = [torch.tensor(t, dtype=torch.float64) for t in model["params"]]
    h = torch.tanh(a.T @ torch.from_numpy(x).T + b[:, None])
    return (e.T @ torch.tanh(c.T @ h + d[:, None])).T.numpy()


def main():
    torch.set_num_threads(1)
    data = json.loads(OUT.read_text())["result"]
    protocol = data["protocol"]
    require(protocol["links"] == v.digest(LINKS) and protocol["old"] == v.digest(OLD)
            and protocol["steps"] == 400, "source")
    v.gr.use_reroute_form(2)
    _, w, tasks, _, _ = v.o2.build_stream("SHUFFLED", 71, 0)
    pairs, triples = [[t for t in tasks if len(t.program.primitive_ids) == n] for n in (2, 3)]
    keys = [tuple(t.program.primitive_ids) for t in pairs]
    groups = data["groups"]
    require(len(groups) == len(pairs) == len(triples) == len(data["rows"]) == 64, "count")
    x, y = [np.stack([getattr(p, a) for p in pairs]) for a in ("train_x", "train_y")]
    require(v.fingerprint([x.tolist(), y.tolist()]) == protocol["data"], "data")
    maps = np.linalg.pinv(x) @ y
    near = np.array([[error(a @ m, b) < .8 for a, b in zip(x, y)] for m in maps])
    require(groups == [np.where(row)[0].tolist() for row in near & near.T], "grouping")
    truth = [[j for j, k in enumerate(keys) if k == key] for key in keys]
    print("exact groups", sum(a == b for a, b in zip(truth, groups)), "of 64")
    single = {(i,) for i in range(64)}
    pooled = set(map(tuple, groups))
    models = {tuple(m["group"]): m for m in data["models"]}
    require(set(models) == single | pooled and len(models) == len(data["models"]), "inventory")
    for g, m in models.items():
        a, b = [t[list(g)].reshape(-1, 16) for t in (x, y)]
        np.testing.assert_allclose(error(forward(m, a), b), m["train"], atol=1e-11)
    for arm in (single, pooled):
        require(sum(map(len, arm)) == 64, "row budget")
        print("models, train median, fit seconds", len(arm), np.median([models[g]["train"] for g in arm]),
              sum((datetime.fromisoformat(models[g]["end"]) -
                   datetime.fromisoformat(models[g]["begin"])).total_seconds() for g in arm))
    links = json.loads(LINKS.read_text())["data"]["linear0"]
    old = json.loads(OLD.read_text())["states"]
    for draw in (1, 2):
        rng = np.random.default_rng([71, 20261227, draw])
        scored = []
        for t, link, r, ref in zip(triples, links, data["rows"], old, strict=True):
            i = link["pair"]
            k, l = t.program.primitive_ids[:2]
            correct = keys[i] == (k, l)
            require(i == r["pair"] and correct == r["correct"] == ref["correct"], "selection")
            a = rng.standard_normal((256, 16))
            b = w.library[l](w.library[k](a))
            vals = [error(a @ maps[i], b)] + [error(forward(models[g], a), b)
                                              for g in ((i,), tuple(groups[i]))]
            if draw == 1:
                np.testing.assert_allclose(vals, [r["linear"], r["single"], r["pool"]], atol=1e-11, rtol=0)
                np.testing.assert_allclose(vals[0], ref["error"], atol=1e-11, rtol=0)
            scored.append([correct, len(groups[i]) > 1, *vals])
        z = np.array(scored)
        require(np.isfinite(z).all() and z[:, 0].sum() == 40, "panel")
        for name, mask in (("all", np.ones(64, bool)), ("correct", z[:, 0] == 1),
                           ("repeated correct", z[:, 0]*z[:, 1] == 1), ("wrong", z[:, 0] == 0)):
            a = z[mask, 2:]
            require(len(a) > 0, "empty")
            print(draw, name, len(a), "medians", np.median(a, axis=0), "wins", sum(a[:, 2] < a[:, 1]),
                  "under .20", (a < .20).sum(0), "under .05", (a < .05).sum(0))
        if draw == 1:
            print("per multiplicity, correct")
            for n in sorted(set(map(len, groups))):
                idx = [j for j, r in enumerate(data["rows"]) if r["correct"] and len(groups[r["pair"]]) == n]
                if idx:
                    print(n, len(idx), np.median(z[idx, 2:], axis=0))


if __name__ == "__main__":
    main()
