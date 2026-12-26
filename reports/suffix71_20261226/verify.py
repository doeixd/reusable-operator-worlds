"""Synthetic full-grid check and separate identity recount."""
import json
from screen import ROOT, OLD, select, check, np, require


def test():
    rng = np.random.default_rng(27)
    z = rng.normal(size=(5, 4, 32, 3))
    y = z[:, 2] @ rng.normal(size=(3, 3)) + .001*rng.normal(size=(5, 32, 3))
    for target in (y, np.roll(y, 1, axis=1)):
        rows = select(z, target)
        check(z, target, rows)
        for t, row in enumerate(rows):
            def transfer(i, u, j):
                b = np.linalg.pinv(z[u, j]) @ target[u]
                return ((z[t, i] @ b-target[t])**2).sum()/((target[t]-target[t].mean(0))**2).sum()
            costs = []
            for i in range(4):
                b = np.linalg.pinv(z[t, i]) @ target[t]
                for u in range(5):
                    if t == u:
                        continue
                    for j in range(4):
                        rev = ((z[u, j] @ b-target[u])**2).sum()/((target[u]-target[u].mean(0))**2).sum()
                        costs.append(((transfer(i, u, j)+rev)/2, i, u, j))
            np.testing.assert_allclose(min(costs), [row[k] for k in ("mutual", "pair", "peer", "other")])
        require(all(r["pair"] == 2 for r in rows) == (target is y), "signal")
    print("synthetic OK")


def recount():
    c = json.loads((OLD/"census.json").read_text())["data"]
    p, t = c["pairs"], [r["key"] for r in c["prefixes"]]
    data = json.loads((ROOT/"rows.json").read_text())["data"]
    require(len(data) == 4 and sum(k[:2] in p for k in t) == 53, "inventory")
    for arm, rows in data.items():
        require(len(rows) == len(t) == 64, "rows")
        for key, score in (("pair", "mutual"), ("residual", "loss")):
            order = sorted(range(64), key=lambda i: rows[i][score])
            good = [i for i in order if p[rows[i][key]] == t[i][:2]]
            joint = [i for i in good if p[rows[i]["other"]] == t[rows[i]["peer"]][:2]
                     and t[i][-1] == t[rows[i]["peer"]][-1]]
            print(arm, key, len(good), "top24", len(set(good)&set(order[:24])),
                  "joint", len(joint) if key == "pair" else "-", "suffixes",
                  [sum(t[i][-1] == j for i in good) for j in range(6)])


if __name__ == "__main__":
    test()
    if (ROOT/"rows.json").exists():
        recount()
