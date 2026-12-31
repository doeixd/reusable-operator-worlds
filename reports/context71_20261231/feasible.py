"""Training objective audit only. Oracle witness never enters any learner."""
import json
import numpy as np
from audit import ROOT, data, probe, require, git, v
from pairs import run
from verify import forward


def check(seed):
    r = json.loads((ROOT / f"balanced{seed}.json").read_text())
    arm = r["arms"]["linear"]
    _, w, _, keys, x, y = data(seed)
    require(r["protocol"]["data"] == v.fingerprint([x.tolist(), y.tolist()]), "data")
    require(len(arm["models"]) == 6, "maps")
    for i, m in enumerate(arm["models"]):
        ids = [arm["targets"][j] for j in m["group"]]
        label, = {keys[k][-1] for k in ids}
        op = w.library[label]
        require(op.form == "tanh", "family")
        states = []
        for j, k in zip(m["group"], ids, strict=True):
            cell = r["cells"][arm["ids"][arm["choices"][j]["pair"]]]
            h = run(cell["params"], x[k])
            np.testing.assert_allclose(h, forward(cell, x[k]), atol=1e-11, rtol=0)
            states.append(h)
        z = np.concatenate(states)
        target = np.concatenate(y[ids])
        params = [op.knob * op.A, op.b, op.scale * op.Q.T]
        require([p.shape for p in params] == [np.shape(p) for p in m["params"]], "size")
        f, oracle = probe.library([m, {"params": [p.astype("f").tolist() for p in params]}])
        np.testing.assert_allclose(oracle(z), op(z), atol=1e-6, rtol=0)
        loss, bound = [np.mean((g(z)-target)**2) for g in (f, oracle)]
        require(abs(loss-m["loss"]) < 1e-7 and np.isfinite(bound), "loss")
        print(seed, i, len(ids), m["calls"], *(f"{u:.9g}" for u in (m["loss"], loss, bound)))


if __name__ == "__main__":
    require(not git("diff", "e115021", "--", "src", str(ROOT),
                    "reports/compose71_20261227/probe.py"), "source drift")
    print("world slot blocks evaluations archived_mse replay_mse feasible_mse")
    for seed in (71, 72):
        check(seed)
