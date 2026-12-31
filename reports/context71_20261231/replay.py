"""Post-hoc paired check of all four one-block maps, fresh inputs only."""
import json
import numpy as np
from audit import ROOT, data, execute, probe, require, git, error
from pairs import run
from verify import forward


def check(seed):
    r = json.loads((ROOT / f"balanced{seed}.json").read_text())
    arm = r["arms"]["linear"]
    _, w, _, keys, _, _ = data(seed)
    n = 0
    for i, m in enumerate(arm["models"]):
        if len(m["group"]) != 1:
            continue
        j, = m["group"]
        word = keys[arm["targets"][j]]
        pair = r["cells"][arm["ids"][arm["choices"][j]["pair"]]]
        require(all(keys[k] == word[:2] for k in pair["group"]), "pair")
        f, = probe.library([m])
        a, b, q = map(np.asarray, m["params"])
        for d in range(2):
            x = np.random.default_rng([seed, 20261231, d]).normal(size=(512, 16))
            z = execute(w.library, word[:2], x)
            y = execute(w.library, word, x)
            h = run(pair["params"], x)
            alt = forward(pair, x)
            np.testing.assert_allclose(alt, h, atol=1e-11, rtol=0)
            vals = [error(h,z), error(f(z),y), error(f(h),y)]
            other = (q.T @ np.tanh(a @ alt.T + b[:, None])).T
            require(np.isfinite(vals).all() and abs(vals[2]-error(other,y)) < 1e-11,
                    "replay")
            require(error(f(np.roll(h, 1, 0)), y) > .05, "shift")
            print(seed, i, d, *(f"{v:.10g}" for v in vals))
            n += 1
    require(n == 4, "count")


if __name__ == "__main__":
    require(not git("diff", "e115021", "--", "src", str(ROOT),
                    "reports/compose71_20261227/probe.py"), "source drift")
    print("world slot draw state exact_input fitted_input")
    for seed in (71, 72):
        check(seed)
