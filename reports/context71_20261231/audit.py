"""Read-only Tier 0 evaluator for balanced71/72. No search or fitting."""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pair71_20261228"))
from matched import ROOT, data, execute, probe, require, v, git
from verify import error


def audit(seed):
    path = ROOT / f"balanced{seed}.json"
    require(not git("diff", "e115021", "--", str(path), "src", str(ROOT),
                    "reports/compose71_20261227/probe.py"), "source drift")
    r = json.loads(path.read_text())
    _, w, _, keys, x, y = data(seed)
    require(r["protocol"]["data"] == v.fingerprint([x.tolist(), y.tolist()]), "inputs")
    arm = r["arms"]["linear"]
    models = arm["models"]
    require(len(models) == 6, "size")
    prefixes = list(itertools.product(range(6), repeat=2))
    draws = [np.random.default_rng([seed, 20261231, d]).normal(size=(512, 16))
             for d in range(2)]
    states = [[execute(w.library, p, a) for p in prefixes] for a in draws]
    for i, (model, f) in enumerate(zip(models, probe.library(models), strict=True)):
        words = [keys[arm["targets"][j]] for j in model["group"]]
        label, = {k[-1] for k in words}
        seen = {k[:-1] for k in words}
        require(all(len(k) == 3 for k in words) and 0 < len(seen) < 36, "contexts")
        for j in model["group"]:
            c = r["cells"][arm["ids"][arm["choices"][j]["pair"]]]
            require(all(keys[t] == keys[arm["targets"][j]][:-1] for t in c["group"]),
                    "prefix mismatch")
        a, b, q = map(np.asarray, model["params"])
        for d, batch in enumerate(states):
            losses = []
            for (u, t), z in zip(prefixes, batch, strict=True):
                target = w.library[label](z)
                score = error(f(z), target)
                # Independent composition and centered energy, column-major learner.
                h = w.library[t](w.library[u](draws[d]))
                truth = execute(w.library, (u, t, label), draws[d])
                pred = (q.T @ np.tanh(a @ h.T + b[:, None])).T
                alt = np.linalg.norm(pred-truth)**2 / np.linalg.norm(truth-truth.mean(0))**2
                require(np.isfinite(score) and abs(score-alt) < 1e-11, "score")
                require(error(truth, target) < 1e-18 and
                        error(np.roll(truth, 1, axis=0), target) > .05, "controls")
                losses.append(score)
            known = [p in seen for p in prefixes]
            groups = [np.array(losses)[np.array(known) == flag] for flag in (True, False)]
            print(seed, i, label, len(words), d, *(f"{len(g)} {sum(g < .05)} "
                  f"{np.median(g):.6f}" for g in groups))


if __name__ == "__main__":
    print("world slot label blocks draw seen pass median other pass median")
    for world in (71, 72):
        audit(world)
