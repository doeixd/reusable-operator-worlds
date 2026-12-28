"""Exploratory composite-only transfer after the pair screen."""
import itertools
import json
import sys
import numpy as np
import torch
from pairs import ROOT, CACHE, OUT, v, git, cluster, fit, run, STEPS, require, nmse, execute
from row.experiments import anchor71, anchor71_extra
sys.path.insert(1, str(ROOT.parent / "compose71_20261227"))
import probe
sys.path.pop(1)


def train_pairs(seed, x, y, protocol):
    groups = sorted({tuple(g) for g in cluster(x, y) if len(g) > 1})
    cells = []
    if seed == 71:
        source = json.loads(OUT.read_text())["result"]
        require(source["protocol"]["data"] == protocol["data"], "pair source")
        saved = {tuple(m["group"]): m["params"] for m in source["models"]}
    for g in groups:
        if seed == 71:
            p = saved[g]
        else:
            path = CACHE / f"w{seed}" / f"{g[0]}.json"
            if not path.exists():
                p = fit(x[list(g)].reshape(-1, 16), y[list(g)].reshape(-1, 16), STEPS)
                v.atomic_json(path, dict(protocol=protocol, params=p, digest=v.fingerprint(p)))
            cell = json.loads(path.read_text())
            p = cell["params"]
            require(cell["protocol"] == protocol and v.fingerprint(p) == cell["digest"], "cache")
        cells.append(dict(group=g, params=p))
    return cells


def infer(cells, u, target, gap=False):
    # No peer identities, prior triple selections, isolated examples or teacher data.
    states = np.stack([run(m["params"], u) for m in cells])
    residuals, maps = [], []
    for z, y in zip(states.transpose(1, 0, 2, 3), target):
        b = np.linalg.pinv(z) @ y
        errors = np.array([nmse(a, y) for a in z @ b])
        j = int(errors.argmin())
        residuals.append(dict(pair=j, loss=float(errors[j])))
        maps.append(b[j].ravel())
    limit = .35
    if gap:
        values = np.sort([r["loss"] for r in residuals])
        j = int(np.argmax(np.diff(values)))
        limit = (values[j] + values[j+1])/2
    take = [i for i, r in enumerate(residuals) if r["loss"] < limit]
    require(len(take) >= 6, "insufficient accepted triples")
    m = np.stack(maps)[take]
    dist = np.linalg.norm(m[:, None] - m, axis=-1)
    centers = [0]
    while len(centers) < 6:
        centers.append(int(dist[centers].min(0).argmax()))
    groups = dist[centers].argmin(0)
    models = []
    for j in range(6):
        ids = np.array(take)[groups == j].tolist()
        a = np.concatenate([states[residuals[i]["pair"], i] for i in ids])
        b = np.concatenate(target[ids])
        params, loss, calls = anchor71.fit(a, b)
        models.append(dict(group=ids, loss=loss, calls=calls, params=[p.tolist() for p in params]))
    return residuals, models


def panel(seed, cfg, world, tasks, gap=False):
    used = {tuple(t.program.primitive_ids) for t in tasks}
    words = sorted([k for k in used if len(k) > 1], key=lambda k: (len(k), k))
    used.update(v.ll._novel_data(world, cfg, i)[0] for i in range(4))
    if seed == 71:
        used.update(tuple(np.unravel_index(k, (6,)*4)) for k, _, _ in anchor71.base.panel(world.library))
        used.update(k for k, _, _ in anchor71.panel(world.library, used.copy()))
        used.update(k for k, *_ in probe.fresh(cfg, world, tasks)[1])
    else:
        used.update(k for k, *_ in anchor71_extra.fresh(seed, tasks, cfg, world))
    if gap and seed == 71:
        used.update(tuple(r["key"]) for r in json.loads((ROOT/"fresh71.json").read_text())["rows"])
    rng = np.random.default_rng([seed, 20261228, 1] if gap else [seed, 20261228])
    cases = []
    for depth, tile in ((3, False), (4, False), (4, True)):
        pool = [k for k in itertools.product(range(6), repeat=depth)
                if k not in used and (k[:2] in words and k[2:] in words) == tile]
        for i in rng.choice(len(pool), 8, replace=False):
            x = rng.normal(size=(264, 16))
            cases.append((pool[i], tile, x, execute(world.library, pool[i], x)))
    return words, cases


def setup(seed):
    torch.set_num_threads(1)
    v.gr.use_reroute_form(2)
    cfg, world, tasks, plan, _ = v.o2.build_stream("SHUFFLED", seed, 0)
    arrays = [np.stack([getattr(t, k) for t in tasks if plan[t.task_id] == d])
              for d in (2, 3) for k in ("train_x", "train_y")]
    return cfg, world, tasks, arrays


def main(seed, gap):
    start = v.now()
    require(seed in (71, 72) and not git("status", "--porcelain"), "seed or dirty")
    dest = ROOT / (f"gap{seed}.json" if gap else f"fresh{seed}.json")
    cfg, world, tasks, (x, y, u, target) = setup(seed)
    protocol = dict(seed=seed, commit=git("rev-parse", "HEAD"), torch=str(torch.__version__),
                    numpy=np.__version__, data=v.fingerprint([x.tolist(), y.tolist()]))
    if dest.exists():
        require(json.loads(dest.read_text())["protocol"] == protocol, "stale")
        return
    cells = train_pairs(seed, x, y, protocol)
    ready = v.now()
    choices, models = infer(cells, u, target, gap)
    frozen = v.now()
    lib = probe.library(models)
    words, cases = panel(seed, cfg, world, tasks, gap)
    whole = [lambda x, p=p: execute(world.library, p, x) for p in words]
    routes = probe.candidates(6)
    controls = probe.control(words, len(routes))
    require(len(routes) == len(controls) == 1554, "cap")
    rows = [dict(key=k, tile=t, learned=probe.score(lib, routes, a, b),
                 whole=probe.score(whole, controls, a, b)) for k, t, a, b in cases]
    require(protocol["commit"] == git("rev-parse", "HEAD"), "drift")
    v.atomic_json(dest, dict(protocol=protocol, start=start, ready=ready, frozen=frozen,
                             finish=v.now(), cells=cells, choices=choices, models=models, rows=rows))


if __name__ == "__main__":
    with v.writer_lock(CACHE / "transfer.lock"):
        main(int(sys.argv[1]), sys.argv[2:] == ["--gap"])
