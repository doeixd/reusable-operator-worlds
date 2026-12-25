"""Post-hoc prefix check. No hidden identities used in ranking."""
import json
import numpy as np
import torch
from row.experiments.composite71 import rank, v


def fit(xs, ys):
    w = np.random.default_rng(20261225).normal(size=(16, 512)) / 2
    phi = np.tanh(xs @ w)
    pt = phi.transpose(0, 2, 1)
    return w, pt @ np.linalg.solve(phi @ pt + np.eye(128), ys)


def main():
    torch.set_num_threads(1)
    v.gr.use_reroute_form(2)
    tasks = v.o2.build_stream("SHUFFLED", 71, 0)[2]
    pairs, triples = [[t for t in tasks if len(t.program.primitive_ids) == d] for d in (2, 3)]
    w, maps = fit(*[np.stack([getattr(t, k) for t in pairs]) for k in ("train_x", "train_y")])
    out = []
    for t in triples:
        z = np.tanh(t.train_x @ w) @ maps
        i, score = rank(z, t.train_y)
        j, null = rank(z, np.roll(t.train_y, 1, axis=0))
        out.append(dict(index=i, score=score, shifted=j, null=null))
    print(json.dumps(out, allow_nan=False, indent=1))


if __name__ == "__main__":
    main()
