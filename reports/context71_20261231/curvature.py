"""Read-only local geometry of archived balanced suffix training MSE."""
import json
import numpy as np
import torch
from audit import ROOT, data, git, require, v
from pairs import run
from verify import forward


def geometry(x, y, p):
    def grad(t):
        a, b, q = t[:256].reshape(16, 16), t[256:272], t[272:].reshape(16, 16)
        h = np.tanh(x @ a.T + b)
        e = 2 * (h @ q - y) / y.size
        d = (e @ q.T) * (1 - h*h)
        return np.r_[(d.T @ x).ravel(), d.sum(0), (h.T @ e).ravel()]

    def objective(t):
        a, b, q = t.split([256, 16, 256])
        h = torch.tanh(a.view(16,16) @ torch.from_numpy(x.T) + b[:, None])
        return (q.view(16,16).T @ h - torch.from_numpy(y.T)).square().mean()

    # Complex step on the analytic gradient (no conjugation or subtraction).
    # Check extremal directions
    # and an independent dense direction by exact autodiff products.
    step = 1e-20
    h = np.stack([grad(p+1j*d).imag/step for d in step*np.eye(p.size)])
    np.testing.assert_allclose(h, h.T, atol=1e-10, rtol=0)
    vals, vecs = np.linalg.eigh((h+h.T)/2)
    t = torch.tensor(p, requires_grad=True)
    loss = objective(t)
    g, = torch.autograd.grad(loss, t, create_graph=True)
    np.testing.assert_allclose(g.detach().numpy(), grad(p), atol=1e-13, rtol=0)
    for u in (vecs[:, 0], vecs[:, -1], np.random.default_rng(1).normal(size=p.size)):
        hv, = torch.autograd.grad(g, t, torch.tensor(u), retain_graph=True)
        np.testing.assert_allclose(hv.numpy(), h @ u, atol=1e-9, rtol=0)
    return loss.item(), np.linalg.norm(grad(p)), vals[0], vals[-1]


def controls():
    # At zero weights the residual creates mixed input/output curvature.
    x = np.vstack([np.eye(16), -np.eye(16)])
    p = np.zeros(528)
    for y, lo in ((x, -4/x.size), (x*0, 0)):
        _, norm, low, high = geometry(x, y, p)
        np.testing.assert_allclose([norm, low, high], [0, lo, -lo], atol=1e-10)


def check(seed):
    r = json.loads((ROOT / f"balanced{seed}.json").read_text())
    arm = r["arms"]["linear"]
    _, _, _, _, x, y = data(seed)
    require(r["protocol"]["data"] == v.fingerprint([x.tolist(), y.tolist()]), "data")
    require(len(arm["models"]) == 6, "slots")
    for i, m in enumerate(arm["models"]):
        ids = [arm["targets"][j] for j in m["group"]]
        states = []
        for j, k in zip(m["group"], ids, strict=True):
            cell = r["cells"][arm["ids"][arm["choices"][j]["pair"]]]
            z = run(cell["params"], x[k])
            np.testing.assert_allclose(z, forward(cell, x[k]), atol=1e-11, rtol=0)
            states.append(z)
        p = np.concatenate([np.ravel(a) for a in m["params"]])
        stats = geometry(np.concatenate(states), np.concatenate(y[ids]), p)
        require(np.isfinite(stats).all() and abs(stats[0]-m["loss"]) < 1e-8, "loss")
        print(seed, i, len(ids), *(f"{s:.9g}" for s in stats))


if __name__ == "__main__":
    torch.set_num_threads(1)
    require(not git("diff", "e876e0e", "--", "src", str(ROOT),
                    "reports/compose71_20261227", "reports/context71_20261231/audit.py"),
            "input drift")
    controls()
    print("world slot blocks mse gradient_l2 min_eigenvalue max_eigenvalue")
    for seed in (71, 72):
        check(seed)
