"""Post-hoc evaluation of two training-set length cues. No learner updates."""
import numpy as np
from transfer import setup, require


def audit(seed):
    _, _, tasks, _ = setup(seed)
    mixed = [t for t in tasks if len(t.program.primitive_ids) > 1]
    x, y = [np.stack([getattr(t, k) for t in mixed]) for k in ("train_x", "train_y")]
    # Out-of-fold predictions for each task. No length, identity or shared-row matching.
    pred = np.empty_like(y)
    for test in np.split(np.arange(128), 4):
        a, b = np.delete(x, test, 1), np.delete(y, test, 1)
        pred[:, test] = x[:, test] @ (np.linalg.pinv(a) @ b)
        for i in range(len(x)):
            ref = x[i,test] @ np.linalg.lstsq(a[i], b[i], rcond=None)[0]
            np.testing.assert_allclose(pred[i,test], ref, atol=1e-11, rtol=0)
    loss = ((pred-y)**2).sum((1,2)) / (128*y.var(1).sum(1))
    require(np.isfinite(loss).all(), "nonfinite")
    lower = np.argsort(loss)[:64]
    pair = np.array([len(t.program.primitive_ids)==2 for t in mixed])
    require(pair.sum()==64 and len(pair)==128, "counts")
    blocks = [a.tobytes() for a in x]
    require(len(set(blocks))==64 and all(blocks.count(k)==2 for k in blocks), "blocks")
    print(seed, "pairs among lower 64", pair[lower].sum(),
          "max pair", loss[pair].max(), "min triple", loss[~pair].min(),
          "shared blocks", len(set(blocks)))


if __name__ == "__main__":
    for seed in (71,72):
        audit(seed)
