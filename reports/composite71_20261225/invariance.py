"""Post-hoc linear invariance check."""
import json
from pathlib import Path
import numpy as np
import torch
from row.experiments.composite71 import v, require

torch.set_num_threads(1)
v.gr.use_reroute_form(2)
tasks = v.o2.build_stream("SHUFFLED", 71, 0)[2]
pairs, triples = [[t for t in tasks if len(t.program.primitive_ids) == d] for d in (2, 3)]
maps = np.stack([np.linalg.lstsq(t.train_x, t.train_y, rcond=None)[0] for t in pairs])
require(np.all(np.linalg.matrix_rank(maps) == 16), "singular")
old = json.loads(Path(__file__).with_name("census.json").read_text())["data"]
spread = []
for t, row in zip(triples, old["prefixes"], strict=True):
    x, y = t.train_x, t.train_y
    q = np.linalg.qr(np.concatenate([x @ maps, x[None]]))[0]
    residual = y - q @ (q.transpose(0, 2, 1) @ y)
    scores = (residual**2).sum((1, 2)) / ((y-y.mean(0))**2).sum()
    spread.append(float(np.ptp(scores)))
    require(abs(row["choices"]["linear"]["score"] - scores[-1]) < 1e-12, "residual")
require(max(spread) < 1e-12, "spread")
print(len(spread), max(spread))
