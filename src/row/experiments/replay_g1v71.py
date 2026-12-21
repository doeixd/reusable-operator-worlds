"""Single-cell exploratory reconstruction. Run with python -m row.experiments.replay_g1v71."""
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import psutil
import torch

from row.experiments import g1v_tanh_probe as v

ROOT = Path("artifacts/replay_g1v71")
WAKE = v.work_of(v.ROOT, 71) / "lifetime/model.pt"
REFERENCE = Path("reports/g1v_tanh_probe_20261017/cells/RR_SLEEP_w71.json")


def require(ok, key):
    if not ok:
        raise ValueError(key)


def compare(actual, expected):
    # Exact comparison at every checkpoint, except elapsed time.
    if isinstance(expected, dict):
        require(actual.keys() == expected.keys(), "keys")
        for k, x in expected.items():
            if k != "seconds":
                compare(actual[k], x)
    else:
        require(actual == expected, "archive mismatch")


def main():
    git = lambda *a: subprocess.check_output(["git", *a], text=True).strip()
    require(not git("status", "--porcelain"), "dirty checkout")
    protocol = dict(commit=git("rev-parse", "HEAD"), wake=v.digest(WAKE),
                    reference=v.digest(REFERENCE), torch=str(torch.__version__))
    ref = json.loads(REFERENCE.read_text())["record"]
    require(protocol["wake"] == "8b1a5818a84ad3e40ede7fb51783629005b6a472f865d3198c18e1dd9d00770a", "wake")
    require(protocol["reference"] == "9a2b2e4229a6e10c35cc424b72a3f5ae3e98db6b07fed6e95ba7f9d4bc569210", "reference")
    manifest = ROOT / "manifest.json"
    model = ROOT / "model.pt"
    done = ROOT / "complete.json"
    if manifest.exists():
        require(json.loads(manifest.read_text()) == protocol, "protocol mismatch")
    else:
        v.atomic_json(manifest, protocol)
    if done.exists():
        require(json.loads(done.read_text()) == dict(protocol=protocol, model=v.digest(model)), "stale")
        return
    require(psutil.virtual_memory().available > 2**31, "memory")
    require(datetime.now().hour >= 18 or datetime.now().hour < 4, "outside launch window")
    points = [ref["wake"], ref["rerouted"], *[ref["curve"][str(i)] for i in v.CHECKPOINTS]]
    original = v.gr.point
    saved = []

    def checked(m, *args):
        p = original(m, *args)
        compare(json.loads(json.dumps(p, allow_nan=False)), points.pop(0))
        v.atomic_json(ROOT / "status.json", dict(pid=os.getpid(), utc=v.now(), remaining=len(points)))
        print(v.now(), "verified", p["library_sha256"], flush=True)
        if not points:
            saved.append(m)
        return p

    with patch.object(v.gr, "point", checked):
        result = v.run_cell("RR_SLEEP", 71, v.ROOT)
    v.validate(result)
    compare(json.loads(json.dumps(result, allow_nan=False)), ref)
    m, = saved
    tmp = ROOT / "tmp.pt"
    torch.save(m.state_dict(), tmp)
    m.load_state_dict(torch.load(tmp, weights_only=True), strict=True)
    require(v.o3.library_sha(m) == ref["curve"]["65536"]["library_sha256"], "reload")
    os.replace(tmp, model)
    v.atomic_json(done, dict(protocol=protocol, model=v.digest(model)))


if __name__ == "__main__":
    with v.writer_lock(ROOT / "lock"):
        try:
            main()
        except Exception:
            v.atomic_json(ROOT / "exit.json", dict(utc=v.now(), code=1, error=v.traceback.format_exc()))
            raise
        v.atomic_json(ROOT / "exit.json", dict(utc=v.now(), code=0))
