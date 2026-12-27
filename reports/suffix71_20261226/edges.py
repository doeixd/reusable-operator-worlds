"""Recount directed edges and weak components after selection."""
import json
from pathlib import Path

root = Path(__file__).parent
data = json.loads((root/"rows.json").read_text())["data"]
keys = [r["key"] for r in json.loads(
    (root.parent/"composite71_20261225/census.json").read_text())["data"]["prefixes"]]
for suffix in ("0", "1"):
    groups = list(range(64))
    for method in ("linear", "features"):
        links = [row["peer"] for row in data[method+suffix]]
        if len(links) != len(keys) or any(i == j for i, j in enumerate(links)):
            raise ValueError("invalid links")
        for i, j in enumerate(links):
            a, b = groups[i], groups[j]
            groups = [a if x == b else x for x in groups]
        print(method+suffix, sum(keys[i][-1] == keys[j][-1] for i, j in enumerate(links)),
              "same suffix, cumulative components", sorted(groups.count(g) for g in set(groups)))
