import json, statistics
from pathlib import Path

d = json.loads(Path(__file__).with_name("census.json").read_text())["data"]
pairs = list(map(tuple, d["pairs"]))
rows = d["prefixes"]
words = set(pairs) | {tuple(r["key"]) for r in rows}
routes = words | {a+b for a in words for b in words}
assert len(routes) == d["routes"] and len(words) == d["words"]
print(len(words), len(set(pairs)), len(routes), sum(r["full"] for r in d["checks"]))
assert len(rows) == len(pairs) == 64 and len(d["checks"]) == 24
for r in d["checks"]:
    assert r["hits"] == ([r["key"]] if tuple(r["key"]) in routes else [])
for r in rows:
    assert r["available"] == (tuple(r["key"][:2]) in pairs)
    for c in r["choices"].values():
        assert c["correct"] == (tuple(r["key"][:2]) == pairs[c["index"]])
print("available", sum(r["available"] for r in rows))
for name in rows[0]["choices"]:
    cs = [r["choices"][name] for r in rows]
    print(name, sum(c["correct"] for c in cs),
          [sum(r["choices"][name]["correct"] and r["key"][2] == i for r in rows) for i in range(6)],
          statistics.median(c["state_error"] for c in cs),
          max((c["score"] for c in cs if c["correct"]), default=None),
          min((c["score"] for c in cs if not c["correct"]), default=None))

features = json.loads(Path(__file__).with_name("features.json").read_text())
for field in ("index", "shifted"):
    ranked = sorted(zip(features, rows, strict=True), key=lambda a: a[0]["score" if field == "index" else "null"])
    for k in (12, 24, 64):
        suffixes = [r["key"][-1] for a, r in ranked[:k] if pairs[a[field]] == tuple(r["key"][:2])]
        print(field, k, len(suffixes), [suffixes.count(i) for i in range(6)])
