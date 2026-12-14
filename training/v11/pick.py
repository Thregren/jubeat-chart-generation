"""Freeze a blind selection before comparing with any reference chart."""

import argparse
import gzip
import json
import time
from collections import Counter
from pathlib import Path

from core import OUT, SLOTS, save, sha

from assessment import playback_checks, set_consistency
from routing import plan_from_chart
from runtime import start_torch
from v11 import ROOT
from v11.inspect_motion import load_layouts
from v11.solver import choose, refine


def data_path(name, track):
    return ROOT / "tests" / name / track


def load_frozen(name, track, where="dev"):
    folder = data_path(name, track)
    meta = json.loads((folder / "frozen.json").read_text())
    path = folder / "selected.jsonl.gz"
    if meta["where"] != where or meta["track"] != track or sha(path.read_bytes()) != meta["sha256"]:
        raise ValueError("unverified selection")
    with gzip.open(path, "rt") as f:
        rows = list(map(json.loads, f))
    if len(rows) != meta["charts"] or len({r["plan"]["id"] for r in rows}) != len(rows):
        raise ValueError("missing or duplicate charts")
    return meta, rows


def verify_layout(p, c):
    playback_checks(c)
    new_plan = plan_from_chart(dict(c, id=p["id"]))
    if any(new_plan[k] != p[k] for k in ("times", "counts", "releases", "level", "track", "slot")):
        raise ValueError("movement adjustments changed timing, chord size or release")
    if (p["track"] == "hold") != any(p["releases"]):
        raise ValueError("broken hold invariant")


def main(name, track, where):
    start_torch()
    start = time.monotonic()
    meta, options, raw = load_layouts(name, track, where)
    n = meta["config"]["candidates"]
    block = n * 3
    root = data_path(name, track)
    root.mkdir(parents=True, exist_ok=True)
    files = ["pick", "ergonomics", "exchange", "solver", "quality", "style"]
    source = {k: sha(Path(__file__).with_name(k + ".py").read_bytes()) for k in files}
    weights = {
        k: sha(v.read_bytes())
        for k, v in dict(
            style=ROOT / "weights/phrases.json", judge=OUT / track / "levels/check.joblib"
        ).items()
    }
    config = dict(where=where, track=track, origin=meta["digest"], source=source, weights=weights)
    if (root / "frozen.json").is_file():
        previous, _ = load_frozen(name, track, where)
        if any(v != previous[k] for k, v in config.items()):
            raise ValueError("already frozen with another configuration")
        print(track, "cached")
        return
    candidates = refine(options, raw)
    summary = Counter()
    checks = Counter()
    ordered = Counter()
    selected = []
    for i in range(0, len(options), block):
        plans = options[i : i + block]
        pool = candidates[i : i + block]
        if len(pool) != block or len({(p["id"] - 1) // 3 for p in plans}) != 1:
            raise ValueError("incomplete suite")
        try:
            chosen = choose(plans, pool)
        except ValueError:
            print(
                "failed",
                track,
                plans[0]["id"],
                [
                    (p["slot"], r["checks"]["unresolved"], r["checks"]["equal_release"])
                    for p, r in zip(plans, pool)
                ],
            )
            raise
        slots = []
        for slot, ix in zip(SLOTS, chosen, strict=True):
            p, r = plans[ix], pool[ix]
            if slot != p["slot"]:
                raise ValueError("slot order")
            verify_layout(p, r["chart"])
            for h in p["phrase_plan"]:
                summary[h["tag"]] += 1
            checks.update(r["checks"])
            selected.append(dict(plan=p, **r))
            slots.append(p)
        ordered.update(set_consistency(slots))
        ordered["estimated_ordered"] += int(
            all(pool[a]["estimated"] <= pool[b]["estimated"] for a, b in zip(chosen, chosen[1:]))
        )
    path = root / "selected.jsonl.gz"
    with gzip.open(path.with_suffix(".tmp"), "wt", compresslevel=4) as f:
        for row in selected:
            f.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    path.with_suffix(".tmp").replace(path)
    elapsed = time.monotonic() - start
    result = dict(
        **config,
        charts=len(selected),
        candidates=len(options),
        rejected=sum(int(r["checks"].get("imperfect", False)) for r in candidates),
        checks=checks,
        ordered=ordered,
        planned=summary,
        sha256=sha(path.read_bytes()),
        elapsed=elapsed,
    )
    save(root / "frozen.json", result)
    print(
        track,
        len(selected),
        "rejected",
        result["rejected"],
        "planned",
        sum(summary.values()),
        ordered,
        checks,
        round(elapsed, 1),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--track", choices=["tap", "hold", "both"], default="both")
    p.add_argument("--where", choices=["fit", "dev"], default="dev")
    a = p.parse_args()
    for tr in ["hold", "tap"] if a.track == "both" else [a.track]:
        main(a.name, tr, a.where)
