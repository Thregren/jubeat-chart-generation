"""Audio-only plan preparation. Do not load reference charts in this stage."""

import argparse
import json
import time
from collections import Counter

import numpy as np

from core import OUT, SEED, records, require_run, save, sha

from arrange import listen
from evaluate_music import read
from generate import read_models
from runtime import start_torch
from v11 import ROOT
from v11.cache import rows
from v11.levels import recommend_levels
from v11.phrases import bar_links, links, select
from v11.planning import plan_suite
from v11.style import prior


def subset(track, where):
    rr = rows(track, where == "dev")
    if where == "fit":
        # Skip tracks reserved for a later listening session. Restrict
        # this exclusion to the optional tuning probe, never the benchmark.
        pending = ROOT / "待试听曲目.json"
        if pending.exists():
            excluded = {r["sha256"] for r in json.loads(pending.read_text())["tracks"]}
            rr = [r for r in rr if r["sha"] not in excluded]
        rr = sorted(rr, key=lambda r: sha(("v11-motion-" + r["family"]).encode()))[:28]
    return rr


def store(p, directory):
    obj = {k: v for k, v in p.items() if not isinstance(v, np.ndarray)}
    vals = {k: v for k, v in p.items() if isinstance(v, np.ndarray)}
    tmp = directory / f"{p['id']}.tmp.npz"
    np.savez(tmp, record=json.dumps(obj, allow_nan=False), **vals)
    tmp.replace(directory / f"{p['id']}.npz")


def fetch(directory, i):
    with np.load(directory / f"{i}.npz") as a:
        return dict(json.loads(str(a["record"])), **{k: a[k] for k in a.files if k != "record"})


def plan_dir(track, where, original_levels=False):
    return ROOT / ("plans5-base" if original_levels else "plans5") / where / track


def read_plans(track, where, original_levels=False):
    root = plan_dir(track, where, original_levels)
    meta = json.loads((root / "verified.json").read_text())
    if meta["order"] != [r["sid"] for r in subset(track, where)] or meta["source"] != source_signature(
        track
    ):
        raise ValueError("stale plan index")
    if meta["levels"] != rating_digest(track, original_levels):
        raise ValueError("rating model changed")
    if meta["digests"] != checksums(root, meta["order"]):
        raise ValueError("damaged plan cache")
    return [fetch(root, sid * 3 + i) for sid in meta["order"] for i in (1, 2, 3)]


def checksums(root, order):
    return [sha((root / f"{sid * 3 + i}.npz").read_bytes()) for sid in order for i in (1, 2, 3)]


def source_signature(track):
    from pathlib import Path

    names = ["planning", "phrases", "meter", "prepare_eval", "levels", "song_features"]
    if track == "hold":
        names += ["sustain", "hold_net", "hold_features", "cadence", "texture"]
    base = Path(__file__).parent
    return {k: sha((base / (k + ".py")).read_bytes()) for k in names}


def rating_digest(track, original_levels):
    if track == "tap" and not original_levels:
        return sha((ROOT / "weights/levels.joblib").read_bytes())
    return sha((OUT / track / "levels/policy.json").read_bytes())


def main(track, where, device, original_levels=False):
    split = require_run()
    rr = subset(track, where)
    assert all(r["family"] in split["valid_groups" if where == "dev" else "fit_groups"] for r in rr)
    directory = plan_dir(track, where, original_levels)
    directory.mkdir(exist_ok=True, parents=True)
    start_torch()
    net, _ = read_models(track, device)
    fingerprint = sha((OUT / track / "joint/best.pt").read_bytes())
    assert fingerprint == json.loads((OUT / track / "joint/finished.json").read_text())["hash"]
    meta = dict(
        weight=fingerprint,
        seed=SEED,
        device=device,
        track=track,
        partition=where,
        order=[r["sid"] for r in rr],
        source=source_signature(track),
        levels=rating_digest(track, original_levels),
    )
    if track == "hold":
        meta["sustain"] = sha((ROOT / "weights/sustain.pt").read_bytes())
    old = directory / "configuration.json"
    if old.exists() and json.loads(old.read_bytes()) != meta:
        raise ValueError("incompatible run. Use a new plan directory.")
    save(old, meta)
    audio = records()
    start = time.monotonic()
    agg = Counter()
    for j, r in enumerate(rr):
        sid = r["sid"]
        if all((directory / f"{sid * 3 + s}.npz").is_file() for s in (1, 2, 3)):
            continue
        x, flux = read(r)
        levels, raw, _ = recommend_levels(track, audio[sid]["x"], x, original=original_levels)
        pred, ctx = listen(net, x, levels[0])
        ps = plan_suite(
            pred, ctx, x, flux, levels[0], track, int(r["sha"][:7], 16), int(r["sec"] * 300)
        )
        for s, p in enumerate(ps):
            p.update(
                regression=raw,
                level_options=levels,
                noise_id=p["id"],
                id=3 * sid + s + 1,
                audio_sha256=r["sha"],
                link_pool=links(p, x),
                bar_pool=bar_links(p, x),
            )
            store(p, directory)
            pairs, mask = select(p, prior(p), np.random.default_rng(0))
            agg["events"] += len(mask)
            agg["reply"] += int(mask.sum())
            agg["pairs"] += len(pairs)
            agg["windows"] += sum(n - 7 for i, k, n, score in pairs)
        if (j + 1) % 20 == 0:
            print(track, j + 1, round(time.monotonic() - start, 1), flush=True)
    save(directory / "verified.json", dict(meta, digests=checksums(directory, meta["order"])))
    print(track, where, "done", len(rr), round(time.monotonic() - start, 1), agg, flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--track", choices=["tap", "hold", "both"], default="both")
    args.add_argument("--where", choices=["fit", "dev"], default="fit")
    args.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    args.add_argument("--v1-levels", action="store_true")
    a = args.parse_args()
    for track in ["hold", "tap"] if a.track == "both" else [a.track]:
        main(track, a.where, a.device, a.v1_levels)
