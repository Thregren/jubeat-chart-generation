"""Transient cache of frozen, audio-only v1 outputs for the hold optimizer."""

import argparse
import json
import time

import numpy as np
import torch

from core import OUT, SEED, records, require_run, save, sha

from arrange import listen
from evaluate_music import read
from generate import read_models
from profiles import recommend
from runtime import start_torch
from v11 import ROOT


def rows(track, validation):
    records = json.loads((OUT / "audio_index.json").read_bytes())
    return [r for r in records.values() if r["track"] == track and r["val"] == validation]


def folder(track, validation):
    return ROOT / "cache" / (track + ("-development" if validation else "-fit"))


def prepare(track, validation, device, count):
    split = require_run()
    valid = rows(track, validation)
    families = set(split["valid_groups" if validation else "fit_groups"])
    assert all(r["family"] in families for r in valid)
    start_torch()
    torch.set_num_threads(3)
    d = folder(track, validation)
    d.mkdir(parents=True, exist_ok=True)
    checkpoint = OUT / track / "joint" / "best.pt"
    fingerprint = sha(checkpoint.read_bytes())
    assert fingerprint == json.loads((checkpoint.parent / "finished.json").read_bytes())["hash"]
    net, _ = read_models(track, device)
    audio = records()
    print("audio only", len(valid), track, validation, device, flush=True)
    meta = dict(
        weight=fingerprint,
        device=device,
        track=track,
        validation=validation,
        seed=SEED,
        order=[r["sid"] for r in valid],
    )
    path = d / "meta.json"
    if path.exists() and json.loads(path.read_text()) != meta:
        raise ValueError("cache manifest changed")
    save(path, meta)
    start = time.monotonic()
    for j, r in enumerate(valid[:count]):
        fn = d / f"{r['sid']}.npz"
        if fn.exists():
            continue
        x, flux = read(r)
        levels = recommend(track, audio[r["sid"]]["x"])[0][0]
        pred, _ = listen(net, x, levels)
        # Fit-time input. Store no raw recording or chart.
        tmp = d / (fn.stem + ".tmp.npz")
        np.savez(tmp, levels=levels, pred=pred.astype("f2"), flux=flux.astype("f"), sha=r["sha"])
        tmp.replace(fn)
        if j == 0 or (j + 1) % 25 == 0:
            print(j + 1, round(time.monotonic() - start, 1), flush=True)
    print("complete", round(time.monotonic() - start, 1))


def cached(r):
    with np.load(folder(r["track"], r["val"]) / f"{r['sid']}.npz") as src:
        assert str(src["sha"]) == r["sha"]
        return src["levels"].tolist(), src["pred"].astype("f"), src["flux"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--track", choices=["tap", "hold"], default="hold")
    p.add_argument("--validation", action="store_true")
    p.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    p.add_argument("--count", type=int, default=None)
    a = p.parse_args()
    prepare(a.track, a.validation, a.device, a.count)
