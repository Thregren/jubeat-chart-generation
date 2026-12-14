"""Freeze this experiment and fit the small level and conditional-frequency baselines."""

import json
import os
import platform
import subprocess
import sys
from collections import Counter, defaultdict

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from core import (
    BASE,
    DATA,
    FOLD,
    MAN,
    OUT,
    SEED,
    SLOTS,
    charts,
    events,
    fold,
    log,
    now,
    records,
    require_run,
    save,
    sha,
    song_row,
    sources,
)

from prepare import decode


def revision():
    # A source archive can be used without Git, including inside another checkout.
    if not (BASE / ".git").exists():
        return None
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=BASE, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def freeze():
    if not OUT.parent.is_dir() or not OUT.is_absolute():
        raise RuntimeError("Run parent must exist")
    OUT.mkdir(exist_ok=True)
    if (OUT / "split.json").exists():
        return require_run()
    log("audit_start", pid=os.getpid())
    cs = list(charts())
    rec = records()
    idx = sources()
    assert len(cs) == 3 * len(rec) == 3429
    assert sha(MAN.read_bytes()) == json.loads((DATA / "source.json").read_text())["manifest_sha256"]
    keys = ("group_id", "identity", "chart_sha256", "canonical_notes_sha256", "audio_sha256")
    locked = {key: set() for key in keys}
    for r in map(json.loads, MAN.open()):
        if r["split"] != "train" and r["status"] == "PROVISIONAL":
            for k in keys:
                if r.get(k):
                    locked[k].add(r[k])
    masks = {key: defaultdict(set) for key in keys}
    tracks = defaultdict(Counter)
    groups = defaultdict(set)
    seen = set()
    for c in cs:
        r = song_row(c, idx)
        a = rec[c["sid"]]
        assert c["group"] == a["group"] and c["track"] == a["track"]
        assert c["slot"] == SLOTS[(c["id"] - 1) % 3]
        assert float(c["level"]) == a["levels"][(c["id"] - 1) % 3]
        assert not a["match"] or r["audio_sha256"] == a["sha"]
        for k in keys:
            assert r[k] and r[k] not in locked[k], k
            masks[k][r[k]].add(c["val"])
        d = decode(events(c))
        for k in ("track", "notes", "tempo", "bars", "beats"):
            assert d[k] == c[k], (c["id"], k)
        counts = tracks[c["track"] + "_" + ("valid" if c["val"] else "fit")]
        counts["charts"] += 1
        counts["audio_sets"] += int(a["match"] and c["slot"] == "EXT")
        counts["duplicate_events"] += int(c["sha"] in seen)
        seen.add(c["sha"])
        groups[c["val"]].add(c["group"])
    assert all(len(s) == 1 for data in masks.values() for s in data.values())
    assert not groups[False] & groups[True]
    names = [
        "techniques/local/charts.jsonl.gz",
        "research_20261214/acoustic_features.jsonl",
        "techniques/results/catalog.json",
    ]
    info = dict(
        version="v1",
        start=now(),
        seed=SEED,
        fold=FOLD,
        tracks=tracks,
        fit_groups=sorted(groups[False]),
        valid_groups=sorted(groups[True]),
        source_sha=sha(MAN.read_bytes()),
        checksums={f: sha((BASE / f).read_bytes()) for f in names},
        code_git=revision(),
        packages=subprocess.check_output(
            [sys.executable, "-m", "pip", "freeze"], text=True
        ).splitlines(),
        python=sys.version,
        platform=platform.platform(),
        checks=list(keys),
        roundtrip_charts=len(cs),
        restriction="provisional train only, internal fold 0 for development",
    )
    save(OUT / "split.json", info)
    log(
        "audit_ok",
        roundtrip=len(cs),
        fit_families=len(groups[False]),
        valid_families=len(groups[True]),
        counts=tracks,
    )
    return info


def levels(track):
    arr = [r for r in records() if r["match"] and r["track"] == track]
    x = np.array([r["x"] for r in arr], np.float32)
    y = np.array([r["levels"] for r in arr], np.float32)
    train = np.array([fold(r["group"]) != FOLD for r in arr])
    model = ExtraTreesRegressor(n_estimators=180, min_samples_leaf=7, n_jobs=4, random_state=SEED)
    model.fit(x[train], y[train])
    pred = model.predict(x[~train])
    e = np.abs(pred - y[~train])
    base = np.abs(np.median(y[train], axis=0) - y[~train])
    d = OUT / track / "levels"
    d.mkdir(exist_ok=True, parents=True)
    joblib.dump(model, d / "model.joblib", compress=3)
    result = dict(
        train=int(sum(train)),
        valid=len(e),
        mae=float(e.mean()),
        mae_by_slot=e.mean(0).tolist(),
        median_mae=float(base.mean()),
        all_within_one=float((e.max(1) <= 1).mean()),
        median_all_within_one=float((base.max(1) <= 1).mean()),
    )
    save(d / "metrics.json", result)
    save(d / "joint_prior.json", dict(levels=y[train].tolist(), feature_count=x.shape[1]))
    log("level_model", track=track, **result)


if __name__ == "__main__":
    freeze()
    for tr in ("tap", "hold"):
        levels(tr)
