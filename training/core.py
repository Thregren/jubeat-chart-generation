"""Shared inputs, training-only split, logs and lossless event format."""

import gzip
import hashlib
import json
import os
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
LOCAL = HERE / "local"
CFG = (
    json.loads((LOCAL / "run.json").read_text())
    if (LOCAL / "run.json").is_file()
    else dict(out=str(LOCAL / "result"), fold=0, seed=1412)
)
OUT = Path(os.environ.get("JUBEAT_V1_RUN", CFG["out"])).expanduser()
PATHS = (
    json.loads((BASE / "local_paths.json").read_text()) if (BASE / "local_paths.json").is_file() else {}
)
DATA = BASE / "techniques/local"
MAN = Path(PATHS.get("JUBEAT_MANIFEST", "local-missing-manifest"))
LIB = Path(PATHS.get("JUBEAT_LIBRARY", "local-missing-library"))
FOLD = CFG["fold"]
SEED = CFG["seed"]
SLOTS = ("BSC", "ADV", "EXT")
TAGS = ("knight", "four_h", "four_v", "lr_alt", "double_four", "weave4", "ring8", "ring12")
sys.path.insert(0, str(BASE / "techniques"))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fold(group):
    return int(sha(group.encode()), 16) % 5


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".writing." + str(os.getpid()))
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def log(stage, **data):
    row = dict(time=now(), stage=stage, **data)
    line = json.dumps(row, ensure_ascii=False, allow_nan=False)
    with (OUT / "progress.jsonl").open("a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def charts():
    with gzip.open(DATA / "charts.jsonl.gz", "rt") as f:
        for i, x in enumerate(f):
            c = json.loads(x)
            c.update(id=i + 1, sid=i // 3, val=fold(c["group"]) == FOLD)
            yield c


def records():
    return list(
        map(json.loads, (BASE / "research_20261214/acoustic_features.jsonl").read_text().splitlines())
    )


def events(chart):
    raw = []
    for k, ts in (("TEMPO", chart["tempo"]), ("MEASURE", chart["bars"]), ("HAKU", chart["beats"])):
        if k == "TEMPO":
            raw.extend((t, k, v) for t, v in ts)
        else:
            raw.extend((t, k, 0) for t in ts)
    for t, p, e, q in chart["notes"]:
        if e:
            if q == p or not (0 <= q < 16 and (p % 4 == q % 4 or p // 4 == q // 4) and e > t):
                raise ValueError("hold geometry")
            direction = (0 if q < p else 1) if p % 4 == q % 4 else (2 if q < p else 3)
            dist = abs(q - p) // 4 if p % 4 == q % 4 else abs(q - p)
            raw.append((t, "LONG", ((e - t) << 8) | (dist << 6) | (direction << 4) | p))
        else:
            raw.append((t, "PLAY", p))
    last = max(max(t, e) for t, p, e, q in chart["notes"])
    raw.append((max(chart.get("end", 0), last + 1, max(t for t, _, _ in raw)), "END", 0))
    rank = {k: i for i, k in enumerate(("TEMPO", "MEASURE", "HAKU", "LONG", "PLAY", "END"))}
    return dict(
        tick_hz=300,
        events=[
            dict(tick=t, command=k, value=v)
            for t, k, v in sorted(raw, key=lambda z: (z[0], rank[z[1]], z[2]))
        ],
    )


def sources():
    rows = defaultdict(list)
    for r in map(json.loads, MAN.open()):
        if r["status"] != "PROVISIONAL" or r["split"] != "train" or r.get("quarantine_reasons"):
            continue
        s = r["source"]
        if (s["platform"], s["layer"]) != ("arcade", "official") or s["kind"] not in (
            "release_package",
            "update_package",
        ):
            continue
        rows[(r["chart_sha256"], r["group_id"], r["difficulty_slot"], s["version"])].append(r)
    return rows


def song_row(c, idx):
    rows = idx[(c["sha"], c["group"], c["slot"], c["version"])]
    return next(
        r
        for r in rows
        if r["identity"] == c["identity"]
        and r["track"] == c["track"]
        and str(r["level"]) == str(c["level"])
    )


def safe_audio(path):
    p = Path(path).resolve()
    if not p.is_relative_to(LIB.resolve()) or {"自制谱", "音乐魔方"} & set(p.parts):
        raise ValueError("outside approved library")
    return p


def require_run():
    info = json.loads((OUT / "split.json").read_text())
    assert info["fold"] == FOLD and info["seed"] == SEED
    for file, digest in info["checksums"].items():
        assert sha((BASE / file).read_bytes()) == digest, file
    return info
