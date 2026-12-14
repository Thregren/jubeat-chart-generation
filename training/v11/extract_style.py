"""Cache compact global descriptors. Never read source audio from held-back partitions."""

import argparse
from pathlib import Path

import numpy as np

from core import records, require_run, save, sha

from music_data import read_features
from v11 import ROOT
from v11.song_features import character


def prepare(section):
    split = require_run()
    allowed = set(split["fit_groups" if section == "fit" else "valid_groups"])
    cache = ROOT / "character" / section
    cache.mkdir(parents=True, exist_ok=True)
    ids = sorted({r["sha"] for r in records() if r["match"] and r["group"] in allowed})
    rows = {}
    for j, key in enumerate(ids):
        f = read_features(key)
        rows[key] = character(f)
        if j % 150 == 0:
            print(section, j, len(ids), flush=True)
    path = cache / "data.npz"
    np.savez_compressed(path, **rows)
    meta = dict(
        split=section,
        count=len(ids),
        dim=len(rows[ids[0]]),
        sha=sha(path.read_bytes()),
        code=sha(Path(__file__).with_name("song_features.py").read_bytes()),
    )
    save(cache / "index.json", meta)
    print("cached", meta, flush=True)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--section", choices=["fit", "dev"], default="fit")
    prepare(arg.parse_args().section)
