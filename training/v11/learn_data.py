"""Build supervised data from proposed attacks on the 169 fitting suites only."""

import time
from collections import defaultdict

import numpy as np

from core import charts, require_run, save, sha

from arrange import schedule
from assessment import matches
from music_data import read_features
from v11 import ROOT
from v11.cache import cached, rows
from v11.hold_features import BEATS, build
from v11.meter import improve_grid


def labels(c, t, ends, valid):
    original = defaultdict(list)
    for a, p, e, q in c["notes"]:
        original[a].append(e)
    ts = np.array(list(original))
    # A single proposed event cannot acquire two neighbouring annotations.
    y = np.zeros((len(t), 6), dtype="f")
    y[:, 1] = -1
    paired = matches(ts, t, 15)
    for i, j in paired:
        a = ts[i]
        count = len(original[a])
        h = [e for e in original[a] if e]
        y[j, 5] = 1
        if h:
            e = max(h)
            d = np.where(valid[j], abs(ends[j] - e), 1e8)
            index = int(np.argmin(d))
            y[j, :5] = [
                1,
                index if d[index] <= 15 else -1,
                min(len(h), 4) - 1,
                count > len(h),
                min(count, 4) - 1,
            ]
    return y


def main():
    manifest = require_run()
    families = set(manifest["fit_groups"])
    cc = {
        c["id"]: c for c in charts() if c["track"] == "hold" and c["group"] in families and not c["val"]
    }
    fit = rows("hold", False)
    assert len(cc) == 507 and len(fit) == 169
    groups = sorted({r["family"] for r in fit}, key=lambda a: sha(("v11/inner/" + a).encode()))
    split = {name: i % 5 for i, name in enumerate(groups)}
    start = time.monotonic()
    data = []
    for j, r in enumerate(fit):
        sid = r["sid"]
        assert r["family"] in families and not r["val"]
        x = read_features(r["sha"])
        levels, pred, flux = cached(r)
        g = improve_grid(pred, flux)
        stop = int(300 * r["sec"])
        frames, times = schedule(pred, x, g, "hold", levels, stop)
        for s in range(3):
            t = times[s]
            target = cc[sid * 3 + s + 1]
            assert target["group"] == r["family"]
            f, pairs, ends, mask = build(pred, x, s, levels[s], g, frames[s], t, stop)
            y = labels(target, t, ends, mask)
            split_id = np.full((len(t),), split[r["family"]], np.int8)
            data.append((f, pairs.astype("f2"), mask, y, split_id, np.full(len(t), sid, np.int32)))
        if j % 40 == 0:
            print("sets", j + 1, "elapsed", round(time.monotonic() - start, 1), flush=True)
    arrays = {
        k: np.concatenate(a)
        for k, a in zip(["head", "pairs", "valid", "truth", "fold", "sid"], zip(*data))
    }
    print("arrays", [(k, v.shape) for k, v in arrays.items()])
    path = ROOT / "hold-proposals.npz"
    np.savez(path, **arrays)
    y = arrays["truth"]
    assert np.isfinite(arrays["pairs"]).all()
    detail = dict(
        boundary="v1 fit only",
        sets=len(fit),
        families=len(groups),
        folds=split,
        events=len(y),
        linked=int(y[:, 5].sum()),
        heads=int(y[:, 0].sum()),
        rankable=int((y[:, 1] >= 0).sum()),
        classes=BEATS.tolist(),
        sha256=sha(path.read_bytes()),
    )
    print("positive,rankable", detail["heads"], detail["rankable"], flush=True)
    save(ROOT / "hold-proposals.json", detail)


if __name__ == "__main__":
    main()
