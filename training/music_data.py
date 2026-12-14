"""Shared-audio three-level tensors and causal layout chunks on the same 300 Hz clock."""

import json
from collections import Counter

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

from core import OUT, charts, log, require_run, save

from features import CACHE
from symbolic import DUR, MEM, SPAN, encode, tag_source
from transcribe import PITCH

FRAMES = 400
CHANNELS = 304
RATE = 50
LABELS = 20


def combine(f, pitch):
    """Frozen features only. No annotation, filenames or timing metadata."""
    d = len(f) - len(pitch)
    if abs(d) > 1:
        raise ValueError("pitch length")
    if d > 0:
        pitch = np.pad(pitch, ((0, d), (0, 0)), mode="edge")
    return np.concatenate([f, np.clip(pitch[: len(f)].astype("f") * 4, 0, 4)], axis=-1).astype("f2")


def read_features(digest):
    with np.load(CACHE / (digest + ".npz")) as d:
        f = d["f"]
    pitch = np.load(PITCH / (digest + ".npy"))
    return combine(f, pitch)


def indices(t):
    return (np.asarray(t) + 3) // 6


def blurred(v, sigma):
    w = gaussian_filter1d(v, sigma, mode="constant")
    return np.minimum(w * (sigma * np.sqrt(2 * np.pi)), 1.0)


def targets(c, tags, n):
    """Labels are aligned only after the audio front end has finished."""
    out = np.zeros((n, LABELS), "f")
    a = np.array(c["notes"])
    t, p, e, q = a.T
    ts, inv, k = np.unique(t, return_inverse=True, return_counts=True)
    frame = indices(ts)
    assert len(np.unique(frame)) == len(ts) and frame.max() < n
    out[:, 0] = 1
    out[frame, 1] = 1
    out[:, 2] = blurred(out[:, 1], 0.95)
    out[frame, 3] = k - 1
    out[frame, 4] = (ts - 6 * frame) / 3
    holds = np.bincount(inv, weights=(e > 0), minlength=len(frame))
    out[frame, 5] = holds > 0
    out[frame, 6] = np.maximum(0, holds - 1)
    if np.sum(holds) > 0:
        duration = np.zeros(len(ts), int)
        np.maximum.at(duration, inv, e - t)
        out[frame, 7] = np.argmin(abs(duration[:, None] - DUR), axis=1)
        rel = indices(e[e > 0])
        out[rel[rel < n], 8] = 1
        out[:, 8] = blurred(out[:, 8], 1.0)
    for i, name in enumerate(("beats", "bars"), 9):
        a = indices(c[name])
        out[a[a < n], i] = 1
        out[:, i] = blurred(out[:, i], 1.35)
    for t, tag in tags:
        out[(t + 3) // 6, 11 + tag] = 1
    out[:, 19] = np.clip(gaussian_filter1d(out[:, 1], 18) * 5, 0, 1)
    return out


def route_rows(c, tags):
    x, y, z, legal, t = encode(c, tags)
    rows = np.zeros((len(t), 178), "f2")
    rows[:, :144] = x
    rows[:, 144:151] = y
    rows[:, 151:159] = z
    rows[:, 159:175] = legal
    rows[:, 175:177] = 1
    rows[:, 177] = indices(t) % FRAMES
    return rows, indices(t) // FRAMES


def pack_route_clip(layouts, clip, num_extra, importance):
    """Preserve the preceding 8 keys and all earlier active holds, supervise each key once."""
    table = np.zeros((num_extra, 3, MEM + SPAN, 178), "f2")
    for s, (rows, blocks) in enumerate(layouts):
        a, b = np.searchsorted(blocks, [clip, clip + 1])
        for j, start in enumerate(range(a, b, SPAN)):
            lo = max(0, start - MEM)
            hi = min(start + SPAN, b)
            t = table[j, s, MEM - (start - lo) : MEM + (hi - start)]
            t[:] = rows[lo:hi]
            t[: start - lo, 175] = 0
            t[: start - lo, 177] = 0
            t[:, 176] = importance[s]
    return table


def build_targets(track):
    out = OUT / track / "tensors"
    out.mkdir(exist_ok=True, parents=True)
    rows = json.load(open(OUT / "audio_index.json"))
    ids = [int(sid) for sid, v in rows.items() if v["track"] == track]
    hits, db = tag_source()
    cs = list(charts())
    duplicates = Counter(
        c["sha"] for c in cs if c["track"] == track and not c["val"] and str(c["sid"]) in rows
    )
    sizes = {}
    for sid in ids:
        n = int(np.ceil(rows[str(sid)]["sec"] * RATE - 1e-6))
        m = (n + FRAMES - 1) // FRAMES
        sizes[sid] = (n, m)
    clips = sum(v[1] for v in sizes.values())

    def new(key, shape):
        return np.lib.format.open_memmap(out / (key + ".npy"), mode="w+", dtype=np.float16, shape=shape)

    labels = new("labels", (clips, 3, FRAMES, LABELS))
    metadata = []
    mapping = []
    expected, observed = 0, 0
    archive = out / "route.bin"
    log("audio_targets_start", track=track, songs=len(ids), clips=clips)
    with archive.open("wb") as f:
        offset = 0
        for j, sid in enumerate(ids):
            r = rows[str(sid)]
            batch = cs[3 * sid : 3 * sid + 3]
            assert all(
                c["sha"] == db[c["id"]] and c["group"] == r["family"] and c["track"] == track
                for c in batch
            )
            n, m = sizes[sid]
            y = np.zeros((3, m * FRAMES, LABELS), "f2")
            layouts = []
            importance = []
            per_clip = np.ones(m, np.int32)
            for s, c in enumerate(batch):
                tag = hits.get(c["id"], [])
                y[s, :n] = targets(c, tag, n)
                layout = route_rows(c, tag)
                layouts.append(layout)
                importance.append(1.0 / max(1, duplicates[c["sha"]]))
                expected += len(layout[0])
                per_clip = np.maximum(
                    per_clip, (np.bincount(layout[1], minlength=m) + SPAN - 1) // SPAN
                )
            labels[offset : offset + m] = y.reshape(3, m, FRAMES, LABELS).transpose(1, 0, 2, 3)
            for clip, k in enumerate(per_clip):
                table = pack_route_clip(layouts, clip, int(k), importance)
                observed += int(table[:, :, :, 175].sum())
                table.tofile(f)
                mapping.extend([[offset + clip, 1.0 / int(k)]] * int(k))
            metadata.append(
                dict(
                    sid=sid,
                    start=offset,
                    n=n,
                    m=m,
                    val=r["val"],
                    levels=r["levels"],
                    sha=r["sha"],
                    weight=importance,
                )
            )
            offset += m
            if j % 200 == 199:
                log("audio_targets", track=track, songs=j + 1, rows=len(mapping))
    assert expected == observed and offset == clips
    labels.flush()
    save(
        out / "index.json",
        dict(song=metadata, routes=mapping, clips=clips, keys=observed, frames=FRAMES),
    )
    log("audio_targets_done", track=track, clips=clips, joint=len(mapping), observed=observed)


class SuiteData:
    def __init__(self, track):
        root = OUT / track / "tensors"
        self.info = json.load(open(root / "index.json"))
        self.track = track
        info = self.info
        n = info["clips"]
        self.x = torch.zeros((n, FRAMES, CHANNELS), dtype=torch.float16)
        y = np.load(root / "labels.npy")
        self.y = torch.from_numpy(y)
        self.valid = np.zeros(n, bool)
        self.levels = torch.empty((n, 3), dtype=torch.float32)
        self.weights = torch.ones((n, 3), dtype=torch.float32)
        for i, s in enumerate(info["song"]):
            f = read_features(s["sha"])
            a = s["start"]
            b = a + s["m"]
            if abs(s["n"] - len(f)) > 1:
                raise ValueError("timebase mismatch")
            f = f[: s["n"]]
            self.x[a:b].view(-1, CHANNELS)[: len(f)].copy_(torch.from_numpy(f))
            self.valid[a:b] = s["val"]
            self.levels[a:b] = torch.tensor(s["levels"])
            self.weights[a:b] = torch.tensor(s["weight"])
            if i % 150 == 149:
                log("load_audio", track=track, songs=i + 1)
        self.route_map = np.asarray(info["routes"])
        self.route_ids = self.route_map[:, 0].astype(np.int64)
        self.route_scale = torch.from_numpy(self.route_map[:, 1].astype(np.float32))
        self.routes = None

    def load_routes(self):
        if self.routes is None:
            raw = np.fromfile(OUT / self.track / "tensors" / "route.bin", dtype="f2")
            self.routes = torch.from_numpy(raw.reshape(len(self.route_map), 3, MEM + SPAN, 178))

    def indices(self, valid, joint):
        return np.flatnonzero((self.valid[self.route_ids] if joint else self.valid) == valid)

    def batch(self, ids, joint, device):
        sel = torch.from_numpy(np.ascontiguousarray(ids))
        interval = torch.from_numpy(self.route_ids[ids]) if joint else sel

        def take(a, key=interval):
            return a.index_select(0, key).to(device).float()

        return (
            take(self.x),
            take(self.levels),
            take(self.y),
            take(self.weights),
            take(self.routes, sel) if joint else None,
            take(self.route_scale, sel) if joint else None,
        )


if __name__ == "__main__":
    require_run()
    for track in ("tap", "hold"):
        build_targets(track)
