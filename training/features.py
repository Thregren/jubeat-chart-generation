"""50 Hz time-local acoustic front end. No timing, BPM or levels read from the charts."""

import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import fft
from scipy.ndimage import uniform_filter1d

from core import OUT, charts, log, records, require_run, safe_audio, save, sha, song_row, sources

FEATURE_ID = "v1-f16-mel64-f32-sub16-chroma12-env4-50hz"
CACHE = OUT / "features" / FEATURE_ID


def wave(raw, sr=16000):
    b = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-threads",
            "1",
            "-i",
            "pipe:0",
            "-ac",
            "1",
            "-ar",
            str(sr),
            "-f",
            "f32le",
            "pipe:1",
        ],
        input=raw,
        capture_output=True,
        check=True,
    )
    x = np.frombuffer(b.stdout, dtype="<f4")
    if len(x) < sr or not np.isfinite(x).all() or np.max(np.abs(x)) < 1e-6:
        raise ValueError("bad audio")
    return x


@lru_cache(None)
def filters():
    hz = np.arange(513) * 16000 / 1024
    centers = 700 * np.expm1(np.linspace(np.log1p(30 / 700), np.log1p(7940 / 700), 66))
    m = np.maximum(
        0,
        np.minimum(
            (hz[:, None] - centers[:-2]) / (centers[1:-1] - centers[:-2]),
            (centers[2:] - hz[:, None]) / (centers[2:] - centers[1:-1]),
        ),
    )
    basis = (m / np.maximum(1e-5, m.sum(0))).astype("f")
    chroma = np.zeros((len(hz), 12), "f")
    for i in np.where((hz > 60) & (hz < 2300))[0]:
        pitch = 69 + 12 * np.log2(hz[i] / 440)
        w = pitch % 1
        chroma[i, int(pitch) % 12] = 1 - w
        chroma[i, (int(pitch) + 1) % 12] = w
    return basis, chroma


def z(a, dim=0, floor=0.015):
    return np.clip(
        (a - a.mean(axis=dim, keepdims=True)) / np.maximum(a.std(axis=dim, keepdims=True), floor), -5, 5
    )


def acoustic(x):
    m, chrom = filters()
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, (512, 511)), 1024)[::160]
    s = np.abs(fft.rfft(frames * np.hanning(1024).astype("f"), axis=-1, workers=1))
    s /= np.percentile(s.max(1), 95) + 1e-6
    log = np.log1p(250 * (s @ m))
    rise = np.maximum(0, np.diff(log, axis=0, prepend=log[:1]))
    flux = rise.mean(1)
    if len(s) % 2:
        rise = np.concatenate([rise, rise[-1:]])
    fine = rise.reshape(-1, 2, 8, 8).mean(-1).reshape(-1, 16)
    r2 = rise.reshape(-1, 2, 32, 2).mean(-1).max(1)
    pitch = z(np.log1p(100 * (s[::2] @ chrom)), dim=1)
    power = log[::2].mean(1)
    strength = np.maximum.reduce([fine.mean(1), r2.mean(1)])
    env = np.stack(
        [power, uniform_filter1d(power, 50), strength, strength - uniform_filter1d(strength, 16)],
        axis=-1,
    )
    f = np.concatenate([z(log[::2]), z(r2), z(fine), pitch, z(env)], axis=1)
    assert f.shape[1] == 128 and np.isfinite(f).all()
    return f.astype("f2"), flux.astype("f")


def song_index():
    idx = sources()
    cs = [c for c in charts() if c["slot"] == "EXT"]
    valid = {}
    for c, a in zip(cs, records(), strict=True):
        if not a["match"]:
            continue
        r = song_row(c, idx)
        assert r["audio_sha256"] == a["sha"] and c["group"] == a["group"]
        valid[c["sid"]] = dict(
            sha=a["sha"],
            path=r["audio_path"],
            sec=r["audio_probe"]["duration"],
            sid=c["sid"],
            track=c["track"],
            val=c["val"],
            family=c["group"],
            levels=a["levels"],
            end=max(max(n[0], n[2]) for n in c["notes"]),
        )
    return valid


def extract(row):
    key = row["sha"]
    dest = CACHE / (key + ".npz")
    try:
        if dest.exists():
            with np.load(dest) as d:
                if d["f"].shape[1] == 128 and abs(float(d["sec"]) - row["sec"]) < 0.3:
                    return dict(sha=key, frames=len(d["f"]), cached=True)
        raw = safe_audio(row["path"]).read_bytes()
        if sha(raw) != key:
            raise ValueError("audio changed")
        x = wave(raw)
        if abs(len(x) / 16000 - row["sec"]) > 0.3:
            raise ValueError("duration changed")
        f, flux = acoustic(x)
        tmp = dest.with_suffix(".tmp")
        with tmp.open("wb") as stream:
            np.savez(stream, f=f, flux=flux, sec=len(x) / 16000)
        tmp.replace(dest)
        return dict(sha=key, frames=len(f), cached=False)
    except Exception as e:
        return dict(sha=key, error=str(e)[:180])


def prepare():
    require_run()
    CACHE.mkdir(parents=True, exist_ok=True)
    entries = song_index()
    jobs = {r["sha"]: r for r in entries.values()}
    save(OUT / "audio_index.json", entries)
    log("features_start", sets=len(entries), recordings=len(jobs), pid=os.getpid())
    assert len(jobs) == 1091
    results = []
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i, item in enumerate(pool.map(extract, jobs.values()), 1):
            results.append(item)
            if "error" in item:
                log("audio_issue", **item)
            if i in (1, 8) or i % 50 == 0:
                log("features", done=i, n=len(jobs), elapsed=round(time.perf_counter() - started, 1))
    errors = [r for r in results if "error" in r]
    save(
        OUT / "audio_cache_audit.json",
        dict(
            config=FEATURE_ID,
            source_sha=sha(Path(__file__).read_bytes()),
            errors=errors,
            recordings=len(jobs),
            frames=sum(r.get("frames", 0) for r in results),
            late=[sid for sid, r in entries.items() if r["end"] > r["sec"] * 300],
        ),
    )
    log(
        "features_done",
        n=len(jobs),
        errors=len(errors),
        elapsed=round(time.perf_counter() - started, 2),
    )
    if errors:
        raise RuntimeError("Audio caching errors, see audit file")


if __name__ == "__main__":
    prepare()
