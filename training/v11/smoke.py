"""Exercise the actual ZIP in isolation using only a temporary synthesized waveform."""

import json
import os
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from core import SLOTS, save, sha

from assessment import playback_checks
from package_v1 import file_index, verify
from prepare import decode
from rules import Chart
from v11 import ROOT, VERSION
from v11.ergonomics import contacts
from v11.generate import CONTROLS
from v11.package import ARCHIVE, BUNDLE
from v11.quality import arrow_stats


def waveform(path):
    sr = 22050
    x = np.zeros(sr * 32)
    rng = np.random.default_rng(1412)
    for j in range(60):
        off = sr // 2 * (j + 1)
        t = np.arange(sr // 2) / sr
        f = 146.83 * 2 ** ([0, 3, 7, 10, 12, 7, 3, 2][j % 8] / 12)
        v = np.sin(t * 2 * np.pi * f) + 0.3 * np.cos(t * 4 * np.pi * f)
        x[off : off + len(t)] += v * np.exp(-t * (2 + j % 4)) + 0.2 * rng.normal(size=len(t)) * np.exp(
            -25 * t
        )
    wavfile.write(path, sr, (x * 13500).astype("int16"))


def verify_set(folder, digest, track, version=VERSION):
    m = json.loads((folder / "set.json").read_text())
    if m["version"] != version or m["audio_sha256"] != digest or m["track"] != track:
        raise ValueError("wrong input")
    result = []
    for s, c, detail in zip(SLOTS, m["charts"], m["motion_details"], strict=True):
        raw = json.loads((folder / (s + ".events.json")).read_text())
        obj = dict(decode(raw), end=32 * 300)
        playback_checks(obj)
        risk = contacts(obj["notes"])
        if risk["unresolved"] or risk["equal_release"]:
            raise ValueError("static conflict")
        if (c["longs"] > 0) != (track == "hold") or c["slot"] != s or len(obj["notes"]) != c["heads"]:
            raise ValueError("track mismatch")
        if obj["track"] != track or arrow_stats(obj["notes"])["tip_blocked"]:
            raise ValueError("blocked tip")
        motions = Counter(k for k, *rest in Chart(obj).detect() if k in CONTROLS)
        if motions != Counter(detail["observed"]):
            raise ValueError("motion summary does not match exported events")
        if detail["requested"] and not motions[detail["requested"]]:
            raise ValueError("missing strict preference")
        result.append(
            dict(
                slot=s,
                level=c["target"],
                holds=c["longs"],
                heads=c["heads"],
                requested=detail["requested"],
            )
        )
    return result


def main():
    report = {}
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("JUBEAT_V1_RUN", "PYTHONPATH", "PYTHONHOME", "JUBEAT_MANIFEST", "JUBEAT_LIBRARY")
    }
    with tempfile.TemporaryDirectory(prefix="jubeat-offline-") as tmp:
        root = Path(tmp)
        with zipfile.ZipFile(ARCHIVE) as z:
            z.extractall(root)
        dist = root / BUNDLE.name
        expected = verify(dist)
        source = root / "原创测试音频.wav"
        waveform(source)
        digest = sha(source.read_bytes())

        def run(out, *args, fail=False):
            # The project's system-site-packages environment supplies scipy
            # and numpy. Only remove access to external data and model paths.
            cmd = [sys.executable, "-B", "-m", "v11.generate", str(source), str(out), *args]
            p = subprocess.run(
                cmd, cwd=dist / "training", env=env, text=True, capture_output=True, timeout=120
            )
            if not fail and p.returncode:
                raise RuntimeError(p.stderr)
            if fail and (p.returncode == 0 or "error:" not in p.stderr):
                raise ValueError("no refusal")
            return p

        directed = [
            "--track",
            "both",
            "--levels",
            "3",
            "6",
            "9.3",
            "--technique",
            "BSC=rect",
            "--technique",
            "ADV=knight",
            "--technique",
            "EXT=arrow_opposite",
            "--require-technique",
        ]
        for i in range(2):
            out = root / f"test {i}"
            run(out, *directed)
            data = {tr: verify_set(out / tr, digest, tr) for tr in ("tap", "hold")}
            if i == 0:
                fingerprint = file_index(out)
                report["directed"] = data
            elif file_index(out) != fingerprint:
                raise ValueError("seed mismatch")
            run(out, *directed, fail=True)
            if file_index(out) != fingerprint:
                raise ValueError("overwrote existing output")
        print("repeated suite", report["directed"], flush=True)
        report.update(identical=True, no_overwrite=True)
        for policy in ("casual", "auto", "challenge"):
            folder = root / policy
            run(folder, "--track", "both", "--direction", policy)
            report[policy] = {tr: verify_set(folder / tr, digest, tr) for tr in ("tap", "hold")}
            print(
                policy,
                {tr: [c["level"] for c in result] for tr, result in report[policy].items()},
                flush=True,
            )
        for track in ("tap", "hold"):
            levels = [[t["level"] for t in report[p][track]] for p in ("casual", "auto", "challenge")]
            if np.min(np.diff(levels, axis=0)) < 0:
                raise ValueError("direction reversed")
        bad = root / "rejected"
        run(bad, "--track", "both", "--levels", "5", "3", "6", fail=True)
        if bad.exists():
            raise ValueError("partial export")
        if verify(dist) != expected:
            raise ValueError("modified bundle")
        report.update(files=len(expected["files"]), archive_sha=sha(ARCHIVE.read_bytes()))
        save(ROOT / "offline-check.json", report)
    print("OK")


if __name__ == "__main__":
    main()
