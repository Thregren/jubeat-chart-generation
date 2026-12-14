"""Test a local bundle from a fresh directory with synthetic and internal audio."""

import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from core import LOCAL, OUT, SLOTS

from assessment import playback_checks
from make_review import annotations
from package_v1 import verify
from prepare import decode


def read(f):
    return json.loads(f.read_text())


def main():
    here = LOCAL
    root = here / "v1-inference"
    checks = verify(root)
    idx = read(OUT / "audio_index.json")
    report = {}
    with tempfile.TemporaryDirectory(dir=here) as tmp:
        base = Path(tmp)
        # A new recording of pitched accents and a changing bass line, unrelated to the archive.
        sr = 22050
        x = np.zeros(sr * 32)
        rng = np.random.default_rng(1412)
        for j in range(60):
            off = sr // 2 * (j + 1)
            t = np.arange(sr // 2) / sr
            f = 146.83 * 2 ** ([0, 3, 7, 10, 12, 7, 3, 2][j % 8] / 12)
            v = np.sin(t * 2 * np.pi * f) + 0.3 * np.cos(t * 4 * np.pi * f)
            x[off : off + len(t)] += v * np.exp(-t * (2 + j % 4)) + 0.2 * rng.normal(
                size=len(t)
            ) * np.exp(-25 * t)
        song = base / "原创测试节奏.wav"
        wavfile.write(song, sr, (x * 13500).astype("int16"))
        for name, track, args in [
            ("new-tap", "tap", ["--direction", "casual", "--technique", "knight"]),
            ("new-hold", "hold", ["--levels", "3", "6", "9.3", "--technique", "ring8"]),
            ("known-tap", "tap", []),
            ("known-hold", "hold", []),
        ]:
            source = song
            if name.startswith("known"):
                sid = read(OUT / track / "validation_v1/picked_autonomous.json")["examples"][0]
                source = Path(idx[str(sid)]["path"])
            output = base / name
            env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "JUBEAT_V1_RUN")}
            cmd = [
                sys.executable,
                "-B",
                str(root / "training/generate.py"),
                str(source),
                str(output),
                "--track",
                track,
                "--device",
                "cpu",
                *args,
            ]
            proc = subprocess.run(cmd, cwd=base, env=env, text=True, capture_output=True)
            if proc.returncode:
                raise RuntimeError(proc.stderr)
            meta = read(output / "set.json")
            assert json.loads(proc.stdout) == meta
            for s, v in zip(SLOTS, meta["charts"], strict=True):
                value = read(output / (s + ".events.json"))
                c = decode(value)
                assert c["track"] == track
                playback_checks(dict(c, end=value["events"][-1]["tick"]))
                assert len(c["notes"]) == v["heads"]
                assert sum(e > 0 for t, p, e, q in c["notes"]) == v["longs"]
                assert v["slot"] == s and (v["longs"] > 0) == (track == "hold")
                assert Counter(k for _, k, _ in annotations(c)) == Counter(v["techniques"])
            if name == "new-hold":
                assert meta["chosen_levels"] == [3.0, 6.0, 9.3]
            if name.startswith("known"):
                expected = read(
                    OUT / track / "validation_v1/picked_auto" / f"sample_{sid:04d}" / "set.json"
                )
                assert (
                    meta["audio_sha256"] == expected["audio_sha256"]
                    and meta["chosen_levels"] == expected["chosen_levels"]
                )
            report[name] = {
                "levels": meta["chosen_levels"],
                "heads": [v["heads"] for v in meta["charts"]],
                "longs": [v["longs"] for v in meta["charts"]],
                "technique": [
                    v["techniques"].get(meta["technique_preference"]) for v in meta["charts"]
                ],
            }
            print(name, report[name], flush=True)
    assert checks == verify(root)
    (here / "独立推理复核.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
