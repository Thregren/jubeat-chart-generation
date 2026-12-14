"""Frozen Spotify Basic Pitch activations on a sample-anchored 50 Hz time axis."""

import json
import os
import sys
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import local

import numpy as np

from core import LOCAL, OUT, log, require_run, safe_audio, save, sha

from features import wave

DIGEST = "2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec"
PITCH = OUT / "features" / ("pitch_v1_" + DIGEST[:16])
WORK = local()


def session():
    if not hasattr(WORK, "session"):
        sys.path.insert(0, str(LOCAL / "vendor"))
        import onnxruntime as ort

        src = next((LOCAL / "wheels").glob("basic_pitch-0.4.0-*.whl"))
        with zipfile.ZipFile(src) as f:
            raw = f.read("basic_pitch/saved_models/icassp_2022/nmp.onnx")
        assert sha(raw) == DIGEST
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        WORK.session = ort.InferenceSession(
            raw, sess_options=options, providers=["CPUExecutionProvider"]
        )
    return WORK.session


def pitch(x, n):
    # 172 estimates at 256-sample spacing. Crop both edges, step by exactly 142 hops
    # so rounding 43844 samples to output frames cannot accumulate drift over a song.
    sr = 22050
    hop = 256
    step = 142 * hop
    padded = np.pad(x, (15 * hop, 43844 + step))
    view = np.lib.stride_tricks.sliding_window_view(padded, 43844)[::step]
    outputs = []
    run = session()
    for start in range(0, len(view), 8):
        batch = np.ascontiguousarray(view[start : start + 8, :, None], dtype="f")
        note, onset = run.run(
            ["StatefulPartitionedCall:1", "StatefulPartitionedCall:2"],
            {"serving_default_input_2:0": batch},
        )
        outputs.append(
            np.concatenate([note[:, 15:-15, :], onset[:, 15:-15, :]], axis=-1).reshape(-1, 176)
        )
    data = np.concatenate(outputs)
    i = np.arange(n) * sr / 50 / hop
    base = np.floor(i).astype(int)
    r = (i - base).astype("f")[:, None]
    y = data[base] * (1 - r) + data[base + 1] * r
    if not np.isfinite(y).all() or y.shape != (n, 176):
        raise ValueError("transcription data")
    return y.astype("f2")


def process(row):
    try:
        key = row["sha"]
        dest = PITCH / (key + ".npy")
        n = int(np.ceil(row["sec"] * 50 - 1e-6))
        if dest.exists():
            y = np.load(dest, mmap_mode="r")
            if abs(len(y) - n) <= 1 and y.shape[1] == 176:
                return "cached"
        raw = safe_audio(row["path"]).read_bytes()
        if sha(raw) != key:
            raise ValueError("file changed")
        x = wave(raw, 22050)
        y = pitch(x, n)
        tmp = dest.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.save(f, y)
        tmp.replace(dest)
        return "ok"
    except Exception as e:
        log("pitch_error", sha=row["sha"], detail=str(e)[:280])
        return "fail"


def main():
    require_run()
    session()
    PITCH.mkdir(exist_ok=True, parents=True)
    entries = json.load(open(OUT / "audio_index.json"))
    jobs = {r["sha"]: r for r in entries.values()}
    started = time.monotonic()
    log("pitch_start", recordings=len(jobs), pid=os.getpid(), model_sha=DIGEST)
    counts = Counter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i, status in enumerate(pool.map(process, jobs.values()), 1):
            counts[status] += 1
            if i in (1, 5, 10) or i % 50 == 0:
                log(
                    "pitch_progress",
                    done=i,
                    total=len(jobs),
                    counts=counts,
                    seconds=round(time.monotonic() - started, 1),
                )
            if counts["fail"] > 3:
                pool.shutdown(wait=False, cancel_futures=True)
                raise RuntimeError("multiple transcription errors")
    assert counts["fail"] == 0
    save(
        OUT / "pitch_audit.json",
        dict(
            model="Spotify Basic Pitch 0.4.0",
            model_sha=DIGEST,
            decoder="onnxruntime 1.23.2 CPU",
            sample_rate=22050,
            feature_hz=50,
            shape=176,
            code=sha(Path(__file__).read_bytes()),
            counts=counts,
            source="https://github.com/spotify/basic-pitch",
        ),
    )
    log("pitch_done", counts=counts, seconds=round(time.monotonic() - started, 1))


if __name__ == "__main__":
    main()
