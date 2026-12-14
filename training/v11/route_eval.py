"""Decode on a specified partition. Reference charts are outside this process."""

import argparse
import gzip
import json
import time
from pathlib import Path

import torch

from core import OUT, SEED, save, sha

from generate import read_models
from runtime import start_torch
from v11 import ROOT
from v11.prepare_eval import plan_dir, read_plans
from v11.solver import batched, proposals


def source_hash():
    return {
        key: sha((Path(__file__).parent / (key + ".py")).read_bytes())
        for key in [
            "accents",
            "motifs",
            "phrases",
            "style",
            "solver",
            "route_eval",
            "decoder",
            "stream",
            "texture",
        ]
    }


def run(track, where, count, device, name, original_levels=False):
    if not name or Path(name).name != name or name == ".." or not 1 <= count <= 8:
        raise ValueError("invalid experiment name or candidate count")
    start_torch()
    torch.set_num_threads(3)
    base = read_plans(track, where, original_levels)
    outdir = ROOT / "layouts" / name / track
    outdir.mkdir(exist_ok=True, parents=True)
    info = dict(
        where=where,
        n=len(base),
        candidates=count,
        track=track,
        device=device,
        seed=SEED,
        source=source_hash(),
        checkpoint=sha((OUT / track / "joint/best.pt").read_bytes()),
        plan_index=sha((plan_dir(track, where, original_levels) / "verified.json").read_bytes()),
        style=sha((ROOT / "weights/phrases.json").read_bytes()),
    )
    if (outdir / "finished.json").is_file():
        old = json.loads((outdir / "finished.json").read_text())
        if old["config"] != info:
            raise ValueError("different source or configuration")
        if sha((outdir / "raw.jsonl.gz").read_bytes()) != old["digest"]:
            raise ValueError("damaged export")
        print("cached", track, name)
        return
    start = time.monotonic()
    _, model = read_models(track, device)
    options = []
    for i in range(0, len(base), 3):
        options.extend(proposals(base[i : i + 3], count))
    print(
        "ready",
        track,
        where,
        len(options),
        "device",
        device,
        round(time.monotonic() - start, 1),
        flush=True,
    )

    def progress(i, n):
        print(track, i, n, "elapsed", round(time.monotonic() - start, 1), flush=True)

    raw, debug = batched(options, model, callback=progress)
    # The verifier may perform purely geometric postprocessing without having
    # to re-run the GPU, using a digest of these local candidates.
    path = outdir / "raw.jsonl.gz"
    with gzip.open(path.with_suffix(".tmp"), "wt", compresslevel=4) as f:
        for p, c in zip(options, raw):
            minimal = {
                k: p[k]
                for k in (
                    "id",
                    "slot",
                    "level",
                    "track",
                    "candidate",
                    "times",
                    "counts",
                    "releases",
                    "grid",
                    "end",
                    "audio_sha256",
                    "regression",
                    "level_options",
                    "returns",
                    "replies",
                    "phrase_plan",
                )
            }
            f.write(
                json.dumps(dict(plan=minimal, chart=c), ensure_ascii=False, separators=(",", ":"))
                + "\n"
            )
    path.with_suffix(".tmp").replace(path)
    save(
        outdir / "finished.json",
        dict(config=info, digest=sha(path.read_bytes()), elapsed=time.monotonic() - start, debug=debug),
    )
    print("done", track, debug, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--track", choices=["tap", "hold", "both"], default="both")
    p.add_argument("--where", choices=["fit", "dev"], default="fit")
    p.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--name", required=True)
    p.add_argument("--v1-levels", action="store_true")
    a = p.parse_args()
    for track in ["hold", "tap"] if a.track == "both" else [a.track]:
        run(track, a.where, a.count, a.device, a.name, a.v1_levels)


if __name__ == "__main__":
    main()
