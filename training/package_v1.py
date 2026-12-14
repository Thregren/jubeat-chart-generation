"""Assemble a local inference-only copy without music, chart files or path configuration."""

import argparse
import json
import os
import shutil
import zipfile
from pathlib import Path

from core import BASE, HERE, LOCAL, OUT, SEED, now, require_run, save, sha

MODULES = (
    "core",
    "arrange",
    "assessment",
    "descriptors",
    "difficulty",
    "evaluate_route",
    "features",
    "generate",
    "music_data",
    "networks",
    "phrase_control",
    "profiles",
    "rhythm",
    "routing",
    "runtime",
    "symbolic",
    "transcribe",
)
TOOLS = ("compound", "geometry", "prepare", "rules")
LEVELS = ("check.joblib", "model.joblib", "profiles.json", "policy.json", "leaf_index.npz")
JOBS = {
    "tap": {"layout": 30, "techniques": 20, "music": 20, "joint": 10},
    "hold": {"hold_layout": 30, "music": 20, "joint": 10},
}


def read(path):
    return json.loads(path.read_text())


def verify_models(root=OUT):
    import torch

    details = {}
    for track, stages in JOBS.items():
        item = {}
        for stage, n in stages.items():
            d = root / track / stage
            done = read(d / "finished.json")
            best = d / "best.pt"
            vs = read(d / "run_manifest.json")["config"]
            if done["hash"] != sha(best.read_bytes()):
                raise ValueError("checkpoint hash mismatch")
            ck = torch.load(best, map_location="cpu", weights_only=True)
            rows = [json.loads(line) for line in (d / "metrics.jsonl").read_text().splitlines()]
            if vs["epochs"] != n or [r["epoch"] for r in rows] != list(range(1, n + 1)):
                raise ValueError("incomplete epochs")
            if ck["epoch"] != done.get("epoch", done.get("best_epoch")):
                raise ValueError("checkpoint epoch mismatch")
            if ck["metrics"] != done["best"]:
                raise ValueError("metrics mismatch")
            if stage == "joint" and (ck["track"] != track or not {"route", "music"}.issubset(ck)):
                raise ValueError("missing joint model")
            for k in ("music", "route", "state"):
                if k not in ck or not isinstance(ck[k], dict):
                    continue
                if any(
                    not torch.isfinite(t).all().item() for t in ck[k].values() if torch.is_tensor(t)
                ):
                    raise ValueError("non-finite weights")
            item[stage] = dict(
                epochs=n,
                best_epoch=ck["epoch"],
                sha256=done["hash"],
                finished=done.get("time", done.get("end")),
            )
        details[track] = item
    return details


def file_index(root):
    return {
        str(f.relative_to(root)): sha(f.read_bytes())
        for f in sorted(root.rglob("*"))
        if f.is_file()
        and f != root / "manifest.json"
        and f.name != ".DS_Store"
        and "__pycache__" not in f.parts
    }


def verify(root):
    meta = read(root / "manifest.json")
    if file_index(root) != meta["files"]:
        raise ValueError("bundle checksum or file list mismatch")
    for track in JOBS:
        path = root / "training/local/result" / track / "joint/best.pt"
        if sha(path.read_bytes()) != meta["checkpoints"][track]["joint"]["sha256"]:
            raise ValueError("wrong joint checkpoint")
    return meta


def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not src.is_file() or src.is_symlink():
        raise ValueError(src)
    shutil.copyfile(src, dst)


def assemble(folder):
    from transcribe import DIGEST

    if folder.exists():
        raise FileExistsError(folder)
    split = require_run()
    details = verify_models()
    root = folder.with_name(folder.name + ".partial-" + str(os.getpid()))
    root.mkdir(parents=True)
    inner = root / "training/local"
    for k in MODULES:
        copy(HERE / (k + ".py"), root / "training" / (k + ".py"))
    for k in TOOLS:
        copy(BASE / "techniques" / (k + ".py"), root / "techniques" / (k + ".py"))
    copy(HERE / "requirements.txt", root / "requirements.txt")
    copy(HERE / "USAGE.md", root / "使用说明.md")
    wh = next((LOCAL / "wheels").glob("basic_pitch-0.4.0-*.whl"))
    with zipfile.ZipFile(wh) as z:
        if sha(z.read("basic_pitch/saved_models/icassp_2022/nmp.onnx")) != DIGEST:
            raise ValueError("transcription digest")
    copy(wh, inner / "wheels" / wh.name)
    for p in (LOCAL / "vendor").rglob("*"):
        rel = p.relative_to(LOCAL / "vendor")
        if not p.is_file() or rel.parts[0] == "bin" or "__pycache__" in rel.parts:
            continue
        if p.name in (".DS_Store", "direct_url.json") or p.suffix in (".pth", ".pyc"):
            continue
        copy(p, inner / "vendor" / rel)
    for tr in JOBS:
        for item in LEVELS:
            copy(OUT / tr / "levels" / item, inner / "result" / tr / "levels" / item)
        copy(OUT / tr / "joint" / "best.pt", inner / "result" / tr / "joint" / "best.pt")
    inventory = file_index(root)
    save(
        root / "manifest.json",
        dict(
            version="v1-experimental",
            assembled=now(),
            platform=split["platform"],
            python=split["python"].split()[0],
            seed=SEED,
            checkpoints=details,
            files=inventory,
            transcriber_sha256=DIGEST,
            accepted_by_playtest=False,
        ),
    )
    verify(root)
    root.rename(folder)
    print(f"Local bundle verified: {folder}, {len(inventory)} files")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path, default=LOCAL / "v1-inference")
    ap.add_argument("--verify", action="store_true")
    opts = ap.parse_args()
    if opts.verify:
        print("Verified", len(verify(opts.folder)["files"]), "files")
    else:
        assemble(opts.folder)
