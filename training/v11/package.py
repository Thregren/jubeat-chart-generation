"""Assemble and verify a local offline copy; never publish models or data."""

import json
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from core import BASE, HERE, LOCAL, now, save, sha

from package_v1 import MODULES, TOOLS, copy, file_index, verify
from v11 import ROOT, VERSION

MODULES_V11 = (
    "__init__",
    "accents",
    "cadence",
    "character",
    "decoder",
    "ergonomics",
    "exchange",
    "generate",
    "hold_features",
    "hold_intent",
    "hold_moves",
    "hold_net",
    "levels",
    "meter",
    "motifs",
    "phrases",
    "planning",
    "quality",
    "retention",
    "solver",
    "song_features",
    "stream",
    "style",
    "sustain",
    "texture",
)
WEIGHTS = (
    "character.json",
    "character.joblib",
    "levels.json",
    "levels.joblib",
    "phrases.json",
    "sustain.pt",
)
BUNDLE = ROOT / "v1.1-inference"
ARCHIVE = ROOT / "jubeat-v1.1-mac-arm64.zip"


def build(folder):
    original = LOCAL / "v1-inference"
    meta = verify(original)
    if folder.exists():
        raise FileExistsError(folder)
    # Verify the original frozen code used by the assessment.
    for sub, modules in (("training", MODULES), ("techniques", TOOLS)):
        for m in modules:
            p = f"{sub}/{m}.py"
            if sha((BASE / p).read_bytes()) != meta["files"][p]:
                raise ValueError(f"v1 module changed {m}")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        draft = Path(tmp) / "inference"
        for item in meta["files"]:
            if item != "使用说明.md":
                copy(original / item, draft / item)
        for mod in ("handoff", "context_rules"):
            copy(BASE / "techniques" / f"{mod}.py", draft / "techniques" / f"{mod}.py")
        for mod in MODULES_V11:
            copy(HERE / "v11" / f"{mod}.py", draft / "training/v11" / f"{mod}.py")
        for name in WEIGHTS:
            copy(ROOT / "weights" / name, draft / "training/local/v11/weights" / name)
        copy(HERE / "v11/USAGE.md", draft / "使用说明.md")
        if (
            sha((ROOT / "weights/sustain.pt").read_bytes())
            != json.loads((ROOT / "inner/trained.json").read_bytes())["sha256"]
        ):
            raise ValueError("unexpected release weights")
        inventory = file_index(draft)
        save(draft / "manifest.json", dict(meta, version=VERSION, assembled=now(), files=inventory))
        verify(draft)
        draft.rename(folder)


def pack(folder, path):
    meta = verify(folder)
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(".part")
    root = folder.name
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=5) as z:
        for file in sorted([*meta["files"], "manifest.json"]):
            z.write(folder / file, f"{root}/{file}")
    with ZipFile(tmp) as z:
        if z.testzip() or len(z.namelist()) != len(meta["files"]) + 1:
            raise ValueError("damaged archive")
        for file, digest in meta["files"].items():
            if sha(z.read(f"{root}/{file}")) != digest:
                raise ValueError(file)
    tmp.replace(path)
    path.with_suffix(".sha256").write_text(sha(path.read_bytes()) + "  " + path.name + "\n")
    print(path, len(meta["files"]), path.stat().st_size, flush=True)


if __name__ == "__main__":
    build(BUNDLE)
    pack(BUNDLE, ARCHIVE)
