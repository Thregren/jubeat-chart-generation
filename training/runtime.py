"""Run metadata and resumable, atomic local checkpoints."""

import json
import os
import random
import shutil
import sys
import traceback
from pathlib import Path

import numpy as np
import torch

from core import HERE, OUT, SEED, log, now, save, sha


def atomic_checkpoint(obj, path):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def snapshot(root, config):
    root.mkdir(parents=True, exist_ok=True)
    code = root / "code"
    code.mkdir(exist_ok=True)
    inventory = {}
    for f in sorted(HERE.glob("*.py")):
        inventory[f.name] = sha(f.read_bytes())
        dest = code / f.name
        if dest.exists() and sha(dest.read_bytes()) != inventory[f.name]:
            dest = code / (f.stem + "-" + inventory[f.name][:10] + ".py")
        shutil.copyfile(f, dest)
    save(
        root / "run_manifest.json",
        dict(
            start=now(),
            pid=os.getpid(),
            config=config,
            code=inventory,
            torch=str(torch.__version__),
            source=sha((OUT / "split.json").read_bytes()),
        ),
    )


def start_torch():
    torch.set_num_threads(4)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(SEED)


def monitor(fn):
    try:
        fn()
    except BaseException as exc:
        log("failure", program=Path(sys.argv[0]).name, kind=type(exc).__name__, detail=str(exc)[:600])
        with (OUT / "exceptions.log").open("a") as f:
            f.write(now() + " " + str(sys.argv) + "\n")
            traceback.print_exc(file=f)
        raise


def append_metric(root, result):
    with (root / "metrics.jsonl").open("a") as f:
        f.write(json.dumps(result, allow_nan=False) + "\n")
