"""Reproduce the six release-score variants on fitting families only."""

import inspect
import json
from pathlib import Path

import numpy as np
import torch

from core import LOCAL, OUT, charts, records, save, sha

import arrange
from assessment import compare_schedule
from evaluate_music import read
from generate import read_models
from profiles import recommend
from runtime import start_torch


def main():
    start_torch()
    torch.set_num_threads(3)
    data = json.load(open(OUT / "audio_index.json"))
    rows = sorted(
        [r for r in data.values() if not r["val"] and r["track"] == "hold"],
        key=lambda r: sha(("release-v1" + r["sha"]).encode()),
    )
    net, _ = read_models("hold", "cpu")
    original = arrange.hold_plan
    raw = inspect.getsource(original)
    configs = {}
    for val in (0, 0.25, 0.45, 0.65, 1.0, 1.5):
        fn = raw
        if val:
            fn = fn.replace(
                "2.4 * release[bins] + 0.55 * pulse[bins]",
                f"{val} * np.log(1.e-5+release[bins]) + 0.12 * pulse[bins]",
            )
            fn = (
                fn.replace("0.20 * melody[bins]", "0.04 * melody[bins]")
                .replace("ff[i] + 12", "ff[i] + 8")
                .replace("abs(near - end) < 14", "abs(near - end) < 5")
            )
            assert "np.log(1.e-5+release[bins])" in fn
        env = dict(vars(arrange))
        exec(fn, env)
        configs[val] = (env["hold_plan"], [])
    cc = list(charts())
    global_data = records()
    fit_durations = [[], [], []]
    for i, r in enumerate(rows):
        x, flux = read(r)
        sid = r["sid"]
        assert not r["val"] and not cc[sid * 3]["val"]
        levels = recommend("hold", global_data[sid]["x"])[0][0]
        pred, _ = arrange.listen(net, x, levels)
        targets = cc[sid * 3 : sid * 3 + 3]
        for s, c in enumerate(targets):
            fit_durations[s].extend([e - t for t, p, e, q in c["notes"] if e])
        for val, (fn, col) in configs.items():
            arrange.hold_plan = fn
            plans = arrange.plan_set(
                pred, None, x, flux, levels, "hold", int(r["sha"][:7], 16), max_tick=int(r["sec"] * 300)
            )
            for s, (c, p) in enumerate(zip(targets, plans)):
                d = compare_schedule(c, p)
                durations = [e - t for t, v in zip(p["times"], p["releases"]) for e in v]
                at = set(p["times"])
                aligned = np.mean([e in at for v in p["releases"] for e in v])
                col.append(
                    [s, d["f1_50"], d["hold_f1"], d["release_f1"], aligned, len(durations), durations]
                )
        if (i + 1) % 40 == 0:
            print("done", i + 1, flush=True)
    report = {}
    percentiles = [0.1, 0.25, 0.5, 0.75, 0.9]
    qtrue = np.asarray([np.quantile(z, percentiles) for z in fit_durations])
    print("true durations", np.round(qtrue / 300, 2))
    for val, (_, col) in configs.items():
        x = np.array([x[:-1] for x in col])
        q = np.array(
            [
                np.quantile([d for item in col if item[0] == s for d in item[-1]], percentiles)
                for s in range(3)
            ]
        )
        stats = dict(
            timing=float(x[:, 1].mean()),
            heads=float(x[:, 2].mean()),
            release=float(x[:, 3].mean()),
            exact=float(x[:, 4].mean()),
            avg_heads=float(x[:, 5].mean()),
            log_duration_error=float(abs(np.log(q / qtrue)).mean()),
            sec=(q / 300).round(3).tolist(),
        )
        report[val] = stats
        print(
            val,
            *[round(v, 4) for v in list(stats.values())[:-1]],
            "median",
            np.round(q[:, 2] / 300, 2),
            "q90",
            np.round(q[:, 4] / 300, 2),
        )
    save(
        LOCAL / "hold_probe.json",
        dict(
            fit_sets=len(rows),
            reference_sec=(qtrue / 300).round(3).tolist(),
            probes=report,
            checkpoint_sha256=sha((OUT / "hold/joint/best.pt").read_bytes()),
            decoder_sha256=sha(Path(arrange.__file__).read_bytes()),
        ),
    )

    arrange.hold_plan = original


if __name__ == "__main__":
    main()
