"""Fit-only sanity check, no validation families or labels used in the decoder."""

import numpy as np

from core import charts, save

from arrange import schedule, tempo_grid
from assessment import score_time
from music_data import read_features
from v11 import ROOT
from v11.cache import cached, rows
from v11.meter import improve_grid


def measure():
    src = {c["id"]: c for c in charts() if c["track"] == "hold" and not c["val"]}
    res = []
    for j, r in enumerate(rows("hold", False)):
        x = read_features(r["sha"])
        levels, pred, flux = cached(r)
        cc = [src[3 * r["sid"] + i + 1] for i in range(3)]
        row = []
        for grid in [tempo_grid(pred, flux), improve_grid(pred, flux)]:
            _, times = schedule(pred, x, grid, "hold", levels, int(300 * r["sec"]))
            metrics = [score_time(cc[0]["beats"], grid["beats"], tol) for tol in (15, 6, 3)]
            for tol in (15, 6, 3):
                f1 = [
                    score_time(np.unique(np.array(c["notes"])[:, 0]), times[i], tol)
                    for i, c in enumerate(cc)
                ]
                metrics.append(float(np.mean(f1)))
            row.append(metrics)
        res.append(row)
    m = np.array(res)
    print(m.mean(0).round(5))
    print("gain/loss on songs", np.sum(m[:, 1] > m[:, 0], axis=0), np.sum(m[:, 1] < m[:, 0], axis=0))
    save(
        ROOT / "meter_fit.json",
        dict(
            cols=["beat50", "beat20", "beat10", "attack50", "attack20", "attack10"],
            count=len(m),
            mean=m.mean(0).tolist(),
        ),
    )


if __name__ == "__main__":
    measure()
