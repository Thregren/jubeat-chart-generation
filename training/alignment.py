"""Screen provisional-internal duplicates and audio/event alignment before fitting."""

import json

import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

from core import OUT, charts, log, require_run, save

from features import CACHE


def fingerprint(f):
    # 54 s in half-second bins starting at 18 s. Also compare ±3 s shifts.
    h = f.astype("f")
    v = np.column_stack([h[:, :64].reshape(-1, 16, 4).mean(-1), h[:, 112:124], h[:, 124:]])
    v = np.pad(v, ((0, max(0, 75 * 50 - len(v))), (0, 0)))[: 75 * 50]
    fp = v.reshape(150, 25, -1).mean(1)
    fp -= fp.mean(0)
    fp /= np.maximum(0.12, fp.std(0))
    return fp


def screen():
    require_run()
    rows = json.load(open(OUT / "audio_index.json"))
    key_chart = {str(c["sid"]): c for c in charts() if c["slot"] == "EXT"}
    selected = {r["sha"]: r for r in rows.values()}
    fp = []
    val = []
    ids = []
    checks = []
    log("audio_audit_start", count=len(selected))
    for j, r in enumerate(selected.values()):
        c = key_chart[str(r["sid"])]
        with np.load(CACHE / (r["sha"] + ".npz")) as d:
            fp.append(fingerprint(d["f"]))
            envelope = d["flux"].astype("f")
        val.append(r["val"])
        ids.append(r["sid"])
        z = gaussian_filter1d(envelope, 1.05)
        z = (z - uniform_filter1d(z, 41)) / max(1e-6, z.std())
        t = np.unique(np.rint(np.array(c["notes"])[:, 0] / 3).astype(int))
        t = t[(t > 40) & (t < len(z) - 42)]
        shifts = np.arange(-35, 36)
        scores = z[t[:, None] + shifts].mean(0)
        i = scores.argmax()
        checks.append(
            dict(
                sid=r["sid"],
                valid=r["val"],
                opt_ms=int(shifts[i] * 10),
                peak=float(scores[i]),
                near=float(scores[31:40].max()),
                zero=float(scores[35]),
                offset80=float((scores[35 - 8] + scores[35 + 8]) / 2),
            )
        )
    fp = np.array(fp)
    val = np.array(val)
    ids = np.array(ids)

    def normalized(x):
        x = x.reshape(len(x), -1)
        return x / np.maximum(1e-6, np.linalg.norm(x, axis=1, keepdims=True))

    scores = []
    a = normalized(fp[val, 36:144])
    for shift in range(-6, 7):
        b = normalized(fp[~val, 36 + shift : 144 + shift])
        scores.append(a @ b.T)
    sim = np.max(scores, axis=0)
    pairs = []
    for flat in np.argsort(-sim.ravel())[:20]:
        i, j = np.unravel_index(flat, sim.shape)
        pairs.append(dict(valid=int(ids[val][i]), fit=int(ids[~val][j]), similarity=float(sim[i, j])))
    stats = {}
    for name, flag in (("fit", False), ("valid", True)):
        rows = [c for c in checks if c["valid"] == flag]
        stats[name] = dict(
            n=len(rows),
            median_ms=float(np.median([r["opt_ms"] for r in rows])),
            within_40ms=sum(abs(r["opt_ms"]) <= 40 for r in rows),
            median_excess=float(np.median([r["zero"] - r["offset80"] for r in rows])),
            flagged=[
                r["sid"]
                for r in rows
                if abs(r["opt_ms"]) > 50 and r["peak"] > 0.25 and r["peak"] > r["near"] + 0.2
            ],
        )
    save(OUT / "audio_alignment.json", dict(alignment=checks, summary=stats, nearest=pairs))
    log(
        "audio_audit_done",
        max_similarity=round(pairs[0]["similarity"], 4),
        aligned_fit=stats["fit"]["within_40ms"],
        aligned_valid=stats["valid"]["within_40ms"],
        fit_median_ms=stats["fit"]["median_ms"],
        flagged=sum(len(r["flagged"]) for r in stats.values()),
    )


if __name__ == "__main__":
    screen()
