"""Family-grouped music tendency estimation and an ablation of added descriptors."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score

from core import FOLD, SEED, fold, records, require_run, save, sha

from v11 import ROOT


def data(part):
    folder = ROOT / "character" / part
    meta = json.loads((folder / "index.json").read_text())
    if meta["code"] != sha(Path(__file__).with_name("song_features.py").read_bytes()) or meta[
        "sha"
    ] != sha((folder / "data.npz").read_bytes()):
        raise ValueError("stale descriptors")
    allow = set(require_run()["fit_groups" if part == "fit" else "valid_groups"])
    rr = [r for r in records() if r["match"] and r["group"] in allow]
    if not all((fold(r["group"]) == FOLD) == (part == "dev") for r in rr):
        raise ValueError("partition leak")
    with np.load(folder / "data.npz") as arrays:
        if set(arrays.files) != {r["sha"] for r in rr}:
            raise ValueError("audio set changed")
        feat = np.array([np.r_[r["x"], arrays[r["sha"]]] for r in rr], dtype="f")
    return (
        feat,
        np.array([r["levels"] for r in rr]),
        np.array([r["track"] for r in rr]),
        np.array([fold(r["group"]) for r in rr]),
    )


def cuts(y, t):
    return {k: np.quantile(y[t == k].mean(1), [0.25, 0.75]).tolist() for k in ("tap", "hold")}


def target(y, t, bounds):
    return np.array(
        [
            0 if v <= bounds[k][0] + 1.0e-6 else 2 if v >= bounds[k][1] - 1.0e-6 else 1
            for k, v in zip(t, y.mean(1), strict=True)
        ]
    )


def fit(x, t, labels):
    x = np.column_stack([x, (t == "hold").astype(float)])
    ec = ExtraTreesRegressor(
        random_state=SEED, n_estimators=192, n_jobs=3, min_samples_leaf=5, max_features=0.26
    )
    ec.fit(x, np.eye(3)[labels])
    center = x.mean(0)
    scale = np.maximum(1.0e-6, x.std(0))
    z = np.clip((x - center) / scale, -4, 4)
    lr = LogisticRegression(C=0.012, max_iter=600, random_state=SEED)
    lr.fit(z, labels)
    return dict(forest=ec, linear=lr, center=center, scale=scale)


def estimate(m, x, t):
    x = np.column_stack([x, (t == "hold").astype(float)])
    z = np.clip((x - m["center"]) / m["scale"], -4, 4)
    return np.stack([m["forest"].predict(x), m["linear"].predict_proba(z)], axis=0)


def report(y, q):
    confident = q.max(1) >= 0.55
    hit = q.argmax(1) == y
    return dict(
        n=len(y),
        accuracy=float(hit.mean()),
        balanced=float(balanced_accuracy_score(y, q.argmax(1))),
        low_auc=float(roc_auc_score(y == 0, q[:, 0])),
        high_auc=float(roc_auc_score(y == 2, q[:, 2])),
        brier=float(np.square(q - np.eye(3)[y]).sum(1).mean()),
        confident=int(confident.sum()),
        confident_hits=int(hit[confident].sum()),
        confusion=confusion_matrix(y, q.argmax(1), labels=[0, 1, 2]).tolist(),
    )


def partition(y, q, t):
    return {k: report(y[t == k], q[t == k]) for k in ("tap", "hold")}


def fit_weights():
    x, y, t, g = data("fit")
    truth = np.empty(len(x), int)
    versions = (("base", 306), ("full", x.shape[1]))
    probs = {v: np.empty((2, len(x), 3)) for v, d in versions}
    for group in np.unique(g):
        tr = g != group
        va = ~tr
        bounds = cuts(y[tr], t[tr])
        labels = target(y, t, bounds)
        truth[va] = labels[va]
        for v, d in versions:
            m = fit(x[tr, :d], t[tr], labels[tr])
            probs[v][:, va] = estimate(m, x[va, :d], t[va])
        print("fold", group, int(va.sum()), flush=True)
    allstats = {}
    weights = {}
    for v, d in versions:
        allstats[v] = {}
        for rho in (0.0, 0.25, 0.50, 0.75, 1.0):
            a, b = probs[v]
            result = partition(truth, rho * a + (1 - rho) * b, t)
            allstats[v][str(rho)] = result
        best = min(allstats[v], key=lambda w: np.mean([r["brier"] for r in allstats[v][w].values()]))
        weights[v] = float(best)
        print("inner", v, best, allstats[v][best], flush=True)
    bounds = cuts(y, t)
    z = target(y, t, bounds)
    save(
        ROOT / "inner/character.json",
        dict(
            training=len(x),
            features=x.shape[1],
            results=allstats,
            mixture=weights,
            thresholds=bounds,
            labels="relative suite difficulty",
        ),
    )
    for v, d in versions:
        m = dict(fit(x[:, :d], t, z), thresholds=bounds, mixture=weights[v])
        folder = ROOT / ("weights" if v == "full" else "inner")
        path = folder / ("character.joblib" if v == "full" else "baseline.joblib")
        joblib.dump(m, path, compress=3)
        save(
            path.with_suffix(".model.json" if v == "base" else ".json"),
            dict(sha256=sha(path.read_bytes()), features=d, mixture=m["mixture"], thresholds=bounds),
        )


def evaluate():
    from v11.character import probabilities, read_character

    x, y, t, g = data("dev")
    full = read_character()
    base = joblib.load(ROOT / "inner/baseline.joblib")
    ref = target(y, t, full["thresholds"])
    summary = {}
    for v, d, m in (("base", 306, base), ("full", x.shape[1], full)):
        a, b = estimate(m, x[:, :d], t)
        q = m["mixture"] * a + (1 - m["mixture"]) * b
        np.testing.assert_allclose(
            q[:3], [probabilities(m, u[:d], tr) for u, tr in zip(x[:3], t[:3])], atol=1.0e-6
        )
        summary[v] = partition(ref, q, t)
        print(v, summary[v])
    save(ROOT / "character/development.json", summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--evaluate", action="store_true")
    if cli.parse_args().evaluate:
        evaluate()
    else:
        fit_weights()
