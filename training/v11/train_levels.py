"""Fit and audit a shared three-level prediction, independently of chart decoding."""

import argparse
import json
from itertools import product

import joblib
import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge

from core import OUT, SEED, save, sha

from assessment import group_gap
from difficulty import Triplet
from profiles import recommend
from v11 import ROOT
from v11.levels import TRACKS, components, decode, infer, normalize, rank, read_regressor
from v11.train_character import data

# Compare a short, fixed grid on the four inner folds. Validation data are
# opened only by the separate --evaluate command, after the policy is frozen.
GRID = tuple(product((0.0, 0.5, 1.0), (1.0, 1.1, 1.2)))


def fit(x, y, t):
    m = dict(scale=np.maximum(x.std(axis=0), 1.0e-6))
    z = np.empty_like(x)
    target = np.empty_like(y)
    for tr in TRACKS:
        k = t == tr
        u = y[k].mean(0)
        v = np.maximum(0.01, y[k].std(0))
        center = x[k].mean(0)
        m[tr] = dict(center=center, mean=u, std=v, vocab=np.unique(np.round(y[k], 1), axis=0))
        z[k] = normalize(x[k], center, m["scale"])
        target[k] = (y[k] - u) / v
    m["trees"] = ExtraTreesRegressor(
        n_estimators=200, max_features=0.32, min_samples_leaf=4, n_jobs=3, random_state=SEED
    ).fit(z, target)
    m["ridge"] = Ridge(alpha=1000.0).fit(z, target)
    return m


def tails(fit_y, test_y):
    lo, hi = np.quantile(fit_y.mean(1), [0.25, 0.75])
    values = test_y.mean(1)
    return (values >= hi - 1.0e-6).astype(int) - (values <= lo + 1.0e-6).astype(int)


def summary(y, z, group):
    err = z - y
    ae = np.abs(err)
    out = dict(
        n=len(y),
        mae=float(ae.mean()),
        within_one=float((ae.max(1) <= 1.000001).mean()),
        rho=float(spearmanr(z.mean(1), y.mean(1)).statistic),
        slot_mae=ae.mean(0).tolist(),
        low_to_high=int(((group == -1) & (z.mean(1) >= y.mean(1) + 2)).sum()),
        high_to_low=int(((group == 1) & (z.mean(1) <= y.mean(1) - 2)).sum()),
    )
    for code, name in [(-1, "light"), (0, "middle"), (1, "intense")]:
        mask = code == group
        out[name] = dict(n=int(mask.sum()), bias=float(err[mask].mean()), mae=float(ae[mask].mean()))
    return out


def utility(stats):
    extremes = [stats[k] for k in ("light", "intense")]
    return float(
        stats["mae"]
        + 0.25 * np.mean([e["mae"] for e in extremes])
        + 0.15 * np.mean([abs(e["bias"]) for e in extremes])
        - 0.25 * stats["within_one"]
    )


def viable(base, candidate):
    return (
        candidate["mae"] <= base["mae"] + 0.01
        and candidate["within_one"] >= base["within_one"] - 0.025
        and candidate["rho"] >= base["rho"] - 0.01
        and utility(candidate) < utility(base)
    )


def baseline(a, b, y, track):
    m = ExtraTreesRegressor(n_estimators=180, min_samples_leaf=7, n_jobs=3, random_state=SEED)
    m.fit(a[:, :306], y.astype("f"))
    choices = Triplet(y, m.apply(a[:, :306]))
    policy = json.loads((OUT / track / "levels/policy.json").read_bytes())["selected"]
    return np.stack(
        [
            choices.rank(v, leaf, policy)[0]
            for v, leaf in zip(m.predict(b[:, :306]), m.apply(b[:, :306]), strict=True)
        ]
    )


def train():
    x, y, t, g = data("fit")
    known = np.zeros_like(y)
    group = np.zeros(len(x), int)
    estimates = {k: np.zeros_like(y) for k in GRID}
    for fold in sorted(set(g)):
        tr = g != fold
        model = fit(x[tr], y[tr], t[tr])
        model["trees"].n_jobs = 1
        for name in TRACKS:
            a = (t == name) & tr
            b = (t == name) & ~tr
            group[b] = tails(y[a], y[b])
            known[b] = baseline(x[a], x[b], y[a], name)
            parts = components(model, x[b], name)
            for key in GRID:
                pred = decode(model, name, parts, *key)
                estimates[key][b] = [rank(model[name]["vocab"], p)[0] for p in pred]
        print("inner fold", fold, "sets", int((~tr).sum()), flush=True)
    report = {}
    policy = {}
    for name in TRACKS:
        idx = t == name
        first = summary(y[idx], known[idx], group[idx])
        results = {k: summary(y[idx], v[idx], group[idx]) for k, v in estimates.items()}
        options = [k for k, v in results.items() if viable(first, v)]
        winner = min(options or GRID, key=lambda k: utility(results[k]))
        policy[name] = dict(ridge_weight=winner[0], stretch=winner[1])
        report[name] = dict(
            v1=first,
            selected=policy[name],
            viable=bool(options),
            shared=results[winner],
            grid={str(k): v for k, v in results.items()},
        )
        print(name, policy[name], first, results[winner])
    model = fit(x, y, t)
    model["trees"].n_jobs = 1
    model["policy"] = policy
    for tr in TRACKS:
        a = x[t == tr][:4]
        out = decode(model, tr, components(model, a, tr), **policy[tr])
        for sample, guess in zip(a, out, strict=True):
            options, p = infer(model, tr, sample)
            np.testing.assert_allclose(guess, p, atol=0.00051)
            np.testing.assert_equal(rank(model[tr]["vocab"], guess), options)
    p = ROOT / "weights/levels.joblib"
    joblib.dump(model, p, compress=3)
    meta = dict(policy=policy, suites=len(x), features=x.shape[1], sha256=sha(p.read_bytes()))
    save(p.with_suffix(".json"), meta)
    save(ROOT / "inner/levels.json", dict(meta=meta, summary=report))


def evaluate():
    model = read_regressor()
    x, y, t, g = data("dev")
    x_tr, y_tr, t_tr, _ = data("fit")
    report = {}
    inner = json.loads((ROOT / "inner/levels.json").read_bytes())
    if inner["meta"]["policy"] != model["policy"]:
        raise ValueError("configuration changed")
    for tr in TRACKS:
        idx = t == tr
        signal = x[idx]
        ref = y[idx]
        group = tails(y_tr[t_tr == tr], ref)
        old = np.stack([recommend(tr, s[:306])[0][0] for s in signal])
        pred = decode(model, tr, components(model, signal, tr), **model["policy"][tr])
        vocab = model[tr]["vocab"]
        runs = {
            k: np.stack([rank(vocab, p, k)[0] for p in pred]) for k in ("casual", "auto", "challenge")
        }
        new = runs["auto"]
        for a, b in [("casual", "auto"), ("auto", "challenge")]:
            if np.any(runs[a] > runs[b]):
                raise ValueError("direction reversed")
        first = summary(ref, old, group)
        candidate = summary(ref, new, group)
        paired = group_gap(
            [
                dict(family=i, old=float(abs(a - r).mean()), new=float(abs(b - r).mean()))
                for i, (a, b, r) in enumerate(zip(old, new, ref, strict=True))
            ],
            "new",
            "old",
        )
        # One family per suite within each track, as verified in the paired audit.
        check = json.loads((OUT / tr / "levels/policy_valid.json").read_bytes())["automatic"]
        if abs(first["mae"] - check["mae"]) > 1e-6:
            raise ValueError("baseline mismatch")
        report[tr] = dict(
            v1=first,
            shared=candidate,
            mae_change=paired,
            changed=int(np.any(old != new, axis=1).sum()),
            viable=bool(viable(first, candidate) and inner["summary"][tr]["viable"]),
            directions={k: int(np.any(v != new, axis=1).sum()) for k, v in runs.items() if k != "auto"},
        )
        print(tr, report[tr])
    save(ROOT / "character/level_evaluation.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--evaluate", action="store_true")
    if p.parse_args().evaluate:
        evaluate()
    else:
        train()
