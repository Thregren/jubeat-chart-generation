"""Joint three-level decisions using fit-only tree-leaf neighbors.

The calibrated score estimates the utility of complete triplets. Direction
overrides are intentionally separate user controls, not hidden style labels.
"""

import json
from functools import lru_cache

import joblib
import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor

from core import FOLD, OUT, SEED, fold, log, records, require_run, save, sha

# Relative importance of covering all three levels within one point.
MODES = ("nearest", "0", "0.25", "0.5", "1")


class Triplet:
    def __init__(self, levels, leaves):
        self.y = np.round(np.asarray(levels, dtype=float), 1)
        self.leaves = leaves
        self.choices = np.unique(self.y, axis=0)
        assert np.all(np.diff(self.choices, axis=1) >= 0)
        error = np.abs(self.choices[:, None, :] - self.y[None, :, :])
        self.mae = error.mean(2)
        self.hit = (error.max(2) <= 1.000001).astype(float)

    def posterior(self, leaf):
        mat = leaf == self.leaves
        size = mat.sum(0)
        if not np.all(size > 0):
            raise ValueError("rating model and leaf index disagree")
        return (mat / size).mean(1)

    def rank(self, pred, leaves, mode, direction="auto"):
        choices = self.choices
        deviation = ((choices - pred) / [1.15, 1.25, 1.0]) ** 2
        distance = deviation.sum(1)
        w = self.posterior(leaves)
        coverage = self.hit @ w
        error = self.mae @ w
        if mode == "nearest":
            first = distance.argmin()
        else:
            first = (error - float(mode) * coverage + 0.012 * distance).argmin()
        if direction != "auto":
            shift = {"casual": -1.25, "challenge": 1.25}[direction]
            target = pred + shift
            # Keep each slot on the requested side of the automatic choice.
            allowed = ((choices - choices[first]) * shift >= 0).all(1)
            cost = (((choices - target) / [1.15, 1.25, 1.0]) ** 2).sum(1)
            return choices[np.where(allowed)[0][np.argsort(cost[allowed])[:3]]]
        selected = [first]
        # Offer genuinely different alternatives, favoring additional coverage.
        for _ in range(min(2, len(choices) - 1)):
            covered = np.max(self.hit[selected], axis=0)
            gain = self.hit @ (w * (1.0 - covered))
            score = gain - 0.025 * error - 0.003 * distance
            score[selected] = -1.0e4
            selected.append(score.argmax())
        return choices[selected]


@lru_cache(None)
def index(track):
    d = OUT / track / "levels"
    settings = json.loads((d / "policy.json").read_text())
    raw = (d / "leaf_index.npz").read_bytes()
    if settings["model_sha"] != sha((d / "model.joblib").read_bytes()) or settings["index_sha"] != sha(
        raw
    ):
        raise ValueError("inconsistent rating model")
    with np.load(d / "leaf_index.npz") as ar:
        return Triplet(ar["y"], ar["leaves"]), settings["selected"]


def score(y, options):
    a = np.asarray(options)
    e = abs(a - y[:, None, :])
    joint = e.max(2) <= 1.000001
    r = spearmanr(a[:, 0].mean(1), y.mean(1)).statistic
    return dict(
        mae=float(e[:, 0].mean()),
        all_one=float(joint[:, 0].mean()),
        any_three=float(joint.any(1).mean()),
        rank=float(r) if np.isfinite(r) else None,
        mae_slot=e[:, 0].mean(0).tolist(),
    )


def choose_policy(track):
    # Use only the four fitting partitions. The outer validation fold contributes
    # neither the setting nor the candidate vocabulary, including its rare levels.
    rows = [r for r in records() if r["match"] and r["track"] == track and fold(r["group"]) != FOLD]
    x = np.asarray([r["x"] for r in rows], np.float32)
    y = np.asarray([r["levels"] for r in rows], float)
    groups = np.asarray([fold(r["group"]) for r in rows])
    options = {k: np.zeros((len(x), 3, 3)) for k in MODES}
    for n in sorted(set(groups)):
        tr, va = groups != n, groups == n
        fit = ExtraTreesRegressor(n_estimators=180, min_samples_leaf=7, n_jobs=3, random_state=SEED)
        fit.fit(x[tr], y[tr].astype("f"))
        cat = Triplet(y[tr], fit.apply(x[tr]))
        pred = fit.predict(x[va])
        leaves = fit.apply(x[va])
        for k in MODES:
            options[k][va] = np.asarray([cat.rank(p, leaf, k) for p, leaf in zip(pred, leaves)])
    stats = {k: score(y, options[k]) for k in MODES}
    baseline = stats["nearest"]
    good = [
        k
        for k, s in stats.items()
        if s["mae"] <= baseline["mae"] + 0.05 and s["rank"] >= baseline["rank"] - 0.08
    ]
    # Favor coverage so long as typical error and rank of suite difficulty are preserved.
    chosen = max(good, key=lambda k: stats[k]["all_one"] - 0.5 * stats[k]["mae"])
    d = OUT / track / "levels"
    m = joblib.load(d / "model.joblib")
    prior = json.loads((d / "joint_prior.json").read_text())["levels"]
    np.testing.assert_allclose(prior, y, atol=1e-5)
    leaves = m.apply(x).astype("int32")
    cat = Triplet(y, leaves)
    for i, p in enumerate(m.predict(x)[:8]):
        np.testing.assert_allclose(cat.posterior(leaves[i]) @ y, p, atol=1e-5)
    with (d / "leaf_index.npz.writing").open("wb") as out:
        np.savez_compressed(out, y=y, leaves=leaves)
    (d / "leaf_index.npz.writing").replace(d / "leaf_index.npz")
    save(
        d / "policy.json",
        dict(
            selected=chosen,
            rows=len(y),
            inner_folds=len(set(groups)),
            metrics=stats,
            index_sha=sha((d / "leaf_index.npz").read_bytes()),
            model_sha=sha((d / "model.joblib").read_bytes()),
            rule="max all_one - 0.5*mae at most +0.05 MAE and -0.08 Spearman from nearest",
        ),
    )
    log("level_policy", track=track, selected=chosen, inner=stats[chosen], nearest=baseline)


def evaluate(track):
    d = OUT / track / "levels"
    m = joblib.load(d / "model.joblib")
    cat, mode = index(track)
    valid = [r for r in records() if r["match"] and r["track"] == track and fold(r["group"]) == FOLD]
    x = np.asarray([r["x"] for r in valid], np.float32)
    y = np.asarray([r["levels"] for r in valid], float)
    inp = list(zip(m.predict(x), m.apply(x)))
    options = np.asarray([cat.rank(p, leaf, mode) for p, leaf in inp])
    auto = score(y, options)
    nearest = score(y, [cat.rank(p, leaf, "nearest") for p, leaf in inp])
    directions = {}
    for key, sign in [("casual", -1), ("challenge", 1)]:
        level = np.array([cat.rank(p, leaf, mode, key)[0] for p, leaf in inp])
        shift = level - options[:, 0]
        assert (shift * sign >= 0).all()
        directions[key] = dict(
            changed=int(np.sum(np.any(abs(shift) > 1.0e-6, axis=1))), avg_delta=shift.mean(0).tolist()
        )
    # These bins use official levels for diagnostics only. They are not genre labels.
    low, high = np.quantile(cat.y.mean(1), [0.25, 0.75])
    center = y.mean(1)
    tails = {}
    for name, mask in [("lower", center <= low), ("upper", center >= high)]:
        err = options[mask, 0] - y[mask]
        tails[name] = dict(n=len(err), bias=float(err.mean()), mae=float(abs(err).mean()))
    result = dict(
        automatic=auto,
        nearest=nearest,
        directions=directions,
        difficulty_tails=tails,
        fit_quartiles=[low, high],
        n=len(y),
        sample="internal validation sets",
    )
    save(d / "policy_valid.json", result)
    log("automatic_levels", track=track, n=len(y), **auto)


if __name__ == "__main__":
    from runtime import monitor

    def main():
        require_run()
        for name in ("tap", "hold"):
            choose_policy(name)
            evaluate(name)

    monitor(main)
