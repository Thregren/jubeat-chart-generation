"""Fit the release ranker only on v1 fitting families and export fold predictions."""

import argparse
import copy
import json
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch.nn import functional as F

from core import OUT, SEED, now, save, sha

from runtime import atomic_checkpoint
from v11 import ROOT
from v11.hold_features import BEATS
from v11.hold_net import Sustain


def losses(h, d, y, positive):
    role = F.binary_cross_entropy_with_logits(h[:, 0], y[:, 0])
    if not positive.numel():
        return role * 3
    target = y[positive]
    group = F.cross_entropy(h[positive, 1:5], target[:, 2].long())
    mix = F.binary_cross_entropy_with_logits(h[positive, 5], target[:, 3])
    use = target[:, 1] >= 0
    dur = F.cross_entropy(d[use], target[use, 1].long()) if use.any() else role * 0
    return 3.0 * role + 0.26 * dur + 0.11 * group + 0.055 * mix


@torch.inference_mode()
def evaluate(net, x, p, v, y, idx):
    net.eval()
    c = []
    for current in idx.split(1536):
        c.append(net(x[current], p[current].float(), v[current]))
    h, d = map(torch.cat, zip(*c))
    lab = y[idx]
    pos = torch.where(lab[:, 0] > 0)[0]
    eligible = lab[:, 1] >= 0
    tgt = lab[eligible, 1].long()
    loss = losses(h, d[pos], lab, pos)
    met = dict(
        objective=loss.item(),
        ap=float(average_precision_score(lab[:, 0].numpy(), h[:, 0].numpy())),
        release_top1=float((d[eligible].argmax(1) == tgt).float().mean()),
        release_top3=float((d[eligible].topk(3, 1).indices == tgt[:, None]).any(1).float().mean()),
    )
    return met, h, d


def train_fold(x, p, v, y, fold, manifest, k, epochs, dir):
    path = dir / f"hold_fold{k}.pt"
    seed = SEED + 71 * k
    train = torch.where(fold != k)[0]
    dev = torch.where(fold == k)[0]
    if path.exists():
        result = torch.load(path, map_location="cpu", weights_only=True)
        if result["data"] != manifest["sha256"] or result["epochs"] != epochs:
            raise ValueError("resume mismatch")
        best = result["best"]
        net = Sustain()
    else:
        torch.manual_seed(seed)
        net = Sustain()
        pos = train[y[train, 0] > 0]
        net.normalize(x[train], p[pos], v[pos])
        opt = torch.optim.AdamW(net.parameters(), lr=0.0035, weight_decay=0.01, foreach=False)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00025)
        best = None
        log = []
        start = time.monotonic()
        for epoch in range(1, epochs + 1):
            net.train()
            order = train[torch.randperm(len(train))]
            total = 0.0
            for ix in order.split(1536):
                target = y[ix]
                held = torch.where(target[:, 0] > 0)[0]
                pair = ix[held]
                h, d = net(x[ix], p[pair].float(), v[pair], held)
                loss = losses(h, d, target, held)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0, foreach=False)
                opt.step()
                total += loss.detach().item() * len(ix)
            sch.step()
            m, _, _ = evaluate(net, x, p, v, y, dev)
            log.append(dict(epoch=epoch, train=total / len(train), **m))
            if not best or m["objective"] < best["score"]:
                best = dict(state=copy.deepcopy(net.state_dict()), score=m["objective"], epoch=epoch)
            if epoch == 1 or epoch % 4 == 0 or epoch == epochs:
                print(
                    "fold",
                    k,
                    "epoch",
                    epoch,
                    "loss/AP/rank1",
                    *[round(m[key], 4) for key in ["objective", "ap", "release_top1"]],
                    "elapsed",
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
        result = dict(epochs=epochs, seed=seed, log=log, best=best, data=manifest["sha256"])
        atomic_checkpoint(result, path)
    net.load_state_dict(best["state"])
    m, h, d = evaluate(net, x, p, v, y, dev)
    return (
        dict(fold=k, ntrain=len(train), ndev=len(dev), epoch=best["epoch"], **m, log=result["log"]),
        best["state"],
        dev,
        h,
        d,
    )


def main(epochs):
    torch.set_num_threads(3)
    manifest = json.loads((ROOT / "hold-proposals.json").read_bytes())
    path = ROOT / "hold-proposals.npz"
    assert sha(path.read_bytes()) == manifest["sha256"] and manifest["sets"] == 169
    with np.load(path) as a:
        x, p, v, y, fold = [torch.from_numpy(a[k]) for k in ("head", "pairs", "valid", "truth", "fold")]
    logs = []
    states = []
    mid = ROOT / "inner"
    mid.mkdir(exist_ok=True)
    weights = ROOT / "weights"
    weights.mkdir(exist_ok=True)
    h = torch.full((len(y), 6), float("nan"))
    d = torch.full((len(y), len(BEATS)), float("nan"))
    for k in range(5):
        log, state, idx, hh, dd = train_fold(x, p, v, y, fold, manifest, k, epochs, mid)
        logs.append(log)
        states.append(state)
        h[idx] = hh
        d[idx] = dd
        save(mid / "scores.json", logs)
    if not torch.isfinite(h).all() or not torch.isfinite(d).all():
        raise ValueError("incomplete OOF predictions")
    np.savez(mid / "hold_oof.npz", heads=h.numpy(), dur=d.numpy())
    ck = dict(
        model="sustain-v1.1",
        beats=BEATS.tolist(),
        states=states,
        anchor_sha=sha((OUT / "hold/joint/best.pt").read_bytes()),
        data=manifest["sha256"],
    )
    atomic_checkpoint(ck, weights / "sustain.pt")
    save(
        mid / "trained.json",
        dict(
            created=now(),
            sha256=sha((weights / "sustain.pt").read_bytes()),
            fit_sets=manifest["sets"],
            epochs=epochs,
            chosen=[r["epoch"] for r in logs],
            oof_ap=float(average_precision_score(y[:, 0].numpy(), h[:, 0].numpy())),
        ),
    )
    print("trained", len(states), "sustain models", flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--epochs", type=int, default=20)
    main(a.parse_args().epochs)
