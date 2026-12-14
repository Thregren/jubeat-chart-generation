"""V1 suite-specific layout training, including auxiliary technique and hold decoding."""

import argparse
import json
import math
import os
import time
from collections import Counter

import numpy as np
import torch

from core import FOLD, OUT, SEED, SLOTS, log, now, require_run, save, sha

from networks import Route, components, cpu_state, route_loss, train_device
from runtime import append_metric, atomic_checkpoint, monitor, snapshot, start_torch
from symbolic import DIM, MEM, SPAN

WIDTH = 177


def load_chunks(track):
    """Each non-duplicate target contributes once. The first eight tokens are for context only."""
    meta = {
        int(k): v for k, v in json.load(open(OUT / "symbol_index.json")).items() if v["track"] == track
    }
    totals = Counter()
    for v in meta.values():
        if not v["valid"]:
            totals[(v["family"], v["slot"])] += v["n"]
    med = float(np.median(list(totals.values())))
    data = [None, None]
    for val in (0, 1):
        n = sum(math.ceil(v["n"] / SPAN) for v in meta.values() if v["valid"] == val)
        data[val] = np.zeros((n, MEM + SPAN, WIDTH), np.float32)
    locs = [0, 0]
    for i, (idx, v) in enumerate(meta.items()):
        with np.load(OUT / "symbol_cache" / f"{idx:04d}.npz") as sample:
            x = sample["x"]
            y = sample["y"]
            z = sample["z"]
            legal = sample["legal"]
        n = len(x)
        m = math.ceil(n / SPAN)
        a = np.zeros((m * SPAN + MEM, WIDTH), "f")
        a[MEM : n + MEM, :DIM] = x
        a[MEM : n + MEM, 144:151] = y
        a[MEM : n + MEM, 151:159] = z
        a[MEM : n + MEM, 159:175] = legal
        a[MEM : n + MEM, 175] = 1
        val = int(v["valid"])
        w = 1.0 if val else np.clip((med / totals[v["family"], v["slot"]]) ** 0.5, 0.4, 2.0)
        a[MEM : n + MEM, 176] = w
        dest = data[val][locs[val] : locs[val] + m]
        dest[:] = a[np.arange(m)[:, None] * SPAN + np.arange(MEM + SPAN)]
        dest[:, :MEM, 175] = 0
        locs[val] += m
    valid = data[0][:, MEM:, 175] > 0
    count = data[0][:, MEM:, 151:159].sum((0, 1))
    frames = (valid & (data[0][:, MEM:, 149] == 0)).sum()
    positive = np.clip(np.sqrt(frames / np.maximum(count, 1)), 2, 35).astype("f")
    assert locs == [len(d) for d in data]
    return data, positive


def fields(a):
    return (
        a[:, :, :144],
        a[:, :, 144:151],
        a[:, :, 151:159],
        a[:, :, 159:175] > 0.5,
        a[:, :, 175],
        a[:, :, 176],
    )


@torch.inference_mode()
def evaluate(model, valid, batch, aux):
    model.eval()
    store = []
    for i in range(0, len(valid), batch):
        x, y, z, legal, active, w = fields(valid[i : i + batch])
        pred = model(x)
        logits, tag, extra = components(pred, y)
        masked = logits.masked_fill(~legal, -1e4)
        nll = -masked.log_softmax(-1).gather(-1, y[..., 0].long().unsqueeze(-1)).squeeze(-1)
        top = masked.argmax(-1)
        raw = logits.argmax(-1)
        result = [
            active,
            nll,
            (top == y[..., 0]).float(),
            y[..., 4],
            y[..., 5],
            y[..., 6],
            x[:, :, 0] + x[:, :, 1] * 2 + x[:, :, 2] * 3,
            legal.gather(-1, raw.unsqueeze(-1)).squeeze(-1).float(),
            y[..., 1],
        ]
        if extra is not None:
            role, arrow, duration = extra
            result.extend(
                [
                    (role > 0).float(),
                    (arrow.argmax(-1) == y[..., 2]).float(),
                    (duration.argmax(-1) == y[..., 3]).float(),
                ]
            )
        if aux:
            result.extend([(tag.sigmoid() * z).sum(-1), z.sum(-1)])
        store.append(torch.stack(result, dim=-1).cpu().numpy())
    a = np.concatenate(store, 0)
    a = a[a[:, :, 0] > 0]
    assert np.isfinite(a).all()
    first = np.flatnonzero(a[:, 4] == 0)
    assert np.array_equal(np.diff(np.r_[first, len(a)]), a[first, 3].astype(int))
    exact = np.minimum.reduceat(a[:, 2], first)
    nll = np.add.reduceat(a[:, 1], first) / a[first, 3]
    ext = (a[:, 5] > 0) & (a[:, 6] == 3)
    stats = dict(
        key_acc=float(a[:, 2].mean()),
        frame_ce=float(nll.mean()),
        frame_exact=float(exact.mean()),
        frames=len(exact),
        keys=len(a),
        before_mask_invalid=float(1 - a[:, 7].mean()),
        ext_probe_n=int(ext.sum()),
        ext_probe_top1=float(a[ext, 2].mean()),
        ext_probe_bits=float(a[ext, 1].mean() / np.log(2)),
    )
    for j, slot in enumerate(SLOTS):
        hit = a[first, 6] == j + 1
        stats[slot] = dict(exact=float(exact[hit].mean()), nll=float(nll[hit].mean()), n=int(hit.sum()))
    if model.track == "hold":
        is_long = a[:, 8] > 0
        yp = a[:, 9] > 0
        stats.update(
            hold_role_f1=float(2 * (yp & is_long).sum() / max(1, yp.sum() + is_long.sum())),
            arrow_acc=float(a[is_long, 10].mean()),
            duration_bin_acc=float(a[is_long, 11].mean()),
        )
    if aux:
        stats["tag_positive_score"] = float(a[:, -2].sum() / max(1, a[:, -1].sum()))
    return stats


def train(track, stage, data, positive, device, epochs, lr, batch=64):
    root = OUT / track / stage
    if (root / "finished.json").is_file():
        log("skip_finished", track=track, experiment=stage)
        return
    aux = stage != "layout"
    hp = dict(
        track=track,
        stage=stage,
        epochs=epochs,
        lr=lr,
        batch=batch,
        seed=SEED,
        length=SPAN,
        memory=MEM,
        aux=aux,
        tag_weight=positive.cpu().tolist(),
        valid_fold=FOLD,
        metric="frame_ce",
        device=device,
        units="nats per key averaged per frame",
    )
    snapshot(root, hp)
    model = Route(track).to(device)
    if stage == "techniques":
        model.load_state_dict(
            torch.load(OUT / track / "layout" / "best.pt", map_location="cpu", weights_only=True)[
                "state"
            ]
        )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.015, foreach=False)
    fit, val = data
    current = 0
    best = 1e9
    best_epoch = 0
    saved = root / "resume.pt"
    if saved.is_file():
        ck = torch.load(saved, map_location="cpu", weights_only=True)
        assert ck["config"] == hp
        model.load_state_dict(ck["state"])
        optimizer.load_state_dict(ck["optimizer"])
        current, best, best_epoch = ck["epoch"], ck["best"], ck["best_epoch"]
    log(
        "route_start",
        track=track,
        experiment=stage,
        fit_chunks=len(fit),
        val_chunks=len(val),
        params=sum(p.numel() for p in model.parameters()),
        epochs=epochs,
        resume=current,
        device=device,
    )
    for epoch in range(current + 1, epochs + 1):
        torch.manual_seed(SEED + epoch)
        if device == "mps":
            torch.mps.manual_seed(SEED + epoch)
        schedule = 0.12 + 0.88 * (1 + math.cos(math.pi * (epoch - 1) / epochs)) / 2
        wlr = lr * schedule * (0.55 if epoch == 1 and current == 0 and stage != "techniques" else 1.0)
        for group in optimizer.param_groups:
            group["lr"] = wlr
        begin = time.monotonic()
        model.train()
        order = np.random.default_rng(SEED + epoch).permutation(len(fit))
        running = []
        for j in range(0, len(order), batch):
            ids = torch.from_numpy(order[j : j + batch]).to(device)
            x, y, labels, legal, mask, w = fields(fit.index_select(0, ids))
            optimizer.zero_grad(set_to_none=True)
            loss = route_loss(model(x), y, labels, legal, mask, w, positive, aux)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=False)
            optimizer.step()
            running.append(torch.stack([loss.detach(), norm.detach()]))
            if j == 0 and epoch == 1:
                log("route_first_batch", track=track, experiment=stage, loss=round(loss.item(), 5))
        values = torch.stack(running).cpu().numpy()
        if not np.isfinite(values).all():
            raise FloatingPointError("nonfinite update")
        stats = evaluate(model, val, batch, aux)
        score = stats["frame_ce"]
        if score < best:
            best, best_epoch = score, epoch
            atomic_checkpoint(
                dict(track=track, epoch=epoch, config=hp, state=cpu_state(model), metrics=stats),
                root / "best.pt",
            )
        if epoch == 1 or epoch % 3 == 0 or epoch == epochs:
            atomic_checkpoint(
                dict(
                    epoch=epoch,
                    state=cpu_state(model),
                    optimizer=optimizer.state_dict(),
                    config=hp,
                    best=best,
                    best_epoch=best_epoch,
                ),
                saved,
            )
        metrics = dict(
            epoch=epoch,
            lr=wlr,
            loss=float(values[:, 0].mean()),
            max_norm=float(values[:, 1].max()),
            seconds=round(time.monotonic() - begin, 2),
            valid=stats,
            best_epoch=best_epoch,
            time=now(),
        )
        append_metric(root, metrics)
        log(
            "route_epoch",
            track=track,
            experiment=stage,
            epoch=epoch,
            total=epochs,
            loss=round(metrics["loss"], 4),
            ce=round(score, 4),
            exact=round(stats["frame_exact"], 4),
            probe=round(stats["ext_probe_top1"], 4),
            seconds=metrics["seconds"],
            best=best_epoch,
        )
    ck = torch.load(root / "best.pt", weights_only=True, map_location="cpu")
    save(
        root / "finished.json",
        dict(
            best_epoch=ck["epoch"],
            best=ck["metrics"],
            hash=sha((root / "best.pt").read_bytes()),
            end=now(),
        ),
    )
    log(
        "route_done",
        track=track,
        experiment=stage,
        best_epoch=ck["epoch"],
        ce=ck["metrics"]["frame_ce"],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["tap", "hold"])
    args = ap.parse_args()
    require_run()
    start_torch()
    device = train_device()
    for track in [args.only] if args.only else ["tap", "hold"]:
        log("load_route", track=track, pid=os.getpid(), device=device)
        arrays, p = load_chunks(track)
        chunks = [torch.from_numpy(a).to(device) for a in arrays]
        positive = torch.from_numpy(p).to(device)
        del arrays
        if track == "tap":
            train(track, "layout", chunks, positive, device, 30, 0.0007)
            train(track, "techniques", chunks, positive, device, 20, 0.00025)
        else:
            train(track, "hold_layout", chunks, positive, device, 30, 0.0007)
        del chunks
        torch.mps.empty_cache()


if __name__ == "__main__":
    monitor(main)
