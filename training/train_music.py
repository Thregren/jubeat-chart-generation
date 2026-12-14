"""First pass: train three difficulty heads, then jointly fine-tune rhythm and routing."""

import argparse
import json
import math
import os
import time

import numpy as np
import torch

from core import FOLD, OUT, SEED, log, now, require_run, save, sha

from music_data import SuiteData
from networks import cpu_state, load_route, train_device
from rhythm import Music, fuse, load_music, objective
from runtime import append_metric, atomic_checkpoint, monitor, snapshot, start_torch


@torch.inference_mode()
def validate(net, route, data, batch, device, pos):
    net.eval()
    joint = route is not None
    if joint:
        route.eval()
    ids = data.indices(True, joint)
    parts = []
    other = []
    notes = []
    for i in range(0, len(ids), batch):
        x, levels, y, w, tokens, scale = data.batch(ids[i : i + batch], joint, device)
        z, context = net(x, levels)
        loss, comp = objective(z, y, w, data.track, scale)
        if joint:
            _, stats = fuse(route, context, tokens, pos)
            other.append(stats)
        valid = y[..., 0] * w[:, :, None]
        if scale is not None:
            valid = valid * scale[:, None, None]
        notes.append(torch.stack([(z[..., 0].sigmoid() * valid).sum(), (y[..., 1] * valid).sum()]))
        parts.append(torch.cat([loss[None], comp, valid.sum()[None]]))
    a = torch.stack(parts).cpu().numpy()
    assert np.isfinite(a).all()
    w = np.maximum(1.0, a[:, -1])
    mean = np.average(a[:, :-1], axis=0, weights=w)
    res = dict(
        zip(["loss", "onset", "near", "count", "offset", "pulse", "tech", "hold"], map(float, mean))
    )
    p, n = torch.stack(notes).sum(0).cpu().tolist()
    res["onset_mass_ratio"] = float(p / max(n, 1))
    if joint:
        total = torch.stack(other).sum(0).cpu().numpy()
        res.update(route_nll=float(total[0] / total[1]), key_acc=float(total[2] / total[3]))
    # Same criterion for every epoch. No manual choice from the examples.
    res["selection"] = res["loss"] + 0.55 * res.get("route_nll", 0.0)
    return res


def train(data, joint, device, epochs, batch):
    track = data.track
    stage = "joint" if joint else "music"
    root = OUT / track / stage
    if (root / "finished.json").exists():
        log("skip_finished", track=track, experiment=stage)
        return
    start_torch()
    route = None
    pos = None
    if joint:
        net, _, _ = load_music(OUT / track / "music" / "best.pt", device)
        where = OUT / track / ("techniques" if track == "tap" else "hold_layout")
        route = load_route(track, where / "best.pt", device)
        pos = torch.tensor(
            json.loads((where / "run_manifest.json").read_text())["config"]["tag_weight"], device=device
        )
        groups = [
            dict(params=net.parameters(), scale=0.4),
            dict(
                params=[p for k, p in route.named_parameters() if not k.startswith("context.")],
                scale=0.45,
            ),
            dict(params=route.context.parameters(), scale=2.5),
        ]
        data.load_routes()
        peak = 0.00016
    else:
        net = Music(track).to(device)
        groups = [dict(params=net.parameters(), scale=1.0)]
        peak = 0.00045
    cfg = dict(
        epochs=epochs,
        track=track,
        joint=joint,
        batch=batch,
        seed=SEED,
        peak=peak,
        n_features=304,
        device=device,
        fold=FOLD,
        encoder="frozen spectral + Basic Pitch",
        validation="internal groups only",
        selector="weighted audio BCE/CE + 0.55 route_nll (joint)",
    )
    snapshot(root, cfg)
    params = list(net.parameters()) + (list(route.parameters()) if route else [])
    opt = torch.optim.AdamW(groups, lr=peak, weight_decay=0.02, foreach=False)
    saved = root / "resume.pt"
    current, best, best_epoch = 0, 1.0e20, 0
    if saved.is_file():
        ck = torch.load(saved, map_location="cpu", weights_only=True)
        assert ck["config"] == cfg
        net.load_state_dict(ck["music"])
        if joint:
            route.load_state_dict(ck["route"])
        opt.load_state_dict(ck["optimizer"])
        current, best, best_epoch = ck["epoch"], ck["best"], ck["best_epoch"]
    fit = data.indices(False, joint)
    log(
        "music_start",
        track=track,
        experiment=stage,
        epochs=epochs,
        training=len(fit),
        validation=len(data.indices(True, joint)),
        params=sum(p.numel() for p in params),
        resume=current,
        device=device,
    )
    for epoch in range(current + 1, epochs + 1):
        start = time.monotonic()
        net.train()
        if joint:
            route.train()
        torch.manual_seed(SEED + epoch)
        if device == "mps":
            torch.mps.manual_seed(SEED + epoch)
        order = np.random.default_rng(SEED + epoch).permutation(fit)
        rate = peak * (0.12 + 0.88 * (1 + math.cos(math.pi * (epoch - 1) / epochs)) / 2)
        history = []
        for i in range(0, len(fit), batch):
            ids = order[i : i + batch]
            lr = rate * (min(1.0, 0.1 + i / max(1, len(order) * 0.4)) if epoch == 1 else 1.0)
            for group in opt.param_groups:
                group["lr"] = lr * group["scale"]
            x, levels, y, w, tokens, scale = data.batch(ids, joint, device)
            # Modality dropout in fit only, retaining the full unmodified data in validation.
            if not joint:
                x[:, :, 128:] = x[:, :, 128:] * (torch.rand((len(x), 1, 1), device=device) > 0.1)
            opt.zero_grad(set_to_none=True)
            pred, ctx = net(x, levels)
            loss, metrics = objective(pred, y, w, track, scale)
            if joint:
                route_loss, stats = fuse(route, ctx, tokens, pos)
                loss = loss + 0.55 * route_loss
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, foreach=False)
            opt.step()
            history.append(torch.stack([loss.detach(), norm.detach()]))
            if i == 0 and epoch == 1:
                log("music_first_batch", track=track, experiment=stage, loss=round(loss.item(), 5))
            if i // batch % 200 == 199:
                a = torch.stack(history[-200:]).cpu().numpy()
                if not np.isfinite(a).all():
                    raise FloatingPointError("non-finite batch")
                log(
                    "music_batch",
                    track=track,
                    experiment=stage,
                    epoch=epoch,
                    done=i + len(x),
                    total=len(order),
                    loss=round(float(a[:, 0].mean()), 4),
                    seconds=round(time.monotonic() - start, 2),
                )
        hist = torch.stack(history).cpu().numpy()
        if not np.isfinite(hist).all():
            raise FloatingPointError("non-finite training")
        results = validate(net, route, data, batch, device, pos)
        score = results["selection"]
        if not math.isfinite(score):
            raise FloatingPointError("non-finite validation")
        ck = dict(config=cfg, epoch=epoch, track=track, music=cpu_state(net), metrics=results)
        if joint:
            ck["route"] = cpu_state(route)
        if score < best:
            best, best_epoch = score, epoch
            atomic_checkpoint(ck, root / "best.pt")
        atomic_checkpoint(dict(ck, optimizer=opt.state_dict(), best=best, best_epoch=best_epoch), saved)
        row = dict(
            epoch=epoch,
            lr=rate,
            time=now(),
            elapsed=round(time.monotonic() - start, 2),
            loss=float(hist[:, 0].mean()),
            max_gradient=float(hist[:, 1].max()),
            valid=results,
            best=best_epoch,
        )
        append_metric(root, row)
        log(
            "music_epoch",
            track=track,
            experiment=stage,
            epoch=epoch,
            total=epochs,
            seconds=row["elapsed"],
            loss=round(row["loss"], 4),
            valid=round(score, 4),
            onset=round(results["onset"], 5),
            count_ratio=round(results["onset_mass_ratio"], 3),
            best=best_epoch,
        )
    ck = torch.load(root / "best.pt", map_location="cpu", weights_only=True)
    save(
        root / "finished.json",
        dict(
            time=now(), hash=sha((root / "best.pt").read_bytes()), best=ck["metrics"], epoch=ck["epoch"]
        ),
    )
    log(
        "music_done",
        track=track,
        experiment=stage,
        epoch=ck["epoch"],
        selection=round(ck["metrics"]["selection"], 5),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", choices=["tap", "hold"])
    p.add_argument("--batch", type=int, default=16)
    args = p.parse_args()
    require_run()
    start_torch()
    dev = train_device()
    assert json.load(open(OUT / "audio_cache_audit.json"))["errors"] == []
    assert not json.load(open(OUT / "pitch_audit.json"))["counts"].get("fail")
    for track in [args.only] if args.only else ["tap", "hold"]:
        log("open_audio", track=track, pid=os.getpid())
        data = SuiteData(track)
        train(data, False, dev, 20, args.batch)
        train(data, True, dev, 10, args.batch)
        del data
        torch.mps.empty_cache()


if __name__ == "__main__":
    monitor(main)
