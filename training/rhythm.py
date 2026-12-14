"""Multi-resolution local features plus a shared, noncausal three-difficulty music encoder."""

import torch
from torch import nn
from torch.nn import functional as F

from music_data import CHANNELS, FRAMES
from networks import Block, Route, positions, route_loss
from symbolic import MEM, SPAN


class TimeMix(nn.Module):
    def __init__(self, radius):
        super().__init__()
        self.r = radius
        self.norm = nn.LayerNorm(128)
        self.ff = nn.Sequential(nn.Linear(384, 192), nn.GELU(), nn.Dropout(0.12), nn.Linear(192, 128))

    def forward(self, x):
        z = self.norm(x)
        r = self.r
        pad = F.pad(z, (0, 0, r, r))
        return x + self.ff(torch.cat([pad[:, : -2 * r], z, pad[:, 2 * r :]], dim=-1))


class Music(nn.Module):
    def __init__(self, track):
        super().__init__()
        self.track = track
        self.front = nn.Sequential(
            nn.Linear(CHANNELS, 128), nn.LayerNorm(128), nn.GELU(), TimeMix(1), TimeMix(4), TimeMix(13)
        )
        self.condition = nn.Sequential(nn.Linear(7, 64), nn.GELU(), nn.Linear(64, 128))
        self.global_levels = nn.Linear(3, 128)
        self.register_buffer("pe", positions(FRAMES, 128))
        self.register_buffer("slots", torch.eye(3))
        self.transform = nn.Sequential(
            *[Block(causal=False, p=0.13) for _ in range(4)], nn.LayerNorm(128)
        )
        self.project = nn.Linear(128, 128)
        self.tower = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.LayerNorm(128))
        self.head = nn.Linear(128, 66)
        with torch.no_grad():
            self.head.bias[[0, 1, 14, 55, 56, 57]] = -2
            self.head.bias[58:] = -3

    def forward(self, x, level):
        b, t, _ = x.shape
        levels = (level - 7) / 3
        common = self.front(x) + self.pe[:t] * 0.14 + self.global_levels(levels)[:, None] * 0.25
        h = self.transform(common)
        v = self.condition(
            torch.cat(
                [
                    self.slots[None].expand(b, -1, -1),
                    levels[:, :, None],
                    levels[:, None].expand(-1, 3, -1),
                ],
                dim=-1,
            )
        )
        c = self.tower(F.gelu(self.project(h)[:, None] + v[:, :, None]))
        return self.head(c), c


def avg(loss, weight):
    return (loss * weight).sum() / weight.sum().clamp(min=1.0)


def binary(z, y):
    return F.binary_cross_entropy_with_logits(z, y, reduction="none")


def categorical(z, y):
    return F.cross_entropy(z.flatten(0, 2), y.flatten().long(), reduction="none").reshape_as(y)


def objective(pred, y, weights, track, factor=None):
    """Score hard onsets, neighborhoods, new chord sizes, beat markers and hold roles."""
    valid = y[..., 0] * weights[:, :, None]
    if factor is not None:
        valid = valid * factor[:, None, None]
    event = valid * y[..., 1]
    onset = avg(binary(pred[..., 0], y[..., 1]), valid)
    smoothed = avg(binary(pred[..., 1], y[..., 2]), valid)
    offset = avg((pred[..., 2].tanh() - y[..., 4]).square(), event)
    count = avg(categorical(pred[..., 3:14], y[..., 3]), event)
    pulse = avg(binary(pred[..., 56:58], y[..., 9:11]).mean(-1), valid)
    tag = avg((binary(pred[..., 58:66], y[..., 11:19]) * (1 + 8 * y[..., 11:19])).mean(-1), event)
    loss = onset * 2.5 + smoothed * 1.8 + offset * 0.05 + count * 0.25 + pulse * 0.55 + tag * 0.15
    extra = onset.detach() * 0
    if track == "hold":
        held = event * y[..., 5]
        role = avg(binary(pred[..., 14], y[..., 5]), event)
        multiplicity = avg(categorical(pred[..., 15:23], y[..., 6]), held)
        duration = avg(categorical(pred[..., 23:55], y[..., 7]), held)
        release = avg(binary(pred[..., 55], y[..., 8]), valid)
        extra = role * 0.48 + multiplicity * 0.09 + duration * 0.08 + release * 0.55
        loss = loss + extra
    return loss, torch.stack([onset, smoothed, count, offset, pulse, tag, extra])


def fuse(route, context, tokens, positive):
    # Only acoustic state at the proposed frame can enter the causal layout model.
    b, slots, t, c = context.shape
    n = b * slots
    tok = tokens.reshape(n, MEM + SPAN, 178)
    x = tok[:, :, :144]
    y = tok[:, :, 144:151]
    labels = tok[:, :, 151:159]
    legal = tok[:, :, 159:175] > 0.5
    valid = tok[:, :, 175]
    weights = tok[:, :, 176]
    at = tok[:, :, 177].long()
    context = context.reshape(n, t, c).gather(1, at.unsqueeze(-1).expand(-1, -1, c))
    # Do not pretend the padding or preceding context came from frame zero.
    context = context * valid[:, :, None]
    pred = route(x, context)
    loss = route_loss(pred, y, labels, legal, valid, weights, positive, True)
    with torch.no_grad():
        logits = pred[:, :, :16].masked_fill(~legal, -1e4)
        panel_ce = -torch.gather(logits.log_softmax(-1), 2, y[:, :, :1].long()).squeeze(-1)
        w = valid / y[..., 4].clamp(min=1)
        metrics = torch.stack(
            [
                (panel_ce * w).sum(),
                w.sum(),
                ((logits.argmax(-1) == y[..., 0]) * valid).sum(),
                valid.sum(),
            ]
        )
    return loss, metrics


def load_music(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = Music(ck["track"])
    net.load_state_dict(ck["music"])
    route = None
    if "route" in ck:
        route = Route(ck["track"])
        route.load_state_dict(ck["route"])
        route.to(device).eval()
    return net.to(device).eval(), route, ck["epoch"]
