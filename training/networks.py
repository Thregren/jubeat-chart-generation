"""Small causal Transformer, independent per suite. No name or chart ID inputs."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from symbolic import DIM, MEM, SPAN, TAGS


class Block(nn.Module):
    def __init__(self, dim=128, heads=4, causal=True, p=0.12):
        super().__init__()
        self.heads = heads
        self.causal = causal
        self.norm = nn.LayerNorm(dim)
        self.att = nn.Linear(dim, 3 * dim)
        self.out = nn.Sequential(nn.Linear(dim, dim), nn.Dropout(p))
        self.ff = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(p),
            nn.Linear(dim * 4, dim),
            nn.Dropout(p),
        )

    def forward(self, x):
        b, t, c = x.shape
        q, k, v = (
            self.att(self.norm(x))
            .view(b, t, 3, self.heads, c // self.heads)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        y = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        x = x + self.out(y.transpose(1, 2).reshape(b, t, c))
        return x + self.ff(x)


def positions(length, dim):
    x = np.arange(length)[:, None] * 10000 ** (-np.arange(0, dim, 2) / dim)
    return torch.from_numpy(np.stack([np.sin(x), np.cos(x)], -1).reshape(length, dim).astype("f"))


class Route(nn.Module):
    def __init__(self, track):
        super().__init__()
        self.track = track
        self.stem = nn.Linear(DIM, 128)
        self.register_buffer("positions", positions(SPAN + MEM, 128))
        self.context = nn.Linear(128, 128, bias=False)
        nn.init.zeros_(self.context.weight)
        self.backbone = nn.Sequential(*[Block() for _ in range(4)], nn.LayerNorm(128))
        self.output = nn.Linear(128, 16 + len(TAGS) + (16 + 16 * 6 + 32 if track == "hold" else 0))

    def forward(self, x, audio=None):
        h = self.stem(x) + self.positions[: x.shape[1]] * 0.085
        if audio is not None:
            h = h + self.context(audio)
        return self.output(self.backbone(h))


def train_device():
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not visible. Launch outside the constrained sandbox.")
    return "mps"


def cpu_state(net):
    return {k: v.detach().cpu() for k, v in net.state_dict().items()}


def load_route(track, checkpoint, device="cpu"):
    net = Route(track)
    obj = torch.load(checkpoint, weights_only=True, map_location="cpu")
    assert obj["track"] == track
    net.load_state_dict(obj["state"])
    return net.to(device).eval()


def components(pred, y):
    # The model sees no labels. Use the target head only to index position-specific losses.
    target = y[..., 0].long()
    logits = pred[..., :16]
    tag_hat = pred[..., 16:24]
    optional = None
    if pred.shape[-1] > 24:
        role = torch.gather(pred[..., 24:40], -1, target.unsqueeze(-1)).squeeze(-1)
        arrow = (
            pred[..., 40:136]
            .reshape(*target.shape, 16, 6)
            .gather(-2, target[..., None, None].expand(*target.shape, 1, 6))
            .squeeze(-2)
        )
        duration = pred[..., 136:168]
        optional = role, arrow, duration
    return logits, tag_hat, optional


def route_loss(output, y, labels, legal, valid, weights, positive, aux=True):
    logits, tags, extra = components(output, y)
    masked = logits.masked_fill(~legal, -1e4)
    ce = F.cross_entropy(masked.flatten(0, 1), y[..., 0].long().flatten(), reduction="none").reshape_as(
        valid
    )
    importance = valid * weights
    per_frame = importance / y[..., 4].clamp(min=1)
    loss = (ce * per_frame).sum() / per_frame.sum().clamp(min=0.1)
    if aux:
        active = importance * (y[..., 5] == 0)
        raw = F.binary_cross_entropy_with_logits(tags, labels, pos_weight=positive, reduction="none")
        loss = loss + 0.45 * (raw.mean(-1) * active).sum() / active.sum().clamp(min=0.1)
    if extra is not None:
        role, arrow, duration = extra
        bce = F.binary_cross_entropy_with_logits(role, y[..., 1], reduction="none")
        arrow_loss = F.cross_entropy(arrow.flatten(0, 1), y[..., 2].long().flatten(), reduction="none")
        len_loss = F.cross_entropy(duration.flatten(0, 1), y[..., 3].long().flatten(), reduction="none")
        long = importance * y[..., 1]
        loss = loss + 0.4 * (importance * bce).sum() / importance.sum().clamp(min=0.1)
        loss = loss + ((arrow_loss * 0.18 + len_loss * 0.14) * long.flatten()).sum() / long.sum().clamp(
            min=1.0
        )
    return loss
