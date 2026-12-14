"""Small onset and conditional duration heads on the frozen v1 acoustic model."""

from functools import lru_cache

import numpy as np
import torch
from torch import nn

from v11 import ROOT
from v11.hold_features import BEATS


class Sustain(nn.Module):
    def __init__(self, hd=68, pd=41):
        super().__init__()
        self.register_buffer("hm", torch.zeros(hd))
        self.register_buffer("hs", torch.ones(hd))
        self.register_buffer("pm", torch.zeros(pd))
        self.register_buffer("ps", torch.ones(pd))
        self.base = nn.Sequential(
            nn.Linear(hd, 96),
            nn.GELU(),
            nn.LayerNorm(96),
            nn.Dropout(0.18),
            nn.Linear(96, 64),
            nn.GELU(),
            nn.Dropout(0.12),
        )
        self.choice = nn.Linear(64, 6)  # onset, 1..4 holds, mixed tap
        self.condition = nn.Linear(64, 48)
        self.pair = nn.Linear(pd, 48)
        self.rank = nn.Sequential(
            nn.GELU(), nn.Dropout(0.13), nn.Linear(48, 24), nn.GELU(), nn.Linear(24, 1)
        )
        self.prior = nn.Linear(64, len(BEATS))

    @torch.no_grad()
    def normalize(self, h, p, m):
        self.hm.copy_(h.mean(0))
        self.hs.copy_(h.std(0).clamp(min=0.08))
        a = p[m].float()
        self.pm.copy_(a.mean(0))
        self.ps.copy_(a.std(0).clamp(min=0.08))

    def forward(self, head, pairs, mask, indices=None):
        z = self.base(((head - self.hm) / self.hs).clamp(-5, 5))
        scores = self.choice(z)
        if indices is not None:
            z = z[indices]
        # Relative beat classes share an acoustic scorer. An invalid release is
        # masked before normalization and never sampled in the decoder.
        features = ((pairs - self.pm) / self.ps).clamp(-5, 5)
        mixed = self.pair(features) + self.condition(z)[:, None, :]
        logits = self.rank(mixed).squeeze(-1) + 0.4 * self.prior(z)
        return scores, logits.masked_fill(~mask, -1.0e4)


@lru_cache(maxsize=4)
def load_heads(directory=None):
    directory = directory or ROOT / "weights"
    ck = torch.load(directory / "sustain.pt", map_location="cpu", weights_only=True)
    if not np.array_equal(np.array(ck["beats"]), BEATS):
        raise ValueError("hold vocabulary changed")
    models = []
    for params in ck["states"]:
        net = Sustain()
        net.load_state_dict(params)
        models.append(net.eval())
    if not models:
        raise ValueError("no sustain networks")
    return tuple(models)


@torch.inference_mode()
def predict(models, head, pairs, valid):
    inputs = (torch.from_numpy(head), torch.from_numpy(pairs).float(), torch.from_numpy(valid))
    scores, logits = zip(*(m(*inputs) for m in models))
    return torch.stack(scores).mean(0).numpy(), torch.stack(logits).mean(0).numpy()
