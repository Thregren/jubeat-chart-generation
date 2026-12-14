"""Incremental CPU evaluation of the frozen causal panel Transformer."""

import torch
from torch.nn import functional as F

from symbolic import MEM, SPAN


class Stepper:
    def __init__(self, net):
        if net.training:
            raise ValueError("evaluation only")
        self.net = net
        self.kv = []
        self.last = None

    def __call__(self, window, context, pos):
        if not MEM <= pos < MEM + SPAN:
            raise ValueError("wrong position")
        reset = pos == MEM
        if not reset and self.last != pos - 1:
            raise ValueError("non-consecutive step")
        self.last = pos
        net = self.net
        cols = slice(0 if reset else pos, pos + 1)
        x = net.stem(window[:, cols]) + net.positions[cols] * 0.085
        if context is not None:
            x = x + net.context(context[:, cols])
        b, n, d = x.shape
        if reset:
            self.kv = []
        for i, layer in enumerate(net.backbone[:-1]):
            if not layer.causal:
                raise ValueError("cache requires causal attention")
            q, k, v = (
                layer.att(layer.norm(x))
                .view(b, n, 3, layer.heads, d // layer.heads)
                .permute(2, 0, 3, 1, 4)
                .unbind(0)
            )
            if reset:
                self.kv.append(
                    torch.empty(
                        (2, b, layer.heads, MEM + SPAN, d // layer.heads),
                        device=x.device,
                        dtype=x.dtype,
                    )
                )
            kt, vt = self.kv[i].unbind(0)
            kt[:, :, cols].copy_(k)
            vt[:, :, cols].copy_(v)
            a = F.scaled_dot_product_attention(
                q, kt[:, :, : pos + 1], vt[:, :, : pos + 1], is_causal=reset
            )
            x = x + layer.out(a.transpose(1, 2).reshape(b, n, d))
            x = x + layer.ff(x)
        return net.output(net.backbone[-1](x[:, -1]))
