"""Verify conditional long-note movement and arrow placement on invented music."""

from collections import Counter
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
import torch

from core import SEED

from assessment import playback_checks
from networks import Route
from rules import Chart
from v11.decoder import decode
from v11.ergonomics import finish
from v11.generate import generate, requests
from v11.hold_moves import ARROW_CONTROLS, LONG_CONTROLS, apply_arrow, guide
from v11.test_v11 import bare, chart


def example(name):
    if name in ("hold_line", "hold_alternate"):
        return bare([120, 210, 300], [[201], [290], [395]])
    if name in ("hold_slide", "hold_opposite"):
        return bare([120, 180, 240, 300, 360], [[450], [], [], [], []])
    if name == "two_sides":
        return bare([120, 240], [[380], [470]])
    if name == "relay_lr":
        return bare([120, 240], [[240], [470]])
    raise ValueError(name)


class HoldMovements(TestCase):
    def setUp(self):
        torch.manual_seed(SEED)
        torch.set_num_threads(1)

    @patch("v11.ergonomics.angle_prior", return_value=np.zeros((16, 16)))
    def test_existing_sustains_support_configured_moves(self, _):
        net = Route("hold").eval()
        cases = []
        for key in sorted(LONG_CONTROLS - ARROW_CONTROLS):
            for k in range(16):
                p = dict(example(key), candidate=k, guide={}, returns=[], replies=[])
                cases.append(guide(p, key, SEED))
        raw, _ = decode(cases, net)
        ok = Counter()
        for p, notes in zip(cases, raw, strict=True):
            key = p["hold_hint"]["tag"]
            c, checks = finish(chart(notes))
            self.assertFalse(checks["unresolved"])
            tags = {t[0] for t in Chart(c).detect()}
            ok[key] += int(key in tags)
            self.assertEqual(
                [e for _, _, e, _ in c["notes"] if e], [e for v in p["releases"] for e in v]
            )
        self.assertEqual(len(ok), 6)
        for name, n in ok.items():
            self.assertEqual(n, 16, name)

    @patch("v11.ergonomics.angle_prior", return_value=np.zeros((16, 16)))
    def test_arrows_never_move_a_start_or_release(self, _):
        for key in sorted(ARROW_CONTROLS):
            notes = [[120, 0, 480, 1]] if key == "full_arrow" else [[120, 0, 480, 1], [120, 3, 480, 7]]
            c, checks = finish(chart(notes))
            row = dict(chart=c, checks=checks)
            apply_arrow(row, key)
            out = row["chart"]
            self.assertEqual([r[:3] for r in notes], [r[:3] for r in out["notes"]])
            self.assertIn(key, {t[0] for t in Chart(out).detect()})
            self.assertFalse(row["checks"]["tip_blocked"])
            playback_checks(out)

    def test_absent_musical_structure_does_not_invent_holds(self):
        p = dict(bare([120], [[310]]), guide={}, returns=[], replies=[])
        for key in LONG_CONTROLS:
            self.assertIs(guide(p, key, SEED), p)

    def test_requested_slots_are_unambiguous(self):
        self.assertEqual(
            requests(["ADV=knight", "ext=arrow_opposite"]), dict(ADV="knight", EXT="arrow_opposite")
        )
        with self.assertRaises(ValueError):
            requests(["knight", "EXT=rows"])
        with self.assertRaises(ValueError):
            requests(["XXX=rows"])
        with self.assertRaises(ValueError):
            requests(["EXT=missing"])

    def test_invalid_tap_request_is_rejected_before_loading_audio(self):
        with self.assertRaisesRegex(ValueError, "hold-only"):
            generate("/no-audio", "./unused-test-target", "tap", controls={"EXT": "two_sides"})


if __name__ == "__main__":
    main()
