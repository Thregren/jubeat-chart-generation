"""Check opt-in accents against the original 200-rule detector and movement limits."""

import unittest

import numpy as np

from core import SEED

from assessment import playback_checks
from rules import Chart
from v11.accents import EXPLICIT, restrict
from v11.ergonomics import contacts
from v11.generate import CONTROLS, requests
from v11.motifs import BANK, draw
from v11.retention import inspect_motifs
from v11.test_v11 import chart


class AccentTests(unittest.TestCase):
    def test_distinct_requests(self):
        self.assertFalse(BANK.keys() & EXPLICIT.keys())
        self.assertEqual(34, len(EXPLICIT))
        self.assertEqual(74, len(CONTROLS))
        for key in sorted(EXPLICIT):
            self.assertEqual({"ADV": key}, requests(["ADV=" + key]))

    def test_geometry_timing_and_retention(self):
        rng = np.random.default_rng(SEED)
        for key, (m, k, *_) in EXPLICIT.items():
            with self.subTest(key=key):
                for i in range(50):
                    dt = {"roll3": 20, "rapid_four": 20, "sweep_corner": 48}.get(key, 30)
                    gaps = [dt] * (m - 1)
                    if key == "missing_step":
                        gaps = [30, 60] if i % 2 else [60, 30]
                    times = np.cumsum([120, *gaps]).tolist()
                    seq = draw(key, rng, gaps)
                    self.assertEqual(len(seq), m * k)
                    self.assertEqual(len(set(seq)), m * k - int(key == "sweep_corner"))
                    self.assertTrue(all(0 <= p < 16 for p in seq))
                    c = chart([[times[j // k], p, 0, -1] for j, p in enumerate(seq)])
                    playback_checks(c)
                    self.assertEqual(contacts(c["notes"])["unresolved"], 0)
                    found = Chart(c).detect()
                    self.assertIn(key, [v[0] for v in found])
                    p = dict(times=times, phrase_plan=[dict(tag=key, start=0)])
                    self.assertEqual(1, inspect_motifs(p, found)[0][key])

    def test_no_spanning_release_or_double_use(self):
        def flags(key, t, k, rel):
            m = EXPLICIT[key][0]
            win = np.lib.stride_tricks.sliding_window_view(np.asarray(k), m)
            return restrict(key, np.array(t), win, np.ones(len(win), bool), dict(releases=rel)).tolist()

        self.assertFalse(flags("sweep_corner", list(range(0, 8 * 44, 44)), [1] * 8, [[]] * 8)[0])
        self.assertTrue(flags("sweep_corner", list(range(0, 8 * 45, 45)), [1] * 8, [[]] * 8)[0])
        self.assertFalse(flags("missing_step", [0, 28, 60], [1] * 3, [[]] * 3)[0])
        self.assertTrue(flags("missing_step", [0, 28, 84], [1] * 3, [[]] * 3)[0])
        self.assertEqual(
            flags("sweep16", [0, 100, 200, 300, 400], [2] * 5, [[100], [], [], [], []]), [False, False]
        )
        self.assertEqual(
            flags("sweep16", [0, 100, 200, 300, 400], [2] * 5, [[99], [], [], [], []]), [False, True]
        )
        self.assertEqual(flags("sweep16", [0, 100, 200, 300], [1] * 4, [[]] * 4), [False])
        key = next(k for k, v in EXPLICIT.items() if v[1] >= 5)
        self.assertEqual(flags(key, [0, 80, 160], [5] * 3, [[80], [], []]), [False, False, True])
        self.assertEqual(flags(key, [0, 50, 160], [5] * 3, [[], [], []]), [False, False, True])
