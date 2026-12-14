"""Synthetic tests for event preservation, leakage, control, timing and device-independent training."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from core import SLOTS, TAGS, events

from arrange import budget_capacity, plan_set, result_chart, tempo_grid
from assessment import compare_schedule, playback_checks, score_time, summarize
from difficulty import Triplet
from evaluate_route import metrics
from generate import export_set, select_suite
from music_data import indices, pack_route_clip, route_rows, targets
from networks import Route
from phrase_control import decorate, gesture
from prepare import decode
from routing import plan_from_chart, rollout
from symbolic import ARROWS, encode
from transcribe import pitch


def example(track="tap"):
    notes = []
    for j in range(110):
        t = 170 + j * 110
        p = j % 16
        notes.append([t, p, 0, -1])
        if track == "hold" and j in (3, 40, 66):
            notes[-1] = [t, p, t + 430, int(ARROWS[p, 0])]
        if j in (13, 28, 77):
            notes.append([t, (p + 8) % 16, 0, -1])
    return dict(
        track=track,
        id=1,
        slot="ADV",
        level=7.0,
        bars=list(range(0, 12400, 480)),
        beats=list(range(0, 12400, 120)),
        tempo=[[0, 400000]],
        notes=sorted(notes),
    )


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(17)
        torch.set_num_threads(2)

    def test_arrows(self):
        for p in range(16):
            for q in ARROWS[p]:
                c = example("hold")
                c["notes"] = [[10, p, 311, int(q)]]
                self.assertEqual(decode(events(c))["notes"], c["notes"])

    def test_complete_holds(self):
        from report_v1 import hold_pairs

        # A chord with identical start and release counts as one pair.
        ref = {"notes": [[0, 0, 90, 4], [0, 1, 90, 5], [90, 2, 220, 6]]}
        self.assertEqual(hold_pairs(ref, ref), (1.0, 2 / 3, 2 / 3))
        # Matching the two time axes separately would incorrectly accept exchanged ends.
        a = {"notes": [[0, 0, 200, 4], [40, 2, 300, 6]]}
        b = {"notes": [[0, 2, 300, 6], [40, 0, 200, 4]]}
        self.assertEqual(hold_pairs(a, b)[0], 0.0)
        # The 50 ms window includes 15 ticks on both axes and excludes 16.
        c = {"notes": [[15, 1, 185, 5], [55, 2, 316, 6]]}
        self.assertEqual(hold_pairs(a, c)[0], 0.5)
        self.assertEqual(hold_pairs(a, {"notes": [c["notes"][0]]})[0], 2 / 3)

    def test_causality(self):
        c = example()
        d = example()
        d["notes"][47][1] = (c["notes"][47][1] + 3) % 16
        x = encode(c)[0]
        x2 = encode(d)[0]
        np.testing.assert_equal(x[:48], x2[:48])
        model = Route("tap").eval()
        with torch.no_grad():
            y = model(torch.tensor(np.stack([x[:70], x2[:70]])))
        torch.testing.assert_close(y[0, :48], y[1, :48], atol=1.0e-6, rtol=1.0e-5)

    def test_rollout_state(self):
        for track in ["tap", "hold"]:
            c = example(track)
            net = Route(track).eval()
            target = plan_from_chart(c)
            out, diag, x = rollout([target], net, debug=True)
            d = dict(c, notes=out[0])
            self.assertEqual(plan_from_chart(d), target)
            self.assertEqual(decode(events(d))["notes"], d["notes"])
            np.testing.assert_allclose(encode(d)[0], x[0], atol=1e-6)
            self.assertEqual(diag["cooldown_relax"], 0)

    def test_joint(self):
        c = example("hold")
        y = targets(c, [], 2200)
        self.assertEqual(y[:, 1].sum(), 110)
        self.assertEqual(y[:, 5].sum(), 3)
        data = route_rows(c, [])
        pieces = [pack_route_clip([data] * 3, j, 1, [1.0] * 3) for j in range(6)]
        self.assertEqual(int(sum(p[0, 0, :, 175].sum() for p in pieces)), len(c["notes"]))
        self.assertLessEqual(abs(indices(np.arange(300)) * 6 - np.arange(300)).max(), 3)

    def test_capacity(self):
        t, k, h, which = budget_capacity(
            [5, 50, 80, 400, 1000], [8, 8, 2, 12, 5], [[700] * 5, [], [], [], []]
        )
        self.assertEqual(k, [8, 8, 11, 5])
        self.assertEqual(which, [0, 1, 3, 4])

    def test_all_motifs(self):
        rng = np.random.default_rng(42)
        for key in TAGS:
            c = example()
            ps = gesture(key, rng)
            w = 2 if key in ("double_four", "knight") else 1
            c["notes"] = [[300 + 45 * (j // w), p, 0, -1] for j, p in enumerate(ps)]
            self.assertGreater(metrics(c, set())[key], 0, key)

    def test_echo_conflict(self):
        p = plan_from_chart(example())
        p["echoes"] = {1: 0, 11: 0}
        _, diag = rollout([p], None)
        self.assertEqual(diag["echo_requested"], 2)
        self.assertLessEqual(diag["echo_accepted"], 1)

    def test_tempo(self):
        z = np.full((3, 1500, 66), -6, "f")
        z[:, ::20, 56] = 4
        z[:, ::80, 57] = 4
        env = np.zeros(3000, "f")
        env[::40] = 1.0
        self.assertAlmostEqual(tempo_grid(z, env)["bpm"], 150, delta=0.5)

    def test_matching(self):
        self.assertAlmostEqual(score_time([10, 20], [15], 5), 2 / 3)
        self.assertAlmostEqual(score_time([100], [115]), 1)
        self.assertAlmostEqual(score_time([100], [116]), 0)
        for tr in ("tap", "hold"):
            c = example(tr)
            row = compare_schedule(c, plan_from_chart(c))
            self.assertEqual(row["reference_frames"], 110)
            self.assertEqual(row["f1_20"], 1.0)
            if tr == "hold":
                self.assertEqual(row["hold_f1"], 1.0)
                self.assertEqual(row["release_f1"], 1.0)
                self.assertEqual(row["hold_heads"], 3)
            row = dict(target=c["level"], wrong_f1=0.3, family="X", slot="ADV", **row)
            self.assertAlmostEqual(summarize([row])["all"]["paired_onset"]["delta"], 0.7)

    def test_suite_selection(self):
        levels = [3.0, 6.0, 6.2] * 2
        grades = [4.0, 6.3, 6.1, 3.0, 5.6, 8.0]
        choices = [dict(slot=s, level=lv) for s, lv in zip(SLOTS * 2, levels)]
        cs = [dict(notes=[1] * 100) for _ in choices]
        self.assertEqual(select_suite(choices, cs, grades), [3, 4, 2])

    def test_triplet_policy(self):
        y = np.array([[2, 4, 6], [3, 6, 9], [4, 7, 10], [6, 9, 10.7]])
        leaves = np.array([[1, 1], [1, 2], [3, 2], [3, 4]])
        cat = Triplet(y, leaves)
        w = cat.posterior(leaves[1])
        np.testing.assert_allclose(w, [0.25, 0.5, 0.25, 0])
        args = (w @ y, leaves[1], "0.5")
        rec = cat.rank(*args)
        self.assertEqual(len(np.unique(rec, axis=0)), 3)
        self.assertTrue(np.all(cat.rank(*args, "casual")[0] <= rec[0]))
        self.assertTrue(np.all(cat.rank(*args, "challenge")[0] >= rec[0]))
        with self.assertRaises(ValueError):
            cat.posterior(np.array([8, 8]))

    def test_transcription_timeline(self):
        # A mock transcriber returns the position of each native 256-sample
        # hop. Verify timing after many 142-hop splices, through the last frame.
        class Mock:
            def run(self, out, inputs):
                b = next(iter(inputs.values()))
                z = np.repeat(b[:, ::256], 88, axis=-1)
                return z, z

        n = 50 * 130
        with patch("transcribe.session", return_value=Mock()):
            x = np.arange(22050 * 130, dtype="f") / 22050 / 130
            y = pitch(x, n)
        self.assertEqual(y.shape, (n, 176))
        np.testing.assert_allclose(y[:, 0], np.arange(n) / n, atol=0.00026)

    def test_independent_of_padding(self):
        p = plan_from_chart(example("hold"))
        q = example("hold")
        q["notes"] = q["notes"][:60]
        short = plan_from_chart(q)
        before, _ = rollout([short], None)
        after, _ = rollout([p, short], None)
        self.assertEqual(before[0], after[1])

    def test_invalid_timing(self):
        c = dict(example("hold"), end=12600)
        self.assertTrue(playback_checks(c))
        with self.assertRaises(ValueError):
            playback_checks(dict(c, track="tap"))
        with self.assertRaises(ValueError):
            playback_checks(dict(c, end=400))
        with self.assertRaises(ValueError):
            playback_checks(dict(c, notes=[[5, 1, 0, -1], [312, 1, 0, -1]]))
        with self.assertRaises(ValueError):
            playback_checks(dict(c, notes=[[5, 1, 700, 2], [450, 1, 0, -1]]))

    def test_three_chart_export(self):
        # Neither the official chart archive nor a trained model is needed.
        n = 1000
        z = np.full((3, n, 66), -4.0, "f")
        z[:, :, 2] = 0
        z[:, ::10, :2] = 5
        z[:, ::20, 56] = 4
        z[:, ::80, 57] = 5
        z[:, :, 3] = 4
        z[:, ::50, 14] = 5
        z[:, :, 15] = 3
        z[:, ::20, 55] = 3
        x = np.zeros((n, 304), "f")
        x[:, 124] = 0.3
        x[:5, 124] = -2
        x[::10, 128] = 1
        env = np.zeros(n * 2, "f")
        env[::20] = 1

        def prior(track, slot, level):
            return dict(
                rates=[level * 0.52, level * 0.62, 0.31],
                counts=np.array([0.95, 0.05] + [0] * 9),
                prevalence=np.zeros(8),
            )

        with (
            TemporaryDirectory() as tmp,
            patch("arrange.profile", prior),
            patch("phrase_control.profile", prior),
        ):
            for track in ("tap", "hold"):
                levels = [3.0, 6.0, 9.0]
                plans = plan_set(z, None, x, env, levels, track, 42)
                copies = [decorate(p, x, request="knight") for p in plans]
                out, _ = rollout(copies, None)
                cs = [result_chart(a, b) for a, b in zip(copies, out)]
                folder = Path(tmp) / track
                result = export_set(folder, copies, cs, levels, dict(track=track))
                self.assertEqual([c["slot"] for c in result["charts"]], list(SLOTS))
                self.assertTrue(all((c["longs"] > 0) == (track == "hold") for c in result["charts"]))
                self.assertTrue(all(c["techniques"]["knight"] > 0 for c in result["charts"]))
                for slot in SLOTS:
                    self.assertEqual(
                        decode(json.loads((folder / (slot + ".events.json")).read_text()))["track"],
                        track,
                    )
                with self.assertRaises(FileExistsError):
                    export_set(folder, copies, cs, levels, {})


if __name__ == "__main__":
    unittest.main()
