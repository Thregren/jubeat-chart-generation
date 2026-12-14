"""Small original timing examples for conditional holds and three-slot level policy."""

import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np

from v11.hold_intent import prepare, propose, valid_change
from v11.hold_moves import opportunities
from v11.levels import infer, rank, recommend_levels
from v11.test_v11 import bare
from v11.train_levels import tails, viable


def proposals(p, end=None, likelihood=None):
    n = len(p["times"])
    score = np.zeros(n) if likelihood is None else np.asarray(likelihood)
    e = np.asarray(p["times"]) + 70 if end is None else np.asarray(end)
    return score, np.zeros((n, 1)), e[:, None], np.ones((n, 1), bool)


class IntentTests(unittest.TestCase):
    def check_window(self, p, k, source):
        before = deepcopy(p)
        q = propose(p, k, source)
        self.assertEqual(p, before)
        self.assertEqual(q["times"], p["times"])
        self.assertEqual(q["counts"], p["counts"])
        self.assertEqual(sorted(map(len, p["releases"])), sorted(map(len, q["releases"])))
        self.assertTrue(valid_change(p, q["releases"]))
        self.assertTrue(any(opportunities(q, k)))
        self.assertEqual(q["hold_intent"]["tag"], k)
        self.assertIs(q, propose(q, k, source))
        self.assertNotIn("link_pool", q)
        self.assertNotIn("bar_pool", q)

    def test_continuous_holds_keep_density(self):
        p = dict(
            bare([120, 220, 320, 780, 1130], [[200], [], [], [865], [1250]]),
            link_pool=[1],
            bar_pool=[2],
        )
        for key in ("hold_alternate", "hold_line"):
            self.check_window(p, key, proposals(p))

    def test_no_confident_solo_onsets(self):
        p = bare([120, 220, 320, 780, 1130], [[200], [], [], [865], [1250]])
        self.assertIs(p, propose(p, "hold_line", proposals(p, likelihood=[0, -5, -5, 0, 0])))

    def test_two_holds_with_new_musical_release(self):
        p = bare([120, 240], [[205], [450]])
        for key, end in (("relay_lr", 240), ("two_sides", 280)):
            self.check_window(p, key, proposals(p, [end, 450]))

    def test_sustained_motion_with_compatible_tail(self):
        p = bare([120, 180, 240, 300, 360], [[180], [], [], [], []], "EXT")
        for key in ("hold_opposite", "hold_slide"):
            self.check_window(p, key, proposals(p, [440, 275, 300, 360, 440]))

    def test_blocked_durations_are_never_used(self):
        p = bare([120, 240], [[205], [450]])
        z = proposals(p, [240, 450])
        z[-1][:] = False
        self.assertIs(p, propose(p, "relay_lr", z))
        self.assertIs(p, propose(p, "two_sides", proposals(p, [1650, 450])))

    def test_do_not_convert_mixed_chords_or_increase_overlaps(self):
        p = bare([120, 240, 360], [[200], [315], [480]], k=[2, 2, 2])
        self.assertIs(p, propose(p, "two_sides", proposals(p, [300, 420, 480])))
        self.assertFalse(valid_change(p, [[430], [450], [480]]))

    def test_unrequested_and_tap_sets_do_not_invoke_inference(self):
        p = bare([120, 240], [[205], [450]])
        q = bare([120, 240], [[], []])
        for control in ({}, {"BSC": "knight"}, {"BSC": "arrow_opposite"}):
            self.assertIs(prepare([p], control, None, None)[0], p)
        self.assertIs(prepare([q], {"BSC": "two_sides"}, None, None)[0], q)


class RatingTests(unittest.TestCase):
    choices = np.array([[1, 4, 7], [2, 4, 8], [3, 6, 9.1], [5, 7, 9.4], [5, 9, 10.9]])

    def test_all_directions_are_ordered_for_extreme_and_mixed_predictions(self):
        for p in np.random.default_rng(1412).uniform(-1, 12, (65, 3)):
            results = []
            for move in ("casual", "auto", "challenge"):
                a = rank(self.choices, p, move)
                self.assertTrue(np.all(np.diff(a, axis=1) >= 0))
                self.assertEqual(len(np.unique(a, axis=0)), len(a))
                self.assertTrue(all(any(np.array_equal(z, u) for u in self.choices) for z in a))
                results.append(a[0])
            self.assertTrue(np.all(np.diff(results, axis=0) >= 0))

    def test_invalid_requests_are_rejected(self):
        for c, p, s in [
            (self.choices, [2, np.nan, 3], "auto"),
            (self.choices, [2, 4, 10], "bad"),
            ([[3, 2, 8]], [3, 4, 6], "auto"),
            ([[0, 5, 10]], [2, 3, 4], "auto"),
        ]:
            with self.assertRaises(ValueError):
                rank(c, p, s)
        with self.assertRaises(ValueError):
            infer({"scale": np.ones(3)}, "tap", [1, 2, np.inf])

    def test_track_routing_and_overrides(self):
        response = ([[3, 6, 9]], [3.2, 6.1, 9.0])
        with (
            patch("v11.levels.from_audio", return_value=response) as new,
            patch("profiles.recommend", return_value=response) as base,
        ):
            self.assertEqual(recommend_levels("tap", [], None)[-1], "shared-tap")
            self.assertEqual(recommend_levels("tap", [], None, original=True)[-1], "v1")
            self.assertEqual(recommend_levels("hold", [], None)[-1], "v1")
            self.assertEqual(new.call_count, 1)
            self.assertEqual(base.call_count, 2)

    def test_quartiles_do_not_use_evaluation_rows(self):
        fit = np.array([[3, 4, 5], [4, 6, 8], [6, 8, 10]])
        valid = np.array([[1, 3, 4], [4, 6, 8], [6, 8, 10]])
        np.testing.assert_equal(tails(fit, valid), [-1, 0, 1])
        border = dict(
            mae=0.5,
            within_one=0.65,
            rho=0.6,
            light=dict(mae=0.5, bias=0.2),
            intense=dict(mae=0.5, bias=-0.2),
        )
        self.assertFalse(viable(border, dict(border, mae=0.42, within_one=0.56)))
        self.assertTrue(viable(border, dict(border, mae=0.43)))


if __name__ == "__main__":
    unittest.main()
