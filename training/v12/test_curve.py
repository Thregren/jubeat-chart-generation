"""Calibration on synthetic timings. Never load a trained model or a source chart."""

import unittest
from copy import deepcopy

import numpy as np

from core import SLOTS

from v11.test_v11 import bare
from v12.curve import KNOTS, curve, release_policy, table
from v12.intensity import connect, inner_room, limits, load
from v12.motion import hold_pressure, share_center, steer
from v12.repair import Layout
from v12.study import GESTURES, LOAD, compare, grade_band, measure


class GradeTests(unittest.TestCase):
    def test_all_playable_grades_and_decimal_interpolation(self):
        for slot in SLOTS:
            self.assertEqual(len(KNOTS[slot]), len(table()["values"][slot]))
            for i in range(10, 110):
                goal = curve(slot, i / 10)
                self.assertTrue(all(np.isfinite(v) and v >= 0 for v in goal.values()))
                self.assertTrue(
                    all(
                        goal[k] <= 1
                        for k in (
                            "side_ratio",
                            "hand_ratio",
                            "chord_ratio",
                            "line",
                            "slide",
                            "alternate",
                            "opposite",
                        )
                    )
                )
                self.assertLessEqual(limits(slot, i / 10)[0], limits(slot, i / 10)[1])
        for key, x in curve("EXT", 9.7).items():
            self.assertAlmostEqual(x, (curve("EXT", 9.6)[key] + curve("EXT", 9.8)[key]) / 2)

    def test_low_manual_ratings_do_not_use_expert_load(self):
        for slot in SLOTS:
            self.assertEqual(limits(slot, 2), (0, 0))
            self.assertEqual(limits(slot, 4), limits("BSC", 4))
        self.assertLess(limits("ADV", 8)[0], limits("EXT", 8)[0])
        self.assertLess(limits("EXT", 8)[1], limits("EXT", 10.6)[1])
        self.assertGreater(release_policy("BSC", 3)["space"], release_policy("EXT", 10.6)["space"])

    def test_two_sided_candidate_cost_keeps_accents_and_limits_excess(self):
        p = {"slot": "EXT", "level": 10.3, "times": [100, 36100]}

        def cost(side, same=7, rapid=0, both=0):
            checks = dict(
                same_side=side,
                during=50,
                same_hand=same,
                rapid_same_hand=rapid,
                peak_same_side=2,
                both_sides=both,
                release_side=4,
                hand_cost=0,
                high_effort=0,
            )
            return hold_pressure(p, checks)

        self.assertLess(cost(15), cost(0))
        self.assertLess(cost(15), cost(35))
        self.assertLess(cost(15), cost(15, same=22))
        self.assertLess(cost(15), cost(15, rapid=4))
        self.assertLess(cost(15), cost(15, both=15))

    def test_hold_pair_can_share_an_anchor_only_before_another_attack(self):
        n = 4
        scores = np.zeros((n, 16))
        held = np.zeros_like(scores, bool)
        held[:, 0] = True
        common_gap = np.array([0, 3, 4, 20])
        steer(
            scores,
            np.full_like(scores, 999),
            held,
            np.zeros_like(scores),
            np.zeros_like(scores),
            np.full(n, 2),
            np.ones(n),
            np.ones(n, bool),
            common_gap=common_gap,
            side_bias=np.full(n, 0.50),
        )
        np.testing.assert_array_equal(scores[0], scores[1])
        np.testing.assert_array_equal(scores[2], scores[3])
        self.assertEqual(np.flatnonzero(scores[2] > scores[1]).tolist(), [1, 4, 5])

    def test_graded_doubles_require_a_real_accent(self):
        p = bare(list(range(0, 1500, 100)), [[1399]] + [[] for _ in range(14)], "EXT")
        p.update(level=10.4, accent=np.arange(15))
        room = [4] * 15
        self.assertEqual(inner_room(p, room)[0][1:14], [1] * 13)
        p["counts"][1:14] = [2] * 13
        allowed, _ = inner_room(p, room)
        self.assertEqual(allowed[13], 2)
        self.assertLessEqual(sum(v > 1 for v in allowed[1:14]), 2)
        self.assertEqual(room, [4] * 15)
        p.update(level=4, slot="BSC")
        self.assertEqual(inner_room(p, room)[0][1:14], [1] * 13)

    def test_supported_double_phrase_spends_two_slots(self):
        ts = list(range(100, 1900, 60))
        p = bare(ts, [[ts[-1]]] + [[] for _ in ts[1:]], "EXT")
        p.update(level=10.6, accent=np.arange(len(ts)))
        room = [4] * len(ts)
        for i in (4, 5, 12):
            p["counts"][i] = 2
        allowed, paired = inner_room(p, room)
        self.assertEqual(paired, [4, 5])
        self.assertEqual(allowed[4:6], [2, 2])
        self.assertLessEqual(sum(k == 2 for k in allowed), 3)
        room[5] = 1
        self.assertFalse(inner_room(p, room)[1])
        room[5] = 4
        p["times"][5] += 10
        self.assertFalse(inner_room(p, room)[1])

    def test_only_unbroken_pairs_under_a_common_hold_count(self):
        def pair(t):
            return [[t, p, 0, -1] for p in (2, 3)]

        hold = [[0, 0, 450, 1]]
        run = hold + pair(100) + pair(235)
        self.assertEqual(load(run)["linked_doubles"], 1)
        self.assertEqual(load(hold + pair(100) + pair(236))["linked_doubles"], 0)
        self.assertEqual(load(run + [[160, 6, 0, -1]])["linked_doubles"], 0)
        self.assertEqual(
            load(hold + pair(100) + [[230, 2, 300, 6], [230, 3, 0, -1]])["linked_doubles"], 0
        )


class RelayTests(unittest.TestCase):
    def test_free_hand_bias_is_symmetric_and_looks_back_to_the_anchor(self):
        scores = np.zeros((4, 16))
        held = np.zeros_like(scores, bool)
        held[:, 0] = True
        held[3, 3] = True
        age = np.full_like(scores, 999)
        age[:, 0] = [100, 100, 30, 100]
        age[1:3, 4] = 60
        share_center(scores, age, held)
        self.assertGreater(scores[0, 5], scores[0, 4])
        self.assertLess(scores[1, 5], scores[0, 5])
        np.testing.assert_array_equal(scores[2], scores[0])
        np.testing.assert_array_equal(scores[:, 3::4], 0)
        np.testing.assert_array_equal(scores[3], 0)
        mirror = np.arange(16) ^ 3
        other = np.zeros_like(scores)
        share_center(other, age[:, mirror], held[:, mirror])
        np.testing.assert_array_equal(other[:, mirror], scores)

    def test_share_a_rapid_answer_and_preserve_a_single_accent(self):
        notes = [[100, 0, 560, 4], [155, 1, 0, -1], [210, 5, 0, -1]]
        layout = Layout(notes, set())
        before, events = layout.occupied_actions([0])
        self.assertEqual(events, {155: False, 210: True})
        self.assertEqual(layout.share_work("EXT", 9.7), 1)
        after, events = layout.occupied_actions([0])
        self.assertEqual(events, {155: False})
        self.assertEqual(after["rapid_same_hand"], 0)
        self.assertEqual(after["during"], before["during"])
        self.assertEqual(layout.colors, [0, 1, 6])
        self.assertEqual(layout.share_work("EXT", 9.7), 0)
        self.assertEqual(Layout(notes, {1, 2}).share_work("EXT", 9.7), 0)
        self.assertEqual(Layout(notes[:2], set()).share_work("EXT", 9.7), 0)

    def test_free_hand_moves_cannot_collide_with_a_later_tap(self):
        notes = [
            [100, 0, 560, 4],
            [155, 1, 0, -1],
            [210, 5, 0, -1],
            [310, 2, 0, -1],
            [370, 6, 0, -1],
            [445, 10, 0, -1],
        ]
        layout = Layout(notes, {1})
        self.assertEqual(layout.share_work("EXT", 9.7), 0)
        self.assertEqual(layout.output(), notes)

    def test_crowded_overlap_can_become_a_clean_relay(self):
        p = bare([100, 340, 460], [[460, 460], [800], []], "EXT")
        p.update(level=9.4)
        copy = deepcopy(p)
        q = connect(p, {100: {460: 0.0, 340: 0.3}})
        self.assertEqual(q["releases"], [[340, 340], [800], []])
        self.assertEqual(q["linked_groups"], 1)
        self.assertEqual(p, copy)

    def test_restore_shorter_tail_and_respect_already_linked_heads(self):
        p = bare([100, 340, 610, 850, 950], [[300], [610], [750], [1000], []], "ADV")
        p.update(level=8)
        # With an existing handoff a four-head phrase needs no second one.
        self.assertEqual(connect(p, {100: {300: 0, 340: 0}})["releases"], p["releases"])
        p["releases"][1] = [570]
        q = connect(p, {100: {300: 0, 340: 0.6}})
        self.assertEqual(q["releases"][0], [340])
        self.assertEqual(q["counts"], p["counts"])
        self.assertEqual(q["times"], p["times"])

    def test_never_force_unsupported_or_crowded_relay(self):
        p = bare([100, 340, 460], [[440], [800], []], "EXT")
        p.update(level=9.5)
        for choices in (None, {}, {100: {440: 0}}, {100: {440: 0, 340: 2.5}}):
            self.assertEqual(connect(p, choices)["releases"], p["releases"])
        p["counts"][1] = 4
        self.assertEqual(connect(p, {100: {440: 0, 340: 0}})["releases"], p["releases"])


class StudyTests(unittest.TestCase):
    def test_no_credit_for_unrealized_gestures(self):
        c = dict(
            slot="EXT",
            level=9.7,
            tempo=[[0, 400000]],
            bars=[0],
            beats=[0],
            notes=[
                [0, 0, 390, 1],
                [100, 2, 0, -1],
                [160, 6, 0, -1],
                [220, 10, 0, -1],
                [390, 3, 700, 7],
            ],
        )
        m = measure(c)
        self.assertEqual(m["hold_slide"], 1)
        self.assertEqual(m["relay_lr"], 1)
        self.assertEqual(m["hold_line"], 0)
        self.assertEqual(m["during"], 3)
        self.assertEqual(m["same_side"], 0)

    def test_distributions_are_ranked_only_within_a_band(self):
        def point(x, slot="EXT", level=9.4):
            return dict(
                dict.fromkeys((*LOAD, *GESTURES), 0),
                slot=slot,
                level=level,
                during=x,
                variety=0,
                long_variety=0,
            )

        a, b = point(2), point(5)
        c, d = point(1, "ADV"), point(3, "ADV")
        e, f = point(10, level=9.5), point(8, level=9.5)
        study = compare([(a, b), (b, a), (c, d), (e, f)])
        self.assertEqual(study["overall"]["charts"], 4)
        self.assertEqual(study["within_grade_gap"]["during"], 1)
        self.assertEqual(len(study["bands"]), 3)
        self.assertEqual(grade_band(10.9), "10.5–10.9")
        with self.assertRaisesRegex(ValueError, "grade"):
            compare([(a, e)])
        with self.assertRaisesRegex(ValueError, "slot"):
            compare([(a, c)])
        with self.assertRaises(ValueError):
            compare([])


if __name__ == "__main__":
    unittest.main()
