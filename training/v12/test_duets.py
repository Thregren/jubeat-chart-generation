"""Musical support, shoulder room, and the measured result of two-tap responses."""

import unittest
from copy import deepcopy

import numpy as np

from v11.test_v11 import bare
from v11.texture import capacity
from v12 import GRACE
from v12.budget import prepare_holds
from v12.duets import ANSWER, CONTINUE, DOUBLE, LINKED, accompany, cues, phrases
from v12.figures import accompaniment
from v12.hands import DISTANCE, audit
from v12.intensity import rapid_budget
from v12.motion import answer
from v12.repair import Layout


def example(wide=(8, 9, 10, 11), tempo=90, anchors=1):
    t = list(range(100, 100 + 44 * tempo, tempo))
    r = [[] for _ in t]
    r[5] = [t[35]] * anchors
    k = [2 if i in (2, *wide) else max(1, len(r[i])) for i in range(len(t))]
    p = bare(t, r, "EXT", k)
    p.update(
        level=10.3,
        grid=dict(period=tempo),
        accent=np.zeros(len(t)),
        end=t[-1] + 220,
        release_grace=GRACE,
    )
    p["accent"][2] = -2
    return p


def at(t, a, b):
    return [[t, key, 0, -1] for key in (a, b)]


class ResponseTests(unittest.TestCase):
    def test_natural_four_steps_keep_voices_and_counts(self):
        p = example()
        before = deepcopy(p)
        q = prepare_holds(p)
        self.assertEqual(q["paired_accents"], [8, 9, 10, 11])
        self.assertEqual(q["hand_edits"]["revoiced_doubles"], 0)
        for key in ("counts", "times", "releases"):
            self.assertEqual(p[key], before[key])
            self.assertEqual(q[key], p[key])
        self.assertTrue(np.all(cues(q)[8:12] & LINKED))
        self.assertEqual((cues(q)[8:12] & CONTINUE).tolist(), [0, CONTINUE, CONTINUE, CONTINUE])

    def test_a_borrowed_accent_preserves_chord_histogram_and_times(self):
        p = example((8, 9, 10))
        old = p["counts"].copy()
        q = prepare_holds(p)
        self.assertEqual(q["hand_edits"]["revoiced_doubles"], 1)
        self.assertEqual(q["paired_accents"], [7, 8, 9, 10])
        self.assertEqual([q["counts"][i] for i in (2, 7)], [1, 2])
        self.assertEqual(sorted(q["counts"]), sorted(old))
        self.assertEqual(p["counts"], old)
        self.assertEqual(q["times"], p["times"])
        self.assertEqual(q["releases"], p["releases"])
        self.assertGreaterEqual(capacity(q, np.array(q["counts"])).min(), 0)

    def test_do_not_borrow_a_loud_chord_or_rewrite_a_retry(self):
        p = example((8, 9, 10))
        p["accent"][2] = 1
        q = prepare_holds(p)
        self.assertEqual(q["paired_accents"], [8, 9, 10])
        p["accent"][2] = -3
        moves = []
        _, ids = accompany(dict(p, hold_intent={}), [4] * len(p["counts"]), moves)
        self.assertEqual(ids, [8, 9, 10])
        self.assertEqual(moves, [])

    def test_no_unsolicited_pair_or_spending_a_reserved_contact(self):
        for p in (example(()), example((8,)), example(tempo=30)):
            self.assertFalse(accompany(p, [4] * len(p["times"]), [])[1])
        p = example()
        room = [4] * len(p["times"])
        room[9] = 1
        bounds, paired = accompany(p, room, [])
        self.assertEqual(bounds[9], 1)
        self.assertNotIn(9, paired)
        self.assertFalse(prepare_holds(dict(p, level=7))["paired_accents"])

    def test_two_anchors_require_ext_and_a_slower_part(self):
        p = example(anchors=2)
        room = [2] * len(p["times"])
        self.assertEqual(accompany(p, room, [])[1], [8, 9, 10, 11])
        self.assertFalse(accompany(dict(p, slot="ADV"), room, [])[1])
        self.assertFalse(accompany(example(tempo=59, anchors=2), room, [])[1])
        self.assertFalse(accompany(example(anchors=3), room, [])[1])

    def test_three_step_cell_requires_a_regular_pulse(self):
        def options(t):
            return list(
                phrases(
                    np.array(t),
                    np.ones(2, bool),
                    np.ones(3, bool),
                    np.full(3, 90),
                    90,
                    np.zeros(3),
                    [],
                    4,
                )
            )

        self.assertIn((0, 3), [(a, b) for _, a, b, _ in options([60, 140, 225])])
        for t in [[60, 140, 226], [60, 119, 178]]:
            self.assertEqual([b - a for _, a, b, _ in options(t)], [2, 2])

    def test_no_answer_in_a_mixed_or_saturated_phrase(self):
        t = list(range(0, 350, 50))
        p = bare(t, [[300]] + [[] for _ in t[1:]], "EXT", [1, 2, 2, 2, 2, 1, 1])
        self.assertFalse((cues(p) & ANSWER).any())
        p["counts"] = [1, 2, 1, 1, 1, 1, 1]
        self.assertEqual(cues(p).tolist(), [0, DOUBLE | ANSWER, ANSWER, ANSWER, ANSWER, ANSWER, 0])
        p["releases"][2] = [301]
        self.assertFalse((cues(p) & ANSWER).any())

    def test_links_require_two_actual_double_onsets_for_a_continuation(self):
        p = example((8, 9))
        q = prepare_holds(p)
        q["counts"][8] = 1
        self.assertFalse(cues(q)[8] & LINKED)
        self.assertTrue(cues(q)[9] & DOUBLE)
        self.assertFalse(cues(q)[9] & CONTINUE)


class HandTests(unittest.TestCase):
    def test_open_neighbors_and_shape_preference(self):
        scores = np.zeros((3, 16))
        occupied = np.zeros_like(scores, bool)
        occupied[:, 0] = True
        part = np.zeros_like(scores)
        part[1:, 2] = 1
        prior = np.zeros_like(scores)
        prior[:, [6, 7]] = 1
        answer(
            scores,
            np.full_like(scores, 500),
            occupied,
            part,
            prior,
            np.array([False, True, True]),
            np.array([DOUBLE, DOUBLE | LINKED | CONTINUE, 0]),
        )
        self.assertGreater(scores[0, 2], scores[0, 1])
        self.assertGreater(scores[1, 3], scores[1, 7])
        self.assertTrue(np.all(scores[2] == 0))

    def test_first_finger_looks_ahead_in_the_decoders_panel_order(self):
        scores = np.zeros((1, 16))
        age = np.zeros_like(scores)
        age[0, [2, 3]] = 500
        reserved = np.zeros_like(scores, bool)
        reserved[0, 0] = True
        prev = np.zeros_like(scores)
        prev[0, [6, 7]] = 1
        answer(
            scores,
            age,
            reserved,
            np.zeros_like(scores),
            prev,
            np.array([False]),
            np.array([DOUBLE | LINKED | CONTINUE]),
        )
        self.assertGreater(scores[0, 2], scores[0, 3])

    def test_geometry_never_forces_a_new_anchor_or_a_wide_shape(self):
        scores = np.zeros((2, 16))
        prior = np.zeros_like(scores)
        prior[:, [0, 15]] = 1
        occupied = np.zeros_like(scores, bool)
        occupied[:, 4] = True
        part = np.zeros_like(scores)
        part[:, 2] = 1
        answer(
            scores,
            np.full_like(scores, 500),
            occupied,
            part,
            prior,
            np.ones(2, bool),
            np.array([DOUBLE | LINKED | CONTINUE, DOUBLE | LINKED]),
        )
        np.testing.assert_allclose(scores[0], scores[1])

    def test_a_rapid_double_can_turn_around_one_panel_without_changing_size(self):
        original = [[0, 0, 400, 4], [120, 1, 0, -1], *at(174, 5, 6)]
        layout = Layout(original, {1})
        self.assertEqual(layout.occupied_actions([0])[0]["rapid_same_hand"], 1)
        self.assertEqual(layout.share_work("EXT", 9.7), 1)
        self.assertEqual(layout.pivots, 1)
        self.assertEqual(layout.occupied_actions([0])[0]["rapid_same_hand"], 0)
        result = layout.output()
        self.assertEqual(result[:2], original[:2])
        self.assertEqual(DISTANCE[result[2][1]][result[3][1]], 1)
        self.assertFalse(audit(result)[0])
        for protected in ({1, 2}, {1, 3}):
            self.assertEqual(Layout(original, protected).share_work("EXT", 9.7), 0)

    def test_rapid_allowance_tracks_actual_accompaniment(self):
        goal = dict(during=50, rapid=5)
        budgets = [rapid_budget(goal, 1, n, 0.6) for n in range(101)]
        self.assertEqual(budgets, sorted(budgets))
        self.assertEqual(budgets[16], 0)
        self.assertEqual(budgets[50], 3)
        self.assertEqual(budgets[-1], 3)

    def test_measurements_reject_gaps_and_releases(self):
        a = at(80, 2, 3)
        b = at(215, 6, 7)
        c = at(350, 10, 11)
        h = [[0, 0, 500, 1]]
        summary = accompaniment(h + a + b + c)
        self.assertEqual(summary["linked_doubles"], 2)
        self.assertEqual(summary["double_runs_three"], 1)
        self.assertEqual(summary["double_runs_regular"], 1)
        self.assertEqual(summary["linked_free"], 2)
        self.assertEqual(summary["linked_compact"], 2)
        self.assertEqual(summary["linked_uniform"], 2)
        self.assertEqual(accompaniment(h + a + at(216, 6, 7))["linked_doubles"], 0)
        self.assertEqual(accompaniment([[0, 0, 218, 1]] + a + b)["pure_doubles"], 1)
        self.assertEqual(accompaniment(h + a + [[140, 4, 0, -1]] + b)["linked_doubles"], 0)
        self.assertEqual(accompaniment(h + a + [[140, 4, 305, 5]] + b)["linked_doubles"], 0)

    def test_dual_sustained_fingers_with_a_response(self):
        h = [[0, 0, 500, 4], [0, 1, 500, 5]]
        a = accompaniment(h + at(100, 2, 3) + at(200, 6, 7))
        self.assertEqual(a["linked_two_holds"], 1)
        self.assertEqual(a["linked_opposite"], 1)
        self.assertEqual(a["double_runs"], 1)
        self.assertEqual(a["double_runs_three"], 0)


if __name__ == "__main__":
    unittest.main()
