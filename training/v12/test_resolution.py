"""Check entry order, duration evidence and sustained hand clearance."""

import unittest

import numpy as np

from v11.test_v11 import bare
from v12.motion import steer
from v12.resolution import coordinate, resolve


class ResolutionTests(unittest.TestCase):
    def test_an_existing_sustained_note_can_offer_its_release(self):
        ends = np.array([220, 340, 460])
        costs = np.array([0.0, -0.3, -0.8])
        self.assertEqual(coordinate(130, ends, costs, [(10, 460, 1)]).argmax(), 2)
        self.assertEqual(coordinate(130, ends, costs, [(10, 100, 1)]).argmax(), 0)
        np.testing.assert_array_equal(costs, [0, -0.3, -0.8])

    def test_existing_future_head_does_not_pull_a_clean_release_later(self):
        ends = np.array([220, 340, 460])
        for scores in ([0.0, -0.2, -0.3], [0.0, 0.4, -0.3]):
            actual = coordinate(100, ends, np.asarray(scores), [(220, 460, 1)])
            self.assertEqual(ends[actual.argmax()], 220)

    def test_brief_overlap_and_strong_independent_melody(self):
        ends = np.array([260, 410, 460])
        prior = [(100, 460, 1)]
        self.assertEqual(coordinate(220, ends, np.array([2.7, 0, 0]), prior).argmax(), 2)
        self.assertEqual(coordinate(220, ends, np.array([0.1, 6.0, 0]), prior).argmax(), 1)

    def test_align_inside_a_rest_without_moving_an_attack(self):
        p = bare([100, 220, 850], [[460], [580], []])
        ends = {100: {460: 0, 580: 0.1}, 220: {580: 0}}
        q = resolve(p, ends)
        self.assertEqual(q["releases"], [[580], [580], []])
        self.assertEqual(q["shared_cutoffs"], 1)
        self.assertEqual(p["releases"][0], [460])
        self.assertEqual(q["times"], p["times"])
        self.assertEqual(q["counts"], p["counts"])

    def test_no_lengthening_across_any_attack_or_its_release_margin(self):
        for middle in (460, 510, 580, 590):
            p = bare([100, 220, middle, 800], [[460], [580], [], []])
            traces = {100: {460: 0, 580: 0.1}, 220: {580: 0}}
            self.assertEqual(resolve(p, traces)["releases"], p["releases"])

    def test_an_unsupported_alternative_or_an_existing_relay_is_protected(self):
        p = bare([100, 220, 750], [[460], [580], []])
        for traces in ({}, {100: {460: 0}, 220: {580: 0, 460: 10}}):
            self.assertEqual(resolve(p, traces)["releases"], p["releases"])
        q = bare([100, 220, 580], [[460], [580], [700]])
        traces = {100: {460: 0}, 220: {580: 0, 460: 0}}
        self.assertEqual(resolve(q, traces)["releases"], q["releases"])

    def test_no_joint_change_cuts_three_or_more_accompaniment_attacks(self):
        p = bare([100, 220, 510, 600, 690], [[460], [760], [], [], []])
        traces = {100: {460: 0}, 220: {760: 0, 460: 0}}
        self.assertEqual(resolve(p, traces)["releases"], p["releases"])

    def test_equal_cutoff_only_prefers_neighbors_for_a_settled_hand(self):
        scores = np.zeros((4, 16))
        held = np.zeros_like(scores, bool)
        held[:, 0] = True
        ages = np.full_like(scores, 180)
        ages[-1, 0] = 48
        steer(
            scores,
            ages,
            held,
            np.zeros_like(scores),
            np.zeros_like(scores),
            np.full(4, 2),
            np.ones(4),
            np.ones(4, bool),
            side_bias=np.full(4, 0.5),
            common_gap=np.full(4, -80),
            cutoff_gap=np.array([-1, 4, 2, 0]),
        )
        np.testing.assert_allclose(scores[0], scores[1])
        self.assertEqual(np.flatnonzero(scores[2] > scores[0]).tolist(), [1, 4, 5])
        self.assertLess(scores[3, 1], scores[2, 1])


if __name__ == "__main__":
    unittest.main()
