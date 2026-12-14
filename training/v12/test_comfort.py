"""Musical difficulty constraints, separate from the mechanical hand solver."""

import unittest
from copy import deepcopy

import numpy as np

from v11.test_v11 import bare
from v11.texture import feasible
from v12.budget import prepare_holds
from v12.hands import audit
from v12.intensity import ease, load
from v12.motion import steer
from v12.phrasing import shape_chords
from v12.repair import Layout


class LoadTests(unittest.TestCase):
    def test_compact_pair_only_when_another_attack_falls_inside(self):
        scores = np.zeros((3, 16))
        partial = np.zeros_like(scores)
        partial[:, 0] = 1
        steer(
            scores,
            np.full_like(scores, 999),
            np.zeros_like(scores, bool),
            partial,
            np.zeros_like(scores),
            np.array([1, 1, 1]),
            np.full(3, 2),
            np.ones(3, bool),
            pair_gap=np.array([60, 3, -60]),
        )
        self.assertEqual(np.flatnonzero(scores[0] > 0).tolist(), [1, 4, 5])
        self.assertFalse(scores[1:].any())

    def test_one_attack_not_one_per_held_finger_or_chord_key(self):
        notes = [
            [0, 0, 300, 3],
            [0, 4, 300, 7],
            [75, 6, 0, -1],
            [150, 1, 0, -1],
            [150, 3, 0, -1],
            [240, 5, 0, -1],
            [297, 8, 0, -1],
        ]
        # Deliberate crossing in a hand witness. Geographical side and hand
        # assignment are different statistics. Arrow tips never become anchors.
        poses = [(75, 17, 64, 0), (150, 17, 10, 0), (240, 49, 0, 0)]
        observed = load(notes[::-1], poses)
        self.assertEqual(observed["during"], 3)
        self.assertEqual(observed["chord_during"], 1)
        self.assertEqual(observed["same_side"], 2)
        self.assertEqual(observed["peak_same_side"], 2)
        self.assertEqual(observed["same_hand"], 1)
        self.assertEqual(observed["pairs_with_work"], 1)
        self.assertEqual(observed["same_side_pairs"], 1)
        self.assertEqual(observed["both_sides"], 0)
        self.assertEqual(observed["release_side"], 1)
        self.assertEqual(observed["peak_inside_keys"], 4)
        self.assertEqual(observed["mean_hold_ms"], 1000)
        self.assertIsNone(load(notes)["same_hand"])
        self.assertIsNone(load(notes)["rapid_same_hand"])

    def test_fast_followups_count_actions_on_the_same_anchor_only(self):
        # Two fingers sharing the hold do not double the count. Exactly
        # 60 ticks for two actions, or 135 ticks for three, is included.
        notes = [[0, 0, 390, 2], [0, 4, 390, 6]]
        times = [70, 130, 200, 265, 337, 390]
        poses = []
        for t, p in zip(times, (1, 5, 8, 9, 2, 6), strict=True):
            notes.append([t, p, 0, -1])
            poses.append((t, 17 | (1 << p), 0, 0))
        data = load(notes, poses)
        self.assertEqual(data["same_hand"], 5)
        self.assertEqual(data["rapid_same_hand"], 3)
        # Crossing the centre line can free the anchored hand.
        poses[1] = (130, 17, 32, 0)
        self.assertEqual(load(notes, poses)["rapid_same_hand"], 0)

    def test_new_hold_resets_the_fast_followup_counter(self):
        notes = [
            [0, 0, 338, 4],
            [320, 1, 0, -1],
            [355, 0, 620, 4],
            [375, 5, 0, -1],
        ]
        data = load(notes, [(320, 3, 0, 0), (375, 33, 0, 0)])
        self.assertEqual(data["same_hand"], 2)
        self.assertEqual(data["rapid_same_hand"], 0)

    def test_adjacent_windows_do_not_double_count(self):
        notes = [[0, 0, 2600, 4], [0, 3, 2600, 7], [100, 5, 0, -1], [2500, 6, 0, -1]]
        observed = load(notes)
        self.assertEqual(observed["both_sides"], 2)
        self.assertEqual(observed["pairs_with_work"], 1)
        self.assertEqual(observed["same_side_pairs"], 0)
        self.assertEqual(observed["peak_inside_keys"], 1)
        self.assertEqual(observed["peak_same_side"], 1)
        self.assertEqual(load([[200, 1, 0, -1]])["mean_hold_ms"], 0)

    def test_lighten_busy_tail_preserve_quiet_phrase_and_all_starts(self):
        p = bare([100, 220, 340, 460, 580, 700], [[570], [], [], [], [], [1350]])
        p.update(level=3, accent=np.zeros(6))
        original = deepcopy(p)
        traces = {100: {150: 0.0, 220: 0.1, 460: 0.0}, 700: {820: 0.0}}
        q = prepare_holds(p, traces)
        np.testing.assert_array_equal(q["times"], p["times"])
        self.assertEqual(q["releases"], [[220], [], [], [], [], [1350]])
        self.assertEqual(q["hand_edits"]["eased_groups"], 1)
        self.assertEqual(p["releases"], original["releases"])
        self.assertEqual(q["counts"], p["counts"])

    def test_paired_hold_with_no_musical_exit_can_free_one_finger(self):
        p = bare([100, 240, 380, 520], [[650, 650], [], [], []], "ADV", [2, 1, 1, 1])
        q = ease(p, {100: {650: 0, 125: 0}})
        self.assertEqual(q["releases"][0], [650])
        self.assertEqual(q["freed_fingers"], 1)
        self.assertEqual(q["counts"][0], 2)
        self.assertEqual(p["releases"][0], [650, 650])
        p["releases"][0] = [650, 720]
        with self.assertRaises(ValueError):
            prepare_holds(p, {})

    def test_optional_chords_cannot_reoccupy_a_hand(self):
        p = bare([100, 240, 380, 520], [[500], [], [], []], "ADV", [1, 2, 2, 1])
        p.update(level=6, accent=np.arange(4))
        q = prepare_holds(p, {100: {500: 0}})
        self.assertEqual(q["counts"], [1] * 4)
        self.assertTrue(feasible(q, np.ones(4, dtype=int)))
        self.assertFalse(feasible(q, np.array([1, 2, 1, 1])))

    def test_same_figure_keeps_a_musical_tail_within_the_expert_range(self):
        p = bare(list(range(100, 901, 100)), [[900]] + [[] for _ in range(8)], "EXT")
        p.update(level=10.4)

        def end(choices):
            r = ease(p, {100: {900: 0.0, **choices}})
            return r["releases"][0]

        self.assertEqual(end({500: 0.0}), [900])
        p.update(slot="ADV", level=6)
        self.assertEqual(end({500: 0.0}), [500])
        self.assertEqual(end({500: 20.0}), [900])  # No credible alternative
        self.assertEqual(end({140: -0.4}), [900])  # Tail would be too short
        self.assertEqual(p["releases"][0], [900])

    def test_retry_rebuilds_room_for_shifted_hold_without_easing_it_away(self):
        p = bare([100, 240, 380, 520], [[300], [], [], []], "ADV", [1, 1, 2, 2])
        p.update(level=6, accent=np.arange(4))
        original = prepare_holds(p, {})
        retry = dict(original, hold_intent={"tag": "hold_slide"}, releases=[[600], [], [], []])
        q = prepare_holds(retry, {100: {240: 0}})
        self.assertEqual(q["releases"], retry["releases"])
        self.assertEqual(q["counts"], [1, 1, 1, 1])
        self.assertEqual(q["hand_edits"]["trimmed_taps"], 2)
        self.assertFalse(feasible(q, np.array([1, 1, 2, 1])))

    def test_free_side_handoff_preserves_hints_and_future_panel_reservations(self):
        notes = [[0, 0, 360, 4], [360, 1, 0, -1], [500, 2, 0, -1]]
        fixed = Layout(notes, {1})
        fixed.ease_releases()
        self.assertEqual(fixed.output(), notes)
        layout = Layout(notes, set())
        layout.ease_releases()
        new = layout.output()
        self.assertEqual(layout.release_handoffs, 1)
        self.assertEqual(load(new)["release_side"], 0)
        self.assertNotEqual(new[1][1], 2)
        self.assertEqual(new[0], notes[0])
        self.assertEqual(new[2], notes[2])
        self.assertFalse(audit(new)[0])


class ChordTests(unittest.TestCase):
    def shape(self, level=6, light=0.90, **kw):
        t = list(range(0, 12000, 120))
        k = [1, 2, 3, 4, 6] * 20
        p = bare(t, [[] for _ in t], "EXT", k)
        p.update(
            level=level,
            light=light,
            end=12100,
            accent=np.arange(100, dtype=float),
            onset_confidence=np.ones(100),
            hand_room=[10] * 100,
            release_grace=-1,
            **kw,
        )
        return shape_chords(p, {"counts": [0.6, 0.3, 0.07, 0.02, 0.005, 0.005]})

    def test_level_and_character_matter_and_cannot_be_undone(self):
        q = self.shape()
        k = np.array(q["counts"])
        self.assertEqual(len(k), 100)
        self.assertEqual(k.max(), 4)
        self.assertEqual((k >= 2).sum(), 18)
        self.assertEqual((k >= 3).sum(), 5)
        self.assertTrue(feasible(q, k))
        k[np.flatnonzero(k == 1)[0]] = 2
        self.assertFalse(feasible(q, k))
        self.assertEqual(max(self.shape(level=3)["counts"]), 2)
        self.assertEqual(max(self.shape(light=0.1)["counts"]), 4)
        self.assertEqual(max(self.shape(level=10.0)["counts"]), 6)

    def test_pickup_is_never_a_chord_or_a_decoration(self):
        q = self.shape(light=0.0, pickups=[11880])
        self.assertEqual(q["counts"][-1], 1)
        self.assertEqual(q["hand_room"][-1], 1)
        k = np.array(q["counts"])
        k[-1] = 2
        self.assertFalse(feasible(q, k))

    def test_only_requested_shape_can_exceed_automatic_width(self):
        q = self.shape(light=0.0, requested="cross5")
        k = np.ones(100, int)
        k[5] = 5
        self.assertTrue(feasible(q, k))
        k[8] = 5
        self.assertFalse(feasible(q, k))
        k[8] = 1
        k[5] = 6
        self.assertFalse(feasible(q, k))


if __name__ == "__main__":
    unittest.main()
