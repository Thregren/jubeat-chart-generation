"""Tests of rhythmic evidence before long roles and panels are fixed."""

import unittest
from copy import deepcopy

import numpy as np

from v11.hold_features import candidates
from v12.expression import policies
from v12.sequences import BEAT, HALF, emphasize, runs, select


def data(t, period=120, duration=BEAT):
    times = np.array(t)
    ends, valid = candidates(times, {"period": period}, int(times[-1] + 400))
    heads = np.full(len(t), -0.5)
    tails = np.full_like(ends, -5.0, dtype=float)
    tails[:, duration] = 2.0
    return times, period, heads, tails, ends, valid


def choices(args, *, level=9.5, slot=2, groups=24):
    times, period, *scores = args
    return select(times, period, slot, level, *scores, groups)


class TimingTests(unittest.TestCase):
    def test_one_beat_series_selects_longest_whole_passage(self):
        t = np.arange(100, 1020, 120)
        p = data(t)
        self.assertEqual(choices(p), [(BEAT, tuple(range(8)))])
        self.assertEqual(choices(p, groups=11)[0][0], BEAT)
        self.assertEqual(len(choices(p, groups=11)[0][1]), 4)
        self.assertEqual(choices(p, groups=9), [])
        self.assertEqual(choices(p, slot=0, level=3), [])
        self.assertEqual(choices(data(t[:3])), [])

    def test_half_beats_use_the_existing_release_vocabulary(self):
        args = data([100, 160, 221, 280], duration=HALF)
        self.assertEqual(choices(args), [(HALF, (0, 1, 2, 3))])
        self.assertEqual(choices(args, slot=0, level=5), [])
        # A proposed release can snap to the next onset and still be too
        # irregular to function as part of the phrase.
        t = data([100, 160, 226, 280], duration=HALF)
        self.assertEqual(choices(t), [])
        self.assertEqual(choices(data([100, 160, 280, 340], duration=HALF)), [])

    def test_skip_offbeats_only_if_the_grade_allows_it(self):
        p = data([100, 160, 220, 340, 400, 460])
        self.assertEqual(choices(p), [(BEAT, (0, 2, 3, 5))])
        self.assertEqual(choices(p, slot=1, level=6), [(BEAT, (0, 2, 3, 5))])
        self.assertEqual(choices(p, slot=1, level=5), [])
        self.assertEqual(choices(p, slot=0, level=6), [])
        busy = data([100, 140, 180, 220, 340, 400, 460])
        self.assertEqual(choices(busy, slot=1, level=9), [])
        self.assertEqual(choices(busy, slot=2, level=8), [])
        self.assertEqual(choices(busy), [(BEAT, (0, 3, 4, 6))])

    def test_tempo_and_physical_minimum_both_apply(self):
        p = data([100, 150, 200, 250], period=100, duration=HALF)
        self.assertEqual(choices(p), [(HALF, (0, 1, 2, 3))])
        self.assertEqual(choices(p, slot=1, level=8), [])
        self.assertEqual(choices(data([100, 140, 180, 220], 80, HALF)), [])

    def test_each_transition_and_the_final_note_need_valid_endpoints(self):
        p = data([100, 220, 340, 460])
        t, _, _, _, e, valid = p
        valid[1, BEAT] = False
        self.assertEqual(list(runs(t, e, valid, 2, 10, 8)), [])
        valid[1, BEAT] = True
        valid[-1] = False
        self.assertEqual(choices(p), [])

    def test_strong_beats_cannot_hide_a_missing_note_or_an_unlikely_release(self):
        args = data([100, 220, 340, 460])
        h, d = args[2:4]
        h[:] = 6.0
        h[1] = -7.0
        self.assertEqual(choices(args), [])
        h[1] = 1.0
        d[2, HALF] = 8.0
        self.assertEqual(choices(args), [])
        d[2, HALF] = -5.0
        h[:] = -3
        self.assertEqual(choices(args), [])

    def test_give_a_later_phrase_space_and_limit_total_budget(self):
        first = np.arange(100, 560, 120)
        args = data(np.r_[first, first + 570])
        self.assertEqual(len(choices(args)), 1)
        args = data(np.r_[first, first + 960])
        self.assertEqual(len(choices(args)), 2)
        args = data(np.concatenate([first + i * 960 for i in range(20)]))
        selected = choices(args, groups=100)
        self.assertEqual(sum(len(ix) for _, ix in selected), 24)


class RoleTests(unittest.TestCase):
    def test_change_only_logits_and_keep_the_last_duration_free(self):
        t, _, _, d, ends, valid = data(np.arange(100, 1580, 120))
        h = np.zeros((len(t), 6))
        old = deepcopy((h, d, ends, valid))
        extra = emphasize([(BEAT, (1, 2, 3, 4))], h, d, t, ends, valid, 2, 12, np.zeros(len(t)))
        self.assertEqual(extra, 0)
        self.assertTrue(np.all(h[1:5, 0] > 0))
        self.assertTrue(np.all(h[1:5, 1] > h[1:5, 5]))
        np.testing.assert_array_equal(h[5:], old[0][5:])
        self.assertGreater(d[1, BEAT], d[4, BEAT])
        self.assertGreater(d[1, HALF], old[1][1, HALF])
        self.assertGreater(d[4, BEAT + 6], old[1][4, BEAT + 6])
        np.testing.assert_array_equal((ends, valid), old[2:])

    def test_extra_groups_only_when_a_phrase_promotes_lower_ranked_heads(self):
        t, _, _, d, ends, valid = data(np.arange(100, 7200, 120))
        h = np.zeros((len(t), 6))
        h[:8, 0] = -2.5
        parts = [(BEAT, tuple(range(8)))]
        extra = emphasize(parts, h, d, t, ends, valid, 1, 24, np.zeros(len(t)))
        self.assertEqual(extra, 1)
        self.assertLessEqual(float(h[:8, 0].max()), 1.0)
        self.assertEqual(emphasize([], h, d, t, ends, valid, 1, 24, np.zeros(len(t))), 0)

    def test_inference_records_the_proposed_part_without_mutating_model_inputs(self):
        times, period, _, d, ends, valid = data(np.arange(100, 9700, 120))
        h = np.zeros((len(times), 6))
        h[:, 0] = -0.4
        h[:8, 0] = 0.8
        details = {}
        for slot, level in (("BSC", 3), ("ADV", 7), ("EXT", 10)):
            s = ("BSC", "ADV", "EXT").index(slot)
            policy = policies(np.zeros((1800, 304), "f"), 10000, details)
            opts = policy(slot, level)
            change = opts.pop("adapt")
            before = deepcopy((h, d, ends, valid, opts))
            change(times, {"period": period}, s, 33, {"rates": [0, 0, 0.6]}, h, d, ends, valid, opts)
            for new, old in zip((h, d, ends, valid), before[:4], strict=True):
                np.testing.assert_array_equal(new, old)
            self.assertEqual(opts, before[-1])
            self.assertEqual(details[s]["measured_phrases"] > 0, level >= 4)
            self.assertLessEqual(details[s]["phrase_heads"], 24)
            self.assertLessEqual(details[s]["target_groups"], len(times) // 3)


if __name__ == "__main__":
    unittest.main()
