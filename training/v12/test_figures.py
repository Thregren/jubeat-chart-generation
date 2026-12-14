"""Observed gestures, clear paths and room for a response in a held phrase."""

import unittest
from copy import deepcopy

import numpy as np

from v11.test_v11 import bare, chart
from v12.arrows import line_tips, pair_bias
from v12.chains import ends_for, load_windows
from v12.figures import observe, summarize
from v12.intensity import space_relays
from v12.study import GESTURES, LOAD, compare
from v12.verify_report import check_seeds, combine_seeds


class SequenceTests(unittest.TestCase):
    def test_three_single_heads_do_not_imply_a_line_or_alternation(self):
        c = chart([[100, 0, 160, 4], [160, 1, 220, 5], [220, 9, 280, 13]])
        r = observe(c)
        self.assertEqual(r["solo"], 1)
        self.assertEqual(r["solo_regular"], 1)
        self.assertEqual(r["solo_half"], 1)
        self.assertEqual(r["solo_tied"], 1)
        self.assertEqual(r["hold_line"] + r["hold_alternate"], 0)
        self.assertEqual(r["solo_continued"] + r["solo_intervening"] + r["solo_mixed"], 0)

    def test_interleaving_and_mixed_heads_are_independent(self):
        c = chart(
            [
                [100, 0, 222, 4],
                [130, 6, 0, -1],
                [220, 3, 335, 7],
                [220, 11, 0, -1],
                [340, 8, 460, 12],
            ]
        )
        r = observe(c)
        for key in ("solo", "hold_alternate"):
            self.assertEqual(r[key], 1)
            self.assertEqual(r[key + "_mixed"], 1)
            self.assertEqual(r[key + "_intervening"], 1)
            self.assertEqual(r[key + "_tied"] + r[key + "_half"], 0)
        c["notes"][2][2] = 337
        self.assertEqual(observe(c)["hold_alternate_tied"], 1)
        c["notes"][3][2:] = [337, 15]
        self.assertEqual(observe(c)["solo"], 0)

    def test_reference_beat_belongs_to_the_first_head(self):
        c = chart([[100, 0, 220, 4], [220, 1, 340, 5], [340, 2, 460, 6]])
        c["tempo"].append([200, 200000])
        self.assertEqual(observe(c)["solo"], 1)
        c["tempo"][1][0] = 100
        self.assertEqual(observe(c)["solo"], 0)

    def test_long_runs_count_windows_and_songs_separately(self):
        panels = [0, 3, 4, 7, 8, 11, 12, 15]
        c = chart([[100 + 120 * i, p, 220 + 120 * i, p ^ 1] for i, p in enumerate(panels)])
        r = summarize([c, dict(c, notes=c["notes"][:-1])])["all"]
        for key in ("solo", "hold_alternate"):
            self.assertEqual(r[key], 11)
            self.assertEqual(r[key + "_charts"], 2)
            self.assertEqual(r[key + "_six"], 1)
            self.assertEqual(r[key + "_continued"], 9)
            self.assertEqual(r[key + "_tied"], 11)


class ArrowTests(unittest.TestCase):
    def test_relative_geometry_and_reflections(self):
        close = pair_bias(0, 1)
        self.assertEqual(close, pair_bias(3, 7))
        self.assertEqual(close, pair_bias(15, 14))
        self.assertGreater(close[0], close[1])
        self.assertLess(pair_bias(0, 15)[0], pair_bias(0, 15)[1])
        self.assertEqual(pair_bias(0, 15), pair_bias(3, 12))
        self.assertLess(pair_bias(0, 5)[0], close[0])

    def setUp(self):
        self.notes = [[100, 0, 220, 4], [220, 1, 340, 9], [340, 2, 460, 6]]
        self.plan = dict(times=[100, 220, 340], hold_hint=dict(tag="hold_line", frames=[0, 1, 2]))

    def test_align_a_supported_line_only(self):
        notes = deepcopy(self.notes)
        result = line_tips(notes, self.plan)
        self.assertEqual([r[3] for r in result], [4, 5, 6])
        self.assertEqual([r[:3] for r in result], [r[:3] for r in notes])
        self.assertEqual(notes, self.notes)
        self.assertEqual(observe(chart(result))["hold_line_uniform"], 1)
        self.assertIs(line_tips(notes, {}), notes)
        self.assertIs(line_tips(notes, dict(hold_hint=dict(tag="hold_alternate"))), notes)

    def test_no_common_arrow_through_an_upcoming_press(self):
        notes = deepcopy(self.notes)
        notes.insert(2, [280, 5, 0, -1])
        self.assertEqual(line_tips(notes, self.plan), notes)
        notes[2] = [350, 5, 0, -1]
        notes.sort()
        self.assertEqual(line_tips(notes, self.plan), notes)
        self.assertEqual(observe(chart(line_tips(notes, self.plan)))["tip_blocked"], 0)

    def test_observe_real_lines_and_their_windows_without_a_plan(self):
        notes = [*self.notes, [460, 3, 580, 7]]
        s = observe(chart(notes))
        self.assertEqual(s["hold_line"], 2)
        self.assertEqual(s["hold_line_continued"], 1)
        self.assertEqual(s["hold_line_regular"], 2)
        self.assertEqual(s["hold_line_uniform"], 0)
        self.assertEqual(s["hold_line_charts"], 1)
        self.assertEqual(s["relay"], 3)
        self.assertEqual(s["hold_alternate"], 0)

    def test_mirrored_corner_and_parallel_neighbor_count_by_chord(self):
        c = chart([[100, 0, 220, 4], [100, 1, 220, 5], [460, 3, 580, 2], [460, 12, 580, 13]])
        s = observe(c)
        self.assertEqual((s["corner_pair"], s["corner_opposite"]), (1, 1))
        self.assertEqual((s["horizontal_pair"], s["horizontal_parallel"]), (1, 1))
        self.assertEqual(s["two_sides"], 0)
        stats = summarize([c, dict(c, slot="ADV")])
        self.assertEqual(stats["all"]["charts"], 2)
        self.assertEqual(stats["all"]["corner_opposite"], 2)

    def test_adjacent_overlap_is_distinct_from_an_extra_attack(self):
        notes = [[100, 0, 360, 4], [220, 3, 460, 7], [340, 8, 0, -1]]
        s = observe(chart(notes))
        self.assertEqual((s["overlap"], s["two_sides"], s["two_sides_work"]), (1, 1, 1))
        self.assertEqual((s["nested"], s["two_sides_short"]), (0, 0))
        self.assertEqual(s["staggered"], 1)
        notes[0][2] = 265
        s = observe(chart(notes))
        self.assertEqual((s["two_sides_short"], s["two_sides_work"]), (1, 0))

    def test_staggered_release_within_ten_milliseconds(self):
        for end, shared, exact in ((600, 1, 1), (603, 1, 0), (604, 0, 0)):
            notes = [[100, 0, 600, 4], [220, 3, end, 7], [320, 9, 0, -1]]
            stats = observe(chart(notes))
            self.assertEqual(stats["shared_cutoff"], shared)
            self.assertEqual(stats["shared_cutoff_exact"], exact)
            self.assertEqual(stats["staggered_inside"], 1)


class VoiceTests(unittest.TestCase):
    def test_rolling_load_accounts_for_releases_and_chord_width(self):
        p = bare(
            [100, 220, 340, 460, 580, 2400, 2620],
            [[460], [], [], [580], [], [2750], []],
            "EXT",
            [1, 2, 1, 1, 1, 1, 1],
        )
        self.assertEqual(load_windows(p, p["releases"]).tolist(), [0, 2, 3, 3, 3, 3, 2])
        p["releases"][0] = [462]
        self.assertEqual(load_windows(p, p["releases"]).tolist(), [0, 2, 3, 3, 3, 3, 2])

    def test_added_last_step_cannot_extend_through_another_long_group(self):
        p = bare([100, 220, 340, 460], [[220], [340], [], [580]], "ADV")
        ends = np.asarray(p["times"])[:, None] + np.array([120, 240])
        scores = (np.ones(4), np.tile([0.0, 1.5], (4, 1)), ends, np.ones_like(ends, bool))
        self.assertEqual(ends_for(p, [0, 1, 2], scores)[0][-1], 460)
        scores[-1][2, 0] = False
        self.assertIsNone(ends_for(p, [0, 1, 2], scores))

    def test_musical_rest_preserves_work_and_limits_edits_to_isolated_ties(self):
        t = [100, 220, 400, 1050, 1700, 2350, 3000, 3650, 4300]
        rel = [[400], [], [550], [1200], [1880], [2500], [3160], [3800], [4460]]
        p = bare(t, rel, "ADV")
        p.update(end=4800, level=7.5)
        old = deepcopy(p)
        traces = {100: {400: 0.0, 220: 0.0, 280: 0.1, 390: 0.0}}
        q = space_relays(p, rel, traces)
        self.assertEqual(q["releases"][0], [280])
        self.assertEqual(p, old)
        self.assertEqual(load_windows(p, rel).tolist(), load_windows(q, q["releases"]).tolist())
        rel[2] = [1050]  # A real run of two exchanges is left alone.
        self.assertEqual(space_relays(p, rel, traces)["releases"], rel)

    def test_few_supported_positions_dont_erase_a_small_arrangement(self):
        p = bare([100, 340, 460], [[340], [460], []], "ADV")
        q = space_relays(p, p["releases"], {100: {340: 0, 220: 0}})
        self.assertIs(q, p)


class StudyTests(unittest.TestCase):
    @staticmethod
    def study(seed, changed=False):
        pairs = []
        for slot, level in (("BSC", 3), ("ADV", 7), ("EXT", 9.5)):
            ref = dict(
                dict.fromkeys((*LOAD, *GESTURES), 0),
                slot=slot,
                level=level,
                groups=1,
                holds=1,
                mean_hold_ms=500,
                hold_line=int(changed),
                variety=0,
                long_variety=int(changed),
            )
            pairs.append((dict(ref, mean_hold_ms=seed * 100), ref))
        return dict(version="unit", candidates=3, seed=seed, **compare(pairs))

    def test_repeated_estimates_share_the_same_chart_count(self):
        first = self.study(2)
        series = combine_seeds([first, self.study(3)])
        self.assertEqual(series["charts_per_seed"], 3)
        self.assertEqual(len(series["runs"]), 2)
        self.assertEqual(series["runs"][1]["mean"]["mean_hold_ms"], 300)
        series["runs"][1]["present"]["hold_line"] = 2
        with self.assertRaisesRegex(ValueError, "coverage"):
            check_seeds(first, series)

    def test_duplicate_seed_or_changed_reference_is_invalid(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            combine_seeds([self.study(1), self.study(1)])
        with self.assertRaisesRegex(ValueError, "reference"):
            combine_seeds([self.study(1), self.study(2, changed=True)])


if __name__ == "__main__":
    unittest.main()
