"""Data-free checks of the last handoff in an automatic EXT chart."""

import unittest
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from unittest.mock import Mock, patch

from core import SLOTS

from rules import Chart
from v11.generate import select_controls
from v11.test_v11 import bare, chart
from v12 import GRACE, SYNC
from v12.generate import verify
from v12.recovery import actions, alternatives, eligible, evidence, finalize, recover
from v12.recovery_study import compare, edits
from v12.repair import recheck


def example(*, paired=False, copies=1):
    notes, costs, times, releases = [], {}, [], []
    for j in range(copies):
        start = 100 + j * 480
        old = start + 360
        costs[start] = {old: 0.1, old - 90: 0.4}
        notes.append([start, 0, old, 3])
        if paired:
            notes.append([start, 12, old, 15])
        times.append(start)
        releases.append([old] * (2 if paired else 1))
        for k in range(4):
            tick = old - 90 + k * 45
            notes.append([tick, 4 + k, 0, -1])
            times.append(tick)
            releases.append([])
    p = bare(times, releases, "EXT")
    p.update(level=10.1, endings=costs, release_grace=GRACE)
    return p, dict(chart(notes), level=10.1)


class EligibilityTests(unittest.TestCase):
    def setUp(self):
        self.p, self.c = example()

    def test_scope_is_exactly_one_expert_band(self):
        for level in (10, 10.1, "10.4"):
            self.assertTrue(eligible(dict(self.p, level=level)))
        for level in (9, 9.9, 10.5, 10.9):
            self.assertFalse(eligible(dict(self.p, level=level)))
        for p in (dict(self.p, slot="ADV"), dict(self.p, slot="BSC"), dict(self.p, track="tap")):
            self.assertIsNone(recover(p, self.c, set()))

    def test_manual_requests_and_all_parts_of_a_chain_are_preserved(self):
        for intent in (
            dict(frames=[1], automatic=False),
            dict(frames=[0, 1, 2], automatic=True),
            dict(frames=[1, 2], answer=[0], automatic=True),
        ):
            self.assertIsNone(recover(dict(self.p, hold_intent=intent), self.c, set()))
        self.assertIsNone(recover(dict(self.p, requested="four_h"), self.c, set()))
        self.assertIsNone(recover(self.p, self.c, {(100, 460)}))

    def test_both_endpoints_need_evidence_with_bounded_loss(self):
        for scores in ({}, {370: 0}, {460: 0}, {460: 0.25, 370: 1.26}):
            self.assertIsNone(recover(dict(self.p, endings={100: scores}), self.c, set()))
        self.p["endings"][100] = {460: 0.25, 370: 1.25}
        self.assertIsNotNone(recover(self.p, self.c, set()))

    def test_no_change_through_the_inclusive_grace_interval(self):
        self.p["endings"][100] = {460: 0, 415 - GRACE: 0}
        self.assertFalse(list(alternatives(self.p, set(), {415})))
        self.p["endings"][100][415 - GRACE - 1] = 0
        self.assertEqual(len(list(alternatives(self.p, set(), {415}))), 1)

    def test_bound_on_beats_and_release_tolerance(self):
        self.p["endings"][100] = {460: 0, 460 - 120 - SYNC: 0, 460 - 120 - SYNC - 1: 0}
        offered = list(alternatives(self.p, set(), {415}))
        self.assertEqual([-r[1] for r in offered], [460 - 120 - SYNC])

    def test_half_length_and_minimum_duration(self):
        self.p["grid"]["period"] = 220
        self.p["endings"][100] = {460: 0, 279: 0, 280: 1}
        self.assertEqual([-r[1] for r in alternatives(self.p, set(), {415})], [280])
        self.p["releases"][0] = [260]
        self.p["endings"][100] = {260: 0, 184: 0, 185: 1}
        self.assertEqual([-r[1] for r in alternatives(self.p, set(), {225})], [185])

    def test_no_cut_across_another_head_or_common_release(self):
        for tick, tail in [(459, 600), (425, 500), (220, 462), (220, 370)]:
            plan = bare([100, tick], [[460], [tail]], "EXT")
            plan["endings"] = self.p["endings"]
            self.assertEqual(list(alternatives(plan, set(), {415})), [])

    def test_dense_slice_cannot_lose_five_held_attacks(self):
        p = bare([100, 370, 385, 400, 415, 430], [[460]] + [[]] * 5, "EXT")
        p["endings"] = self.p["endings"]
        self.assertFalse(list(alternatives(p, set(), {415})))

    def test_do_not_cut_at_or_after_the_contact(self):
        self.assertFalse(list(alternatives(self.p, set(), {370})))
        self.assertFalse(list(alternatives(self.p, set(), {460 - SYNC})))

    def test_tie_prefers_closer_release(self):
        self.p["endings"][100] = {460: 0, 350: 0.2, 370: 0.2}
        p, _, _ = recover(self.p, self.c, set())
        self.assertEqual(p["releases"][0], [370])


class EvidenceTests(unittest.TestCase):
    def test_count_the_releasing_hand_through_the_last_tick(self):
        for release, expected in [(160 - GRACE, {160}), (160 - GRACE - 1, set())]:
            notes = [[10, 0, release, 3], [110, 4, 0, -1], [160, 5, 0, -1]]
            poses = [(110, 17, 0, 0), (160, 33, 0, 0)]
            self.assertEqual(actions(notes, poses)[1], set())
            self.assertEqual(actions(notes, poses, margin=True)[1], expected)

    def test_a_reduction_in_one_window_alone_is_insufficient(self):
        p, c = example()
        _, after, _ = recover(p, c, set())
        old, new = evidence(c["notes"]), evidence(after["notes"])
        self.assertTrue(new.improves(old))
        self.assertFalse(replace(new, through=old.through).improves(old))
        self.assertFalse(replace(new, rapid=old.rapid).improves(old))
        self.assertFalse(replace(new, rapid={400}).improves(old))

    def test_no_added_reach_or_work_and_no_lost_double_run(self):
        p, c = example()
        old = evidence(c["notes"])
        new = evidence(recover(p, c, set())[1]["notes"])
        for field in ("effort", "peak", "high"):
            self.assertFalse(replace(new, **{field: getattr(old, field) + 1}).improves(old))
        for field in ("musical", "contact"):
            busy = dict(getattr(new, field), same_hand=20)
            self.assertFalse(replace(new, **{field: busy}).improves(old))
        self.assertFalse(replace(new, musical=dict(new.musical, linked_doubles=1)).improves(old))

    def test_missing_or_invalid_path(self):
        self.assertIsNone(evidence([]))
        self.assertIsNone(evidence([[100, 0, 460, 3], [205, 0, 0, -1]]))


class RecoveryTests(unittest.TestCase):
    def test_exact_sweep_geometry_and_position_survive(self):
        p, c = example()
        old = deepcopy((p, c))
        q, d, stats = recover(p, c, set())
        self.assertEqual((p, c), old)
        self.assertEqual(q["releases"][0], [370])
        self.assertEqual(stats["recovery_rapid"], 1)
        self.assertEqual(stats["recovery_through"], 1)
        self.assertEqual(c["notes"][1:], d["notes"][1:])
        for z in (c, d):
            self.assertIn(("four_h", 370, 505), [(k, a, b) for k, a, b, _ in Chart(z).detect()])
        verify(q, d)
        with self.assertRaisesRegex(ValueError, "locked plan"):
            verify(p, d)

    def test_paired_fingers_and_budget_per_chart(self):
        p, c = example(paired=True, copies=3)
        q, d, stats = recover(p, c, set())
        self.assertEqual(stats["recovery_groups"], 2)
        self.assertEqual(stats["recovery_heads"], 4)
        self.assertEqual(stats["recovery_ticks"], 180)
        for row in q["releases"]:
            self.assertLessEqual(len(set(row)), 1)
        self.assertEqual(edits(c, d)["changed_groups"], 2)
        verify(q, d)

    def test_fallback_keeps_a_protected_figure(self):
        p, c = example()
        with patch("v12.recovery.gestures", side_effect=[Counter(held=1), Counter()]):
            self.assertIsNone(recover(p, c, set()))

    def test_only_selected_entry_changes_and_is_rescored(self):
        p, c = example()
        p.update(hand_edits={})
        options = [dict(times=[10], releases=[[25]]), dict(times=[11], releases=[[24]]), p, p]
        original = dict(chart=c, checks=recheck(c, {}))
        rows = [None, None, original, original]

        def score(plans, charts, layout):
            result, checks = layout(charts[0], plans[0])
            return [dict(chart=result, checks=checks, estimated=9)]

        with patch("v12.recovery.refine", side_effect=score):
            finalize(options, rows, [0, 1, 2])
        self.assertIs(options[3], p)
        self.assertIs(rows[3], original)
        self.assertEqual(rows[2]["checks"]["rapid_same_hand"], 0)
        self.assertEqual(rows[2]["checks"]["recovery_groups"], 1)
        self.assertEqual(rows[2]["estimated"], 9)
        verify(options[2], rows[2]["chart"])

    def test_explicit_controls_bypass_final_review(self):
        pipeline = Mock()
        options = [dict(slot=slot) for slot in SLOTS]
        rows = [dict(missing=False) for _ in options]
        with (
            patch("v11.generate.optional_controls", return_value=(options, rows, {})),
            patch("v11.generate.choose", return_value=[0, 1, 2]),
        ):
            select_controls([], 1, {"ADV": "four_h"}, 1, None, None, None, True, pipeline)
            pipeline.finalize.assert_not_called()
            select_controls([], 1, {}, 1, None, None, None, False, pipeline)
            pipeline.finalize.assert_called_once_with(options, rows, [0, 1, 2])


class RecoveryStudyTests(unittest.TestCase):
    def test_grouped_counts_and_grade_strings(self):
        p, c = example(paired=True)
        _, d, _ = recover(p, c, set())
        report = compare({1: c}, {1: d}, {1: dict(c, level="10.1")})
        self.assertEqual(report["changed_heads"], 2)
        self.assertEqual(report["metrics"]["four_h"]["after"], 1)
        self.assertEqual(report["metrics"]["rapid_same_hand"]["error_after"], 1)
        self.assertEqual(report["metrics"]["rapid_same_hand"]["error_before"], 0)

    def test_no_paired_summary_with_missing_chart_or_grade(self):
        _, c = example()
        for target in ({}, {1: dict(c, level=10.2)}, {1: dict(c, track="tap")}):
            with self.assertRaises(ValueError):
                compare({1: c}, {1: c}, target)

    def test_reject_lost_attack_moved_panel_split_or_inverted_tail(self):
        _, c = example(paired=True)
        for i, field, value in [
            (0, 1, 1),
            (1, 3, 14),
            (1, 2, 0),
            (0, 2, 400),
            (0, 2, 500),
            (0, 2, 200),
        ]:
            bad = deepcopy(c)
            bad["notes"][i][field] = value
            with self.assertRaises(ValueError):
                edits(c, bad)
        with self.assertRaises(ValueError):
            edits(c, dict(c, notes=c["notes"][:-1]))
