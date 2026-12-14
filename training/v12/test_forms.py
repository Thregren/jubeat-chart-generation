"""Synthetic four-key layouts and checks on the released aggregate priors."""

import json
import unittest
from collections import Counter
from copy import deepcopy
from itertools import combinations, permutations
from unittest.mock import patch

from core import SLOTS

from geometry import chords
from v11.generate import CONTROLS
from v11.test_v11 import bare, chart
from v12 import COOLDOWN, TRAVEL_WINDOW
from v12.form_fit import chart_counts, fitting_references, slot_table
from v12.forms import (
    KINDS,
    REPLACEABLE,
    SHAPES,
    TABLE,
    accents,
    acceptable,
    allowance,
    budget,
    choose,
    compile_rates,
    finish,
    moves,
    options,
    propose,
    rates,
    render,
)
from v12.hands import DISTANCE, TRAVEL, partitions, width
from v12.repair import locks

ODD = (0, 2, 4, 7)
TARGET = (0, 3, 4, 7)
ALL = dict.fromkeys(KINDS, (1, 1))


def hits(t, ps=ODD):
    return [[t, p, 0, -1] for p in ps]


def sample(*groups, slot="EXT"):
    times = [400 * (i + 1) for i in range(len(groups))]
    notes = [n for t, ps in zip(times, groups, strict=True) for n in hits(t, ps)]
    p = bare(times, [[] for _ in groups], slot, [len(ps) for ps in groups])
    p.update(level=9.2, accent=[1] * len(times), onset_confidence=[1] * len(times))
    return chart(notes, slot), p


def choices(c, p):
    return list(options(c, p, accents(c), locks(p)))


class GeometryTests(unittest.TestCase):
    def test_all_shapes_have_two_compact_two_finger_grips(self):
        self.assertEqual(Counter(k for k, _ in SHAPES), dict(row4=4, rect=17, square=9))
        self.assertEqual(len({ps for _, ps in SHAPES}), 30)
        for kind, ps in SHAPES:
            self.assertIn(kind, chords(ps))
            self.assertTrue(
                any(
                    left.bit_count() == 2 and max(width(left), width(right)) <= 4
                    for left, right in partitions(sum(1 << p for p in ps))
                )
            )

    def test_exhaustive_panel_displacement_and_basic_span(self):
        for ps in combinations(range(16), 4):
            for basic in (False, True):
                for _, target, _ in moves(ps, basic):
                    old, new = set(ps) - set(target), set(target) - set(ps)
                    self.assertIn(len(old), (1, 2))
                    self.assertTrue(
                        any(
                            all(DISTANCE[x][y] <= 5 for x, y in zip(old, order, strict=True))
                            for order in permutations(new)
                        )
                    )
                    if basic:
                        self.assertLessEqual(target[-1] // 4 - target[0] // 4, 1)

    def test_protect_known_shapes_symmetries_and_diagonals(self):
        for ps in (
            TARGET,
            (0, 1, 4, 5),
            (0, 1, 2, 3),
            (0, 5, 10, 15),
            (0, 4, 8, 12),
            (0, 3, 5, 6),
            (1, 4, 6, 9),
        ):
            self.assertFalse(choices(*sample(ps)), ps)

    def test_no_new_shape_on_or_just_after_a_hold(self):
        _, p = sample(ODD)
        for tail in (500, 400, 400 - TRAVEL + 1, 400 - TRAVEL):
            c = chart([[0, 12, tail, 15]] + hits(400))
            self.assertEqual(bool(choices(c, p)), tail == 400 - TRAVEL)
        c = chart([[400, 0, 640, 3]] + hits(400, ODD[1:]))
        self.assertFalse(choices(c, p))

    def test_early_taps_do_not_count_as_released_anchors(self):
        c = chart(hits(0, (15,)) + hits(40))
        a = next(accents(c))
        self.assertTrue(a.free)
        self.assertEqual(a.gap, 40)
        self.assertFalse(choices(c, sample(ODD)[1]))

    def test_protect_quick_entries_and_exits_by_difficulty(self):
        for slot in SLOTS:
            _, p = sample(ODD, slot=slot)
            boundary = max(TRAVEL, TRAVEL_WINDOW[slot] + 1)
            for direction in (-1, 1):
                for gap in (boundary - 1, boundary):
                    c = chart(sorted(hits(400) + hits(400 + direction * gap, [15])), slot)
                    self.assertEqual(bool(choices(c, p)), gap == boundary)

    def test_both_cooldown_edges_and_interior(self):
        _, p = sample(ODD)
        for direction in (-1, 1):
            for gap in (COOLDOWN - 1, COOLDOWN):
                c = chart(sorted(hits(400) + hits(400 + direction * gap, [3])))
                self.assertEqual(any(3 in z.target for z in choices(c, p)), gap == COOLDOWN)

    def test_locks_cover_entire_chords_and_both_ends_of_a_phrase(self):
        c, p = sample(ODD, ODD, ODD)
        self.assertTrue(choices(c, p))
        for field in ("returns", "replies"):
            p.update(guide={5: 2}, **{field: [(0, 2, 1)]})
            self.assertFalse(choices(c, p))

    def test_two_proposals_cannot_introduce_a_neighboring_duplicate(self):
        c, p = sample(ODD, (3, 6, 9, 11), (1, 2, 9, 10))
        for n in c["notes"][4:8]:
            n[0] = 600
        p["times"][1] = 600
        candidates = choices(c, p)
        collisions = [
            (x, y)
            for x in candidates
            for y in candidates
            if x.kind != y.kind and x.slot.tick < y.slot.tick and set(x.target) & set(y.target)
        ]
        self.assertTrue(collisions)
        for x, y in collisions:
            self.assertEqual(len(choose(p, list(accents(c)), [x, y], ALL)), 1)


class RateTests(unittest.TestCase):
    def test_audio_identity_exclusion_cannot_discard_a_valid_song(self):
        split = dict(fit_groups=["fit"], valid_groups=["dev"])
        item = dict(track="tap", match=True, sha="a", group="fit")
        records = [item, dict(item, match=False), dict(item, group="dev"), dict(item, track="hold")]
        source = [dict(sid=0, sha="a", family="fit")]
        originals = [dict(sid=i, slot=s, track="tap", val=i == 2) for i in (1, 2, 0) for s in SLOTS]

        def select(src=source, charts=originals):
            return fitting_references("tap", src, records, charts, split)

        self.assertEqual(set(select()), {(0, s) for s in SLOTS})
        for bad in (
            [],
            source * 2,
            [dict(source[0], sid=1)],
            [dict(source[0], sha="b")],
            [dict(source[0], sid=2, family="dev")],
        ):
            with self.assertRaisesRegex(ValueError, "recordings"):
                select(bad)
        with self.assertRaisesRegex(ValueError, "difficulty"):
            select(charts=originals[:-1])
        records[1]["match"] = True
        with self.assertRaisesRegex(ValueError, "recordings"):
            select()

    def test_reject_incomplete_or_impossible_opportunity_counts(self):
        profiles = json.loads(TABLE.read_text(encoding="utf-8"))["profiles"]
        with self.assertRaisesRegex(ValueError, "profile"):
            compile_rates({"tap-EXT": profiles["tap-EXT"]})
        row = profiles["hold-BSC"]
        row["repeat"]["rect"] = row["generated"]["free"] + 1
        with self.assertRaisesRegex(ValueError, "opportunities"):
            compile_rates(profiles)
        row["generated"]["active"] = -1
        with self.assertRaisesRegex(ValueError, "counts"):
            compile_rates(profiles)

    def test_first_appearance_and_repeat_are_separate_targets(self):
        c, p = sample(ODD, ODD, ODD)
        one = {**dict.fromkeys(KINDS, (0, 0)), "rect": (1, 0)}
        repeat = dict(one, rect=(0, 1))
        self.assertEqual(len(choose(p, list(accents(c)), choices(c, p), one)), 1)
        self.assertFalse(choose(p, list(accents(c)), choices(c, p), repeat))
        c, p = sample(ODD, TARGET, ODD)
        self.assertFalse(choose(p, list(accents(c)), choices(c, p), one))
        chosen = choose(p, list(accents(c)), choices(c, p), repeat)
        self.assertEqual(len(chosen), 2)
        self.assertEqual(chosen, choose(p, list(accents(c)), list(reversed(choices(c, p))), repeat))
        self.assertEqual([budget(n) for n in range(8)], [0, 1, 1, 2, 2, 3, 3, 3])

    def test_missing_chords_cannot_be_filled_by_copying_the_official_total(self):
        c, p = sample(ODD, TARGET)
        r, _ = sample(TARGET, TARGET, ODD, ODD)
        row = chart_counts(c, p, r, set())
        self.assertEqual(row["official"]["rect"], 2)
        self.assertEqual(row["repeat"]["rect"], 1)
        self.assertEqual(allowance(row, "rect"), (0, 0))

    def test_expanded_coverage_does_not_request_a_second_first_occurrence(self):
        c, p = sample(ODD)
        r, _ = sample(TARGET)
        row = chart_counts(c, p, r, set())
        self.assertEqual(allowance(row, "rect"), (1, 0))
        row["generated"]["rect_charts"] = 1
        self.assertEqual(allowance(row, "rect"), (0, 0))
        self.assertEqual(allowance(row, "square"), (0, 0))

    def test_surplus_uses_coverage_as_well_as_the_count_shortfall(self):
        row = dict(
            generated=dict(free=120, active=100, square=50, square_charts=41),
            official=dict(free=120, active=100, square=80, square_charts=30),
            first=dict(square=30),
            repeat=dict(square=15),
        )
        self.assertEqual(allowance(row, "square"), (0, 0))
        self.assertEqual(allowance(row, "square", guard=False), (0, 1))
        row["generated"]["square_charts"] = 40
        self.assertEqual(allowance(row, "square"), (0, 1))
        row["generated"]["square"] = 80
        self.assertEqual(allowance(row, "square"), (0, 0))

    def test_refuse_wrong_level_or_track(self):
        c, p = sample(ODD)
        for other in (dict(c, level=3), dict(c, track="hold"), dict(c, slot="BSC")):
            with self.assertRaises(ValueError):
                slot_table([(c, p, other, set())])

    def test_all_six_fitted_profiles_and_valid_rates(self):
        data = json.loads(TABLE.read_text(encoding="utf-8"))
        self.assertEqual((data["candidates"], data["seed"]), (3, 1412))
        expected = {f"{tr}-{s}": n for tr, n in (("hold", 169), ("tap", 748)) for s in SLOTS}
        self.assertEqual({k: v["charts"] for k, v in data["profiles"].items()}, expected)
        for table in rates().values():
            self.assertEqual(set(table), set(KINDS))
            self.assertTrue(all(0 <= q <= 1 for row in table.values() for q in row))


class GuardTests(unittest.TestCase):
    def test_render_is_pure_and_preserves_unrelated_notes(self):
        c, p = sample((15,), ODD, (14,))
        saved = deepcopy(c)
        chosen = propose(c, p, {"tap-EXT": ALL}, set())
        self.assertEqual(len(chosen), 1)
        revised = render(c, chosen)
        self.assertEqual(c, saved)
        self.assertEqual(revised["notes"][1:-1], hits(800, TARGET))
        self.assertEqual(revised["notes"][::5], c["notes"][::5])
        self.assertEqual(list(accents(revised))[0].kind, "rect")

    def test_entire_directed_suite_bypasses_finalization(self):
        c, p = sample(ODD)
        directed = dict(p, requested="square")
        self.assertEqual(propose(c, directed, {}, set()), [])
        with patch("v12.forms.refine_chords") as change:
            finish([p, directed, p], [], [0, 1, 2])
            change.assert_not_called()
            with self.assertRaises(ValueError):
                finish([p], [], [0])

    def test_acceptance_requires_equal_or_less_work_and_no_lost_patterns(self):
        c, _ = sample(ODD)
        checks = dict(fast_travel=1, rapid_travel=0, reach=2, high_effort=0, hand_cost=3)
        before = dict(chart=c, checks=checks, stats=dict(repeated8=3))
        self.assertTrue(acceptable(before, before))
        for k in checks:
            new = dict(before, checks=dict(checks, **{k: checks[k] + 1}))
            self.assertFalse(acceptable(before, new))
        self.assertFalse(acceptable(before, dict(before, stats=dict(repeated8=2))))
        self.assertFalse(acceptable(before, dict(before, checks=dict(checks, imperfect=True))))
        self.assertFalse(CONTROLS & REPLACEABLE)
        with patch(
            "v12.forms.motifs", side_effect=[Counter({("row4", 0, 0): 1}), Counter({("row4", 2, 2): 1})]
        ):
            self.assertFalse(acceptable(before, before))
