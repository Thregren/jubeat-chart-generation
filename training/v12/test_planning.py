"""Isolated policy checks with synthetic music and a randomly initialized route model."""

import unittest
from collections import Counter
from copy import deepcopy
from unittest.mock import patch

import numpy as np
import torch

from core import SEED

from networks import Route
from v11.decoder import decode
from v11.motifs import eligible
from v11.test_v11 import bare, chart
from v11.texture import capacity, feasible, vary
from v12 import GRACE
from v12.benchmark import metrics, summarize
from v12.budget import balance, chord_room
from v12.generate import generate, verify
from v12.hands import audit
from v12.motion import layout, steer, transitions
from v12.phrasing import accompaniment, acoustic_links, arrange, group_accents, returns, spread_accents


class BenchmarkTests(unittest.TestCase):
    def test_same_side_and_observed_hands_are_separate(self):
        c = chart([[0, 0, 360, 4], [120, 3, 0, -1], [270, 7, 0, -1]])
        observed = metrics(c)
        self.assertEqual(observed["during"], 2)
        self.assertEqual(observed["same_side"], 0)
        self.assertNotIn("same_hand", observed)
        self.assertNotIn("rapid_same_hand", observed)
        scored = metrics(c, c)
        self.assertEqual(scored["same_hand"], 0)
        self.assertEqual(scored["rapid_same_hand"], 0)
        self.assertEqual(scored["f1"], 1)

    def test_chords_count_once_and_twenty_ms_is_inclusive(self):
        c = dict(track="tap", notes=[[0, 0, 0, -1], [0, 3, 0, -1], [120, 7, 0, -1]])
        ref = dict(track="tap", notes=[[6, 5, 0, -1], [127, 9, 0, -1]])
        row = metrics(c, ref)
        self.assertEqual(row["chords"], 1)
        self.assertEqual(row["attacks"], 2)
        self.assertEqual(row["f1"], 0.5)
        agg = summarize([("ADV", row), ("EXT", metrics(c, c))])
        self.assertEqual(agg["all"]["mean"]["recall"], 0.75)
        self.assertEqual(agg["ADV"]["median"]["precision"], 0.5)


class BudgetTests(unittest.TestCase):
    def test_release_plus_large_chord_has_priority_over_decoration(self):
        p = bare([90, 302, 500, 550], [[302, 302], [], [], []], "EXT", [2, 5, 1, 1])
        original = deepcopy(p)
        q = balance(p)
        self.assertEqual(p, original)
        self.assertEqual(q["times"], p["times"])
        self.assertEqual(q["releases"], p["releases"])
        self.assertEqual(q["counts"], [2, 2, 1, 1])
        self.assertFalse(feasible(q, np.array([2, 3, 1, 1])))
        self.assertTrue(feasible(q, np.array([2, 2, 1, 1])))
        # Even an explicit five-note motif cannot consume the old holds.
        candidates, _ = eligible(
            q,
            np.array(q["counts"]),
            np.array([2, 0, 0, 0]),
            np.array([0, 1, 0, 0], bool),
            "cross5",
            True,
        )
        self.assertEqual(len(candidates), 0)

    def test_overlap_uses_supported_end_and_preserves_the_phrase(self):
        p = bare(
            [100, 260, 310, 343, 400], [[920, 920], [361, 361], [], [], []], "EXT", [2, 2, 2, 1, 1]
        )
        p["level"] = 9.6
        new = balance(p, {100: {920: 0.0, 260: 0.6, 190: 4.0}})
        self.assertEqual(new["releases"][0], [260, 260])
        self.assertEqual(new["releases"][1], [361, 361])
        self.assertEqual(new["counts"], p["counts"])
        self.assertEqual(new["hand_edits"]["converted_to_tap"], 0)
        self.assertEqual(new["hand_edits"]["shorter_groups"], 1)

    def test_unsupported_tail_never_drops_a_long_onset(self):
        p = bare([100, 170, 220], [[350, 350], [400, 400], []], "EXT", [2, 2, 2])
        p["level"] = 10.2
        q = balance(p, {100: {350: 0.0}})
        self.assertEqual([bool(row) for row in q["releases"]], [True, True, False])
        self.assertEqual(sum(map(len, q["releases"])), 3)
        self.assertEqual(q["counts"][-1], 1)

    def test_double_relay_is_allowed_and_grace_is_inclusive(self):
        p = bare([100, 400, 412, 413], [[400, 400], [640, 640], [], []], "ADV", [2, 2, 1, 1])
        q = balance(p)
        self.assertTrue(all(k >= 1 for k in q["counts"]))
        self.assertLessEqual(q["hand_room"][2], 2)
        relay = bare([100, 400, 413], [[400, 400], [640, 640], []], "ADV", [2, 2, 1])
        result = balance(relay)
        self.assertEqual(result["releases"], relay["releases"])
        self.assertEqual(result["hand_room"], [4, 2, 2])

    def test_single_hold_is_required_and_silent_coercion_is_rejected(self):
        with self.assertRaises(ValueError):
            balance(dict(bare([100], [[]]), track="hold"))
        with self.assertRaises(ValueError):
            balance(bare([100, 200], [[350, 370], []]))
        p = bare([100, 300], [[], []])
        self.assertIs(balance(p), p)
        self.assertIs(spread_accents(dict(p, track="hold"))["counts"], p["counts"])

    def test_cooldown_includes_the_release_margin(self):
        p = dict(bare([0, 512, 513], [[500], [], []]), release_grace=GRACE)
        self.assertEqual(capacity(p, np.array([1, 1, 1])).tolist(), [15, 14, 14])

    def test_only_two_sustained_heads_get_an_overlap_hint(self):
        torch.manual_seed(SEED)
        torch.set_num_threads(1)
        items = [bare([60, 270], [row, []], "ADV", [2, 1]) for row in ([420, 420], [270, 270], [420])]
        captured = []

        def observe(*args, **kwargs):
            if "pair_gap" in kwargs:
                captured.append(kwargs["pair_gap"].tolist())
            steer(*args, **kwargs)

        decode([balance(p) for p in items], Route("hold").eval(), steer=observe)
        self.assertEqual(captured, [[150, 0, 0]])

    @patch("v11.ergonomics.angle_prior", return_value=np.zeros((16, 16)))
    def test_future_guide_cannot_restrike_held_panel_and_break_budget(self, _):
        torch.manual_seed(SEED)
        torch.set_num_threads(1)
        p = bare([60, 560, 650], [[550], [], []], "EXT")
        p.update(level=9.2, guide={0: 0, 1: 0}, returns=[], replies=[])
        p = balance(p)
        net = Route("hold").eval()
        rows, _ = decode([p], net, steer=steer)
        self.assertEqual(rows[0][0][1], 0)
        self.assertNotEqual(rows[0][1][1], 0)
        result, stats = layout(chart(rows[0]), p)
        self.assertEqual(stats["path_faults"], 0)
        self.assertFalse(audit(result["notes"])[0])
        verify(p, result)

    def test_tap_set_cannot_be_given_hold_requests(self):
        with self.assertRaisesRegex(ValueError, "hold-only"):
            generate("absent.wav", "./unused-v12-test-target", "tap", controls={"EXT": "hold_line"})


class OrdinaryTests(unittest.TestCase):
    def test_big_chord_must_have_a_clear_approach_and_exit(self):
        self.assertEqual(chord_room([0, 44, 150, 195], "EXT"), [4, 4, 10, 10])
        self.assertEqual(chord_room([0, 60, 200, 259], "ADV"), [10, 10, 4, 4])
        self.assertEqual(chord_room([60, 130, 199], "BSC"), [4, 4, 4])

    @patch("v12.phrasing.profile", return_value=dict(rates=[3, 4, 0]))
    def test_motif_copy_cannot_put_back_an_overcrowded_chord(self, _):
        p = bare([10, 42, 200, 300], [[], [], [], []], "EXT", [1, 6, 1, 6])
        p.update(accent=np.zeros(4), onset_confidence=np.zeros(4), link_pool=[], bar_pool=[])
        q = arrange(p)
        self.assertEqual(q["counts"], [1, 4, 1, 6])
        self.assertEqual(q["trimmed_taps"], 2)
        self.assertTrue(feasible(q, np.asarray(q["counts"])))
        self.assertFalse(feasible(q, np.asarray(p["counts"])))

    def test_accent_variants_respond_to_the_target_density(self):
        t = list(range(0, 8000, 100))
        p = bare(t, [[] for _ in t], "ADV", [1, 1, 1, 2] * 20)
        p.update(end=8000, hand_room=[10] * len(t))
        light, strong, _ = accompaniment(p, [3, 3.05, 0])
        self.assertGreater(light, strong)
        light, strong, _ = accompaniment(p, [3, 4.5, 0])
        self.assertGreater(strong, light)

    def test_new_accent_does_not_consume_a_sustained_hand(self):
        t = list(range(0, 3200, 100))
        p = bare(t, [[700]] + [[] for _ in t[1:]], "ADV", [1] * 16 + [2] * 16)
        p.update(end=3250, candidate=2, accent=-np.arange(len(t)), onset_confidence=np.zeros(len(t)))
        q = balance(p)
        light, strong, slots = accompaniment(q, [3, 4, 0.1])
        q.update(accent_budgets=(light, strong), accent_space=slots)
        counts = np.asarray(q["counts"])
        vary(q, counts, np.asarray(list(map(len, q["releases"]))))
        self.assertEqual(counts[:8].tolist(), [1] * 8)
        self.assertGreater(counts.sum(), sum(q["counts"]))
        self.assertTrue(feasible(q, counts))

    def test_weak_double_moves_to_a_spacious_accent_and_keeps_density(self):
        t = [0, 35, 70, 210, 350, 490, 630, 770, 905, 1040, 1190, 1340]
        counts = [1, 2, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1]
        p = bare(t, [[] for _ in t], "ADV", counts)
        p.update(
            accent=np.array([0, -4, 0, 0, 0, 6, 0, 0, 0, 1, 0, 0]), onset_confidence=np.ones(len(t))
        )
        q = spread_accents(p)
        self.assertEqual(q["relocated_accents"], 1)
        self.assertEqual(q["times"], p["times"])
        self.assertEqual(Counter(q["counts"]), Counter(counts))
        self.assertEqual(p["counts"][1], 2)
        self.assertEqual(q["counts"][1], 1)
        self.assertEqual(q["counts"][5], 2)
        self.assertEqual(q["releases"], p["releases"])

    def test_intentional_double_chain_is_preserved(self):
        t = list(range(0, 1400, 50))
        counts = [2] * 5 + [1] * (len(t) - 5)
        p = bare(t, [[] for _ in t], "EXT", counts)
        p.update(accent=np.arange(len(t)), onset_confidence=np.zeros(len(t)))
        self.assertEqual(spread_accents(p)["counts"], counts)
        p.update(candidate=1, accent_space=np.ones(len(t), bool), accent_budgets=(2, 2))
        k = np.asarray(counts)
        vary(p, k, np.zeros_like(k))
        self.assertEqual(k.tolist(), counts)

    def test_adjacent_reinforcement_respects_accent_space(self):
        t = [0, 120, 240, 360, 480]
        counts = [2, 1, 1, 1, 2]
        p = bare(t, [[] for _ in t], "ADV", counts)
        p.update(hand_room=[10] * len(t), release_grace=-1)
        p.update(accent=np.array([0, 3, 0, 0, -3]), onset_confidence=np.zeros(len(t)))
        for allowed, rate, locked, expected in [
            (False, 0.6, False, 0),
            (True, 0.0, False, 0),
            (True, 0.6, True, 0),
            (True, 0.6, False, 1),
        ]:
            p["accent_space"] = np.array([False, allowed, False, False, False])
            k = np.asarray(counts)
            frozen = np.array([False, False, False, False, locked])
            self.assertEqual(
                group_accents(p, k, np.zeros_like(k), frozen, dict(adjacent=rate)), expected
            )
            self.assertEqual(k[1], 1 + expected)
            self.assertEqual(Counter(k), Counter(counts))
        p["times"][-1] = 1400
        self.assertEqual(
            group_accents(p, np.asarray(counts), np.zeros_like(k), frozen, dict(adjacent=0.6)), 0
        )

    def test_reprise_needs_music_and_compatible_roles(self):
        t = np.arange(16) * 108
        h = np.zeros(16, int)
        z = np.tile(np.eye(8), (2, 1))
        self.assertFalse(acoustic_links(t, np.zeros_like(z), h, 108))
        self.assertTrue(acoustic_links(t, z, h, 108))
        p = bare(t.tolist(), [[] for _ in t])
        p.update(context=z, link_pool=[], bar_pool=[])
        self.assertTrue(returns(p))
        h[11] = 1
        self.assertFalse(acoustic_links(t, z, h, 108))
        h[11] = 0
        t[11] += 40
        self.assertFalse(acoustic_links(t, z, h, 108))

    def test_fast_three_corner_landing_is_a_cost_only(self):
        notes = [[10, 0, 0, -1], [10, 3, 0, -1], [38, 12, 0, -1]]
        self.assertEqual(transitions(notes, "EXT"), (1, 1, 1))
        self.assertFalse(audit(notes)[0])
        p = bare([10, 38], [[], []], "EXT", [2, 1])
        result, checks = layout(chart(notes), p)
        self.assertEqual(checks["soft_landings"], 1)
        self.assertEqual(transitions(result["notes"], "EXT"), (0, 0, 1))
        self.assertEqual([row[0] for row in result["notes"]], [10, 10, 38])
        protected = dict(p, guide={0: 0, 1: 3, 2: 12})
        result, checks = layout(chart(notes), protected)
        self.assertEqual(result["notes"], notes)
        self.assertEqual(checks["soft_landings"], 0)
        notes[-1][0] = 70
        self.assertEqual(transitions(notes, "EXT"), (0, 0, 0))
        self.assertEqual(transitions(notes, "BSC"), (1, 0, 1))

    def test_fast_landing_cannot_borrow_a_future_key(self):
        notes = [[10, 0, 0, -1], [10, 3, 0, -1], [38, 12, 0, -1], [210, 8, 0, -1]]
        p = bare([10, 38, 210], [[], [], []], "EXT", [2, 1, 1])
        p["guide"] = {0: 0, 1: 3, 3: 8}
        result, checks = layout(chart(notes), p)
        self.assertNotEqual(result["notes"][2][1], 8)
        self.assertEqual(result["notes"][3], notes[3])
        self.assertFalse(checks["path_faults"])


if __name__ == "__main__":
    unittest.main()
