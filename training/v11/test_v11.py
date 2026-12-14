"""Data-free regression tests. Run from training with python -m unittest v11.test_v11."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from core import SEED, SLOTS, events

from assessment import playback_checks
from networks import Route
from prepare import decode
from rules import Chart
from symbolic import DIM, MEM, SPAN
from v11.cadence import align, shared
from v11.decoder import decode as rollout
from v11.ergonomics import contacts, finish
from v11.hold_features import BEATS, candidates
from v11.hold_net import Sustain
from v11.motifs import BANK, draw
from v11.phrases import links, select
from v11.quality import arrow_stats, compare_intervals, interval_stats
from v11.retention import inspect_motifs
from v11.solver import choose
from v11.song_features import character
from v11.stream import Stepper
from v11.sustain import plan_holds
from v11.texture import space, vary


def chart(notes, slot="EXT"):
    return dict(
        id=42,
        notes=notes,
        tempo=[[0, 400000]],
        bars=[0, 480, 960],
        beats=list(range(0, 1441, 120)),
        slot=slot,
        track="hold" if any(r[2] for r in notes) else "tap",
        end=1600,
        level=9.2,
    )


def synthetic(seq, amount=1):
    return chart([[120 + 30 * (j // amount), p, 0, -1] for j, p in enumerate(seq)])


def bare(t, rel, slot="BSC", k=None):
    return dict(
        id=12,
        level=7,
        track="hold" if any(rel) else "tap",
        slot=slot,
        times=t,
        releases=rel,
        counts=k or [max(1, len(r)) for r in rel],
        grid=dict(period=120.0, bars=[0, 480], phase=0.0),
        end=1600,
    )


def setUpModule():
    torch.manual_seed(SEED)
    torch.set_num_threads(1)


class StreamTests(unittest.TestCase):
    @torch.inference_mode()
    def test_every_position_across_two_attention_windows(self):
        for track in ("tap", "hold"):
            net = Route(track).eval()
            net.context.weight.normal_(std=0.025)
            cache = Stepper(net)
            for block in range(2):
                x = torch.randn(2, MEM + SPAN, DIM)
                ctx = torch.randn(2, MEM + SPAN, 128) if block else None
                ref = net(x, ctx)
                out = torch.stack([cache(x, ctx, i) for i in range(MEM, MEM + SPAN)], dim=1)
                torch.testing.assert_close(out, ref[:, MEM:], atol=5e-6, rtol=5e-6)

    def test_cache_rejects_skipped_tokens_and_training(self):
        with self.assertRaises(ValueError):
            Stepper(Route("tap"))
        with self.assertRaises(ValueError):
            Stepper(Route("tap").eval())(None, None, MEM + 1)

    def test_decoding_is_stable_in_a_mixed_length_batch(self):
        for tr in ("hold", "tap"):
            net = Route(tr).eval()
            t = list(range(120, 4200, 45))
            r = [[q + 120] if i % 10 == 0 and tr == "hold" else [] for i, q in enumerate(t)]
            p = bare(t, r, "ADV")
            p["end"] = 5000
            p["returns"] = [(0, 48, 16, 0.9)]
            short = bare(t[:26], r[:26], "ADV")
            a, _ = rollout([p], net)
            b, _ = rollout([short, p], net)
            c, _ = rollout([p], net, incremental=False)
            self.assertEqual(a[0], b[1])
            self.assertEqual(a, c)
            playback_checks(dict(chart(a[0]), end=5000))


class GestureTests(unittest.TestCase):
    def test_all_templates_are_recognized_on_the_grid(self):
        rng = np.random.default_rng(601)
        self.assertEqual(31, len(BANK))
        for name, (n, k, *_) in BANK.items():
            for _ in range(50):
                with self.subTest(name=name):
                    seq = draw(name, rng)
                    self.assertEqual(len(seq), n * k)
                    self.assertEqual(len(set(seq)), n * k)
                    self.assertTrue(all(0 <= p < 16 for p in seq))
                    c = synthetic(seq, k)
                    playback_checks(c)
                    self.assertEqual(contacts(c["notes"])["unresolved"], 0)
                    found = Chart(c).detect()
                    self.assertIn(name, [x[0] for x in found])
                    p = dict(
                        times=sorted({x[0] for x in c["notes"]}), phrase_plan=[dict(tag=name, start=0)]
                    )
                    self.assertEqual(inspect_motifs(p, found)[0][name], 1)

    def test_longer_run_covers_request_but_wrong_time_does_not(self):
        p = dict(times=list(range(0, 300, 30)), phrase_plan=[dict(tag="lr_alt", start=1)])
        self.assertEqual(inspect_motifs(p, [("lr_alt", 0, 240, "")])[0]["lr_alt"], 1)
        self.assertEqual(inspect_motifs(p, [("lr_alt", 60, 270, "")])[1]["lr_alt"], 1)

    def test_reservations_include_earlier_holds_and_sorted_chords(self):
        p = bare([120, 480, 525, 570, 615], [[730], [], [], [], []], k=[2, 1, 1, 1, 1])
        p["guide"] = {2: 0, 3: 1, 4: 2, 5: 3}
        notes, stats = rollout([p], Route("hold").eval())
        self.assertEqual(stats["accepted"], 4)
        self.assertEqual([x[1] for x in notes[0][2:]], [0, 1, 2, 3])
        self.assertEqual(contacts(notes[0])["unresolved"], 0)

    def test_transform_never_looks_into_future(self):
        p = bare([120, 300, 510, 570], [[], [], [], []])
        p["replies"] = [(3, 0, 1, 0.9, 1)]
        with self.assertRaises(ValueError):
            rollout([p], Route("tap").eval())

    def test_reprise_needs_related_music(self):
        frames = np.arange(32) * 8
        p = bare((frames * 6).tolist(), [[] for _ in frames])
        p["frames"] = frames
        rng = np.random.default_rng(13)
        x = rng.random((128, 216), dtype="f")
        self.assertEqual(links(p, np.zeros((256, 216), dtype="f")), [])
        p["link_pool"] = links(p, np.vstack((x, x)))
        pairs, mask = select(p, dict(r8=0.15), rng)
        self.assertTrue(pairs)
        self.assertTrue(all(i + m <= j and j + m <= len(frames) for i, j, m, _ in pairs))
        self.assertFalse(mask[:8].any())


class Releases(unittest.TestCase):
    def test_complete_requires_a_one_to_one_pair(self):
        ref = chart([[60, 0, 300, 1], [60, 2, 300, 3], [420, 4, 730, 5]])
        p = bare([60, 420], [[730], [900]])
        self.assertEqual(compare_intervals(ref, p)["complete"], 0.0)
        p = bare([74, 435], [[315, 315], [715]])
        self.assertEqual(compare_intervals(ref, p)["complete"], 1.0)

    def test_exact_and_near_are_not_interchangeable(self):
        p = bare([60, 240, 420], [[239], [], []])
        v = interval_stats(p)
        self.assertEqual(v["near10"], 1.0)
        self.assertEqual(v["rest"], 1.0)
        self.assertEqual(v["exact"], 0.0)

    def test_phrasing_cannot_push_a_hold_past_the_audio(self):
        times = np.array([130, 240, 590])
        end, valid = candidates(times, dict(period=120), 600)
        self.assertTrue((end[valid] < 600).all())
        self.assertFalse(valid[-1].any())

    def test_hold_scorer_masks_invalid_candidates(self):
        h = torch.randn(4, 68)
        p = torch.randn(4, len(BEATS), 41)
        ok = torch.rand(4, len(BEATS)) > 0.35
        model = Sustain().eval()
        a, b = model(h, p, ok)
        self.assertEqual(a.shape, (4, 6))
        self.assertTrue((b[~ok] < -100).all())

    def test_hold_minimum_for_all_levels(self):
        t = np.arange(0, 1100, 100)
        for s in range(3):
            with self.subTest(slot=s):
                rng = np.random.default_rng(0)
                rel = plan_holds(
                    t,
                    np.ones(len(t), int),
                    dict(period=120),
                    s,
                    2 + 3 * s,
                    4,
                    1200,
                    dict(rates=[1, 1, 0.01]),
                    np.zeros((len(t), 6)),
                    np.zeros((len(t), len(BEATS))),
                    rng,
                )
                self.assertEqual(sum(map(bool, rel)), 1)

    def test_missing_interval_fails_without_switching_to_tap(self):
        with self.assertRaisesRegex(ValueError, "sustained interval"):
            plan_holds(np.array([575]), [1], dict(period=120), 0, 3, 2, 600, {}, None, None, None)

    def test_alignment_respects_slot_occupancy(self):
        slots = [
            bare([60, 300], [[270], [540, 540]]),
            bare([60, 300], [[480], []], "ADV"),
            bare([60, 300], [[480], []], "EXT"),
        ]
        traces = [{60: {270: 0, 480: 0.01}}, {60: {480: 0, 270: 9}}, {60: {480: 0, 270: 9}}]
        self.assertEqual(align(slots, traces, 0.25), 0)
        self.assertEqual(slots[0]["releases"][0], [270])

    def test_small_disagreement_can_be_shared(self):
        slots = [bare([60], [[270]]), bare([60], [[480]], "ADV"), bare([60], [[480]], "EXT")]
        traces = [{60: {270: 0, 480: 0.1}}, {60: {480: 0, 270: 9}}, {60: {480: 0, 270: 9}}]
        self.assertEqual(align(slots, traces, 0.25), 1)
        self.assertEqual(shared(slots)["02"], 1.0)
        self.assertEqual(align(slots, traces, 0.25), 0)


class Repair(unittest.TestCase):
    @patch("v11.ergonomics.angle_prior", return_value=np.zeros((16, 16)))
    def test_clears_blocked_tips_and_release_collisions(self, _):
        c = chart([[100, 0, 460, 1], [100, 1, 500, 0], [100, 4, 0, -1], [460, 0, 0, -1]])
        self.assertEqual(arrow_stats(c["notes"])["tip_blocked"], 2)
        self.assertEqual(contacts(c["notes"])["equal_release"], 1)
        d, checks = finish(c)
        for k in ("unresolved", "equal_release", "tip_blocked", "occupied"):
            self.assertEqual(checks[k], 0)
        self.assertEqual(decode(events(d))["notes"], d["notes"])
        self.assertEqual(
            sorted((a, e) for a, p, e, q in d["notes"]), sorted((a, e) for a, p, e, q in c["notes"])
        )

    def test_repair_is_local(self):
        c = synthetic([0, 3, 12, 15], 4)
        self.assertEqual(contacts(c["notes"])["unresolved"], 1)
        d, checks = finish(c)
        self.assertEqual(checks["unresolved"], 0)
        self.assertEqual(len(d["notes"]), 4)
        # Any three original corners still mutually exceed the two-hand
        # diameter rule, so moving two is the minimum for this shape.
        self.assertEqual(checks["panel_changes"], 2)

    def test_sustained_occupancy_cannot_be_ignored(self):
        with self.assertRaises(ValueError):
            contacts([[60, 0, 600, 1], [420, 0, 0, -1]])

    def test_ranking_ignores_disqualified_layout(self):
        ps = [dict(slot=s) for s in SLOTS * 2]
        rows = [
            dict(estimated=i % 3 + 1, stats=dict(heads=i % 3 + 10), checks={}, cost=0.0)
            for i in range(6)
        ]
        rows[0].update(cost=-1.0e4, checks=dict(imperfect=True))
        self.assertEqual(choose(ps, rows)[0], 3)
        rows[3]["checks"]["imperfect"] = True
        with self.assertRaises(ValueError):
            choose(ps, rows)

    def test_texture_respects_held_counts_and_capacity(self):
        t = np.arange(0, 1800, 30)
        r = [[q + 480] if i % 14 == 0 else [] for i, q in enumerate(t)]
        original = np.where(np.arange(len(t)) % 4 == 0, 2, 1)
        p = bare(t, r, "EXT", original.tolist())
        p.update(onset_confidence=np.zeros(len(t)), accent=np.linspace(-2, 2, len(t)))
        held = np.array(list(map(len, r)))
        for k in range(3):
            n = original.copy()
            vary(dict(p, candidate=k), n, held)
            self.assertTrue((space(t, n, r) >= 0).all())
            np.testing.assert_array_equal(n[held > 0], original[held > 0])

    def test_music_character_works_on_silence_without_nan(self):
        features = character(np.zeros((300, 216), np.float32))
        self.assertEqual(len(features), 251)
        self.assertTrue(np.isfinite(features).all())


if __name__ == "__main__":
    unittest.main()
