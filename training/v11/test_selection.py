"""Small, deterministic suite-selection tests without music or external models."""

import unittest
from unittest.mock import patch

from core import SLOTS

from v11.generate import merge_choices, select_controls


def group():
    options = [dict(slot=s, candidate=0) for s in SLOTS]
    rows = [
        dict(estimated=j * 2 + 2, cost=0.1, checks={}, stats=dict(heads=100 * (j + 1)), missing=False)
        for j in range(3)
    ]
    return options, rows


class KeepFirstTests(unittest.TestCase):
    def test_repair_only_missed_requests_and_retain_first_successes(self):
        options, rows = group()
        rows[1].update(cost=1200, missing=True)
        extra = [dict(options[1], hold_intent=True)]
        attempts = [dict(rows[1], missing=False, cost=0.3)]
        plans, out, chosen = merge_choices(options, rows, [0, 1, 2], extra, attempts)
        self.assertEqual([0, 4, 2], chosen)
        self.assertTrue(plans[chosen[1]]["hold_intent"])
        self.assertFalse(any(out[i]["missing"] for i in chosen))
        self.assertTrue(rows[1]["missing"])
        self.assertNotIn("hold_intent", options[1])

    def test_no_progress_or_infeasible_retry_keeps_existing_indices(self):
        for changes in (
            dict(missing=True),
            dict(checks={"imperfect": True}),
            dict(stats={"heads": 320}),
        ):
            opts, rows = group()
            rows[1].update(cost=1200, missing=True)
            variant = dict(rows[1], missing=False, cost=0)
            variant.update(changes)
            _, _, ids = merge_choices(opts, rows, [0, 1, 2], [opts[1]], [variant])
            self.assertEqual(ids, [0, 1, 2])

    def test_retry_uses_the_selected_index_for_the_requested_slot(self):
        opts, rows = group()
        opts += [dict(p, candidate=1) for p in opts]
        rows += [dict(r, cost=3) for r in rows]
        for j in [0, 2, 3, 5]:
            rows[j].update(missing=True, cost=1200)
        extra = [opts[5], opts[0]]
        attempts = [dict(rows[j], cost=0, missing=False) for j in [5, 0]]
        _, out, ids = merge_choices(opts, rows, [0, 1, 2], extra, attempts)
        self.assertEqual([6, 1, 11], ids)
        self.assertFalse(any(out[i]["missing"] for i in ids))

    def test_skip_extra_generation_for_satisfied_or_non_hold_requests(self):
        for controls, miss in (
            ({}, False),
            ({"BSC": "two_sides"}, False),
            ({"BSC": "rect"}, True),
            ({"BSC": "arrow_opposite"}, True),
        ):
            opts, rows = group()
            rows[0]["missing"] = miss
            with (
                patch("v11.generate.optional_controls", return_value=(opts, rows, {})) as f,
                patch("v11.generate.prepare") as retry,
            ):
                _, _, ids, info = select_controls(opts, 1, controls, 1, None, None, None, True)
                retry.assert_not_called()
                f.assert_called_once()
                self.assertEqual(0, info["extra_candidates"])
                self.assertEqual(ids, [0, 1, 2])

    def test_fallback_is_limited_to_the_missed_difficulty(self):
        opts, rows = group()
        rows[1]["missing"] = True
        retry = dict(opts[1], hold_intent={"changes": [1]})
        attempt = dict(rows[1], missing=False)
        controls = {"ADV": "relay_lr", "EXT": "hold_line"}
        with (
            patch(
                "v11.generate.optional_controls",
                side_effect=[(opts, rows, {"hints": 3}), ([retry], [attempt], {"hints": 1})],
            ) as f,
            patch("v11.generate.prepare", return_value=[opts[0], retry, opts[2]]) as prep,
            patch("v11.generate.links", return_value=[]),
            patch("v11.generate.bar_links", return_value=[]),
        ):
            _, _, ids, info = select_controls(opts, 1, controls, 1, None, None, None, True)
            self.assertEqual(ids, [0, 4, 2])
            self.assertEqual(info["hints"], 4)
            self.assertEqual(info["extra_candidates"], 1)
            self.assertEqual(f.call_args.args[0], [retry])
            prep.assert_called_once_with(opts, {"ADV": "relay_lr"}, None, None)
