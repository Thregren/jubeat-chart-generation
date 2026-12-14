import json
import unittest

from analyze import analyze
from prepare import decode


def raw(events, hz=300):
    return dict(
        tick_hz=hz,
        events=[dict(command=k, tick=t, value=v) for k, t, v in [("TEMPO", 0, 400000), *events]],
    )


def long(p, d, L, dt):
    return p + (d << 4) + (L << 6) + (dt << 8)


class DecodeTests(unittest.TestCase):
    def test_all_arrows(self):
        total = 0
        for p in range(16):
            for q in range(16):
                if p == q or (p % 4 != q % 4 and p // 4 != q // 4):
                    continue
                d = (0 if q < p else 1) if q % 4 == p % 4 else (2 if q < p else 3)
                v = long(p, d, max(abs(p % 4 - q % 4), abs(p // 4 - q // 4)), 211)
                self.assertEqual(decode(raw([("LONG", 30, v)]))["notes"], [[30, p, 241, q]])
                total += 1
        self.assertEqual(total, 96)

    def test_illegal(self):
        for seq in [
            [("LONG", 1, long(0, 0, 1, 30))],
            [("LONG", 1, long(0, 1, 0, 30))],
            [("PLAY", 2, 16)],
            [("STOP", 0, 0)],
            [],
            [("PLAY", 1, 1)] * 2,
            [("LONG", 0, long(1, 1, 1, 30)), ("PLAY", 29, 1)],
        ]:
            with self.assertRaises(ValueError):
                decode(raw(seq))

    def test_boundary(self):
        self.assertEqual(
            len(decode(raw([("LONG", 0, long(1, 1, 1, 30)), ("PLAY", 30, 1)]))["notes"]), 2
        )

    def test_single(self):
        chart = raw([("PLAY", i * 30, i) for i in range(4)])
        found = analyze(json.dumps(chart).encode(), ["four_h"])
        self.assertEqual(found["counts"], {"four_h": 1})
        self.assertEqual(found["windows"][0]["end_s"], 0.3)

    def test_ticks(self):
        with self.assertRaises(ValueError):
            decode(raw([("PLAY", 0, 1)], 1000))


if __name__ == "__main__":
    unittest.main()
