"""Exercise real inference with local weights and a temporary synthesized recording."""

import json
import tempfile
from collections import Counter
from pathlib import Path

from core import SLOTS, sha

from prepare import decode
from v11.smoke import verify_set, waveform
from v12 import VERSION
from v12.generate import generate
from v12.hands import audit
from v12.intensity import load
from v12.motion import transitions


def main():
    with tempfile.TemporaryDirectory(prefix="jubeat-v12-") as tmp:
        source = Path(tmp) / "probe.wav"
        output = Path(tmp) / "suites"
        waveform(source)
        digest = sha(source.read_bytes())
        generate(
            source,
            output,
            "both",
            levels=[3, 6, 9.3],
            controls={"BSC": "rect", "ADV": "knight", "EXT": "arrow_opposite"},
            strict=True,
        )
        if json.loads((output / "suites.json").read_bytes())["version"] != VERSION:
            raise ValueError("incorrect generator version")
        for track in ("tap", "hold"):
            folder = output / track
            verify_set(folder, digest, track, version=VERSION)
            meta = json.loads((folder / "set.json").read_bytes())
            if not all(meta["consistency"][k] for k in ("event_ordered", "head_ordered")):
                raise ValueError("unordered suite")
            for slot, detail in zip(SLOTS, meta["motion_details"], strict=True):
                notes = decode(json.loads((folder / (slot + ".events.json")).read_bytes()))["notes"]
                faults, route = audit(notes)
                if faults or not route:
                    raise ValueError(f"invalid hand assignment in {track} {slot}")
                checks = detail["checks"]
                keys = ("fast_travel", "rapid_travel", "rapid_sections")
                if transitions(notes, slot) != tuple(checks[k] for k in keys):
                    raise ValueError("motion statistics disagree with exported notes")
                if track == "hold":
                    for key, value in load(notes, route).items():
                        if checks[key] != value:
                            raise ValueError(f"hold statistic {key} disagrees with exported notes")
                else:
                    widths = Counter(t for t, *_ in notes)
                    singles = sum(k == 1 for k in widths.values())
                    if not 0 <= checks["recovered_attacks"] <= singles:
                        raise ValueError("invalid recovered attack count")
    print(f"{VERSION} verified both suites")


if __name__ == "__main__":
    main()
