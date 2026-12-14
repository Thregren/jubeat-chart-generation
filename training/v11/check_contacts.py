"""A/B test static repair on the archived v1 generated charts, never on player records."""

import gzip
import json
from collections import Counter

from core import OUT, save, sha

from v11 import ROOT
from v11.ergonomics import contacts, finish
from v11.quality import arrow_stats


def archive(track):
    root = OUT / track / "validation_v1"
    path = root / "generated.jsonl.gz"
    scores = json.loads((root / "picked_autonomous.json").read_bytes())
    if sha(path.read_bytes()) != scores["archive_sha"]:
        raise ValueError("invalid v1 chart archive")
    with gzip.open(path, "rt") as f:
        return list(map(json.loads, f))


def main():
    stats = {}
    for tr in ("tap", "hold"):
        a, b = Counter(), Counter()
        unresolved = []
        for c in archive(tr):
            before = contacts(c["notes"])
            if tr == "hold":
                before.update(arrow_stats(c["notes"]))
            a.update(before)
            fixed, current = finish(c)
            b.update(current)
            if current["unresolved"] or current["equal_release"]:
                unresolved.append(c["id"])
            assert [(x[0], x[2]) for x in c["notes"] if x[2]] == [
                (x[0], x[2]) for x in fixed["notes"] if x[2]
            ]
            assert [x[0] for x in c["notes"]] == [x[0] for x in fixed["notes"]]
        print(tr, dict(a), dict(b), unresolved[:5], flush=True)
        stats[tr] = dict(original=dict(a), corrected=dict(b), remaining=unresolved)
    save(ROOT / "v1_contact_ablation.json", stats)


if __name__ == "__main__":
    main()
