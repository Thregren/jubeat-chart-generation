"""Offline verification aid for generated sets. Only the local page refers to library paths."""

import json
from collections import Counter, defaultdict

from core import HERE, LOCAL, OUT, SLOTS, TAGS, charts, safe_audio, sha

from assessment import playback_checks
from compound import interleaved, sequences
from geometry import chords
from prepare import decode
from rules import Chart
from taxonomy import TAGS as CATALOG


def annotations(c):
    obj = Chart(c)
    obj.slides()
    obj.rings()
    obj.runs()
    sequences(obj)
    interleaved(obj)
    found = [
        (start, key, end)
        for key, start, end, detail in set(obj.events)
        if key in TAGS and key != "knight"
    ]
    found.extend(
        (t, "knight", t) for t, ps in zip(obj.ts, obj.ps) if len(ps) == 2 and "knight" in chords(ps)
    )
    return sorted(found)


def read_set(folder, record, title):
    summary = json.loads((folder / "set.json").read_text())
    if summary["audio_sha256"] != record["sha"]:
        raise ValueError("audio does not match")
    slots = []
    for s, meta in zip(SLOTS, summary["charts"], strict=True):
        raw = json.loads((folder / (s + ".events.json")).read_text())
        c = decode(raw)
        c["end"] = int(record["sec"] * 300)
        playback_checks(c)
        if c["track"] != summary["track"] or meta["slot"] != s:
            raise ValueError("unexpected slot")
        tags = annotations(c)
        counts = Counter(k for t, k, end in tags)
        if any(counts[k] != v for k, v in meta["techniques"].items()):
            raise ValueError("annotation mismatch")
        rest = defaultdict(set)
        for k, t, _, _ in Chart(c).detect():
            if k not in TAGS:
                rest[k].add(t)
        other = [
            dict(
                label=v["name"].split(" · ")[0], grade=v["grade"], group=v["group"], at=sorted(rest[k])
            )
            for k, v in CATALOG.items()
            if k in rest
        ]
        slots.append(
            dict(
                slot=s,
                notes=c["notes"],
                tags=tags,
                level=meta["target"],
                estimate=meta["estimated"],
                heads=meta["heads"],
                holds=meta["longs"],
                events=meta["frames"],
                other=other,
            )
        )
    path = safe_audio(record["path"])
    if sha(path.read_bytes()) != record["sha"]:
        raise ValueError("changed recording")
    return dict(
        title=title,
        track=summary["track"],
        audio=path.as_uri(),
        seconds=record["sec"],
        slots=slots,
        bpm=summary["estimated_bpm"],
        source=folder.as_uri(),
    )


def build():
    names = {r["sid"]: r["name"] for r in charts() if r["slot"] == "EXT" and r["val"]}
    index = json.loads((OUT / "audio_index.json").read_text())
    items = []
    for tr in ("tap", "hold"):
        root = OUT / tr / "validation_v1"
        stats = json.loads((root / "picked_autonomous.json").read_text())
        for j, sid in enumerate(stats["examples"]):
            item = read_set(root / "picked_auto" / f"sample_{sid:04d}", index[str(sid)], names[sid])
            items.append((j, tr != "tap", item))
    return [d for _, _, d in sorted(items)]


def render(data, path):
    tpl = (HERE / "review_template.html").read_text()
    body = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    if tpl.count("REVIEW_DATA_HERE") != 1:
        raise ValueError("template marker")
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".writing")
    tmp.write_text(tpl.replace("REVIEW_DATA_HERE", body))
    tmp.replace(path)
    print("Reviewed", len(data), "sets in", path)


if __name__ == "__main__":
    render(build(), LOCAL / "第一版试听.html")
