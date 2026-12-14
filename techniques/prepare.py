"""Freeze the analysis subset without crossing the provisional family split."""

import gzip
import hashlib
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unicodedata import normalize

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / "local"


def read_chart(path, slot, meta, r):
    assert path.resolve().is_relative_to(BASE)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != r["chart_sha256"]:
        raise ValueError("chart_sha")
    c = decode(json.loads(raw))
    notes = c["notes"]
    holds = sum(n[2] > 0 for n in notes)
    if not (
        len(notes) == meta["notes"] == r["head_count"]
        and holds == meta["holds"] == r["hold_count"]
        and meta.get("playable")
        and str(meta["level"]) == r["level"]
    ):
        raise ValueError("metadata")
    return dict(
        c,
        name=r["title"],
        artist=r["artist"],
        identity=r["identity"],
        version=r["source"]["version"],
        slot=slot,
        level=r["level"],
        group=r["group_id"],
        sha=r["chart_sha256"],
    )


def decode(d):
    if d["tick_hz"] != 300 or d.get("unknown_types") or d.get("unparsed_lines"):
        raise ValueError("format")
    notes = []
    bars = []
    beats = []
    tempo = []
    for e in d["events"]:
        t, op, v = e["tick"], e["command"], e["value"]
        if not isinstance(t, int) or t < 0:
            raise ValueError("tick")
        if op in ("PLAY", "LONG", "TEMPO") and (not isinstance(v, int) or v < 0):
            raise ValueError("value")
        if op == "MEASURE":
            bars.append(t)
        elif op == "HAKU":
            beats.append(t)
        elif op == "TEMPO":
            tempo.append([t, v])
        elif op == "PLAY":
            notes.append([t, v, 0, -1])
        elif op == "LONG":
            p = v & 15
            length = v >> 6 & 3
            dx, dy = ((0, -1), (0, 1), (-1, 0), (1, 0))[v >> 4 & 3]
            x, y = p % 4 + dx * length, p // 4 + dy * length
            if not (0 <= x < 4 and 0 <= y < 4 and length and v >> 8):
                raise ValueError("hold_geometry")
            notes.append([t, p, t + (v >> 8), 4 * y + x])
        elif op != "END":
            raise ValueError("command")
    notes.sort()
    ends = {}
    seen = set()
    for t, p, end, tail in notes:
        if not (t >= 0 and 0 <= p < 16 and (t, p) not in seen and ends.get(p, 0) <= t):
            raise ValueError("conflict")
        seen.add((t, p))
        ends[p] = end
    holds = sum(n[2] > 0 for n in notes)
    if not notes:
        raise ValueError("empty_chart")
    if not tempo or any(v <= 0 for t, v in tempo) or min(t for t, v in tempo) > notes[0][0]:
        raise ValueError("tempo")
    return dict(
        track="hold" if holds else "tap",
        notes=notes,
        bars=sorted(set(bars)),
        beats=sorted(set(beats)),
        tempo=sorted(tempo),
    )


def read_set(pair):
    path, rows = pair
    p = Path(path)
    if not p.is_file():
        return "missing_path"
    s = json.loads(p.read_bytes())
    src = s["source"]
    if (
        src["platform"] != "arcade"
        or src["layer"] != "official"
        or src["kind"] not in ("release_package", "update_package")
    ):
        return "source"
    if set(rows) != {"BSC", "ADV", "EXT"} or len({r["group_id"] for r in rows.values()}) != 1:
        return "incomplete"
    if len({r["track"] for r in rows.values()}) != 1:
        return "mixed"
    try:
        result = []
        for slot in ("BSC", "ADV", "EXT"):
            event = p.parent / "charts" / (slot + ".events.json")
            if normalize("NFC", str(event)) != normalize("NFC", rows[slot]["chart_path"]):
                return "event_path"
            result.append(read_chart(event, slot, s["charts"][slot], rows[slot]))
        if len({c["track"] for c in result}) != 1:
            return "mixed"
        return result
    except ValueError as e:
        return str(e)


if __name__ == "__main__":
    cfg = ROOT.parent / "local_paths.json"
    config = json.loads(cfg.read_text()) if cfg.exists() else {}
    BASE = Path(os.environ.get("JUBEAT_LIBRARY") or config["JUBEAT_LIBRARY"]).resolve()
    manifest = Path(os.environ.get("JUBEAT_MANIFEST") or config["JUBEAT_MANIFEST"])
    groups = defaultdict(dict)
    for r in map(json.loads, manifest.open()):
        src = r["source"]
        if r["split"] != "train" or r["status"] != "PROVISIONAL" or r.get("quarantine_reasons"):
            continue
        if (src["platform"], src["layer"]) != ("arcade", "official") or src["kind"] not in (
            "release_package",
            "update_package",
        ):
            continue
        p = Path(r["song_path"]).resolve()
        if not p.is_relative_to(BASE) or set(p.parts) & {"自制谱", "音乐魔方"}:
            continue
        groups[str(p)][r["difficulty_slot"]] = r
    LOCAL.mkdir(exist_ok=True)
    report = Counter()
    families = set()
    with (
        ThreadPoolExecutor(4) as pool,
        gzip.open(LOCAL / "charts.tmp", "wt", compresslevel=3) as out,
    ):
        for result in pool.map(read_set, sorted(groups.items())):
            if isinstance(result, str):
                report["exclude_" + result] += 1
                continue
            report["sets_" + result[0]["track"]] += 1
            for c in result:
                families.add(c["group"])
                report["charts"] += 1
                report["heads"] += len(c["notes"])
                report["holds"] += sum(h > 0 for _, _, h, _ in c["notes"])
                out.write(json.dumps(c, ensure_ascii=False, separators=(",", ":")) + "\n")
    report.update(groups=len(families), candidate_sets=len(groups))
    print(report)
    assert report["charts"] > 0
    (LOCAL / "charts.tmp").replace(LOCAL / "charts.jsonl.gz")
    (LOCAL / "source.json").write_text(
        json.dumps(
            dict(report, manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest()),
            indent=2,
        )
    )
