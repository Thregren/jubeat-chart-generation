"""Compare explicit hold controls, including strict suite selection, on fitting music."""

from collections import Counter

import numpy as np
import torch

from core import SEED, save

from arrange import listen
from evaluate_music import read
from generate import read_models
from rules import Chart
from v11 import ROOT
from v11.cache import rows
from v11.generate import merge_choices
from v11.hold_intent import SCENES, acoustic_scores, propose
from v11.hold_moves import guide
from v11.motifs import decorate
from v11.phrases import bar_links, links
from v11.pick import verify_layout
from v11.prepare_eval import read_plans
from v11.solver import batched, choose, objective, refine


def guided(plans, net):
    pool = []
    notes = {}
    references = {}
    index = {r["sha"]: r for r in rows("hold", False)}
    for i in range(0, len(plans), 3):
        suite = plans[i : i + 3]
        x, _ = read(index[suite[0]["audio_sha256"]])
        pred, _ = listen(net, x, [p["level"] for p in suite])
        for j, p in enumerate(suite):
            other = {
                (a, e)
                for z in suite
                if z is not p
                for a, r in zip(z["times"], z["releases"], strict=True)
                for e in r
            }
            score = acoustic_scores(p, pred, x)
            for c in range(3):
                v = decorate(dict(p, candidate=c), seed=SEED)
                references[(i + j, c)] = len(pool)
                pool.append(v)
            for k in sorted(SCENES):
                alt = propose(p, k, score, other)
                if alt is not p:
                    if alt["times"] != p["times"] or alt["counts"] != p["counts"]:
                        raise ValueError("rhythm was changed")
                    if sorted(map(len, alt["releases"])) != sorted(map(len, p["releases"])):
                        raise ValueError("count changed")
                    alt.update(link_pool=links(alt, x), bar_pool=bar_links(alt, x))
                for moved, b in enumerate([p, alt]):
                    for c in range(3):
                        original = references[(i + j, c)]
                        a = pool[original] if b is p else decorate(dict(b, candidate=c), seed=SEED)
                        point = guide(a, k, SEED)
                        if moved and alt is p:
                            loc = notes[(i + j, k, 0, c)]
                        elif point is pool[original]:
                            loc = original
                        else:
                            loc = len(pool)
                            pool.append(point)
                        notes[(i + j, k, moved, c)] = loc
    return pool, notes, references


def main():
    torch.set_num_threads(3)
    plans = read_plans("hold", "fit")
    net, route = read_models("hold", "cpu")
    pool, lookup, raw = guided(plans, net)
    print("compare", len(plans), "layouts", len(pool), flush=True)
    charts, _ = batched(pool, route)
    candidates = refine(pool, charts)
    detected = []
    for p, row in zip(pool, candidates, strict=True):
        verify_layout(p, row["chart"])
        detected.append({name for name, *_ in Chart(row["chart"]).detect()})
    report = {}
    for k in sorted(SCENES):
        totals = Counter(tried=len(plans))
        for i in range(len(plans)):
            results = []
            retained = None
            for m, mode in enumerate(("fixed", "intent")):
                start = i - i % 3
                ids = [
                    lookup[(j, k, m, c)] if i == j else raw[(j, c)]
                    for c in range(3)
                    for j in range(start, start + 3)
                ]
                options = [pool[q] for q in ids]
                s = i % 3
                rows = [dict(candidates[q]) for q in ids]
                if "hold_intent" in options[s]:
                    totals["redirected"] += 1
                if any("hold_hint" in p for p in options[s::3]):
                    totals[mode + "_window"] += 1
                for a in range(s, len(ids), 3):
                    r = rows[a]
                    r["missing"] = k not in detected[ids[a]]
                    r["cost"] = objective(options[a], r) + 1000.0 * r["missing"]
                try:
                    selected = choose(options, rows)
                    if m == 0:
                        retained = (options, rows, selected)
                    passed = not rows[selected[s]]["missing"]
                    for name in ("events", "heads"):
                        passed &= min(np.diff([rows[a]["stats"][name] for a in selected])) >= 0
                    if passed:
                        r = rows[selected[s]]
                        if any(r["checks"][e] for e in ("unresolved", "equal_release", "tip_blocked")):
                            raise ValueError("unsafe")
                except ValueError as err:
                    if "unresolved static layout" not in str(err):
                        raise
                    passed = False
                totals[mode + "_success"] += int(passed)
                results.append(passed)
            final = results[0]
            if not final and retained is not None and "hold_intent" in options[s]:
                totals["retried"] += 1
                _, combined, path = merge_choices(*retained, options[s::3], rows[s::3])
                final = not combined[path[s]]["missing"] and all(
                    np.all(np.diff([combined[a]["stats"][field] for a in path]) >= 0)
                    for field in ("events", "heads")
                )
                if final and any(
                    combined[path[s]]["checks"][e]
                    for e in ("unresolved", "equal_release", "tip_blocked")
                ):
                    raise ValueError("unsafe fallback")
            totals["final_success"] += int(final)
            totals["final_lost"] += int(results[0] and not final)
            totals["new"] += int(results[1] and not results[0])
            totals["lost"] += int(results[0] and not results[1])
        report[k] = totals
        print(k, totals, flush=True)
    save(ROOT / "inner/intent.json", dict(partition="fit", candidates=3, report=report))


if __name__ == "__main__":
    main()
