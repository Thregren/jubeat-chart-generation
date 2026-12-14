"""Keep arrow geometry legible over a sustained figure."""

from v11.ergonomics import AR, interior, vector
from v12 import GRACE


def pair_bias(p, r):
    """Soft parallel and opposing preferences for a pair of held panels.

    Neighbouring heads on the same axis often have parallel arrows. A
    diagonal spanning the board tends to point inwards. Leave more choice
    to the model at short diagonals, where both directions are common.
    """
    short, long = sorted(map(abs, vector(p, r)))
    if not short:
        return (2.3, 2.3) if long == 3 else (2.75, 1.65)
    if long == 3:
        return 0.7, 2.85
    return (1.0, 2.0) if short == 2 else (0.55, 1.0)


def line_tips(notes, plan):
    """Suggest a common clear direction only on an actual straight run.

    The same panels, releases, attack order and any unrelated arrows stay
    fixed. Keep the original arrows if a common direction would occupy
    another contact, cross the figure or point into an upcoming press.
    """
    hint = plan.get("hold_hint", {})
    if hint.get("tag") != "hold_line":
        return notes
    from rules import line

    runs = [hint["frames"]]
    if "answer" in hint:
        runs.append(hint["answer"])
    result = notes.copy()
    for ix in runs:
        times = {plan["times"][i] for i in ix}
        ids = [i for i, (t, p, e, q) in enumerate(result) if t in times and e]
        panels = [result[i][1] for i in ids]
        if len(ids) != len(times) or len(ids) < 3 or not line(panels):
            continue
        available = []
        for i in ids:
            t, p, e, _ = result[i]
            avoid = set(panels)
            for j, (a, r, b, tip) in enumerate(result):
                if a > e + GRACE:
                    break
                if j != i and max(a, b) + GRACE >= t:
                    avoid.add(r)
                    if b:
                        avoid.add(tip)
            available.append(
                {vector(p, q): q for q in AR[p] if q not in avoid and not interior(p, q) & avoid}
            )
        vectors = set.intersection(*map(set, available))
        if not vectors:
            continue

        def cost(v):
            changed = sum(m[v] != result[i][3] for i, m in zip(ids, available, strict=True))
            return changed, max(map(abs, v)), v

        chosen = min(vectors, key=cost)
        if cost(chosen)[0] > 2:
            continue
        for i, table in zip(ids, available, strict=True):
            t, p, e, _ = result[i]
            result[i] = [t, p, e, table[chosen]]
    return result
