"""Local panel exchanges scored on all affected hand paths, not just one chord."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass

from assessment import playback_checks
from v11.ergonomics import assign_tips, contacts
from v11.quality import arrow_stats
from v12 import COOLDOWN, GRACE, RAPID, TRAVEL_WINDOW
from v12.arrows import line_tips, pair_bias
from v12.curve import curve
from v12.hands import DISTANCE, audit, mask, partitions, passages, solve
from v12.intensity import SYNC, load, rapid_budget, sides


def conflicts(notes):
    """Interval graph. Adjacent notes must never have the same panel."""
    edges = [set() for _ in notes]
    active = {}
    for i, (t, _, e, _) in enumerate(notes):
        active = {k: u for k, u in active.items() if u > t}
        edges[i].update(active)
        for j in active:
            edges[j].add(i)
        active[i] = max(t + COOLDOWN, e + GRACE + 1 if e else 0)
    return edges


def exchanges(colors, edges, roots):
    """Recolour the connected component for a pair of panel labels.

    A directly free panel is the one-vertex case. Following conflicts in
    both directions also protects future notes whose panels are reserved.
    """
    seen = set()
    for i in sorted(roots):
        p = colors[i]
        for q in range(16):
            if q == p:
                continue
            stack = [i]
            touched = {i}
            while stack and len(touched) <= 48:
                j = stack.pop()
                other = q if colors[j] == p else p
                for k in edges[j]:
                    if k not in touched and colors[k] == other:
                        touched.add(k)
                        stack.append(k)
            if len(touched) > 48:
                continue
            key = (min(p, q), max(p, q), frozenset(touched))
            if key in seen:
                continue
            seen.add(key)
            yield {k: q if colors[k] == p else p for k in touched}


def strain_cost(value):
    # Avoid trading one extreme movement for many tiny improvements.
    return value + 2.55 * max(0.0, value - 0.85) ** 2


def burden(path):
    return sum(strain_cost(x) for _, _, x in path.poses)


@dataclass
class Move:
    edits: dict
    paths: dict
    score: tuple


class Layout:
    def __init__(self, notes, protected):
        self.notes = notes
        self.protected = protected
        self.colors = [p for _, p, _, _ in notes]
        self.blocks = list(passages(notes))
        self.paths = [solve(b, self.colors) for b in self.blocks]
        self.owner = {i: j for j, block in enumerate(self.blocks) for f in block for i in f.hits}
        self.edges = conflicts(notes)
        self.soft_landings = 0
        self.release_handoffs = 0
        self.pivots = 0

    def cost(self, i, q):
        _, p, e, _ = self.notes[i]
        if p == q:
            return 0.0
        return 0.54 + 0.065 * DISTANCE[p][q] + 0.21 * bool(e) + 1.65 * (i in self.protected)

    def moves(self, block_id, frame_id, first=None):
        frame = self.blocks[block_id][frame_id]
        roots = set(frame.ids)
        roots.update(i for i, gap in frame.recent)
        colors = self.colors.copy()
        if first:
            for i, q in first.edits.items():
                colors[i] = q
        for swap in exchanges(colors, self.edges, roots):
            edits = first.edits | swap if first else swap
            affected = {self.owner[i] for i in edits}
            if block_id not in affected:
                continue
            trial = self.colors.copy()
            penalty = 0.0
            for i, q in edits.items():
                penalty += self.cost(i, q) - self.cost(i, trial[i])
                trial[i] = q
            paths = {j: solve(self.blocks[j], trial) for j in sorted(affected)}
            errors = sum(len(p.faults) - len(self.paths[j].faults) for j, p in paths.items())
            strain = sum(burden(p) - burden(self.paths[j]) for j, p in paths.items())
            yield Move(edits, paths, (errors, penalty + strain, len(edits)))

    def accept(self, move):
        for i, q in move.edits.items():
            self.colors[i] = q
        for j, path in move.paths.items():
            self.paths[j] = path

    def ease_releases(self):
        """Let the free hand take a tap as the other side releases.

        Only change an unprotected tap. Do not move a paired relay, break
        a phrase, or exchange the old stretch for a worse one elsewhere.
        """
        for j, block in enumerate(self.blocks):
            for frame in block:
                if not frame.carry or any(self.notes[i][2] for i in frame.hits):
                    continue
                if any(abs(self.notes[i][2] - frame.tick) > SYNC for i in frame.carry):
                    continue
                side = sides(mask(frame.carry, self.colors))
                if side == 3:
                    continue
                targets = [i for i in frame.hits if sides(1 << self.colors[i]) == side]
                if len(targets) != 1 or targets[0] in self.protected:
                    continue
                i = targets[0]
                busy = mask(self.edges[i], self.colors)
                p = self.colors[i]
                options = []
                for q, dist in enumerate(DISTANCE[p]):
                    if dist > 5 or busy >> q & 1 or sides(1 << q) == side:
                        continue
                    self.colors[i] = q
                    path = solve(block, self.colors)
                    self.colors[i] = p
                    if not path.faults and burden(path) <= burden(self.paths[j]):
                        options.append((path.cost + 0.06 * dist, q, path))
                if options:
                    _, self.colors[i], self.paths[j] = min(options)
                    self.release_handoffs += 1

    def ease_landings(self, slot):
        """Try a one-cell correction to an unprotected, very fast tap jump.

        Only try independent tap frames. Requiring the entire neighbourhood
        to fit guarantees that the move cannot shift a jump to the next beat.
        """
        width = TRAVEL_WINDOW[slot]
        frames = [frame for block in self.blocks for frame in block]
        times = [f.tick for f in frames]
        for a, b in zip(frames, frames[1:]):
            if b.tick - a.tick > RAPID or a.anchors or b.anchors:
                continue
            if partitions(mask(a.hits + b.hits, self.colors)):
                continue
            options = []
            for f in (a, b):
                block = self.owner[f.hits[0]]
                if len(f.hits) > 2 or len(self.blocks[block]) != 1:
                    continue
                near = frames[bisect_left(times, f.tick - width) : bisect_right(times, f.tick + width)]
                if any(n.anchors for n in near):
                    continue
                keys = mask((i for n in near for i in n.hits), self.colors)
                for i in f.hits:
                    if i in self.protected:
                        continue
                    p = self.colors[i]
                    busy = mask(self.edges[i], self.colors)
                    for q, d in enumerate(DISTANCE[p]):
                        if (
                            0 < d <= 2
                            and not (busy >> q & 1)
                            and partitions((keys ^ (1 << p)) | (1 << q))
                        ):
                            options.append((d, i, q, block))
            if options:
                _, i, q, block = min(options)
                self.colors[i] = q
                self.paths[block] = solve(self.blocks[block], self.colors)
                self.soft_landings += 1

    def occupied_actions(self, blocks):
        """Find the exact attacks taken by a holding hand along the fitted path."""
        notes, poses, occupied = [], [], {}
        for j in blocks:
            for frame, pose in zip(self.blocks[j], self.paths[j].poses, strict=True):
                poses.append((frame.tick, *pose))
                for i in frame.hits:
                    t, _, end, tip = self.notes[i]
                    notes.append((t, self.colors[i], end, tip))
        stats = load(notes, poses, occupied_times=occupied)
        return stats, occupied

    def share_work(self, slot, level):
        """Offer a nearby tap to the other hand only on over-budget paths.

        A rapid double may pivot around one stationary panel while keeping
        its shape. Never move a long head, directed gesture or return.
        Recheck the complete sustained block, including earlier ownership.
        """
        if any(p.faults for p in self.paths):
            return 0
        stats, occupied = self.occupied_actions(range(len(self.blocks)))
        goal = curve(slot, level)
        units = (self.notes[-1][0] - self.notes[0][0]) / 36000
        excess = len(occupied) - max(1, round(1.20 * stats["during"] * goal["hand_ratio"]))
        quick = stats["rapid_same_hand"] - rapid_budget(goal, units, stats["during"], 0.70)
        keep_side = round(0.80 * goal["side_ratio"] * stats["during"])
        spare = stats["same_side"] - keep_side
        if max(excess, quick) <= 0:
            return 0
        candidates = []
        for j, block in enumerate(self.blocks):
            for k, frame in enumerate(block):
                if frame.tick not in occupied or len(frame.hits) > 2:
                    continue
                if len(frame.hits) == 2 and not occupied[frame.tick]:
                    continue
                if any(self.notes[i][2] or i in self.protected for i in frame.hits):
                    continue
                for i in frame.hits:
                    candidates.append((not occupied[frame.tick], -self.paths[j].poses[k][2], j, k, i))
        edits = 0
        for _, _, j, k, i in sorted(candidates):
            if max(excess, quick) <= 0:
                break
            tick = self.blocks[j][k].tick
            before, old = self.occupied_actions([j])
            if tick not in old or (excess <= 0 and not old[tick]):
                continue
            p, original = self.colors[i], self.paths[j]
            partner = next((self.colors[h] for h in self.blocks[j][k].hits if h != i), None)
            if partner is not None and (quick <= 0 or not old[tick]):
                continue
            locked = mask(self.edges[i], self.colors)
            proposals = []
            for q, distance in enumerate(DISTANCE[p]):
                if distance > 2 or locked >> q & 1 or q == p:
                    continue
                if partner is not None and DISTANCE[p][partner] != DISTANCE[q][partner]:
                    continue
                self.colors[i] = q
                path = solve(self.blocks[j], self.colors)
                if not path.faults and burden(path) <= burden(original):
                    self.paths[j] = path
                    after, new = self.occupied_actions([j])
                    saved = before["rapid_same_hand"] - after["rapid_same_hand"]
                    lost = before["same_side"] - after["same_side"]
                    if (
                        tick not in new
                        and new.keys() < old.keys()
                        and all(not new[t] or old[t] for t in new)
                        and (lost <= max(0, spare) or saved > 0)
                    ):
                        penalty = distance + 2 * (sides(1 << p) != sides(1 << q))
                        proposals.append(
                            ((-saved, penalty, path.cost, q), path, len(old) - len(new), lost)
                        )
                self.colors[i], self.paths[j] = p, original
            if proposals:
                (delta, _, _, self.colors[i]), self.paths[j], count, lost = min(proposals)
                quick += delta
                excess -= count
                spare -= lost
                self.pivots += int(partner is not None)
                edits += 1
        return edits

    def repair(self, slot):
        for _ in range(3):
            progress = False
            for j, path in enumerate(self.paths):
                for k, cause in path.faults:
                    if (k, cause) not in self.paths[j].faults:
                        continue
                    actions = sorted(self.moves(j, k), key=lambda m: m.score)
                    best = actions[0] if actions else None
                    if best and best.score[0] >= 0:
                        # A short chain may need two swaps. Only commit an
                        # improvement after both have been evaluated together.
                        # Swapping two notes in the same chord can be very
                        # cheap, yet leaves its geometry exactly unchanged.
                        if cause == "span":
                            roots = self.blocks[j][k].ids
                            keys = {self.colors[i] for i in roots}
                            actions = [
                                a
                                for a in actions
                                if {a.edits.get(i, self.colors[i]) for i in roots} != keys
                            ]
                        for action in actions[:24]:
                            for b, trial in action.paths.items():
                                for f, reason in trial.faults:
                                    if b != j and (f, reason) in self.paths[b].faults:
                                        continue
                                    follow = min(
                                        self.moves(b, f, action), key=lambda m: m.score, default=None
                                    )
                                    if follow and follow.score < best.score:
                                        best = follow
                    if best and best.score[0] < 0:
                        self.accept(best)
                        progress = True
            if not progress:
                break
        if any(path.faults for path in self.paths):
            return
        cutoff = {"BSC": 0.85, "ADV": 1.05, "EXT": 1.25}[slot]
        peaks = sorted(
            (-value, j, k)
            for j, path in enumerate(self.paths)
            for k, (_, _, value) in enumerate(path.poses)
            if value >= cutoff
        )
        for _, j, k in peaks:
            if self.paths[j].poses[k][2] < cutoff:
                continue
            best = min(self.moves(j, k), key=lambda m: m.score, default=None)
            if best and best.score[0] == 0 and best.score[1] < -0.10:
                self.accept(best)
        self.ease_releases()
        self.ease_landings(slot)

    def output(self):
        return sorted(
            [t, color, e, q if color == p else -1]
            for (t, p, e, q), color in zip(self.notes, self.colors, strict=True)
        )


def locks(plan):
    """Protect distinctive gestures and both ends of recurring phrases."""
    protected = set(plan.get("guide", {}))
    first = [0]
    for k in plan["counts"]:
        first.append(first[-1] + k)
    for a, b, n, *_ in plan.get("returns", []) + plan.get("replies", []):
        for start in (a, b):
            protected.update(range(first[start], first[start + n]))
    return protected


def finish(chart, plan):
    """Keep the frozen rhythm, polyphony and releases, then recheck the actual output."""
    layout = Layout(chart["notes"], locks(plan))
    layout.repair(chart["slot"])
    if chart["track"] == "hold":
        shared = layout.share_work(chart["slot"], float(chart["level"]))
    notes = layout.output()
    arrows = 0
    if chart["track"] == "hold":
        routed, _ = assign_tips(notes, chart["slot"], pair_bias=pair_bias, full_span_cost=0.30)
        directed = line_tips(routed, plan)
        arrows = sum(a[3] != b[3] for a, b in zip(notes, directed, strict=True))
        notes = directed
    new = dict(chart, notes=notes)
    stats = {}
    stats["panel_changes"] = sum(
        p != row[1] for p, row in zip(layout.colors, layout.notes, strict=True)
    )
    stats["arrow_changes"] = arrows
    stats["soft_landings"] = layout.soft_landings
    if chart["track"] == "hold":
        stats["release_handoffs"] = layout.release_handoffs
        stats["shared_taps"] = shared - layout.pivots
        stats["pivoted_doubles"] = layout.pivots
    return new, recheck(new, stats)


def recheck(chart, stats):
    """Rebuild all contact and load diagnostics for the current notes."""
    playback_checks(chart)
    notes = chart["notes"]
    stats = dict(stats, **contacts(notes))
    if chart["track"] == "hold":
        stats.update(arrow_stats(notes))
        if stats["tip_blocked"]:
            raise ValueError("blocked arrow after hand routing")
    faults, poses = audit(notes)
    if chart["track"] == "hold":
        stats.update(load(notes, poses))
    stats["path_faults"] = len(faults)
    if faults:
        stats["imperfect"] = True
    stats["high_effort"] = sum(d >= 1.25 for _, _, _, d in poses)
    stats["hand_cost"] = sum(strain_cost(d) for _, _, _, d in poses)
    return stats
