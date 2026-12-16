"""2026 scoreboard-only analysis. No robot observations or scout inputs."""
import csv
from collections import Counter


def display_clock(t):
    if 20 < t < 23:
        return "pause"
    seconds = (20 if t <= 20 else 163) - t
    return ("auto " if t <= 20 else "teleop ") + f"{seconds//60}:{seconds%60:02d}"


def align(native, overlay, start):
    """Join on the shown game clock. Video offsets drift during the hold at 2:20."""
    sides = ("blue", "red")
    scores = {side: {} for side in sides}
    for frame in overlay.get("seconds", []):
        clock = frame.get("clock")
        elapsed = frame["t"] - start
        if type(clock) is not int or clock < 0 or elapsed < -1 or elapsed > 175:
            continue
        t = (20 if elapsed < 22 else 163) - clock
        if t < 0 or 20 < t < 23 or abs(t-elapsed) > 10:
            continue
        for side in sides:
            score = frame.get(side + "_score")
            if type(score) is int:
                scores[side][t] = score
    fuels = {s: {x["time"]: x["count"] for x in native["channels"][s]} for s in sides}
    paired = {o["time"]: o for o in native.get("observations", [])}
    rows = []
    for t in range(164):
        row = {"time": t, "clock": display_clock(t)}
        for side in sides:
            obs = paired.get(t, {})
            total = obs.get(side + "Points")
            fuel = fuels[side].get(t)
            # Preserve both reads. A spurious leading digit can survive several
            # seconds in the native score crop (Glendale QM12, 116 read as 1116).
            overlay_total = scores[side].get(t)
            row[side+"_native_total"] = total
            row[side+"_overlay_total"] = overlay_total
            if (total is not None and overlay_total is not None
                    and abs(total-overlay_total) >= 100):
                total, source = overlay_total, "overlay (conflict)"
            elif total is not None:
                fuel, source = obs[side], "native"
            else:
                total = scores[side].get(t)
                source = "overlay" if total is not None else ""
            row.update({side+"_fuel": fuel, side+"_total": total, side+"_total_source": source,
                        side+"_gap": total-fuel if None not in (fuel, total) else None})
        rows.append(row)
    return rows


def changes(rows, side):
    """Require three agreeing pairs within five seconds. Ignore the frozen final clock."""
    samples = [(r["time"], r[side+"_gap"]) for r in rows
               if r["time"] < 163 and r[side+"_gap"] is not None]
    last, last_t = None, None
    events = []
    for i, (t, gap) in enumerate(samples):
        if gap < 0 or gap > 200 or gap % 5:
            continue
        if gap == last:
            last_t = t
            continue
        window = Counter(g for u, g in samples[i:i+5] if u-t <= 5)
        if window[gap] < 3:
            continue
        if last is not None:
            events.append(dict(time=t, clock=display_clock(t), previous_time=last_t,
                               delta=gap-last, gap=gap, kind="unresolved"))
        last, last_t = gap, t
    return events


def reconcile(rows, side, official):
    events = changes(rows, side)
    # Undo only whole, directly matching provisional credits. Keep both observations.
    pending = []
    for e in events:
        if e["delta"] > 0:
            pending.append(e)
        else:
            e["kind"] = "correction"
            if pending and pending[-1]["delta"] == -e["delta"]:
                pending.pop()["kind"] = "reversed"
    foul = official.get("foul")
    auto, end = official.get("auto_tower"), official.get("end_tower")
    adjustment = official.get("adjustment")
    eligible = [e for e in pending if e["time"]-e["previous_time"] <= 5]
    # Only allocate a category if its entire official budget agrees. Ambiguous
    # tower windows and late changes remain unassigned rather than forcing a fit.
    if adjustment == 0 and auto is not None and end is not None:
        for budget, window in ((auto, lambda t: t <= 26), (end, lambda t: t >= 133)):
            group = [e for e in eligible if window(e["time"])]
            if budget and sum(e["delta"] for e in group) == budget and len(group) == 1:
                group[0]["kind"] = "possible climb"
        candidates = [e for e in eligible if e["kind"] == "unresolved"
                      and (not auto or e["time"] > 26) and (not end or e["time"] < 133)]
        if foul and sum(e["delta"] for e in candidates) == foul:
            for e in candidates:
                e["kind"] = "likely foul credit"
    timed = sum(e["delta"] for e in events if e["kind"] == "likely foul credit")
    return dict(events=events, foul_points=foul, untimed_foul=None if foul is None else foul-timed,
                auto_tower=auto, end_tower=end, adjustment=adjustment,
                paired_seconds=sum(r[side+"_gap"] is not None for r in rows))


def analyze(native, overlay, start, official, path):
    rows = align(native, overlay, start)
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return {s: reconcile(rows, s, official.get(s, {})) for s in ("blue", "red")}
