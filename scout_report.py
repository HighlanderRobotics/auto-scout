"""Per-robot scouting report from consistent team names + camera calibration (+ overlay scores).

  .venv/bin/python scout_report.py --match matches/X/match_config.json --run runs/X_ids \
      --calibration matches/X/calibration.json --timeline matches/X/timeline.json --out runs/X_scout

Reads RUN/predictions_bridged (else predictions), projects every named box to the field (bottom
center of the box, 15 in back to the robot center) and measures, per robot: where it started, what it
did in auto (left the alliance zone, reached the center, trench/bump crossings), teleop zone time,
distance driven and how much of the match it was visible. Alliance scores come from the overlay.
Writes report.html (open via the app or serve_runs.py) and report.json, including a DRAFT list of
Lovat-style events (START_MATCH, CROSS). Nothing is uploaded. No API calls.

Lovat positions are from each robot's own driver station: blue looks toward the red wall, so blue's
LEFT is the far side of this camera view; red's LEFT is the near side.
Not measured: fuel scored per robot, intake, defense quality and climbs (use official data for climbs).
"""
import argparse
import html
import json
import math
from pathlib import Path

from camera_shift import frame_matrix

from auto_paths import load_calibration
from consistent_ids import load_match
from field_calibration import BUMP_FAR_Y, BUMP_NEAR_Y, HUB, HUB_FACE, HUB_NEAR_Y, L, W
from identity_paths import robot_center

AUTO_END, TELEOP_START, MATCH_END = 20.0, 23.0, 163.0
MAX_STEP_S = 0.6        # consecutive sightings closer than this are "seen" driving
MAX_CROSS_GAP_S = 4.0   # a crossing hidden longer than this is not counted
JUMP_IN = 70.0          # ignore single-frame jumps longer than this (inches per 0.2 s ~ 29 ft/s)
MAX_SPEED_IN_S = 250.0  # ~21 ft/s: faster "moves" are a name briefly on the wrong robot, not driving


def lane_of(y_in):
    if y_in < BUMP_FAR_Y:
        return "far_trench"
    if y_in < W / 2 - HUB / 2:
        return "far_bump"
    if y_in < HUB_NEAR_Y:
        return "hub"
    if y_in < BUMP_NEAR_Y:
        return "near_bump"
    return "near_trench"


def lovat_position(lane, alliance):
    if lane == "hub":
        return "HUB"
    far = lane.startswith("far")
    left = far if alliance == "blue" else not far
    return f"{'LEFT' if left else 'RIGHT'}_{'TRENCH' if lane.endswith('trench') else 'BUMP'}"


def side_words(lane, alliance):
    return {"HUB": "center (hub line)", "LEFT_TRENCH": "left trench", "LEFT_BUMP": "left bump",
            "RIGHT_TRENCH": "right trench", "RIGHT_BUMP": "right bump"}[lovat_position(lane, alliance)]


def load_points(cfg, predictions, calibration_path):
    calibration, matrix = load_calibration(calibration_path)
    offset_pct = 15.0 / W * 100
    pts = {t: [] for t in cfg["teams"]}
    for path in sorted(Path(predictions).glob("f_*.json")):
        d = json.loads(path.read_text())
        t = round(d["time_s"] - cfg["t0"], 3)
        if not -1 <= t <= MATCH_END + 2:
            continue
        current = frame_matrix(calibration, matrix, int(path.stem[2:]))
        for r in d["robots"]:
            if r["team"] in pts and r.get("visible", True):
                c = robot_center(r["box"], current, offset_pct)
                if c:
                    pts[r["team"]].append({"t": t, "x": c[0] * L / 100, "y": c[1] * W / 100,
                                           "bridged": bool(r.get("bridged"))})
    for team, p in pts.items():
        p.sort(key=lambda q: q["t"])
        # Drop isolated teleport points (box briefly on the wrong object).
        keep = []
        for i, q in enumerate(p):
            prev, nxt = (p[i - 1] if i else None), (p[i + 1] if i + 1 < len(p) else None)
            far = lambda a: a is not None and abs(a["t"] - q["t"]) <= MAX_STEP_S and math.hypot(a["x"] - q["x"], a["y"] - q["y"]) > JUMP_IN
            if far(prev) and far(nxt):
                continue
            keep.append(q)
        pts[team] = keep
    return pts


def own_x(p, alliance):
    """Inches from this robot's own alliance wall."""
    return p["x"] if alliance == "blue" else L - p["x"]


def crossings(points, alliance):
    """Passes through either hub's line (the trench/bump/hub column) with the lane used."""
    out = []
    cols = {"own": (HUB_FACE, HUB_FACE + HUB), "opponent": (L - HUB_FACE - HUB, L - HUB_FACE)}
    for a, b in zip(points, points[1:]):
        dt = b["t"] - a["t"]
        if dt <= 0 or dt > MAX_CROSS_GAP_S:
            continue
        if math.hypot(b["x"] - a["x"], b["y"] - a["y"]) > MAX_SPEED_IN_S * dt + 24:
            continue
        xa, xb = own_x(a, alliance), own_x(b, alliance)
        for which, (lo, hi) in cols.items():
            mid = (lo + hi) / 2
            if (xa - mid) * (xb - mid) < 0:
                f = (mid - xa) / (xb - xa)
                y = a["y"] + f * (b["y"] - a["y"])
                lane = lane_of(y)
                out.append({"t": round(a["t"] + f * dt, 2), "hub": which, "lane": lane,
                            "position": lovat_position(lane, alliance), "direction": "out" if xb > xa else "back",
                            "seen": dt <= MAX_STEP_S + 1e-6})
    return out


def distance(points, t0, t1):
    seg = [p for p in points if t0 <= p["t"] < t1]
    total = 0.0
    for a, b in zip(seg, seg[1:]):
        dt, d = b["t"] - a["t"], math.hypot(b["x"] - a["x"], b["y"] - a["y"])
        if 0 < dt <= MAX_STEP_S and d <= MAX_SPEED_IN_S * dt:
            total += d
    return total


def visible_share(points, t0, t1, fps):
    n = sum(1 for p in points if t0 <= p["t"] < t1)
    return min(1.0, n / max(1, (t1 - t0) * fps))


def zone_share(points, alliance, t0, t1):
    seg = [own_x(p, alliance) for p in points if t0 <= p["t"] < t1]
    if not seg:
        return None
    own = sum(x < HUB_FACE for x in seg) / len(seg)
    opp = sum(x > L - HUB_FACE for x in seg) / len(seg)
    return {"own_zone": round(own, 3), "neutral": round(1 - own - opp, 3), "opponent_zone": round(opp, 3)}


def score_at(timeline, video_t):
    best = None
    for s in timeline.get("seconds", []):
        if s["t"] <= video_t and s.get("blue_score") is not None and s.get("red_score") is not None:
            best = s
    return (best["blue_score"], best["red_score"]) if best else (None, None)


def robot_report(team, alliance, points, fps, timeline=None):
    auto = [p for p in points if p["t"] < AUTO_END]
    start = next((p for p in auto if p["t"] <= 2.0), None)
    cross = crossings(points, alliance)
    auto_cross = [c for c in cross if c["t"] < AUTO_END]
    tele_cross = [c for c in cross if c["t"] >= TELEOP_START]
    max_own = max((own_x(p, alliance) for p in auto), default=None)
    r = {"team": team, "alliance": alliance, "observations": len(points),
         "auto": {"visible": round(visible_share(points, 0, AUTO_END, fps), 3),
                  "start": None if start is None else {"x_in": round(start["x"]), "y_in": round(start["y"]),
                                                       "position": side_words(lane_of(start["y"]), alliance)},
                  "left_alliance_zone": None if max_own is None else max_own > HUB_FACE + HUB,
                  "reached_center_line": None if max_own is None else max_own > L / 2,
                  "farthest_from_wall_in": None if max_own is None else round(max_own),
                  "crossings": auto_cross,
                  "distance_ft": round(distance(points, 0, AUTO_END) / 12, 1)},
         "teleop": {"visible": round(visible_share(points, TELEOP_START, MATCH_END, fps), 3),
                    "zones": zone_share(points, alliance, TELEOP_START, MATCH_END),
                    "crossings": len(tele_cross),
                    "trench_crossings": sum(c["lane"].endswith("trench") for c in tele_cross),
                    "bump_crossings": sum(c["lane"].endswith("bump") for c in tele_cross),
                    "unclear_crossings": sum(c["lane"] == "hub" for c in tele_cross),
                    "distance_ft": round(distance(points, TELEOP_START, MATCH_END) / 12, 1)}}
    used = {c["lane"].split("_")[1] for c in cross if c["lane"] != "hub"}
    r["field_traversal"] = "trench and bump" if used == {"trench", "bump"} else (next(iter(used)) + " only" if used else "stayed on one side")
    events = [[0.0, "START_MATCH", "NONE"]] + [[c["t"], "CROSS", c["position"]] for c in cross]
    r["lovat_draft"] = {"scouter": "Video Scout", "draft": True, "events": events,
                        "note": "Positions from video; CROSS only. Scoring, intake, defense and climbs are not measured."}
    r["path"] = [[round(p["t"], 1), round(p["x"] / L * 100, 2), round(p["y"] / W * 100, 2)] for p in points]
    from auto_routes import classify
    route = classify(r, timeline)
    r["auto"]["standardized"] = {key: route[key] for key in
                                  ("start", "route", "exit_lane", "trips", "returns", "issues", "sequence", "standard_sequence", "actions")}
    return r


def build(cfg, run, calibration, timeline_path=None):
    preds = run / "predictions_bridged" if (run / "predictions_bridged").is_dir() else run / "predictions"
    pts = load_points(cfg, preds, calibration)
    timeline = json.loads(Path(timeline_path).read_text()) if timeline_path and Path(timeline_path).is_file() else {}
    t0 = cfg["t0"]
    auto_b, auto_r = score_at(timeline, t0 + TELEOP_START)
    final_b, final_r = score_at(timeline, t0 + MATCH_END + 5)
    from defense import estimate
    robots = [robot_report(t, cfg["alliance"][t], pts[t], cfg["fps"], timeline) for t in cfg["teams"]]
    pressure = estimate(robots)
    for robot in robots:
        robot["possible_defense"] = pressure[robot["team"]]
    return {"title": cfg.get("name", ""), "auto_start_video_s": t0, "calibration": str(calibration),
            "predictions": str(preds),
            "score": {"blue_after_auto": auto_b, "red_after_auto": auto_r, "blue_final": final_b, "red_final": final_r},
            "robots": robots,
            "notes": ["Positions are estimates from one broadcast camera; robots hidden behind a hub are guessed or missed.",
                      "Crossings marked 'guessed' were hidden for part of the pass; 'unclear' ones projected onto the hub itself, so the lane is unknown.",
                      "Moves faster than about 21 ft/s are ignored (a name briefly on the wrong robot).",
                      "Alliance scores come from the broadcast overlay (read locally).",
                      "Not measured: fuel per robot, intake, defense quality, climbs (use official data)."]}


def pct(v):
    return "–" if v is None else f"{round(v * 100)}%"


def yes(v):
    return "unknown" if v is None else ("yes" if v else "no")


def scoreboard(report):
    """Never substitute alliance points for counted fuel or fill missing OCR from TBA."""
    channels = report.get("lovat", {}).get("channels", {})
    out = []
    for side in ("blue", "red"):
        official = report.get("official", {}).get(side, {})
        samples = channels.get(side) or []
        out.append(dict(side=side, total_ocr=report["score"].get(side + "_final"),
                        fuel_ocr=samples[-1]["count"] if samples else None,
                        fuel_time=samples[-1]["time"] if samples else None,
                        total_tba=official.get("total"), fuel_tba=official.get("fuel")))
    return out


def score_table(report):
    rows = []
    for side in scoreboard(report):
        cells = "".join("<td>" + (str(side[k]) if type(side[k]) in (int, float) else "—") + "</td>"
                        for k in ("total_ocr", "total_tba", "fuel_ocr", "fuel_tba"))
        rows.append(f'<tr><th>{side["side"].title()}</th>{cells}</tr>')
    return ('<table><thead><tr><th>Alliance</th><th>Last total OCR</th><th>TBA final points</th>'
            '<th>Last Lovat fuel</th><th>TBA fuel count</th></tr></thead><tbody>' +
            "".join(rows) + '</tbody></table><p class="sub">Totals include non-fuel points. '
            'Video readings can precede late score updates. A dash means unavailable.</p>')


def credit_table(report):
    if "credits" not in report:
        return ""
    def points(x):
        return "—" if type(x) is not int else str(x)

    rows = []
    for side, credit in report["credits"].items():
        entries = []
        for event in credit["events"]:
            entries.append(f'{event["clock"]} · {event["delta"]:+d} {event["kind"]}')
        if credit["untimed_foul"]:
            entries.append(f'{credit["untimed_foul"]} foul points without reliable timing')
        events = "<br>".join(entries) or "No stable change observed"
        rows.append(f'<tr><th>{side.title()}</th><td>{points(credit["foul_points"])}</td>'
                    f'<td>{points(credit["auto_tower"])}</td><td>{points(credit["end_tower"])}</td>'
                    f'<td>{events}</td></tr>')
    return ('<h2>Fouls and climbs</h2><table><thead><tr><th>Credited alliance</th>'
            '<th>Foul points</th><th>Auto climb</th><th>Endgame climb</th>'
            '<th>Estimated scoreboard changes</th></tr></thead><tbody>' + "".join(rows) +
            '</tbody></table><p class="sub">Official points come from TBA. The clock shows when '
            'a change appeared on screen. An infraction may have happened earlier. The overlay '
            'can freeze at zero. Late points remain untimed. '
            '<a href="scoreboard.csv" style="color:#7dd3fc">Per-second fuel and scores</a></p>')


def render_html(report, out, map_link=None):
    colors = {"blue": ["#60a5fa", "#22d3ee", "#a78bfa"], "red": ["#fb7185", "#fbbf24", "#f472b6"]}
    seen = {"blue": 0, "red": 0}
    cards = []
    for r in report["robots"]:
        col = colors[r["alliance"]][seen[r["alliance"]] % 3]
        seen[r["alliance"]] += 1
        r["_color"] = col
        a, t = r["auto"], r["teleop"]
        cross = "".join(f"<li>{c['t']:.1f}s · {html.escape(c['position'].replace('_', ' ').lower())}"
                        f"{'' if c['seen'] else ' <em>(guessed)</em>'} · {'out' if c['direction'] == 'out' else 'back'} past {'own' if c['hub'] == 'own' else 'far'} hub</li>"
                        for c in a["crossings"]) or "<li>none seen</li>"
        z = t["zones"] or {}
        bar = "".join(f'<i style="width:{z.get(k, 0) * 100:.1f}%;background:{c}" title="{lbl} {pct(z.get(k))}"></i>'
                      for k, c, lbl in (("own_zone", "#334155", "own zone"), ("neutral", "#64748b", "neutral"), ("opponent_zone", "#f59e0b", "opponent zone")))
        route = a.get("standardized", {})
        start = route.get("start", a["start"]["position"] if a["start"] else "not seen at the start")
        category = route.get("route", "Unknown") + (" · review" if route.get("issues") else "")
        pressure = r.get("possible_defense", {})
        spans = ", ".join(f'{s["start"]}–{s["end"]} s vs {html.escape(s["opponent"])}'
                          for s in pressure.get("intervals", []))
        cards.append(f"""<section class="robot {r['alliance']}"><header><span class="dot" style="background:{col}"></span><h2>{html.escape(r['team'])}</h2>
<span class="tag">{r['alliance']}</span></header><canvas data-team="{html.escape(r['team'])}" width="520" height="260"></canvas>
<h3>Auto <small>seen {pct(a['visible'])} of the time</small></h3>
<p>{html.escape(route.get("sequence", ""))}</p><small>Near and far follow the camera. Shoot? indicates possible alliance scoring during a stop.</small>
<dl><dt>Auto path</dt><dd>{html.escape(category)}</dd><dt>Started</dt><dd>{html.escape(start)}</dd><dt>Left alliance zone</dt><dd>{yes(a['left_alliance_zone'])}</dd>
<dt>Reached center line</dt><dd>{yes(a['reached_center_line'])}</dd><dt>Drove</dt><dd>{a['distance_ft']} ft seen</dd></dl>
<ul class="cross">{cross}</ul>
<h3>Teleop <small>seen {pct(t['visible'])} of the time</small></h3>
<div class="zones">{bar}</div><div class="zl"><span>own zone {pct(z.get('own_zone'))}</span><span>neutral {pct(z.get('neutral'))}</span><span>opponent zone {pct(z.get('opponent_zone'))}</span></div>
<dl><dt>Hub-line crossings</dt><dd>{t['crossings']} ({t['trench_crossings']} trench, {t['bump_crossings']} bump{f", {t['unclear_crossings']} unclear" if t['unclear_crossings'] else ''})</dd>
<dt>Drove</dt><dd>{t['distance_ft']} ft seen</dd><dt>Traversal</dt><dd>{html.escape(r['field_traversal'])}</dd></dl>
<h3>Possible defense · {pressure.get("seconds", 0)} s</h3>
<p>{spans or "No sustained close pairs observed"}</p>
<small>Times from auto start. Proximity can include traffic. Opponents all visible for {pressure.get("all_opponents_visible", 0)} of 140 s.</small></section>""")
    s = report["score"]
    score = (f'<small>After auto · Blue {s["blue_after_auto"]} · Red {s["red_after_auto"]}</small>'
             if s["blue_after_auto"] is not None else "")
    data = json.dumps({r["team"]: {"color": r["_color"], "path": r["path"]} for r in report["robots"]})
    link = f'<a class="btn" href="{html.escape(map_link)}">Open path map ›</a>' if map_link else ""
    if "lovat" in report:
        link += '<a class="btn" href="lovat.json">Raw OCR</a>'
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Scouting report · {html.escape(report['title'])}</title>
<style>
body{{margin:0;background:#0b1220;color:#e2e8f0;font:14px -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}}
main{{max-width:1180px;margin:auto;padding:26px}} h1{{margin:0 0 4px;font-size:24px}} .sub{{color:#94a3b8}}
.top{{display:flex;align-items:center;gap:20px;margin-bottom:20px}} .top>div:first-child{{flex:1}}
.score{{display:grid;grid-template-columns:auto auto auto;align-items:center;gap:6px 14px;text-align:center;background:#111a2e;border:1px solid #22314f;border-radius:14px;padding:10px 18px}}
.score b{{font-size:30px}} .score .b{{color:#60a5fa}} .score .r{{color:#fb7185}} .score small{{grid-column:1/4;color:#94a3b8}}
.btn{{background:#3b82f6;color:white;text-decoration:none;padding:9px 14px;border-radius:8px;font-weight:600}}
table{{width:100%;background:#111a2e;border-radius:12px;text-align:center}}td,th{{padding:8px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:16px}}
.robot{{background:#111a2e;border:1px solid #22314f;border-radius:14px;padding:14px 16px}} .robot.blue{{border-top:3px solid #3b82f6}} .robot.red{{border-top:3px solid #f43f5e}}
.robot header{{display:flex;align-items:center;gap:10px}} .robot h2{{margin:0;font-size:22px}} .dot{{width:14px;height:14px;border-radius:50%}}
.tag{{margin-left:auto;text-transform:uppercase;font-size:11px;letter-spacing:.06em;color:#94a3b8}}
canvas{{width:100%;margin:10px 0 4px;border-radius:8px;background:#0d1628}}
h3{{margin:12px 0 6px;font-size:13px;text-transform:uppercase;letter-spacing:.05em;color:#cbd5e1}} h3 small{{text-transform:none;letter-spacing:0;color:#64748b;font-weight:400;margin-left:6px}}
dl{{display:grid;grid-template-columns:auto 1fr;gap:4px 12px;margin:0}} dt{{color:#94a3b8}} dd{{margin:0}}
.cross{{margin:6px 0 0;padding-left:18px;color:#cbd5e1}} .cross em{{color:#fbbf24;font-style:normal}}
.zones{{display:flex;height:10px;border-radius:6px;overflow:hidden;background:#0d1628}} .zones i{{display:block}}
.zl{{display:flex;justify-content:space-between;color:#94a3b8;font-size:11.5px;margin:4px 0 8px}}
.notes{{color:#94a3b8;font-size:12.5px;margin-top:22px;line-height:1.6}} .legend{{color:#64748b;font-size:11.5px}}
</style></head><body><main>
{('<p role="alert" style="color:#fbbf24">' + html.escape(report["ocr_warning"]) + '</p>') if report.get("ocr_warning") else ''}
<div class="top"><div><h1>{html.escape(report['title'])}</h1><div class="sub">Video scouting report · auto starts at {report['auto_start_video_s']:.1f} s of the video · positions from one camera</div></div>{score}{link}</div>
{score_table(report)}
{credit_table(report)}
<div class="grid">{''.join(cards)}</div>
<p class="legend">Map: blue wall on the left, far side at the top. Bright line = auto, faint line = teleop.</p>
<div class="notes">{'<br>'.join(html.escape(n) for n in report['notes'])}</div>
</main><script>
const D={data};
document.querySelectorAll('canvas[data-team]').forEach(cv=>{{const r=D[cv.dataset.team],c=cv.getContext('2d'),W=cv.width,H=cv.height,P=(x,y)=>[10+x/100*(W-20),10+y/100*(H-20)];
c.strokeStyle='#2b3b5c';c.lineWidth=2;c.strokeRect(10,10,W-20,H-20);c.beginPath();c.moveTo(W/2,10);c.lineTo(W/2,H-10);c.stroke();
for(const [hx,col] of [[{(HUB_FACE + HUB / 2) / L * 100:.3f},'#173e68'],[{100 - (HUB_FACE + HUB / 2) / L * 100:.3f},'#632b3b']]){{const [x,y]=P(hx,{BUMP_FAR_Y / W * 100:.3f}),[x2,y2]=P(hx,{BUMP_NEAR_Y / W * 100:.3f}),w={HUB / L * 100:.3f}/100*(W-20);c.fillStyle=col;c.fillRect(x-w/2,y,w,y2-y)}}
c.lineJoin=c.lineCap='round';for(const [phase,alpha,width] of [['tele',.28,1.5],['auto',1,2.5]]){{c.strokeStyle=r.color;c.globalAlpha=alpha;c.lineWidth=width;c.beginPath();let prev=null;
for(const [t,x,y] of r.path){{const inPhase=phase==='auto'?t<20:t>=20;if(!inPhase){{prev=null;continue}}const [px,py]=P(x,y);
const dist=prev?Math.hypot((x-prev[1])*{L / 100:.3f},(y-prev[2])*{W / 100:.3f}):0;if(prev&&t-prev[0]<=0.61&&dist<={MAX_SPEED_IN_S}*(t-prev[0]))c.lineTo(px,py);else c.moveTo(px,py);prev=[t,x,y]}}c.stroke()}}c.globalAlpha=1;
const s=r.path.find(p=>p[0]<2);if(s){{const [x,y]=P(s[1],s[2]);c.fillStyle=r.color;c.beginPath();c.arc(x,y,5,0,7);c.fill()}}}});
</script></body></html>"""
    (out / "report.html").write_text(page)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--match", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--timeline", type=Path)
    p.add_argument("--map-link", help="relative link to the auto map page")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    cfg = load_match(a.match)
    report = build(cfg, a.run, a.calibration, a.timeline)
    a.out.mkdir(parents=True, exist_ok=True)
    native = a.match.parent / "lovat.json"
    warning = a.match.parent / "ocr_warning.json"
    if warning.exists() and not native.exists():
        report["ocr_warning"] = json.loads(warning.read_text())
    if native.exists():
        result = json.loads(native.read_text())
        report["lovat"] = {k: result[k] for k in ("matchKey", "videoKey", "channels")}
        (a.out / "lovat.json").write_bytes(native.read_bytes())
    official = a.match.parent / "official.json"
    if official.exists():
        report["official"] = json.loads(official.read_text())
    if native.exists():
        from scoreboard_events import analyze
        overlay = json.loads(a.timeline.read_text()) if a.timeline and a.timeline.is_file() else {}
        report["credits"] = analyze(result, overlay, cfg["t0"], report.get("official", {}),
                                    a.out / "scoreboard.csv")
    report["scoreboard"] = scoreboard(report)
    render_html(report, a.out, a.map_link)
    for r in report["robots"]:
        r.pop("_color", None)
    (a.out / "report.json").write_text(json.dumps(report, indent=1))
    for r in report["robots"]:
        au = r["auto"]
        print(f"{r['team']:>6} {r['alliance']:4} start {au['start']['position'] if au['start'] else '?':18} "
              f"left zone {yes(au['left_alliance_zone']):7} auto crossings {len(au['crossings'])} "
              f"teleop crossings {r['teleop']['crossings']} seen {pct(r['teleop']['visible'])}", flush=True)
    print(f"Open {a.out / 'report.html'}", flush=True)


if __name__ == "__main__":
    main()
