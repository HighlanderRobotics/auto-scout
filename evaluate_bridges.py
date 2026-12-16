"""Replay calibrated gap recovery and mask known tracks using saved detector outputs."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

from consistent_ids import load_match
from field_guard import from_config
from gap_bridge import best_chain, color_ok, iou, select_bridges, PARAMS


def replay(cfg, tracks, data, totals):
    guard = from_config(cfg)
    if not guard or not all("detections" in f for f in tracks["frames"]):
        return
    fps = cfg["fps"]
    frames = {f["index"]: f for f in tracks["frames"]}
    if not all(f in frames and abs(frames[f]["t"]-d["video_s"])<.01 for f,d in enumerate(data["frames"])):
        return
    totals["matches"] += 1
    raw, seen, ids = {}, defaultdict(dict), defaultdict(dict)
    for f,d in enumerate(data["frames"]):
        taken = []
        for r in d["robots"]:
            if r["id"].endswith(":None"):
                continue
            taken.append(r["box"])
            team = r["id"].split(":")[0]
            if team in cfg["teams"]:
                seen[team][f] = r["box"]
                ids[team][f] = r["id"]
        raw[f] = [c for c in frames[f]["detections"] if c["confidence"]>.15
                  and guard.reason(f,c["box"]) is None
                  and all(iou(c["box"],b)<.3 for b in taken)]
    for mode in ("pixel", "field"):
        proposals = []
        for team,boxes in seen.items():
            side = cfg["alliance"][team]
            def attempt(a,b,mask):
                allowed = {}
                for f in range(a+1,b):
                    pool = list(raw[f])
                    if mask:
                        pool.extend(c for c in frames[f]["detections"] if c["confidence"]>.15
                                    and iou(c["box"],boxes[f])>=.5 and guard.reason(f,c["box"]) is None)
                    allowed[f] = [c for c in pool if color_ok(c,side,PARAMS)]
                result = best_chain((a,boxes[a]),(b,boxes[b]),range(a+1,b),allowed,fps,PARAMS,
                                    guard if mode=="field" else None)
                if result and len(result[0])>=.4*(b-a-1):
                    chain, score = result
                    if mask:
                        for f,box,_,_ in chain:
                            totals[mode+" masked "+("hit" if iou(box,boxes[f])>=.5 else "miss")] += 1
                    else:
                        proposals.append(dict(start=a,end=b,team=team,score=score,
                                              boxes=[(f,c) for f,_,_,c in chain]))
            ticks = sorted(boxes)
            for a,b in zip(ticks,ticks[1:]):
                if b-a>1 and .3<=(b-a)/fps<=4:
                    attempt(a,b,False)
            for a in range(0,len(data["frames"])-fps,fps):
                if a in boxes and all(ids[team].get(j)==ids[team][a] for j in range(a+1,a+fps+1)):
                    totals[mode+" masked"] += fps-1
                    attempt(a,a+fps,True)
        for q in select_bridges(proposals,mode=="field"):
            boxes = seen[q["team"]]
            pts = [(q["start"],boxes[q["start"]])]+[(f,c["box"]) for f,c in q["boxes"]]+[(q["end"],boxes[q["end"]])]
            totals[mode+" added"] += len(pts)-2
            for (i,a),(j,b) in zip(pts,pts[1:]):
                totals[mode+" steps"] += 1
                if math.dist(guard.floor(i,a),guard.floor(j,b))>210*(j-i)/fps+23:
                    totals[mode+" jumps"] += 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("."))
    parser.add_argument("--event",required=True)
    args = parser.parse_args()
    totals = Counter()
    for i,path in enumerate(sorted((args.root/"runs").glob(args.event+"_qm*_map/paths.json"))):
        name = path.parent.name[:-4]
        source = args.root/"runs"/(name+"_ids")/"tracklets.json"
        if not source.is_file():
            continue
        cfg = load_match(args.root/"matches"/name/"match_config.json")
        cfg["calibration"] = str(args.root/cfg["calibration"])
        replay(cfg,json.loads(source.read_text()),json.loads(path.read_text()),totals)
        if i%5==0:
            print(name,totals,flush=True)
    print(totals)
