"""Tentative source associations and conservative accounting against visible fuel counters."""
import json
import math
from pathlib import Path
from urllib.parse import urlparse,parse_qs

import numpy as np


def sources(match, meta):
    """Only use a retry with the identical broadcast, roster, and auto offset."""
    yield match
    base = match.name.split("_retry")[0]
    if not meta.get("source") or not meta.get("blue") or not meta.get("red"):
        return
    for path in sorted(match.parent.glob(base+"*/match.json")):
        if path.parent==match or path.parent.name.split("_retry")[0]!=base:
            continue
        other = json.loads(path.read_text())
        if all(other.get(k)==meta.get(k) for k in ("source","auto_start","blue","red")):
            yield path.parent


def robot_boxes(folders, meta, fps):
    boxes = {}
    for folder in folders:
        runs = folder.parent.parent/"runs"
        ids = runs/(folder.name+"_ids")
        pred = ids/"predictions_bridged"
        if not pred.is_dir():
            pred = ids/"predictions"
        scale = json.loads((folder/"calibration.json").read_text())["image_size"]
        def normalized(box):
            return [v*(1920 if i%2==0 else 1080)/scale[i%2] for i,v in enumerate(box)]
        for path in sorted(pred.glob("f_*.json")):
            frame = json.loads(path.read_text())
            tick = round((frame["time_s"]-meta["auto_start"])*fps)
            boxes[tick] = [(r["team"],normalized(r["box"])) for r in frame["robots"]
                           if r.get("visible",True) and not r.get("bridged")]
        if boxes:
            return boxes, folder.name
        path = runs/(folder.name+"_map")/"paths.json"
        if path.is_file():
            for frame in json.loads(path.read_text()).get("frames",[]):
                tick = round((frame["video_s"]-meta["auto_start"])*fps)
                boxes[tick] = [(r["id"].split(":")[0],normalized(r["box"]))
                               for r in frame["robots"] if not r["id"].endswith(":None")]
            if boxes:
                return boxes, folder.name
    return {},None


def launch(flight,boxes,roster,shifts):
    """Require a measured rise and a unique robot near the back-projected launch."""
    start = flight["start"]
    t,x,y = np.asarray([(i-start,u-shifts[i][0],v-shifts[i][1]) for i,u,v in flight["points"]]).T
    if min(y)>y[0]-28 or len(t)<7 or flight["fit_error_px"]>5:
        return None
    vx,x0 = np.polyfit(t,x,1)
    a,vy,y0 = np.polyfit(t,y,2)
    if vy>=-5 or abs(vx)>32:
        return None
    # Constrain curvature when extrapolating beyond a short visible arc.
    a = min(.9,max(.25,a))
    options = {}
    for frame in range(max(0,start-12),start+4):
        for team,box in boxes.get(frame,[]):
            l,top,r,bottom = box
            w,h = r-l,bottom-top
            if not (30<w<240 and 25<h<220):
                continue
            for delta in range(-3,4):
                at = frame+delta
                if at<0 or not start-11<=at<=start+1:
                    continue
                dt = at-start
                u = x0+vx*dt+shifts[frame][0]
                v = y0+vy*dt+a*dt*dt+shifts[frame][1]
                cost = math.hypot((u-(l+r)/2)/(.67*w),(v-(top+.18*h))/(.48*h))
                cost += .027*abs(dt)+.04*abs(delta)
                if team not in options or cost<options[team][0]:
                    options[team] = (cost,at,frame,box)
    ranked = sorted((v[0],team,v) for team,v in options.items())
    if not ranked or ranked[0][0]>.95 or (len(ranked)>1 and ranked[1][0]-ranked[0][0]<.32):
        return None
    cost,team,(_,at,frame,box) = ranked[0]
    if team not in roster or (flight["side"] and roster[team]!=flight["side"]):
        return None
    return dict(team=team,frame=at,robot_frame=frame,box=box,cost=round(cost,3))


def reconcile(flights, observations, fps, duration, lag=2):
    """Split a bounded counter increment across approaches, never force leftovers."""
    result = {}
    for side in ("blue","red"):
        readings = [(r.get("time"),r.get(side)) for r in observations]
        previous = None
        high = 0
        intervals = []
        totals = {}
        eligible = [f for f in flights if f["side"]==side]
        for t,n in readings:
            if not isinstance(t,(float,int)) or not 0<=t<=duration or type(n)!=int or n<0:
                continue
            if previous is None:
                previous = (t,n)
                high = n
                continue
            t0,n0 = previous
            if t<=t0:
                continue
            previous = (t,n)
            delta = n-n0
            valid = t-t0<=4 and n0>=high and 0<=delta<=20*(t-t0)
            high = max(high,n)
            if not valid:
                continue
            group = [f for f in eligible if t0<f["approach"]/fps+lag<=t]
            weight = min(1.,delta/len(group)) if group else 0.
            assigned = 0.
            for f in group:
                f["ocr_weight"] = weight
                if f.get("launch"):
                    team = f["launch"]["team"]
                    totals[team] = totals.get(team,0.)+weight
                    assigned += weight
            intervals.append(dict(start=t0,end=t,delta=delta,approaches=len(group),assigned=assigned))
        delta = sum(r["delta"] for r in intervals)
        result[side] = dict(covered_fuel=delta,unresolved=max(0.,delta-sum(totals.values())),
                            teams=totals,intervals=intervals)
    return result


def enrich(data,match,ocr_path=None):
    meta = json.loads((match/"match.json").read_text())
    roster = {str(team):side for side in ("blue","red") for team in meta.get(side,[])}
    folders = list(sources(match,meta))
    boxes,source = robot_boxes(folders,meta,data["fps"])
    data.update(robot_source=source,roster=roster,ocr_source=None)
    for f in data["flights"]:
        f["launch"] = launch(f,boxes,roster,data["shifts"]) if boxes else None
    url = urlparse(meta.get("source",""))
    key = url.path.strip("/") if url.hostname=="youtu.be" else parse_qs(url.query).get("v",[None])[0]
    if key:
        for path in ([Path(ocr_path)] if ocr_path else [d/"lovat.json" for d in folders]):
            if not path.is_file():
                continue
            counters = json.loads(path.read_text())
            if counters.get("videoKey")==key:
                data["ocr_source"] = key
                data["fuel"] = reconcile(data["flights"],counters["observations"],data["fps"],
                                         data["frames"]/data["fps"])
                break
