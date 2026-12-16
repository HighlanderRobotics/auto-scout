"""Time-weighted 2026 robot occupancy from saved Auto Scout team maps."""
import argparse
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re

from terrain import upgrade

KEY = re.compile(r"(2026[a-z0-9]+)_((?:qm|qf|ef|sf|f)\d+(?:m\d+)?)(?:_retry\d+|[a-z])?_map")
MATCH_END = 163


def samples(points, fps, duration):
    """Each camera tick contributes at most one sample period, even on detours."""
    rows, chosen = [], {}
    for p in sorted(points,key=lambda v:v["t"]):
        t,x,y = p["t"],p["x"],p["y"]
        if not (0<=t<duration and 0<=x<=100 and 0<=y<=100):
            continue
        kind = 2 if p.get("estimated") else int(bool(p.get("bridged")))
        rows.append([t,round(x,3),round(y,3),kind,0])
        tick = round(t*fps)
        if tick/fps<duration:
            rank = (kind,abs(t*fps-tick),len(rows)-1)
            if tick not in chosen or rank<chosen[tick]:
                chosen[tick] = rank
    for tick,(_,_,index) in chosen.items():
        rows[index][4] = min(1/fps,duration-tick/fps)
    return rows


def expand_auto(path, config, data):
    """Older auto-only maps may still have the full set of per-frame predictions."""
    if data["duration"]>21 or not config.is_file():
        return data
    from identity_paths import build, load_match
    predictions = path.parents[1]/(path.parent.name[:-4]+"_ids")/"predictions_bridged"
    calibration = config.parent/"calibration.json"
    if not calibration.is_file() or not predictions.is_dir():
        return data
    cfg = load_match(config)
    final = predictions/f"f_{round(MATCH_END*cfg['fps'])-1:04d}.json"
    if (not final.is_file() or cfg["teams"]!=data["roster"]
            or abs(cfg["t0"]-data["auto_start_s"])>.1):
        return data
    return build(cfg,predictions,calibration,cfg["t0"],MATCH_END,data.get("source",""))


@lru_cache(maxsize=256)
def load_run(path, version):
    event,key = KEY.fullmatch(path.parent.name).groups()
    config = path.parents[2]/"matches"/path.parent.name[:-4]/"match_config.json"
    original = json.loads(path.read_text())
    if original.get("identity_mode")!="team":
        return None
    roster = original["roster"]
    if (len(roster)!=6 or len(set(roster))!=6 or
            any(not isinstance(t,str) or not re.fullmatch(r"\d{1,5}",t) for t in roster)):
        return None
    if config.is_file():
        cfg = json.loads(config.read_text())
        if cfg["blue"]+cfg["red"]!=roster:
            return None
    data = upgrade(expand_auto(path,config,original))
    duration = min(float(data["duration"]),MATCH_END)
    fps = float(data["fps"])
    if not (0<fps<=120 and math.isfinite(fps) and duration>0):
        return None
    tracks = {tr["id"]:samples(tr["points"],fps,duration) for tr in data["tracks"]}
    return json.dumps(dict(event=event,match=key.upper(),name=path.parent.name,roster=roster,
                           duration=duration, fps=fps, expanded=data is not original,
                           paths={t:tracks.get(t,[]) for t in roster}),separators=(",",":"))


def snapshot(runs, event=None, previous=None):
    """Cache normalized runs individually. Prefer the latest readable retry."""
    attempts = {}
    for path in runs.glob("*_map/paths.json"):
        m = KEY.fullmatch(path.parent.name)
        if not m or event and m[1]!=event:
            continue
        try:
            stat = path.stat()
        except OSError:
            continue
        attempts.setdefault(m.groups(),[]).append((stat.st_mtime_ns,stat.st_size,path))
    def order(pair):
        ev,key = pair
        return ev,0 if key.startswith("qm") else 1,re.match("[a-z]+",key)[0],list(map(int,re.findall(r"\d+",key)))
    result = []
    digest = hashlib.sha256()
    skipped = 0
    for k in sorted(attempts,key=order):
        for stamp,size,path in sorted(attempts[k],reverse=True):
            try:
                row = load_run(path,(stamp,size))
            except (OSError,KeyError,ValueError,TypeError,IndexError,SystemExit):
                continue
            if row:
                result.append(row)
                digest.update(f"{path.name}/{path.parent.name}/{stamp}/{size}".encode())
                break
        else:
            skipped += 1
    digest.update(str(skipped).encode())
    revision = digest.hexdigest()
    if revision==previous:
        return None
    return '{"revision":"'+revision+'","skipped":'+str(skipped)+',"runs":['+','.join(result)+']}'


def page(payload="null"):
    return Path(__file__).with_suffix(".html").read_text().replace("__OCCUPANCY__",payload.replace("<","\\u003c"))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs",type=Path,default=Path("runs"))
    parser.add_argument("--event")
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(page(snapshot(args.runs,args.event)))
