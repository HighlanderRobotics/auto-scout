"""Bounded post-match path reconstruction. Geometry and speeds are in inches."""
import heapq
import math
from functools import lru_cache

from field_calibration import L, W, HUB_FACE, HUB, BUMP_FAR_Y, BUMP_NEAR_Y

MAX_GAP = 5.
SPEED = 180.
RADIUS = 15.
DEPOT_Y = 82.
TOWER_Y = 171.


def mirror(rect):
    x,y,u,v = rect
    return L-u,W-v,L-x,W-y


def expand(rect, pad):
    x,y,u,v = rect
    return x-pad,y-pad,u+pad,v+pad


HUB_RECT = (HUB_FACE, (W-HUB)/2, HUB_FACE+HUB, (W+HUB)/2)
TOWER = (0, TOWER_Y-24.6, 45, TOWER_Y+24.6)
BUMP = (HUB_FACE, BUMP_FAR_Y, HUB_FACE+HUB, BUMP_NEAR_Y)
BLOCKED = tuple(expand(r,RADIUS) for r in (HUB_RECT,mirror(HUB_RECT),TOWER,mirror(TOWER)))
BUMPS = (BUMP,mirror(BUMP))


def span(a,b,rect):
    """Parameter interval where the chord is inside an open rectangle."""
    lo,hi = 0.,1.
    for x,y,left,right in zip(a,b,rect[:2],rect[2:]):
        if abs(y-x)<1e-8:
            if not left<x<right:
                return None
        else:
            u,v = (left-x)/(y-x),(right-x)/(y-x)
            lo,hi = max(lo,min(u,v)),min(hi,max(u,v))
        if hi-lo<1e-8:
            return None
    return lo,hi


def clear(a,b):
    return not any(span(a,b,rect) for rect in BLOCKED)


def valid(p):
    return RADIUS<=p[0]<=L-RADIUS and RADIUS<=p[1]<=W-RADIUS and clear(p,p)


def legs(a,b):
    """Use a lower travel speed on ramps. Trenches stay open to robot traffic."""
    cuts = {0.,1.}
    for r in BUMPS:
        section = span(a,b,r)
        if section:
            cuts.update(section)
    def at(t):
        return tuple(x+(y-x)*t for x,y in zip(a,b))
    ts = sorted(cuts)
    for lo,hi in zip(ts,ts[1:]):
        mid = at((lo+hi)/2)
        bump = any(span(mid,mid,r) for r in BUMPS)
        yield at(lo),at(hi),math.dist(a,b)*(hi-lo)*(1.35 if bump else 1.)


def cost(a,b):
    return sum(c for _,_,c in legs(a,b))


def turn(a,b,c):
    ab,bc = math.dist(a,b), math.dist(b,c)
    if min(ab,bc)<3:
        return 0.
    cosine = sum((y-x)*(z-y) for x,y,z in zip(a,b,c))/(ab*bc)
    return 12 * (1-max(-1,min(1,cosine)))


@lru_cache(maxsize=1)
def graph():
    nodes=[]
    for x,y,u,v in BLOCKED:
        for p in ((x-2,y-2),(x-2,v+2),(u+2,y-2),(u+2,v+2)):
            if valid(p):
                nodes.append(p)
    return {a:[(b,cost(a,b)) for b in nodes if a!=b and clear(a,b)] for a in nodes}


def plan(a,b,dt,prior=None,following=None):
    if not 0<dt<=MAX_GAP or not valid(a) or not valid(b) or math.dist(a,b)>dt*SPEED:
        return []
    if clear(a,b):
        return [a,b] if cost(a,b)<=dt*SPEED else []
    # Shortest feasible visibility-graph detour with approach/departure preferences.
    nodes=graph()
    todo=[]
    for p in nodes:
        if clear(a,p):
            d=cost(a,p)
            heapq.heappush(todo,(d+(turn(prior,a,p) if prior else 0),d,[a,p]))
    best={}
    while todo:
        score,length,path=heapq.heappop(todo)
        p=path[-1]
        if p==b:
            return path
        if length>dt*SPEED or best.get(p, math.inf)<=length:
            continue
        best[p]=length
        if clear(p,b):
            d=cost(p,b)
            if length+d<=dt*SPEED:
                heapq.heappush(todo,(score+d+(turn(p,b,following) if following else 0),length+d,path+[b]))
        for q,d in nodes[p]:
            if q not in path:
                heapq.heappush(todo,(score+d,length+d,path+[q]))
    return []


def interpolate(path,fraction):
    segments=[leg for a,b in zip(path,path[1:]) for leg in legs(a,b)]
    left=fraction*sum(c for _,_,c in segments)
    for a,b,c in segments:
        if left<=c and c>0:
            return tuple(x+(y-x)*left/c for x,y in zip(a,b))
        left-=c
    return path[-1]


def inches(p):
    return p["x"]*L/100,p["y"]*W/100


def reconstruct(points,fps):
    """Use only observed endpoints. Include turn vertices so display chords never cut corners."""
    raw=[p for p in points if not p.get("estimated")]
    out=[]
    for i,b in enumerate(raw):
        if i:
            a=raw[i-1]
            dt=b["t"]-a["t"]
            if 1.5/fps < dt <= MAX_GAP:
                prev=inches(raw[i-2]) if i>=2 and a["t"]-raw[i-2]["t"]<=.6 else None
                after=inches(raw[i+1]) if i+1<len(raw) and raw[i+1]["t"]-b["t"]<=.6 else None
                path=plan(inches(a),inches(b),dt,prev,after)
                if path:
                    steps=round(dt*fps)
                    fractions={k/steps for k in range(1,steps)}
                    lengths=[cost(x,y) for x,y in zip(path,path[1:])]
                    if len(path)>2:
                        fractions.update(sum(lengths[:k])/sum(lengths) for k in range(1,len(lengths)))
                    for f in sorted(fractions):
                        t=round(a["t"]+dt*f,6)
                        if t<=out[-1]["t"] or t>=b["t"]:
                            continue
                        x,y=interpolate(path,f)
                        out.append(dict(t=t,x=x*100/L,y=y*100/W,estimated=True,
                                        method="detour" if len(path)>2 else "direct",
                                        gap_s=round(dt,3),source_ids=[a.get("source_id"),b.get("source_id")]))
        out.append(dict(b))
    return out


def reliable_anchors(points):
    """Clean legacy detector recoveries between two original tracker sightings.

    Keep the largest feasible subset in time order. Detector confidence breaks
    ties. Missing tracker endpoints cannot establish an identity on their own.
    """
    measured = [p for p in points if not p.get("estimated")]
    out = []
    pending = []
    for p in measured:
        if p.get("bridged") or str(p.get("source_id", "")).endswith(":None"):
            pending.append(dict(p, bridged=True))
            continue
        if out and pending:
            nodes = [out[-1], *pending, p]
            paths = [(0, 0., [])]
            for j,b in enumerate(nodes[1:], 1):
                best = None
                for i in range(j):
                    if paths[i] is None:
                        continue
                    a = nodes[i]
                    dt = b["t"] - a["t"]
                    if dt <= 0 or math.dist(inches(a),inches(b)) > 210*dt+23:
                        continue
                    count, score, ids = paths[i]
                    candidate = (count+1,score+b.get("confidence",0.),ids+[j])
                    if best is None or candidate[:2] > best[:2]:
                        best = candidate
                paths.append(best)
            if paths[-1]:
                out.extend(nodes[k] for k in paths[-1][2][:-1])
        pending.clear()
        out.append(p)
    return out, len(measured)-len(out)


def upgrade(data):
    if data.get("identity_mode")!="team" or data.get("terrain_version")==3:
        return data
    rejected = 0
    from path_completion import complete
    cleaned = []
    for track in data["tracks"]:
        anchors, removed = reliable_anchors(track["points"])
        rejected += removed
        cleaned.append(anchors)
    paths = complete(cleaned, data.get("frames"), data["fps"])
    for track, points in zip(data["tracks"], paths):
        track["points"] = points
    data["summary"]["anonymous_estimates"] = sum(p.get("method")=="anonymous" for pts in paths for p in pts)
    data["terrain_version"]=3
    data["summary"]["rejected_recoveries"] = rejected
    data["summary"]["recovered_boxes"] = sum(bool(p.get("bridged")) for t in data["tracks"] for p in t["points"])
    data["max_gap_s"]=1.5/data["fps"]
    data["identity_note"]="Names from consistent_ids.py. Hollow points and dashed lines show estimated motion between sightings. Anonymous box estimates can bridge longer gaps."
    data["summary"]["estimated_path_points"]=sum(bool(p.get("estimated")) for t in data["tracks"] for p in t["points"])
    return data
