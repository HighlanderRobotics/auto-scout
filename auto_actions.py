"""Describe autonomous motion without assigning alliance points to individuals."""
from math import dist
from terrain import HUB_FACE, HUB, DEPOT_Y, TOWER_Y, clear

MID = HUB_FACE + HUB/2


def rises(timeline, side):
    """Ignore missing, isolated and decreasing scoreboard readings."""
    if not isinstance(timeline,dict) or not isinstance(timeline.get("auto_start"), (int, float)):
        return []
    readings = [(s["t"]-timeline["auto_start"], s.get(side+"_score"))
                for s in timeline.get("seconds", []) if isinstance(s,dict)
                and isinstance(s.get("t"),(int,float))]
    return [t for (p,a),(t,b),(q,c) in zip(readings, readings[1:], readings[2:])
            if 0 <= p < t < q < 20 and max(t-p,q-t)<=1.5
            and all(isinstance(v,(int,float)) for v in (a,b,c))
            and 0 <= a < b <= c and b-a <= 20]


def describe(grid, inferred, side, timeline, lane, hz):
    near = "Right" if side=="blue" else "Left"
    actions = []
    def add(i, name, evidence):
        camera = name
        if name.startswith(("Left ", "Right ")):
            camera = ("Near" if name.startswith(near) else "Far")+" "+name.split()[1]
        actions.append(dict(t=i/hz, label=camera, standard=name, evidence=evidence))

    scores = rises(timeline,side)
    anchor = crossing = None
    dipped = depot = shooting = False
    last_shot = -100
    for i,p in enumerate(grid):
        if not p or not i or not grid[i-1] or dist(grid[i-1],p)>50:
            anchor = crossing = None
            if not p:
                continue
        x,y = p
        zone = -1 if x<MID-12 else 1 if x>MID+12 else 0
        if anchor is not None and i:
            a = grid[i-1]
            if (a[0] <= MID < x or x <= MID < a[0]) and clear(a,p):
                name = lane(a[1]+(MID-a[0])*(y-a[1])/(x-a[0]))
                crossing = (i,name)
        if zone and i not in inferred:
            if anchor and zone!=anchor[0] and crossing and i-anchor[1]<=5*hz:
                j,name = crossing
                guessed = any(k in inferred for k in range(anchor[1],i+1))
                add(j,name,"estimated crossing" if guessed else "observed crossing")
            anchor,crossing = (zone,i),None
        if i in inferred:
            continue
        if x<HUB_FACE:
            dipped = False
        if x>65 or abs(y-DEPOT_Y)>50:
            depot = False
        block = grid[i-2:i+1]
        if len(block)==3 and all(block) and sum(k not in inferred for k in range(i-2,i+1))>=2:
            if not dipped and all(q[0]>HUB_FACE+HUB+6 for q in block):
                add(i-2,"Dip","neutral zone visit")
                dipped = True
            if not depot and all(q[0]<=52 and abs(q[1]-DEPOT_Y)<=36 for q in block):
                add(i-2,"Depot","depot visit")
                depot = True
        stop = grid[i-4:i+1]
        settled = (len(stop)==5 and all(stop) and not any(k in inferred for k in range(i-4,i+1))
                   and all(q[0]<HUB_FACE and not (q[0]<65 and
                           (abs(q[1]-DEPOT_Y)<45 or abs(q[1]-TOWER_Y)<50)) for q in stop)
                   and max(dist(a,b) for a in stop for b in stop)<24)
        arrived = any(grid[k] and k not in inferred and dist(grid[k],p)>40
                      for k in range(max(0,i-18,last_shot+1),i-4))
        if not settled:
            shooting = False
        elif arrived and not shooting and i-last_shot>2*hz and any(0<=t-i/hz<=2 for t in scores):
            add(i,"Shoot?","settled in home zone before alliance score rose")
            shooting,last_shot = True,i
    return sorted(actions,key=lambda a:a["t"])
