"""Conservative field-path repair across short contradictory track fragments."""
from math import dist
from collections import Counter

from coverage_recovery import samples, feasible
from terrain import L, W, SPEED, cost, plan, inches, interpolate, clear, valid


def weight(p):
    if p.get('bridged') or str(p.get('source_id')).endswith(':None'):
        return .25
    if not p.get('estimated'):
        return 1.
    if p.get('method') in ('ocr_reassignment','lane_camera','appearance_reassignment'):
        return .9
    if p.get('method')=='detector_track':
        return .3+.45*p.get('confidence',0)
    return .2


def chain(pts, penalty=.3):
    """Best supported temporal subsequence. A long break resets the motion model."""
    ids = sorted(pts)
    scores,parents = {},{}
    pos = {k:feasible(inches(p)) for k,p in pts.items()}
    for i,k in enumerate(ids):
        best,prev = 0.,None
        for j in range(i-1,-1,-1):
            a = ids[j]
            gap = k-a
            v = scores[a]
            if gap>25:
                if v>best:
                    best,prev=v,a
                break
            if v<=best:
                continue
            delta = dist(pos[k],pos[a])
            if gap==1:
                if delta>45:
                    continue
            else:
                if delta>SPEED*gap/5 or v-penalty*(delta*5/SPEED)**2/gap<=best:
                    continue
                path = plan(pos[a],pos[k],gap/5)
                if not path:
                    continue
                length = sum(cost(x,y) for x,y in zip(path,path[1:]))
                v -= penalty*(length*5/SPEED)**2/gap
            if v>best:
                best,prev = v,a
            if j==i-1 and gap==1:
                break
        parents[k]=prev
        scores[k]=best+weight(pts[k])
    k = max(scores,key=scores.get)
    keep = []
    while k is not None:
        keep.append(k)
        k = parents[k]
    return keep[::-1]


def proposal(pts,a,b,occupied):
    removed = [k for k in range(a+1,b) if k in pts]
    if len(removed)==b-a-1 or len(removed)>8:
        return
    if any(pts[k].get('method') in ('lane_camera','ocr_reassignment') for k in removed):
        return
    if any(weight(pts[k])>=.9 for k in removed):
        return
    left,right = inches(pts[a]),inches(pts[b])
    x,y = feasible(left),feasible(right)
    if max(dist(left,x),dist(right,y))>22:
        return
    path = plan(x,y,(b-a)/5)
    if not path:
        return
    speed = sum(cost(u,v) for u,v in zip(path,path[1:]))*5/(b-a)
    if speed>125:
        return
    result = {}
    for k in range(a+1,b):
        p = interpolate(path,(k-a)/(b-a))
        if not valid(p) or any(dist(p,q)<22 for q in occupied[k]):
            return
        result[k] = p
    joins = [left,*result.values(),right]
    if any(not clear(u,v) or dist(u,v)>SPEED/5+.001 for u,v in zip(joins,joins[1:])):
        return
    return result


def repair(data):
    if data['fps']!=5 or 'continuity' in data['summary']:
        return
    times = [f['t'] for f in data['frames']]
    pts = samples(data)
    result = Counter()
    for track in data['tracks']:
        team = track['team']
        points = pts[team]
        if len(points)<100:
            continue
        ids = chain(points)
        changes = {}
        for a,b in zip(ids,ids[1:]):
            if not 1<b-a<=25:
                continue
            occupied = {k:[inches(p[k]) for t,p in pts.items() if team!=t and k in p]
                        for k in range(a+1,b)}
            proposed = proposal(points,a,b,occupied)
            if not proposed:
                continue
            for k,(x,y) in proposed.items():
                changes[k] = dict(t=times[k],x=100*x/L,y=100*y/W,estimated=True,
                                  method='continuity',bounds=[times[a],times[b]])
                if k in points:
                    result['replaced']+=1
                    result['primary']+=weight(points[k])>=.9
                else:
                    result['added']+=1
        if changes:
            track.setdefault('original_points',track['points'])
            track['disputed_points'] = [points[k] for k in changes if k in points]
            points.update(changes)
            by_time={p['t']:p for p in track['points']}
            by_time.update({p['t']:p for p in changes.values()})
            track['points'] = sorted(by_time.values(),key=lambda p:p['t'])
    data['summary']['continuity'] = dict(result)


def start_path(target,following,steps):
    """Working in alliance-relative inches, using the first visible lane."""
    from field_calibration import HUB_FACE
    if not 1<=steps<=5 or dist(target,following)>70:
        return []
    start=feasible((HUB_FACE-15,target[1]))
    path=plan(start,feasible(target),steps/5)
    if not path:
        return []
    return [interpolate(path,k/steps) for k in range(steps)]


def starts(data):
    if data['fps']!=5 or 'opening_positions' in data['summary']:
        return
    pts=samples(data)
    proposals={}
    for i,team in enumerate(data['roster']):
        p=pts.get(team,{})
        if len(p)<100:
            continue
        k=min(p)
        if not 1<=k<=5 or not all(j in p for j in range(k,k+3)):
            continue
        def orient(x,y):
            return (L-x if i>=3 else x,y)
        path=start_path(orient(*inches(p[k])),orient(*inches(p[k+2])),k)
        positions=[orient(*q) for q in path]
        if not positions or any(j in other and dist(q,inches(other[j]))<24
                                for j,q in enumerate(positions) for other in pts.values()):
            continue
        proposals[team]=positions
    counts={}
    for track in data['tracks']:
        team=track['team']
        if team not in proposals:
            continue
        path=proposals[team]
        if any(other!=team and any(dist(x,y)<24 for x,y in zip(path,route))
               for other,route in proposals.items()):
            continue
        points=[dict(t=data['frames'][k]['t'],x=100*x/L,y=100*y/W,estimated=True,
                     method='starting_line') for k,(x,y) in enumerate(path)]
        track['points']=points+track['points']
        counts[team]=len(points)
    data['summary']['opening_positions']=counts
