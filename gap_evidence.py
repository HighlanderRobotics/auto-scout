"""Associate unused detector fragments inside gaps by time-ordered field paths."""
from collections import Counter
from itertools import groupby
from math import dist

from coverage_recovery import samples, feasible
from terrain import L, W, SPEED, plan, interpolate, inches, clear, cost, valid


def path_between(x,y,steps):
    if steps<=0 or steps>25 or dist(x,y)>SPEED*steps/5:
        return None
    return plan(x,y,steps/5)


def connect(options,left,right):
    """Maximize evidence on a physically connected chain between the anchors."""
    nodes=[]
    for k,r in options:
        x = feasible(r['pos'])
        if dist(x,r['pos'])>16:
            continue
        best,parent = -1,None
        if left is None or path_between(left[1],x,k-left[0]):
            best=0
        for i,(j,p,_,score,_) in enumerate(nodes):
            if score>best and path_between(p,x,k-j):
                best,parent=score,i
        if best>=0:
            nodes.append((k,x,r,best+r['score']+.25*bool(r.get('read')),parent))
    terminals = [(score,i) for i,(k,x,r,score,_) in enumerate(nodes)
                 if path_between(x,right[1],right[0]-k)]
    if not terminals:
        return {}
    i=max(terminals)[1]
    result={}
    while i is not None:
        k,x,r,_,i=nodes[i]
        result[k]=(x,r)
    return result


def check_support(seq,gap,team,anchors):
    if not seq:
        return False
    n = len(seq)
    read = sum(r.get('read')==team for p,r in seq.values())
    # Stationary before a sustained sighting, with separate detections from
    # the opening frame and again near the end of the occlusion.
    if (len(anchors)==1 and min(seq)<=2 and max(seq)>=gap[-1]-20
            and n>=6 and max(dist(x,next(iter(anchors.values()))) for x,r in seq.values())<18
            and max(r['score'] for x,r in seq.values())>.65):
        return True
    if n<3 or n<len(gap)*.18 or (read<2 and n<len(gap)*.35):
        return False
    if read>=2:
        return True
    # Reject a chain unrelated to either adjacent track.
    first,last=min(seq),max(seq)
    if not any(dist(x,seq[k][0])<=60 and abs(i-k)<=12
               for i,x in anchors.items() for k in (first,last)):
        return False
    return n>=5 and sum(r['score'] for p,r in seq.values())/n>=.33


def fill(gap,seq,anchors,occupied):
    result={}
    merged={k:p for k,(p,r) in seq.items()}|anchors
    indices=sorted(merged)
    for a,b in zip(indices,indices[1:]):
        path=path_between(merged[a],merged[b],b-a)
        if not path:
            return {}
        for k in range(max(gap[0],a),min(gap[-1],b)+1):
            p=interpolate(path,(k-a)/(b-a))
            if not valid(p) or any(dist(p,x)<22 for x in occupied[k]):
                continue
            result[k]=p
    return result


def corroborated(seq, gap, anchors, camera, lanes, side):
    """A sparse stationary fragment needs an independent lane sighting on both sides."""
    if not lanes or not camera.get('accepted') or len(anchors) != 2:
        return False
    if len(seq) < max(8, .18*len(gap)):
        return False
    from lane_camera import project
    center = seq[min(seq)][0]
    if any(dist(center, p) > 12 for p, _ in seq.values()):
        return False
    if any(dist(center, p) > 60 for p in anchors.values()):
        return False
    x, y = center
    relative = (L-x if side else x, y)
    if not (85 <= relative[0] <= 195 and 0 <= y <= 105):
        return False
    hits = [k for k, row in enumerate(lanes) if row and any(
        h[2] >= .48 and dist(relative, project(camera['offset'], h)) < 39
        for h in row[side])]
    if len(hits) > .35*sum(bool(row) for row in lanes):
        return False
    first, last = min(seq), max(seq)
    return (sum(gap[0] <= k < first for k in hits) >= 2
            and sum(last < k <= gap[-1] for k in hits) >= 2
            and sum(first <= k <= last for k in hits) >= 2)


def recover(data,boxes,lanes=None):
    if data['fps']!=5 or 'gap_evidence' in data['summary']:
        return
    times=[f['t'] for f in data['frames']]
    pts=samples(data)
    pending=[]
    for i,team in enumerate(data['roster']):
        side='blue' if i<3 else 'red'
        p=pts.get(team,{})
        if len(p)<100:
            continue
        for missing,keys in groupby(range(len(times)),lambda k:k not in p):
            gap=list(keys)
            if not missing or len(gap)<6 or len(gap)>200 or gap[-1]+1 not in p:
                continue
            a,b=gap[0]-1,gap[-1]+1
            anchors={k:feasible(inches(p[k])) for k in (a,b) if k in p}
            if any(dist(pos,inches(p[k]))>20 for k,pos in anchors.items()):
                continue
            occupied={k:[inches(v[k]) for v in pts.values() if k in v] for k in gap}
            options=[(k,r) for k in gap for r in boxes[k]
                     if r['side']==side and r['score']>=.22 and r.get('read') in (None,team)
                     and (r['origin']=='vH2' or r['confirmed'] or r.get('read'))
                     and all(dist(r['pos'],q)>=23 for q in occupied[k])]
            seq=connect(options,(a,anchors[a]) if a in anchors else None,(b,anchors[b]))
            if not check_support(seq,gap,team,anchors):
                cameras = data['summary'].get('lane_cameras', [])
                index = int(side == 'red')
                if len(cameras) <= index or not corroborated(
                        seq, gap, anchors, cameras[index], lanes, index):
                    continue
                data['summary'].setdefault('corroborated_fragments', []).append(
                    dict(team=team, first=a+1, last=b-1, boxes=len(seq)))
            positions=fill(gap,seq,anchors,occupied)
            if positions:
                pending.append((team,positions,seq))
    counts=Counter()
    tracks={t['team']:t for t in data['tracks']}
    for team,positions,seq in pending:
        if any(team!=t and any(dist(positions[k],other[k])<22 for k in positions.keys()&other.keys())
               for t,other,_ in pending):
            continue
        for k,(x,y) in positions.items():
            r=dict(t=times[k],x=x*100/L,y=y*100/W,estimated=True,method='fragment_motion')
            if k in seq:
                box=seq[k][1]
                r.update(method='fragment_box',box=box['box'],confidence=box['score'],source_id=box['origin'])
            counts[r['method']]+=1
            tracks[team]['points'].append(r)
        tracks[team]['points'].sort(key=lambda p:p['t'])
    data['summary']['gap_evidence']=dict(counts)


def join_opening(data, votes):
    """Rejoin a parked robot whose name changes just as it starts moving.

    Require a missing early target, no confirmed number for the sparse source,
    two independent later reads for the target and a single physical handoff.
    Keep all source observations for the raw view.
    """
    if data['fps']!=5 or 'opening_handoff' in data['summary']:
        return
    grid=samples(data)
    tracks={t['team']:t for t in data['tracks']}
    changes=[]
    for side in (data['roster'][:3],data['roster'][3:]):
        candidates=[]
        for target in side:
            right=grid.get(target,{})
            if len(right)<300 or list(votes.values()).count(target)<2:
                continue
            b=min(right)
            if not 100<=b<=160 or not all(k in right for k in range(b,b+5)):
                continue
            confirmed=set()
            for k in range(b,b+100):
                key=str(right.get(k,{}).get('source_id')).split(':')[-1]
                if key.isdigit() and votes.get(int(key))==target:
                    confirmed.add(key)
            if not confirmed:
                continue
            for source in side:
                left=grid.get(source,{})
                if source in votes.values() or not 30<=len(left)<100:
                    continue
                if any(k in left for k in range(b,b+50)):
                    continue
                start=min(left)
                if not 0<=start<=b-30 or not all(k in left for k in range(start,b)):
                    continue
                p=inches(left[b-1])
                if dist(p,inches(right[b]))>15:
                    continue
                fragment=str(left[b-1].get('source_id')).split(':')[-1]
                if not fragment.isdigit() or sum(right.get(k,{}).get('source_id')==f'{target}:{fragment}'
                                                for k in range(b,b+20))<2:
                    continue
                if sum(left[k].get('source_id')==f'{source}:{fragment}' for k in range(start,b))<.8*(b-start):
                    continue
                if sum(dist(p,inches(left[k]))>22 for k in range(start,b))>.05*(b-start):
                    continue
                if any(dist(p,inches(right[k]))>22 for k in range(b,b+5)):
                    continue
                candidates.append((source,target,start,b))
        if len(candidates)!=1:
            continue
        source,target,start,b=candidates[0]
        times={data['frames'][k]['t'] for k in range(start,b)}
        old,new=tracks[source],tracks[target]
        for track in (old,new):
            track.setdefault('original_points',track['points'])
        old['points']=[p for p in old['points'] if p['t'] not in times]
        moved=[dict(grid[source][k],estimated=True,original_team=source,
                    method='opening_handoff' if not grid[source][k].get('estimated')
                    else 'fragment_motion') for k in range(start,b)]
        for i in range(1,len(moved)-1):
            if dist(inches(moved[i]),inches(moved[-1]))<=22:
                continue
            a,c=moved[i-1],moved[i+1]
            moved[i]=dict(t=moved[i]['t'],x=(a['x']+c['x'])/2,y=(a['y']+c['y'])/2,
                          estimated=True,method='fragment_motion')
        new['points']=sorted(new['points']+moved,key=lambda p:p['t'])
        changes.append(dict(source=source,target=target,samples=len(moved)))
    data['summary']['opening_handoff']=changes
