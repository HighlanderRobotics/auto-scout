"""Field-space recovery of trackless detector boxes. No edits to tracker identities."""
from collections import defaultdict, Counter
from math import dist
from bisect import bisect_left

import cv2
import numpy as np

from compare_runs import iou
from field_guard import FieldGuard
from terrain import BLOCKED, L, W, RADIUS, SPEED, valid, inches, plan, interpolate, clear


def feasible(p):
    """Closest feasible robot center, for geometry calculations only."""
    x = min(L-RADIUS,max(RADIUS,p[0]))
    y = min(W-RADIUS,max(RADIUS,p[1]))
    for a,b,c,d in BLOCKED:
        if a<x<c and b<y<d:
            choices = [(a-.01,y),(c+.01,y),(x,b-.01),(x,d+.01)]
            x,y = min((z for z in choices if valid(z)),key=lambda z:dist(z,p))
    return x,y


def guard_for(data):
    cal = data['calibration']
    mat, _ = cv2.findHomography(np.array(cal['image_points'],float),
                               np.array(cal['field_points'],float),cv2.RANSAC,3.)
    if mat is None:
        raise ValueError('Invalid calibration')
    return FieldGuard(cal,mat,data['fps'])


def track_votes(tracks,evidence,roster):
    """Require repeated same-track reads to veto a proposed identity."""
    votes = defaultdict(Counter)
    for row in evidence:
        if row.get('kind')!='ocr' or row['confidence']<.9 or row['text'] not in roster:
            continue
        r = tracks[row['fi']]['robots'][row['ri']]
        votes[r['track']][row['text']]+=1
    result = {}
    for key,c in votes.items():
        team,n = c.most_common(1)[0]
        if n>=2 and n>=.75*sum(c.values()):
            result[key]=team
    return result


def direct(rows,k):
    # Always require an actual detector box at k. The nearby samples confirm
    # weak boxes, but they never supply coordinates for an absent detection.
    selected=[]
    for r in rows[k]:
        if r['score']<.3 and not r['confirmed'] and not r.get('temporal_support'):
            if r['score']<.16 or not r['side']:
                continue
            if not all(0<=i<len(rows) and any(not b.get('supplement') and b['side']==r['side'] and
                       dist(b['pos'],r['pos'])<37 and b['score']>=.2 for b in rows[i])
                       for i in (k-1,k+1)):
                continue
        if any(dist(r['pos'],z['pos'])<22 for z in selected):
            continue
        if r['side'] and sum(z['side']==r['side'] for z in selected)>=3:
            continue
        selected.append(r)
        if len(selected)==6:
            break
    return selected


def suppress_clutter(rows, fps):
    """Reject recurring weak, unsupported boxes stuck to a camera location.

    Evaluate against an immutable window so removals cannot cascade. A strong
    detection, a second detector or a repeated number protects a stopped robot.
    """
    def supported(r):
        return r['origin']=='vH2' or r['confirmed'] or r['read'] or r['score']>=.8
    span = round(4*fps)
    for k, frame in enumerate(rows):
        kept = []
        for r in frame:
            if not supported(r):
                nearby = [z for window in rows[max(0,k-span):k+span+1] for z in window
                          if dist(z['pos'],r['pos'])<12]
                if (len(nearby)>=round(1.6*fps) and not any(map(supported,nearby))
                        and sum(iou(z['box'],r['box'])>.62 for z in nearby)>=round(1.2*fps)):
                    continue
            kept.append(r)
        yield kept


def observations(data, tracks, second=None, evidence=(), *, additional=None):
    rows=list(project_boxes(data,tracks,second,evidence,additional=additional))
    yield from suppress_clutter(rows,data['fps'])


def project_boxes(data, tracks, second=None, evidence=(), *, additional=None):
    """Project and deduplicate primary and auxiliary boxes, excluding bumper detections."""
    votes = track_votes(tracks,evidence,data["roster"])
    guard = guard_for(data)
    x0,y0 = data['calibration']['crop'][:2]
    for k,frame in enumerate(data['frames']):
        source = tracks[k]
        if source['index']!=k or abs(source['t']-frame['video_s'])>.01:
            raise ValueError('Raw detections and map are not synchronized')
        proposals = []
        for r in source['detections']:
            side = r['alliance'] if r['share']>=.78 else None
            proposals.append((r['box'],r['confidence'],side,'local'))
        if second:
            for x,y,u,v,s,cls in second.get(k,[]):
                if cls in (0,1):
                    proposals.append(([x+x0,y+y0,u+x0,v+y0],s,('red','blue')[int(cls)],'vH2'))
        if additional:
            for (x,y,u,v),score,side,origin in additional.get(k,()):
                proposals.append(([x+x0,y+y0,u+x0,v+y0],score,side,origin))
        kept = []
        for box,score,side,origin in sorted(proposals,key=lambda p:-p[1]):
            if score<.1 or guard.reason(k,box):
                continue
            a,b,c,d = box
            if min(c-a,d-b)<20 or c-a>205 or d-b>185:
                continue
            x,y = guard.floor(k,box)
            pos = (x,y-15)
            clipped = feasible(pos)
            if dist(pos,clipped)>24:
                continue
            other = next((z for z in kept if iou(z['box'],box)>.43 or dist(z['pos'],pos)<16),None)
            if other:
                if origin!=other['origin'] and iou(other['box'],box)>.55:
                    other['confirmed'] = True
                    if not other['side']:
                        other['side'] = side
                continue
            kept.append(dict(box=box,pos=pos,score=score,side=side,origin=origin,confirmed=False))
        for r in kept:
            matches = [votes[v['track']] for v in source['robots'] if v['track'] in votes
                       and iou(r['box'],v['box'])>.6]
            r['read'] = matches[0] if len(set(matches))==1 else None
        yield kept


def samples(data):
    grid = {f['t']:k for k,f in enumerate(data['frames'])}
    return {t['team']:{grid[p['t']]:p for p in t['points'] if p['t'] in grid}
            for t in data['tracks']}


def extend(data, boxes, allow_elimination=True):
    """Grow tracks simultaneously in both directions, abstaining on ties."""
    fps = data['fps']
    n = len(boxes)
    sides = {team:'blue' if j<3 else 'red' for j,team in enumerate(data['roster'])}
    base = samples(data)
    known = {team:{} for team in base}
    used = defaultdict(list)
    for team,points in base.items():
        for k,p in points.items():
            if not p.get('estimated') or p.get('method') in ('appearance','anonymous','high_res','appearance_reassignment','ocr_reassignment'):
                known[team][k] = inches(p)
                used[k].append(inches(p))

    # Support from adjacent real detector samples reduces single-frame false positives.
    remaining = {}
    for k,rows in enumerate(boxes):
        available = []
        for r in rows:
            if any(dist(r['pos'],z)<24 for z in used[k]):
                continue
            support = sum(any((not r['side'] or not q['side'] or r['side']==q['side'])
                              and dist(r['pos'],q['pos'])<=SPEED/fps+8 for q in boxes[j])
                          for j in (k-1,k+1) if 0<=j<n)
            if support or r['confirmed']:
                available.append((r,support))
        if available:
            remaining[k]=available
    initial = {team:dict(v) for team,v in known.items()}
    # A short, stationary fragment and a missing team number are insufficient
    # evidence for naming the only remaining robot, particularly on no-shows.
    sightings = Counter(r.get('read') for rows in boxes for r in rows)
    established = {t for t,v in initial.items() if len(v)>=fps*20 or sightings[t]>=fps}
    blocked = defaultdict(set)
    additions = defaultdict(dict)
    for step in range(round(6*fps)):
        proposals = []
        ordered = {team:sorted(m) for team,m in known.items()}
        for k,options in remaining.items():
            missing = [team for team in known if k not in known[team]]
            if not missing:
                continue
            costs = []
            for team in missing:
                anchors = known[team]
                indices = ordered[team]
                j = bisect_left(indices,k)
                ends = [i for i in indices[max(0,j-1):j+1] if abs(k-i)<=fps]
                only = sum(k in initial[t] and sides[t]==sides[team] for t in initial)==2
                for idx,(r,support) in enumerate(options):
                    pos = r['pos']
                    if r.get('read') and r['read']!=team:
                        if only:
                            blocked[team].add(k)
                        continue
                    if team not in established and r.get('read')!=team:
                        continue
                    if (r['side'] and r['side']!=sides[team]) or any(dist(pos,z)<22 for z in used[k]):
                        continue
                    quality = r['score'] + .1*r['confirmed']
                    if not ends:
                        if not (allow_elimination and only and step==0 and support==2
                                and r['side'] and quality>=.55):
                            continue
                        # Never infer a missing team on color alone when its partners
                        # are not already identified by the original pass.
                        penalty = 1.15
                    else:
                        residuals = []
                        for i in ends:
                            dt = abs(i-k)/fps
                            if dist(anchors[i],pos)>SPEED*dt+12:
                                break
                            prev = i+(1 if i>k else -1)
                            pred = anchors[i]
                            if prev in anchors:
                                delta = min(1.5,abs(k-i))*.65
                                pred = tuple(x+delta*(x-y) for x,y in zip(pred,anchors[prev]))
                            residuals.append(dist(pred,pos)/(18+70*dt)+.18*dt)
                        if len(residuals)!=len(ends):
                            continue
                        penalty = min(residuals)*.65+max(residuals)*.35
                        if not r['side'] and (quality<.3 or penalty>.7):
                            continue
                        if penalty>1.15 or (quality<.21 and (penalty>.6 or support<2)):
                            continue
                        if quality<.4 and len(ends)==1 and (support<2 or not r['side']):
                            continue
                    value = penalty-.35*quality-.06*support-.08*bool(r['side'])
                    costs.append((value,team,idx,not ends))
            for value,team,idx,isolated in sorted(costs):
                if any(v<value+.18 and (team==t or idx==i) and (team,idx)!=(t,i)
                       for v,t,i,_ in costs):
                    continue
                proposals.append((k,team,idx,isolated))
        if not proposals:
            break
        moved = False
        for k,team,idx,isolated in proposals:
            r,_ = remaining[k][idx]
            pos = r['pos']
            if k in known[team] or any(dist(pos,z)<22 for z in used[k]):
                continue
            if isolated:
                neighbors = [other for other in (k-1,k+1) if 0<=other<n and
                    any(q['side']==sides[team] and q['score']>=.4 and dist(q['pos'],pos)<40
                        for q in boxes[other])]
                if len(neighbors)<2:
                    continue
            known[team][k] = pos
            used[k].append(pos)
            additions[team][k] = (r,isolated)
            moved = True
        if not moved:
            break
        remaining = {k:v for k,v in remaining.items() if len(used[k])<6}
    for team in list(additions):
        if len(blocked[team])>=fps and len(initial[team])<fps*10:
            additions[team].clear()
    return additions


def stationary(anchors,a,b):
    """Require quiet shoulders on both sides of a bounded occlusion."""
    ends = []
    for index, step in ((a,-1),(b,1)):
        window = [anchors.get(index+j*step) for j in range(3)]
        if not all(p and not p.get('estimated') and not p.get('bridged')
                   and not str(p.get('source_id')).endswith(':None') for p in window):
            return False
        end = inches(window[0])
        if any(dist(end,inches(p))>5 for p in window):
            return False
        ends.append(end)
    return dist(*ends)<=15


def recover(data,boxes,allow_elimination=True):
    """Overlay actual box support and short terrain-constrained paths."""
    fps = data['fps']
    times = [f['t'] for f in data['frames']]
    base = samples(data)
    additions = extend(data,boxes,allow_elimination)
    for track in data['tracks']:
        team = track['team']
        points = base[team]
        changes = {}
        for k,(r,isolated) in additions[team].items():
            # Suppress isolated re-identification without a consecutive trajectory.
            if isolated and not any(j in additions[team] for j in (k-1,k+1)):
                continue
            x,y = feasible(r['pos'])
            changes[k] = dict(t=times[k],x=100*x/L,y=100*y/W,estimated=True,
                method='detector_track',source_id=r['origin'],confidence=r['score'],
                box=r['box'],by_exclusion=isolated)
        anchors = {k:p for k,p in points.items() if not p.get('estimated') or
                   p.get('method') in ('appearance','anonymous','high_res','appearance_reassignment','ocr_reassignment')}
        anchors.update(changes)
        ids = sorted(anchors)
        for a,b in zip(ids,ids[1:]):
            if b-a<=1 or b-a>10*fps:
                continue
            refresh = a in changes or b in changes
            if not refresh and all(k in points for k in range(a+1,b)):
                continue
            long_gap = b-a>5*fps
            if long_gap and not stationary(anchors,a,b):
                continue
            left,right = inches(anchors[a]),inches(anchors[b])
            l,r = feasible(left),feasible(right)
            if max(dist(l,left),dist(r,right))>22:
                continue
            path = ([l,r] if clear(l,r) else []) if long_gap else plan(l,r,times[b]-times[a])
            if not path or (long_gap and (len(path)>2 or any(
                    dist(inches(other[k]),interpolate(path,(k-a)/(b-a)))<24
                    for name,other in base.items() if name!=team
                    for k in range(a+1,b) if k in other))):
                continue
            for k in range(a+1,b):
                if k in points and not refresh:
                    continue
                x,y = interpolate(path,(times[k]-times[a])/(times[b]-times[a]))
                changes[k] = dict(t=times[k],x=x*100/L,y=y*100/W,estimated=True,
                                  method='stationary_gap' if long_gap else 'terrain_recovery',gap_s=round(times[b]-times[a],4))
        old = {p['t']:p for p in track['points']}
        old.update({times[k]:p for k,p in changes.items()})
        track['points'] = sorted(old.values(),key=lambda p:p['t'])
    data['summary']['estimated_path_points'] = sum(bool(p.get('estimated')) for track in data['tracks'] for p in track['points'])
    return data


def apply(data, tracks, evidence=(), second=None, *, boxes=None, lanes=None, lane_history=None, refine=True):
    """Recover the map, keeping all raw names and frame detections separate."""
    from edge_motion import edges
    if data.get('summary',{}).get('coverage_pass'):
        return data
    if boxes is None:
        boxes = list(observations(data,tracks,second,evidence))
    previous = samples(data)
    recover(data,boxes)
    edges(data)
    if lanes:
        import lane_camera
        lane_camera.recover(data,lanes,lane_history)
        data['identity_note'] += ' Lower-camera bumper locations and their identities are estimates.'
    if refine and second and data['fps']==5 and len(data['frames'])>=300:
        import continuity
        import gap_evidence
        from time import perf_counter
        started = perf_counter()
        gap_evidence.join_opening(data,track_votes(tracks,evidence,data['roster']))
        gap_evidence.recover(data,boxes,lanes)
        continuity.repair(data)
        continuity.starts(data)
        data['summary']['refinement_seconds'] = round(perf_counter()-started,4)
        data['identity_note'] += (' Parked fragments, continuity repairs and short '
                                  'starting-line predictions are estimated. Original labels are retained.')
    results = samples(data)
    counts = Counter(p.get('method','named') for pts in results.values() for p in pts.values())
    data['summary']['estimated_path_points'] = sum(
        bool(p.get('estimated')) for track in data['tracks'] for p in track['points'])
    direct_counts = [len(direct(boxes,k)) for k in range(len(boxes))]
    data['summary']['coverage_pass'] = dict(
        direct_candidates=sum(direct_counts),six_candidates=direct_counts.count(6),
        possible=len(data['roster'])*len(data['frames']),
        before=sum(map(len,previous.values())),after=sum(counts.values()),
        auxiliary_frames=len(second or {}),methods=dict(counts))
    data['identity_note'] += (' Extra box assignments and motion predictions are estimates. '
                              'Stationary gaps up to 10 s may be bridged. Edge motion extends up to 0.4 s while moving and 1 s while stopped.')
    return data


def apply_from_run(data,cfg,run,weights=None,match=None):
    import json
    from time import perf_counter
    start = perf_counter()
    tracks = json.loads((run/'tracklets.json').read_text())['frames']
    evidence = json.loads((run/'evidence.json').read_text())
    second = None
    lanes = []
    count = len(data['frames'])
    if weights and data['fps']==5 and count>=300 and cfg['crop'][3]==720:
        lanes = [None]*count
    if weights:
        from dense_detector import detect_all
        import lane_camera
        def capture(k,frame):
            lane_camera.capture(lanes,k,frame)
        second = detect_all(data,cfg,run,weights,on_frame=capture if lanes else None)
        if lanes:
            lanes = lane_camera.extract(cfg['frames'],count,lanes)
    history = None
    if lanes and match:
        from pathlib import Path
        image = cv2.imread(str(Path(cfg['frames'])/'f_0100.jpg'))
        history = image,Path('runs/lane_history'),match
    loaded = perf_counter()
    result = apply(data,tracks,evidence,second,lanes=lanes,lane_history=history)
    result['summary']['coverage_pass'].update(
        loading_and_detector_s=round(loaded-start,3),
        recovery_s=round(perf_counter()-loaded,3))
    print('Map coverage',result['summary']['coverage_pass'],flush=True)
    return result
