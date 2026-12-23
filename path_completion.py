"""Offline map-only recovery. Raw boxes and named observations stay immutable."""
from collections import defaultdict
from math import dist

import numpy as np
from scipy.linalg import solveh_banded
from field_calibration import L, W


def smooth(xy, fps):
    """Fixed-interval Gaussian smoother with a random walk on velocity.

    Minimize observed residuals plus squared second differences, jointly for
    the entire track. Same position posterior as forward/backward filtering
    with diffuse initial position and velocity, using a banded solve.
    """
    n = len(xy)
    observed = np.isfinite(xy[:, 0])
    if observed.sum() < 2 or n < 3:
        return xy.copy()
    # 5 inch observation noise, 120 inches/s² acceleration noise.
    scale = (5 * fps**2 / 120)**2
    bands = np.zeros((3, n))
    for offset, diagonal in enumerate(((1, 4, 1), (-2, -2), (1,))):
        for j, weight in enumerate(diagonal):
            bands[offset, j:j+n-2] += scale * weight
    bands[0] += observed
    return solveh_banded(bands, np.nan_to_num(xy), lower=True)


def complete(tracks, frames, fps):
    from terrain import inches, valid, reconstruct, plan, clear, cost, SPEED
    if not frames:
        return [reconstruct(t, fps) for t in tracks]
    times = [f['t'] for f in frames]
    index = {t:i for i,t in enumerate(times)}
    if any(abs((b-a)*fps-1) > .05 for a,b in zip(times,times[1:])):
        return [reconstruct(t, fps) for t in tracks]
    occupied = defaultdict(list)
    for track in tracks:
        for p in track:
            occupied[p['t']].append(inches(p))
    predictions = defaultdict(list)
    for team, track in enumerate(tracks):
        xy = np.full((len(times), 2), np.nan)
        for p in track:
            if p['t'] in index:
                xy[index[p['t']]] = inches(p)
        curve = smooth(xy, fps)
        for a,b in zip(track, track[1:]):
            if not 1.5/fps < b['t']-a['t'] <= 10:
                continue
            if a['t'] not in index or b['t'] not in index:
                continue
            i,j = index[a['t']],index[b['t']]
            for k in range(i+1,j):
                predictions[k].append((team,curve[k],i,j))
    # Reject ambiguous crossings in both directions. A box can support only
    # one team, and a team must have a unique nearby box.
    groups = defaultdict(list)
    for k, options in predictions.items():
        candidates = defaultdict(list)
        for r in frames[k]['robots']:
            if not str(r.get('id','')).startswith('u') or not r.get('field') or r.get('confidence',0)<.55:
                continue
            x,y = r['field']
            p = dict(t=times[k], x=x, y=y, source_id=r['id'], confidence=r['confidence'])
            pos = inches(p)
            if not valid(pos) or any(dist(pos,z)<26 for z in occupied[times[k]]):
                continue
            near = sorted((dist(pos,z),team,i,j) for team,z,i,j in options)
            d,team,i,j = near[0]
            if d<=32 and (len(near)==1 or near[1][0]>d+18):
                candidates[team,i,j].append(p)
        for key, points in candidates.items():
            if len(points)==1:
                groups[key].append(points[0])

    additions = defaultdict(list)
    for (team,i,j), points in groups.items():
        # Only continuous pieces with repeated support. Find a minimum
        # missing-sample path from one named endpoint to the other.
        def adjacent(a,b):
            return (a['source_id']==b['source_id'] and b['t']-a['t']<1.5/fps
                    and dist(inches(a),inches(b))<=SPEED/fps)
        anchors = {p['t']:p for p in tracks[team]}
        nodes = [anchors[times[i]]]
        for h,p in enumerate(points):
            if (h and adjacent(points[h-1],p)) or (h+1<len(points) and adjacent(p,points[h+1])):
                nodes.append(p)
        if len(nodes)==1:
            continue
        nodes.append(anchors[times[j]])
        paths = [[0]]
        for h,b in enumerate(nodes[1:],1):
            best = []
            for g in range(h-1,-1,-1):
                a = nodes[g]
                if not paths[g] or len(paths[g])<=len(best):
                    continue
                if plan(inches(a),inches(b),b['t']-a['t']):
                    best = paths[g]
            paths.append(best+[h] if best else [])
        selected = [nodes[g] for g in paths[-1][1:-1]]
        if len(selected)>=2 and all(
            (h and adjacent(selected[h-1],p)) or
            (h+1<len(selected) and adjacent(p,selected[h+1]))
            for h,p in enumerate(selected)):
            additions[team].extend(selected)

    result = []
    for team, track in enumerate(tracks):
        raw = sorted(track+additions[team],key=lambda p:p['t'])
        points = reconstruct(raw,fps)
        xy = np.full((len(times),2),np.nan)
        for p in raw:
            if p['t'] in index:
                xy[index[p['t']]] = inches(p)
        curve = smooth(xy,fps)
        start = 0
        for end,b in enumerate(points):
            if b.get('estimated'):
                continue
            a = points[start]
            gap = points[start+1:end]
            start = end
            if not gap or not all(p['method']=='direct' and p['t'] in index for p in gap):
                continue
            mid = [curve[index[p['t']]] for p in gap]
            chain = [inches(a),*mid,inches(b)]
            if (all(valid(z) and dist(z,inches(p))<=24 for z,p in zip(mid,gap))
                    and all(clear(u,v) and cost(u,v)<=SPEED/fps for u,v in zip(chain,chain[1:]))):
                for p,(x,y) in zip(gap,mid):
                    p.update(x=float(x*100/L),y=float(y*100/W),method='smoothed')
        recovered = {p['t'] for p in additions[team]}
        for p in points:
            if p['t'] in recovered:
                p.update(estimated=True,method='anonymous')
        result.append(points)
    return result
