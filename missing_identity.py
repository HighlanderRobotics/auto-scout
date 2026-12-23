"""Map-level identity correction for a missing robot and a conflicting teammate."""
from collections import Counter
from math import dist

import numpy as np

from terrain import inches


def score(query, gallery):
    return float(np.median(np.sort(query @ gallery.T,axis=1)[:,-3:].mean(axis=1)))


def resolve(data, votes, current, previous):
    """Require appearance and simultaneous spatially separate OCR evidence.

    Raw labels are retained in the frame inventory. Moved points are identified
    explicitly as estimates, including the track ID of the original assignment.
    """
    teams = data['roster']
    tracks = {t['team']:t for t in data['tracks']}
    changes = []
    for alliance in (teams[:3],teams[3:]):
        missing = [x for x in alliance if x not in current]
        if len(missing)!=1:
            continue
        target = missing[0]
        if target not in previous or target not in tracks or tracks[target]['points']:
            continue
        if len(previous[target])<8:
            continue
        peers = [x for x in alliance if x!=target and x in tracks and len(current[x])>=8]
        if len(peers)!=2:
            continue
        ranked = sorted((score(current[team],previous[target]),team) for team in peers)
        similarity,source = ranked[-1]
        if similarity<.87 or similarity-ranked[-2][0]<.035:
            continue
        def read(key):
            key = key.split(':')[-1].removeprefix('u')
            return votes.get(int(key)) if key.isdigit() else None
        pts = {p['t']:p for p in tracks[source]['points'] if not p.get('estimated')}
        conflicts = Counter()
        candidates = {}
        for f in data['frames']:
            p = pts.get(f['t'])
            if not p or read(p.get('source_id',''))==source:
                continue
            rows = [r for r in f['robots'] if r['id'].startswith('u') and r['field']
                    and r['confidence']>=.45 and read(r['id'])==source
                    and dist(inches(p),inches(dict(zip(('x','y'),r['field']))))>=40]
            if len(rows)==1:
                r = rows[0]
                conflicts[r['id']]+=1
                candidates[f['t']]=r
        strong = {k for k,v in conflicts.items() if v>=3}
        if len(strong)<3 or sum(conflicts[k] for k in strong)<20:
            continue
        kept,restored = [],[]
        for p in tracks[source]['points']:
            if p.get('estimated'):
                continue
            if read(p.get('source_id',''))==source:
                kept.append(p)
                continue
            restored.append(dict(p,estimated=True,method='appearance_reassignment',original_team=source))
            r = candidates.get(p['t'])
            if r and r['id'] in strong:
                x,y = r['field']
                kept.append(dict(t=p['t'],x=x,y=y,box=r['box'],estimated=True,
                                 source_id=r['id'],method='ocr_reassignment',confidence=r['confidence']))
        tracks[source]['original_points'] = tracks[source]['points']
        tracks[source]['points'] = kept
        tracks[target]['points'] = restored
        changes.append(dict(original=source,target=target,similarity=round(similarity,4),
                            tracks=len(strong),reassigned=len(restored)))
    data['summary']['identity_corrections'] = changes
    return changes
