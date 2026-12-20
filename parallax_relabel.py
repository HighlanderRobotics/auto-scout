"""Relabel short crossings with repeated digit evidence and bounded appearance votes."""
from collections import Counter, defaultdict
from itertools import permutations
from math import dist
import argparse
import json
from pathlib import Path

from coverage_recovery import guard_for, samples
from parallax_audit import rank, load_features
from terrain import inches

STATES = tuple(permutations(range(3)))
IDENTITY = STATES[0]


def evidence(data, features, withheld=None):
    """Return unambiguous roster reads and secondary visual evidence for map slots."""
    grid,guard = samples(data),guard_for(data)
    x,y = data['calibration']['crop'][:2]
    bank,rows = defaultdict(list), defaultdict(list)
    for k,_,(a,b,c,d),side,read,v in features:
        if side is None:
            continue
        pool = data['roster'][:3] if side=='blue' else data['roster'][3:]
        box = x+a,y+b,x+c,y+d
        if guard.reason(k,box):
            continue
        u,w = guard.floor(k,box)
        pos = u,w-15
        digits = None
        if (not (withheld and withheld(k)) and read and read['team'] in pool and read['p']>=.98
                and read['read']==read['team']):
            digits = read['team']
            bank[digits].append((k,v))
        nearby = sorted((dist(pos,inches(grid[t][k])),t) for t in pool if k in grid[t])
        if not nearby or nearby[0][0]>24 or (len(nearby)>1 and nearby[1][0]-nearby[0][0]<12):
            continue
        slot = nearby[0][1]
        if digits and digits!=slot and digits in grid and k in grid[digits]:
            if dist(pos,inches(grid[digits][k]))<29:
                continue
        rows[k,slot].append((digits,v,pool))
    votes = {}
    for key,items in rows.items():
        if len(items)!=1:
            continue
        digits,v,pool = items[0]
        ranked = rank(v,key[0],pool,bank)
        appearance = None
        if ranked and ranked[0][1]>.65 and ranked[0][1]-ranked[1][1]>.15:
            appearance = ranked[0][0]
        votes[key] = digits,appearance
    return votes


def solve(teams, grid, votes, n):
    """Assign three slot occupants jointly. Each state preserves the roster."""
    frames = [[inches(grid[t][k]) if k in grid[t] else None for t in teams] for k in range(n)]
    score = {IDENTITY:0.}
    back = []
    for k,points in enumerate(frames):
        costs,parents = {},{}
        transition = [[0.]*3 for _ in teams]
        if k:
            for i,p in enumerate(frames[k-1]):
                for j,q in enumerate(points):
                    if p and q:
                        distance = dist(p,q)
                        transition[i][j] = min(4.,(distance/30)**2) + 9*(distance>48)
        for state in STATES:
            cost = 0.
            for i,j in enumerate(state):
                digit,appearance = votes.get((k,teams[j]),(None,None))
                cost += .18*(i!=j)
                if digit and digit!=teams[i]:
                    cost += 6
                if appearance and appearance!=teams[i]:
                    cost += .45
            best,parent = min((prev_cost+sum(transition[h][j]+2.2*(h!=j)
                                for h,j in zip(prev,state)),prev) for prev,prev_cost in score.items())
            costs[state],parents[state] = cost+best,parent
        score = costs
        back.append(parents)
    result = []
    state = min(score,key=score.get)
    for parents in reversed(back):
        result.append(state)
        state = parents[state]
    return result[::-1]


def confirmed(teams, states, votes):
    """Each contiguous departure needs at least two separate frames of directed reads."""
    start = 0
    while start<len(states):
        if states[start]==IDENTITY:
            start+=1
            continue
        end = start+1
        while end<len(states) and states[end]!=IDENTITY:
            end+=1
        supported = set()
        for k in range(start,end):
            for i,j in enumerate(states[k]):
                if i!=j and votes.get((k,teams[j]),(None,None))[0]==teams[i]:
                    supported.add(k)
        # Avoid clipping in mid-motion. Reject the whole permutation if
        # there is a long interval with neither reads nor appearance support.
        if len(supported)>=2:
            corroborated = supported.copy()
            for k in range(start,end):
                for i,j in enumerate(states[k]):
                    if i!=j and votes.get((k,teams[j]),(None,None))[1]==teams[i]:
                        corroborated.add(k)
            if (all(min(abs(k-s) for s in supported)<=25 for k in range(start,end))
                    and all(min(abs(k-s) for s in corroborated)<=10 for k in range(start,end))):
                for k in range(start,end):
                    yield k,states[k]
        start = end


def relabel(data, votes):
    if data['fps']!=5 or 'parallax_relabel' in data['summary']:
        return
    grid = samples(data)
    from itertools import groupby
    changes = Counter()
    result = {t:dict(p) for t,p in grid.items()}

    def jumps(points):
        keys = sorted(points)
        return sum(dist(inches(points[a]),inches(points[b]))>36*(b-a)+12
                   for a,b in zip(keys,keys[1:]))

    for teams in (data['roster'][:3],data['roster'][3:]):
        states = solve(teams,grid,votes,len(data['frames']))
        selected = dict(confirmed(teams,states,votes))
        for _,members in groupby(enumerate(sorted(selected)),lambda item:item[1]-item[0]):
            candidate = {t:dict(result[t]) for t in teams}
            edits = Counter()
            for _,k in members:
                for i,j in enumerate(selected[k]):
                    if i==j:
                        continue
                    t,old = teams[i],teams[j]
                    candidate[t].pop(k,None)
                    if k in grid[old]:
                        source = grid[old][k]
                        candidate[t][k] = dict(source,estimated=True,method='parallax_relabel',
                                               original_team=old,prior_method=source.get('method'))
                        edits[t]+=1
            if sum(jumps(candidate[t]) for t in teams)>sum(jumps(result[t]) for t in teams):
                continue
            for t in teams:
                result[t] = candidate[t]
                changes[t] += edits[t]
    timestamps = {f['t'] for f in data['frames']}
    for track in data['tracks']:
        t = track['team']
        if grid[t]==result[t]:
            continue
        track.setdefault('original_points',track['points'])
        outside = [p for p in track['points'] if p['t'] not in timestamps]
        track['points'] = sorted(outside+list(result[t].values()),key=lambda p:p['t'])
    data['summary']['estimated_path_points'] = sum(bool(p.get('estimated'))
        for track in data['tracks'] for p in track['points'])
    if 'coverage_pass' in data['summary']:
        counts = Counter(p.get('method','named') for pts in samples(data).values() for p in pts.values())
        data['summary']['coverage_pass']['methods'] = dict(counts)
    data['summary']['parallax_relabel'] = {t:n for t,n in changes.items() if n}


def check(data, votes):
    result = Counter()
    after = samples(data)
    for (k,t),(digit,appearance) in votes.items():
        if not digit:
            continue
        result['checked'] += 1
        result['old_conflicts'] += digit!=t
        slot = after[digit].get(k,{})
        label = slot['original_team'] if slot.get('method')=='parallax_relabel' else digit
        conflict = not slot or label!=t
        result["new_conflicts"] += conflict
        result["fixed"] += digit!=t and not conflict
        result["introduced"] += digit==t and conflict
    return result


def holdout(data,features,seconds=1):
    from copy import deepcopy
    reference = evidence(data,features)
    total = Counter()
    for fold in range(5):
        def hidden(k):
            return k//(seconds*5)%5 == fold
        votes = evidence(data,features,hidden)
        copy = deepcopy(data)
        relabel(copy,votes)
        total.update(check(copy,{key:value for key,value in reference.items() if hidden(key[0])}))
    return total


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ('maps','features','detections','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--matches',type=str,nargs='+',required=True)
    p.add_argument('--holdout',action='store_true')
    p.add_argument('--partial',action='store_true')
    args = p.parse_args()
    args.out.mkdir(parents=True)
    for q in args.matches:
        data = json.loads((args.maps/f'{q}.json').read_text())
        features = list(load_features(args.features/q,args.detections/q,args.partial))
        if args.holdout:
            print(q,'Withheld reads',holdout(data,features),flush=True)
        votes = evidence(data,features)
        relabel(data,votes)
        print(q,data['summary']['parallax_relabel'],check(data,votes),flush=True)
        (args.out/f'{q}.json').write_text(json.dumps(data))
