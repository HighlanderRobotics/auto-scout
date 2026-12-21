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


def distinctive(ranked):
    """A distinctive crop needs both absolute similarity and a lead over runner-up."""
    if not ranked or len(ranked)<2:
        return False
    similarity = ranked[0][1]
    margin = similarity-ranked[1][1]
    return (similarity>=.78 and margin>=.22) or (similarity>=.68 and margin>=.30)


def evidence(data, features, withheld=None, *, visual=False):
    """Return solver votes. Only the default reads-only mode can supply check labels."""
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
    strong = {}
    for key,items in rows.items():
        if len(items)!=1:
            continue
        digits,v,pool = items[0]
        ranked = rank(v,key[0],pool,bank)
        appearance = None
        if ranked and ranked[0][1]>.65 and ranked[0][1]-ranked[1][1]>.15:
            appearance = ranked[0][0]
        votes[key] = digits,appearance
        if visual and appearance and distinctive(ranked):
            strong[key] = appearance
    return corroborate(votes,strong) if visual else votes


def corroborate(votes,strong):
    """A track needs repeated, unopposed matches to the same distant gallery."""
    result = votes.copy()
    for (k,slot),team in strong.items():
        if team==slot or votes[k,slot][0]:
            continue
        window = range(k-4,k+5)
        matches = [j for j in window if strong.get((j,slot))==team]
        if len(matches)<4 or matches[-1]-matches[0]<3:
            continue
        if any(votes.get((j,slot),(None,None))[0] not in (None,team)
               or strong.get((j,slot)) not in (None,team)
               or votes.get((j,team),(None,None))[0]==team for j in window):
            continue
        result[k,slot] = team,team
    return result


def solve(teams, grid, votes, n, *, continuity=False):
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
            if continuity:
                for i,x in enumerate(frames[k-1]):
                    if not x:
                        continue
                    dest = [j for j,y in enumerate(points) if y and dist(x,y)<=36]
                    if len(dest)!=1:
                        continue
                    j = dest[0]
                    if sum(1 for z in frames[k-1] if z and dist(z,points[j])<=36)!=1:
                        continue
                    for h in range(3):
                        if h!=j:
                            transition[i][h]+=18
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


def crossing_tail(teams, states, grid, supported, corroborated, start, end):
    """A well-read pair can keep its names until a clear physical reunion."""
    if grid is None or len(supported)<3 or max(supported)-min(supported)<5:
        return False
    last = max(corroborated)
    if end>=len(states) or end-last>16 or len(set(states[start:end]))!=1:
        return False
    pair = [teams[i] for i,j in enumerate(states[last]) if i!=j]
    if len(pair)!=2:
        return False
    for k in range(last,end+1):
        if any(k not in grid[t] for t in pair):
            return False
        if k>last and k<end and any(dist(inches(grid[t][k-1]),inches(grid[t][k]))>60
                                    for t in pair):
            return False
    a,b = (grid[t] for t in pair)
    def d(i,j):
        return dist(inches(i[end-1]),inches(j[end]))
    return (dist(inches(a[end-1]),inches(b[end-1]))<=32 and
            max(d(a,b),d(b,a))<=36 and d(a,b)+d(b,a)<d(a,a)+d(b,b))


def confirmed(teams, states, votes, grid=None, *, corner=False):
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
            if corner:
                if len(supported)>=4 and end-start<=75:
                    yield from ((k,states[k]) for k in range(start,end))
                start = end
                continue
            corroborated = supported.copy()
            for k in range(start,end):
                for i,j in enumerate(states[k]):
                    if i!=j and votes.get((k,teams[j]),(None,None))[1]==teams[i]:
                        corroborated.add(k)
            tail = crossing_tail(teams,states,grid,supported,corroborated,start,end)
            if (all(min(abs(k-s) for s in supported)<=25 for k in range(start,end))
                    and all(min(abs(k-s) for s in corroborated)<=10 or (tail and k>max(corroborated))
                            for k in range(start,end))):
                for k in range(start,end):
                    yield k,states[k]
        start = end


def disputed(teams,selected,keys,votes):
    """Reject an edit if two consecutive observations support keeping a name."""
    previous = set()
    for k in keys:
        keep = set()
        for i,j in enumerate(selected[k]):
            if i==j:
                continue
            slot = teams[j]
            primary,appearance = votes.get((k,slot),(None,None))
            if appearance==slot and primary in (None,slot):
                keep.add(slot)
        if previous & keep:
            return True
        previous = keep
    return False


def relabel(data, votes, *, visual=False, corner=False, camera_keys=None):
    method = 'corner_relabel' if corner else 'parallax_relabel'
    if data['fps']!=5 or method in data['summary']:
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
        states = solve(teams,grid,votes,len(data['frames']),continuity=corner)
        selected = dict(confirmed(teams,states,votes,grid,corner=corner))
        for _,members in groupby(enumerate(sorted(selected)),lambda item:item[1]-item[0]):
            members = list(members)
            if visual and disputed(teams,selected,[k for _,k in members],votes):
                continue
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
                        candidate[t][k] = dict(source,estimated=True,method=method,
                                               original_team=old,prior_method=source.get('method'))
                        edits[t]+=1
            if corner:
                if camera_keys is not None:
                    support = {k for _,k in members for i,j in enumerate(selected[k])
                               if i!=j and (k,teams[j]) in camera_keys
                               and votes[k,teams[j]][0]==teams[i]}
                    if len(support)<2:
                        continue
                if any(votes.get((k,teams[j]),(None,None))[0] not in (None,teams[i])
                       for _,k in members for i,j in enumerate(selected[k]) if i!=j):
                    continue
                if sum(jumps(candidate[t]) for t in teams)>=sum(jumps(result[t]) for t in teams):
                    continue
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
    data['summary'][method] = {t:n for t,n in changes.items() if n}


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


def holdout(data,features,seconds=1,*,observe=None,visual=False):
    from copy import deepcopy
    reference = evidence(data,features)
    total = Counter()
    for fold in range(5):
        def hidden(k):
            return k//(seconds*5)%5 == fold
        votes = evidence(data,features,hidden,visual=visual)
        copy = deepcopy(data)
        relabel(copy,votes,visual=visual)
        if observe is not None:
            observe(copy,hidden)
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
