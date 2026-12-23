"""Cross-match appearance checks. Never use a match in its own reference gallery."""
import argparse
from collections import Counter,defaultdict
import csv
import json
from math import dist
from pathlib import Path

import numpy as np

from benchmark_crabbots import MATCHES
from compare_runs import compare_local
from coverage_recovery import samples,guard_for
from evaluate_selective import snapshot
from identity_benchmark import readable,crosscheck
from parallax_audit import load_features
from terrain import inches


def number(read,teams):
    if read and read['p']>=.98 and read['read']==read['team'] and read['team'] in teams:
        return read['team']


def add_gallery(bank,q,roster,items):
    for k,_,_,side,r,v in items:
        if side not in ('red','blue'):
            continue
        team = number(r,roster[:3] if side=='blue' else roster[3:])
        if team:
            bank[team].setdefault((q,k//5),v)


def similarities(q,bank,vectors):
    out = {}
    for t,refs in bank.items():
        others = [v for (j,_),v in refs.items() if j!=q]
        if len(others)<2:
            continue
        sim = vectors@np.asarray(others).T
        out[t] = np.partition(sim,-2,axis=1)[:,-2:].mean(1)
    if len(out)<2:
        raise ValueError('Need at least two teams from other matches')
    return list(out),np.asarray(list(out.values())).T


def winners(teams,scores):
    # Compete against all reference teams before checking the current roster.
    for row in scores:
        i,j = row.argsort()[-2:]
        yield teams[j] if row[j]>=.68 and row[j]-row[i]>=.15 else None


def probe(data,items,labels):
    guard = guard_for(data)
    x,y = data['calibration']['crop'][:2]
    counts = Counter()
    refs = defaultdict(list)
    for (k,_,(a,b,c,d),_,r,_),team in zip(items,labels,strict=True):
        if not team:
            continue
        box = x+a,y+b,x+c,y+d
        if guard.reason(k,box):
            continue
        known = number(r,data['roster'])
        if known:
            counts['readable']+=1
            counts['disagree']+=team!=known
        if team not in data['roster']:
            counts['outside']+=1
            continue
        u,v = guard.floor(k,box)
        refs[k,team].append(((u,v-15),known))
    unread = defaultdict(dict)
    all_refs = defaultdict(dict)
    for (k,team),values in refs.items():
        if len(values)==1:
            pos,known = values[0]
            all_refs[k][team] = pos
            if not known:
                unread[k][team] = pos
        else:
            counts['ambiguous']+=len(values)
    return counts,unread,all_refs


def associate(grid,refs):
    associations = defaultdict(set)
    for k,readings in refs.items():
        for t,pos in readings.items():
            hits = sorted((dist(pos,inches(g[k])),u) for u,g in grid.items() if k in g)
            if hits and hits[0][0]<=24 and (len(hits)==1 or hits[1][0]-hits[0][0]>=12):
                associations[k,hits[0][1]].add(t)
    return {key:next(iter(labels)) for key,labels in associations.items() if len(labels)==1}


def boundary(grid,t,u,k):
    a,b = inches(grid[t][k-1]),inches(grid[u][k-1])
    c,d = inches(grid[t][k]),inches(grid[u][k])
    return (dist(a,c),dist(b,d)),(dist(a,d),dist(b,c))


def proposals(data,refs):
    grid = samples(data)
    votes = associate(grid,refs)
    for (k,u),t in sorted(votes.items()):
        if t==u or data['roster'].index(t)//3!=data['roster'].index(u)//3:
            continue
        source = grid[u][k].get('source_id','')
        if not source or ':' not in source or source.endswith(':None'):
            continue
        def same(j):
            return j in grid[u] and grid[u][j].get('source_id')==source
        end = k
        while same(end+1):
            end+=1
        if (k!=end or not any(votes.get((j,t))==t for j in (end+1,end+2))
                or votes.get((end+1,t)) not in (None,t) or votes.get((end+1,u))==t):
            continue
        start = end
        while same(start-1) and end-start<15:
            start-=1
        if (not all(j in grid[v] for v in (t,u) for j in range(start-1,end+2))
                or grid[t][start-1].get('source_id')!=source):
            continue
        options = []
        for a in range(start,end-1):
            frames = range(a,end+1)
            if sum(votes.get((j,u))==t for j in frames)<3:
                continue
            if any(votes.get((j,u)) not in (None,t) or votes.get((j,t)) not in (None,u)
                   for j in frames):
                continue
            left,first = boundary(grid,t,u,a)
            right,last = boundary(grid,t,u,end+1)
            old,new = left+right,first+last
            if (sum(d>36 for d in new)>=sum(d>36 for d in old)
                    or max(first)>36 or last[1]>36 or sum(new)>=sum(old)):
                continue
            options.append((sum(new)-sum(old),a))
        if options:
            yield min(options)[1],end,t,u


def repair(data,refs):
    if 'event_gallery' in data['summary']:
        return []
    grid = samples(data)
    choices = list(proposals(data,refs))
    accepted = []
    for item in choices:
        a,b,t,u = item
        if any(item!=other and max(a,other[0])<=min(b,other[1])
               and {t,u}.intersection(other[2:]) for other in choices):
            continue
        if any(dist(inches(grid[u][j-1]),inches(grid[u][j]))>36 for j in range(a+1,b+1)):
            continue
        for j in range(a,b+1):
            old = {v:grid[v][j] for v in (t,u)}
            for v,w in ((t,u),(u,t)):
                grid[v][j] = dict(old[w],estimated=True,method='event_gallery',
                                  prior_method=old[w].get('method'),original_team=w,
                                  by_exclusion=v!=t)
        accepted.append(item)
    times = {frame['t'] for frame in data['frames']}
    for track in data['tracks']:
        v = track['team']
        if not any(v in item[2:] for item in accepted):
            continue
        track.setdefault('original_points',track['points'])
        extra = [p for p in track['points'] if p['t'] not in times]
        track['points'] = sorted(extra+list(grid[v].values()),key=lambda p:p['t'])
    if accepted:
        summary = data['summary']
        summary['estimated_path_points'] = sum(bool(p.get('estimated'))
            for track in data['tracks'] for p in track['points'])
        if 'coverage_pass' in summary:
            summary['coverage_pass']['methods'] = dict(Counter(p.get('method','named')
                for g in grid.values() for p in g.values()))
        summary['event_gallery'] = accepted
    return accepted


def evaluate(args,q,bank):
    data = json.loads((args.maps/f'{q}.json').read_text())
    items = list(load_features(args.features/str(q),args.main/str(q)))
    names,scores = similarities(q,bank,np.stack([r[-1] for r in items]))
    labels = list(winners(names,scores))
    counts,unread,refs = probe(data,items,labels)
    audit = readable(data,items)
    before = snapshot(data)
    row = dict(qm=q,crops=len(items),gallery_teams=len(names),**{k:counts[k] for k in
               ('readable','disagree','outside','ambiguous')})
    for stage in ('before','after'):
        if stage=='after':
            changes = repair(data,refs)
            row['edits'] = sum(2*(b-a+1) for a,b,_,_ in changes)
        for key,reference in [('unread',unread),('number',audit)]:
            result = crosscheck(data,reference,lambda k:True)
            row[key] = result['visible']
            row[key+'_wrong_'+stage] = result['wrong']
            row[key+'_miss_'+stage] = result['missed']
    check = compare_local(before,snapshot(data))
    if any(n for key,n in check.items() if key!='same'):
        raise ValueError('Changed a source box')
    row['source_boxes'] = check['same']
    if changes:
        (args.out/f'{q}.json').write_text(json.dumps(data))
    if args.focus:
        known = [number(r[-2],data['roster']) for r in items]
        t = args.focus
        col = names.index(t)
        margin = scores[:,col]-np.delete(scores,col,axis=1).max(1)
        row.update(focus=t,focus_reads=known.count(t),
                   focus_matches=sum(label==t and read==t for label,read in zip(labels,known)),
                   focus_wrong=sum(label==t and read not in (None,t) for label,read in zip(labels,known)),
                   focus_unread=sum(label==t and read is None for label,read in zip(labels,known)),
                   lead_only=sum(label==t and gap>.15 for label,gap in zip(known,margin)),
                   max_lead_milli=round(float(margin.max())*1000))
        if args.grid and (args.grid/f'grid_{q}.npz').exists():
            with np.load(args.grid/f'grid_{q}.npz',allow_pickle=False) as z:
                meta = z['meta']
                if meta.tolist()!=[[k,x,y] for k in (0,200,400,600,800)
                                   for x in (100,120,140,160) for y in range(15,308,15)]:
                    raise ValueError('Unexpected starting-area sample')
                nt,sc = similarities(q,bank,z['vectors'].astype('float32'))
                row.update(probes=len(meta),probe_matches=list(winners(nt,sc)).count(t),
                           probe_max_milli=round(float(sc[:,nt.index(t)].max())*1000))
        else:
            row.update(probes=0,probe_matches=0,probe_max_milli=0)
    return row


def replay_ocr(args,q,bank):
    from parallax_relabel import holdout
    data = json.loads((args.starts/f'{q}.json').read_text())
    items = list(load_features(args.features/str(q),args.main/str(q)))
    names,scores = similarities(q,bank,np.stack([r[-1] for r in items]))
    # Keep all embeddings, remove all local numbers from gallery decisions.
    blind = [(k,i,b,s,None,v) for k,i,b,s,r,v in items]
    _,_,refs = probe(data,blind,winners(names,scores))
    main = readable(data,items)
    for seconds in (1,5):
        before,after = Counter(),Counter()
        changes = []
        def observe(revised,hidden):
            before.update(crosscheck(revised,main,hidden))
            changes.extend(repair(revised,refs))
            after.update(crosscheck(revised,main,hidden))
        holdout(data,items,seconds=seconds,observe=observe,visual=True)
        yield dict(qm=q,seconds=seconds,reads=before['visible'],swaps=len(changes),
                   wrong_before=before['wrong'],wrong_after=after['wrong'],
                   miss_before=before['missed'],miss_after=after['missed'])


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for key in ('maps','features','main','out'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--starts',type=Path)
    parser.add_argument('--focus')
    parser.add_argument('--grid',type=Path)
    args = parser.parse_args()
    args.out.mkdir()
    bank = defaultdict(dict)
    for q in MATCHES:
        roster = json.loads((args.maps/f'{q}.json').read_text())['roster']
        add_gallery(bank,q,roster,load_features(args.features/str(q),args.main/str(q)))
    with (args.out/'scores.csv').open('x') as f:
        for q in MATCHES:
            row = evaluate(args,q,bank)
            if q==MATCHES[0]:
                writer = csv.DictWriter(f,row,lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(row,flush=True)

    if args.starts:
        with (args.out/'holdout.csv').open('x') as f:
            writer = None
            for q in MATCHES:
                if not (args.out/f'{q}.json').exists():
                    continue
                for row in replay_ocr(args,q,bank):
                    if writer is None:
                        writer = csv.DictWriter(f,row,lineterminator='\n')
                        writer.writeheader()
                    writer.writerow(row)
                    print(row,flush=True)
