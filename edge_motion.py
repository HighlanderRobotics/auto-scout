"""Short bounded prediction at the edge of an occlusion. Never a detector label."""
from math import dist,hypot
from collections import defaultdict

from terrain import inches, L, W, clear, cost, valid, SPEED


def predict(seq,fps,max_moving=.4,max_still=1.0):
    """Three recent positions, newest first. Brake as uncertainty increases."""
    if len(seq)<3 or not all(valid(p) for p in seq):
        return []
    a,b,c=seq[:3]
    v=tuple((x-y)*fps for x,y in zip(a,b))
    w=tuple((x-y)*fps for x,y in zip(b,c))
    if max(hypot(*v),hypot(*w))>SPEED or dist(v,w)>80:
        return []
    still=max(dist(a,b),dist(b,c),dist(a,c))<5
    velocity=(0.,0.) if still else tuple(.65*x+.35*y for x,y in zip(v,w))
    horizon=max_still if still else max_moving
    result=[]
    previous=a
    for k in range(1,round(fps*horizon)+1):
        t=k/fps
        dt=t*(1-.38*t)
        pos=tuple(x+dx*dt for x,dx in zip(a,velocity))
        if (not valid(pos) or not clear(previous,pos)
                or cost(previous,pos)>SPEED/fps):
            break
        result.append((pos,still))
        previous=pos
    return result


def edges(data,max_moving=.4,max_still=1.0):
    fps=data['fps']
    times=[f['t'] for f in data['frames']]
    ix={t:k for k,t in enumerate(times)}
    if any(abs((y-x)*fps-1)>.04 for x,y in zip(times,times[1:])):
        return data
    occupied=defaultdict(list)
    for track in data['tracks']:
        for p in track['points']:
            if p['t'] in ix:
                occupied[ix[p['t']]].append(inches(p))
    claims=defaultdict(list)
    for ti,track in enumerate(data['tracks']):
        pts={ix[p['t']]:p for p in track['points'] if p['t'] in ix}
        indices=sorted(pts)
        for a,b in zip([-1]+indices,indices+[len(times)]):
            if b-a<2:
                continue
            proposals=defaultdict(list)
            for z,sign in [(a,1),(b,-1)]:
                history=[pts.get(z-i*sign) for i in range(3)]
                if not all(p and (not p.get('estimated') or
                           (p.get('method')=='detector_track' and not p.get('by_exclusion')
                            and p.get('confidence',0)>.45)) for p in history):
                    continue
                seq=[inches(p) for p in history]
                future=predict(seq,fps,max_moving,max_still)
                for j,(pos,still) in enumerate(future,1):
                    k=z+j*sign
                    if k<=a or k>=b or any(dist(pos,q)<23 for q in occupied[k]):
                        break
                    other=b if sign==1 else a
                    if other in pts:
                        end=inches(pts[other])
                        if dist(pos,end)>SPEED*abs(other-k)/fps+5:
                            break
                        if abs(other-k)==1 and (not clear(pos,end) or cost(pos,end)>SPEED/fps):
                            break
                    proposals[k].append((j,pos,still,z))
            for k,opts in proposals.items():
                if len(opts)>1 and dist(opts[0][1],opts[1][1])>20:
                    continue
                j,pos,still,z=min(opts)
                claims[k].append((ti,pos,j,still,z))
    changed=set()
    for k,candidates in claims.items():
        for ti,pos,j,still,z in candidates:
            if any(dist(pos,q)<24 for tj,q,*_ in candidates if tj!=ti):
                continue
            x,y=pos
            data['tracks'][ti]['points'].append(dict(t=times[k],x=x*100/L,y=y*100/W,
               estimated=True,method='edge_still' if still else 'edge_motion',
               anchor_t=times[z],horizon_s=round(j/fps,4)))
            changed.add(ti)
    for ti in changed:
        data['tracks'][ti]['points'].sort(key=lambda p:p['t'])
    return data
