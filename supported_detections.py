"""Recover real weak detections using short, two-sided motion support."""
from math import dist
from coverage_recovery import direct, guard_for, feasible
from compare_runs import iou


def weak_rows(data, raw):
    guard = guard_for(data)
    x0,y0 = data['calibration']['crop'][:2]
    rows = []
    for k in range(len(data['frames'])):
        candidates = []
        for a,b,c,d,s,cls in raw[k]:
            if cls not in (0,1) or min(c-a,d-b)<20 or c-a>205 or d-b>185:
                continue
            box = [x0+a,y0+b,x0+c,y0+d]
            if guard.reason(k,box):
                continue
            x,y = guard.floor(k,box)
            pos = (x,y-15)
            if dist(feasible(pos),pos)>24:
                continue
            candidates.append(dict(box=box,pos=pos,score=s,side=('red','blue')[int(cls)],
                                   origin='vH2',confirmed=False,read=None))
        rows.append(candidates)
    return rows


def compatible(a,b,steps):
    if a['side'] != b['side'] or dist(a['pos'],b['pos']) > 25*steps+4:
        return False
    u,v,w,z = a['box']
    x,y,r,s = b['box']
    return .5 < (w-u)/(r-x) < 2 and .5 < (z-v)/(s-y) < 2


def anchored(rows,k,r):
    # Never use another recovered box as an anchor.
    anchors = []
    for step in (-1,1):
        options = []
        for offset in range(1,5):
            j = k+step*offset
            if not 0 <= j < len(rows):
                break
            for z in rows[j]:
                if (z['score']>=.30 or z['confirmed']) and compatible(r,z,offset):
                    options.append((offset,z))
        if not options:
            return False
        anchors.append(options)
    for a,left in anchors[0]:
        for b,right in anchors[1]:
            if a+b>6:
                continue
            expected = [(x*b+y*a)/(a+b) for x,y in zip(left['pos'],right['pos'])]
            if dist(expected,r['pos']) < 10+2*min(a,b):
                return True
    return False


def supported(rows, raw):
    selected = [direct(rows,k) for k in range(len(rows))]
    result = [list(frame) for frame in selected]
    for k,items in enumerate(raw):
        if len(selected[k])==6:
            continue
        for r in sorted(items,key=lambda item:-item['score']):
            if len(result[k])==6:
                break
            if sum(z['side']==r['side'] for z in result[k])>=3:
                continue
            if any(dist(r['pos'],z['pos'])<27 or iou(r['box'],z['box'])>.35 for z in result[k]):
                continue
            if anchored(selected,k,r):
                result[k].append(dict(r,temporal_support=True,supplement=True))
    return result


def supplement(data, rows, raw):
    selected = supported(rows,weak_rows(data,raw))
    total = 0
    for k,frame in enumerate(selected):
        for candidate in frame:
            if not candidate.get('temporal_support'):
                continue
            original = next((r for r in rows[k] if r['box']==candidate['box']),None)
            if original is not None:
                # Keep original detector metadata for other recovery stages.
                original['temporal_support'] = True
            else:
                rows[k].append(candidate)
            total += 1
    return total
