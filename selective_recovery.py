"""Budgeted native-resolution search and reusable frozen appearance gallery."""
from collections import defaultdict, Counter
import json
from pathlib import Path
from time import perf_counter
from math import dist

import cv2
import numpy as np

from auto_paths import field_position
from camera_shift import frame_matrix
from terrain import inches, L, W, reliable_anchors


def center(box):
    x,y,u,v = box
    return ((x+u)/2,(y+v)/2)


def sample(rows, n):
    return [rows[i] for i in np.linspace(0,len(rows)-1,min(n,len(rows)),dtype=int)]


def search_windows(data, budget):
    """Spend pairs of tiles near the edges of the longest tracking gaps."""
    frames = data['frames']
    by_team = {str(t):{} for t in data['roster']}
    for k,f in enumerate(frames):
        for r in f['robots']:
            team = r['id'].split(':')[0]
            if team in by_team and r.get('field') and not r['id'].endswith(':None'):
                by_team[team][k] = center(r['box'])
    jobs = []
    for team, seen in by_team.items():
        keys = [-1,*seen,len(frames)]
        for a,b in zip(keys,keys[1:]):
            if b-a<4 or not seen:
                continue
            for edge,step in [(a,1),(b,-1)]:
                if edge not in seen:
                    continue
                pair = []
                for offset in (1,2):
                    k = edge+step*offset
                    x,y = seen[edge]
                    if a in seen and b in seen and b-a<=15:
                        x,y = np.array(seen[a])+(np.array(seen[b])-seen[a])*((k-a)/(b-a))
                    pair.append((k,float(x),float(y),team))
                jobs.append((b-a,pair))
    windows = []
    for _,pair in sorted(jobs,reverse=True):
        if len(windows)+2>budget:
            break
        if any(i==j and dist((x,y),(u,v))<110 for i,x,y,_ in pair for j,u,v,_ in windows):
            continue
        windows.extend(pair)
    return windows


class Models:
    def __init__(self, weights, device, appearance=None):
        import torch
        from torchvision.models import resnet18, ResNet18_Weights
        from ultralytics import YOLO
        self.device = device
        self.detector = YOLO(str(weights))
        self.crab = appearance is not None
        if self.crab:
            from torchvision.models import resnet34
            state = torch.load(appearance, map_location='cpu', weights_only=True)
            self.encoder = torch.nn.Sequential(*list(resnet34(weights=None).children())[:-2])
            self.encoder.load_state_dict({k[5:]:v for k,v in state.items() if k.startswith('body.')})
            self.encoder.eval().requires_grad_(False).to(device)
            return
        self.encoder = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.encoder.fc = torch.nn.Identity()
        self.encoder.avgpool = torch.nn.AdaptiveAvgPool2d((2,1))
        self.encoder.eval().requires_grad_(False).to(device)

    def detect(self, images, size=320):
        for i in range(0,len(images),8):
            results = self.detector.predict(images[i:i+8],imgsz=size,conf=.35,
                                            device=self.device,verbose=False,max_det=16)
            for r in results:
                yield r.boxes.data.cpu().tolist()

    def embed(self, crops):
        import torch
        out = []
        with torch.inference_mode():
            for i in range(0,len(crops),64):
                x = np.stack(crops[i:i+64])[:,:,:,::-1].astype(np.float32)/255
                x = (x-np.float32([.485,.456,.406]))/np.float32([.229,.224,.225])
                batch = torch.from_numpy(x).permute(0,3,1,2).to(self.device)
                if self.crab:
                    z = self.encoder(batch)
                    z = torch.cat((z.mean((2,3)),z.amax((2,3))),dim=1)
                else:
                    z = self.encoder(batch)
                out.extend(torch.nn.functional.normalize(z).cpu().numpy())
        return np.asarray(out)


def load_frames(folder,keys):
    from concurrent.futures import ThreadPoolExecutor
    def read(k):
        return k,cv2.imread(str(Path(folder)/f'f_{k:04d}.jpg'))
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i in range(0,len(keys),8):
            yield from pool.map(read,keys[i:i+8])


def extract(data, folder, model, budget=48, validate=False):
    """Use original f_XXXX.jpg files. Keep at most one crop per new box."""
    from consistent_ids import bumper_alliance
    colors = defaultdict(list)
    start = perf_counter()
    frames = data['frames']
    cal = data['calibration']
    matrix,_ = cv2.findHomography(np.array(cal['image_points'],float),
                                 np.array(cal['field_points'],float),cv2.RANSAC,3.)
    windows = search_windows(data,budget)
    names,unknown,requests = defaultdict(list),defaultdict(list),defaultdict(list)
    for k,f in enumerate(frames):
        for r in f['robots']:
            if not r['field'] or r['confidence']<.45 or r['id'].endswith(':None'):
                continue
            if r['id'].startswith('u'):
                unknown[r['id']].append((k,r))
            elif r['confidence']>=.72:
                names[r['id'].split(':')[0]].append((k,r))
    for team,rows in names.items():
        for k,r in sample(rows,16):
            requests[k].append(('gallery',team,r))
    for key,rows in unknown.items():
        if len(rows)>=3:
            for k,r in sample(rows,5):
                requests[k].append(('query',key,r))
    for k,x,y,team in windows:
        requests[k].append(('tile',team,(x,y)))
    crops,labels,tiles,origins,base = [],[],[],[],[]
    def add(kind,key,k,box,image):
        x,y,u,v = map(round,box)
        if kind!='gallery':
            side,share = bumper_alliance(image[max(y,0):v,max(x,0):u])
            if share>.85:
                colors[key].append(side)
        if model.crab:
            dx,dy = round(.06*(u-x)),round(.06*(v-y))
            x,y,u,v = x-dx,y-dy,u+dx,v+dy
        crop = image[max(y,0):v,max(x,0):u]
        if crop.size:
            labels.append((kind,key,k))
            if model.crab:
                side = max(crop.shape[:2])
                h,w = (max(1,round(128*n/side)) for n in crop.shape[:2])
                canvas = np.full((128,128,3),114,np.uint8)
                top,left = (128-h)//2,(128-w)//2
                canvas[top:top+h,left:left+w] = cv2.resize(crop,(w,h))
                crops.append(canvas)
            else:
                crops.append(cv2.resize(crop,(112,96)))
    for k,image in load_frames(folder,sorted(requests)):
        items = requests[k]
        if image is None or list(image.shape[1::-1])!=cal['image_size']:
            raise ValueError(f'Missing or incompatible frame {k}')
        for kind,key,r in items:
            if kind!='tile':
                add(kind,key,k,r['box'],image)
                continue
            x,y = r
            l = max(0,min(round(x)-160,image.shape[1]-320))
            t = max(0,min(round(y)-160,image.shape[0]-320))
            tiles.append(image[t:t+320,l:l+320].copy())
            origins.append((k,l,t,key,x,y))
            if validate and len(base)<32:
                a,b,c,d = cal['crop']
                base.append(image[b:d,a:c].copy())
    loaded = perf_counter()
    extra = []
    for tile,origin,boxes in zip(tiles,origins,model.detect(tiles)):
        k,l,t,team,x,y = origin
        existing = [center(r['box']) for r in frames[k]['robots'] if r['field']]
        for a,b,c,d,conf,_ in boxes:
            if min(a,b,320-c,320-d)<3 or min(c-a,d-b)<24:
                continue
            box = [l+a,t+b,l+c,t+d]
            pos = center(box)
            if dist(pos,(x,y))>95 or any(dist(pos,p)<42 for p in existing):
                continue
            field = field_position(box,frame_matrix(cal,matrix,k))
            if field is None:
                continue
            field[1] = max(0.,field[1]-1500/cal.get('field_inches',[L,W])[1])
            key = f'tile{len(extra)}'
            extra.append(dict(k=k,id=key,team=team,box=box,field=field,confidence=conf))
            add('tile',key,k,(a,b,c,d),tile)
    detected = perf_counter()
    vectors = model.embed(crops)
    encoded = perf_counter()
    stats = dict(tiles=len(tiles),crops=len(crops),new_boxes=len(extra),
                 read=loaded-start,detect=detected-loaded,encode=encoded-detected)
    if base:
        list(model.detect(base,960))
        stats['baseline_sample'] = (perf_counter()-encoded)/len(base)
    return labels,vectors,extra,stats,colors


def gallery_rows(labels, vectors):
    rows = defaultdict(list)
    for (kind,key,_),v in zip(labels,vectors):
        if kind=='gallery':
            rows[key].append(v)
    return {k:np.stack(v) for k,v in rows.items()}


def classify(query, gallery, history):
    """Vote with nearest examples per team. Opposite alliance colors may switch."""
    def similarity(rows):
        scores = np.asarray(query) @ rows.T
        return float(np.sort(scores,axis=1)[:,-3:].mean())
    ranking = []
    for team,examples in gallery.items():
        score = similarity(examples)
        if team in history:
            score += .25*max(0.,similarity(history[team])-score)
        ranking.append((score,team))
    if len(ranking)<2:
        return None,0.,0.
    ranking.sort(reverse=True)
    return ranking[0][1],ranking[0][0],ranking[0][0]-ranking[1][0]


def bumper_reads(run, roster):
    """Collect existing exact roster reads by original tracker ID."""
    if run is None or not all((run/f).is_file() for f in ('evidence.json','tracklets.json')):
        return None
    tracks = json.loads((run/'tracklets.json').read_text())['frames']
    votes = defaultdict(Counter)
    for r in json.loads((run/'evidence.json').read_text()):
        if r['kind']=='ocr' and r['confidence']>=.9 and r['text'] in roster:
            key = "u"+str(tracks[r['fi']]['robots'][r['ri']]['track'])
            votes[key][r['text']]+=1
    return votes


def recover(data, features, history, use_tiles=True, use_unknown=True, reads=None):
    """Return map estimates only. Never train the gallery on inferred labels."""
    from terrain import reconstruct, valid, clear
    labels,vectors,extra,_,colors = features
    frames = data['frames']
    fps = data['fps']
    gallery = gallery_rows(labels,vectors)
    queries = defaultdict(list)
    for (kind,key,_),v in zip(labels,vectors):
        if kind!='gallery':
            queries[key].append(v)
    anchors,occupied,groups = {},defaultdict(list),defaultdict(list)
    for t in data['tracks']:
        team = str(t['team'])
        anchors[team] = reliable_anchors(t['points'])[0]
        for p in anchors[team]:
            occupied[p['t']].append(inches(p))
    if use_unknown:
        for k,f in enumerate(frames):
            for r in f['robots']:
                if r['id'] in queries and r['field'] and r['confidence']>=.45:
                    groups[r['id']].append(dict(r,k=k))
    if use_tiles:
        for r in extra:
            groups[r['id']].append(r)
    alliances = {str(t):('blue' if i<3 else 'red') for i,t in enumerate(data['roster'])}
    seen = {team:{p['t'] for p in points} for team,points in anchors.items()}
    accepted = defaultdict(dict)
    disputed = defaultdict(set)
    for key,rows in sorted(groups.items(),key=lambda item:-len(item[1])):
        team,score,margin = classify(queries[key],gallery,history)
        tile = key.startswith('tile')
        votes = colors.get(key,[])
        side = votes[0] if votes and len(set(votes))==1 else None
        fallback = False
        if reads is not None and not tile and side and len(votes)>=3 and len(rows)>=5:
            # If the current gallery is missing a robot, require a strong prior
            # match plus both partners independently present in multiple frames.
            for candidate in seen:
                if candidate in gallery or candidate not in history or alliances[candidate]!=side:
                    continue
                partners = [t for t in seen if t!=candidate and alliances[t]==side]
                if len(partners)!=2:
                    continue
                support = sum(all(frames[r['k']]['t'] in seen[t] for t in partners) for r in rows)
                sim = np.asarray(queries[key]) @ history[candidate].T
                prior_score = float(np.sort(sim,axis=1)[:,-3:].mean())
                if support>=max(3,len(rows)*.35) and prior_score>=max(.815,score-.025):
                    team,score,fallback = candidate,prior_score,True
                    break
        if side and alliances.get(team)!=side:
            continue
        if team not in anchors or score<.64 or (not fallback and margin<(.018 if tile else .022)):
            continue
        if reads and any(n>=2 and other!=team for other,n in reads.get(key,{}).items()):
            if fallback:
                disputed[team].add(key)
            continue
        if tile and rows[0]['team']!=team:
            continue
        existing = {p['t']:p for p in anchors[team]}
        if not tile and sum(frames[r['k']]['t'] in existing for r in rows)>.1*len(rows):
            continue
        pieces = []
        for r in rows:
            k = r['k']
            t = frames[k]['t']
            p = dict(t=t,x=r['field'][0],y=r['field'][1],source_id=key,
                     confidence=r['confidence'],box=r['box'],appearance_score=round(score,4),prior_only=fallback)
            pos = inches(p)
            if (t in existing or t in accepted[team] or not valid(pos)
                    or any(dist(pos,z)<24 for z in occupied[t])):
                continue
            if (not pieces or t-pieces[-1][-1]['t']>1.5/fps
                    or dist(pos,inches(pieces[-1][-1]))>180/fps
                    or not clear(pos,inches(pieces[-1][-1]))):
                pieces.append([])
            pieces[-1].append(p)
        for piece in pieces:
            if not tile and len(piece)<3:
                continue
            # Require a nearby named endpoint, or a strong multi-frame match.
            evidence = False
            impossible = False
            for end,sign in [(piece[0],1),(piece[-1],-1)]:
                nearby = [(sign*(end['t']-t),p) for t,p in existing.items()
                          if 0<sign*(end['t']-t)<=1.]
                if nearby:
                    dt,p = min(nearby,key=lambda item:item[0])
                    d = dist(inches(end),inches(p))
                    evidence |= d<=140*dt+10
                    impossible |= d>180*dt+12
            if impossible or (not evidence and not fallback and (tile or margin<.045 or len(piece)<5)):
                continue
            for p in piece:
                accepted[team][p['t']] = p
                occupied[p['t']].append(inches(p))
    counts = defaultdict(int)
    for track in data['tracks']:
        team = str(track['team'])
        added = accepted[team]
        # Repeated conflicts on independent pieces call the missing identity
        # itself into question. Suppress all prior-only claims for that team.
        if len(disputed[team])>=2:
            added = {t:p for t,p in added.items() if not p['prior_only']}
        if not added:
            continue
        # Preserve earlier estimates outside gaps with new evidence.
        old = track['points']
        saved = {p['t']:p for p in old if p.get('estimated')}
        raw = anchors[team]
        for t in added:
            lo = max((p['t'] for p in raw if p['t']<t),default=-np.inf)
            hi = min((p['t'] for p in raw if p['t']>t),default=np.inf)
            saved = {s:p for s,p in saved.items() if not lo<s<hi}
        result = reconstruct(sorted(raw+list(added.values()),key=lambda p:p['t']),fps)
        for p in result:
            t = p['t']
            if t in added:
                method = 'high_res' if p['source_id'].startswith('tile') else 'appearance'
                p.update(estimated=True,method=method)
                counts[method]+=1
            elif p.get('estimated') and t not in saved:
                saved[t] = p
        track['points'] = sorted([p for p in result if not p.get('estimated') or p['t'] in added]
                                 +list(saved.values()),key=lambda p:p['t'])
    data['summary']['anonymous_estimates'] = sum(p.get('method')=='anonymous' for t in data['tracks'] for p in t['points'])
    data['summary']['selective'] = dict(counts,disputed_tracks=sum(map(len,disputed.values())))
    data['summary']['estimated_path_points'] = sum(bool(p.get('estimated')) for t in data['tracks'] for p in t['points'])
    return data


def read_history(folder, number, teams):
    """Only earlier qualifications. Keep the most recent gallery per team."""
    previous = {}
    files = sorted((int(f.stem[2:]),f) for f in folder.glob('qm*.npz')
                   if f.stem[2:].isdigit() and int(f.stem[2:])<number)
    for _,path in reversed(files):
        with np.load(path,allow_pickle=False) as archive:
            for team in teams:
                if team not in previous and team in archive.files:
                    previous[team] = archive[team]
        if len(previous)==len(teams):
            break
    return previous


def enhance(data, cfg, match, budget=48, appearance=None, root=Path('runs'), run=None, correct_missing=False):
    import re
    import torch
    start = perf_counter()
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    model = Models(cfg['weights'],device,appearance)
    history = {}
    key = re.fullmatch(r'([0-9]{4}[a-z0-9]+)_qm([0-9]+)',match)
    if key:
        directory = root/'appearance_gallery'/('crab_v2' if appearance else 'resnet18')/key[1]
        number = int(key[2])
        history = read_history(directory,number,data['roster'])
    features = extract(data,cfg['frames'],model,budget)
    recover(data,features,history,reads=bumper_reads(run,data["roster"]))
    current = gallery_rows(*features[:2])
    if correct_missing and history and appearance and run:
        from missing_identity import resolve
        from coverage_recovery import track_votes
        tracks = json.loads((run/'tracklets.json').read_text())['frames']
        evidence = json.loads((run/'evidence.json').read_text())
        votes = track_votes(tracks,evidence,data['roster'])
        for change in resolve(data,votes,current,history):
            # Quarantine the disputed gallery rather than propagate mislabeled examples.
            current.pop(change['original'],None)
    if key:
        directory.mkdir(parents=True,exist_ok=True)
        path = directory/f'qm{number}.npz'
        tmp = directory/f'qm{number}.tmp'
        with tmp.open('wb') as out:
            np.savez(out,**current)
        tmp.replace(path)
    data['summary']['selective'].update(features[3],prior_teams=len(history),
        model='crab_v2' if appearance else 'resnet18',seconds=perf_counter()-start)
    print('Selective recovery',data['summary']['selective'],flush=True)
