"""Full-field fuel candidates in normalized 1920x1080 video pixels."""
import math
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

TOP = 142
BOTTOM = 850


def peaks(mask, x, y):
    """Separate touching balls by the locally thickest parts of the yellow mask."""
    depth = cv2.distanceTransform(cv2.copyMakeBorder(mask,1,1,1,1,cv2.BORDER_CONSTANT),cv2.DIST_L2,5)
    maxima = ((depth >= cv2.dilate(depth,np.ones((9,9),np.uint8))) & (depth>=4.0) & (depth<15))
    centers = cv2.connectedComponentsWithStats(maxima.astype(np.uint8))[3][1:]
    kept = []
    for u,v in sorted(centers,key=lambda p:-depth[round(p[1]),round(p[0])]):
        radius = float(depth[round(v),round(u)])
        if all(math.hypot(u-a,v-b) > max(9,.85*(radius+r)) for a,b,r in kept):
            kept.append((u,v,radius))
    return [(round(x+u-1),round(y+v-1),round(math.pi*r*r)) for u,v,r in kept]


def detect(crop):
    hsv = cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv,(17,95,110),(40,255,255))
    contours = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    points = []
    for contour in contours:
        x,y,w,h = cv2.boundingRect(contour)
        if w<7 or h<6:
            continue
        area = cv2.contourArea(contour)+.5*cv2.arcLength(contour,True)
        if area<36:
            continue
        if (w>27 or h>26 or area>430) and area>=105:
            points.extend(peaks(mask[y:y+h,x:x+w],x,y+TOP))
        elif .48<w/h<2.15 and area>=.4*w*h:
            points.append((x+w//2, TOP+y+h//2, round(area)))
    return sorted(points)


def offsets(cal, count, fps, robot_fps):
    shifts = cal.get("translations") or [[0,0,0]]
    ticks,x,y = np.array(shifts).T
    times = np.arange(count)*robot_fps/fps
    return np.rint(np.column_stack([np.interp(times,ticks,v)*scale
                    for v,scale in zip((x,y),[1920/cal["image_size"][0],1080/cal["image_size"][1]])])).astype(int).tolist()


def carpet(matrix, cal):
    inv = np.diag([1920/cal["image_size"][0],1080/cal["image_size"][1],1]) @ np.linalg.inv(matrix)
    corners = cv2.perspectiveTransform(np.float64([[[0,0],[100,0],[100,100],[0,100]]]),inv)[0]
    mask = np.zeros((1080,1920),np.uint8)
    cv2.fillConvexPoly(mask,np.int32(corners),1)
    return cv2.dilate(mask,np.ones((21,21),np.uint8))


def associate(active, detections, frame, far):
    """Joint assignment for stationary, rolling and airborne detections."""
    if not active or not detections:
        active.extend([[(frame,*d)] for d in detections])
        return
    estimates = []
    for pts in active:
        t,x,y,size = pts[-1]
        dt = frame-t
        if len(pts)==1:
            gate = 36 if y<far+55 else 23
        else:
            prev,u,v,_ = pts[-min(len(pts),4)]
            age = t-prev
            speed = math.hypot(x-u,y-v)/age
            gate = min(14,6+speed*.55)+5*(dt-1)
            x += (x-u)*dt/age
            y += (y-v)*dt/age + (.525*dt*(dt+age) if y<far+25 and speed>2 else 0)
        estimates.append((x,y,size,gate))
    x,y,area,gate = np.array(estimates,dtype=float).T
    u,v,size = np.array(detections,dtype=float).T
    n,m = len(active),len(detections)
    cost = np.full((n,m+n),1.)
    distance = (x[:,None]-u)**2 + (y[:,None]-v)**2
    a,b = np.nonzero(distance < gate[:,None]**2)
    cost[a,b] = np.sqrt(distance[a,b])/gate[a]+.17*np.abs(np.log(area[a]/size[b]))
    rows,cols = linear_sum_assignment(cost)
    used = set()
    for i,j in zip(rows,cols):
        if j<m and cost[i,j]<1:
            active[i].append((frame,*detections[j]))
            used.add(j)
    active.extend([[(frame,*d)] for j,d in enumerate(detections) if j not in used])


def field_tracks(stream,mask,shifts,bottom):
    """Yield complete track fragments. Coordinates are camera-stabilized."""
    active = []
    for i,items in enumerate(stream):
        dx,dy = shifts[i]
        valid = []
        for x,y,size in items:
            u,v = x-dx,y-dy
            if not (0<=v<1080 and 0<=u<1920):
                continue
            if v>=bottom-45 and not mask[v,u]:
                continue
            if v>=bottom-45 and not 54<=size<=650:
                continue
            valid.append((u,v,size))
        associate(active,valid,i,bottom-45)
        keep = []
        for pts in active:
            if i-pts[-1][0] >= (1 if len(pts)<2 else 3):
                if len(pts)>=3:
                    yield pts
            else:
                keep.append(pts)
        active = keep
    yield from (pts for pts in active if len(pts)>=3)


def arcs(pts, bottom, hubs, fit):
    """Fit only the flying part of a track that may also contain a roll or bounce."""
    start = None
    for i in range(len(pts)+1):
        if i<len(pts) and pts[i][2]<bottom:
            if start is None:
                start = i
            continue
        if start is None:
            continue
        section = pts[start:i]
        start = None
        if len(section)<6 or min(p[2] for p in section)>bottom-65:
            continue
        # Limit each fit to a single flight. Try shorter pieces if it bounced.
        while len(section)>=6:
            pick = None
            for length in range(min(48,len(section)),5,-4):
                pick = fit(section[:length],hubs,bottom)
                if pick:
                    break
            if pick:
                yield pick
                section = section[length:]
            else:
                section = section[4:]


def compress(pts,shifts):
    """Run-length encode identical consecutive measured positions. No gap filling."""
    spans = []
    for frame,x,y,_ in pts:
        dx,dy = shifts[frame]
        u,v = x+dx,y+dy
        if spans and frame==spans[-1][1]+1 and u==spans[-1][2] and v==spans[-1][3]:
            spans[-1][1] = frame
        else:
            spans.append([frame,frame,u,v])
    return spans


def analyze(stream, cal, matrix, hubs, bottom, fps, robot_fps, duration, fit):
    # Camera motion is removed before assignment and restored for the video overlay.
    shifts = offsets(cal,math.ceil(duration*fps)+2,fps,robot_fps)
    mask = carpet(matrix,cal)
    tracks, flights = [], []
    count = 0
    def counted():
        nonlocal count
        for detections in stream:
            count += 1
            yield detections
    for pts in field_tracks(counted(),mask,shifts,bottom):
        floor = any(mask[y,x] for _,x,y,_ in pts)
        if not floor and max(math.hypot(x-pts[0][1],y-pts[0][2]) for _,x,y,_ in pts)<22:
            continue
        key = len(tracks)+1
        tracks.append(dict(id=key, spans=compress(pts,shifts)))
        for f in arcs(pts,bottom,hubs,fit):
            f["track"] = key
            f["points"] = [[t,x+shifts[t][0],y+shifts[t][1]] for t,x,y in f["points"]]
            flights.append(f)
    return dict(fps=fps,frames=count,hubs=hubs,shifts=shifts[:count],tracks=tracks,
                flights=sorted(flights,key=lambda f:f["start"]))


def reconnect(data):
    """Join only mutual, unambiguous floor continuations. Never add unseen points."""
    tracks, shifts = data["tracks"], data["shifts"]
    flights = {f["track"] for f in data["flights"]}
    starts = {}
    for tr in tracks:
        if tr["id"] not in flights:
            starts.setdefault(tr["spans"][0][0],[]).append(tr)
    outgoing, incoming = {}, {}
    def endpoint(tr, reverse):
        points = tr["spans"]
        a,b,x,y = points[-1 if reverse else 0]
        frame = b if reverse else a
        other = points[-min(len(points),4) if reverse else min(len(points),4)-1]
        t = other[0 if reverse else 1]
        x,y = x-shifts[frame][0],y-shifts[frame][1]
        dt = frame-t or 1
        return frame,x,y,(x-other[2]+shifts[t][0])/dt,(y-other[3]+shifts[t][1])/dt
    for tr in tracks:
        k = tr["id"]
        if k in flights:
            continue
        t,x,y,vx,vy = endpoint(tr,True)
        if y<min(h[1] for h in data["hubs"].values())+40:
            continue
        stationary = math.hypot(vx,vy)<1
        for dt in range(1,16 if stationary else 7):
            for nxt in starts.get(t+dt,[]):
                _,u,v,ux,uy = endpoint(nxt,False)
                if stationary:
                    if math.hypot(ux,uy)>1.5:
                        continue
                    err = math.hypot(x-u,y-v)
                else:
                    err = max(math.hypot(x+dt*vx-u,y+dt*vy-v), math.hypot(u-dt*ux-x,v-dt*uy-y))
                if err>(5 if stationary else 9):
                    continue
                j = nxt["id"]
                outgoing.setdefault(k,[]).append(j)
                incoming.setdefault(j,[]).append(k)
    by_id = {tr["id"]:tr for tr in tracks}
    joined = set()
    for tr in sorted(tracks,key=lambda r:r["spans"][0][0]):
        k = tr["id"]
        if k in joined:
            continue
        while len(outgoing.get(k,()))==1:
            j = outgoing[k][0]
            if len(incoming[j])!=1:
                break
            tr["spans"].extend(by_id[j]["spans"])
            joined.add(j)
            k = j
    data["tracks"] = [tr for tr in tracks if tr["id"] not in joined]
    data["rejoined"] = len(joined)
