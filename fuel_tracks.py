"""Track visible fuel across a calibrated 2026 wide shot. Launch and score links are estimates."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import time
from urllib.parse import quote

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from auto_paths import load_calibration
from field_calibration import HUB_FACE, HUB, L
from scout_match import ffmpeg
import field_fuel as field
from fuel_links import enrich

FPS = 30
TOP = field.TOP
GRAVITY = 1.05  # approximate vertical acceleration in 1080p pixels per sample squared


def geometry(path):
    cal, matrix = load_calibration(path)
    inv = np.linalg.inv(matrix)
    def project(x,y):
        u,v,w = inv @ [x,y,1]
        return u/w*1920/cal["image_size"][0], v/w*1080/cal["image_size"][1]
    mid = 100*(HUB_FACE+HUB/2)/L
    hubs = {}
    for side,x in (("blue",mid),("red",100-mid)):
        u,v = project(x,50)
        width = abs(project(x+2350/L,50)[0]-project(x-2350/L,50)[0])
        hubs[side] = [round(u),round(v-1.55*width),round(.8*width)]
    bottom = min(570,round(project(50,0)[1]+45))
    if bottom < TOP+100 or any(not (0<x<1920 and TOP<y<bottom and 30<r<180)
                                for x,y,r in hubs.values()):
        raise ValueError("Check the full-field camera calibration before tracking fuel.")
    return hubs, bottom


def candidates(crop):
    mask = cv2.inRange(cv2.cvtColor(crop,cv2.COLOR_BGR2HSV),(17,95,110),(40,255,255))
    stats = cv2.connectedComponentsWithStats(mask)[2][1:]
    return [(x+w/2, TOP+y+h/2, area) for x,y,w,h,area in stats.tolist()
            if 36<=area<=500 and 7<=w<=32 and 6<=h<=30 and .48<w/h<2.15 and area>=.4*w*h]


def forecast(points, frame):
    t,x,y,_ = points[-1]
    if len(points)==1:
        return x,y
    t0,u,v,_ = points[-min(4,len(points))]
    dt,age = frame-t,t-t0
    return (x+(x-u)*dt/age, y+(y-v)*dt/age+.5*GRAVITY*dt*(dt+age))


def link(active, detections, frame):
    """One detection per track. A private skip option prevents forced matches."""
    used = set()
    if active and detections:
        n = len(detections)
        costs = np.ones((len(active),n+len(active)))
        for i,track in enumerate(active):
            x,y = forecast(track,frame)
            t,_,_,area = track[-1]
            gate = 36 if len(track)==1 else 9+6*(frame-t-1)
            for j,(u,v,size) in enumerate(detections):
                costs[i,j] = math.hypot(x-u,y-v)/gate+.16*abs(math.log(size/area))
        rows,cols = linear_sum_assignment(costs)
        for i,j in zip(rows,cols):
            if j<n and costs[i,j]<1:
                active[i].append((frame,*detections[j]))
                used.add(j)
    active.extend([[(frame,*d)] for j,d in enumerate(detections) if j not in used])


def flight(points,hubs,bottom):
    if len(points)<6:
        return None
    t,x,y,_ = np.asarray(points).T
    t = t-t[0]
    if t[-1]<6 or len(t)<.62*(t[-1]+1) or min(y)>bottom-65 or np.ptp(y)<36:
        return None
    vx,x0 = np.polyfit(t,x,1)
    acc,vy,y0 = np.polyfit(t,y,2)
    error = np.sqrt(np.mean((x-x0-t*vx)**2+(y-y0-vy*t-acc*t*t)**2))
    if not .06<acc<1.45 or error>7:
        return None
    # A descending observation near the opening is only an approach.
    near = []
    for side,(cx,cy,r) in hubs.items():
        for i,(_,u,v,_) in enumerate(points):
            if abs(u-cx)<=r and cy-45<=v<=cy+35 and vy+2*acc*t[i]>3:
                near.append((math.hypot(u-cx,v-cy),side,points[i][0]))
    _,side,at = min(near,default=(0,None,None))
    return dict(start=points[0][0],end=points[-1][0],side=side,approach=at,
                fit_error_px=round(float(error),2),points=[p[:3] for p in points])


def track(stream,hubs,bottom):
    active,flights = [],[]
    def finish(items):
        for pts in items:
            f = flight(pts,hubs,bottom)
            if f:
                flights.append(f)
    count = 0
    for frame,dets in enumerate(stream):
        count += 1
        link(active,dets,frame)
        def expired(p):
            return frame-p[-1][0]>=(1 if len(p)==1 else 3) or frame-p[0][0]>=48
        finish(p for p in active if expired(p))
        active = [p for p in active if not expired(p)]
    finish(active)
    return count,sorted(flights,key=lambda f:f["start"])


def frames(video,start,duration,bottom):
    size = 1920*(bottom-TOP)*3
    cmd = [ffmpeg(),"-nostdin","-v","error","-ss",str(start),"-i",str(video),"-t",str(duration),
           "-vf",f"fps={FPS},scale=1920:1080,crop=1920:{bottom-TOP}:0:{TOP}:exact=1",
           "-pix_fmt","bgr24","-f","rawvideo","pipe:1"]
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as proc:
        n = 0
        while True:
            buf = proc.stdout.read(size)
            if not buf:
                break
            if len(buf)!=size:
                raise ValueError("Incomplete video frame")
            if n%300==0:
                print(f"Fuel tracking {n/FPS:.0f} / {duration:g} s",flush=True)
            yield field.detect(np.frombuffer(buf,np.uint8).reshape(-1,1920,3))
            n += 1
        if proc.wait() or n<.97*duration*FPS:
            raise ValueError("Could not decode the requested match interval.")


def publish(data,match,out):
    meta = json.loads((match/"match.json").read_text())
    data = dict(data,title=meta.get("title") or match.name,
                video=quote(os.path.relpath(match/"video.mp4",out).replace(os.sep,"/")))
    out.mkdir(parents=True,exist_ok=True)
    payload = json.dumps(data,separators=(",",":")).replace("<","\\u003c")
    template = Path(__file__).with_suffix(".html").read_text()
    for name,body in [("flights.json",payload),("index.html",template.replace("__FLIGHTS__",payload))]:
        temp = out/(name+".tmp")
        temp.write_text(body)
        temp.replace(out/name)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("match",type=Path)
    p.add_argument("--ocr", type=Path, help="Optional fuel counter file with matching broadcast ID")
    p.add_argument("--duration",type=float,default=163)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    started = time.monotonic()
    meta = json.loads((args.match/"match.json").read_text())
    video = args.match/"video.mp4"
    start = float(meta["auto_start"])
    if not 0<args.duration<=165 or start<0 or not video.is_file():
        p.error("Use a prepared match with its original video and a duration of 1–165 seconds.")
    hubs,bottom = geometry(args.match/"calibration.json")
    print(hubs,bottom,flush=True)
    cv2.setNumThreads(1)
    cal,matrix = load_calibration(args.match/"calibration.json")
    data = field.analyze(frames(video,start,args.duration,field.BOTTOM), cal, matrix, hubs, bottom,
                         FPS,meta.get("fps",5),args.duration,flight)
    data["start"] = start
    field.reconnect(data)
    enrich(data,args.match,args.ocr)
    flights = data["flights"]
    publish(data,args.match,args.out)
    print(len(flights),"flights",sum(f["side"] is not None for f in flights),"approaches",
          round(time.monotonic()-started,1),"seconds",flush=True)


if __name__=="__main__":
    main()
