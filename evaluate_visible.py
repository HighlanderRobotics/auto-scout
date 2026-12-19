"""Second Glendale spot check, with one auto and one teleop frame per replay."""
import argparse
import csv
import json
import sys
from pathlib import Path

from benchmark_crabbots import MATCHES
from coverage_recovery import observations
from evaluate_coverage_recovery import read_extra
from coverage_recovery import direct
from score_crabbots import visible_hits


def evaluate(root, dense):
    marks = json.loads((Path(__file__).parent/'results/glendale_visible_extra.json').read_text())
    for i,q in enumerate(MATCHES):
        key = f'2026cagle_qm{q}_retry2'
        data = json.loads((root/f'{key}_map/paths.json').read_text())
        tracks = json.loads((root/f'{key}_ids/tracklets.json').read_text())['frames']
        evidence = json.loads((root/f'{key}_ids/evidence.json').read_text())
        extra = read_extra(dense/str(q))
        if set(extra)!=set(range(815)):
            raise ValueError('Incomplete detector cache')
        for name,aux in [('local',None),('both',extra)]:
            boxes = list(observations(data,tracks,aux,evidence))
            for k,points in zip([35+i*7,230+i*53],marks[str(q)]):
                chosen = direct(boxes,k)
                yield q,k,name,len(points),len(chosen),visible_hits(points,chosen)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dense',type=Path)
    args=p.parse_args()
    writer=csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow(['qm','frame','model','visible','candidates','hits'])
    for row in evaluate(args.root,args.dense):
        writer.writerow(row)
        sys.stdout.flush()
