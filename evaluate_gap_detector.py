"""Run vA0 on unresolved map frames only and measure marginal coverage."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

from benchmark_crabbots import crab_model, MATCHES
from coverage_recovery import samples
from dense_detector import cache
from evaluate_coverage_recovery import read_extra
from evaluate_dense import replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root','weights','dense','selected','gallery','maps','out'):
        parser.add_argument(name,type=Path)
    parser.add_argument("--unfiltered", action="store_true",help="Match the original gap-selection baseline")
    parser.add_argument('--device',default='mps')
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    model = crab_model(args.weights,'vA0')
    with (args.out/'gaps.csv').open('x') as f:
        for i,q in enumerate(MATCHES):
            data = json.loads((args.maps/f'{q}.json').read_text())
            positions = samples(data)
            indices = [k for k in range(len(data['frames']))
                       if any(k not in positions.get(t,{}) for t in data['roster'])]
            folder = args.root/f'matches/2026cagle_qm{q}/frames'
            out = args.out/'extra'/str(q)
            start = perf_counter()
            cache(model,folder,out,data['calibration']['crop'],indices,args.device)
            elapsed = perf_counter()-start
            aux = read_extra(out)
            assert set(aux)==set(indices)
            boxes = read_extra(args.dense/str(q))
            for k,rows in aux.items():
                boxes[k].extend(rows)
            combined = args.out/'merged'/str(q)
            combined.mkdir(parents=True)
            (combined/'0000.json').write_text(json.dumps(boxes))
            row = replay(args.root/'runs',args.out/'merged',args.selected,args.gallery,args.out,q,unfiltered=args.unfiltered)
            row.update(extra_frames=len(indices),extra_s=round(elapsed,2),
                       prior_map=sum(map(len,positions.values())))
            if not i:
                writer=csv.DictWriter(f,row.keys(),lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(row,flush=True)


if __name__=='__main__':
    main()
