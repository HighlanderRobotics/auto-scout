"""Compare one-to-one assignments on exactly the same withheld main-camera reads."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from benchmark_crabbots import MATCHES
from identity_benchmark import crosscheck,readable
from parallax_audit import load_features
from parallax_relabel import holdout
from separate_tracks import separate
from velocity_bridge import refine


def evaluate(data,items,seconds,velocity=False):
    refs = readable(data,items)
    before,after = Counter(),Counter()
    def observe(revised,hidden):
        before.update(crosscheck(revised,refs,hidden))
        (refine if velocity else separate)(revised)
        after.update(crosscheck(revised,refs,hidden))
    holdout(data,items,seconds=seconds,observe=observe,visual=True)
    assert before['visible']==after['visible']==sum(map(len,refs.values()))
    return dict(seconds=seconds,reads=before['visible'],wrong_before=before['wrong'],
                wrong_after=after['wrong'],miss_before=before['missed'],miss_after=after['missed'])


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ('maps','features','main','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--velocity',action='store_true')
    args = p.parse_args()
    with args.out.open('x') as f:
        for q in MATCHES:
            data = json.loads((args.maps/f'{q}.json').read_text())
            items = list(load_features(args.features/str(q),args.main/str(q)))
            for seconds in (1,5):
                row = dict(qm=q,**evaluate(data,items,seconds,args.velocity))
                if q==MATCHES[0] and seconds==1:
                    writer = csv.DictWriter(f,row,lineterminator='\n')
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                print(row,flush=True)
