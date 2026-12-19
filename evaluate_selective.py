"""Chronological cached Glendale replay. Source files are read-only."""
import argparse
import csv
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
from compare_runs import compare_local
from selective_recovery import Models, bumper_reads, classify, extract, gallery_rows, recover
from terrain import upgrade


def raster(data, primary=False):
    grid = {f['t'] for f in data['frames']}
    return {(t['team'],p['t']) for t in data['tracks'] for p in t['points']
            if p['t'] in grid and (not primary or not p.get('estimated'))}


def snapshot(data):
    return {f['t']:dict(robots=[dict(track=r['id'],box=tuple(r['box']),
            team=r['id'].split(':')[0] if ':' in r['id'] else 'unknown')
            for r in f['robots']]) for f in data['frames']}


def evaluate(data, features, history, run):
    reads = bumper_reads(run,data["roster"])
    base = upgrade(data)
    labels,vectors,extra,stats,colors = features
    gallery = gallery_rows(labels,vectors)
    row = dict(total=len(data['frames'])*6,raw=len(raster(base,True)),base=len(raster(base)),**stats)
    # Hold out the latter half of high-confidence gallery examples as queries.
    for tag,prior in [('current',{}),('event',history)]:
        short = {k:v[:len(v)//2] for k,v in gallery.items() if len(v)>=8}
        tests = []
        for team,v in short.items():
            for query in np.array_split(gallery[team][len(v):],2):
                pred,s,m = classify(query,short,prior)
                tests.append((pred==team,s>=.64 and m>=.022))
        row[tag+'_tests'] = len(tests)
        row[tag+'_accepted'] = sum(ok for _,ok in tests)
        row[tag+'_correct'] = sum(hit and ok for hit,ok in tests)
    for tag,prior,tiles,unknown in [('gallery',history,False,True),('tiles_only',history,True,False),
                                     ('no_history',{},True,True),('both',history,True,True)]:
        version = recover(deepcopy(base),features,prior,tiles,unknown,reads)
        row[tag] = len(raster(version))
    stable = compare_local(snapshot(base),snapshot(version))
    assert not sum(v for k,v in stable.items() if k!='same')
    assert raster(base,True)==raster(version,True)
    row.update(prior_only=sum(bool(p.get('prior_only')) for t in version['tracks'] for p in t['points']),
               unchanged=stable['same'],lost=len(raster(base)-raster(version)),
               **{k:version['summary']['selective'].get(k,0) for k in ('appearance','high_res')})
    history.update(gallery)
    return row,version


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--budget',type=int,default=48)
    parser.add_argument('--appearance-weights',type=Path)
    parser.add_argument('--device',default='cpu')
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    (args.out/"gallery").mkdir()
    history = {}
    model = Models(args.root/'runs/temporal_multicamera_v1/weights/best.pt',args.device,args.appearance_weights)
    list(model.detect([np.zeros((320,320,3),np.uint8)]*8))
    model.embed([np.zeros((96,112,3),np.uint8)]*8)
    with (args.out/'replay.csv').open('x') as out:
        for m in [38,42,50,52,57,61,69]:
            print('starting',m,flush=True)
            name = f'2026cagle_qm{m}'
            data = json.loads((args.root/f'runs/{name}_retry2_map/paths.json').read_text())
            folder = args.root/f'matches/{name}'
            cfg = json.loads((folder/'match_config.json').read_text())
            assert cfg['t0']==data['auto_start_s'] and cfg['fps']==data['fps']
            features = extract(data,folder/'frames',model,args.budget)
            np.savez(args.out/"gallery"/f"qm{m}.npz",**gallery_rows(*features[:2]))
            stats,version = evaluate(data,features,history,args.root/f"runs/{name}_retry2_ids")
            row = dict(qm=m,**stats)
            print(row,flush=True)
            if m==38:
                writer = csv.DictWriter(out,row.keys(),lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            out.flush()
            (args.out/f'{m}.json').write_text(json.dumps(version))


if __name__=='__main__':
    main()
