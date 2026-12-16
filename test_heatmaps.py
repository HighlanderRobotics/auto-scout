import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from heatmaps import page, samples, snapshot


class Heatmaps(unittest.TestCase):
    def test_tick_weight_and_detour(self):
        points = [dict(x=45,y=60,t=t,estimated=hidden,bridged=recovered)
                  for t,hidden,recovered in [(0,False,False),(.2,True,False),(.23,True,False),
                                              (.4,False,True),(.42,True,False),(.8,False,False)]]
        rows = samples(points,5,.8)
        self.assertEqual(len(rows),5)
        self.assertEqual([r[3] for r in rows if r[4]],[0,2,1])
        self.assertAlmostEqual(sum(r[4] for r in rows),.6)

    def test_retry_and_new_maps(self):
        with TemporaryDirectory() as tmp:
            runs = Path(tmp)/'runs'
            def write(key,duration=163):
                folder = runs/(key+'_map')
                folder.mkdir(parents=True)
                p = folder/'paths.json'
                p.write_text(json.dumps(dict(duration=duration,fps=5,tracks=[
                    dict(id='1',points=[dict(t=1,x=10,y=20),dict(t=2,x=12,y=20)])],
                    summary={},identity_mode="team",roster=list("123456"))))
                return p
            write('2026cagle_qm10')
            first=json.loads(snapshot(runs))
            self.assertIsNone(snapshot(runs,previous=first['revision']))
            write('2026cagle_qm2')
            write('2026cagle_qm10_retry1',160)
            write('2026cancmp_sf7m1')
            write('2026cagle_qm2_retry2').write_text('{')
            updated=json.loads(snapshot(runs,'2026cagle',first['revision']))
            self.assertEqual([m['match'] for m in updated['runs']],['QM2','QM10'])
            self.assertEqual(updated['runs'][1]['duration'],160)
            row=updated['runs'][0]
            self.assertEqual(len(row['paths']['1']),6)
            self.assertEqual(row['paths']['2'],[])
            self.assertEqual(row['paths']['1'][1][3],2)
            self.assertNotIn('__OCCUPANCY__',page(snapshot(runs)))

    def test_no_time_outside_recording(self):
        points=[dict(t=t,x=50,y=30) for t in (-1,0,.2,.4,.6)]
        self.assertAlmostEqual(sum(p[-1] for p in samples(points,5,.5)),.5)
