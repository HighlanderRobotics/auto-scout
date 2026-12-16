import unittest

import terrain as t
from auto_routes import classify


def point(sec, x, y):
    return dict(t=sec,x=x*100/t.L,y=y*100/t.W,source_id="test")


class TerrainTests(unittest.TestCase):
    def test_full_match_replaces_old_bridge(self):
        raw = [point(120,125,155),point(122,240,155)]
        track = dict(points=[raw[0],dict(point(121,180,155),estimated=True),raw[1]])
        data = dict(tracks=[track],fps=5,identity_mode="team",summary={})
        t.upgrade(data)
        pts = track["points"]
        self.assertEqual(raw,[p for p in pts if not p.get("estimated")])
        self.assertTrue(len(pts)>10)
        self.assertTrue(all(p["method"]=="detour" for p in pts[1:-1]))
        self.assertTrue(all(t.clear(t.inches(a),t.inches(b)) for a,b in zip(pts,pts[1:])))
        self.assertEqual(t.upgrade(data)["tracks"][0]["points"],pts)

    def test_bounds(self):
        for a,b,dt in [((100,100),(250,100),.4),((180,150),(230,150),1),
                       ((100,100),(150,100),5.2),((0,0),(100,100),1)]:
            self.assertFalse(t.plan(a,b,dt))
        self.assertGreater(t.cost((140,90),(230,90)),t.cost((140,30),(230,30)))
        self.assertFalse(t.valid((25,170)))
        self.assertFalse(t.valid((t.L-25,t.W-170)))
        self.assertTrue(t.plan((t.L-125,155),(t.L-240,155),2))
        self.assertEqual(t.reconstruct([point(10,80,80)],5),[point(10,80,80)])

    def test_sequence(self):
        coords = [(140,290),(165,290),(190,290),(218,290),(235,280),(245,259),
                  (245,232),(225,220),(198,220),(175,220),(150,220),(125,220)]
        coords += [(105,220)]*10+[(105,y) for y in range(200,79,-20)]
        coords += [(80,82),(55,82)]+[(40,82)]*10
        timeline = dict(auto_start=10,seconds=[
            dict(t=10+i,blue_score=5 if i>=4 else 0,red_score=0) for i in range(10)])
        def bot(side,coords):
            pts = [point(i/5,x,y) for i,(x,y) in enumerate(coords)]
            return dict(team='1',alliance=side,path=[
                [p["t"],p["x"],p["y"]] if side=="blue" else [p["t"],100-p["x"],100-p["y"]] for p in pts])
        blue = bot("blue",coords)
        self.assertEqual(classify(blue,timeline)["sequence"],"Near trench + Dip + Near bump + Shoot? + Depot")
        red = classify(bot("red",coords),timeline)
        self.assertEqual(red["sequence"],"Far trench + Dip + Far bump + Depot")
        self.assertEqual(red["standard_sequence"],classify(blue)["standard_sequence"])
        self.assertNotIn("Shoot?",classify(bot("blue",[(105,220)]*100),timeline)["sequence"])
        del blue["path"][1:3]
        self.assertEqual(classify(blue)["actions"][0]["evidence"],"estimated crossing")
