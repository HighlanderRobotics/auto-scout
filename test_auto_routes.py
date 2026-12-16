import json
import tempfile
import unittest
from pathlib import Path

import auto_routes as ar


def robot(team="1",side="blue",y=30):
    path=[]
    for i in range(100):
        x = 140 + min(120, 5*i, (99-i)*5)
        xx, yy = x/ar.L*100, y/ar.W*100
        path.append([i/5,xx if side=="blue" else 100-xx,yy if side=="blue" else 100-yy])
    return dict(team=team,alliance=side,path=path)


class Routes(unittest.TestCase):
    def test_rotation_and_zone_hysteresis(self):
        blue,red=[ar.classify(robot(side=s)) for s in ("blue","red")]
        self.assertEqual(blue["path"],red["path"])
        for row in (blue,red):
            self.assertEqual((row["route"],row["trips"],row["returns"]),("Out and back",1,1))
            self.assertEqual(row["exit_lane"],"Left trench")
            self.assertFalse(row["issues"])

    def test_gaps_and_no_teleop(self):
        bot=robot()
        bot["path"]=[p for i,p in enumerate(bot["path"]) if i!=4 and not 21<=i<=45]
        bot["path"].append([20,98,98])
        row=ar.classify(bot)
        self.assertEqual(len(row["path"]),100)
        self.assertIsNone(row["path"][25])
        self.assertEqual(row["path"][4],(160,30))
        self.assertIn("Gap over 3 s",row["issues"])
        ar.group([row])
        self.assertEqual(row["pattern"],"Review")

    def test_repeats_and_separate_lanes(self):
        rows=[ar.classify(robot(y=y)) for y in (34,28,26,290)]
        ar.group(rows)
        self.assertEqual([x["pattern"] for x in rows],["P1","P1","P1","P2"])
        self.assertEqual([x["representative"] for x in rows],[False,True,False,True])

    def test_empty_and_spike(self):
        bot=robot()
        bot["path"][2][1]=90
        self.assertEqual(ar.classify(bot)["observed_pct"],99)
        bot["path"]=[]
        self.assertEqual(ar.classify(bot)["route"],"No path")

    def test_deduplicate_and_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for label in ("qm2","qm2_retry1","qm12b"):
                folder=root/f"2026cagle_{label}_scout"
                folder.mkdir()
                (folder/"report.json").write_text(json.dumps(dict(robots=[robot(str(n+1)) for n in range(6)])))
            rows=ar.library(root)
            self.assertEqual(len(rows),12)
            self.assertEqual([x["match"] for x in rows[:2]],["QM2","QM12"])
            ar.export(rows,root)
            self.assertNotIn("ROUTE_DATA",(root/"index.html").read_text())
