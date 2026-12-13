import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "app"))
import backend as B  # noqa: E402


class PlanJobTests(unittest.TestCase):
    BASE = {"match": "configs/identity_einstein_f1.json", "video": "einstein_final_1.mp4",
            "calibration": "configs/einstein_final1_camera_v2.json", "start": 5.5, "duration": 20}

    def plan(self, **kw):
        return B.plan_job({**self.BASE, **kw})

    @unittest.skipUnless((B.ROOT / "einstein_final_1.mp4").is_file(), "video not present")
    def test_full_run_has_four_steps(self):
        job = self.plan(name="unit_test_never_created_xyz")
        self.assertEqual([s["title"] for s in job.steps], ["Track robots and read bumpers", "Name every robot",
                                                           "Fill trench passes and short gaps", "Draw the 2D map"])
        self.assertIn("runs/unit_test_never_created_xyz_map", job.steps[-1]["cmd"])

    def test_bad_names_and_paths_rejected(self):
        for bad in ("", "../escape", "a b", "x" * 80):
            with self.assertRaises(ValueError):
                self.plan(name=bad)
        with self.assertRaises(ValueError):
            B.plan_job({**self.BASE, "name": "ok_name", "match": "../../etc/passwd"})

    @unittest.skipUnless((B.ROOT / "einstein_final_1.mp4").is_file(), "video not present")
    def test_existing_output_folder_refused(self):
        existing = next(m["name"] for m in B.list_maps())
        with self.assertRaises(ValueError):
            self.plan(name=existing[:-4] if existing.endswith("_map") else existing, reuse="")


class ShareZipTests(unittest.TestCase):
    def test_zip_contains_page_and_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = B.RUNS
            B.RUNS = Path(tmp)
            try:
                d = B.RUNS / "demo_map"
                d.mkdir()
                (d / "animation.html").write_text("<html></html>")
                (d / "team_boxes.mp4").write_bytes(b"0")
                (d / "secret.txt").write_text("no")
                z = B.make_share_zip("demo_map")
                names = zipfile.ZipFile(z).namelist()
                self.assertEqual(sorted(names), ["demo_map/animation.html", "demo_map/team_boxes.mp4"])
                with self.assertRaises(ValueError):
                    B.make_share_zip("../demo_map")
            finally:
                B.RUNS = old


if __name__ == "__main__":
    unittest.main()
