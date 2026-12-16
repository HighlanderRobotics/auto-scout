"""Filter field-camera detections and score opening positions on the 2026 field."""
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from camera_shift import frame_matrix
from field_calibration import HUB_FACE, L, W


def checked_starts(points, roster):
    """Optional first-frame bumper floor contacts in full-frame pixels."""
    if not isinstance(points, dict):
        raise ValueError("Choose starting points from the opening frame.")
    for team, pair in points.items():
        if (team not in roster or not isinstance(pair, list) or len(pair) != 2
                or any(type(v) not in (int, float) or not 0 <= v < size
                       for v, size in zip(pair, (1920, 1080)))):
            raise ValueError("Check the team numbers and starting points on the opening frame.")
    return points


def from_config(cfg):
    if not cfg.get("calibration") or not Path(cfg["calibration"]).is_file():
        return None
    from auto_paths import load_calibration
    cal, matrix = load_calibration(cfg["calibration"])
    if not np.allclose(cal.get("field_inches", [0, 0]), (L, W), atol=1):
        return None
    return FieldGuard(cal, matrix, cfg["fps"], cfg.get("start_pixels", {}))


class FieldGuard:
    def __init__(self, cal, matrix, fps, marks=None, opening=True):
        self.opening = opening
        self.cal, self.matrix, self.fps = cal, matrix, fps
        self.rejected = Counter()
        self.starts = {team: self.project(0, x, y) for team, (x, y) in (marks or {}).items()}

    @lru_cache(maxsize=16)
    def at(self, index):
        return frame_matrix(self.cal, self.matrix, index)

    def project(self, index, x, y):
        u, v, w = self.at(index) @ (x, y, 1)
        if abs(w) < 1e-8:
            return None
        return u / w * L / 100, v / w * W / 100

    def floor(self, index, box):
        return self.project(index, (box[0] + box[2]) / 2, box[3])

    def reason(self, index, box):
        point = self.floor(index, box)
        if point is None:
            return "projection"
        x, y = point
        # Allow for imperfect homography, bumper overhang and far-side occlusion.
        if not (-12 <= x <= L + 12 and -30 <= y <= W + 12):
            return "outside"
        if box[3] - box[1] > 2 * (box[2] - box[0]):
            return "upright"
        # Foreground heads can project onto the carpet. Measure the apparent
        # floor width locally, since a fixed pixel cutoff loses distant robots.
        if (y >= 155 and min(x, L-x) < 170
                and box[3]-box[1] >= .95 * (box[2]-box[0])):
            left = self.project(index, box[0], box[3])
            right = self.project(index, box[2], box[3])
            if left and right and 0 < abs(right[0] - left[0]) < 20:
                return "narrow_sideline"
        # G303 constrains the bumper, not the robot center or its lane.
        # A generous motion envelope quickly releases robots driving into auto.
        t = index / self.fps
        if self.opening and t < .6 and abs(min(x, L-x) - (HUB_FACE - 15)) > 65 + 180*t:
            return "opening"
        return None

    def start_score(self, index, box, team, side):
        t = index / self.fps
        if t >= 1.5:
            return 0.
        point = self.floor(index, box)
        if point is None:
            return 0.
        x, y = point
        depth = x if side == "blue" else L - x
        weight = 1 - t / 1.5
        if abs(depth - (HUB_FACE - 15)) > 65 + 180*t:
            return -10 * weight
        mark = self.starts.get(team)
        if mark is None or t >= 1:
            return 0.
        distance = np.hypot(x - mark[0], y - mark[1])
        # A click is soft evidence. Let bumper reads and later motion override it.
        return float((1-t) * np.clip(4 - distance / (6 + 24*t), -4, 4))

    def filter_result(self, result, index, crop):
        """Ultralytics postprocessing callback, before ByteTrack sees the boxes."""
        boxes = result.boxes
        if boxes is None or boxes.id is not None:
            return
        left, top = crop[:2]
        keep = []
        for i, (x, y, u, v) in enumerate(boxes.xyxy.cpu().tolist()):
            reason = self.reason(index, (x+left, y+top, u+left, v+top))
            if reason:
                self.rejected[reason] += 1
            else:
                keep.append(i)
        if len(keep) != len(boxes):
            result.boxes = boxes[keep]
