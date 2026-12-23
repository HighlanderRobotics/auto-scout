"""Transfer a clicked field calibration across translated views of the same broadcast."""
import json
from pathlib import Path

import cv2
import numpy as np


def offset(reference, image, points):
    """Vote across distant field features so one moving robot can't set the shift."""
    votes = []
    h, w = reference.shape
    if image.shape != reference.shape:
        return None
    for x, y in np.rint(points).astype(int):
        if x < 55 or y < 40 or x+55 > w or y+40 > h:
            continue
        tile = reference[y-40:y+40, x-55:x+55]
        if tile.std() < 10:
            continue
        left, top = max(0, x-135), max(0, y-175)
        search = image[top:y+175, left:x+135]
        _, score, _, (u, v) = cv2.minMaxLoc(cv2.matchTemplate(search, tile, cv2.TM_CCOEFF_NORMED))
        if score >= .60:
            votes.append((left+u-x+55, top+v-y+40, x))
    if len(votes) < 4:
        return None
    votes = np.asarray(votes)
    xy = votes[:, :2]
    keep = np.linalg.norm(xy - np.median(xy, axis=0), axis=1) <= 8
    if keep.sum() < max(4, len(votes)*.6) or np.ptp(votes[keep, 2]) < .30*w:
        return None
    return np.median(xy[keep], axis=0)


def align(source, folder):
    cal = json.loads(source.read_text())
    frame = source.parent / "frames" / Path(cal.get("frame", "f_0000.jpg")).name
    if not frame.is_file():
        if "translations" in cal:
            raise ValueError("Select the original clicked camera, not a generated calibration.")
        return cal  # Standalone camera configuration without a reference image.
    ref = cv2.imread(str(frame), cv2.IMREAD_GRAYSCALE)
    if ref is None:
        raise ValueError("Could not load the reference camera frame.")
    points = np.asarray(cal["image_points"], dtype=float)
    samples = sorted((folder/"frames").glob("f_*.jpg"))[::25]
    shifts = []
    for path in samples:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is not None:
            move = offset(ref, image, points)
            if move is not None:
                shifts.append([int(path.stem[2:]), *move.tolist()])
    if len(shifts) < max(1, len(samples)*.5):
        raise ValueError("Camera alignment uncertain. Check this match manually.")
    # Ground the saved homography in the first aligned view. Subsequent translations
    # apply only to field projection, never to the detector boxes drawn on video.
    base = np.array(shifts[0][1:])
    cal["image_points"] = (points + base).tolist()
    cal["translations"] = [[i, x-base[0], y-base[1]] for i, x, y in shifts]
    cal["alignment"] = dict(reference=source.parent.name, offset=base.tolist(), sampled=len(samples))
    cal["name"] = folder.name + " aligned camera"
    cal["frame"] = f"f_{shifts[0][0]:04d}.jpg"
    cal["crop"][1] = max(0, int(cal["crop"][1]+min(t[2] for t in shifts)))
    return cal


def frame_matrix(calibration, matrix, index):
    shifts = calibration.get("translations")
    if not shifts:
        return matrix
    ticks, xs, ys = zip(*shifts)
    dx, dy = np.interp(index, ticks, xs), np.interp(index, ticks, ys)
    return matrix @ np.array([[1, 0, -dx], [0, 1, -dy], [0, 0, 1]])
