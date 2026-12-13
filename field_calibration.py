"""Camera calibration from clicked REBUILT floor landmarks (manual 5.2-5.5 geometry).

Field coordinates are inches: x from the blue alliance wall (0) to the red wall (651.2), y from the far
guardrail (0) to the near guardrail (317.7). Hubs are 47 in square, centered across the width, with
their alliance-side face 158.6 in from the wall; 73 x 44.4 in bumps sit beside each hub; trenches run
from the bumps to the guardrails. Saved calibrations use field percent, like configs/*camera*.json.

  .venv/bin/python field_calibration.py fit --image frame.jpg --points clicks.json --out cal.json
clicks.json: {"blue_hub_near_left": [x, y], ...} in full-frame pixels (keys from LANDMARKS).
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

L, W = 651.2, 317.7
HUB = 47.0
HUB_FACE = 158.6
BUMP_W, BUMP_D = 73.0, 44.4
HUB_NEAR_Y = W / 2 + HUB / 2           # 182.35
BUMP_NEAR_Y = HUB_NEAR_Y + BUMP_W      # 255.35
BUMP_FAR_Y = W / 2 - HUB / 2 - BUMP_W  # 62.35
HUB_CX = {"blue": HUB_FACE + HUB / 2, "red": L - HUB_FACE - HUB / 2}

# key, label, (x, y) inches, how to find it in the broadcast view. Order = suggested click order.
LANDMARKS = [
    ("blue_hub_near_left", "Blue hub: front corner, wall side", (HUB_FACE, HUB_NEAR_Y),
     "Where the blue hub's camera-facing side meets the floor, on the corner nearer the blue wall."),
    ("blue_hub_near_right", "Blue hub: front corner, center side", (HUB_FACE + HUB, HUB_NEAR_Y),
     "Same front edge of the blue hub, on the corner nearer the center line."),
    ("red_hub_near_left", "Red hub: front corner, center side", (L - HUB_FACE - HUB, HUB_NEAR_Y),
     "Where the red hub's camera-facing side meets the floor, on the corner nearer the center line."),
    ("red_hub_near_right", "Red hub: front corner, wall side", (L - HUB_FACE, HUB_NEAR_Y),
     "Same front edge of the red hub, on the corner nearer the red wall."),
    ("center_far", "Center line at the far wall", (L / 2, 0.0),
     "Where the white center line meets the far guardrail."),
    ("blue_bump_near_right", "Blue near bump: front corner, center side", (HUB_CX["blue"] + BUMP_D / 2, BUMP_NEAR_Y),
     "Floor corner of the blue bump closest to the camera, on the center-line side."),
    ("red_bump_near_left", "Red near bump: front corner, center side", (HUB_CX["red"] - BUMP_D / 2, BUMP_NEAR_Y),
     "Floor corner of the red bump closest to the camera, on the center-line side."),
    ("blue_bump_near_left", "Blue near bump: front corner, wall side (optional)", (HUB_CX["blue"] - BUMP_D / 2, BUMP_NEAR_Y),
     "Floor corner of the blue bump closest to the camera, on the blue-wall side."),
    ("red_bump_near_right", "Red near bump: front corner, wall side (optional)", (HUB_CX["red"] + BUMP_D / 2, BUMP_NEAR_Y),
     "Floor corner of the red bump closest to the camera, on the red-wall side."),
    ("blue_far_corner", "Far corner at the blue wall (optional)", (0.0, 0.0),
     "Where the far guardrail meets the blue alliance wall."),
    ("red_far_corner", "Far corner at the red wall (optional)", (L, 0.0),
     "Where the far guardrail meets the red alliance wall."),
]
LANDMARK_BY_KEY = {k: (label, xy, hint) for k, label, xy, hint in LANDMARKS}


def to_pct(xy):
    return [xy[0] / L * 100, xy[1] / W * 100]


def fit(points):
    """points: {key: [px, py]} (4+). Returns (H image->field %, residual inches per key)."""
    keys = [k for k in points if k in LANDMARK_BY_KEY]
    if len(keys) < 4:
        raise ValueError("Click at least 4 landmarks (7 or more is better).")
    img = np.array([points[k] for k in keys], float)
    fld = np.array([to_pct(LANDMARK_BY_KEY[k][1]) for k in keys], float)
    H, _ = cv2.findHomography(img, fld, 0)
    if H is None:
        raise ValueError("Those points do not fit a camera view; check for a misplaced click.")
    proj = cv2.perspectiveTransform(img[None], H)[0]
    err = np.hypot((proj[:, 0] - fld[:, 0]) * L / 100, (proj[:, 1] - fld[:, 1]) * W / 100)
    return H, {k: round(float(e), 1) for k, e in zip(keys, err)}


def project_to_image(H, x_in, y_in):
    q = cv2.perspectiveTransform(np.array([[[x_in / L * 100, y_in / W * 100]]], float), np.linalg.inv(H))[0, 0]
    return float(q[0]), float(q[1])


def default_crop(H, height=1080, split_y=720):
    """Wide-camera region: from just above the far guardrail down to the broadcast split (720 on FRC streams)."""
    far = [project_to_image(H, x, 0) for x in np.linspace(0, L, 9)]
    top = int(max(0, min(y for _, y in far) - 130))  # room for robots and bumpers at the far wall
    return [0, min(top, split_y - 200), 1920, split_y]


def draw_check(image, H, points=None, crop=None):
    """Draw the field outline, hubs, bumps and trenches back onto the frame."""
    im = image.copy()
    Hi = np.linalg.inv(H)

    def P(x, y):
        q = cv2.perspectiveTransform(np.array([[[x / L * 100, y / W * 100]]], float), Hi)[0, 0]
        return int(round(q[0])), int(round(q[1]))

    def poly(c, col, t=2):
        for a, b in zip(c, c[1:] + c[:1]):
            cv2.line(im, P(*a), P(*b), col, t, cv2.LINE_AA)

    for X in range(0, int(L) + 1, 50):
        cv2.line(im, P(X, 0), P(X, W), (90, 90, 90), 1, cv2.LINE_AA)
    for Y in range(0, int(W) + 1, 50):
        cv2.line(im, P(0, Y), P(L, Y), (90, 90, 90), 1, cv2.LINE_AA)
    poly([(0, 0), (L, 0), (L, W), (0, W)], (255, 255, 255), 2)
    cv2.line(im, P(L / 2, 0), P(L / 2, W), (255, 255, 255), 1, cv2.LINE_AA)
    for side, col in (("blue", (255, 150, 0)), ("red", (60, 60, 255))):
        cx = HUB_CX[side]
        poly([(cx - HUB / 2, W / 2 - HUB / 2), (cx + HUB / 2, W / 2 - HUB / 2), (cx + HUB / 2, HUB_NEAR_Y), (cx - HUB / 2, HUB_NEAR_Y)], col, 3)
        for y0, y1 in ((BUMP_FAR_Y, W / 2 - HUB / 2), (HUB_NEAR_Y, BUMP_NEAR_Y)):
            poly([(cx - BUMP_D / 2, y0), (cx + BUMP_D / 2, y0), (cx + BUMP_D / 2, y1), (cx - BUMP_D / 2, y1)], col, 2)
        for y0, y1 in ((0, BUMP_FAR_Y), (BUMP_NEAR_Y, W)):
            poly([(cx - HUB / 2, y0), (cx + HUB / 2, y0), (cx + HUB / 2, y1), (cx - HUB / 2, y1)], (0, 220, 0), 1)
    for k, (x, y) in (points or {}).items():
        cv2.circle(im, (int(x), int(y)), 7, (0, 255, 255), 2, cv2.LINE_AA)
    if crop:
        x1, y1, x2, y2 = crop
        cv2.rectangle(im, (x1, y1), (x2 - 1, y2 - 1), (255, 0, 255), 2)
    return im


def calibration_json(H, points, residuals, name, crop, image_size=(1920, 1080)):
    keys = list(residuals)
    return {"name": name, "image_size": list(image_size), "crop": crop,
            "image_points": [list(map(float, points[k])) for k in keys],
            "field_points": [[round(v, 4) for v in to_pct(LANDMARK_BY_KEY[k][1])] for k in keys],
            "landmarks": keys, "residual_inches": residuals, "field_inches": [L, W],
            "approximate": True,
            "note": "Clicked REBUILT floor landmarks (field_calibration.py). x = blue wall to red wall, "
                    "y = far guardrail to near guardrail, both percent. Fixed camera only."}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--image", type=Path, required=True)
    f.add_argument("--points", type=Path, required=True)
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--name", default="Clicked landmark calibration")
    a = p.parse_args()
    points = json.loads(a.points.read_text())
    H, res = fit(points)
    crop = default_crop(H)
    a.out.write_text(json.dumps(calibration_json(H, points, res, a.name, crop), indent=2))
    cv2.imwrite(str(a.out.with_suffix(".jpg")), draw_check(cv2.imread(str(a.image)), H, points, crop))
    print(json.dumps(res), "crop", crop)


if __name__ == "__main__":
    main()
