"""Draw the Auto Scout app icon (app/assets/icon.png, 1024 px). Pillow only; runs on any OS."""
from pathlib import Path

from PIL import Image, ImageDraw

S = 1024
OUT = Path(__file__).resolve().parent / "assets" / "icon.png"


def main():
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    # macOS-style rounded square with a soft navy gradient.
    for y in range(S):
        k = y / S
        d.line([(0, y), (S, y)], fill=(int(14 + 10 * k), int(26 + 12 * k), int(52 + 26 * k), 255))
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle([40, 40, S - 40, S - 40], radius=200, fill=255)
    img.putalpha(mask)
    d = ImageDraw.Draw(img)
    # Field, center line, hubs.
    d.rounded_rectangle([150, 270, S - 150, S - 270], radius=40, fill=(19, 33, 58), outline=(59, 130, 246), width=16)
    d.line([(S // 2, 270), (S // 2, S - 270)], fill=(100, 116, 139), width=10)
    d.rounded_rectangle([285, 440, 345, 584], radius=12, fill=(96, 165, 250))
    d.rounded_rectangle([S - 345, 440, S - 285, 584], radius=12, fill=(251, 113, 133))
    # A robot path sweeping across the field, with the robot marker.
    pts = [(230, 660), (300, 560), (380, 470), (470, 600), (560, 700), (640, 560), (700, 420), (790, 360)]
    d.line(pts, fill=(250, 204, 21), width=26, joint="curve")
    for x, y in (pts[0],):
        d.ellipse([x - 22, y - 22, x + 22, y + 22], fill=(250, 204, 21))
    x, y = pts[-1]
    d.ellipse([x - 46, y - 46, x + 46, y + 46], fill=(250, 204, 21), outline=(11, 18, 32), width=12)
    OUT.parent.mkdir(exist_ok=True)
    img.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
