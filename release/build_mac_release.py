"""Build the Mac release zip of the Auto Scout desktop app.

  .venv/bin/python release/build_mac_release.py 0.3.0

Makes dist/Auto-Scout-<version>-mac.zip with "Install Auto Scout.command", README.txt and payload/:
every git-tracked file, the detector weights, the Apple Vision helpers compiled for Apple Silicon and an
"Auto Scout.app" template whose launcher the installer points at ~/Auto Scout. No Xcode needed on the
friend's Mac; the installer only needs Python 3.11+.
"""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ["runs/temporal_multicamera_v1/weights/best.pt", "runs/local_robot_v1/weights/best.pt"]
SWIFT_TOOLS = ["read_team_numbers", "read_overlay_tokens"]
TARGET = "arm64-apple-macos13"


def run(*cmd, **kw):
    subprocess.run(cmd, check=True, **kw)


def build_app(app, version):
    (app / "Contents/MacOS").mkdir(parents=True)
    (app / "Contents/Resources").mkdir()
    iconset = Path(tempfile.mkdtemp()) / "AppIcon.iconset"
    iconset.mkdir()
    icon = ROOT / "app/assets/icon.png"
    for s in (16, 32, 128, 256, 512):
        run("sips", "-z", str(s), str(s), str(icon), "--out", str(iconset / f"icon_{s}x{s}.png"), stdout=subprocess.DEVNULL)
        run("sips", "-z", str(2 * s), str(2 * s), str(icon), "--out", str(iconset / f"icon_{s}x{s}@2x.png"), stdout=subprocess.DEVNULL)
    run("iconutil", "-c", "icns", str(iconset), "-o", str(app / "Contents/Resources/AppIcon.icns"))
    (app / "Contents/Info.plist").write_text(f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>Auto Scout</string>
  <key>CFBundleDisplayName</key><string>Auto Scout</string>
  <key>CFBundleIdentifier</key><string>org.highlanderrobotics.autoscout</string>
  <key>CFBundleVersion</key><string>{version}</string>
  <key>CFBundleShortVersionString</key><string>{version}</string>
  <key>CFBundleExecutable</key><string>AutoScout</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>LSMinimumSystemVersion</key><string>13.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>AutoScoutRepo</key><string>SET-BY-INSTALLER</string>
</dict></plist>
""")
    run("swiftc", "-O", "-target", TARGET, "-o", str(app / "Contents/MacOS/AutoScout"), str(ROOT / "app/macos_launcher.swift"))


def main():
    version = sys.argv[1] if len(sys.argv) > 1 else "dev"
    name = f"Auto-Scout-{version}-mac"
    stage = ROOT / "dist" / name
    shutil.rmtree(stage, ignore_errors=True)
    payload = stage / "payload"
    payload.mkdir(parents=True)

    files = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    for f in filter(None, files):
        src = ROOT / f
        if src.is_file():
            (payload / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, payload / f)
    for w in WEIGHTS:
        (payload / w).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / w, payload / w)
    (payload / "bin").mkdir()
    for tool in SWIFT_TOOLS:  # compiled after the sources are copied, so they count as up to date
        run("swiftc", "-O", "-target", TARGET, "-o", str(payload / "bin" / tool), str(ROOT / f"{tool}.swift"))
    build_app(payload / "Auto Scout.app", version)

    shutil.copy2(ROOT / "release/mac/Install Auto Scout.command", stage)
    shutil.copy2(ROOT / "release/mac/README.txt", stage)
    shutil.copy2(ROOT / "release/LICENSE.txt", stage)
    (stage / "Install Auto Scout.command").chmod(0o755)

    out = ROOT / "dist" / f"{name}.zip"
    out.unlink(missing_ok=True)
    run("ditto", "-c", "-k", "--sequesterRsrc", "--keepParent", str(stage), str(out))
    print(f"{out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
