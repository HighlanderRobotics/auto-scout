#!/bin/bash
# Build "Auto Scout.app" in dist/. The app is a small native launcher: it runs app/main.py with this
# repo's .venv, so the pipeline, models and runs/ stay in the project folder (no multi-GB bundle).
# Move the project folder and you need to run this again.
#   bash app/build_macos.sh
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
APP="$REPO/dist/Auto Scout.app"
PY="$REPO/.venv/bin/python"

[ -x "$PY" ] || { echo "Missing $PY. Set up the venv first (see DETAILS.md)."; exit 1; }
"$PY" -c "import webview" 2>/dev/null || "$PY" -m pip install -q -r "$REPO/requirements-app.txt"

rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"

# Icon: app/assets/icon.png -> AppIcon.icns
"$PY" "$REPO/app/make_icon.py" >/dev/null
ICONSET="$(mktemp -d)/AppIcon.iconset"; mkdir -p "$ICONSET"
for s in 16 32 128 256 512; do
  sips -z $s $s "$REPO/app/assets/icon.png" --out "$ICONSET/icon_${s}x${s}.png" >/dev/null
  sips -z $((s*2)) $((s*2)) "$REPO/app/assets/icon.png" --out "$ICONSET/icon_${s}x${s}@2x.png" >/dev/null
done
iconutil -c icns "$ICONSET" -o "$APP/Contents/Resources/AppIcon.icns"

cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>Auto Scout</string>
  <key>CFBundleDisplayName</key><string>Auto Scout</string>
  <key>CFBundleIdentifier</key><string>org.highlanderrobotics.autoscout</string>
  <key>CFBundleVersion</key><string>0.1.0</string>
  <key>CFBundleShortVersionString</key><string>0.1.0</string>
  <key>CFBundleExecutable</key><string>AutoScout</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>LSMinimumSystemVersion</key><string>12.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>LSUIElement</key><false/>
  <key>AutoScoutRepo</key><string>$REPO</string>
</dict></plist>
PLIST

# Compiled launcher (macOS only lets a real app binary ask for Documents/Desktop folder access).
swiftc -O -o "$APP/Contents/MacOS/AutoScout" "$REPO/app/macos_launcher.swift"
chmod +x "$APP/Contents/MacOS/AutoScout"
codesign --force --deep -s - "$APP" >/dev/null 2>&1 || true   # ad-hoc signature: required to launch
touch "$APP"
echo "Built $APP"
echo "Open it with: open \"$APP\"   (or drag it into Applications or the Dock)"
