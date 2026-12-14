#!/bin/bash
# Auto Scout installer for macOS (Apple Silicon).
# Puts the program in ~/Auto Scout and "Auto Scout.app" in Applications. Running it again updates
# the program and keeps your matches, reports and maps.
HERE="$(cd "$(dirname "$0")" && pwd)"
DEST="${AUTO_SCOUT_HOME:-$HOME/Auto Scout}"
APPS="${AUTO_SCOUT_APPS:-/Applications}"
step() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
finish() { [ -n "${AUTO_SCOUT_NO_PAUSE:-}" ] || read -r -p "Press Enter to close this window… " _; exit "$1"; }

echo "Auto Scout installer"
[ "$(uname -s)" = Darwin ] || { echo "This installer is for macOS."; finish 1; }
[ "$(uname -m)" = arm64 ] || { echo "Auto Scout needs an Apple Silicon Mac (M1 or newer)."; finish 1; }
[ -d "$HERE/payload" ] || { echo "Unzip the whole download first, then run this from the unzipped folder."; finish 1; }

step "Finding Python 3.11 or newer"
PY=""
CANDIDATES=(/Library/Frameworks/Python.framework/Versions/3.1[1-9]/bin/python3 /opt/homebrew/bin/python3 /usr/local/bin/python3)
xcode-select -p >/dev/null 2>&1 && CANDIDATES+=(/usr/bin/python3)   # /usr/bin/python3 asks to install Xcode tools otherwise
for c in "${CANDIDATES[@]}"; do
  if [ -x "$c" ] && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null; then PY="$c"; fi
done
if [ -z "$PY" ]; then
  echo "Python is not installed. Opening python.org: download the macOS installer, run it,"
  echo "then run this installer again."
  open "https://www.python.org/downloads/macos/"
  finish 1
fi
echo "Using $PY ($("$PY" --version))"

step "Copying Auto Scout to $DEST"
mkdir -p "$DEST" "$DEST/logs"
xattr -dr com.apple.quarantine "$HERE" 2>/dev/null
rsync -a --exclude "Auto Scout.app" "$HERE/payload/" "$DEST/" || { echo "Copy failed."; finish 1; }

step "Installing the Python packages (first time: about 500 MB download, 5-15 minutes)"
LOG="$DEST/logs/install.log"
if [ ! -x "$DEST/.venv/bin/python" ]; then "$PY" -m venv "$DEST/.venv" || { echo "Could not create the Python environment."; finish 1; }; fi
"$DEST/.venv/bin/python" -m pip install --upgrade pip >"$LOG" 2>&1
"$DEST/.venv/bin/python" -m pip install --progress-bar off -r "$DEST/requirements-desktop.txt" 2>&1 | tee -a "$LOG" | grep --line-buffered -E "^(Downloading|Installing collected|Successfully|ERROR)" | sed -u -E 's/^Successfully installed.*/   Packages installed./; s/^Installing collected.*/   Installing (can take a minute)…/; s/^Downloading ([^ -]+)-[^ ]* /   Downloading \1 /'
"$DEST/.venv/bin/python" -c "import webview, ultralytics, torchvision, cv2, scipy, yt_dlp, imageio_ffmpeg" 2>>"$LOG" \
  || { echo "Package install failed. Details: $LOG"; finish 1; }

step "Adding Auto Scout to $APPS"
if [ ! -w "$APPS" ]; then APPS="$HOME/Applications"; mkdir -p "$APPS"; fi
APP="$APPS/Auto Scout.app"
rm -rf "$APP"
cp -R "$HERE/payload/Auto Scout.app" "$APP"
plutil -replace AutoScoutRepo -string "$DEST" "$APP/Contents/Info.plist"
xattr -cr "$APP" 2>/dev/null
codesign --force --deep -s - "$APP" >/dev/null 2>&1
touch "$APP"

step "Done"
echo "Auto Scout is in $APPS. Your matches and reports are saved in $DEST."
echo "Opening it now. The first scout downloads a small image model (internet needed)."
[ -n "${AUTO_SCOUT_NO_OPEN:-}" ] || open "$APP"
finish 0
