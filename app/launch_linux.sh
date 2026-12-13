#!/bin/bash
# Start Auto Scout on Linux, and with --install add it to the application menu.
# pywebview needs GTK WebKit (Debian/Ubuntu: sudo apt install python3-gi gir1.2-webkit2-4.1)
# or Qt (pip install pywebview[qt]). Without either it opens in the default browser.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
if [ "${1:-}" = "--install" ]; then
  mkdir -p ~/.local/share/applications
  "$REPO/.venv/bin/python" "$REPO/app/make_icon.py" >/dev/null
  cat > ~/.local/share/applications/auto-scout.desktop <<DESK
[Desktop Entry]
Type=Application
Name=Auto Scout
Comment=Robot paths from match video
Exec="$REPO/app/launch_linux.sh"
Icon=$REPO/app/assets/icon.png
Terminal=false
Categories=Science;Video;
DESK
  echo "Added Auto Scout to the application menu."
  exit 0
fi
cd "$REPO"
mkdir -p logs
exec "$REPO/.venv/bin/python" app/main.py >> logs/app.log 2>&1
