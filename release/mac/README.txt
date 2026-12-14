AUTO SCOUT for Mac
Scout FRC REBUILT matches from video: team numbers, robot paths, auto routes,
trench vs bump use and a report card per team. Runs on your own computer.
No API key, no account, no cost per match.

NEEDS
  - A Mac with Apple Silicon (M1 or newer), macOS 13 or newer
  - Python 3.11 or newer from https://www.python.org/downloads/macos/
    (the installer opens this page for you if Python is missing)
  - About 3 GB of free space and internet for the first install

INSTALL
  1. Unzip this download (double-click the .zip).
  2. Right-click "Install Auto Scout.command" and choose Open, then Open again.
     If macOS still blocks it: System Settings > Privacy & Security, scroll down,
     click "Open Anyway". Or open Terminal and type: bash 
     then drag the .command file into the window and press Return.
  3. Wait for "Done" (first time: 5-15 minutes, longer on slow internet). Auto Scout opens by itself.
     Later, open it from Applications or Launchpad like any app.

SCOUT A MATCH
  1. Scout a match > paste a YouTube link (or Choose file...) > Read match.
  2. Check the six team numbers it read from the scoreboard.
  3. Click the 7 field landmarks on the video (once per venue and camera; later
     matches from the same stream can reuse it). The drawn field must line up.
  4. Start scouting. About 8-13 minutes per match. Then open the report.

WHERE THINGS ARE
  Program, matches and reports: your home folder > "Auto Scout"
  Problems: "Auto Scout/logs/app.log" and "Auto Scout/logs/install.log"

UPDATE
  Download the new release and run its installer. Your matches and reports stay.

UNINSTALL
  Drag "Auto Scout.app" from Applications and the "Auto Scout" folder in your
  home folder to the Trash.

LIMITS
  Does not count fuel scored per robot or detect climbs. Positions come from one
  camera. Robots hidden for a long time stay "unknown". Weaker at venues whose
  camera is far or low.

Source and details: https://github.com/HighlanderRobotics/auto-scout
Includes an Ultralytics YOLO-derived detector (AGPL-3.0, see LICENSE.txt).
