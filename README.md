# Auto-Scout

[Project handoff, benchmark scope, tracking targets and next tests](docs/handoff.md)

Scout a REBUILT match from the webcast video, with AI, and produce one report per robot that [Lovat](https://github.com/HighlanderRobotics/lovat) can use.

This repo is built to be worked on with an AI coding assistant (Claude Code). You do not need to learn every script first. Open the folder in Claude Code, and ask it to do things. The technical details are in [DETAILS.md](DETAILS.md). Claude reads it too.

[Compare Glendale QM9 on CUDA and Apple Silicon](docs/qm9-cuda.md) using the same prepared frames.

## Install the app (no coding)

Want to just use it? On a Mac with Apple Silicon (M1 or newer):

1. Download **Auto-Scout-…-mac.zip** from the [latest release](https://github.com/HighlanderRobotics/auto-scout/releases/latest) and unzip it.
2. Right-click **Install Auto Scout.command** › **Open** › **Open**. (If macOS blocks it: System
   Settings › Privacy & Security › **Open Anyway**.) If Python is missing, it opens python.org; install
   Python 3.11 or newer and run the installer again.
3. Wait for "Done" (5-15 minutes the first time, longer on slow internet). **Auto Scout** opens, and stays in Applications.

Then click **Scout a match**, paste a YouTube link, check the teams, click 7 field landmarks, and press
**Start scouting**. Matches and reports are saved in the **Auto Scout** folder in your home folder.
No API key or account is needed. To update, run the installer from a newer release; your matches stay.

## Get started (developers)

1. Open this folder in Claude Code (desktop app, or `claude` in a terminal).
2. Copy `.env.example` to `.env`, and put the team's Claude API key in it. Ask a mentor for the key. **Never commit `.env`.**
3. Ask Claude: *"Set up this project and download the match video."*
4. Then ask: *"Show me the labeled tracking video for the 30-second clip."*

## Automated checks

GitHub Actions runs on pull requests and pushes to main. The Linux job checks the
desktop JavaScript, starts the portable OCR engine and runs the Python tests,
including a CPU pass through the frozen encoder. The macOS job compiles both
Vision readers. See [local test setup](DETAILS.md#continuous-integration).

## Desktop app

### Compare autonomous routes

Open **Auto paths** in the sidebar, select an event and team, and use the
20-second playback slider. The selected match is teal. Other paths show how
closely that team repeated the route. Select a pattern to compare only those
matches. A star marks its representative recording. **Review** shows paths
that lack reliable coverage. Select a match to see the reason.

Select a timestamped action to see its location. Near and far refer to the
camera. The driver view rotates both alliances to a common frame. **Same
sequence across event** compares usable paths from any team with matching
steps regardless of timing. **Shoot?** flags possible scoring after a stop,
using only alliance scoreboard changes. Another robot may have scored.
Use **Full replay** for teleop and **JSON** for the reconstructed coordinates.

The library reads completed reports named with 2026 TBA match keys, including
retry folders, without reprocessing video. For a standalone viewer, CSV and
JSON with normalized positions, run
`.venv/bin/python auto_routes.py --runs runs --event 2026cagle --out runs/glendale-autos`.
[Grouping rules and limitations](DETAILS.md#autonomous-route-library)

### Starting positions and people near the field

New calibrated 2026 scouting jobs automatically check the two alliance starting
lines during the opening frames. For a single match, expand **Team starting
points** after checking the roster. Select a team and click the bottom center
of its visible bumper in the opening frame. Leave uncertain robots unset.
Points apply only to this match. Tournament and live jobs need no extra clicks.

The field filter screens out distant off-field detections, unusually upright
shapes and narrow foreground boxes before tracking. Existing reports and
cached tracks stay unchanged. [Filter details and limitations](DETAILS.md#field-filter)

### Scout a live broadcast

Open **Scout a match → Scout a tournament or livestream**. Preview a 2026
TBA schedule, select a saved calibration for this camera, paste a public
YouTube Live watch link and click **Start capture** before autonomous starts.
Use Fast naming and compact storage for long events. The reader needs a
continuous H.264 HLS feed with the California-style top scoreboard and
English qualification labels. Install FFmpeg, the video dependencies in
`requirements-data.txt`, local OCR and the native Lovat service.

Capture watches all scheduled qualifications, including matches without
archived videos. It queues each clip after play ends. The Jobs list shows
processing progress. **Stop capture** discards the partial match and lets
queued matches finish. Pausing Jobs leaves capture running. Keep the app
open and restart capture manually after a disconnect. Playoffs and mid-match
joins need archived clips. [Detection and recovery](DETAILS.md#live-capture)

### Scout a tournament

Open **Scout a match → Scout a tournament or livestream**. Enter a 2026 TBA event key and
preview its matches. Supply a TBA event matches JSON export, save one under
`runs/events/2026cagle.json` for Glendale, or launch with `TBA_AUTH_KEY` set.
Choose a camera calibrated on one match from the same broadcast and a naming
mode. All available matches start selected. Clear the selection to try a small
batch first. Compact storage keeps reports and interactive paths while removing
generated working files after verification. Under **Jobs**, pause after a step,
resume or retry failures. Reopening restores unfinished matches paused.

Install the video downloader with its default dependencies from `requirements-data.txt`.
Interrupted transfers can retry automatically. Use **Jobs** to retry remaining failures.

For overnight runs on macOS keep the lid open, power connected and the app
running. Active tournament steps prevent idle sleep. Choose a clicked camera
with saved frames from the same event. The app adjusts for broadcast shifts
and flags uncertain alignment for review. Use Fast naming and compact storage
when throughput matters. [Replay results](DETAILS.md#glendale-qm12-performance-replay)

Every scouting run uses the local Lovat OCR service to read fuel and points.
See [required native dependencies](DETAILS.md#lovat-fuel-ocr-and-score-comparisons).
Reports show those readings separately from TBA and flag possible defense
intervals from opposing robot paths. [Tournament details](DETAILS.md#tournament-scouting)


**Auto Scout** is a desktop app for making and viewing the 2D auto-path maps without the terminal.

```bash
bash app/build_macos.sh
```

That builds `dist/Auto Scout.app` from this checkout; open it or drag it into Applications or the Dock.
To make the installer zip for other people, run `.venv/bin/python release/build_mac_release.py 0.3.0`
(see [DETAILS.md](DETAILS.md#mac-release-2026-12-13)). You can also run
`.venv/bin/python app/main.py`. In the app:

- **Scout a match**: paste a YouTube link (or choose a video file). The app downloads it, reads the
  scoreboard to find the start of auto and the six team numbers, and asks you to check the teams and
  click 7 field landmarks once per camera (or reuse a calibration from the same venue). Then it names
  every robot, draws the auto map and writes a **scouting report** per team: where it started, whether it
  left its zone and reached the center in auto, trench vs bump crossings, teleop zone time, distance, and a
  draft list of Lovat-style events. Its path map has a **Show** dropdown: **Auto** (first 20 s) or
  **Full match** (all 163 s, with a 5-second trail per robot). It does not yet measure fuel scored per robot or climbs.
- **Maps** shows every map with a preview. Open one to see the field and the labeled video side by side,
  or click **Share zip** to make a zip a friend can open with no setup.
- **New map** runs the whole local pipeline: pick the match, video, camera calibration and time window.
  Reuse an earlier robot-naming run (about 1 min) or name robots from scratch (about 15 min). No API cost.
- **Jobs** shows each step's progress and the live log.

### Robot naming

In **Scout a match** or **New map**, choose **Fast · no retraining** to use a frozen
ResNet18. It runs once over the robot crops and still uses the current rosters,
bumper reads and motion constraints. The desktop default remains **Standard**.
Fast made more wrong assignments in the held-out bumper test even though it
correctly named slightly more of the tested crops overall. Check sparse reads
before relying on a defender's identity. [Timing and accuracy](DETAILS.md#frozen-appearance)

For a new CLI run, add `--appearance frozen` to `consistent_ids.py solve`.
Keep the same output directory for later steps in that run. Use a different directory
when comparing methods.

### Local OCR

The desktop pipeline reads up to 60 robot crops per image. If a team has fewer than three
supporting crops, it automatically retries with larger cells. Each read goes back to its
original robot crop. Scoreboard images stay at the original overlay resolution.

- **Mac** uses the bundled Apple Vision helper. Set `AUTO_SCOUT_OCR=vision-single` to
  reproduce the old one-crop-at-a-time bumper reader.
- **Windows and Linux** use RapidOCR with local PP-OCRv4 models. Install
  `requirements-desktop.txt` and use `app/launch_windows.bat` or `app/launch_linux.sh --install`.
  The default install uses the CPU. For NVIDIA acceleration see [CUDA setup and replay results](DETAILS.md#local-ocr).
- **Existing runs** keep their saved evidence. Choose a new run name to try the new reader.

## Where we are

We tested on [Einstein Final 1 of the 2026 Championship](https://www.youtube.com/watch?v=EjF9we707DA).

- **Reading the score overlay works.** Code reads the score, clock and shift counter every second. It matched the official totals.
- **Claude can track all six robots.** For each video frame, Claude gets the frame and the last known positions, and returns a box and a team number for every robot. A second pass then fixes names with bumper numbers read later in the match. On a 30-second clip, a mentor checked the Opus run by hand: every name was correct.
- **Cost per match depends on the model.** One Claude call per frame is about 840 calls per match. Opus costs about $18 per match. Sonnet costs about $9 and got 95% of names correct. The new Haiku 5.5 got 94% correct for about $0.70 per match. The cheaper runs swapped 868 and 2910 for about 12 seconds. Telling Haiku 5.5 what each robot looks like fixed most of that: 98% of names correct for about $0.75 per match, which meets our target.
- **The first local detector is trained.** YOLO26n trained on 81 images and matched 75 of 84 robot boxes on 14 held-out images at IoU 0.5, with 18 extra detections. This is a small same-match pilot; team identity and testing at other venues still need work. No new Claude calls were needed. Results are in [DETAILS.md](DETAILS.md#first-trained-baseline-local_robot_v1-2026-11-01).
- **A second local experiment reused the Haiku labels.** Training on 141 confident image regions matched 70 of 84 test boxes, with 12 extras at IoU 0.5. It reduced extra detections but missed more robots, so the first model remains the preferred baseline. This round added no API charges; see [the measured result](DETAILS.md#trained-result-local_robot_v2_regions-2026-11-02).

## Consistent team identity

Team numbers on robots are now named **consistently across a whole match, locally and for free**
(`consistent_ids.py`). It learns what each robot looks like from the match itself, reads bumpers
locally, and names all tracks at once under simple rules: one team per robot, no team in two places,
bumper color must match the alliance. Unread teams are found by elimination.

- Checked Einstein clip: **82% of robot boxes named correctly with 0 wrong**, against 65% for the
  previous best local method on the same frames. No names flip.
- Full Einstein match: 93–94% of boxes named (all six teams), against 15% (three teams) before.
  Hiding bumper reads one quarter at a time, names still agree with the hidden reads 94–95% of the time.
- NorCal Qualification 3 (another venue): 17 of 20 checked robots correct, 0 wrong.
- Remaining misses are detector boxes: robots never boxed, or one box covering two robots.

```bash
.venv/bin/python -u consistent_ids.py solve --match configs/identity_einstein_f1.json --out runs/my_identity
.venv/bin/python render_identity_video.py --match configs/identity_einstein_f1.json --predictions runs/my_identity/predictions --reference track/final --out runs/my_identity/identity_full_match.mp4
```

For the 2D autonomous map with these names (all six teams; the old map showed four), run
`identity_paths.py` (command in DETAILS.md) and open its `animation.html` through `serve_runs.py`.
`gap_bridge.py` fills short gaps (such as robots under a trench) with lower-confidence detections
before drawing the map: Einstein 595 -> 644 correct boxes, still 0 wrong.
Field positions use a seven-landmark camera calibration matched to the REBUILT manual field sizes
(check image: `docs/images/einstein_calibration_v2.jpg`).
**Extended coverage** in match and tournament scouting uses the robot gallery and rechecks unused detector boxes. With the optional [CrabBots weights](DETAILS.md#extended-coverage), it also runs a second detector on every frame. Open a team's coverage bar to review a gap. Select Tracker only to inspect the original assignments.

Across seven Glendale matches, the second detector raised candidate coverage from 72.94% to 87.54% after screening for clutter. The map covered 92.03% with the main camera and 93.83% with [lower-camera recovery](DETAILS.md#lower-camera-recovery), including estimated identities and motion. With [continuity repair](DETAILS.md#continuity-repair), coverage reached 95.16% overall and 96.29% during teleop. Five of seven matches reached 95%. Select Tracker only to inspect original names. These percentages measure availability. They do not establish identity accuracy. The second pass took a median 226 seconds on the test Mac. The default naming mode is unchanged. The experimental [Parallax benchmark](DETAILS.md#parallax-benchmark) reached 90.45% candidate coverage and 95.25% map coverage with two corner cameras. Optional [guided detection and blind review](DETAILS.md#guided-detection-and-blind-review) raised candidate coverage to 90.55%. The [Glendale identity replay](DETAILS.md#glendale-identity-replay) reached 95.36% map coverage. Relabeling reduced disagreements with 5,918 withheld machine reads from 97 to 55, with 26 unmatched. Checking for [corner detections in the far lane](DETAILS.md#far-lane-sightings) raised candidate coverage to 91.03%. An optional [hidden start estimate](DETAILS.md#hidden-start-estimates) raised map coverage to 95.73% by adding 128 low-confidence positions in QM38. Optional [appearance matching during OCR gaps](DETAILS.md#appearance-during-ocr-gaps) reduced disagreements from 55 to 43 for one-second gaps and from 90 to 50 for five-second gaps. A [corner track confirmed by bumper reads](DETAILS.md#corner-track-recovery) then raised map availability to 95.86%. Team identity still requires independent evaluation.

[Testing short gaps and corner identities](DETAILS.md#short-gaps-and-corner-identities) found a blind spot. Corner-only number checks disagreed with the map 47 times in 1,498 reads. The optional velocity pass improved position estimates in controlled gaps without adding detections. Requiring new corner reads removed the QM38 regression in the withheld replay. The experimental corner relabeler remains separate from the standard output.

[Track-guided box recovery](DETAILS.md#track-guided-box-recovery) raised candidate coverage to 91.12% and took a median 0.71 seconds with existing detections. [Narrow corner boxes](DETAILS.md#narrow-corner-boxes) recovered 6.8 seconds for 8033 in QM42, bringing the seven-match map to 95.96% and box candidates to 91.16%. Team identity over all visible time remains unverified. A [background comparison](DETAILS.md#verify-weak-detections-against-the-field-background) found 39 more candidate boxes. The review shows these separately because neither addition on annotated frames matched a marked center.

A separate [cross-match identity check](DETAILS.md#cross-match-appearance-check) compares robots with labeled examples from other matches. The dashboard links to the proposed QM69 correction. The second robot's path is uncertain, so the correction stays outside the primary benchmark.

The [timing breakdown](results/glendale_parallax_timing.csv) puts the full sequential research workload at about 26 minutes per match on the test Mac. That estimate combines separate runs. The archived app alone took about four minutes.

[Glendale detector benchmark](DETAILS.md#glendale-detector-comparison) compares the current detector, both CrabBots detectors and a second pass on incomplete frames. This experiment measures box coverage before tracking, with a separate visual check.

For match and tournament scouting, **Fast + targeted search and robot gallery** uses frozen naming and up to 48 native-resolution crops per match. Install the optional [CrabBots encoder as described here](DETAILS.md#selective-recovery) for the strongest tested mode. Otherwise the gallery uses ResNet18. Across seven Glendale replays, coverage including estimates rose from 80.38% to 81.82% with the CrabBots model. One match supplied most of the gain.

For team maps, **Hidden paths** offers three views. **Tracker only** shows
direct tracked detections. **All detected boxes** adds lower-confidence
recoveries supported by motion between two sightings. **Terrain estimates**
also fills feasible gaps. Opening an old replay screens unsupported recoveries
in memory. Rerunning the pipeline is required to recompute team identities. Dashed lines and hollow markers show feasible movement through
trenches, across bumps and around hubs and towers between sightings at most
five seconds apart. [Offline path smoothing](DETAILS.md#offline-path-smoothing) uses earlier and later motion and can join gaps up to ten seconds when repeated unnamed detections support the path. Those points remain estimates. The app rebuilds saved team maps on demand. Previously
exported files stay unchanged. See [tracking tests](DETAILS.md#tracking-recovery) and [terrain validation](DETAILS.md#terrain-reconstruction).

Details, commands for a new match, and all scores: [DETAILS.md](DETAILS.md#consistent-team-identity-2026-12-12).

## Tournament heatmaps

Open **Heatmaps** to see where robots spend time. Choose an event and team,
then select a match for the individual path. Use **Path** or **Both** and
enable **Include estimated positions** to see hidden travel in orange.
The page checks for new maps every 30 seconds while open and playback is
paused. Switch between auto, teleop and the full match, hover over a location
to see total seconds, or export the current selection as PNG or CSV.

For a standalone interactive copy, run
`.venv/bin/python heatmaps.py --runs runs --event 2026cagle --out runs/glendale-heatmaps.html`.
[Coverage and weighting](DETAILS.md#tournament-heatmaps)

## Full-field fuel replay

Choose **Track fuel · full field** on a calibrated match with the original video.
Open **Fuel replay** to see stationary, rolling and airborne candidates. Select a
ball to isolate its track, step through frames, or choose a team to review its
next possible launch. The chart marks activity near the hubs. If matching
counter OCR exists, the panel estimates a share of credited fuel and shows
the unresolved remainder. These estimates are experimental. The tool runs
on demand and leaves official scores, reports and tournament jobs alone.
Keep the video for playback. [Method and Glendale tests](DETAILS.md#full-field-fuel-replay)

## Hybrid shooting pilot

The current direction is **human-assisted shooting and fuel review** on NorCal QM3.
Claude labels short sequences; an initial local learner proposes shooting activity.
You check the highlighted robot, correct the action/team, and enter a shot count only
when you can actually see it. Your corrections become the next training examples.

Open `http://127.0.0.1:8766/hybrid_shooting_qm3_dense_v2/review.html` while
`serve_runs.py` is running. Use **Add a training clip** to draw a missing subject in
the main field view. **Save reviewed labels** exports your work; tell the coding
assistant to retrain from that file. Replays include the other broadcast angles.
Counter OCR can also be corrected. Shared/uncertain fuel stays unassigned; alliance
fuel and attempted balls are separate quantities. No full-match robot totals or
shooting accuracy are claimed. The exact attempt-count head awaits reviewed counts.
An additional numerical prototype trains on QM3/QM11 fuel-counter changes and visible
hub motion, with a separate QM13 check; its targets are unreviewed OCR and it never
assigns its alliance forecasts to a robot automatically.
See [teaching data](annotations/shooting_teacher_v1/README.md) and
[pilot results](results/hybrid_shooting_qm3_v1.json).

## Research projects

Previous identity experiment: [NorCal Qualification 3](https://www.youtube.com/watch?v=MQZ4Yrw86uQ).
The goal is preserving team identity through crossings and brief occlusions, with
the current detector frozen. `configs/focus_MQZ4Yrw86uQ.json` fixes a development
window (45–65 video seconds) and a later check (90–110 seconds). The initial local
baseline finds boxes but names none reliably; a crop audit confirms physical track
switches and field-display false detections. Reference-card enrollment and temporal
Claude inference were compared. Close-crop teaching from QM3/QM11/QM13 trained a
local identity head on 180 reviewed/enrollment crops. On a fresh nine-observation
QM3 120–140-second check: **3 correct, 0 wrong, 5 unknown, 1 missing**, versus one
correct before and two with the smaller first head. These are sparse agent-reviewed
observations, not full-match accuracy or complete paths. Raw V2 still misnames one
QM13 regression observation; a post-training current-bumper veto suppresses that
known error, but needs fresh validation. Defaults remain unchanged.
[Results](results/norcal_identity_student_v2.json) and
[source-linked teaching data](annotations/norcal_identity_v2/README.md) preserve the
evidence. Open `runs/norcal_identity_2026_11_17/index.html` for videos and scores.
This phase recorded $0.8990 new Claude spending, plus $0.01 held for a timed-out
request, within the original shared $4.90 cap. Local head inference costs $0 API.

The `Team-334-Aproch` branch starts from the latest `combind-paths` implementation.
See [the ai-scouting review](research/team-334-approach.md) for source-backed lessons
and a proposed manual-review/scoring pilot. These are recommendations, not implemented features.

Temporal multi-camera teaching is available in `temporal_multicamera.py`: Haiku
sees adjacent frames and saved identities, with budgeted Opus help on hard frames.
The completed run spent **$1.24 of its $4.90 maximum**. Reviewed Wisconsin main/side
crops trained the student; PNW main-view crops selected its checkpoint.
See [the run instructions and limits](DETAILS.md#temporal-multi-camera-teaching).
The new detector matched **16/17** later side-camera robot observations with 3 extras,
versus 6/17 with 24 extras before, on a small agent-annotated check. A fresh Einstein
replay raised correct named coverage from **39.1% to 64.9%** with no wrong names on
377 matched named observations. It still leaves two teams unresolved and has five
unmatched named detections. The original 14-image detector test also has more extras,
so the global default remains v1. See [the measured summary](results/temporal_multicamera_v1.json).

`multicamera_tracks.py` renders synchronized main/side-camera tracking with separate
IDs per camera and repeated exact bumper OCR. It makes no paid calls and does not
invent field coordinates or hidden positions. Use the experimental checkpoint explicitly:

```bash
.venv/bin/python multicamera_tracks.py --weights runs/temporal_multicamera_v1/weights/best.pt --out runs/my_wisconsin_cameras
.venv/bin/python serve_runs.py
```

Open `http://127.0.0.1:8766/my_wisconsin_cameras/viewer.html`. The server supports
video seeking. The completed local report is `runs/overnight_2026_11_16/index.html`.
Other broadcasts need reviewed camera crops; this does not automatically recognize
layouts or geometrically fuse the cameras. Appearance classifiers remain experiments.

Saved Haiku teacher labels are available in
[annotations/haiku_training_v1](annotations/haiku_training_v1/README.md): 4,156
annotation records with source-video metadata, frame coordinates, and provenance.
These include unreviewed proposals, so use the documented review/filtering steps
before training. Videos and credentials are excluded.

For team-number paths, add `--teams 868,2910,2046,4065,4414,1323`
to the path command below (use the actual roster for another match). Local OCR reads
robot crops. The tracker merges fragments with repeated supporting bumper reads. Open `teams/animation.html`; its debug link retains anonymous paths.
Unresolved robots remain in debug. Short dashed joins are estimates; long hidden
intervals remain unknown. No Claude calls are made. See DETAILS.md for limits.
On `combind-paths`, compatible fragments reconnect in both directions into one path
per resolved team. Short gaps up to two seconds are filled with explicitly estimated
positions, shown as dashed lines and hollow markers. Crowded or ambiguous joins stay
unresolved. Color evidence is collected automatically, so normal `--teams` runs can
extend an OCR-confirmed identity without a separate alliance roster.
Add `--blue-teams 868,2910,2046 --red-teams 4065,4414,1323` to enable extra free,
conservative evidence: bumper-color filtering, unique two-digit partial reads, close
same-color fragment joins, and a leftover-team rule.

Add `--visual-memory` alongside `--teams` to use local appearance and motion
memory before the backward naming pass. Open `memory/teams/animation.html`.
The original anonymous and OCR-only runs remain available for debugging. Memory
can bridge losses up to two seconds; predicted positions stay visibly estimated
and never count as detector observations. It does not guarantee complete paths
through long occlusions. See DETAILS.md for training and measured limits.

For the paid Haiku comparison of the same public Glendale clip, see
`haiku_path_demo.py`. It runs the hosted model directly rather than the local
detector. Cost approval is required before `--execute`; `--render-only` rebuilds
the video and animation from saved predictions without API calls.

An experimental Haiku appearance coach (`coach_identity.py`) can name track fragments
from multiple crops and the saved robot descriptions. Paid execution requires
`--execute` and explicit budget approval. Its shared ledger now has a user-approved
$4 total cap (raised from $2), and it exports
evidence for `team_paths.py`. `train_identity_gallery.py` trains a small offline
appearance gallery from accepted names. This experiment has four known teams and
does not yet replace the app's naming system. See DETAILS.md for measured coverage.

To turn the documented match's YouTube link into a local autonomous-path animation:

```bash
.venv/bin/pip install -r requirements-paths.txt
.venv/bin/python auto_paths.py 'https://www.youtube.com/watch?v=EjF9we707DA' --out runs/my_auto_paths
```

Open `runs/my_auto_paths/animation.html` for the 2D pane and synchronized tracking
video. The first detector checkpoint must exist locally. Other cameras require
an autonomous start time and calibration; see [autonomous path animation](DETAILS.md#autonomous-path-animation).
This is a prototype with anonymous, sometimes fragmented track IDs and an approximate
demo field mapping. No Claude calls are made.

Use the viewer's **Smoothing** menu (Off, Light, Strong) to reduce path jitter.
This changes only the interactive display; raw coordinates and exported videos
stay unchanged. Smoothing stops at tracking gaps and leaves estimated points alone.

Team runs now overlay a box and predicted team number directly on the playing
video. Choose **View → Boxes only** to enlarge the video without the field pane.
Unresolved detections say **Unknown**. The **Annotated video** link opens the
video alone; original anonymous tracking stays in the debug output.

The repaired San Francisco Quals 7 demo uses the original 1080p broadcast pixels,
a tight field crop, and a detector adapted to that camera. Its camera profile selects
the locally trained checkpoint automatically:

```bash
.venv/bin/python auto_paths.py datasets/distant_sf_v1/native_source.mp4 --calibration configs/san_francisco_qm7_native_camera.json --out runs/my_sf_distant_demo
```

The repaired demo is in `runs/san_francisco_qm7_distant_fixed/animation.html`.
See `results/distant_sf_v1.json` for the far-side detection checks and limits.

`configs/landmark_match_pool_v1.json` records four TBA-linked 2026 finals from
Sacramento, San Diego, Wisconsin, and Pacific Northwest. The videos are local,
unlabeled evaluation material; they are not automatically included in training.

The 2D pane includes schematic blue/red hubs (baskets) and four ramps, without fuel.
To redraw an existing run without downloading or running detection again:

```bash
.venv/bin/python auto_paths.py --render-paths runs/my_auto_paths/paths.json --out runs/my_auto_paths_redrawn
```

Local detector data preparation is available now, without Claude calls:

```bash
.venv/bin/python prepare_dataset.py track/clip_frames track/final datasets/checked_clip_v1
```

Restore the video frames first using [DETAILS.md](DETAILS.md#setup). The export includes
training labels, separate chronological training/validation/test blocks, and labeled
preview sheets. See
[local dataset preparation](DETAILS.md#local-dataset-preparation) for checks and limitations.

To train a first local robot detector and score its held-out test images:

```bash
.venv/bin/pip install -r requirements-train.txt
.venv/bin/python train_detector.py --out runs/local_robot_v1
.venv/bin/python evaluate_detector.py runs/local_robot_v1/weights/best.pt datasets/checked_clip_v1 runs/local_robot_v1_test
```

Training runs locally on the Mac GPU, downloads public starting weights, and makes
no Claude requests. The detector finds robots; it does not assign team numbers.
See [local detector training](DETAILS.md#local-detector-training) for settings and results.

The Haiku teacher job can label three TBA-linked matches, filter the labels, train,
and evaluate automatically. It is Haiku 5.5 only, with an approved **$4 maximum**
and an estimated labeling cost around $2. See
[the teacher pipeline](DETAILS.md#haiku-teacher-pipeline) before running paid work.

Saved teacher labels can also be reused without API calls with
`prepare_confident_regions.py`. It keeps the 50% confidence threshold and crops
away uncertain estimates rather than requiring all six robots in every training
image. See [confident-region training](DETAILS.md#confident-region-training) for
the preparation command, review records, and limitations.

This is not a list of steps. Each project is a way the system needs to improve. Pick one, try ideas with Claude, and measure the result. The technical details for each project are in [DETAILS.md](DETAILS.md#research-projects-technical-details).

### 1. Teach a local model with Claude

This is the most important project, because it decides the cost of everything else. Claude is accurate but costs money per frame. A small, special-purpose robot detector runs free on a laptop once it is trained.

The idea: use Claude as the teacher. Claude labels robots in a few thousand frames. We train a small detector on those labels. The detector and a tracker follow the robots in every frame for free. Claude is called only for the hard moments, for example two robots that pass close or a bumper number that must be read.

- How we know it works: the local model matches the hand-checked answer key, at a cost below $1 per match.
- Open questions: how many labeled frames it needs, and whether it still works at a venue it has not seen.

### 2. Try other AI models

Claude is not the only AI that can look at images. OpenAI's GPT models, Google's Gemini models and free open models are all options. Some can find objects and return boxes directly. Some can take a whole video clip in one call instead of one call per frame. First research (in DETAILS.md) says OpenAI's GPT-6.1 Terra and Google's Gemini 4 Argon look better and cheaper than Claude Sonnet for finding objects and reading text, and Gemini can take a whole video clip in one call. None of them has been tested on our video yet. Compare every model on the same clip, against the same answer key.

### 3. Who is who

The hardest part is keeping each team number on the right robot. Sonnet mixed up 868 and 2910 for about 12 seconds, and no model ever read 868's bumper. Ideas: describe each robot's look to the AI, recognize robots by their look instead of their bumper, and ask a person to settle only the few unsure moments.

### 4. Where on the field

The tracker knows where a robot is in the image, not on the field. A map from image pixels to field positions (using the AprilTags and field drawings) would tell us start positions, trench and bump crossings, and when a robot is camping or defending.

### 5. Points per robot

The official data gives fuel per alliance, not per robot. The idea: when the alliance score goes up, give the points to the robot that was shooting just before. Keep unresolved fuel unassigned until reviewed; do not force robot totals to match the alliance.

### 6. Everything Lovat records

Lovat records timed events (scoring, feeding, intake, crossings, camping, defending, climbing) and a post-match form (roles, intake type, accuracy, and more). Each one needs a way to compute it from robot positions, actions and official data. Some need Claude to judge a few frames.

### 7. Ratings and notes

Our whiteboard fields: driver ability, accuracy, defensive ability, defendability (how well it plays while defended), fuel scoring ability, auto description, pick preference and notes. The idea: one AI call per robot per match, with the robot's numbers and pictures, and a scoring guide so a 7 means the same thing every match. Compare with our human scouts' ratings.

### 8. Hundreds of matches

Find each match in a video automatically, skip replays and cutaways, handle different venues and lighting, and keep track of the cost per match.

### 9. Knowing when it is right

Every project needs a way to measure it. Make more hand-checked answer keys, and compare video-scout reports with human-scout reports in Lovat for the same matches.

## Rules

- Every AI run spends real money on the team's API account. Ask Claude what a run will cost before you start it.
- Never commit `.env` or the match video.
- Make a branch for your work, and open a pull request.
- Check what the AI made. Watch the videos, and look at the numbers. You are the scout. The AI is the tool.

## Downloadable path-animation release (old)

Releases v0.1.0 and v0.2.0 were a command-line preview, replaced by the app installer above.
See `release/README.txt`. Python 3.11+ and internet for initial dependency setup are
required; no Claude key is needed. Other cameras still require calibration.

Landmark recognition pilot: `train_landmarks.py` prepares 50 training and 20
validation frames from the existing Einstein video and trains six hub/ramp classes.
This uses rough same-camera labels; it is not automatic camera calibration yet.

To help make accurate floor-landmark labels for a camera setup, use the offline
clicking tool. It samples frames from a local video and creates a browser page; no
video is uploaded and no Claude call is made. Click four or more fixed carpet/field
points, enter their known field coordinates, and download the labels. The tool now
offers eight useful boundary/center-line landmarks and can export a `camera.json`
directly from one marked frame; use 6–8 visible landmarks when possible.

```bash
.venv/bin/python label_landmarks.py path/to/match.mp4 --out runs/my_landmark_labels --start 5.5 --duration 20 --every 2
```

Open `runs/my_landmark_labels/label_landmarks.html`. The exported
`landmark_labels.json` is reusable labeling data for that camera setup.

### Review a second camera

Run `.venv/bin/python merge_angles.py webcast.mp4 phone.mov --output dual.mp4` to synchronize two recordings with shared sound. The side-by-side video keeps the webcast audio. See [timing checks and limitations](DETAILS.md#second-camera-replay).

For synchronized 5 Hz detections from two calibrated cameras, [field fusion](DETAILS.md#two-camera-field-tracking) exports named positions and runs optional simulated camera outages.
