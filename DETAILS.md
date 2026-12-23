# Auto-Scout: technical details

This is the detailed readme: how the pieces work, what we measured, the game and Lovat facts the code depends on, and technical notes for each research project. Start with [README.md](README.md).

## Goal

Scout a 2026 REBUILT match automatically from the webcast video. The output must be **per robot**: one report per robot per match, in the format of the team's scouting app, Lovat (https://github.com/HighlanderRobotics/lovat). Alliance totals alone are not enough.

Test match: Einstein Final 1, 2026 Championship, https://www.youtube.com/watch?v=EjF9we707DA. Red alliance: 4065, 4414, 1323. Blue alliance: 868, 2910, 2046. Final score: Blue 518, Red 456. Official per-period data: https://www.thebluealliance.com/match/2026cmptx_f1m1

## Multi-venue match pool

`configs/landmark_match_pool_v1.json` records a four-final pool selected from TBA:
CA District Sacramento Final 1, CA District San Diego Final 1, Wisconsin State
Championship Final 1, and Pacific Northwest District Championship Final 1. Sacramento
was already stored by the teacher experiment; the other three videos are saved in
`datasets/landmark_match_pool_v1/sources/`. Each file was opened with OpenCV after
download: all are 1920×1080, with 5,135–12,871 frames. The public match links and
YouTube source IDs are preserved in the config. No Claude calls or training happened
while collecting this pool.

This gives camera and venue variety for future evaluation and annotation. The videos
are not human-labeled, so they must not enter detector or landmark training until
their labels are checked. `track/final/` remains untouched as the answer key.

## Setup

- Mac. Tools: `brew install yt-dlp ffmpeg`. Python env: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`. Use `.venv/bin/python` for every script.
- API key: `.env` holds `CLAUDE_API_KEY=...`. `track_llm.py` reads it. Never print it, log it or commit it.
- Match video (not in git): `yt-dlp -f 'bv*[height<=1080][ext=mp4]+ba[ext=m4a]' --merge-output-format mp4 -o einstein_final_1.mp4 'https://www.youtube.com/watch?v=EjF9we707DA'`
- Frames are not in git. Make them from the video (838 tracking frames, the clip links, and the pre-match frame):

  ```bash
  mkdir -p track/frames track/clip_frames
  ffmpeg -v error -y -ss 5.5 -to 173.1 -i einstein_final_1.mp4 -vf fps=5 -q:v 2 -start_number 0 track/frames/f_%04d.jpg
  for i in $(seq -f %04g 0 122); do ln -sf ../frames/f_$i.jpg track/clip_frames/f_$i.jpg; done
  ffmpeg -v error -y -ss 5.5 -i einstein_final_1.mp4 -frames:v 1 -q:v 2 start/prematch_full.jpg
  ```

## Pipeline

| Step | Command | Notes |
|---|---|---|
| Score overlay crops | `mkdir -p overlay && ffmpeg -v error -y -i einstein_final_1.mp4 -vf "fps=1,crop=1160:110:380:60" -q:v 2 overlay/o_%03d.jpg` | 1 crop per second of video |
| Read the overlay | `swift ocr_overlay.swift overlay/ > overlay_timeline.csv` | Apple Vision text recognition. Columns: video_s, blue_score, clock, red_score, shift, shift_clock |
| Fuel per period | `.venv/bin/python shift_summary.py` | Moves fuel back 3 s to the period it was scored in |
| Bumper OCR experiment | `ffmpeg ... -ss 3 -to 176 ... -vf "fps=2,crop=1920:540:0:160" field/f_%04d.jpg` then `swift find_bumpers.swift field/ 868,2910,2046,4065,4414,1323 2 > bumper_hits.csv` | Shows that plain OCR cannot name robots: 868 was never read |
| Draw field areas | `.venv/bin/python draw_labels.py start/prematch_labels.json start/prematch_full.jpg start/prematch_labeled.jpg` | Areas are hand-drawn and rough |
| Forward pass | `.venv/bin/python track_llm.py track/clip_frames OUT_DIR --model MODEL --seed start/prematch_labels.json [--actions] [--start N --end N]` | One Claude call per frame. Resumable: skips frames already done |
| Backward pass | `.venv/bin/python backward_pass.py OUT_DIR OUT_DIR_final` | Links boxes into paths; bumper reads anywhere on a path name the whole path |
| Labeled video | `.venv/bin/python render_labels.py track/clip_frames OUT_DIR_final OUT.mp4` | Large bold labels, 5 fps |
| Score a run | `.venv/bin/python compare_runs.py track/final opus OUT_DIR_final sonnet` | Run names must be `opus`, `sonnet` or `haiku` (used for prices) |

## Local dataset preparation

### Published Haiku annotations

`annotations/haiku_training_v1/` contains 4,156 allowlisted saved Haiku annotation
records in 12 JSONL files (about 5.5 MB). The manifest records counts, file hashes,
public sources, original extraction crops/cadence and proposal status. It includes
the two main teacher runs, a single copy of the Einstein tracking audit, the SF
frame proposals, and both appearance-coaching rounds. Raw transcripts, ledgers,
API keys, images, videos, weights and absolute machine paths are excluded.

These records preserve teacher uncertainty and include proposals that never passed
training filters. In particular, hidden robot boxes must not become detector labels,
and raw SF proposals must be replaced with the separately reviewed annotations.
`export_haiku_annotations.py --out NEW_FOLDER` rebuilds the export from existing
local data without API calls; it validates visible boxes, allowlists fields, checks
for credential-like content and refuses to overwrite an existing directory.
See the export's README for coordinate conversions and reproducibility limits.

### Checked-frame dataset export

`prepare_dataset.py` converts the existing tracking JSON into YOLO-format detection
labels and cropped JPEGs. It does not call Claude, read `.env`, install a detector,
or train a model. An offline-data environment needs only:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-data.txt
.venv/bin/python prepare_dataset.py track/clip_frames track/final datasets/checked_clip_v1
.venv/bin/python -m unittest -v test_prepare_dataset
```

Use Python 3.10 or newer for Pillow 12+. On this Mac, Homebrew Python is
`/opt/homebrew/bin/python3`; the system `python3` was Python 3.9. The data requirements
are separate because local data preparation does not need the Anthropic SDK.

Restore the frames with the Setup commands first. If system FFmpeg is unavailable,
`imageio-ffmpeg` in the data requirements supplies a binary; get its absolute path
with `.venv/bin/python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())'`
and use that path in place of `ffmpeg` in those commands. Downloading the video and
extracting frames do not use the Claude API.

Default export behavior:

- Crop full-frame 1920x1080 images to `(0, 110, 1920, 720)`, producing 1920x610 images.
  Translate and clip boxes into that crop, then normalize center/width/height to 0–1.
- Export only `visible=true` boxes. Hidden robots have estimated positions and are
  excluded as detection targets. Visible, partially occluded robots remain included.
- Use one `robot` class. Optional `--classes alliance` produces `robot_red` and
  `robot_blue`; its team-to-alliance map is specific to the documented match.
- Split sorted labeled frames into chronological 70/15/15 blocks. Exclude ten frames
  at each boundary (`--gap-frames 10`), five on each side. For consecutive 5 fps labels
  this removes two seconds per boundary. Sparse source labels produce larger time gaps.
- Require every labeled frame's image, including excluded gap frames; fail rather
  than silently shrink the dataset. Reject invalid visible boxes and image sizes.
- Require a new output folder. Never overwrite existing datasets or source labels.

Output contains `images/{train,val,test}/`, `labels/{train,val,test}/`, `data.yaml`,
and `preview_train.jpg`, `preview_val.jpg`, `preview_test.jpg`. The previews draw boxes
from the exported text labels, allowing coordinate conversion to be checked visually.
`manifest.json` records source paths, source-label SHA-256 hashes, per-frame boxes,
omitted hidden/outside-crop boxes, split membership, and image/box totals. Datasets
are ignored by Git and can be recreated. The YAML contains an absolute dataset path;
regenerate it when moving the dataset to another computer.

The 123-frame answer key is a **pilot dataset**, with small evaluation blocks. A time
gap reduces adjacent-frame leakage, but all blocks still show the same robots and
venue. Evaluate on separate matches/venues before claiming generalization. Once a
frame is used in training, do not report it as an independent answer-key test.
Do not combine other model labels for these same images across different splits.

Detection evaluation must count false positives and missed reference robots as well
as box overlap. `compare_runs.py` is for the existing named-robot tracking output;
it is not a detector precision/recall evaluator, and the dataset export is not a new
tracking run. No model accuracy or inference cost is claimed for this preparation step.

Pilot export `datasets/checked_clip_v1` (2026-11-01, existing answer-key labels,
zero new API calls):

| Split | Images | Visible robot boxes |
|---|---|---|
| Train | 81 | 472 |
| Validation | 8 | 45 |
| Test | 14 | 84 |
| Excluded boundary gaps | 20 | Not exported |

All 123 source label files contained 719 visible boxes and 19 hidden estimates;
601 visible boxes remain after the split gaps. Previews were visually inspected.
Four offline tests cover crop normalization, hidden/invalid boxes, split separation,
exported labels/previews, missing-image rejection, and overwrite prevention. The
existing answer-key video can be regenerated with `render_labels.py` using the
restored clip frames; it is not a local model prediction.

## Local detector training

`train_detector.py` fine-tunes pretrained YOLO26n on the prepared one-class dataset.
Install `requirements-train.txt` using `.venv/bin/pip`. Python 3.15.1, Ultralytics
8.4.197, PyTorch 2.15.0 and torchvision 0.29.2 were used on the 16 GB Apple M5 Mac.
Ultralytics is AGPL-3.0; review its licensing before incorporating this implementation
into a differently licensed distributed application.

```bash
set -o pipefail
.venv/bin/python -u train_detector.py --out runs/local_robot_v1 2>&1 | tee /tmp/auto-scout-train-v1.log
.venv/bin/python evaluate_detector.py runs/local_robot_v1/weights/best.pt datasets/checked_clip_v1 runs/local_robot_v1_test
```

For assistants, run the training command as a background session and keep watching
the log. The script prints a heartbeat every 25 seconds, including during model
download and startup. Initial public weights are downloaded from Ultralytics GitHub
releases. Training data stays local; optional online experiment integrations and
telemetry are disabled. No Claude API calls or key are needed.

Defaults: 40 epochs, 960-pixel square training inputs, batch 4, MPS GPU, seed 0,
workers 0, early stopping patience 12. Validation uses only the validation block.
Best checkpoint selection is based on validation fitness, never test performance.
Horizontal and vertical flips are disabled; the default mosaic augmentation closes
for the final ten epochs. PyTorch warns that some MPS operations are nondeterministic,
so the fixed seed does not guarantee bit-for-bit reproduction. Pass `--device cpu`
only if CPU training is intended. Use a new `--out` path for every run.

Outputs under `runs/local_robot_v1/` include `weights/best.pt`, `weights/last.pt`,
`results.csv`, plots, `args.yaml`, `provenance.json` (including dataset split details),
and `environment.txt` with the installed package versions. Model weights and run
artifacts are ignored by Git. Preserve them locally; a source checkout alone does
not contain the trained model.

`evaluate_detector.py` predicts on the test split at a fixed confidence threshold
of 0.25 and measures one-to-one robot matching at IoU 0.3 and 0.5. It counts every
unmatched reference as a false negative and every unmatched prediction as a false
positive. Precision = TP/(TP+FP); recall = TP/(TP+FN). These are fixed-threshold
detection metrics, not average precision or team identity accuracy. The evaluation
outputs `metrics.json`, per-frame prediction/reference boxes, `preview.jpg`, and
`predictions.mp4`. Orange boxes are predictions; green boxes are the answer key.
The pilot video uses 5 fps, matching the consecutive test frames in this dataset.
Evaluation wall time includes prediction setup, matching, and JPEG rendering, so
it is not a standalone inference speed benchmark.

`compare_runs.py` cannot score this one-class detector meaningfully: it requires
known team numbers. Use the detection evaluator until tracking and team identity
are implemented; do not assign names from the answer key to inflate an identity score.
The test block contains only 14 images from the same match as training. Its scores
do not establish performance on a new match or venue.

### First trained baseline: local_robot_v1 (2026-11-01)

Training stopped at epoch 23 after 12 epochs without improvement in validation
fitness. The selected checkpoint is from epoch 11. The epoch timer reports 235 s;
model startup and final validation add overhead. No new Claude calls were made.
The checkpoint is `runs/local_robot_v1/weights/best.pt` (about 5.2 MiB).

Held-out test results, confidence fixed at 0.25, 14 images and 84 reference boxes:

| Box overlap requirement | Matched robots | Missed robots | Extra detections | Precision | Recall |
|---|---|---|---|---|---|
| IoU >= 0.3 | 83 | 1 | 10 | 89.2% | 98.8% |
| IoU >= 0.5 | 75 | 9 | 18 | 80.6% | 89.3% |

These are robot observations across frames, not 84 different robots. At the stricter
threshold, a poorly localized prediction contributes both an extra detection and a
missed reference. Visual inspection shows extra/overlapping predictions around the
crowded central robots. The baseline detects most robots at loose overlap, but its
precision and box placement still need work. No test-driven threshold tuning was done.

Checked-in summary: `results/local_robot_v1.json`, including checkpoint/dataset hashes.
Local visual artifacts: `runs/local_robot_v1_test/preview.jpg` and `predictions.mp4`;
raw predictions and per-frame counts are in `metrics.json`. The training log is
`runs/local_robot_v1/training.log`; training and evaluation source snapshots are also
saved with the run. Eight offline tests pass for dataset export and detection matching.
Next experiments should use more varied checked labels and a separate-match test,
then add tracking and identity. This pilot does not yet meet the end-to-end scouting target.

Sources: [YOLO26 model documentation](https://docs.ultralytics.com/models/yolo26/),
[Ultralytics training/MPS documentation](https://docs.ultralytics.com/modes/train/).

## Autonomous path animation

### Distant SF robots: camera adaptation (2026-11-05)

The previous SF demo was downsampled to 480p and started during setup, so it lost
fine robot detail and did not cover the correct autonomous window. The replacement
uses a short original 1920x1080 public webcast section (12515..12545 seconds in
`teZtwE8bQqU`), the main-field crop y=300..720, and approximate auto start at local
second 8, checked against the broadcast clock. This source is the official webcast,
not a TBA-provided match link. `configs/san_francisco_qm7_native_camera.json` selects
the local adapted checkpoint and camera-specific tracker thresholds of 0.25. Other
cameras keep v1 and their existing thresholds.

Simply using 1920 inference reduced validation performance, and overlapping tiling
did not improve the old-camera validation sample. These experiments remain diagnostic
scripts (`benchmark_distant.py`, `distant_detector.py`), not the app default. Instead,
Haiku proposed native full-frame SF labels using the same approved $2 ledger. The
agent reviewed the visible robots, corrected missed boxes and empty-floor boxes, and
recorded the annotations in `configs/sf_distant_reviewed_boxes.json`. Raw uncertain
Haiku labels were excluded. No robot is labeled when fully hidden behind a hub.

`export_distant_dataset.py` combines the original 81 training images with five new
SF frames, repeated six times for sampling weight (not 30 independent examples).
One separate SF frame validates and one tests. `train_detector.py` fine-tuned v1 for
18/20 epochs, stopping early and selecting epoch 6. The model and training log are
in `runs/local_robot_distant_sf_v1/` and `logs/local-robot-distant-sf-v1.log`.

At fixed confidence 0.25 / IoU 0.5, the reserved SF test frame retains all 5 visible
robots while extra detections drop from 4 to 1. In the rebuilt 200-frame tracking
demo, all 14 far-side observations across seven reviewed timestamps match, including
4/4 far-side observations on the two times excluded from training, with no extra
far-side detections. Those two times match all 10 visible robots, with one duplicate.
These are small same-camera, agent-reviewed checks, not independently human-verified
ground truth or proof about every frame. `evaluate_distant_tracking.py` exports the
timestamp-by-timestamp counts.

The combined 15-image test has 75 TP / 6 FP / 14 FN versus the baseline's 79 / 23 / 10
at IoU 0.5. Because the adapted model loses recall on the old Einstein camera, it is
used only by the SF profile. The original v1 remains the global default. Shared round
API spending is $0.0420565 plus the retained $0.05 uncertain reservation, within $2.
The new native demo, score files and measured limitations are linked in
`results/distant_sf_v1.json`. Generated videos and checkpoints remain local and ignored.

### Local visual memory (2026-11-15)

`auto_paths.py --teams ROSTER --visual-memory` now runs an offline forward memory
pass before backward team naming. Each state keeps a spatial HSV appearance
signature, motion, size and repeated bumper-color votes. One-to-one assignment
rejects ambiguous matches; losses of at least 0.5 seconds require stronger
appearance agreement. States expire after two seconds. Hidden position estimates
are dashed, excluded from `frames[].robots`, and never scored as detections.
Later repeated OCR/accepted identity evidence names the compatible earlier path.
Unknown robots remain in debug rather than receiving forced names.

The output is `memory/teams/animation.html`; root and `teams/` retain the original
anonymous and OCR-only results. The tracking video retains raw detector IDs and
the viewer says so. The trained appearance metric is used when
`runs/memory_appearance_v2/appearance.npz` exists; otherwise spatial histograms
work without learned weights. `--memory-appearance FILE` selects it explicitly.

```bash
# Offline appearance training from accepted teacher/OCR tracks, not the answer key.
.venv/bin/python train_memory_appearance.py --paths runs/haiku_identity_round2/paths.json --video einstein_final_1.mp4 --out runs/my_memory_metric
# Glendale profile selects the camera-specific locally trained detector.
.venv/bin/python auto_paths.py datasets/scout_VZCS8a4rRn0/source.mp4 --calibration configs/glendale_qual5_camera.json --teams 9772,9696,3328,5089,11024,3501 --blue-teams 9772,9696,3328 --red-teams 5089,11024,3501 --visual-memory --out runs/my_glendale_memory
```

The expanded appearance set has 159 training crops and 67 later same-track test
crops: 65/67 agree with their pseudo-labels. This is not independent identity
accuracy. The final Einstein memory replay retains 229/229 correct matched names
and 39.4% reference coverage. A trial with weaker long-gap matching introduced
five wrong names and was rejected; stricter appearance matching removed them.
A birth filter that reduced coverage was also rejected and corrected using
repeated later identity anchors. Full occlusions and similar-looking teammates
remain limitations; this is not complete six-robot match tracking.

Additional Glendale training used 12 public-video frames proposed by Haiku and
visually reviewed by the coding agent (`configs/glendale_teacher_review.json`).
Eight independent training frames are sampled four times each alongside the
original dataset; two frames select the checkpoint and two are held out. After
20 epochs, the held-out Glendale counts at IoU 0.5 improve from 9 true positives,
4 false positives, 3 misses to 12 true positives, 0 extras, 0 misses. These are
only two nearby same-camera frames with agent-reviewed labels, not an independent
human benchmark. Across all 96 original-plus-Glendale test boxes, the new model
has 82 matches, 12 extras, 14 misses versus 83/23/13 before. Therefore the original
Einstein checkpoint stays the default; Glendale uses its own profile/checkpoint.
Videos, datasets and weights remain local and ignored by git.

The user raised the shared coaching cap from $2 to **$4 total**. All additional
labels and the two final temporal reviews use that same locked ledger in
`datasets/identity_coach_v1/ledger.json`, including the retained $0.05 uncertain
reservation. `review_local_memory.py --round 1|2 --execute` samples different
temporal pairs in two separate Haiku requests. Reviews are fallible supplemental
opinions; they do not replace scoring against `track/final/`. Paid labeling via
`prepare_glendale_teacher.py --execute` requires cost/cap approval first.

Final Glendale output: `runs/glendale_local_memory_final/memory/teams_alliance/`.
Providing the two alliance rosters resolves all six names, including the partly
hidden 3328, through existing color/leftover deduction. Both final Haiku reviews
rate the result mixed, with no confirmed swaps and some visibility uncertainty.
The coding agent checked full-resolution video time 24 s: visible 3501 and 5089
bumper numbers agree with the adjacent named boxes. This is a spot check only.
See `results/local_visual_memory_v1.json` for scores, review text, spending and
artifact paths. All 56 unit tests pass.

### Direct Haiku path comparison (2026-11-15)

`haiku_path_demo.py` tracks the public Glendale Qualification 5 clip directly with
Haiku 5.5, at 5 fps for the same video interval 6–26 seconds as the local demo.
It supplies the current/previous images, prior predicted state and actual alliance
rosters; it does not supply the local model's predictions or Glendale reference
labels. The existing backward pass then votes over later bumper reads. Both runs
share the same approximate field calibration, so differences in paths do not
establish field-position accuracy.

```bash
# Paid, after approval: estimated $0.10–$0.25; shared existing $4 cap.
.venv/bin/python -u haiku_path_demo.py --execute 2>&1 | tee logs/glendale-haiku-demo-v1.log
# Offline rebuild, including synchronized video + field animation:
.venv/bin/python haiku_path_demo.py --render-only
```

Outputs are in `runs/glendale_haiku_demo_v1/`: `demo.mp4` combines labeled video
and the field pane; `animation.html` provides synchronized interactive playback;
`forward/`, `backward/`, and `teacher/` retain prediction provenance. Hidden
positions are estimated, not observations. Invalid responses are quarantined;
API failures stop without automatic retries and retain uncertain reservations.
The shared ledger and per-run billing summary record actual charges. The optional
held-out spot check uses only the video-time-25-second test image with existing
agent-reviewed boxes; it is neither a human identity benchmark nor an independent
venue evaluation. `track/final/` is for Einstein, so it cannot score this match.

The completed 100-frame run cost $0.04716, bringing the shared recorded ledger to
$0.09934 plus its retained $0.05 reservation. No frames were quarantined. On the
single held-out video-time-25-second frame, Haiku matched 5/6 reference boxes with
no extra detections at IoU 0.5; the Glendale-specific local model matched 6/6 on
that same frame. Haiku missed the partly hidden blue 3328 in most of the clip.
The backward pass changed 35 names, so six roster entries must not be treated as
six verified identities. A full-resolution spot check at video time 24 s confirms
the displayed 3501/5089 bumper numbers. See `results/glendale_haiku_demo_v1.json`.

### Haiku appearance coaching experiment (2026-11-05)

The user approved a new **$2 total cap** for identity coaching. `coach_identity.py`
uses saved public Einstein match crops and the existing `start/robot_looks.json`
descriptions, without sending the checked answer key. It asks for identities from
two separate temporal crop groups per track; round 2 selects sharper crops from
temporal bins. Requests use Haiku only, disable automatic retries, cache responses,
and reserve $0.05 before each request in a locked ledger. An interrupted request
retains its reservation. Both rounds and optional detector grading share that ledger.
The earlier documentation had reversed the Einstein alliance rosters; blue is
868/2910/2046, red is 4065/4414/1323, as recorded in `track_llm.py`.

```bash
# Paid: run only after cost/cap approval. These are the recorded pilot inputs.
.venv/bin/python coach_identity.py --out datasets/identity_coach_v1 --round 2 --base-evidence runs/team_paths_free_evidence_pixels_v1/replayed_color_evidence.json --execute
# Offline: train a small local appearance gallery from the accepted identities.
.venv/bin/python train_identity_gallery.py --named-paths runs/haiku_identity_round2/paths.json --crops runs/team_paths_free_evidence_pixels_v1/ocr_crops --out runs/local_identity_gallery_v1
```

Round 1 at a 0.9 teacher-confidence gate did not increase coverage. Round 2's
offline replay used the existing resolver's 0.8 gate and still required two
supporting crop groups. `compare_runs.py` and `evaluate_team_paths.py` measured
229/229 correct identities on matched boxes versus 224/224 before. Coverage rose
from 38.6% to 39.4% of 581 visible reference observations; four teams were resolved,
including 2910. This is a small same-match experiment, with two remaining teams
unresolved. It does not establish generalization or complete scouting accuracy.

The local HSV spatial appearance gallery used 49 training crops and 47 held-out
crops from accepted tracks (2046, 2910, 4065, 4414). It agreed with their pseudo-labels
on 46/47 held-out crops (97.9%). This is same-track teacher/OCR-label agreement,
not independent team accuracy: unseen teams, background cues, and varying views
remain untested. Its `gallery.npz` and `metrics.json` are in
`runs/local_identity_gallery_v1/`. It remains experimental and is not wired into
automatic identity assignment.

`--grade --execute` asks Haiku to review four local detector frames separately.
The first grader version mixed original and resized coordinates and produced one
truncated response, so it is excluded from numerical conclusions. The corrected
version sends matching image/box coordinates and structured responses. Teacher
opinions supplement the checked answer-key scores; they do not replace them.

Final recorded pilot spend: **$0.0311586**, plus a retained **$0.05 reservation**
for the interrupted request, within the approved $2 total cap. The corrected teacher
review flagged possible duplicates/background detections and misses in four frames;
these are qualitative diagnoses, not detection truth. See
`results/haiku_identity_coaching_v1.json`. No training or paid job remains running.

### Team-number paths

Add `--teams COMMA_SEPARATED_ROSTER` to `auto_paths.py` to run local bumper OCR
after tracking. The release launcher source also accepts this flag. The [local OCR backend](#local-ocr)
makes no paid requests. Existing v0.1.0 release downloads predate this change.

For saved detections, run:

```bash
.venv/bin/python team_paths.py runs/auto_paths_youtube_demo/paths.json --video einstein_final_1.mp4 --teams 868,2910,2046,4065,4414,1323 --blue-teams 868,2910,2046 --red-teams 4065,4414,1323 --out runs/my_team_paths
```

The video must be the original full-frame source at the same timeline/resolution.
`team_paths.py` samples crops no more often than every 0.5 seconds per anonymous ID.
`read_team_numbers.swift` reads text locally. Exact roster numbers and unique
two-or-more-digit roster fragments (for example `13` for 1323 only when no other
roster team contains it) at confidence >=0.8 count, with at least two distinct crop
times. Supplying both three-team alliance rosters enables repeated high-confidence
bumper-color evidence, but color never names a robot alone: it can only join a close
same-color fragment to an OCR anchor, or infer the third team when exactly one
same-color unresolved track remains after the other two teams are anchored. Supported
competing numbers reject the whole track; overlapping fragments claiming one team
reject that team's grouping. This guards some errors but repeated OCR mistakes and
unobserved tracker swaps can still cause incorrect assignments. OCR reads are evidence,
not verified identities.

`animation.html` and MP4/GIF show one path per resolved team. `debug/` keeps the
original anonymous paths and video; the video retains anonymous labels. `paths.json`
records source IDs, unresolved counts and conflicts, while `evidence.json`,
`crop_manifest.json` and `ocr_crops/` expose every number read for review.
Observed paths remain solid. Gaps up to two seconds with displacement <=20 field
percentage units per second use dashed straight estimated joins. Longer gaps remain
unknown; no positions are fabricated there. The six-team roster alone does not infer
an unreadable number. `--evidence` reuses saved reads without rerunning OCR.

**Free-evidence v3 check (2026-11-05):** unique partial reads, repeated bumper-color
filtering, close same-color fragment joins, and the strict leftover-team rule were
implemented locally. A replay against the checked Einstein clip used the saved Vision
reads plus 221 newly measured color observations: it still resolved 2046, 4065 and
4414, with 224/224 matched identities correct and 38.6% named-reference coverage.
No candidate met the strict join/leftover conditions, so coverage did not increase.
This is intentional: the rules must not manufacture names merely to improve a metric.
The measured record is `results/team_paths_v3_free_evidence.json`; new API cost $0.

The joined-path matcher uses up to half a second of recent motion to reconnect
fragments across gaps up to two seconds. A link must be the unambiguous best match
in both directions and have matching bumper-color evidence. The whole chain must
remain free of overlapping time ranges and competing team identities; OCR-conflicted
tracks are excluded. An anchor anywhere in a chain can name earlier and later pieces.
Color is now collected on every local OCR run. Without explicit alliance rosters,
repeated OCR plus color can establish an anchor's alliance for continuation; the
third-team deduction still requires a complete three-team roster, two other teams
actually visible at the same timestamps, and spatially separate observations.

`path_stitching.py` fills only bounded short gaps between observations, without
extrapolating before or after a path. JSON points carry `estimated: true`; the HTML,
MP4 and GIF show dashed estimated segments and hollow estimated markers. Original
anonymous fragments remain available in `debug/`. This improves path continuity,
not the detector's ability to see an occluded robot.

Replay on Glendale Q5 reconnects track 7 to team 3501's tracks 39 and 72. Its path
changes from 128 observed points to 172 observed points plus 20 estimated points.
This is visually reviewed illustration, not independently scored identity accuracy.
The Einstein answer-key replay remains 229/229 correctly named matched observations
and 39.4% named-reference coverage; interpolation does not count as new detections.
New outputs: `runs/glendale_qual5_combined_paths_v2/` and
`runs/einstein_combined_paths_v2/`. New API cost $0. The release builder includes
the new stitching module; the existing published release has not been replaced.

Four additional offline tests check fragment merging, independent votes, conflicting
numbers and simultaneous duplicate team assignments; all 32 tests pass.

Demo result: `runs/team_paths_v2/` sampled 238 crops and resolved 2046 (IDs 1/20),
4065 (ID 8) and 4414 (ID 7). The other three teams remain unresolved. Against 100
answer-key timestamps, 224 of 226 named detections matched at IoU >=0.3 and all 224
had the correct identity. Correct named coverage was only 224/581 visible reference
boxes (38.6%); accuracy on resolved boxes alone must not be advertised as full tracking
accuracy. `evaluate_team_paths.py` exported the run and invoked `compare_runs.py`;
metrics and comparison are in `runs/team_paths_v2_score/`. New API cost: $0.
The launcher source selects the demo roster automatically on macOS and opens the team
pane; other interactive runs can enter a roster. The existing downloadable release
has not been replaced.

`auto_paths.py` accepts a YouTube video link or a local video and produces an
autonomous-window tracking video and a 2D path animation. It uses the preferred
local v1 detector plus ByteTrack, not Claude. Install `requirements-paths.txt`.
The trained weights are ignored by Git: pass `--weights` to an existing local
checkpoint, or use the default `runs/local_robot_v1/weights/best.pt`.

```bash
# Documented match: includes an approximate camera preset and start at video 5.5 s.
.venv/bin/python auto_paths.py 'https://www.youtube.com/watch?v=EjF9we707DA' --out runs/my_auto_paths

# Existing video, explicit calibration, optional answer-key comparison:
.venv/bin/python auto_paths.py einstein_final_1.mp4 --calibration configs/einstein_final1_camera_v2.json --out runs/my_local_paths --reference track/final

# Other camera: prepare a clickable reference image, then export camera.json.
.venv/bin/python auto_paths.py 'YOUTUBE_URL' --prepare --auto-start VIDEO_SECONDS --out runs/camera_setup
# Open runs/camera_setup/calibrate.html, select four matched floor landmarks,
# set their field percentages and the camera crop, and download camera.json.
.venv/bin/python auto_paths.py runs/camera_setup/source.mp4 --auto-start VIDEO_SECONDS --calibration /path/to/camera.json --out runs/calibrated_auto
```

Every output directory must be new. Default autonomous duration is 20 s, sampled
at 10 fps; `--auto-start` and `--duration` select the video window. There is no
automatic match-clock reading or replay/camera-change detection in this utility.
For an unknown YouTube link, a start time and camera calibration are required;
the built-in preset is selected only for video ID `EjF9we707DA`.

Output files:

- `animation.html`: offline canvas pane with play/pause, scrubber, speed, trail-length,
  and track visibility controls; paired with `tracking.mp4` for video evidence.
- `paths.mp4`, `paths.gif`, `paths_preview.png`: rendered 2D animation and still.
- `paths.json`: timestamped detections, full-frame boxes, normalized positions,
  anonymous track IDs, calibration, input/model hashes and optional reference scores.
- `calibration.json`, `calibration_preview.jpg`, `bytetrack.yaml`: run configuration.
- `calibrate.html` from preparation mode: click four coplanar floor landmarks and
  enter their matching normalized top-down coordinates to export a calibration file.

The pane and exported video/GIF draw two color-coded hubs/baskets and four ramps
as static schematic landmarks, with a center line and robot paths overlaid. No fuel
is drawn in the 2D pane (the original video naturally still shows fuel). The same
`field_elements` metadata in `paths.json` supplies both renderers. These are illustrative
normalized footprints, not surveyed dimensions, obstacle collision checks, or a change
to the camera calibration. Hub/bump arrangement follows the
[FIRST manual sections 5.4 and 5.5](https://firstfrc.blob.core.windows.net/frc2026/Manual/HTML/2026GameManual.htm).

`--render-paths PATHS_JSON --out NEW_DIRECTORY` re-renders saved coordinates using
the current field drawing. It copies the existing tracking video and calibration
assets when present, does not load a model, and makes no download or API requests.
Existing output folders are preserved. The field-element demonstration is saved
under `runs/auto_paths_field_elements_v2/`; its tracks and video detections are identical
to `runs/auto_paths_youtube_demo/`. The 200-frame, 10-fps export and absence of fuel
elements were verified, and all 28 existing tests pass.

The homography maps each bounding box's bottom center to normalized field percentages
(0–100 on each axis), not meters. Four image/field correspondences must be in matching
convex order. The demonstration preset comes from the rough neutral-zone polygon in
`start/prematch_labels.json`; it is explicitly approximate, not surveyed geometry.
Only use it for that fixed camera. Camera motion, robot heights and occlusion can
distort projected positions. Out-of-field projections are omitted rather than clamped.

ByteTrack runs on the cropped field view at detection confidence 0.1, with new-track
threshold 0.4 and a one-second lost-track buffer. IDs are anonymous observations,
not verified team numbers. Occlusions, false detections and association errors can
create more than six IDs. Tracks with fewer than three projected observations are
omitted by default. Trails break across gaps >0.6 s or jumps >25 normalized units;
the viewer does not join those gaps into an invented continuous path.

Checkpoint test on 2026-11-02: actual YouTube download, 200 frames over video seconds
5.5–25.5, 20-second animation. There were 23 observed IDs, 19 with in-field points,
and 16 displayed tracks after filtering; 41 observations projected outside the field.
This demonstrates the end-to-end utility, not reliable six-robot identity tracking.
Against 100 matching answer-key timestamps at IoU 0.5: 515 TP, 46 FP, 66 FN,
91.8% precision and 88.6% recall. At IoU 0.3: 549 TP, 12 FP, 32 FN (97.9% precision,
94.5% recall). Those scores measure tracked boxes, not 2D-position accuracy. No field
ground truth exists here, and `compare_runs.py` requires team names, so the utility
uses the anonymous detection evaluator instead. Twenty-eight offline tests pass.

Example artifacts are in `runs/auto_paths_youtube_demo/`; run log is
`/tmp/auto-scout-youtube-path-demo.log`. A local-file test caught a PIL list-color
rendering error, which was fixed before the successful YouTube test. Calibration
preparation was exercised on the saved video. Browser checks confirmed field drawing,
play/pause, speed selection, track visibility and the pane's time slider. Video
scrubbing did not follow the slider in the local HTTP preview; synchronized seeking
still needs verification with a server that supports video byte ranges.

Sources: [Ultralytics tracking](https://docs.ultralytics.com/modes/track/),
[OpenCV homography](https://docs.opencv.org/4.x/d9/dab/tutorial_homography.html).

## Desktop app (2026-12-13)

`app/` is a cross-platform desktop front end for the local identity → map pipeline. No Claude calls.

| File | Role |
|---|---|
| `app/main.py` | Starts the backend on a free 127.0.0.1 port, opens a native window with pywebview (`--browser` for the default browser, `--no-window --port N` for server only). Closing the window stops a running job. |
| `app/backend.py` | Standard-library HTTP server: serves `app/ui/`, serves `runs/` with byte ranges (reuses `serve_runs.RunHandler`), and a JSON API. Jobs run one at a time as subprocesses of the same interpreter, with output in `logs/app_<name>.log`. |
| `app/ui/` | Plain HTML/CSS/JS (no build step): **Maps**, the map viewer (the run's own `animation.html` in a frame), **New map** and **Jobs**. |
| `app/build_macos.sh` | Builds `dist/Auto Scout.app`: Info.plist, icon (`app/make_icon.py` → `.icns`), a compiled Swift launcher (`app/macos_launcher.swift`) and an ad-hoc signature. |
| `app/launch_windows.bat`, `app/launch_linux.sh` | Windows and Linux launchers; `--install` adds a Linux menu entry. |
| `requirements-app.txt` | `pywebview`, `scipy`, `pillow`. |

API: `GET /api/state` (matches = `configs/identity_*.json`, calibrations = `configs/*camera*.json`
with `image_points`, videos = `*.mp4` in the repo root, identity runs, maps, jobs), `POST /api/jobs`,
`GET /api/jobs/<id>`, `POST /api/jobs/<id>/cancel`, `POST /api/share` (writes
`runs/<map>_share.zip` with `animation.html`, `team_boxes.mp4`, `paths.mp4`, `paths.json`,
`calibration_check.jpg`) and `POST /api/reveal`. POSTs from another web origin get 403. Names must
match `[A-Za-z0-9][A-Za-z0-9_-]{0,60}`, and existing output folders are never overwritten.

A **New map** job is `consistent_ids.py local` → `consistent_ids.py solve` → `gap_bridge.py` →
`identity_paths.py`. With **Reuse**, only the bridge (if that run has none) and the map steps run.
Finished folders get an `app_run.json` recording the inputs. Maps whose `identity_note` comes from
`consistent_ids.py`, or with `app_run.json`, are listed first; older experiment maps are folded away.

### Mac release (2026-12-13)

`release/build_mac_release.py VERSION` makes `dist/Auto-Scout-VERSION-mac.zip` (about 13 MB):

- `Install Auto Scout.command`, `README.txt` (plain-language steps for non-coders) and `LICENSE.txt`.
- `payload/`: every git-tracked file, both detector weights (`runs/*/weights/best.pt`, not in git),
  `bin/read_team_numbers` and `bin/read_overlay_tokens` compiled for arm64 macOS 13+, and an
  `Auto Scout.app` template (compiled launcher and icon).

The installer needs only Python 3.11+ (it opens python.org if none is found; it skips `/usr/bin/python3`
when Xcode tools are missing, because that stub pops up an Xcode install). It copies the payload to
`~/Auto Scout` with rsync (so updates keep `matches/`, `runs/` and `.venv`), creates `.venv`, installs
`requirements-desktop.txt` (logged to `logs/install.log`), copies the app to /Applications (or
~/Applications), points its `AutoScoutRepo` key at `~/Auto Scout`, signs it ad hoc and opens it. The
home folder needs no privacy prompt, unlike Documents. For testing, `AUTO_SCOUT_HOME`, `AUTO_SCOUT_APPS`,
`AUTO_SCOUT_NO_PAUSE` and `AUTO_SCOUT_NO_OPEN` override the folders and skip the pause and launch.

`swift_tools.swift_tool(name)` runs the compiled Vision helper from `bin/`. It compiles with `swiftc`
only when the binary is missing or older than its `.swift` source and `swiftc` exists, so friends do not
need Xcode. Bumper OCR in `consistent_ids.py` now uses it too (it used to run `swift` as an interpreter).
Intel Macs are not supported (no current PyTorch builds). For Windows and Linux see [local OCR](#local-ocr).

### Scout a match (2026-12-13)

Any REBUILT match video, end to end, local and free:

1. `scout_match.py prepare --name N --source URL_OR_FILE` downloads with yt-dlp (1080p max) or copies
   the file to `matches/N/video.mp4`. It cuts the overlay band (x 400-1520, y 0-230) at 1 fps and reads
   text with `local_ocr.read_tokens` using the original full-frame coordinates. In
   `parse_tokens`, the clock is an `m:ss` token within 120 px of center; the scores are large 1-3 digit
   tokens 50-230 px from center; the team numbers are the 2-5 digit runs 175-540 px from center below
   y 70 (logos add stray letters). The teams are the most common triple per side. **Auto start** is 1 s
   before the clock first shows 0:19 (it shows 0:20 until 19 s remain), refined at 5 fps. On Einstein
   this gives 6.4 s; the repo's older 5.5 s was a pre-match frame. NorCal QM3 gives 6.0 s. It writes
   `timeline.json` (clock and scores per second), `frames/` (5 fps, 1920x1080, from auto start, 165 s)
   and `match.json`. Both test videos read all six teams correctly; the prepare step takes about 40 s
   plus the download.
2. Calibration: `field_calibration.py` lists 11 REBUILT floor landmarks (7 core, 4 optional) with manual
   coordinates. The app shows a frame with a 4x magnifier; you click them in order or skip hidden ones,
   and every click refits the homography and redraws the field on the frame (fit error per landmark in
   inches). `default_crop` sets the detector region from 130 px above the projected far guardrail down
   to the broadcast split at y 720. NorCal QM3, clicked from zoomed views: worst landmark 2.8 in.
   You can also reuse another calibration from the same venue and camera.
3. `scout_match.py config` (or **Start scouting**) writes `matches/N/match_config.json`: frames,
   `t0` = auto start, crop, roster and detector `runs/temporal_multicamera_v1` (multi-venue). Then
   `consistent_ids.py local/solve` → `gap_bridge.py` → `identity_paths.py` (auto window) →
   `scout_report.py`.

The scout's map step runs `identity_paths.py --duration 163`, so the map covers the whole match
(`paths.json` stores `auto_duration` 20). The viewer then shows a **Show** dropdown, Auto or Full
match (`#full` in the URL opens it in full-match mode). Full match switches the trail to 5 s and the
clock says auto, pause or teleop. Maps of 20 s or less (New map) show no dropdown. `paths.gif` and
`paths_preview.png` still show auto only. NorCal QM3: the full-match map took 117 s (the 20 s one took
13 s), mostly drawing team boxes on 815 frames, and `team_boxes.mp4` is 20 MB.

`scout_report.py` projects every named box for the whole match and reports per robot:

- **Auto (0-20 s):** start position in Lovat terms, whether it left the alliance zone (past its hub's
  far face) and reached the center line, crossings and distance seen.
- **Teleop (23-163 s):** share of visible time in its own zone, the neutral zone and the opponent's
  zone, hub-line crossings split into trench and bump, distance seen, and how visible it was.
- **Alliance scores** after auto (+3 s) and final, from the overlay.
- `lovat_draft`: START_MATCH plus CROSS events with LEFT/RIGHT_TRENCH/BUMP. Left and right are from the
  robot's own driver station: blue's left is the far side of the main camera, red's left is the near side.
  It is only a draft and is not uploaded.

Crossings: a pass through either hub's 47 in column between two sightings at most 4 s apart. It is
"seen" if they are at most 0.6 s apart, otherwise "guessed". Single-frame jumps over 70 in are dropped.
Not measured yet: fuel per robot, intake, defense quality and climbs. Use official data for climbs.
Moves faster than about 21 ft/s (250 in/s) are ignored in distance, crossings and the drawings. They
come from a name briefly sitting on the wrong robot.

**First end-to-end run through the app (NorCal QM3, from the YouTube link):** download plus overlay
took 36 s and read all six teams and auto start 6.0 s. Calibration from 7 clicks: worst 2.8 in.
Scouting took about 13 min (appearance training was slower on this match: 4,914 crops). The overlay
gave final 246-571 and 46-130 after auto. Robots were visible 40-86% of teleop. 2204 was never named
during auto, so its auto fields say "unknown". Naming is weaker at this venue than at Einstein
(about 63% of full-match boxes named in the earlier NorCal run).

**Why naming takes ~8 min now (it was ~1 min for the old auto map).** The old `auto_paths.py` ran the
detector on the 20 s auto window only (about 100 frames). `consistent_ids.py` names robots over the
whole match (about 830 frames), because bumper reads and appearance from later in the match are what
make names consistent. Einstein timings: tracking 60 s, bumper OCR 90 s, **appearance training 310 s**,
solve 3 s, gap bridge 14 s, map 13 s. Shorter training: 800 steps took 225 s and scored 588 correct /
0 wrong (vs 595 / 0); 400 steps took 106 s and scored 563 / 15 wrong / 2 switches. The app's
**Quicker naming** box uses 800 steps; the default stays 1200.

**Why the Mac app has a compiled launcher.** macOS blocks a shell-script `.app` from reading
`~/Documents` (where this repo lives) and does not ask, so it exited at once. The Swift launcher is
a real app binary: macOS can ask once for folder access, and the Python child shares the permission.
Unsigned apps also do not launch, so the build adds an ad-hoc signature (`codesign -s -`). The app
points at this project folder; if you move the folder, build again.

**Cross-platform status.** The backend, UI and pipeline are plain Python and HTML. pywebview uses
WebKit on macOS, Edge WebView2 on Windows and GTK or Qt WebKit on Linux, and falls back to the
browser. Windows and Linux launchers use the project virtual environment. The portable OCR
path was exercised on macOS CPU. Windows, Linux and CUDA still need hardware testing.

## Local OCR

`AUTO_SCOUT_OCR=auto` uses Apple Vision on macOS and RapidOCR elsewhere. To force the
portable path on macOS, install `requirements-ocr.txt` and set `AUTO_SCOUT_OCR=rapid`.
`vision-single` restores the original Swift per-crop bumper reader for comparisons.
Saved `evidence.json` and `timeline.json` take precedence. Use a fresh run or match directory
when changing the backend. No images leave the computer.

For an NVIDIA machine, activate the project virtual environment and install a compatible
CUDA and cuDNN runtime. Follow the [ONNX Runtime compatibility table](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html).
After installing desktop requirements, replace the CPU package in that environment.
The two variants share the same Python import path.

```sh
python -m pip install -r requirements-desktop.txt
python -m pip uninstall -y onnxruntime
python -m pip install onnxruntime-gpu
```

Check the log for `CUDAExecutionProvider / CUDAExecutionProvider` for the detector and
recognizer. The code checks the active providers after creating both sessions. A CPU
entry means that stage is running on CPU. Reinstalling desktop dependencies can restore
the CPU package. These settings apply to OCR only.

**How batching works.** Keep the lower 66% of each saved robot crop, where the bumper
usually sits. Pack crops in sorted filename order into a 6 by 10 grid of 160 by 96 pixel
cells. Reject boxes spanning cells, centered on padding or assigned to unused cells.
If any roster number has fewer than three distinct crop matches at confidence 0.5 or
higher, run a second pass with 4 by 6 cells of 256 by 160 pixels. Keep the highest
confidence for each crop and number pair across passes. The three-crop threshold is a
heuristic. Some numbers may still be unreadable. The solver continues to use exact
roster matches and bumper color. The overlay parser keeps missing digits unknown.

**2026 replay on Apple Silicon.** Baseline times come from the original application
logs. The replay regenerated crops and local OCR evidence from the same frames and
tracklets, then reran the identity solver with the original appearance embeddings.
Timings exclude tracking, training and solving. They are single observations under
different system loads. The crop + OCR columns include crop export and color checks.

| Match | Old crop + OCR | New crop + OCR | Old → new exact roster hits | Same label, including unknowns |
| --- | ---: | ---: | ---: | ---: |
| Glendale QM8 | 132 s | 63.9 s | 420 → 492 | 4,548 / 4,548 |
| NorCal SF7M1 | 157 s | 109.9 s | 239 → 264 | 4,303 / 4,316 |

Hits count unique crop and roster number pairs at confidence ≥0.5. On Glendale the OCR
portion took about 26 s versus 112 s previously. On NorCal it took about 85 s versus
131 s. Compact cells alone lost 254 and 1323 on NorCal and changed hundreds of
assignments. The retry recovered 20 direct reads for 254. Neither the original nor the
new reader got a direct hit for 1323. Twelve previously named detections became
unknown and one changed teams. The old labels are a stability check with no independent
identity ground truth. `compare_runs.py` also reported 100% rounded agreement on
overlapping named boxes after filtering unknowns. The table includes unknowns and
compares every detection by frame and track ID.

A separate CPU RapidOCR check on 16 one-second Glendale QM8 overlay frames recovered
both rosters on all 16 and both scores on 10. The 360-crop sample yielded 66 distinct
roster hits after retry. This check does not measure accuracy or RTX performance.

## Autonomous route library

The app serves /auto-paths from auto_routes.py and auto_routes.html. It selects
one report per 2026 event and TBA match key, preferring the most recently
modified attempt. The viewer recomputes on opening. Individual reports created
after this change also store auto.standardized on each robot.

The 100 samples cover [0,20) seconds at 5 Hz. Positions are inches from the
team's wall and driver-left rail. Red coordinates rotate by 180 degrees.
An isolated spike is dropped when both jumps exceed 50 inches and the two
neighbors are at most 60 inches apart. The terrain planner fills feasible
bounded gaps. Estimated ticks never increase coverage or pairwise overlap.
The displayed path breaks at unsupported gaps and when a straight segment
between resampled estimates would cut an obstacle.

The opening lane uses at least two plausible samples in the first second.
Three consecutive samples beyond the neutral edge of the hub plus six inches
count as a neutral visit. Three back inside the alliance zone count as a
return. A missing exit lane stays unknown. The camera sequence names crossings
by near/far. The standard sequence uses driver left/right for comparisons.
Each crossing requires sightings on both sides of a 24-inch band centered
on the hub line. Tildes indicate estimated crossings. Dip means a sustained
neutral visit. Depot means visiting within 52 inches of the wall and within
36 inches of the depot centerline. Neither establishes intake. Shoot? needs
arrival from over 40 inches away, five measured samples within a 24-inch
spread at home away from the depot and tower, and an alliance score rise
within two seconds supported by adjacent overlay readings in timeline.json.
No individual points are assigned. Partners or penalties can cause false
positives. Stationary preloads and shooting on the move may be missed.

Grouping requires at least 60 original samples, a usable start and finish,
no gap beyond three seconds, no remaining short implausible jumps and no
excursion beyond midfield by over 50 inches. Each new route joins the closest
compatible group in match order. Every pair must agree on lane and motion
type and have at least 50 shared ticks, median offset at most 48 inches and
90th percentile at most 95 inches. The most central actual path represents
the group. Pattern numbers are local to the team, sorted by frequency, and
can change as more matches arrive.

Glendale replay used 73 older reports with 438 robot appearances. 140 passed
the grouping checks. Of 74 groups, 24 contain multiple matches across 20 teams.
The remaining 298 appearances need review, including 63 with no auto path.
This sample favors visible home-zone routes and does not validate the identity
of the robots. Earlier reports do not gain the new field filter retroactively.

## Tournament heatmaps

The Heatmaps page at /heatmaps reads /api/heatmaps and refreshes every
30 seconds between playbacks. It uses team paths in TBA-keyed 2026 map
folders, with one readable attempt per scheduled match, newest first.
A revision check avoids transferring unchanged data. Per-run conversions
are cached in memory by path, modification time and size. Reopen the app
if only a supporting calibration or prediction folder changes. The command
in README creates a standalone snapshot with no server dependency.

Heat is cumulative robot-seconds inside a 24-inch radius on a two-inch
grid. The color maximum is local to the selection. Comparing two exports
requires reading their legends. Sample weights use the recorded frame
rate. At most one point per tick earns time, prioritizing direct, recovered
and then estimated positions. Extra vertices keep the path around obstacles
without extra occupancy. Unknown time is the recorded duration less all
three categories, including any categories currently switched off. Red
paths rotate 180 degrees in the own-wall view. The broadcast view keeps
blue at left. Full match includes the three seconds between auto and teleop.

The Glendale snapshot contains 73 matches, 438 roster appearances and 37
teams. Six auto-only maps (QM7–12) were expanded from existing full-match
predictions and calibration after checking the start and roster. The
original maps are untouched. Team 8033 in QM71 had 125.4 seconds tracked,
14.8 recovered, 10.6 estimated and 12.2 unknown. These durations describe
coverage. The heatmap cannot confirm robot identity or defensive intent.

## Full-field fuel replay

Run `.venv/bin/python fuel_tracks.py matches/2026cagle_qm12b --out runs/2026cagle_qm12b_balls`.
Supply `--ocr path/to/lovat.json` if the raw overlay counter file is elsewhere.
The app uses a separate _balls directory and preserves previous _fuel exports.
Replay requires video.mp4 at its original relative path. The app does not
enable this stage by default in tournament runs.

The tracker samples at 30 Hz across the field-camera band, y=142 through
849 in a normalized 1920 × 1080 image. For touching yellow regions it finds
separated distance-transform peaks. Field calibration bounds floor candidates.
Camera shifts are compensated during matching and reversed for display.
Minimum-cost one-to-one assignment balances motion prediction, size and
skips. A track needs three sightings. Misses are tolerated for two frames.
Mutually unique floor fragments can reconnect across up to 15 sample steps
for nearly stationary endpoints and six for moving endpoints. No unseen
coordinates are drawn. Counts include false positives and miss hidden or
inseparable balls. IDs identify fragments and can change at crossings.

In flights.json, tracks[].spans stores inclusive [first, last, x, y] intervals
of identical measured pixels. Frames start at zero at auto start. Flights
reference track IDs and contain fitted arc samples, possible hub approaches
and nullable launch records. The gates in hubs are in stabilized pixels.
Add the per-frame shifts for the overlay. Early rising arcs are extrapolated
up to 11 samples back toward the upper parts of detected robot boxes.
Low-quality fits, competing candidates, opposite-alliance approaches and
missing evidence leave the source unresolved. Retry folders must match
source, auto offset and both rosters. Only direct robot detections are used.
These are association hypotheses, especially if a robot was missed.

Counter files need a matching broadcast ID. For each alliance use consecutive
readable fuel counter changes no more than four seconds apart. Skip decreases,
recoveries below a prior peak and changes above 20 fuel/s. Allow two seconds
between approach and count. Divide each accepted increase equally across
approaches in its interval, capped at one per track approach. Credit only
linked launches. Leave excess counter increases and shares without a source
unresolved. Missing intervals are excluded. This is bookkeeping and cannot
confirm individual scores. No scout reports or learned scoring model enter it.

| Glendale full match | Median candidates per frame | Flight segments | Approaches | Possible robot links on approaches | Estimated linked / covered fuel |
| --- | ---: | ---: | ---: | ---: | ---: |
| QM12b | 213 | 986 | 658 | 215 | 80.8 / 464 |
| QM42 | 180 | 609 | 369 | 117 | 38.8 / 396 |

Both tests covered 4,890 samples from the original broadcast. The QM12b
counter file came from a separate OCR run on the same video. QM42 used
the matching retry's detections and counters. Reconnection joined 6,359
and 5,252 fragments respectively. There is no individual fuel answer key.
These quantities measure output and coverage only. Tests exercise touching
balls, stationary and rolling tracks, camera shifts, crossing arcs, missing
frames, source ambiguity and counter corrections.

## Airborne fuel replay

Historical flight-only baseline from commit 9359818 follows. Use the
full-field command above for current results.

Run `.venv/bin/python fuel_tracks.py matches/2026cagle_qm12b --out runs/2026cagle_qm12b_fuel`
from an installation with match.json, calibration.json and video.mp4. The
desktop match card runs the same step in the job queue. The replay reads
the existing video through a relative link. Compact runs without the video
cannot run this step. No extra video copy, model weights or service calls
are required.

The tracker samples 30 Hz from auto start in a normalized 1920 × 1080 view.
The two hub gates are approximate. Their centers are projected from the
field plane and shifted up by 1.55 projected hub widths. Yellow components
in the airborne band are associated one-to-one using predicted position,
apparent size and an unmatched option. Established tracks can skip two
samples. A linear horizontal and quadratic vertical fit must span at least
six sample intervals and 36 vertical pixels, with positive downward
acceleration and at most seven pixels RMS residual. A descending observation
in a gate counts once per track. Crossings can fragment or exchange IDs.
Camera changes invalidate the fixed gates. The detector does not follow
carpet fuel or establish a shooter, a made shot or an active hub.

In flights.json, start is the video offset in seconds and fps is the sampling
rate. Each flight contains inclusive start and end sample indexes, measured
points [sample, x, y], fit_error_px, and nullable side and approach index.
Track IDs are one-based array positions. Gaps contain no synthetic points.

| Glendale replay | Flight tracks | Blue / red approaches | Final blue / red fuel OCR | Runtime |
| --- | ---: | ---: | ---: | ---: |
| QM12b | 864 | 353 / 146 | 259 / 205 | 65.8 s |
| QM42 | 328 | 212 / 12 | 325 / 71 | 70.6 s |

Both local 163-second runs overlapped in time. Counter readings came from
the same video IDs and were used only for comparison. For each alliance,
compare approach counts in successive five-second windows to the change in
the cumulative fuel counter two seconds later. Interpolate endpoints only
with a reading within one second and skip decreases or jumps of 70 or more.
The pooled Pearson correlations were 0.64 across 64 windows in QM12 and
0.65 across 56 in QM42. These development checks measure timing agreement.
They cannot measure individual ball recall or scoring precision. Robot
identity references do not contain ball labels.

## Tracking recovery

The named tracker projects the bottom of each robot box through the calibrated
camera, including frame-specific corrections. Steps above 210 inches/s plus
23 inches of slack break tracks and prevent impossible reassociations.
A large departure from recent velocity at short, regular intervals splits a
possible handoff for independent naming. The same name can survive a real
turn. Frozen appearance also uses up to one readable example per second
per team, comparing the three closest views. Hidden reads stay out of the
gallery. The optimizer omits nonpositive alternatives since unknown earns
zero and never blocks another assignment.

Gap recovery checks every step including re-entry. Travel, size change and
deviation from the endpoint chord reduce a chain's score. If teams contest
a box within 0.12 average score, both chains are withheld. Missing calibration
keeps the original pixel-based recovery. In old team maps the replay keeps
the longest physically feasible subset of recovered boxes between direct
sightings and uses detector confidence to break ties. Raw frame records,
original files and saved scouting reports remain unchanged. This screen
removed 4,037 of 18,894 recovery points in 73 Glendale maps and kept all
219,935 direct tracker positions. A recovered detection still has uncertain
identity. No extra positions are given to a robot before or after sightings.

### Replay checks

Run `.venv/bin/python evaluate_bridges.py --root . --event 2026cagle` on a
working directory containing matches and runs. This compares pixel and field
recovery on identical cached candidates with the same field filter. Of 73
maps, 67 had aligned raw detections for replay. Each one-second test hides
the four interior boxes of an uninterrupted track and returns overlapping
raw detections to the candidate pool. A hit requires IoU of at least 0.5
with the held-out box. Other tracked robots remain occupied. Natural gaps
are evaluated separately. The jump test checks the same limit the algorithm
enforces, so zero jumps is a consistency check.

| Method | Masked hits / 135,092 | Wrong box | No match | Natural boxes added | Excessive steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pixel baseline | 131,101 | 1,911 | 2,080 | 19,057 | 4,372 / 25,061 |
| Calibrated recovery | 132,553 | 23 | 2,516 | 13,035 | 0 / 18,380 |

For team identity, run evaluate_identity_holdout.py with four time blocks and
the default 0.8 confidence threshold. Compare the same inputs at commit
390046c and this revision. Counts below give correct / wrong / unknown.
Frozen used Glendale QM7 and QM8 plus Canadian Championship SF4M1, SF7M1
and SF11M1. Trained used Glendale QM9–12 (QM12b replay).

| Cached appearance | Previous | Updated |
| --- | ---: | ---: |
| Frozen | 1,932 / 41 / 52 | 1,938 / 34 / 53 |
| Trained | 1,381 / 38 / 40 | 1,409 / 10 / 40 |
| Combined | 3,313 / 79 / 92 | 3,347 / 44 / 93 |

The entire trained gain comes from 28 reads in one QM9 window where two
unseeded teammates had tied appearance scores. A different tie resolution
can reverse it. These are development checks against OCR and existing tracks.
Readability, correlated frames and tuning on this set limit generalization.
The Einstein reference frames were unavailable. No new answer-key score
is claimed. With all reads visible, compare_runs.py --local on QM7, QM8,
QM9 and SF7M1 found 20,228 unchanged labels, 57 changes of team, 17 newly
named and 71 newly unknown. These counts measure stability only.

## Terrain reconstruction

New named maps and /runs/<map>/terrain.html or terrain.json use terrain.py.
Saved paths stay on disk unchanged when opening a replay. The model uses
the [2026 field diagram](https://firstfrc.blob.core.windows.net/frc2026/Manual/2026GameManual.pdf#page=21)
with approximate rectangular obstacles, 15 inches of robot clearance and
a 180 in/s speed limit. Bump distance costs 1.35 times flat travel. A blocked
chord triggers a search around hub and tower corners, with a preference for
matching entry and exit headings. These are modeling assumptions. Other
robots, robot height and exact dynamics are unknown. The result is retrospective
and needs two sightings at most five seconds apart. Each inserted point
carries estimated, method, gap_s and source_ids. The output includes detour
vertices in addition to regular samples. Positions before the first sighting
and after the last remain unknown.

Run `.venv/bin/python evaluate_terrain.py --event 2026cagle` to mask complete
5 Hz intervals from saved team maps. The check uses the middle sample
(0.4 s for the one-second interval), through the first 159 s. It excludes
previously marked estimates. All 73 Glendale replays passed obstacle checks
for segments involving inserted samples, including 1,350 detour points.

| Gap | Accepted / eligible | Median error | 90th percentile |
| --- | --- | --- | --- |
| 1 s | 35,546 / 38,743 | 4.5 in | 17.1 in |
| 2 s | 15,188 / 16,588 | 9.8 in | 41.0 in |
| 4 s | 5,625 / 6,197 | 15.8 in | 70.1 in |

These errors measure agreement with existing tracks on visible stretches.
True occlusions may be harder. Tracking errors, including identity swaps
and earlier tracker repairs, remain possible. The test does not measure shot
accuracy or validate individual defense assignments.

## Field filter

[2026 game manual, G303](https://firstfrc.blob.core.windows.net/frc2026/Manual/HTML/2026GameManual.htm)
places bumpers across each alliance starting line. It does not prescribe a
team-specific lane. On calibrated 651.2 by 317.7 inch cameras, field_guard.py
projects the bottom midpoint through the frame-adjusted homography. For the
first 0.6 seconds a candidate must lie within 65 + 180t inches of either
estimated center line, 143.6 inches from the alliance wall. This is a tolerant
heuristic for timing and perspective error. The solver also penalizes the wrong
alliance start for up to 1.5 seconds. Optional start_pixels map roster strings to
opening-frame [x,y] bumper contacts in 1920 by 1080 pixels. Their relative
position evidence fades to zero after one second. Anonymous map clips can
begin in mid-match and omit opening constraints.

The detector callback removes boxes beyond the walls by 12 inches (30 inches
at the far rail), boxes taller than twice their width and head-sized boxes near
the camera at either end. The last check requires a projected horizontal span
under 20 inches and height at least 95% of width. Gap recovery applies the same
checks. Counts are in detector.field_rejections in tracklets.json. Rerun in a
fresh folder to apply the filter. The model weights are unchanged.

Glendale development replay covered 313,133 tracked boxes from 71 matches.
23,847 were filtered, including 19,230 outside, 3,975 narrow, 557 upright and
85 implausible starts. All 36,756 boxes with an exact roster OCR read at
confidence 0.9 or above survived. Of 415 early reads, 413 received an opposing
alliance penalty and none a penalty for the read alliance. Re-solving six
cached runs gave identical opening OCR agreement counts (21 agreements and
one unknown in each version). These reads also influence the solver.

For a separate diagnostic, Apple Vision scanned two sideline crops every
20th frame on 11 available recordings. Of 2,511 sampled boxes in 462 frames,
22 overlapped a detected person (confidence at least 0.5) across more than 65%
of the box. The original geometry pass missed all 22. The narrow-box rule
removed 15, heavily concentrated in QM42. This is a development sample used
to choose that rule. Overlap can include an occluded robot, and an unusually
thin real robot can be filtered. No person recognition runs in production.

## Live capture

`live_scout.py` resolves a public YouTube Live watch URL with yt-dlp, then
uses FFmpeg to copy video into temporary MPEG-TS segments. The local overlay
reader checks closed segments at 1 Hz. A candidate needs a countdown through
19 to 12, at least two teleop clock readings in the first 34 seconds, a
repeated qualification label and two numbers seen twice on each alliance
matching the schedule. A missing overlay leaves the monitor waiting.
Capture keeps roughly 64 seconds between matches. A clip starts at a keyframe
up to 15 seconds before auto and extends at least four seconds past play.
Use a feed with frequent keyframes and stable timestamps. A partial match
or camera switch can leave a gap in coverage.

Only one capture runs at a time. The preview supplies the roster snapshot.
Archive selection boxes apply only to archive jobs. Completed and queued
matches are skipped. Accepted clips enter `runs/live` with random names.
Their queue entries survive restart paused, while the connection itself ends.
Compact mode removes the clip after verified report creation. Capture stops
below 2 GiB free. Processing competes with capture for CPU, so check the
backlog. Signed stream URLs stay out of the saved job and application logs.

## Tournament scouting

The 2026 California Lovat reader tries the original layout plus three
alternate right edges on the first two red roster boxes. Each layout needs
the same six unique teams and title on two frames. Local replay of Glendale
QM38, 42, 50, 52, 57, 61 and 69 recovered both fuel channels in all seven.
The middle box lost four pixels at 1280 width. QM50 also needed six pixels
removed from the first box. A remaining identity rejection leaves a warning
on the job and report, retains working files and continues tracking without
attaching unverified fuel. A contradictory alliance roster still stops the job.

QM1 had no readable clock, score pair or complete roster across 214 samples.
Preparation distinguishes this from an ambiguous countdown before tracking.
A retry can copy a prior video with matching saved name, YouTube URL and
sufficient duration into a fresh attempt. Technical logs are expandable.

Video preparation makes one fresh downloader attempt after 20 seconds for
transient HTTP or connection failures. Sign-in prompts stop that job immediately.
For manual recovery, place a complete MP4 in `runs/event-downloads/<YouTube ID>.mp4`
before retrying. A canonical YouTube watch URL with that ID consumes the file
after a duration check. The file moves into the match and follows compact
cleanup rules, so stage a copy if you need to keep the original.

The desktop preview accepts a TBA v3 event matches array. A chosen file takes
precedence over `runs/events/EVENT.json`, followed by a live request using the
process environment variable `TBA_AUTH_KEY`. Credentials stay on the backend.
The parser accepts 2026 qualification and playoff keys, takes the first valid
YouTube ID per match, and requires six distinct numeric team IDs. Preview again
after a schedule change. Use a different selection for each camera angle.

The queue runs one match at a time. It reads the overlay, checks the TBA roster,
copies the chosen calibration, then runs the same local tracking, naming, gap
bridging, map and report steps as a single match. A full three-team overlay with
fewer than two matches on either side stops that job for review. Missing reads
fall back to TBA. Camera changes need manual review. One failed match does not
stop the rest. Cancel waiting matches under Jobs to let the current match finish.

### Overnight runs and camera alignment

On macOS each active tournament subprocess gets an idle-sleep assertion via
`caffeinate -i -w PID`. It is released between steps, on cancellation and while
waiting on pause. Use power, leave the lid open and keep the app running.
Sleep prevention does not handle closed lids, shutdowns or network failures.

For the same broadcast, select a clicked calibration with a retained reference
frame. The app compares 110 × 80 grayscale patches around field landmarks every
25 frames. At least four well-separated landmarks must agree on a translation
and at least half the sampled frames must align. The saved matrix uses the first
aligned frame. Later offsets interpolate between samples for both path maps and
reports. This only handles translation. A changed zoom or viewpoint may require
new clicks. Low agreement stops that match for review. Standalone calibration
files without a reference frame retain their fixed mapping.

With Glendale QM8 as the reference, the median first-frame landmark differences
against existing manual clicks were 2.3, 2.7, 3.1, 2.0 and 3.3 pixels on QM7,
9, 10, 11 and 12 respectively. These compare camera alignment only.

### Glendale QM12 performance replay

These are separate Apple Silicon timings with saved local inputs. No download,
training or end-to-end tournament time is included.

| Stage | Previous | Updated | Check |
| --- | ---: | ---: | --- |
| Coarse overlay OCR plus Lovat | 104.4 s | 49.7 s | Same 214 parsed overlay rows, final counters and red +15 at 0:22 |
| Bumper OCR and appearance input preparation | 44.7 s | 27.5 s | Identical hashes for 3,080 evidence records and 2,328 appearance crops |
| Gap bridging on saved predictions | 23.5 s | 1.1 s | All 825 output frame files identical, 293 boxes added |

On large California videos, the first overlay decode also prepares a losslessly
encoded 1 Hz scoreboard band for Lovat, padded to retain the original geometry.
The original video remains available for fallback. The native paired read count
changed from 110 to 106. Including the independent overlay, usable blue/red
pairs changed from 143/152 to 143/155. The sample does not establish event-wide
accuracy. The temporary stream is checked against source size and modification
time and removed after successful extraction.

Robot crops use an ordered worker pool and a 96 MiB compressed spool which can
spill to disk. Appearance inputs reuse those frame decodes up to 384 MiB.
Larger batches use the previous separate pass. Training brightness transforms
use a 256-value lookup table. Detector candidates are captured before ByteTrack
and reused for gap filling when the model hash, crop, frame directory, input
size and confidence bounds agree. Use fresh run directories when replacing
frame contents in place. `gap_bridge.py --redetect` forces another detector pass.

### Compact storage and restart

Tournament jobs default to compact storage in the desktop form. This keeps the
interactive full-match map, positions, scouting report, calibration, evidence,
predictions and timelines. It skips exported videos and GIFs. After verifying
the source URL, roster, report, map and any requested Lovat output, the job
deletes its downloaded video, generated frame and bumper JPEGs, training weights
and embedding cache. Only a newly reserved tournament attempt qualifies.
Existing runs, failed attempts and single-match jobs are left intact.
To render a labeled video later, retrieve the original footage again.

Jobs → Pause after step waits for the current pipeline step. Resume continues
the queue. A local checkpoint in `runs/tournament-queue.json` records inputs.
Reopening the app restores unfinished matches paused. Interrupted or failed
matches start from preparation in fresh folders. Retry failed requeues those
jobs during a session. Cancel waiting matches removes waiting jobs. A failure
never triggers cleanup. Below 2 GiB free the next job fails before download and
pauses its event. Free space and retry. Large videos or repeated failures can
still exhaust storage.

A dry run restored 68 Glendale jobs paused. A disposable QM11 replay using saved
detections retained 11.23 MiB after cleanup, including both prediction folders,
the full-match map and OCR data. At that size 68 matches would retain about
0.75 GiB. The UI budgets roughly 20 MiB per match plus temporary working space.
Actual disk use varies by footage. This was not a full event run.

### Lovat fuel OCR and score comparisons

Single-match and tournament scouting automatically run Lovat OCR before tracking.
The integration needs a local Lovat worker checkout with the Rust service (tested
at 311cd406), Rust, pkg-config, FFmpeg development libraries, ffmpeg, ffprobe
and Tesseract with English data. From the worker directory run
`cargo build --release --locked --manifest-path ocr-service/Cargo.toml`.
Copy the compiled `ocr-service/target/release/lovat-ocr-service` and
`config/scoreboard-2026-casnf.json` into Auto Scout's `bin/lovat/`.
They are local dependencies and are excluded from this repository.

The app starts a temporary loopback service with a random credential, streams
the same match video and closes the service. Inputs over 96 MiB get a temporary
720p copy. The reader checks the overlay title and six team numbers. A
mismatched layout or missing channels fails that job and preserves the input.
The output is raw alliance counter data in `lovat.json`. It does not perform
Lovat's downstream fusion, upload to Lovat or estimate individual robot fuel.

The 2026 California template adds two score crops. The reader records both
alliances’ total points and fuel counts. The app also retains the independent
overlay readings. Each report includes raw observations in `lovat.json` and
a `scoreboard.csv` row per elapsed game second. Missing readings stay empty.
Times refer to displayed game clocks, with a three-second pause after auto.
The last paired overlay score uses the legacy `score.*_final` field. Video
values may freeze at zero. Official results are separate and never fill OCR gaps.

The app expects TBA breakdowns from the tournament schedule or an exact video
and roster match in a single-match offline event cache. No Lovat scouting
reports, role estimates or individual point allocations enter this calculation.
For a given alliance, subtract counted fuel from displayed points. Prefer
simultaneous native readings and use overlay totals where native scores are
missing or disagree by 100 or more. The raw CSV retains both sources.
Candidate non-fuel levels are multiples of five from zero through 200, supported
by three paired seconds within five seconds. Ignore the held final clock for
timing. Reversals remain visible as corrections. Only assign likely foul
credits when the changes agree with the official foul budget, there are no
official adjustments, and the observation gap is at most five seconds.
Tower windows (through second 26 and from second 133) are ambiguous when
TBA records a climb in that phase. A matching isolated change is a possible
climb. Missing late awards remain untimed. A timestamp indicates when points
appeared on screen. Neither the infraction time nor the offending robot is known.

Glendale QM7–12 replay used saved raw OCR for QM7–11 and a new native run for
QM12. QM8 red gained five at 1:51, QM9 blue gained five at 1:32 and five at
0:10, and QM12 red gained fifteen at 0:22. The temporary five-point increase
for QM8 blue reversed at 0:22. QM7 blue's ten endgame tower points were absent
from the frozen display. This checks consistency against TBA totals, which
also constrain classification. It does not independently validate timestamps.

### Possible defense

At 5 Hz the report requires at least three samples in a second with the robot
on the opposing half and within 60 inches of an opponent. Exactly one opponent
must meet this threshold and persist for two or more consecutive seconds.
Intervals are half-open seconds from auto start. Reports retain target,
duration, visible seconds and simultaneous visibility of all rivals. Traffic,
inferred positions and identity errors can create false positives. The rule
misses midfield defense and occlusions. It cannot estimate points prevented.

On Glendale QM7–12, 35 of 36 robot appearances had a strict defense-role
majority from at least two scouting sources. A five-second threshold matched
five of eight positive and 27 of 27 negative votes. Against majority timer
labels (including camping and excluding ties), only 40 of 156 positive seconds
were detected, with 30 additional positives. This is a small exploratory
comparison against fallible scout reports. Treat the intervals as review cues.

## Continuous integration

The workflow in `.github/workflows/ci.yml` uses read-only repository permissions.
It runs on all pull requests, including those between stacked branches, on pushes
to main and on manual dispatch. Installation downloads packages. The test suite
needs no match footage, credentials or hosted model calls. The encoder smoke test
uses random weights, so it exercises tensor shapes and inference mode without
downloading a pretrained checkpoint. Accuracy testing still needs match replays.

To reproduce the Linux checks in a Python 3.12 virtual environment with Node installed,
run these commands from the repository root.

```sh
python -m pip install -r requirements-ci.txt
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip check
python -c "import torchvision, local_ocr; assert local_ocr.backend() == 'rapid'; local_ocr._rapid()"
node --check app/ui/app.js
python -m unittest discover -v
```

The macOS job builds `read_overlay_tokens.swift` and `read_team_numbers.swift`
with `swiftc -O`. It does not package or publish a release.

## Frozen appearance

Choose **Fast · no retraining** in either desktop workflow, or run the following in
a checkout with prepared frames, detector weights and a match config.

```sh
.venv/bin/python consistent_ids.py solve --appearance frozen --match configs/identity_einstein_f1.json --out runs/identity_frozen
.venv/bin/python evaluate_identity_holdout.py --match configs/identity_einstein_f1.json --run runs/identity_frozen
```

This mode uses the same torchvision ImageNet ResNet18 weights as training mode.
Torchvision downloads them once if absent. The network stays in evaluation mode with
gradients disabled. Upper and lower halves of the last feature map provide 1,024
values per crop. The code centers the features, downweights variation seen within
tracks using a regularized covariance matrix and averages nearby views on the same
track within one second. There is no optimizer or saved per-match neural network.
The solver still estimates team centroids and applies bumper, co-visibility and
movement constraints. It uses separate cosine cutoffs for these centered features.

The encoder selects CUDA, then Metal, then CPU when available. This applies to
appearance encoding only. Existing untagged embeddings load as trained features.
`metric_config.json` records the frozen encoder, zero training steps and elapsed
seconds. Explicitly requesting a different mode on a cached run fails. Use a new
output folder to change modes. Standard and Quicker retain 1,200 and 800 training steps.

### December 2026 replay

Each paired run used identical saved detections, batched OCR and color evidence.
The trained baseline used previously saved per-match embeddings. We hid each quarter's
bumper votes from the solver in turn, then checked the hidden exact roster reads
at confidence ≥0.8. Each unambiguous crop counts once. Wrong assignments and unknowns
both count as misses. The checks measure agreement with OCR, which can itself be
wrong. Nearby frames are correlated and unreadable robots are underrepresented.
The three paired matches informed development. The other two were held back and
had no saved trained baseline.

| Match | Trained correct / wrong / unknown | Frozen correct / wrong / unknown | Frozen seconds |
| --- | ---: | ---: | ---: |
| Glendale QM7 | 705 / 4 / 21 | 712 / 8 / 10 | 44.4 |
| Glendale QM8 | 482 / 0 / 7 | 479 / 6 / 4 | 62.9 |
| NorCal SF7M1 | 252 / 0 / 11 | 253 / 0 / 10 | 36.9 |
| NorCal SF4M1 | no baseline | 396 / 3 / 11 | 64.0 |
| NorCal SF11M1 | no baseline | 313 / 7 / 13 | 70.3 |

Across the three paired matches, correct reads rose from 1,439 to 1,444 out of
1,482. Wrong names rose from 4 to 14 and unknowns fell from 39 to 24. Precision
among named crops fell from 99.72% to 99.04%. In QM8 all six reads for 6000 were in
the first block. Hiding them led to six assignments to 702. Keep Standard for
decisions where a wrong name costs more than an unknown.

On Apple Silicon the historical 1,200-step training loops alone took 1,144 seconds
for QM8 and 1,133 seconds for SF7M1. The complete frozen feature stage, including
frame loading, ran about 18× and 31× faster respectively. These measurements
exclude detection, OCR, solving and rendering. QM7 used 800 steps with overlapping
jobs, so its timing is unsuitable for a direct speed comparison.
[Replay data](results/frozen_appearance_2026.json) includes detection-level label
changes. To check stability across two solves on identical detections, use
`compare_runs.py --local OLD/predictions train NEW/predictions frozen`.

## Windows port: text readers (2026-12-15)

> **Update (2026-12-17):** the pipeline now reads text through `local_ocr.py` from PR #18 (batched bumper crops; Apple Vision on Mac, RapidOCR on ONNX Runtime elsewhere). `ocr_reader.py` is kept only for `compare_ocr.py`, so the results below stay reproducible; `OCR_READER` no longer changes what `consistent_ids.py` or `scout_match.py` use. Our bumper results (RapidOCR 81 vs Apple Vision 16 of 118 crops) were measured one crop at a time, not with #18's batching.

The app reads text twice: the broadcast overlay (clock, scores, team numbers) in `scout_match.py`
and robot bumpers in `consistent_ids.py`. Both used Apple Vision (Swift, macOS only). `ocr_reader.py`
now gives both one interface with two readers, all local and free:

| Reader | Where | How |
|---|---|---|
| `apple` | macOS default | Apple Vision through the compiled Swift tools in `bin/` (`swift_tools.py`) |
| `rapid` | Windows and Linux default | RapidOCR (PaddleOCR PP-OCRv6 small models, about 20 MB, downloaded on first use) on PyTorch CPU |

`OCR_READER=rapid` (or `apple`) overrides the default. ONNX Runtime has no Python 3.15 build yet,
so RapidOCR runs on PyTorch, which the detector already needs. RapidOCR settings (measured below):
bumpers keep the default text-finding size (short side 736 px; small digits need it: 81 vs 65 of 118
right without it); the overlay strip uses 1.5x (short side 345 px; the default 3.2x was about 25x
slower for the same text, and 1x missed small team numbers); the 180-degree turn check is off.
`scout_match.parse_tokens` now counts a team number read twice on one side once (RapidOCR also
reads a small team mark beside the name on some overlays).

```bash
.venv/bin/pip install rapidocr   # only for compare_ocr.py
.venv/bin/python -u compare_ocr.py bumpers --out runs/ocr_compare_v1     # 179 checked NorCal crops
.venv/bin/python -u compare_ocr.py overlay --out runs/ocr_compare_v1 --match norcal_qm3 2026cagle_qm37 2026nytr
# The full-match comparison was run before #18 with OCR_READER=rapid; consistent_ids.py now uses local_ocr.py.
```

**Results** (`results/ocr_compare_v1.json`, MacBook Air CPU, speeds approximate):

| Test | Apple Vision | RapidOCR |
|---|---|---|
| Bumpers: 118 checked NorCal crops (QM3/QM11/QM13), right team read | 16 (14%), 0 wrong | **81 (69%)**, 1 "wrong" (a neighbour's 2204 really in the crop) |
| Overlay, 3 matches, 643 images: clock / auto start | 540 / same | 540 / same |
| Overlay: both scores read | 503 | **550**, never a different value |
| Overlay: all six teams read | 538 | **539**, 0 wrong teams |
| Einstein full match, mentor key (5.5–30 s) | 595 correct, 0 wrong, 30 unknown, 94 no box | same |
| Einstein whole match: roster numbers read / teams ever read | 397 / 5 of 6 | **936 / 6 of 6** |
| Einstein whole match names | 3133 boxes same name, 0 different | |
| NorCal QM3 checkpoints (20 boxes) | 17 correct, 0 wrong | 16 correct, 0 wrong, 1 unknown |
| NorCal QM3 roster numbers read | 62 | **758** |
| NorCal QM3 whole match names | 2892 same, 12 different (by eye: RapidOCR right on 7, Apple on 5) | |
| Hold-out (hide reads by quarter; scored against that reader's own reads) | Einstein 360/10/22, NorCal 58/2/2 | Einstein 802/13/47, NorCal 686/15/19 |
| Speed | bumpers 38 crops/s, overlay 25 images/s | bumpers 4.7 crops/s, overlay 2.7 images/s |

RapidOCR reads bumpers far better, the overlay as well or better, and the finished team names come
out the same (the solver fills missing reads by elimination and appearance). It is about 10x slower:
on NorCal QM3 the bumper step took 24 min against 2 min. Decision: RapidOCR on Windows and Linux;
Apple Vision stays the Mac default for speed. Possible speed-ups for later: ONNX Runtime once it
supports the Python version, batching crops, reading only a few crops per track.

## Consistent team identity (2026-12-12)

**Problem.** Team names on robots were inconsistent: the local pipelines (`team_paths.py`,
visual memory, the temporal student) only name a tracker ID that has its own repeated bumper
reads, so most boxes stay unnamed. Over the full Einstein match the old pipeline names 15% of
robot boxes and only 3 of 6 teams. Claude-per-frame tracking is consistent but costs money,
and swapped 868/2910 at lower prices.

**Approach** (`consistent_ids.py`, `identity_metric.py`, `identity_solver.py`; all local, $0):

1. **Tracklets.** Local detector + ByteTrack with a short buffer. Tracks are usually pure: on the
   checked clip, giving each track its true majority name would cover 96% of boxes; only three
   tracks jumped between robots.
2. **Local evidence for every box.** Batched bumper OCR (exact roster numbers only) and
   bumper color (red/blue pixel share in the lower half of the box).
3. **Per-match appearance model, no labels.** ResNet18 (ImageNet start; layer3/layer4 + a small
   head trained) learns from the match itself: two crops of one track a few seconds apart are the
   same robot; robots seen in the same frame are different robots. Nothing else is assumed.
   Generic ImageNet features separated same-alliance robots only ~50% of the time (chance 33%);
   the per-match model got 100% (red) and 95.5% (blue) leave-one-track-out on the checked clip.
   About 6 minutes on Apple MPS.
4. **Global solver.** Each track is cut where its per-box evidence switches team for a sustained
   stretch (Viterbi, switch penalty) and at gaps over 0.5 s (ByteTrack re-finding "its" robot after
   a loss is where it jumps objects). Then one integer program names every piece at once: one team
   or unknown per piece; no team on two pieces seen at the same time, or too far apart for one robot
   to drive between (900 px/s + 160 px); the wrong alliance's bumper color is penalized; exact bumper
   reads add evidence. Teams never read anywhere start without an appearance centroid and are found
   by elimination (the only same-colored robot left), then learn a centroid. Four rounds of
   self-training. Boxes that suddenly grow to 1.8x their track's nearby size (two robots in one box)
   stay unnamed.
5. **Optional Claude keyframes** (`label` stage, paid, capped by `--cap` on
   `datasets/consistent_ids_ledger.json`): Claude names numbered detector boxes on sparse frames;
   names add evidence but never override the constraints.

```bash
# Free: track, read bumpers, train the per-match appearance model, solve, and score if the config has a reference.
.venv/bin/python -u consistent_ids.py solve --match configs/identity_einstein_f1.json --out runs/my_identity 2>&1 | tee logs/my-identity.log
# Full-match check without an answer key: hide bumper reads one quarter at a time.
.venv/bin/python evaluate_identity_holdout.py --match configs/identity_einstein_f1.json --run runs/my_identity
# Labeled video (green = checked reference boxes where they exist).
.venv/bin/python render_identity_video.py --match configs/identity_einstein_f1.json --predictions runs/my_identity/predictions --reference track/final --out runs/my_identity/identity_full_match.mp4
# Optional paid evidence (after cost approval): Claude names boxes every 2 s.
.venv/bin/python -u consistent_ids.py label --match configs/identity_einstein_f1.json --out runs/my_identity --model claude-haiku-5-5 --every 2 --cap 1 --execute
.venv/bin/python -u consistent_ids.py solve --match configs/identity_einstein_f1.json --out runs/my_identity --use-keyframes
```

**2D auto-path map with these names** (`identity_paths.py`): projects every named box through the
camera calibration into the existing auto-path viewer, one path per team, short gaps dashed, and a
synchronized `team_boxes.mp4`. Einstein auto (5.5–25.5 s) now shows all six teams; the previous
team map showed four. Free; uses the approximate demo calibration.

```bash
.venv/bin/python identity_paths.py --match configs/identity_einstein_f1.json --run runs/my_identity --calibration configs/einstein_final1_camera_v2.json --video einstein_final_1.mp4 --start 5.5 --duration 20 --out runs/my_identity_map
.venv/bin/python serve_runs.py   # open http://127.0.0.1:8766/my_identity_map/animation.html
```

A match config gives the extracted frames folder (`f_%04d.jpg`), `t0`, `fps`, main-camera `crop`,
the two alliance rosters, and optionally `weights`, `looks` (robot descriptions for Claude) and a
`reference` folder. For a new match, extract frames with
`ffmpeg -i source.mp4 -vf fps=5 -q:v 2 -start_number 0 FRAMES/f_%04d.jpg`.
`configs/identity_norcal_qm3.json` is an example; its checkpoint reference
(`configs/identity_norcal_qm3_checkpoints/`) is the earlier agent-reviewed NorCal checkpoints
converted to full-frame pixels. Outputs: `predictions/f_XXXX.json` (answer-key format plus
`track` and `margin`), `predictions_summary.json` (every piece, its team and margin),
`score.json`, `holdout_score.json`. `score_identity.py` scores any prediction folder: geometry-only
one-to-one matching at IoU 0.3, then correct / wrong / unknown / missing per visible reference box.

**Results** (`results/consistent_ids_v1.json`; videos and table in `runs/consistent_ids_report/index.html`
via `serve_runs.py`):

Einstein clip, mentor-checked answer key (5.5–30 s, 123 frames, 719 visible boxes):

| Method | Correct | Wrong | Unknown | No box | Name changes |
|---|---:|---:|---:|---:|---:|
| New, local_robot_v1 detector | 595 | 0 | 30 | 94 | 0 |
| New + gap_bridge.py (trench passes) | 644 | 0 | 30 | 45 | 0 |
| New, temporal_multicamera_v1 detector | 611 | 14 | 29 | 65 | 7 |

Same 100 frames as the previous runs (581 visible boxes):

| Method | Correct | Wrong | Unknown | No box |
|---|---:|---:|---:|---:|
| Previous best (temporal student + OCR paths) | 379 (65%) | 0 | 178 | 24 |
| Combined paths v2 | 229 (39%) | 0 | 320 | 32 |
| **New, local_robot_v1 detector** | **479 (82%)** | **0** | 28 | 74 |
| New, temporal detector | 488 (84%) | 12 | 22 | 59 |

The temporal detector's wrong names are boxes that straddle or merge two overlapping robots
(checked visually: 868/2910 crossing, 2046+4414 in one box) plus 1323 half-hidden behind the hub
in the first second.

Full Einstein match (5.5–173 s), hold-out check: hide all bumper reads in one quarter, solve, and
compare names with the hidden exact reads (Vision confidence >= 0.8):

| Detector | Correct | Wrong | Unknown | Boxes named, full match |
|---|---:|---:|---:|---:|
| local_robot_v1 | 360 | 10 | 22 | 3,154 / 3,380 (93%) |
| temporal_multicamera_v1 | 337 | 5 | 12 | 3,273 / 3,475 (94%) |
| Old pipeline (`auto_paths.py --visual-memory`, full match) | — | — | — | 523 / 3,502 (15%), 3 teams |

Visual review of the hold-out disagreements found mostly two overlapping robots whose single box
holds the other robot's bumper read, rather than the wrong robot named.

NorCal Qualification 3 (different venue, camera and robots; temporal detector; five of six teams
read from bumpers, 10339 found by elimination): **17 correct, 0 wrong, 0 unknown, 3 no box** on 20
agent-reviewed checkpoints. On the same sets the earlier identity student v2 got 3/9 (late set) and
3/7 (held-out); the new solver gets 7/9 and 6/7. Hold-out: 58 correct, 2 wrong, 2 unknown.
Named boxes are 63% of all detections because this video includes pre/post-match footage and people.

Optional Claude keyframes on the clip (1 s, numbered boxes): Haiku 5.5 alone named 112 correct /
10 wrong; Sonnet 5.5 (effort low) 105 / 5. As extra solver evidence both moved the clip from 595 to
597 correct, still 0 wrong. New spend: **$0.1798** (25 Haiku calls $0.0168, 24 Sonnet calls $0.1630),
recorded in `datasets/consistent_ids_ledger.json`. The account then returned "credit balance is too
low", so the method was built to need no API calls.

**Limits.** Remaining gaps are detector boxes: robots never boxed (65–94 on the clip) and boxes that
cover two robots. Unread teams depend on elimination, which needs the other two alliance teams to
be read or learned somewhere in the match. Two matches were tested; other venues need the right
detector (`weights` in the config) and main-camera crop. The NorCal checkpoints and hold-out reads
are sparse and partly agent-reviewed, not exhaustive human labels. Tests: `test_identity_solver.py`.

## Confident-region training

The original full-frame export accepted only four training images and one validation
image, so student training never started. `prepare_confident_regions.py` reuses the
saved labels offline without changing their confidence values or weakening the 0.5
confidence cutoff. It selects at most one image region per third source frame,
keeping train/validation matches separate and copying the original 14 checked test
images and labels byte-for-byte.

For each frame, visible, finite, in-bounds boxes with confidence >=0.5, width 12–480
pixels, and height 12–400 pixels are positive candidates. Other nonempty box estimates
are uncertainty regions, including hidden robots. Candidate crop widths are 1920,
1280, 960 and 640 pixels at left, center, and right positions; height remains 610.
Reject any crop intersecting an uncertainty region. Label every confident candidate
that intersects the crop, requiring at least half the source box to remain and at
least eight pixels per dimension after clipping. Reject overlapping duplicate boxes
above IoU 0.7. Select the crop with most positive boxes, breaking ties by width, then
leftmost position. This avoids dropping individual weak detections while leaving
their estimated image regions as unlabeled background.

Eighteen deterministic sample crops (six per match, spread across time) were inspected
visually by the assistant. Two contained visible unannotated robot fragments and were
excluded; the review records and exact crop coordinates are saved in
`configs/confident_region_reviews.json`. The other crops remain pseudo-labels, not
human-verified answer keys. The review does not establish correctness for every image.
Teacher omissions outside their estimated boxes remain possible. Crops also change
object scale relative to full-field test images.

```bash
.venv/bin/python prepare_confident_regions.py --out datasets/confident_regions_v1
.venv/bin/python -m unittest -q test_prepare_dataset test_evaluate_detector test_teacher_pipeline test_confident_regions
set -o pipefail
caffeinate -i .venv/bin/python -u train_detector.py --data datasets/confident_regions_v1/data.yaml --out runs/local_robot_v2_regions --epochs 40 2>&1 | tee /tmp/auto-scout-train-regions-v2.log
.venv/bin/python evaluate_detector.py runs/local_robot_v2_regions/weights/best.pt datasets/confident_regions_v1 runs/local_robot_v2_regions_test
```

Prepared dataset: 141 training images/268 boxes, 86 validation images/140 boxes,
and 14 full-field test images/84 boxes. Sources and byte hashes are recorded in
`datasets/confident_regions_v1/manifest.json`. The crop policy is fixed before student
test evaluation. A pre-test calibration check on the existing 40-frame teacher audit
selected 11 crops: 31 TP, 2 FP, 7 FN at IoU 0.5 (93.9% precision, 81.6% recall).
This measures annotation agreement on a small calibration sample, not student accuracy.
Calibration requires at least five crops and >=90% precision; no test images are
used in that gate. The known omissions are why the run is an experiment, not a claim
that all saved labels are correct.

The new run uses the same pretrained YOLO26n initialization, image size 960, batch 4,
seed 0, and validation-based early stopping as the first baseline. No additional
Claude requests or API charges are required. Twenty-three offline tests now cover
the existing logic plus uncertain-region exclusion, duplicate boxes, positive
retention, and confidence preservation. Output directories must be new; staging
prevents a failed export from leaving a partial dataset at its final path.

### Trained result: local_robot_v2_regions (2026-11-02)

The run completed 37 epochs in about 10.4 minutes on the epoch timer, stopping after
12 epochs without better validation fitness. The selected checkpoint is from epoch
25. Evaluation used the unchanged 14 full-field test images at confidence 0.25.

| Model | TP at IoU 0.5 | FP | FN | Precision | Recall |
|---|---|---|---|---|---|
| First baseline (`local_robot_v1`) | 75 | 18 | 9 | 80.6% | 89.3% |
| Confident regions (`local_robot_v2_regions`) | 70 | 12 | 14 | 85.4% | 83.3% |

At IoU 0.3, the new run has 73 TP, 9 FP, 11 FN (89.0% precision, 86.9% recall).
It makes fewer extra detections at the stricter overlap threshold but misses more
robots. This is not a clear overall improvement; retain v1 as the preferred baseline
for recall and keep v2 as an experimental checkpoint. Neither model is a complete
scouting system or assigns reliable team identities.

Only 14 test images are available. The first baseline trained on earlier frames of
that same match, whereas this experiment trained on different matches and venues.
The comparison is useful for the current clip but does not prove cross-event quality.
No test threshold or training setting was changed after seeing these results.
Full-field annotation quality and crowded scenes remain priorities before scaling
training. More epochs alone do not address incorrect or missing labels.

Summary and hashes: `results/local_robot_v2_regions.json`. Local checkpoint:
`runs/local_robot_v2_regions/weights/best.pt`. Inspect `preview.jpg`, `predictions.mp4`,
and raw `metrics.json` under `runs/local_robot_v2_regions_test/`. Logs, package
versions, source snapshots and training arguments are saved with the run.
This round made zero Claude calls and added $0 API cost; previous teacher labeling
remains about $1.64, within the unchanged $4 cap.

## Haiku teacher pipeline

### Temporal multi-camera teaching

The user authorized a new **$4.90 total** for this run, then requested the original
adjacent-frame tracking approach and Opus help on difficult frames. The new locked
ledger is `datasets/temporal_multicamera_v1_run/ledger.json`; historical ledgers are
not reset or charged to this allowance. Haiku has at most $3.40 and Opus at most
$1.50, including pending/uncertain reservations. Every request reserves money first;
timeouts retain the reserve and are not retried. Claude keys are read only from
`.env`; requests go to Anthropic directly. No other models are permitted here.

Prices were checked against [Anthropic pricing](https://platform.claude.com/docs/en/about-claude/pricing):
Haiku 5.5 $0.10/$0.50 and Opus 5.5 $4/$20 per million input/output tokens for these
short prompts. Initial estimate including selective Opus review: **$0.80–$3.00**,
with the full $4.90 a ceiling, not a spending target.

`configs/temporal_multicamera_v1.json` describes four local 1080p public broadcasts,
camera rectangles, rosters and a 20-second window starting at video second 15.
Frames are sampled at 5 fps. Wisconsin's layout differs from the other events.
Each stream supplies current/previous images and saved team state; difficult frames
may receive an Opus review with a following image. From index 10 onward, side requests
also include synchronized main-view context. Boxes still use only the target camera's
coordinate system. This is teacher-assisted annotation, not geometric camera fusion.

The initial full-layout extraction is preserved in `datasets/temporal_multicamera_v1/`
as a diagnostic. Inspection rejected Sacramento/San Diego's upward-facing side views.
The paid pilot in `datasets/temporal_multicamera_v1_run/` labeled 11 adjacent timestamps
per remaining stream. The pilot and its refinement cost **$0.512370** (see the ledger
for exact usage); sample proposals have omissions, uncertain identities, and occasional
boxes on field structures or people. Opus corrected several proposals but is fallible.
No pilot label is automatically ground truth.

The agent's [spot review](configs/temporal_multicamera_review_v1.json) excludes
Sacramento/San Diego main streams for omissions, and PNW side streams for poor robot
visibility/false proposals. Bulk teaching retains Wisconsin main/left/right (train)
and PNW main (validation). Ten retained region samples with 18 proposed boxes were
visually reviewed; this is not an independently measured precision/recall result.
The selected crop keeps geometry confidence >=0.7, rejects any intersection with an
uncertain/hidden estimate, and requires >=50% positive-box retention and >=8-pixel
dimensions. Full images marked incomplete are rejected; smaller regions can still be
used after the pilot review. Teacher omissions outside estimated boxes remain a risk.
Geometry confidence and identity confidence are separate fields.

Offline preparation and paid pilot are explicit separate stages:

```bash
.venv/bin/python temporal_multicamera.py --stage prepare
# After cost approval only:
.venv/bin/python -u temporal_multicamera.py --stage pilot --execute
# After reviewing pilot crops and writing the matching review_gate.json:
set -o pipefail
caffeinate -i .venv/bin/python -u run_multicamera_job.py --execute 2>&1 | tee logs/temporal-multicamera-v1-job.log
```

The background launcher saves `launch_job.json` and process-group information.
`job_status.json` reports teaching, video rendering, appearance training, detector
training/evaluation, completion or failure. Heartbeats print every 25 seconds during
the teacher/training stages; frame progress includes cumulative spend. Do not run a
second copy or reset the ledger to resume a failed job.

The job produces labeled teacher videos (uncertain names marked `?`), an experimental
appearance metric only if repeated readable identities provide enough trustworthy
crops, and a detector fine-tuned from v1 for up to 30 epochs. Appearance fitting uses
only training matches, with a chronological two-second gap for pseudo-label holdout.
Insufficient trusted crops produce an explicit report instead of a fabricated model.
Detector export uses one frame/second, keeps the original 81 checked training images,
and preserves the original 14 test images/labels. PNW stays out of model fitting;
validation selects the detector checkpoint. Existing output folders are never replaced.

Artifacts are under `runs/temporal_multicamera_v1*`; the original training-job report
is `datasets/temporal_multicamera_v1_run/result.json`. The detector is scored with
`evaluate_detector.py` against the original checked test, plus new/baseline PNW
validation agreement. `compare_runs.py` cannot score a one-class detector or a
different match without inventing team identities. The later named Einstein replay
does use `evaluate_team_paths.py` and its `compare_runs.py` export, as described below.
The default detector/appearance model remain unchanged. A human-checked side-camera
answer key is still needed to establish cross-camera identity accuracy.

#### Completed result and overnight checks (2026-11-16)

Final teaching spend: **$1.240489**, with no pending reservations, inside the new
$4.90 limit. The remaining allowance is $3.659511; no extra funding was needed.
All later detector replays, OCR, appearance experiments, videos and evaluation were
local. The dataset has **130 train images / 550 boxes**, **15 PNW validation images /
41 boxes**, and the unchanged **14 Einstein test images / 84 boxes**. Training
includes the original 81 training images and 49 new confident regions from Wisconsin.
The selected student checkpoint SHA-256 is in `results/temporal_multicamera_v1.json`.

At fixed confidence 0.25 and IoU >=0.5:

| Check | Original detector TP / FP / FN | New student TP / FP / FN | Meaning |
|---|---|---|---|
| Original 14-image Einstein test | 75 / 18 / 9 | 76 / 24 / 8 | One extra match but six more extras; retain the global default |
| PNW validation, teacher labels | 37 / 15 / 4 | 40 / 5 / 1 | Better agreement with the pseudo-labels used for checkpoint selection; not independent test truth |
| Later Wisconsin side views, 12 images / 17 reviewed robots | 6 / 24 / 11 | 16 / 3 / 1 | Useful same-camera improvement; small agent-annotated check |

`configs/multicamera_holdout_v1.json` was frozen before either detector's side-frame
inference. Visual prediction review found one missed red robot at video second 90;
`configs/multicamera_holdout_v2.json` adds it and explicitly documents that timing.
Both v1 evaluations remain preserved (6/24/10 vs 15/4/1 at IoU 0.5). V2 uses identical
weights and thresholds, with 6/24/11 vs 16/3/1. Ambiguous far-side fragments have
explicit ignored regions. No weights or thresholds were adjusted using either
side-frame check. Agent annotations are not an independent human answer key.
The source frames are video seconds 45, 60, 75, 90, 105 and 120, outside training's
15..34.8 s window. Use `evaluate_multicamera.py --prepare --annotations CONFIG
--dataset NEW_FOLDER`, then `--weights CHECKPOINT --dataset NEW_FOLDER --out NEW_RUN`.

The more relevant identity replay ran **both detectors through the same existing
local tracking, OCR, alliance and visual-memory pipeline**, with a fresh output for
each. Against 100 timestamps / 581 visible Einstein reference observations:

| Same-pipeline result | Original detector | New student |
|---|---|---|
| Named detections | 229 | 382 |
| Matched named detections at IoU >=0.3 | 227 | 377 |
| Correct team on those matched detections | 227/227 | 377/377 |
| Correct named reference coverage | 39.1% | 64.9% |
| Unmatched named detections | 2 | 5 |

The student resolves **1323, 2046, 4065 and 4414**; 868 and 2910 remain unknown.
1323 can be supported by the existing conservative alliance-leftover deduction;
these names are not all direct bumper reads. Hidden/interpolated points do not
count toward observed coverage. This is a same-match clip, not full-match or
cross-venue identity accuracy. Anonymous tracked-box IoU 0.5 counts also improve
from 516/40/65 to 524/40/57. Better detections help the existing naming system;
the one-class detector itself does not learn team numbers.

Reproduction, all local and with **new output directories**:

```bash
.venv/bin/python auto_paths.py einstein_final_1.mp4 --calibration configs/einstein_final1_camera_v2.json --weights runs/temporal_multicamera_v1/weights/best.pt --teams 868,2910,2046,4065,4414,1323 --blue-teams 868,2910,2046 --red-teams 4065,4414,1323 --visual-memory --reference track/final --out runs/my_student_check
.venv/bin/python evaluate_team_paths.py runs/my_student_check/memory/teams/paths.json --out runs/my_student_score
```

The initial teacher-name appearance trial had only 11 training crops and 4/6
pseudo-label agreement; it was not promoted. Inspection also found that its old
sample selection could include pilot-excluded streams and use later anchors when
choosing earlier training crops. The current pipeline instead calls
`train_temporal_appearance.py`: only pilot-approved training streams, exact independent
local OCR identities, and a frozen chronological split with a two-second gap. That
produced 57 training and 23 held-out OCR-labeled crops across six teams. The learned
HSV weights and unweighted features both agree on **19/23 (82.6%)**. One predeclared
comparison using frozen [torchvision ResNet18 features](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)
agrees on **17/23 (73.9%)**. Neither replaces the default identity model. These are
OCR pseudo-label checks on a small same-match sample, not human identity accuracy.

`multicamera_tracks.py` is an offline runtime prototype: it processes reviewed camera
crops with separate trackers, collects local OCR, requires two exact roster reads
at least 0.4 seconds apart, rejects competing supported names and simultaneous
same-team tracks in one camera, then renders all views synchronously. The same team
may legitimately appear in multiple cameras. It does not fuse pixel coordinates
between cameras. Names are backward-applied to supported camera-local tracks, while
unknown boxes remain visible. `--visual-memory` can reconnect short compatible
losses before naming. On the 45..65 s Wisconsin demo, both modes support four teams
and name 151/467 observed boxes across cameras; memory adds no named observations
here and stays optional. Those counts are not independently scored identity accuracy.

Open `runs/wisconsin_multicamera_local_v1/viewer.html` for the basic demo, or
`runs/wisconsin_multicamera_local_memory_v1/viewer.html` for the memory experiment.
For reliable video scrubbing, `.venv/bin/python serve_runs.py` serves only the chosen
artifact directory (default `runs/`) on loopback with HTTP byte-range support. Browser
QA confirmed a 20-second video loads, plays, and seeks to 10 seconds. Tests cover
range responses, camera-ID isolation, repeated OCR, conflicting names and duplicate
team assignments. A coincident hidden estimate also remains excluded from future
training exports even if its coordinates equal a confident visible box.
All 77 offline tests pass; Python compilation and `git diff --check` also pass.

The aggregate [measured record](results/temporal_multicamera_v1.json) links the
artifacts. `summarize_multicamera.py --out NEW_REPORT_FOLDER` builds a local review
page from the saved metrics; the completed page is
`runs/overnight_2026_11_16/index.html`. All videos, weights and source frames remain
local and ignored by Git; `track/final/` is untouched. Verdict: useful detection and
coverage gains, but incomplete identity tracking. Keep the new checkpoint opt-in,
retain v1 globally, and prioritize a human-checked multi-camera identity set before
scaling further paid labeling.

### Active multivenue teacher run

`configs/haiku_multivenue_v1.json` labels 1,800 frames at 3 fps from four saved
2026 finals: Sacramento, San Diego, Wisconsin, and Pacific Northwest. Sacramento,
San Diego, and Wisconsin are training sources; Pacific Northwest is validation. The
old 14 checked Einstein frames remain test only. It runs in
`datasets/teacher_multivenue_v1/` with output planned at
`runs/local_robot_multivenue_v1/`.

The user approved this Haiku 5.5-only run on 2026-11-02. Its recorded historical
average was $0.000714 per frame, giving a $1.29 estimate. The run-local ledger has
a hard $2.30 cap, keeping the combined prior spend, existing reservations, and new
maximum within the earlier $4 total limit. No other Claude model is permitted. The
existing prompt audit passed on checked Einstein frames, but it does not validate
label quality at the new venues; inspect samples and the held-out PNW validation
before treating a trained checkpoint as an improvement. Progress appears in
`datasets/teacher_multivenue_v1/status.json` and `logs/teacher-multivenue-v1.log`.

The strict full-frame export stopped after labeling: only 3 of 1,793 field images
showed six visible robots with every confidence >=0.5, so it correctly refused to
train rather than treating omissions as background. This did not send retries or
spend more money. `prepare_confident_regions.py` then reused the saved labels offline
with `configs/multivenue_confident_region_reviews.json`. Twelve samples were reviewed;
one Wisconsin title-card transition was rejected. The resulting dataset has 127 train,
72 validation, and the unchanged 14 checked test images, with 225/122/84 boxes. Its
existing teacher-audit calibration has 31 TP, 2 FP and 7 FN at IoU 0.5 (93.9%
precision, 81.6% recall); this checks label quality only on the old Einstein audit.
The automatic local fallback trains `runs/local_robot_multivenue_regions_v1/` and
then evaluates it in `runs/local_robot_multivenue_regions_v1_test/`. Results pending.

`run_teacher_training.py` runs the plan in `configs/haiku_teacher_v2.json`:
label with `claude-haiku-5-5`, filter pseudo-labels, train YOLO26n, then evaluate
on the original 14 checked test images. Sonnet is disabled and its comparison is
postponed. The user set the current **$4 maximum on 2026-11-02**, lowering the earlier
$9 cap after replacing the local key. Prior recorded spending and uncertain request reserves remain in the
ledger, so the limit is conservative across the key change. Expected labeling
cost for the three-match plan is about $2; unused budget is not spent automatically.

Sources (videos discovered from public TBA match pages and visually checked):

| Match | Video ID | Use |
|---|---|---|
| [Silicon Valley Quals 71](https://www.thebluealliance.com/match/2026casnv_qm71) | `y_vBDwf4Cbc` | Train |
| [Sacramento Finals 1](https://www.thebluealliance.com/match/2026casac_f1m1) | `Ygzo0f0k0mk` | Train |
| [Silicon Valley Quals 65](https://www.thebluealliance.com/match/2026casnv_qm65) | `oSjsixPUjlY` | Validation |

The first 150 video seconds per source are extracted at 5 fps with the same
1920x610 field crop: 750 frames per match, 2,250 requests at most. Title cards
and fully hidden robots are excluded. The teacher gets the roster, previous image,
and previous positions; team assignments help continuity but are discarded for
one-class detector training. Every third labeled frame is considered for export,
reducing adjacent-frame duplication in the student dataset.

Conservative export accepts only frames with six visible robots, confidence >=0.5
for each, and no pair of boxes with IoU >0.7. This reduces incomplete labels, but
cannot guarantee correctness and biases the dataset against crowded/hidden scenes.
Labels remain **unreviewed pseudo-labels**, not new answer keys. Training requires
at least 100 accepted training images and 30 validation images. Different matches
are kept in separate splits; no old Einstein frames enter student training.

The teacher audit used a checked frame-0 seed and evaluated consecutive frames 1–40:

| IoU | True positives | False positives | False negatives | Precision | Recall |
|---|---|---|---|---|---|
| 0.3 | 216 | 3 | 18 | 98.6% | 92.3% |
| 0.5 | 212 | 7 | 22 | 96.8% | 90.6% |

The gate requires >=90% precision and recall at IoU 0.5. It passes, but visible
robots are still sometimes marked hidden. A generic single-image labeling prompt
failed this pilot and was not used for training. This is not full-match accuracy.
`results/haiku_teacher_audit.json` records the audit; an adapter restores full-frame
coordinates in `runs/haiku_teacher_audit_tracking/` for `compare_runs.py`. That
comparison reports 90% names and 97% overlapping boxes on the 40 audit frames,
about $0.03. Its name percentage is conditional on matched boxes; use the detection
audit above to see missed reference robots explicitly.

Install `requirements-teacher.txt` with `.venv/bin/pip`. Before any new paid run,
give an estimated cost and obtain authorization. After approval, a foreground
command is:

```bash
set -o pipefail
caffeinate -i .venv/bin/python -u run_teacher_training.py 2>&1 | tee datasets/teacher_v2/job.log
```

Assistants should run this in a background session. The launched job uses `nohup`,
a separate process group and `caffeinate` so it can continue after the launching
shell exits and prevent idle sleep. Keep the Mac plugged in with the lid open.
The job writes progress every frame and a heartbeat at least every 25 seconds.
Inspect `datasets/teacher_v2/status.json`, `job.log`, and `launch.json` (process group).
On failure the status changes to `stopped`; there are no automatic API retries.
An uncertain in-flight request must be reconciled before retrying that frame.
Completed labels are reused after checking image, model, and prompt hashes.

The billing ledger at `datasets/teacher_v2/billing/ledger.json` reserves $0.01 before
each request and counts reported usage at $0.10/$0.50 per million input/output tokens.
Failed/uncertain attempts retain their reserves. The client sends only bounded
images and fixed prompts, with a 4,096-output-token limit. It stops when the next
reserve would cross $4. This ledger tracks this job; it does not control other use
of the account. The key is read from `.env`, never copied into the plan or logs.

The audited label method is fingerprinted separately from budget settings. The
$5-to-$9-to-$4 cap changes preserved all usage and reserves, and the label method AST was
verified unchanged before retaining the audit. The original audited source snapshot
is under `datasets/teacher_v2/provenance/`.

The running job was paused between completed API requests to lower the cap from $9
to $4, then resumed from cached labels. No paid request was repeated during that change.

On success, the job writes `datasets/teacher_v2/result.json`, trained weights under
`runs/local_robot_v2/weights/`, and a preview/video plus precision/recall under
`runs/local_robot_v2_test/`. These are ignored local artifacts. No student-v2 result
is claimed until training and evaluation finish. Eighteen offline tests cover the
dataset/evaluation logic, filtering, cap enforcement, failed-request reserves, and
cached-label reuse; none sends API requests. Hidden robots may return an empty box:
the parser preserves a previous estimate for continuity while keeping `visible=false`.
Raw responses are retained under each label folder's `raw/` subdirectory. An already
billed response with no usable label is quarantined without another paid request;
the next frame uses the actual elapsed gap. The first such recovery excluded frame
320 of Silicon Valley Quals 71 after 320 successful labels. Audit and cached labels
were retained after verifying that API request construction was unchanged.

Visible boxes with zero area, reversed corners, non-finite coordinates, or substantial
out-of-frame positions are rejected as `InvalidTeacherLabel`. Tiny boundary overshoots
of at most two sent-image pixels are clipped and recorded in `box_adjustments`.
The job quarantines malformed paid responses and continues with the last valid
tracking state and the actual elapsed frame gap; it never retries those responses.
Ten consecutive malformed responses stop the job to avoid wasting credits. API,
authentication, budget, and uncertain-network failures still stop immediately.
Raw text is preserved even when JSON is malformed. A geometry error at frame 357
of the first match was repaired this way; 356 completed labels and all billing
records were retained. Quality requirements for training were not loosened.

## Frames and coordinates

Named `team_paths.py` outputs now include `team_boxes.mp4`, rendered directly from
the source pixels and saved visible observations. Each box is labeled with the
predicted team linked by `source_ids`; unresolved observations say `Unknown`.
Hidden-position estimates are excluded. `team_video` in `paths.json` selects this
stream in the viewer, while the original `tracking.mp4` remains the anonymous
debug evidence. Choose **View → Boxes only** for a full-width video pane, or use
the **Annotated video** link. The local and Haiku Glendale demos were refreshed
offline. A standalone export needs no inference or API calls:

```bash
.venv/bin/python render_team_boxes.py runs/glendale_local_memory_final/memory/teams_alliance/paths.json --video datasets/scout_VZCS8a4rRn0/source.mp4 --out runs/my_team_boxes.mp4
```

The interactive viewer provides **Smoothing: Off (original), Light, Strong**.
Light/Strong apply triangular, time-weighted averages within ±0.25/0.5 seconds
of each observed point, using only its continuous observed segment. Raw time-gap
and jump checks still determine connectivity; smoothing never joins disconnected
observations or averages hidden estimates. The marker uses the same displayed
coordinates as its trail. This is a display option, not an accuracy improvement;
`paths.json` and MP4/GIF exports retain original coordinates. The default is Off.
Existing HTML embeds its viewer code, so it needs regeneration to gain the control.

**Field positions (calibration v2, 2026-12-12).** The first map used a rough four-corner guess, which
pulled robots toward the middle and put robots at the far ramp next to the hub. The Einstein camera
is now calibrated from seven floor landmarks clicked on the pre-match frame against REBUILT manual
geometry (field 651.2 x 317.7 in; 47 in hubs centered across the width, alliance-side face 158.6 in
from the wall; 73 x 44.4 in bumps beside each hub): the four near hub-base corners, the center line at
the far guardrail and the two near bump corners. Fit error is 1-6 in per landmark
(`configs/einstein_final1_camera_v2.json`). The check image `docs/images/einstein_calibration_v2.jpg`
draws the field outline, hubs, bumps and trenches back onto the video; they line up with the real
structures. Each robot's position is the bottom center of its box (the near bumper on the floor),
moved 15 in away from the camera to the robot center (`identity_paths.py --center-offset-in`). The
map now draws hubs and bumps at their manual sizes and positions (`FIELD_ELEMENTS` in auto_paths.py).
Still approximate: landmarks were picked by eye, the hub corners sit on the 6.5 in bump tops, and
robots far from the camera or partly hidden have less exact box bottoms.

**Trench passes (gap_bridge.py, 2026-12-12).** A robot under a TRENCH is partly covered by its roof,
so the detector's confidence drops (0.4-0.8 instead of 0.9) and ByteTrack never confirms it. The map
then drew a straight line from the last to the next sighting, usually across the BUMP. `gap_bridge.py`
re-runs the detector at confidence 0.15 on every frame inside a team's 0.3-4 s gaps, drops boxes that
overlap a robot already in the frame or whose bumpers clearly show the other alliance's color, and
picks the best chain of boxes from the exit box to the re-entry box at physical speed (900 px/s plus
160 px, at most 2.5x area change, up to 3 skipped frames, at least 40% of gap frames filled). A raw
box can go to one team only. Output is `RUN/predictions_bridged/` (boxes marked `"bridged": true`) and
`RUN/gap_bridge.json`; `identity_paths.py` uses it automatically when present.

```bash
.venv/bin/python -u gap_bridge.py --match configs/identity_einstein_f1.json --run runs/consistent_ids_einstein_v1 | tee logs/gap_bridge.log
```

Einstein, against `track/final` (719 boxes): before 595 correct / 0 wrong / 30 unknown / 94 missing /
0 switches; after 644 / 0 / 30 / 45 / 0 (107 of 185 gaps bridged, 307 boxes). The one extra named box
is 2046 at the left edge with a larger box than the answer key. Without the color check one chain
jumped from 4414 onto 2046 (1 wrong). 2046's trip under the near blue trench at 9.8 s and 4065's at
1.9 s now draw through the trench instead of over the bump. Robots behind a hub are still hidden from
this camera, so which far lane they took stays a guess.

For legacy maps without terrain reconstruction, **Guess hidden path: Off / On** (next to Smoothing) draws a best guess of where a robot drove while
it was out of sight, between its last sighting and its reappearance. It is a cubic Hermite curve
that leaves along the robot's heading over its last 0.6 s and arrives along its heading over its
first 0.6 s after reappearing; speeds are capped at 40 field units/s, tangents at the larger of the
straight-line distance or 10 units, and points are kept inside the field. Gaps over 8 s, and the
time before the first or after the last sighting, stay empty. The guess is dotted with a hollow
"TEAM?" marker, and replaces the straight dashed short-gap joins while it is on. Like smoothing,
it is display only: `paths.json` and the MP4/GIF exports are unchanged, and it is a guess, not a
detection. Re-render older pages (`auto_paths.py --render-paths` or `identity_paths.py`) to get it.
The current Glendale local and Haiku demo HTML files have been refreshed without
inference or API calls.

- `track/frames/f_0000.jpg` … `f_0837.jpg`: 5 fps from video time 5.5 s (pre-match, clock 0:20) to 173 s (clock 0:00). Frame `i` is at video time `5.5 + i/5`.
- `track/clip_frames/`: symlinks to the first 123 frames (5.5–30 s). This is the test clip.
- Frames are 1920x1080. The broadcast is split: the wide field camera is the top part (`y` 110–720); the bottom is a second camera. `track_llm.py` crops to `(0, 110, 1920, 720)` and scales by 0.8 before sending; all boxes in JSON results are full-frame pixels.
- Score overlay positions (full frame): blue score x≈780–900, clock x≈900–1020, red score x≈1020–1140, all at y≈65–125. Shift counter `n/6` and shift clock at x≈900–1020, y≈128–165.

## Answer key

`track/final/` is the Opus 5.5 run on the clip after the backward pass. A mentor checked it by hand: all names are correct. Score other models and prompt changes against it with `compare_runs.py`.

## Model results on the clip (123 frames)

| Model | Boxes in the right place | Correct names | Cost |
|---|---|---|---|
| `claude-opus-5-5` (effort medium) | 100% | 100% (answer key) | $2.60 |
| `claude-sonnet-5-5` (effort medium) | 97% | 95% | $1.32 |
| `claude-haiku-5-5` + robot descriptions | 100% | 98% | $0.11 |
| `claude-haiku-5-5` | 96% | 94% | $0.10 |
| `claude-haiku-4-5` | 4% | not usable | $0.62 |

Sonnet's and Haiku 5.5's errors were all the same 868/2910 swap from about 11 s to 23 s. Adding one line per robot about how it looks (`start/robot_looks.json`) cut Haiku 5.5's errors to 11 frames (21.1–23.1 s, 2910 called 868).

Cost experiments with Haiku 5.5 + robot descriptions:

- **One image per call:** not worth it. Haiku's cost is mostly output (about 1,000 tokens per frame), so dropping the previous image saved only about 10%, and calls were not faster. Without the previous picture the boxes jump more, the backward pass split robots into 11 path pieces instead of 8, and names fell to 83%.
- **2.5 frames per second:** half the cost, but the 868/2910 swap came back from the start of the clip to 22.7 s. Names 86%, boxes 93%.
- In both runs the backward pass made names worse than the forward pass alone. Its voting needs work: it should trust clear bumper reads more and change fewer names.
- Next lever for Haiku's cost: shorter output. No model ever read 868's bumper. Cost is about 3,400 input tokens and 380 output tokens per frame, mostly the two images. Ideas to try: send only the current frame; describe each robot's look in the prompt; Opus at effort `low`.

## REBUILT rules the code depends on

- Auto 20 s, then a 3 s pause, then teleop 2:20: transition 10 s (2:20–2:10), shifts 1–4 of 25 s each, end game 30 s (0:30–0:00).
- Overlay `n/6`: 1 = transition, 2–5 = shifts 1–4, 6 = end game. Not shown in auto.
- Both hubs are active in auto, transition and end game. In shifts 1–4 one hub is active at a time. The alliance with more auto fuel has its hub off in shift 1, then they alternate. Fuel still counts for 3 s after a hub turns off.
- 1 point per fuel in an active hub. Tower: auto L1 15 points; teleop L1/L2/L3 10/20/30. Climb level per robot is in the official data, so it does not need scouting.
- The yellow arrow beside an alliance name means its hub is active. The small outer boxes show live alliance fuel count.

## Lovat report format

Source: the Lovat repo, `apps/collection/lib/collection/ScoutReport.ts` and `packages/db/prisma/schema.prisma`.

- Events: `[time_s, action, position, quantity?]`. Actions: START_MATCH, START/STOP_SCORING (fuel count on STOP), START/STOP_FEEDING, INTAKE, OUTTAKE, DISRUPT, CROSS, CLIMB, START/STOP_CAMPING, START/STOP_DEFENDING. Positions: LEFT_TRENCH, LEFT_BUMP, HUB, RIGHT_TRENCH, RIGHT_BUMP, NEUTRAL_ZONE, DEPOT, OUTPOST, NONE.
- Post-match fields: robotRoles, accuracy (0–5 bands), feederTypes, defenseEffectiveness (0–4), intakeType, fieldTraversal, autoClimb, endgameClimb, beached, scoresWhileMoving, disrupts, driverAbility (1–5), robotBrokeDescription, notes.
- Upload: `POST /v1/manager/scoutreports`. A video scout should use its own scouter ("Video Scout") so analysts can filter it.

## Research projects: technical details

### Hybrid shooting teaching pilot (2026-11-17)

The user changed direction to a human-assisted workflow and explicitly authorized
Claude teaching within **$2.80 remaining**, with more training when useful. This
pilot uses the existing shared ledger rather than resetting an allowance. Recorded
new spending: **$0.1722577 across 64 billed calls** (63 Haiku sequence labels and one
Opus batch reviewing eight cases). The older $0.01 uncertain reservation remains.
Shared recorded spending is $2.3117668 / $4.90. No extra funds were requested.

`hybrid_shooting.py` prepares short focal-subject sequences, dedicated outer fuel
counter crops, and local yellow-motion features. The initial 45 detector-selected,
six-frame cases were mostly ambiguous. A second batch of 18 cases highlights the
subject explicitly and shows 12 frames over one second with more air above the
robot. Opus recognizes a continuous outgoing stream in a clear example but declines
to count individually indistinguishable balls. Unknown counts remain null.
The 71 unreviewed records (including eight additional expert reviews) are preserved
in `annotations/shooting_teacher_v1/`; none is independent human truth.

The first local **shooting-support** head fits eight weakly labeled examples, three
shooting, using teacher confidence as a soft target and sample weight. It has zero
human-confirmed examples. Its two usable validation labels are both nonshooting:
their agreement is **not evidence of shooting recall or accuracy**. It is a proposal
tool only. Exact robot attempt counts are not trained yet: the optional rate head
requires at least six reviewed numerical counts with variation. Human corrections
override teacher labels, and drawn custom clips become new source-checked examples.

`train_hub_fuel.py` separately starts **numerical alliance-fuel training** from visible
hub-area yellow motion, hub-active arrow pixels and the previous fuel-counter delta.
Targets are dedicated fuel-counter OCR increases at a fixed nominal two-second delay.
The more-data run trains on QM3/QM11 (375 valid alliance-second examples), validating
on separate-match QM13 (194 examples). Absolute error against these **unreviewed OCR
targets** is 1.8267 fuel per one-second counter interval, versus 3.0773 carrying the
last delta forward and 2.2938 always predicting zero. Additional post-fit diagnostics are a causal
three-second mean (3.2448) and the same ridge model without visual motion features
(2.3749); these diagnostics did not refit or deploy the full model. No parameter sweep used validation. This is
not human-verified ball-count accuracy, attempt counting, or robot attribution; the
model is not deployed into reviewed totals. The earlier same-match numerical pilot
is preserved in `runs/hybrid_hub_fuel_v1/` (181 train / 36 validation examples).

The browser teaching desk is
`http://127.0.0.1:8766/hybrid_shooting_qm3_dense_v2/review.html`.
It plays the original full broadcast (all views), highlights a main-view subject,
supports slow replay/frame stepping, editable action/team/times/counts, editable fuel
OCR, custom drawn main-view clips, browser-local saves, and JSON export/import.
**Save reviewed labels**, then retrain from that file in a new model folder. Browser
saves alone do not retrain. The video is a local symlink, never uploaded or committed.
Main-view examples train this pilot; side views are available for human review.

Fuel reconciliation requires separate human confirmation of the counter readings
and exclusive contribution throughout the padded counter context, including delayed
fuel and human-player contributions. Competing claims, unreadable/gapped/decreasing
OCR and counts inconsistent with reviewed attempts stay unassigned. There is no equal
splitting or normalization to force three robot totals to match an alliance. Exported
subtotals are explicitly counter-interval attributions, **not complete burst or match
totals**; full-match per-robot made totals remain null. Counter-only context is 8–154s
in the main pilot; new clips outside that interval can train visual actions/counts but
have no pre-extracted counter support. A clear counted attempt is different from a
credited make: inactive-hub fuel earns no points, and total match scores can include
tower points and fouls ([official scoring rules](https://firstfrc.blob.core.windows.net/frc2026/Manual/HTML/2026GameManual.htm)).

```bash
# Prepare a NEW run and review its input examples before paid teaching.
.venv/bin/python -u hybrid_shooting.py prepare --plan configs/hybrid_shooting_qm3_dense_v2.json --out runs/my_shooting_pilot
.venv/bin/python -u hybrid_shooting.py scoreboard --out runs/my_shooting_pilot
# Paid: only after cost authorization; shares the existing total/model caps.
.venv/bin/python -u hybrid_shooting.py teach --out runs/my_shooting_pilot --execute
.venv/bin/python hybrid_shooting.py train --out runs/my_shooting_pilot
.venv/bin/python shooting_review.py --run runs/my_shooting_pilot
# Human feedback: no paid calls; use a NEW model/output path.
.venv/bin/python hybrid_shooting.py train --out runs/hybrid_shooting_qm3_dense_v2 --reviews ~/Downloads/shooting_reviews.json --model-out runs/shooting_from_my_reviews
.venv/bin/python shooting_review.py --run runs/hybrid_shooting_qm3_dense_v2 --model runs/shooting_from_my_reviews
.venv/bin/python shooting_review.py --run runs/hybrid_shooting_qm3_dense_v2 --reviews ~/Downloads/shooting_reviews.json --out runs/my_reviewed_fuel_subtotals.json
# Numerical training: dedicated counters, no paid teaching.
.venv/bin/python prepare_hub_fuel_pool.py --out runs/my_hub_counter_pool
.venv/bin/python train_hub_fuel.py --run runs/hybrid_shooting_qm3_dense_v2 --train-run runs/hybrid_shooting_qm3_dense_v2 runs/my_hub_counter_pool/qm11 --validation-run runs/my_hub_counter_pool/qm13 --out runs/my_alliance_fuel_model
```

The existing real pilot model is `runs/hybrid_shooting_qm3_dense_v2/model_ready/`.
The historical `shift_summary.py` reads central score columns and is not used as
a fuel-training target in this pilot. Local training/inference needs no Claude call.
Browser tests verified native video
playback, frame stepping, count edits, navigation, custom-box drawing/discard, and JSON
export. No test edit was marked human reviewed. Unit tests exercise counter parsing,
gaps, ambiguous allocation, inconsistent counts and feedback-driven action/count-head
training with an explicitly synthetic temporary fixture. That fixture is not used in
real training. `track/final/` is an identity answer key, so `compare_runs.py` cannot
score this new action/count task; no shooting answer-key score is claimed.

### Focused NorCal QM3 identity experiment

The user selected `MQZ4Yrw86uQ`, official Qualification 3 at the 2026 California
Northern State Championship, then authorized autonomous work overnight and use of
other same-event matches if useful. Red: 9470/5104/10339. Blue: 3970/2204/7137.
The 3-second URL timestamp is still a title card; video time must not be treated as
match time. Downloaded native 1920x1080 / 59.94 fps footage is local and ignored.

`configs/focus_MQZ4Yrw86uQ.json` holds the reviewed main-camera crop, frozen student
checkpoint, 45–65-second development and 90–110-second later check. No detector
retraining or camera expansion is part of this experiment. The baseline is the
existing local tracker, visual memory and repeated exact OCR (`multicamera_tracks.py`).
It observes 509 boxes in development and 537 in the later clip, but supports no team
names. These are detections, not truth counts. `audit_identity_tracks.py` inspected
11 long crop sequences with Opus: it identifies people/displays/structures among
the detections and physical robot switches in the long blue tracks. The audit cost
$0.253016, charged to the existing shared ledger, not a new budget.

`focus_temporal_teacher.py` compares a Jesse-style current/previous-image controller
with and without robot reference cards. `--gallery` supplies reviewed crops of the
six actual robots; `--haiku-only` fixes the model for a controlled comparison.
This is paid inference/identity-teaching evidence, not a newly trained local identity
model. Every run uses a new output folder, preserves source hashes, caches responses
and spends from the original `datasets/temporal_multicamera_v1_run/ledger.json`.
The $4.90 total includes prior $1.240489 spending. No further funds were authorized;
the user reported $3.70 credits, so the remaining project allowance is the stricter
$3.659511 at the start of this phase. Existing Opus/Haiku sublimits remain enforced.
Estimates given before these calls: crop audit $0.25–$0.50; temporal pass $0.10–$0.25
per 20-second clip. Local work continues if the shared budget is exhausted.

`verify_robot_gallery.py` performs a blind card check (card numbers replace captions)
under that same ledger. Reference cards use development frames only, including a
clear side-camera 10339 bumper. V1's check agreed on all six candidate names but
flagged some images as blurry/occluded; V2 replaces two cards with clearer views.
Cards are enrollment/training inputs, never an evaluation answer key.

`configs/mqz4_identity_checkpoints_v1.json` freezes seven agent-reviewed later identity
checkpoints (3970 plus a 7137 confusion check) before gallery-conditioned held-out
inference. Ambiguous 98-second identities and unclear later 7137 observations remain
unscored. This is a deliberately small partial check, not full-match accuracy or
independent human truth. The initial local baseline geometrically matches all seven
but leaves all seven unknown. `evaluate_identity_checkpoints.py` separately counts
correct, wrong, unknown and missing observations, using geometry-only one-to-one
matching. `compare_runs.py --roster FILE` now supports a different match roster;
its matched named subset is supplemental to the full checkpoint counts.

Supplemental sources were discovered from official event/match rosters and TBA
video embeds, and verified with each official YouTube upload's title/description:
Q11 (`nx7rAYZ6Fwk`, common teams 9470/5104/2204) for reference examples, and Q13
(`spwjMTZKJCE`, includes 7137) for a separate transfer check. Q11's 5104 changes from
red in QM3 to blue, so a useful identity method must recognize chassis rather than
memorize a team's bumper color. These downloads make no Claude calls. No default
model or naming policy has changed.

`--seed configs/mqz4_enrollment_seed_v1.json` supplies a one-time reviewed starting
assignment. This is an enrollment aid, not automatic recognition. With
`--review-after 20`, the controller stops after development and will not make later
paid requests until its output folder contains `development_gate.json` with
`passed: true`. Review post-enrollment checkpoints first; neither the 45-second
seed nor the 60.8-second reference-card source counts as tracking improvement.
`--exclude-enrollment` removes both, leaving two development checks. Keep the command and code
unchanged when resuming, so cached development responses are reused:

```bash
.venv/bin/python -u focus_temporal_teacher.py --start 45 --duration 65 --fps 5 --gallery datasets/focus_MQZ4Yrw86uQ/gallery_v2/references.jpg --seed configs/mqz4_enrollment_seed_v1.json --haiku-only --review-after 20 --out runs/mqz4_identity_seeded_v1 --execute 2>&1 | tee logs/mqz4-identity-seeded-v1.log
.venv/bin/python evaluate_identity_checkpoints.py runs/mqz4_identity_seeded_v1/development_predictions.json --split development --exclude-enrollment --out runs/mqz4_identity_seeded_development_score_v1
```

The local development baseline has four unknown checkpoints and two witnessed
physical identity changes. The seven-checkpoint later baseline has seven unknowns.
An identity controller must improve correct coverage without adding wrong names;
unknowns are retained rather than forced into the roster. Current tooling passes
85 unit tests; these validate bookkeeping/matching, not visual tracking quality.

The full-field gallery-only controller leaves two of three post-seed development
observations unknown and misses one; one of those three is itself a gallery source.
The seeded controller is also losing certainty and is not approved for continuation.
`classify_robot_crops.py` tests the alternative explanation that small full-field
subjects are the problem: supply close crops of the **same frozen detector boxes**
and references, classify each crop independently, retain unknown/nonrobot responses,
and reject duplicate team claims. It never assumes a local track ID stays on one
robot. A nine-frame QM3 development diagnostic and nine supplemental QM11 frames
completed under the same ledger ($0.010103 combined).
`render_identity_predictions.py` makes a labeled before/after video;
`export_identity_examples.py` exports source-linked proposals, explicitly unreviewed,
without images or credentials. These tools do not train local weights.
`configs/mqz4_gallery_v2.json` records the source times/full-frame boxes of every
enrollment card, so the actual images can be checked against the original video.

The same local pipeline on supplemental QM11 observes 596 boxes and supports 107
names for three teams; the untouched QM13 later window observes 516 boxes and
supports 138 names for two teams. These are repeated OCR outputs, **not accuracy
scores**. No ground-truth transfer result is claimed.

The completed crop teacher names one of two non-enrollment development references
correctly and leaves one unknown. On the frozen seven-observation 90–110-second
later set it names three correctly, leaves four unknown, and names none wrongly.
Two additional Opus QM11 panel checks cost $0.0563 and confirm blue-bumper 5104.
The exported V1 data contain 100 Haiku + 12 Opus crop proposals, with 40 unique
crops visually agent-reviewed. `identity_student.py` fits a local ridge identity
head over frozen ResNet18 + spatial HSV features using those crops and enrollment
cards. Its fixed config excludes the two non-enrollment development checks from
training: 41 source crops / 246 deterministic augmentations, ten classes including
unknown. Scores are regression support, not calibrated probabilities. The detector
is unchanged, and inference makes no API calls.

The local head also gets **3 correct / 0 wrong / 4 unknown** on those seven QM3
references, with 63 named observations among 537 detected boxes over the full
20-second clip. Those 63 are predictions, not independently checked correct names.
The separate QM13 readable-bumper subset exposes weak transfer: local head 0/4
named, all unknown; existing repeated OCR 2 correct / 2 unknown. Two of those four
are 6418, which the head has never learned and should leave unresolved. Even the
two learned-7137 examples stay unknown. Thus V1 is experimental and not promoted.
The four QM13 references were frozen before transfer inference and deliberately
favor clear OCR views, not occlusion performance. See `results/norcal_identity_student_v1.json`.
Total Claude ledger at V1: $1.9722652, including $1.240489 from earlier work;
new V1 phase spending is $0.7317762. Local training costs $0 API.

V2 is a **more-data-only** follow-up with identical head/features/thresholds, not a
parameter search. Dense 45–65-second crop teaching on QM3, QM11 and QM13 completed
(estimated $0.15–$0.40 new API; recorded $0.1672439 plus $0.01 uncertain reserve).
Exact existing cached responses were reused without
new calls. QM13 early footage now supplies extra 7137 views; its 90–110-second set
and QM3's old seven checkpoints become regression checks because their V1 outcomes
are known. A fresh nine-reference QM3 120–140-second set is frozen in
`configs/mqz4_identity_late_checkpoints_v2.json` before V2 training or any identity-head
inference on that window. Ambiguous identities remain unscored; this is still sparse
agent review, not independent human truth.

V2 exports **1,695 proposals from 299 frames**, with **179 unique reviewed crops**.
One confident teacher identity (5104 on the flat 10339 robot at 58.2s) was corrected
before training, with original proposal preserved. One QM13 request at 48.4s timed
out; it was not retried, its $0.01 reserve remains, and independent later frames were
processed in a continuation folder. Training uses 180 source crops / 1,080 augmented
embeddings after development exclusions and enrollment cards. It enforces allowed
training windows, source hashes, source-roster labels and crop bounds in code.

Fresh QM3 120–140-second results (nine references, same frozen detector boxes):

| Version | Correct | Wrong | Unknown | Missing |
|---|---:|---:|---:|---:|
| Existing OCR/memory baseline | 1 | 0 | 7 | 1 |
| Local identity head V1 | 2 | 0 | 6 | 1 |
| Local identity head V2 | 3 | 0 | 5 | 1 |

This is a modest gain, not reliable complete tracking. V2 gives 102 named predictions
among 597 detected boxes across the full clip; those 102 are not independently
verified correct names. On the old seven-observation QM3 regression it gets 4 correct,
0 wrong, 3 unknown. On the old four-observation QM13 regression it gets 2 correct,
**1 wrong**, 1 unknown: at 93s it calls 6418 "7137". In V2 both teams are trained;
the V1 reference description of unseen 6418 is historical, not a V2 assumption.

`veto_identity_conflicts.py` adds a **post-hoc** safety guard: if a high-confidence,
exact source-roster bumper read in the same current crop contradicts a learned name,
suppress it to unknown. It never creates names or propagates reads across track IDs.
It removes that one QM13 error (2 correct / 0 wrong / 2 unknown), leaves both QM3
checks unchanged, and needs fresh validation; this is not a new independent test.
The raw head and guarded outputs remain separate. **No default promotion.**

Final recorded shared spend: **$2.1395091**, including earlier $1.240489; this phase
used **$0.8990201 across 620 billed calls**, with one uncertain request reserving
$0.01. Approved headroom after reservation: $2.7504909. Local training/inference and
the OCR veto make no API calls. Results and model hashes are in
`results/norcal_identity_student_v2.json`; source-linked data and review decisions are
in `annotations/norcal_identity_v2/`. Checkable videos/report:
`runs/norcal_identity_2026_11_17/index.html` (serve with `serve_runs.py`, port 8766).

```bash
.venv/bin/python -u identity_student.py train --config configs/norcal_identity_student_v2.json --out runs/norcal_identity_student_v2
.venv/bin/python -u identity_student.py infer --model runs/norcal_identity_student_v2 --tracks runs/mqz4_identity_late_baseline_v2/tracks.json --out runs/mqz4_identity_student_v2_late_check_v2
.venv/bin/python veto_identity_conflicts.py runs/mqz4_identity_student_v2_late_check_v2/predictions.json --ocr-run runs/mqz4_identity_late_baseline_v2 --out runs/mqz4_identity_student_v2_late_veto_v1
.venv/bin/python report_identity_experiment.py results/norcal_identity_student_v2.json --out runs/norcal_identity_2026_11_17
```

These example paths already exist locally; choose new output folders for a new run.

### Team 334 approach review (2026-11-15)

`Team-334-Aproch` is based on `combind-paths` at `af79f22`, which retains newer
visual-memory and viewer work absent from the earlier merge on
`origin/local-tracking+2d-animation`. The [source review](research/team-334-approach.md)
compares `derek-pohl/ai-scouting` at `97184951f9646f047cb5587f4d0aebac8413a729`
with our system. Recommended order: manual identity/shooting corrections, fuel-counter
attribution, then camera fusion and local vision/fuel experiments. No runtime changes,
new experiment, benchmark result, or API charges were introduced by this review.

The README explains each research project. This section gives the technical details. The projects are not in a fixed order. Whatever you try, score it against the answer key (`track/final/`) with `compare_runs.py` where that applies, and record the result in the results table below.

Everything in a Lovat report is built from three inputs:

1. **Robot paths:** boxes per frame, after the backward pass.
2. **Robot actions:** shooting, feeding, intaking, defending, climbing, driving or stationary, per frame (`track_llm.py --actions`).
3. **Official numbers:** alliance fuel per period (TBA `hubScore`, or `overlay_timeline.csv` second by second), climb level per robot and fouls (TBA).

### Results table (keep it up to date)

| Run | Model | Changes | Correct names | Boxes in the right place | Cost per frame | Cost per match (840 frames) |
|---|---|---|---|---|---|---|
| [Glendale QM9 timing](docs/qm9-cuda.md) | Frozen ResNet18 on Apple M2 | 825 prepared frames, compact report | Unscored | 5,506 detections before bridging, accuracy unscored | $0 API | [142.363 s first run](results/qm9_mps.json), [89.064 s repeat](results/qm9_mps_repeat.json) |
| [Stationary return](#stationary-return) | Foreground bands and adjacent boxes | Seven Glendale replays | Identity unverified | 96.23% map, 91.20% candidates | $0 API | Cached research replay |
| [Corner track recovery](#corner-track-recovery) | Reconnect tracks using paired bumper reads and corner detections | Seven Glendale matches | 43 positions added, 33,559 source boxes preserved | 95.86% map, 91.03% candidates | $0 API | About 78 s of CPU OCR across seven cached matches |
| [Short gaps and corner identities](#short-gaps-and-corner-identities) | Check inferred positions and replay camera disagreements | Seven Glendale matches | 7,838 adjusted mask samples, 2,298 corner reads | 5.89 to 4.46 inches on changed samples | $0 API | 232 s CPU for registered OCR across seven cached matches |
| [Track-guided box recovery](#track-guided-box-recovery) | Match unused detector outputs to supported paths | Seven Glendale matches | 31 more candidates, 33,559 source boxes preserved | 91.12% candidates, 162 of 168 center hits | $0 API | 0.71 s median including cache reads |
| [Narrow corner boxes](#narrow-corner-boxes) | Recover partial robot views during interior gaps | Seven Glendale matches | 34 positions, 15 new candidates, 33,559 source boxes preserved | 95.96% mapped, 91.16% candidates | $0 API | Median 0.42 s with cached inputs |
| [Check for foreground changes](#verify-weak-detections-against-the-field-background) | Score unused boxes with a leave-one-match-out classifier | Seven Glendale matches | 39 optional candidates, zero additional center hits | 91.16% before, 91.27% experimental | $0 API | 14.21 s median feature extraction per match |
| [Cross-match appearance check](#cross-match-appearance-check) | Recognize repeated teams from other matches | Seven Glendale matches | 2,250 confident matches with exact local reads, 3,968 additional appearance checks | QM69 withheld conflicts 6 to 5 | $0 API | Offline with cached S4 features |
| [Appearance during OCR gaps](#appearance-during-ocr-gaps) | Repeated gallery matches and disagreement veto | Seven Glendale matches | 33,559 source boxes and all mapped positions retained | 43 disagreements in 5,918 reads at one second and 50 at five seconds | $0 API | Offline five-fold evaluation |
| [Hidden start estimates](#hidden-start-estimates) | Estimate a far trench start after a delayed exit | Seven Glendale matches | 128 low-confidence estimates in QM38, unchanged source boxes and identity scores | 95.73% map including estimates, 91.03% candidates | $0 API | Offline replay |
| [Far lane sightings](#far-lane-sightings) | Pair corner robot boxes with bumper stripes | Seven Glendale matches | 163 extra candidates, 33,559 original boxes preserved | 91.03% candidates, 95.36% map | $0 API | About 1.5 s for all seven from cache including controls |
| [Glendale identity replay](#glendale-identity-replay) | Recover isolated track fragments and check crossings | Seven Glendale matches | 33,559 original boxes unchanged, 97 to 55 disagreements with 5,918 withheld reads | 95.36% map, 90.55% candidates | $0 API | Offline replay, QM69 identity features took 257 s on the test Mac |
| [Guided detection](#guided-detection-and-blind-review) | High-resolution vH2 on 1,646 missing sightings | Seven Glendale matches | Detector-only audit on unchanged maps | 30,995 candidates, 90.55% | $0 API | 38.29 s median concurrent inference |
| [Parallax fusion](#parallax-fusion) | Main and two corner views, gap-only merge | Seven Glendale matches | All 33,559 original boxes retained | 90.45% candidates, 95.25% map coverage | $0 API | Median extra 189 s main, 500 s corners in concurrent runs |
| [Parallax benchmark](#parallax-benchmark) | Experimental main-camera V5 fusion | QM38 and QM57 pilot | 38 of 42 marked centers for baseline and combined | 7,911 to 7,940 candidate slots of 9,780 | $0 API | 181–188 s extra per match on the test Mac |
| [Continuity repair](#continuity-repair) | Rejoin detector fragments and repair short jumps | Seven full replays | 33,559 original boxes, 4,518 of 4,872 masked positions within 1 m | 95.16% map coverage, 96.29% teleop | $0 API | Under 0.2 s per replay for refinement |
| [Lower-camera recovery](#lower-camera-recovery) | Extended coverage + far-side bumper estimates | Seven full replays | 33,559 source boxes and all prior positions unchanged | 93.83% map coverage, 95.33% teleop | $0 API | 12–15 s per match for separate frame reads |
| [Extended coverage](#extended-coverage) | Local detector + CrabBots vH2 + gallery | 5,705 frames from seven Glendale qualifications | 33,559 original boxes preserved | 87.54% candidate slots and 92.03% map including estimates | $0 API | median 225.7 s added detector time |
| [Glendale detectors](#glendale-detector-comparison) | Current + selective CrabBots vH2 | 285 sampled frames, no interpolation | Team identities not evaluated | 99 of 104 visible centers matched, 90.06% candidate slots | $0 API | median projected 344 s total |
| [Glendale selective](#selective-recovery) | 48 crops + CrabBots appearance v2 | Seven full maps | 33,559 input box labels unchanged | 81.82% including estimates vs 80.38% | $0 API | 9.09 s median warm CPU extraction |
| [Glendale map v3](#offline-path-smoothing) | Banded motion smoother and constrained paths | Cached 5 Hz maps | 311,901 input box labels unchanged | 81.49% including estimates, 70.89% with named boxes only | $0 API | $0 API, median added 52 ms |
| answer key | Opus 5.5, effort medium | two images | 100% | 100% | $0.021 | about $18 |
| consistent ids v1 (local_robot_v1) | Local tracklets + per-match appearance + global solver | `consistent_ids.py`; bumper OCR/color; no Claude needed | Clip: 595 correct, 0 wrong, 30 unknown, 94 no box; same 100 frames 82% vs previous best 65%; full-match hold-out 360/10/22 | Detector unchanged | $0 API | $0 API; 93% of full-match boxes named, all six teams |
| consistent ids v1 + gap bridge | Fill 0.3-4 s gaps with low-confidence detections (speed, overlap and bumper-color checks) | `gap_bridge.py` | Clip: 644 correct, 0 wrong, 30 unknown, 45 no box, 0 switches | Detector unchanged | $0 API | $0 API; robots under trenches now on the map |
| consistent ids v1 (temporal detector) | Same, temporal_multicamera_v1 boxes | Also NorCal QM3 | Clip: 611 correct, 14 wrong (overlapping-robot boxes); NorCal 17/20 correct, 0 wrong; hold-out 337/5/12 (Einstein), 58/2/2 (NorCal) | Detector unchanged | $0 API; optional keyframe test $0.1798 | $0 API; 94% of Einstein boxes named |
| consistent ids v1, RapidOCR bumpers | Same, `OCR_READER=rapid` (Windows reader) | `ocr_reader.py`; `results/ocr_compare_v1.json` | Clip: 595 correct, 0 wrong, 30 unknown, 94 no box (same as Apple Vision); whole match 3133 boxes same name, 0 different; NorCal checkpoints 16/0/1 vs 17/0/0 | Detector unchanged | $0 API | $0 API; bumper reading about 10x slower than Apple Vision |
| Hybrid shooting pilot | Claude soft-label initialization + local motion head; separate alliance fuel regressor | Human review/export/retraining; 8 weak action examples; numerical head 375 train / 194 separate-match OCR-target checks | Not an identity score; no verified shooting/attempt-count accuracy yet | Human-highlighted subjects; main-view pilot | $0 local inference; $0.1723 new Claude teaching total | No per-robot match-total claim; alliance numerical MAE 1.8267 against weak OCR targets only |
| NorCal identity student v1 | Frozen ResNet18 + HSV, trained ridge identity head | 41 reviewed/enrollment source crops; detector fixed; experimental | QM3 later: 3/7 correct, 0 wrong, 4 unknown; QM13 transfer: 0/4 named | Same frozen detector boxes; not an independent detection score | $0 API inference; $0.7318 new V1 teaching/audit spend | Not measured; sparse identity check only |
| NorCal identity student v2 | Same features/head/settings; 180 source crops | More QM3/QM11/QM13 early data; no default promotion | Fresh QM3: 3/9 correct, 0 wrong, 5 unknown, 1 missing (baseline 1/9); raw QM13 regression has 1 wrong, suppressed by post-hoc OCR veto | Same frozen detector boxes; no complete-path claim | $0 API inference; $0.8990 whole new phase plus $0.01 reserve | Not measured; sparse checks only |
| baseline | Sonnet 5.5, effort medium | two images | 95% | 97% | $0.011 | about $9 |
| best so far | Haiku 5.5 | two images, robot descriptions (`--robots start/robot_looks.json`) | 98% | 100% | $0.0009 | about $0.75 |
| | Haiku 5.5 | one image (`--one-image`), robot descriptions | 83% (94% before the backward pass) | 96% | $0.0008 | about $0.70 |
| | Haiku 5.5 | 2.5 frames per second (`--step 2`), two images, robot descriptions | 86% (92% before the backward pass) | 93% | $0.0010 per frame used | about $0.40 |
| | Haiku 5.5 | two images | 94% | 96% | $0.0008 | about $0.70 |
| | Haiku 4.5 | two images | not usable | 4% | $0.005 | — |
| local_robot_v1 | YOLO26n | Local detector; 81 training images, 14 held-out test images | Not implemented | 98.8% recall at IoU 0.3; 89.2% precision | $0 API | $0 API for detector; full pipeline not measured |
| local_robot_v2_regions | YOLO26n | 141 teacher-region training images, 86 validation images, same 14 full-field test images; experimental | Not implemented | 86.9% recall at IoU 0.3; 89.0% precision | $0 new API | $0 API for detector; full pipeline not measured |
| local_robot_multivenue_regions_v1 | YOLO26n | 127 multi-venue teacher-region training images, 72 validation images, same 14 full-field test images; experimental | Not implemented | 78.6% recall at IoU 0.3; 98.5% precision | $1.4247 Haiku 5.5 | Fewer extra detections but substantially lower recall than v1; do not replace v1 |
| auto path demo | YOLO26n v1 + ByteTrack | 20 s / 200 frames; 100 checked timestamps; approximate field projection | Anonymous IDs | 88.6% recall at IoU 0.5; 91.8% precision | $0 API | $0 API; full-match run not measured |
| teacher audit | Haiku 5.5 | Sequential prompt, 40 checked frames after frame-0 seed; before identity cleanup | 90% | 97% matched overlap; see detection recall above | about $0.0007 | Not measured on full match |
| identity coaching pilot | Haiku 5.5 + existing local tracks | Two crop-selection rounds; four teams accepted | 229/229 matched names; 39.4% reference coverage | Detector unchanged | $0.03116 total recorded pilot, plus $0.05 uncertain reserve | Not measured on full match |
| distant SF camera adaptation | YOLO26n fine-tuned from v1 | Native 1080p field crop, 5 reviewed SF train frames, dedicated camera thresholds | Not measured | 4/4 far observations on 2 reserved times; no far extras; very small same-camera check | Shared round total $0.04206 plus $0.05 uncertain reserve | Not measured; SF profile only |
| combined paths | Existing detector + local identity evidence | Mutual motion/color fragment matching; bounded estimated gap positions | Einstein 229/229 matched; 39.4% coverage, unchanged | Detector unchanged | $0 new API | Not measured; Glendale 3501 gains 44 observed path points and 20 estimated points |
| local visual memory | Local appearance/motion + backward identity evidence | Expanded metric; 20-epoch Glendale detector adaptation; two final Haiku reviews | Einstein 229/229; 39.4% coverage | Glendale held-out 12/12 boxes, 0 extras vs 9/12, 4 extras; two frames only | Shared ledger $0.05218 recorded + $0.05 reserve / $4 cap | Six Glendale names resolved; reviews mixed, no confirmed swaps; incomplete occlusion coverage |
| direct Glendale Haiku demo | Haiku 5.5 forward + backward tracking | 100 frames, 5 fps, same calibration as local demo | No independent checked identity key | Single held-out frame: 5/6 boxes, 0 extras; local detector 6/6 | $0.04716 for this run | Misses partly hidden 3328; view labeled video and paths together |
| temporal multi-camera v1 | Haiku 5.5 + selective Opus 5.5; local YOLO student | 130 train images; PNW validation; later Wisconsin side check; same-pipeline Einstein replay | Einstein 377/377 matched names; 64.9% reference coverage vs 39.1% fresh baseline | Side IoU 0.5: 16 TP / 3 FP / 1 FN vs 6/24/11; small agent-labeled check | $1.240489 total / $4.90 cap; later work $0 API | Four Einstein teams; two unknown. Old 14-image test has six more extras; checkpoint stays opt-in |
| NorCal QM3 identity focus | Frozen student detector/local memory vs temporal Claude with robot enrollment cards | Development 45–65 s; later check 90–110 s; supplemental Q11/Q13 | Local baseline: 0 correct, 7 unknown, 0 missing on seven reviewed checkpoints; candidate pending | Detection training unchanged | Opus audit $0.253016 plus subsequent inference, all within original $4.90 shared cap | Partial agent-reviewed identity check; no full-match claim or default change |

Target for scouting hundreds of matches: at least 98% correct names and 95% boxes in the right place, below $1 per match.

### Trained result: `local_robot_multivenue_regions_v1` (2026-11-03)

The multi-venue Haiku teaching run made 1,795 billed calls across Sacramento, San Diego, Wisconsin, and Pacific Northwest championship finals. Five invalid labels were excluded without retrying. Teacher spend was **$1.4247**, inside the $2.30 run cap. The strict full-field automatic filter only retained 3 frames, so the local training set safely fell back to reviewed confident robot-region labels: 127 train images / 225 boxes, 72 validation images / 122 boxes, and the existing independent 14-image / 84-box full-field test set.

YOLO26n selected epoch 4 and stopped early after 16 of 60 requested epochs. At IoU 0.5 it found 64 of 84 test robots with 3 false positives and 20 misses (95.5% precision, 76.2% recall). The existing `local_robot_v1` found 75 with 18 false positives and 9 misses (80.6% precision, 89.3% recall). The new experiment is very conservative—at IoU 0.3 it reaches 98.5% precision—but it misses too many robots to replace v1 for path tracking. Keep it as an evaluated experiment, not the default detector.

### Project: Teach a local model with Claude

The idea: Claude is accurate but costs money per frame. A small detector (for example YOLO or RF-DETR) runs free on a Mac once it is trained. Use Claude as the teacher:

- Training labels: the boxes from the Opus and Sonnet runs (`track/final/`, `track/sonnet_final/`). Label more frames with Sonnet from several matches and venues (about $0.01 per frame). One class ("robot") or two ("red robot", "blue robot").
- Train the detector on the labels, then follow robots between frames with a standard multi-object tracker (for example ByteTrack or BoT-SORT).
- Call Claude only for the hard moments: when the tracker loses a robot, when two same-color robots pass close, or to read a bumper from a small crop (a crop costs about 1/20 of a full frame).
- A robot looks the same all event, so a small gallery of checked crops per team can name robots by look, using a free image-similarity model.
- Watch the licenses: Ultralytics YOLO is AGPL.
- Open questions: how many labeled frames are needed, and does a detector trained at one venue work at another.

**Open-source research (November 2026).** Not yet tested on our video. Speeds on a Mac are estimates from published GPU and CPU numbers.

| Part | Best candidates | Notes |
|---|---|---|
| Robot detector (trained on our labels) | [RF-DETR](https://github.com/roboflow/rf-detr) S or M (Apache-2.0); [YOLO26](https://docs.ultralytics.com/models/yolo26/) s (AGPL) | FRC teams report usable detectors from about 300 frames, or less than one match of frames. Our Claude labels are enough to start. YOLO trains on a Mac with `device="mps"`. Suggested classes: `robot_red`, `robot_blue`, `bumper_number`. |
| Tracker | BoT-SORT with an appearance model, from [BoxMOT](https://github.com/mikel-brostrom/boxmot) (AGPL) | Hold it to exactly 3 tracks per color. FRC users report name swaps after occlusions of a few seconds; fixes include bumper-color histograms, speed prediction and "fingerprinting" each robot during auto. |
| Bumper digits | [PARSeq](https://github.com/baudm/parseq) (Apache-2.0, fine-tune on our bumper crops); Apple Vision as a no-training baseline | Key trick: the schedule gives the 6 teams, and bumper color splits them 3 per alliance, so the reader only chooses 1 of 3. Vote across a whole track, not per frame. No public FRC project reads bumper numbers reliably without this. |
| Local AI model for hard moments | [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-9B) 4B or 9B (Apache-2.0); [Moondream 3.1](https://huggingface.co/moondream/moondream3.1-9B-A2B) (detect and point skills); [Molmo2](https://huggingface.co/allenai/Molmo2-8B) (points and video tracks; research and education use) | Run on a Mac with [mlx-vlm](https://github.com/Blaizzy/mlx-vlm). Ask only "Which of A, B or C is this robot?" with a few crops. |
| Zero-shot finders (no training) | SAM 3 / 3.1 (text prompt, tracks in video; needs a CUDA GPU), YOLOE-26, Florence-2 | Not tested on "robot". Probably weak against the field structures; useful to pre-label frames. |

Estimated time per match on an M-series Mac: detection 20–35 s, tracking under 5 s, digit reading 15–30 s, local AI for hard moments 0.5–3 min. That is about 1–4 minutes and $0 per match, so hundreds of matches fit in one overnight run.

Prior FRC projects to learn from: [NimbleValley/auto-scout](https://github.com/NimbleValley/auto-scout) (YOLOv8 on red/blue bumpers), the Iowa State project ([Chief Delphi](https://www.chiefdelphi.com/t/scouting-automation-project-iowa-state-university/520629); YOLOv8, BoT-SORT, EasyOCR), [Computer Vision Scouting](https://www.chiefdelphi.com/t/computer-vision-scouting/511642) and the [AI Scouting Retrospective](https://www.chiefdelphi.com/t/ai-scouting-retrospective/517438).

First tests:

1. Train RF-DETR-S and YOLO26s on the checked clip frames, and compare visible-robot detections on held-out frames. The first local baseline uses the smaller YOLO26n. Evaluate continuity through fully hidden frames separately at the tracking stage.
2. Measure bumper digit height in pixels at 1080p, and test Apple Vision and PARSeq with the 1-of-3 rule.
3. Run BoT-SORT on the full match, and count name swaps.
4. Only then, test whether a local AI model fixes the hard moments.

### Project: Try other AI models

Compare hosted models (OpenAI GPT, Google Gemini, others) and open models on the clip, with the same prompt and the answer key. Things to look for: price per image, built-in box output (Gemini returns boxes on a 0–1000 grid), whole-video input (one call per clip instead of one per frame), batch discounts, and how well each reads small bumper digits. Research results go in the results table and in this section.

Cheaper settings to test with Claude: one image per call instead of two, effort `low`, 2.5 frames per second, a smaller image (scale 0.6), prompt caching for the system prompt, and the Batch API (50% price; needs calls that do not depend on the previous answer).

**Hosted model research (November 2026).** Not yet tested on our video. Prices and benchmark numbers are from the linked pages as of 2026-11-01; check them again before a big run. Cost per match assumes our current design: 840 frames, two 1536x488 images per call, about 380 output tokens.

| Model | Price per million tokens (in / out) | Box output | Video input | Detection / OCR score* | Est. cost per match |
|---|---|---|---|---|---|
| OpenAI `gpt-6.1-terra` | $1 / $5 | From the prompt only | No | 84.7 / 81.9 | about $3.65 ($1.85 with Batch) |
| Google `gemini-4-argon` | $2 / $10, **doubles on 2026-12-01** | Native `box_2d` (0–1000 grid) | Yes | 82.5 / 85.7 | about $8 ($4 with Batch); about $16 after Dec 1 |
| Google `gemini-3.8-flash` | $0.75 / $3.75, **doubles on 2027-01-01** | Native `box_2d` | Yes | 68.1 / 72.8 | about $3 per frame-by-frame match; about $0.65 with video input |
| Alibaba Qwen3.8 Max | $2 / $6 | No official format | Yes | 76.7 / 74.0 | about $5.40 |
| Anthropic Claude Haiku 5.5 | $0.10 / $0.50 (Batch $0.05 / $0.25) | From the prompt | No | 65.8 / 61.2 | about $0.70 (measured on the clip) |
| Anthropic Claude Sonnet 5.5 (our baseline) | $2 / $10 | From the prompt | No | 74.3 / 66.3 | about $9 (measured) |
| Anthropic Claude Opus 5.5 (answer key) | $4 / $20 | From the prompt | No | 74.5 / 78.3 | about $18 (measured) |

\*From [Roboflow Vision Evals](https://playground.roboflow.com/evals) (2026-10-26): detection mAP@50 / OCR score on general images, not small bumper digits. Grok 4.7 (40.4) and Mistral Large 4 (59.3) scored too low for this task. Haiku-level scores failed in our own test.

Notes:

- Sources: [OpenAI pricing](https://developers.openai.com/api/docs/pricing), [OpenAI images](https://developers.openai.com/api/docs/guides/images-vision), [Gemini pricing](https://ai.google.dev/gemini-api/docs/pricing), [Gemini image understanding](https://ai.google.dev/gemini-api/docs/image-understanding), [Gemini video](https://ai.google.dev/gemini-api/docs/video-understanding), [Gemini media resolution](https://ai.google.dev/gemini-api/docs/media-resolution), [Alibaba pricing](https://www.alibabacloud.com/help/en/model-studio/model-pricing).
- Gemini image cost does not depend on image size. The `media_resolution` setting picks it: 280, 560, 1,120 (default) or 2,240 tokens. The highest setting may help read small digits.
- Gemini video input costs only about 70–280 tokens per frame, so one call per short clip could replace one call per frame. At that resolution it probably cannot read bumper numbers. Idea: Gemini Flash tracks positions in 10-second video chunks, and a high-resolution single-frame call reads team numbers every few seconds.
- Gemini rate limits for Batch are small on the first paid tier (about one match per batch queue).
- OpenAI says its models struggle with precise positions, but Terra still has the top detection score in the benchmark. Test it.

First tests: run the same 50–100 frames of the clip through `gpt-6.1-terra` (reasoning none and low) and `gemini-4-argon` (`media_resolution` high and ultra_high). Score names and boxes against the answer key. Then test the Gemini Flash video-chunk idea.

### Project: Who is who (robot identity)

- Sonnet swapped 868 and 2910 from about 11 s to 23 s. No model ever read 868's bumper.
- Ideas: describe each robot's look in the prompt; name robots from a gallery of checked crops; give more weight to clear bumper reads in `backward_pass.py`; ask a person to settle only the few unsure moments.

### Project: Where on the field (field map)

- The wide camera does not move, so one mapping works for the whole match. Pick at least 4 points with known field positions (hub corners, AprilTags, field corners) from the 2026 game manual drawings. Fit a homography (a fixed transform from image pixels to field meters, for example `cv2.findHomography`).
- Use each robot's bumper line (bottom middle of its box) as its floor position, not the box center.
- Define the areas as rectangles in field meters: blue zone, neutral zone, red zone, the 4 trenches, the 4 bumps, the 2 hubs, depots and outposts. Draw them back on the frame to check that they line up.
- Match clock: convert video time to match time with the clock column in `overlay_timeline.csv`, so every event has a time from the start of auto.

### Project: Points per robot

1. Propose shooting windows, then review the subject, identity and action in video.
2. Read dedicated alliance fuel counters separately from total match points; preserve missing/invalid OCR as unknown and account for counter delay.
3. Keep increases unassigned unless a reviewer confirms the readings and exclusive contribution over the relevant counter context. Do not split overlapping shooters by time alone.
4. Keep unassigned amounts explicit. Do not scale robot totals to force agreement with official alliance totals. Cross-check coverage against official data.
5. Keep tower/foul points separate from fuel; official tower data can support a later full report.
- Signs it works: the three robots add up to the official alliance fuel in every period, "unassigned" is under 10%, and a hand count of one robot for one shift agrees.

### Project: Everything Lovat records

| Lovat event or field | How it could be computed |
|---|---|
| `START_MATCH` + position | Robot's floor position in the first frame, nearest of the 5 start spots (left trench, left bump, hub, right bump, right trench). Confirm what "left" means in the Lovat app for each alliance. |
| `START/STOP_SCORING` + count | Shooting windows, with the fuel assigned to each window. Position `HUB`. |
| `START/STOP_FEEDING` | Runs of action `feeding`. The count is hard to measure. |
| `INTAKE` + position | Runs of action `intaking`. Position from the field area (neutral zone, depot, outpost). |
| `CROSS` + position | The robot's path enters and leaves a trench or bump area. |
| `START/STOP_CAMPING` | Robot moves less than about 0.3 m inside a trench for more than 3 s. |
| `START/STOP_DEFENDING` | Runs of action `defending`, or within about 1 m of an opponent on the opponent's side for more than 2 s. |
| `CLIMB` | First frame of action `climbing` near the tower. The level comes from TBA. |
| `DISRUPT` | Auto only: the robot takes or pushes fuel on the opponent's side. Ask Claude to judge these frames. |
| `robotRoles` | Share of match time in each action; cycling = intake then score, repeated; immobile = not moving for more than 30 s. |
| `fieldTraversal` | From the `CROSS` events: trench, bump, both or none. |
| `intakeType` | Ground, outpost, both or neither, from where it intakes. |
| `scoresWhileMoving` | The robot moves faster than about 0.5 m/s while shooting. |
| `beached` | Not moving for more than 2 s on a bump or fuel pile while trying to drive. Ask Claude to confirm. |
| `feederTypes` | Ask Claude, with crops of the feeding windows. |
| `autoClimb`, `endgameClimb` | From TBA. |
| `accuracy` | Made = fuel from the points project. Attempts = ask Claude to count fuel launched per shooting window. Low confidence. |

### Project: Ratings and notes (the team's whiteboard fields)

- Fields: driver ability 1–10 + notes, accuracy 1–10, defensive ability 1–10 + notes, defendability (plays well while defended) 1–10 + notes, fuel scoring ability 1–10, short auto description, pick preference (1st pick, 2nd pick, do not pick), general notes.
- One Claude call per robot per match, with the robot's timeline and numbers and a contact sheet of crops. Put a scoring guide in the prompt with an example of a 2, a 5 and a 9, so a rating means the same thing every match. Every rating gets one line of evidence.
- Defensive ability: compare the defended robot's scoring rate with and without this robot close. Defendability: this robot's own scoring rate with an opponent within about 1 m, compared with when it is free.
- Compare with ratings from 8033's human scouts in Lovat at an event where both exist.

### Project: Send reports to Lovat

- One JSON per robot in Lovat's `scoutReportSchema` format. Convert 1–10 ratings to Lovat's scales (driver ability 1–5, defense 0–4, accuracy bands 0–5). Keep defendability, pick preference and the 1–10 ratings as extra fields until Lovat adds them.
- Send with `POST /v1/manager/scoutreports` as a scouter named "Video Scout". First ask the Lovat team about that route: a research pass found it may have no login check.

### Project: Hundreds of matches

- Get match lists and video links from The Blue Alliance.
- Find the match start automatically (the overlay clock shows 0:20 and the robots are still), and skip frames where the overlay is missing (replays, cutaways).
- Test at several venues: lighting and camera angles change.
- Track the cost per match for every run.

### Project: Knowing when it is right

- Make more answer keys: check more clips and matches by hand, at different venues and in crowded moments.
- Compare video-scout reports with human scout reports in Lovat for the same matches.

## Path-animation release packaging

`release/run.py` creates an isolated environment, installs `release/requirements.txt`,
selects GPU/CPU automatically, and launches `auto_paths.py` with the bundled model.
The ZIP includes the Python/HTML sources, demo calibration, v1 weights, AGPL license,
and a model checksum manifest. It excludes credentials, videos and environments.
Mac runtime tested; Windows/Linux launchers have not been platform-tested.

## Landmark recognition pilot

### Human floor-landmark labeling

`label_landmarks.py` makes a self-contained offline browser page for creating the
ground-truth correspondences needed to calibrate a fixed broadcast camera. It reads a
local video, writes sampled JPEG frames and `label_landmarks.html` to a **new** output
directory, and makes no network or Claude request:

```bash
.venv/bin/python label_landmarks.py path/to/match.mp4 --out runs/casac_main_wide_labels --start 5.5 --duration 20 --every 2
```

Open the generated HTML page, select each sampled frame, and click four or more
points that are fixed to the carpet or the field boundary. Give each point its
top-down percentage coordinate (blue-to-red x and far-to-near y) from the game manual.
Do not label robot positions, hub tops, or a landmark hidden by a robot. Download
`landmark_labels.json` and keep it next to that tournament-camera preset. A stable
wide broadcast view normally needs one calibration; cuts, replays, and zoomed views
need separate labels or must use the rough fallback.

The labeler includes field corners, center-line boundary intersections, and boundary
midpoints. Mark every one that is visible (six to eight is preferable), then use
**Download this frame's camera.json**. `auto_paths.py` robustly fits the homography
from four or more correspondences and records the total/inlier landmark counts. This
reduces the effect of one slightly misplaced click; always inspect its calibration
preview before trusting a path.

The JSON contains all sampled image points plus their known field coordinates. It is
the human-reviewed training/validation source for a future keypoint model, and it can
also be used to check one camera homography before drawing robot paths. The tool does
not yet train or automatically apply a keypoint model; that deliberately remains a
separate measured step.

` .venv/bin/python -u train_landmarks.py` prepares `datasets/landmarks_v1/` and
launches 30 epochs in `runs/landmarks_v1/`. It reuses the six rough hub/bump polygons
in `start/prematch_labels.json` as bounding boxes. Fifty frames at 5.5–25.1 seconds
train the detector; twenty at 35.5–45 seconds provide same-camera validation.
Temporal separation does not demonstrate generalization to another camera or venue.
The labels are approximate, propagated with a fixed-camera assumption, and can include
occlusions. Inspect `datasets/landmarks_v1/labels_preview.jpg` before treating them as
reliable annotations. No Claude requests are made. Progress is in
`runs/landmark_jobs/v1.log`; the training wrapper prints a heartbeat every 25 seconds.

This is structure recognition, not a floor-point alignment model. Hub bounding-box
centers must not be used as coplanar floor landmarks. Accurate floor correspondences,
separate-match testing and rejection of uncertain fits are still required before
connecting predictions to automatic calibration. `compare_runs.py` requires robot
identities and cannot score this six-class landmark task; no robot-answer-key score
or field-position accuracy is claimed. Training results are pending.

### Second camera replay

Run `.venv/bin/python merge_angles.py primary.mp4 secondary.mov` for a timing report, or add `--output dual.mp4` for a 2560×720, 30 fps H.264 replay. Requires FFmpeg, NumPy and SciPy. Use match clips, since memory scales with duration. Only the first audio track from the primary recording is included. Check the video before sharing, since both camera views are visible.

Secondary time equals primary time plus the reported offset. For example, +37.78 trims 37.78 seconds from the secondary recording. A negative shift trims the primary. The shorter remaining picture determines the end with normal continuous audio. A manually verified `--offset SECONDS` bypasses audio analysis for silent recordings.

The estimator cross-correlates changes in normalized log spectra at 10 ms intervals. It requires 12 seconds of overlap, a global peak at least eight standard deviations above the mean, and agreement within 50 ms from at least two thirds of the independently searched sections. Section strength is a peak z-score, not a probability. Edits, camera latency and clock drift can still cause visual misalignment. Check motion at both ends. This tool keeps camera coordinates separate and does not triangulate robot positions.

| Recording | Shared audio | Section offsets | Agreement |
| --- | ---: | ---: | ---: |
| 2026 MTTD Q24 webcast and opposite sideline | 170.4 s | +37.78 to +37.79 s | 6/6 |

This measures synchronization only. There is no labeled two-camera trajectory reference for this match.

### Two-camera field tracking

Run `.venv/bin/python field_fusion.py INPUT INPUT/sightings.csv INPUT/calibration.json NEW_OUTPUT --test-gaps` on aligned 5 Hz samples. This offline research tool expects detections and accepted bumper reads prepared separately.

* The calibration JSON has `start` (time of sample zero in seconds), `begin` inclusive and `end` exclusive in replay seconds, and two `cameras` in front, phone order. Each has a directory `name`, a 3×3 `matrix` mapping full-frame pixels to inches (blue wall x=0, far broadcast rail y=0), and optional `exclude` rectangles [left, top, right, bottom] for the bottom center of static false positives. Convert percent-based matrices to inches before use.
* Each camera directory contains det.jsonl with one JSON list per frame, including empty lists. Each detection supplies `box` [left, top, right, bottom], `c` detector confidence, `color` alliance and `share` color fraction. Sightings CSV starts with a header followed by replay seconds, secondary seconds, team, front box, phone box. Boxes are JSON arrays matching detections exactly, or blank.
* At each tick, associate same-color observations within 34 inches one-to-one and average by confidence. Link fragments by motion with at most one missing tick. Transfer names up to two seconds in either direction, skipping ambiguous ties. tracks.csv includes only detection-backed positions. Look at source, fragment and anchor distance before interpreting a path. A zero anchor distance means a direct number read.
* checks.csv hides two-second blocks of OCR from both cameras, keeping the boxes. Each reference is the average of the available OCR-identified projections. Optional occlusions.csv and blackouts.csv mask one frame and five frames respectively, rotating through five phases in each direction. Helper OCR is hidden during each gap. Score against the removed view's projected box. Single-view recovery uses interpolation between named endpoints. Combined recovery prefers an available detection and falls back to interpolation. Blank errors mean no estimate.

| MTTD Q24, replay 4–167 s | Broadcast wide | Phone | Combined |
| --- | ---: | ---: | ---: |
| Named samples out of 4,890 possible | 294 | 583 | 884 |
| Withheld identities within 30 inches out of 251 | 37 | 187 | 209 |

The union of the independently named samples contained 819 distinct team-times. With both outage directions pooled, the one-second test recovered 142/263 within 30 inches using one camera and 190/263 with fusion. For single missing frames both recovered 224/263. On 143 one-second cases where both returned a position, median discrepancy from the hidden view was 1.4 inches for interpolation and 8.1 for fusion. These are consistency checks against noisy camera projections, not ground truth. The same team-time can be tested in both directions. All 12 simultaneous exact number matches were for 5924. Two of six robots lacked usable reads. Fixed calibrations, partial occlusion, color errors and identity switches limit generalization.

### Offline path smoothing

Inspired by [CrabBots Scout](https://scout.crabbots.com/how-it-works.html), v3 uses a low-cost approximation of offline tracking. It reuses saved field coordinates. No extra video decoding, neural inference or OCR is involved. It only affects estimated paths.

On regular frame grids, path_completion.py solves a banded least-squares problem for each team's full trajectory with a penalty on acceleration. This uses future and past positions like a fixed-interval Kalman smoother. For gaps up to 10 seconds, a projected anonymous box must be within 32 inches of the prediction, at least 26 inches from existing observations, have confidence ≥0.55 and beat the next eligible team by over 18 inches. Ties between boxes abstain. A directed graph selects the most supported feasible chain between named endpoints. Repeated detections from the same anonymous track are required. Each leg retains the five-second terrain limit. A second smoothing pass updates direct interpolations only when within 24 inches of the original estimate and compliant with terrain and speed limits. Irregular grids use the original planner. All additions are flagged estimated. There is no live extrapolation.

Run `.venv/bin/python evaluate_completion.py "/path/to/runs" new.csv` with a fresh output name. [Per-match replay](results/glendale_completion_v3.csv) covers 67 Glendale qualifications with 815 frames each, counting all six roster slots including one absent track in QM48. Of 327,630 team samples, 232,255 had named box support including accepted bridges. Covered samples rose from 266,435 to 266,986. The 935 anonymous estimates include replacements for previously interpolated positions. Sixteen matches gained coverage and none lost it. compare_runs.compare_local verified unchanged raw inputs. Median reconstruction took 24.72 ms before and 78.61 ms after, with a median paired increase of 51.7 ms and 95th percentile of 93.2 ms. This excludes loading, imports, rendering and all upstream steps.

Masking seconds [9,11) every 20 seconds across all teams removed 21,334 named non-bridge samples. Among 18,858 positions available from both versions, mean error fell from 13.98 to 13.41 inches and agreement within one meter rose from 92.70% to 93.59%. Restoring the hidden boxes with synthetic anonymous track IDs gave 14,104 matching assignments out of 14,146 attempts. This test assumes consistent short tracklets. The source tracker is a proxy reference and can be wrong. Neither that agreement nor the coverage gain measures true identity accuracy in natural occlusions.

### Selective recovery

Choose **Fast + targeted search and robot gallery** when scouting a match or tournament. The option adds a map pass before frame cleanup. For an existing set of predictions with the original full frames, add `--selective 2026cagle_qm69 --tile-budget 48 --appearance-weights runs/crabbots/appearance-v2/best.pt` to identity_paths.py with the original match start and a fresh output folder. The key selects the event and qualification number. Other keys use only their own match. Set the budget to zero to disable tile searches. A model still loads for the gallery.

The 960-pixel full-field detector stays unchanged. Up to 48 native 320 × 320 windows target consecutive samples near the edges of long gaps. The pass rejects clipped boxes, duplicates and candidates too far from the expected position. Motion, team appearance and available bumper color constrain acceptance. The gallery samples at most 16 high-confidence detections per team and five crops per unknown track. Only named tracker boxes enter future galleries. Files under runs/appearance_gallery are separated by event and encoder. Earlier qualifications contribute the latest available gallery per team.

The optional [CrabBots appearance-v2 checkpoint](https://huggingface.co/CrabbotsAI/CrabbotsScout/tree/340fade9975522ab60ca78cf984bc0b077bf72a3/appearance-v2) is AGPL-3.0. Place the downloaded best.pt at runs/crabbots/appearance-v2/best.pt. The tested SHA-256 is `8dd7c76dd2df037bd5087bd40dd41560ec2309ec64ca9dfe543cf39512221cc5`. Weights stay outside git. The loader reads a tensor state dictionary with weights_only enabled. Input is a 128-pixel square with 6% crop padding. We pool mean and max trunk features once, omitting mirror inference and per-match fitting. Without that file the app uses ImageNet ResNet18 and a separate gallery.

For a team with sparse original sightings and no current gallery, prior-only assignments require repeated agreeing bumper colors, both partners visible at the same time on multiple samples, and high previous appearance similarity. A repeated opposing roster read blocks that track. Conflicts on multiple tracks suppress all prior-only assignments for that team. Missing OCR files disable the fallback. These checks were added after the initial QM61 pass picked up several 6036 reads on proposed Team 4 tracks. All new points remain estimates. They cannot rename the original detector output or alter scout report scoring.

Reproduce from an archive with the original Glendale qualification frame folders and matching retry2 prediction folders. Run from the repository in the vision environment.

```sh
.venv/bin/python evaluate_selective.py "/path/to/Auto Scout" runs/selective_new --appearance-weights runs/crabbots/appearance-v2/best.pt --budget 48
```

The evaluator checks the original start and frame rate. It scores all six team slots at each 5 Hz sample, excludes extra terrain vertices, and calls compare_runs.compare_local to verify original labels and boxes. The gallery, tiles_only and no_history columns disable high-resolution search, unknown track recovery and previous-match examples respectively during assignment. All use appearance verification. Only the combined path was timed. Read, detect and encode are seconds after model warmup. Solver time, imports, model initialization, original tracking and rendering are excluded. The first half of selected named crops supplies a separate check against two later crop groups per qualifying team. This is a consistency check against existing labels. It does not validate real hidden identities, and the external encoder's training overlap with Glendale is unknown.

The seven available full matches with preserved 1080p frames were QM38, 42, 50, 52, 57, 61 and 69. These are development replays, with thresholds and budgets adjusted using the same sample.

| Map mode | Covered samples of 34,230 | Coverage |
|---|---:|---:|
| Original tracker and accepted bridges | 23,575 | 68.87% |
| Previous terrain and smoother estimates included | 27,513 | 80.38% |
| 48 tiles with appearance verification | 27,704 | 80.93% |
| Gallery on previously unnamed tracks | 27,842 | 81.34% |
| 48 tiles and gallery without previous qualifications | 27,731 | 81.01% |
| [48 tiles and event gallery](results/glendale_selective_48.csv) | 28,007 | 81.82% |
| [96 tiles and event gallery](results/glendale_selective_96.csv) | 28,012 | 81.83% |
| [96 tiles and generic ResNet18](results/glendale_generic_96.csv) | 27,612 | 80.67% |

The 48-tile run used 336 windows, produced 139 candidate boxes and retained 55 tile and 255 gallery estimates. Gains also include terrain interpolation. Some estimates replace earlier estimates. The warm CPU extraction median was 9.09 seconds (7.02–18.79), compared with 12.95 seconds at 96 tiles. The 96-tile comparison used cached feature vectors and applied color checks from the same original frames separately. Generic and CrabBots 96-tile frame reading used different concurrency. Avoid comparing their timing directly. In the 48-tile run 60 of 80 held-back appearance groups were accepted, all agreeing with the tracker. The other 20 abstained. This test excludes the prior-only fallback.

Of the 494 net additional samples, 334 came from QM69, including 277 for Team 4. This identity has no surviving named box anchor and is especially uncertain. Removing QM69 gives 81.77% before and 82.31% after. Inspect prior-only tracks before relying on them for robot scoring or defense. No ground-truth increase in identity accuracy is claimed.

### Glendale detector comparison

The [CrabBots model card](https://huggingface.co/CrabbotsAI/CrabbotsScout/tree/340fade9975522ab60ca78cf984bc0b077bf72a3) describes YOLO11s vA0 and YOLO11m vH2. Download detector-vA0/best.pt and detector-vH2/best.pt as vA0.pt and vH2.pt in a local weights directory. The benchmark verifies the two AGPL-3.0 checkpoints against that revision. They are not distributed in git.

Run in a vision environment with the original Glendale archive. Use fresh output directories. No hosted inference or paid labels are needed.

```sh
.venv/bin/python benchmark_crabbots.py "$ARCHIVE" "$WEIGHTS" runs/crab_new
.venv/bin/python score_crabbots.py "$ARCHIVE" runs/crab_new
.venv/bin/python detector_deadlines.py "$ARCHIVE" runs/crab_new/summary.csv runs/crab_new/windows.csv
.venv/bin/python replay_crabbots.py "$ARCHIVE" "$WEIGHTS" runs/crab_new_qm50 --qm 50
```

**Detector measurement.** The 285 sampled frames are spaced four seconds apart with a staggered phase across the seven surviving Glendale frame folders. All methods used the same calibrated field crop, Metal GPU, batches of four and field validity filters. The original model is temporal_multicamera_v1 at 960. CrabBots detectors ran at 1280, with a 960 ablation for vA0. Separate bumper boxes are excluded. Three empty vH2 results after a QM69 NMS timeout were rerun individually and their measured retry inference added. The scripts now retry empty frames automatically.

[Per-match results](results/glendale_crabbots_detectors.csv) use 0.30 confidence unless marked low (0.10, also the app's intake threshold before tracking). Slots are distinct projected candidate boxes capped at six, and at three per side for classifiers that supply alliance color. This proxy can overcount people or duplicate robots. The fusion variant uses confidence-weighted coordinates without test-time augmentation. The rescue variants retain local boxes and run an extra detector only for incomplete frames. They reject overlapping or nearby duplicates. No interpolation, gallery or terrain estimates enter the counts. Raw candidate coverage does not measure named tracks.

**Cross-checks.** compare_runs.iou suppresses duplicates, and one-to-one IoU ≥0.5 matching checks against archived named tracker boxes. That reference favors the incumbent and misses difficult robots. A separate visual spot check marked [104 apparent robot centers](results/glendale_visible_centers.json) in three frames per match at sample indices 3, 18 and 35 before comparing predicted centers. The coordinates use a half-scale view of original rows 280–719. Matching uses a 22-pixel radius and one-to-one assignment. These rough annotations are uncertain for cut-off or overlapping robots. They do not independently verify identities or precision. The external training set may include these matches.

**Timing.** [Deadline estimates](results/glendale_detector_deadlines.csv) combine seven-stage times from 67 completed app logs with the average sampled detector-time difference scaled to 825 frames. For selective search, each match's supplemental inference cost is scaled by its fraction of incomplete local frames. These projections assume all other stages cost the same. Video availability, queue delays and altered downstream OCR work can consume additional time. Seven runs reused existing video. The interval between TBA actual starts approximates end-to-end spacing for equal match lengths. Exclude the last qualification and three gaps longer than 15 minutes, leaving 63 ordinary intervals. Nothing here changes production tracking.

| Method | Projected candidate slots | Visual centers matched | Median projected job | Within interval |
|---|---:|---:|---:|---:|
| Current at 0.30 | 80.64% | 91/104 | 169 s logged | 63/63 |
| vA0 | 79.01% | 93/104 | 230 s | 63/63 |
| vH2 | 86.43% | 100/104 | 431 s | 57/63 |
| vA0 + vH2 | 86.78% | 100/104 | 516 s | 45/63 |
| Current with selective vH2 | 90.06% | 99/104 | 344 s | 63/63 |

At 0.10 the local model filled 94.44% of slots but proposed 121 capped boxes on the spot check with only 93 matched to the 104 centers. The selective method proposed 111 with 99 matches. Unmatched proposals are not confirmed false positives. The 90% target for correct direct sightings across all six slots remains unproven.

**Full QM50 replay.** [Measured supplemental run](results/glendale_qm50_detector.log) used 539 of 825 prepared frames, including the post-match tail. It loaded vH2, read candidate frames and ran the detector in 140.12 seconds on the Mac GPU. On the 815 match frames at 5 Hz, the saved local candidates at 0.30 filled 3,993 of 4,890 slots. The extra vH2 detections at the same threshold raised that to 4,444. The old job took 199 seconds with a cached video, so adding this pass gives about 339 seconds against the 473-second actual start interval to QM51. The remaining 134 seconds would have to absorb video delay and any extra downstream work. Only the added detector pass ran anew. Neither the 90.88% count nor the time estimate verifies a live named-track result.

## Extended coverage

Choose **Extended coverage** for a single match or tournament. It applies the 48-tile gallery pass, recovers spare boxes and estimates short gaps. Install the optional [CrabBots checkpoints](https://huggingface.co/CrabbotsAI/CrabbotsScout/tree/340fade9975522ab60ca78cf984bc0b077bf72a3) in the app's runs folder. Weights are AGPL-3.0 and excluded from git.

* `crabbots/appearance-v2/best.pt` enables the CrabBots gallery and the missing-teammate check. Without it, selective search falls back to ResNet18.
* `crabbots/detector-vH2/best.pt` enables every-frame 1280-pixel inference. Its SHA-256 must match `benchmark_crabbots.HASHES`. Without it the recovery stage uses the existing detections. Inference resumes in complete chunks of 32 frames. Use a fresh run when replacing a source video.
* For the CLI, add `--selective 2026cagle_qm61 --appearance-weights runs/crabbots/appearance-v2/best.pt --recover-coverage --vh2-weights runs/crabbots/detector-vH2/best.pt` to the full-match identity_paths.py command. Use the correct match key, original start time and standard 15-inch offset.

The map keeps original frame labels. The interactive timeline separates named points, inferred identities, motion estimates and missing positions. Use Tracker only for original names without prior bridges. The map's before value measures coverage immediately before box recovery, after gallery processing. The archived baseline below precedes both passes.

### Evidence and limits

The recovery pass projects boxes onto the field, removes duplicates and rejects inconsistent size, color, travel or repeated bumper reads. Neighboring samples support weak detections. Track assignment grows from either direction. An isolated assignment by exclusion requires two already identified teammates, a previously established target and local support. A disputed team number can move only when a missing teammate has a previous gallery, a strong similarity advantage and at least 20 conflicting samples on at least three independent tracks. In QM61 this moved 508 positions from 6036 to 4 as **estimated** identities. The app quarantines the disputed gallery and retains the previous labels in original_points.

Terrain estimates can join sightings up to five seconds apart. A longer gap up to ten seconds needs three quiet observations on each side, endpoints within 15 inches, a clear path and no nearby conflict in the input map. [Stationary validation](results/glendale_stationary.csv) found 21,735 of 22,172 eligible hidden samples within one meter at ten seconds. Two archived matches gained 67 samples from this rule. Predictions beyond an open edge stop after 0.4 seconds moving or one second stopped.

[Seven full replays](results/glendale_dense.csv) cover every available archived Glendale frame folder, 815 samples each at 5 Hz. Six slots per frame include occluded and potentially absent robots. Candidate counts require detector boxes, remove duplicates, cap each known color at three and cap each frame at six. This stricter field filter differs from the earlier sparse benchmark. False positives can still fill slots.

| Measurement | Local | With vH2 |
|---|---:|---:|
| Candidate slots out of 34,230 | 24,969 | 29,966 |
| Frames with six candidates out of 5,705 | 881 | 2,683 |
| Rough visible centers matched out of 104 | 88 | 100 |
| Candidates in those 21 frames | 91 | 108 |
| Map samples after gallery and recovery | 29,644 | 31,501 |

[Before clutter screening](results/glendale_unfiltered.csv), the two detectors filled 90.57% of slots and the map reached 92.39%. Review found stable false tracks on a QM61 monitor and QM69 fuel. The filter rejects persistent, overlapping low-confidence local boxes when no strong detection, vH2 robot or repeated number supports that location in a four-second window on either side. This can also remove real stationary robots. The pre-filter local count was 81.21%. Use the 72.94% filtered baseline to isolate the detector comparison under the new rule.

A [second visual spot check](results/glendale_visible_extra.csv) used one auto and one teleop frame per match with rough centers marked before matching. Local found 51 of 64 and the pair found 61 of 64. Together with the first check, 161 of 168 marked centers matched 175 candidates in 35 frames. These are small, nonrandom samples from the same seven videos, with partial occlusions and uncertain marks. The 95.83% visible-center hit rate cannot establish 95% coverage of all robots.

The archived map had 27,513 samples. The final map includes 23,067 named positions including earlier accepted bridges, 5,876 estimated identities and 2,558 motion estimates. The [team breakdown](results/glendale_team_gaps.csv) gives 74.52% auto, 73.65% pause and 94.92% teleop coverage. QM57 alone accounts for 1,140 of 2,729 missing samples, including 728 for team 696. The roster denominator is unchanged. Only QM42 and QM52 reached 95% map coverage. No identity ground truth is available for these replays.

[Event replay](results/glendale_recovery.csv) uses only cached boxes and existing maps for 67 full qualifications. Coverage rose from 266,986 to 282,718 of 327,630 samples (81.49% to 86.29%). Four maps reached 95%. compare_local verified all 311,901 source boxes and labels unchanged. In four simultaneous six-second masks per match, recovery restored 30,233 of 32,229 withheld positions. Of these, 29,536 landed within one meter and 372 missed by over two meters. This tests agreement with prior tracker assignments. Boxes, OCR votes and surrounding labels remain available.

[Masking the same seven matches](results/glendale_mask_dense.csv) isolates vH2 before gallery or identity correction. Local recovery placed 3,036 of 3,265 held-out positions within one meter. With vH2, 3,117 reached that tolerance, 49 missed by over two meters and 42 remained unresolved.

### Timing and alternatives

On the test Mac the measured vH2 pass took 162–270 seconds per match, median 225.7 seconds. Combining each archived job with its measured detector and gallery extraction yields a median subtotal of 444 seconds versus 243 seconds for the archived jobs. Five of six ordinary intervals fit this subtotal. QM69 exceeded its 489-second interval by 10.5 seconds. QM52 preceded an overnight gap. These jobs reused video. Actual start spacing approximates end spacing for equal lengths. Model startup, final processing, network delay and queueing can increase latency. The seven jobs were not timed live.

[Skipping complete frames](results/glendale_skip_complete.csv) used 4,824 instead of 5,705 second-pass frames. It retained 100 of 104 visible centers and 31,425 map samples, losing 76 overall. [Lower-camera registration](results/glendale_lower_views.jsonl) compared against local recovery before the missing-teammate correction. It gained 35 positions. [With the full detector and identity correction](results/glendale_lower_dense.jsonl) the lower cameras added 33 positions in QM42 and lost one in QM61. Neither alternative runs in the app.

[Adding vA0 to the local and vH2 pair](results/glendale_gaps.csv) used the 1,922 frames with a missing map position in the original pre-filter replay. With the final clutter filter, this added 15 candidate slots and one mapped position across seven matches. The 104-center score stayed at 100. Inference took 664.73 seconds in total with other jobs running. Auxiliary predictions are pooled before deduplication in this experiment. The production app omits the third detector.

### Reproduction

Use the original 2026cagle retry2 map and ID archives, calibrated frame folders and local weights. Each output directory below must be new. The detector directory contains vA0.pt and vH2.pt. Replace mps with cuda or cpu as appropriate.

```sh
python evaluate_selective.py "$ROOT" runs/selected --appearance-weights runs/crabbots/appearance-v2/best.pt
python dense_detector.py "$ROOT" "$DETECTORS" runs/dense --device mps
python evaluate_dense.py "$ROOT/runs" runs/dense runs/selected runs/selected/gallery runs/maps
python evaluate_dense.py "$ROOT/runs" runs/dense runs/selected runs/selected/gallery runs/skipped --skip-complete
python evaluate_coverage_recovery.py "$ROOT/runs" runs/event
python evaluate_stationary.py "$ROOT/runs"
python evaluate_visible.py "$ROOT/runs" runs/dense
python evaluate_lower_views.py "$ROOT" runs/lower runs/selected runs/lower.jsonl
python evaluate_coverage_recovery.py "$ROOT/runs" runs/masked --dense runs/dense --matches 38 42 50 52 57 61 69
python evaluate_lower_views.py "$ROOT" runs/lower runs/selected runs/lower_dense.jsonl --dense runs/dense --gallery runs/selected/gallery
python evaluate_dense.py "$ROOT/runs" runs/dense runs/selected runs/selected/gallery runs/unfiltered --unfiltered
python evaluate_gap_detector.py "$ROOT" "$DETECTORS/vA0.pt" runs/dense runs/selected runs/selected/gallery runs/unfiltered runs/gaps --unfiltered
python evaluate_dense.py "$ROOT/runs" runs/gaps/merged runs/selected runs/selected/gallery runs/filtered_gaps
```

## Lower-camera recovery

Extended coverage with vH2 checks both lower panels for colored bumper stripes on a 1920×1080 split field broadcast at 5 Hz with a top crop ending at y=720. The additional positions are estimates. The main detector candidate count and Tracker only view exclude them. The earlier lower-panel whole-robot detector remains experimental.

The app shares decoded frames with the dense detector. For an existing detector cache, it separately reads every other image. The algorithm filters persistent graphics, looks for temporal support and estimates each camera's offset from simultaneous main-camera observations. The local linear projection applies only near the far trench. A time-blocked consistency check requires at least 12 unique-candidate samples, 70% within one meter of the main tracker and median error at most 25 inches. These are heuristics for the 2026 layout.

When a fit is missing or unreliable, the app can align static scene features with up to six earlier successful qualification fits for that event and camera. It requires a majority of at least two mutually compatible offset votes. Only direct fits enter runs/lane_history. The cache stores feature descriptors, image coordinates and offsets. No video frames are copied there. Earlier calibration can still be wrong after a camera move. A transferred fit is an estimate without the same local validation as a direct fit.

The gap must have nearby supporting tracker endpoints, a stable, distinct stripe cluster, and evidence that the stripe leaves. Reject excessive speeds, blocked paths, nearby occupied positions and conflicting claims. Positions supported by the stripe cluster use lane_camera. Short interpolated portions use lane_motion. Both remain marked estimated. The timeline and JSON include per-team gains and per-camera evidence.

[Chronological Glendale results](results/glendale_lanes.csv) and [detector and timing details](results/glendale_lane_replay.csv) cover seven full qualification replays. The main detector remained at 87.54% candidate coverage. Estimated map coverage rose from 31,501 to 32,119 of 34,230 samples, including 308 lower-camera estimates and 310 interpolated samples. Autonomous rose from 74.52% to 84.21% and teleop from 94.92% to 95.33%. The full map is 400 samples short of 95%. The new pass left all prior map coordinates and labels intact.

| Match | Teams with added estimates | Positions gained | New map |
|---|---|---:|---:|
| QM42 | 8033, 6000 | 100 | 97.75% |
| QM50 | 22 | 184 | 96.40% |
| QM57 | 8533 | 128 | 79.30% |
| QM69 | 7323, 8533 | 206 | 98.10% |

The earlier-camera cache accounted for QM69's gains. QM38, QM52 and QM61 had no changes. A separate local-fit check hid simultaneous 5.2-second intervals in three passes. The algorithm recovered 68 withheld named samples in QM42 and QM57, all within one meter of the old tracker. These are correlated samples from two matches. This check neither validates all new positions nor tests the transferred fits. A separate comparison for QM69 against unambiguous candidate counts found 13 of 15 red samples and 3 of 8 blue samples within a meter. A same-color teammate can appear in the blind spot simultaneously, so review team names carefully.

The separate CPU reads and stripe extraction cost a median of about 13 seconds per replay. Adding this work to the earlier job subtotals produces a median of 458 seconds. Five of six ordinary match intervals fit. These are estimates with cached video. The cost of shared decoding in a fresh live run has not been timed.

To reproduce, first run the main-camera benchmark in the Extended coverage section. Use new output paths and keep the default chronological order.

```sh
python evaluate_dense.py "$ROOT/runs" runs/dense runs/selected runs/selected/gallery runs/lanes --lane-frames "$ROOT/matches"
python evaluate_lane_recovery.py runs/maps runs/lanes runs/lane_results.csv --frames "$ROOT/matches"
```

## Continuity repair

The [seven replay audit](results/glendale_continuity.csv) compares the lower-camera maps with the revised 5 Hz vH2 pass. All six roster slots count on every frame. The [detector comparison and timing](results/glendale_refined.csv) uses stored predictions and a fresh chronological calibration history. The local and vH2 pair still supplied 29,966 detector candidates (87.54%). The map grew from 32,119 to 32,572 of 34,230 positions. It includes 22,948 earlier named positions including bridges, 6,379 estimated identities and 3,245 motion estimates. Autonomous reached 88.29% and teleop reached 96.29%. These are development replays with no independent team identity labels.

The pass runs automatically when auxiliary detections are available at 5 Hz on at least 300 frames. It links unused boxes to nearby tracks through reachable field paths. Sparse stationary fragments between two anchors need supporting lower-camera sightings before, during and after the fragment. This recovered 51 positions for 9696 in QM57, including ten detector samples. A separate rule rejoins a stationary track when its name changes at the transition to driving, the source has no repeated number and later reads support the new name. In QM57 it moved 74 samples from 696 to 10166 without increasing coverage. Team 696 still has 802 unresolved samples. The raw view retains the earlier assignment. Either label could be wrong.

Continuity repair replaces weak points near gaps only when a route clears obstacles and other tracks, spans at most five seconds and stays under the speed limit. Jumps exceeding 180 inches per second plus 12 inches of tolerance fell from 212 to 169. On each eligible test window we removed five named points and moved a sixth by 225 inches, marking it as a weak bridge. Of 4,872 affected positions, 4,530 were reconstructed and 4,518 were within one meter. In a separate one-second opening test on 67 archived maps, the starting-line model returned 625 of 655 eligible samples, with 596 within one meter and 14 over two meters away. Both tests measure agreement with the original tracker. Genuine occlusions and identity switches may be harder.

The estimated median job took 451 seconds on the test Mac. Median paired overhead was 240 seconds including the second detector. Five of six ordinary intervals fit, with QM69 exceeding its interval by 20 seconds. QM52 preceded an overnight break. The estimate combines archived jobs using cached video with separately measured passes. Additional startup, queueing and video delays may affect live use.

To reproduce, rerun the lower-camera evaluation with --refine in a new output directory. Then run the audit with the previous maps, revised maps and original archive.

```sh
.venv/bin/python evaluate_continuity.py runs/lanes runs/refined "$ROOT/runs"
```

## Parallax benchmark

The [two-match pilot](results/glendale_parallax_pilot.csv) uses identical 815-frame main-camera intervals. V5 at 960 pixels contributed 29 net candidate slots and zero additional hits on the existing center annotations. The three-model replay of QM57 retained all 4,188 original boxes according to compare_local. Its map stayed at 4,001 of 4,890 positions. Four more samples used an estimated identity in place of motion. The detector took 180.65 seconds on QM57 including first inference, and 187.82 seconds on QM38 with concurrent work. Keep these development runs separate from a full seven-match result.

Use [Team Paradox's published checkpoints](https://huggingface.co/collections/TeamParadox/parallax) separately and check their respective licenses. The scripts use local, hash-checked weights. For identity features, put a compatible [Parallax source tree](https://github.com/Paradox2102/frc-vision-scorer) on PYTHONPATH with its inference dependencies. The model scripts require a vision environment with PyTorch and Ultralytics. ROOT points at the Auto Scout archive. Set NEW to a fresh output folder. DET points to the existing vH2 frame cache. MODELS contains the downloaded files.

```sh
python parallax_detector.py "$ROOT" "$MODELS/det_v5_main_yolo26l.pt" "$NEW/main"
python evaluate_parallax.py "$ROOT/runs" "$DET" "$NEW/main"
python parallax_identity.py "$ROOT" "$MODELS" "$NEW/main" "$NEW/features" --matches 57
```

To compare mapped positions, add --parallax "$NEW/main" to the chronological continuity replay. Bumper detections supply color only, and each can support at most one whole robot. Feature extraction retains unmatched and declined readings for audit. It does not change the default tracker.

For an independent identity evaluation, use score_visible_identity.py with a map directory and a reference CSV. Annotate every roster slot for the seven replays at 5 Hz without seeing model predictions. Fields are qm,frame,team,status,x_in,y_in. Use visible with the floor center in inches, hidden or absent with empty coordinates. The scorer matches within one meter by location alone before testing the name. Missing positions count against correct time. Incorrect names count against visible time. A complete trace and independent review of visibility are required before quoting the 90% and 1% metrics.

## Parallax fusion

The [main comparison](results/glendale_parallax_main.csv) counts unique candidates per frame after screening. The local and vH2 pair reached 29,966 slots. Requiring motion support on both sides of a weak box recovered 208 slots. With V5 as well, 30,333 slots had candidates. The 35-frame center check stayed at 161 of 168. That check did not sample any of the 208 recovered detections.

[Corner fusion](results/glendale_parallax_corners.csv) requires both a robot and an associated bumper. Time-blocked registration accepted 11 of 14 cameras. New observations need nearby corroboration in another frame and must clear existing detections by 40 inches. These views added 627 candidates to reach 30,960 of 34,230 slots. A candidate can still be a false positive or an undetected duplicate. Replay timing includes overlapping local jobs, with 189.23 seconds median for the main pass and 499.53 seconds median for both corners. Live turnaround remains unverified.

The [gap-only merge](results/glendale_parallax_merge.csv) retains original mapped samples and checks agreement at boundaries, obstacles, speed and separation. This prevented loss of 181 samples in QM50. Adding the main pass first recovered 30 positions and then adding corner results recovered two more. Aggregate coverage reached 32,604 positions. The 98% and 93% targets require 942 and 874 more positions respectively. All six teams count throughout QM57, including 696 despite a possible absence and an apparent referee misidentification.

For the offline identity experiment, parallax_relabel.py jointly chooses among six assignments per alliance. Appearance alone cannot start a correction. The full QM57 experiment reduced disagreement with 805 strict bumper reads from 24 to 15 in five folds withholding one-second blocks. These are machine reads, with appearance features still available. The three conflicts after using all reads describe fit only. No percentage here establishes correct or incorrect identity time on visible robots. review_crossings.py checks that every per-frame position is preserved before generating a local replay.

Use new output directories for both chronological runs. In the earlier evaluate_dense.py command include --lane-frames, --refine, --parallax and --temporal. Repeat with --corners pointing to the parallax_corner.py cache. Run merge_replays.py first with the earlier continuity maps and main replay, then with that output and the corner replay. Pass the final maps to parallax_relabel.py with --holdout.

## Guided detection and blind review

The [high-resolution pass](results/glendale_guided.csv) asks for a crop only if every existing detection can be matched to a different mapped position within 36 inches. The remaining positions define up to one query per team per frame. The 384 × 256 crops use native broadcast pixels and a 576-pixel detector input. A qualifying box needs the expected alliance, an unclipped outline, a plausible field location within 22 inches of the query and separation from other candidates. There were 27 additions at 0.30 confidence and [another eight](results/glendale_guided_scales.csv) with overlapping detections of the same color at both resolutions. None were on the original spot-check frames. Map coordinates were unchanged. Guided detections use estimated positions to choose the crop, so they cannot independently validate the map.

The [initial identity check](results/glendale_identity_pilot.csv) covers QM38 and QM57. Withholding one-second blocks of strict reads in five folds gave 44 conflicts before relabeling and 18 afterwards. There were 26 fixes and zero new conflicts. This is a selected sample with legible bumpers. It cannot establish accuracy over visible time.

Add --save-direct to the evaluate_dense.py corner replay to write the direct folder. Use guided_detection.py with the merged maps, per-frame direct candidate lists and an empty output path. Run guided_infer.py with the matches directory, vH2 weights, query folder and output path using the vision environment. Pass the maps, original candidate lists, inference folder and a new output path to score_guided.py. The optional --full argument takes the vH2 full-view cache.

Use identity_benchmark.py with merged maps, S1/S4 features, main V5 cache, matches directory and a new output path. It compares raw boxes and coordinates, writes per-match replay pages and reports both fixed and introduced disagreements. For a blind trace run blind_review.py with the matches directory, maps and an output HTML path. Only the calibration transforms, rosters and local frame paths enter the page. Mark the floor center, use hidden for actual occlusion and leave unresolved frames blank. Browser storage is local. Export CSV for score_visible_identity.py. The replay review pages show predictions and should stay separate from blind annotation.

## Glendale identity replay

Run the [fragment recovery](results/glendale_fragments.csv) on the merged maps and the synchronized direct candidate cache. The pass searches backward from the next known position following a gap of at least three seconds. It requires at least five isolated same-color boxes, at least 40% support and no more than two seconds between anchors. It checks field obstacles, separation and speed. It leaves the unsupported start of a gap blank. In QM61 this added 33 corner detections and five motion estimates to the map for 4964. These boxes were already counted by the detector. Map availability reached 32,642 of 34,230 scheduled positions. Direct candidate availability stayed at 30,995. A separate two-sided image template experiment returned just 11 matches at a correlation threshold of 0.70 across 1,611 remaining crop queries. We excluded them from both totals.

For team assignment, the solver can now follow a single swapped pair for up to three seconds after corroboration when the tracks meet again. It requires three directed number reads spanning at least one second, continuous positions and a shorter crossing than keeping the same labels at the boundary. This change was developed on QM61. Use a new event to test generalization.

The [identity replay](results/glendale_identity.csv) checks two samples in five folds. Each fold withholds every fifth one-second block of Parallax number reads, including its use in building the appearance gallery. The base maps, detector boxes and visual embeddings remain available. The strict sample requires an unambiguous association within 24 inches. The broader sample selects exact roster reads with the expected alliance and confidence at least 0.98 before inspecting map locations. Duplicate reads of the same team in one frame are excluded. The scorer pairs positions one-to-one within one meter without using team names to choose pairs. Unmatched reads are separate from disagreements. Both samples favor legible numbers. Neither measures accuracy over all visible time.

Of 5,845 strictly associated reads, conflicts fell from 62 to 24. The correction resolved 38 and introduced zero on that sample. Of 5,918 broader reads, disagreements fell from 97 to 55 (0.93% after), with 26 unmatched and 5,837 in agreement. QM57 and QM61 accounted for 33 of the 55 remaining disagreements. All 33,559 original boxes were retained. The fully fitted replays changed 656 team assignments in seven intervals and preserved every position from the fragment pass.

Use fresh output folders. The following commands assume the caches from Parallax fusion. The dashboard uses the versioned results by default. To review another run, supply --results with a directory containing the six matching score tables, including the fragment and identity scores copied from their respective output folders.

```sh
python fragment_recovery.py "$MERGED" "$DIRECT" "$NEW/fragments"
python lane_sightings.py "$NEW/fragments" "$DIRECT" "$SCALES" "$CORNERS" "$NEW/lanes"
python hidden_start.py "$NEW/fragments" "$DIRECT" "$SCALES" "$NEW/lanes" "$ROOT/matches" "$NEW/starts"
python check_hidden_start.py "$NEW/fragments" "$ROOT/matches" "$NEW/controls.csv"
python identity_benchmark.py "$NEW/starts" "$NEW/features" "$NEW/main" "$ROOT/matches" "$NEW/review" --lanes "$NEW/lanes"
python blind_review.py "$ROOT/matches" "$NEW/fragments" "$NEW/review/Trace.html"
python glendale_dashboard.py "$NEW/review"
```

## Far lane sightings

The [far lane check](results/glendale_lane_sightings.csv) uses SCALES from score_guided.py with both resolutions and CORNERS from parallax_corner.py. Keep its scores.csv as glendale_lane_sightings.csv with the other dashboard results. Replay pages with lane data show the additional boxes in yellow. The field location comes from the lane estimate. A candidate requires a current corner robot box, its own paired bumper of the expected alliance, proximity to a measured stripe or its one-frame midpoint and overlap with another frame. Reject duplicates by both pixel overlap and a 40-inch field exclusion. No change is made to map positions or labels.

QM50 added nine, QM57 added 17 and QM69 added 137 for a total of 31,158 of 34,230 possible detections. Circular shifts of the corner cache by minus and plus 200 frames returned two and zero respectively. These controls test timing dependence and cannot measure precision. The main-view center check stayed at 161 of 168. Three new corner boxes occurred on those frames, outside the annotated camera. This experiment uses the existing offline caches and does not establish live turnaround.

## Hidden start estimates

The optional [opening pass](results/glendale_hidden_start.csv) assumes that one missing robot stayed near the starting line behind the hub until emerging in the far trench. It requires a delayed continuous exit with at least two confident named samples. A prior main-view detection in the lane, another mapped robot in the proposed path, appreciable foreground changes on either side of the hub or no visible movement at the exit veto the estimate. Movement entirely inside the occlusion remains possible. The thresholds were developed on Glendale footage with the 2026 layout at 5 Hz.

Only QM38 team 9772 qualified. The first 25.6 seconds are explicitly tagged hidden_start and low confidence. The maximum fraction of changed pixels in the sampled strips was 7.2% before emergence and 38.5% in the exit strip afterward. These 128 estimated positions raised the map total from 32,642 to 32,770 of 34,230. They provide no additional direct detections. QM57 team 696 has no supported exit and receives no new positions. Use the original fragment maps to omit the assumption. The dashboard expects the starts score table under glendale_hidden_start.csv.

The [masked opening check](results/glendale_hidden_controls.csv) removes earlier positions from other tracks, omits detector vetoes and tests the first eligible exit for each team. Only two other tracks fit. The motion and collision checks rejected QM61 team 4964. In QM57 team 8533, 64 of 67 withheld detector or camera positions were within one meter, with a median distance of 28.76 inches. These machine references are correlated within one track. They cannot establish actual opening accuracy or visible identity accuracy.

## Appearance during OCR gaps

The optional visual mode lets repeated appearance matches support a crossing when no new number is legible. It compares each crop to confirmed same-match references from more than five seconds away. A crop needs similarity of at least 0.78 and a lead of 0.22 over the next team, or similarity of 0.68 with a lead of 0.30. Four compatible observations in a nine-frame window are required. Contradictory number reads can veto support. The solver rejects an entire edit when consecutive appearance matches support keeping a robot's original name. Visual votes never enter the reference counts.

The [appearance check](results/glendale_appearance_probe.csv) uses five folds that hide every fifth five-second block of Parallax bumper results before building the gallery. Of 5,918 readable samples, 4,502 matched the hidden read, zero contradicted it and 1,416 received no visual prediction. This experiment uses the robot crops and same-match roster. Legible numbers can still appear in the crops. The tracking comparison also retains the base maps and their existing identity information. It measures the effect of withholding this particular reader's output, without simulating a camera outage.

The [one-second visual replay](results/glendale_visual_1s.csv) reduced disagreements from 55 to 43. Both versions left 26 readings unmatched. The fully fitted output relabeled 739 positions in nine intervals without changing coordinates.

In the [five-second baseline](results/glendale_identity_5s.csv), 90 reads disagreed with the map. [Repeated appearance support](results/glendale_visual_5s.csv) reduced this to 50. A trial without the consecutive-frame veto introduced a new strict conflict at QM69 frame 386. The final rule introduced none on the strictly associated subset. The thresholds were tuned on these matches, so these are development results. Use an independent event and blind traces to estimate accuracy across visible time.

Run the following after the hidden start pass, using a fresh output folder for each benchmark. Copy each scores.csv to its corresponding filename in the results directory. The five-second baseline omits --visual. The one-second baseline is the original identity replay. The visual dashboard expects all four score tables and the appearance check alongside the existing detection and map results.

```sh
python appearance_probe.py "$NEW/starts" "$NEW/features" "$NEW/main" "$NEW/probe.csv"
python identity_benchmark.py "$NEW/starts" "$NEW/features" "$NEW/main" "$ROOT/matches" "$NEW/long" --seconds 5
python identity_benchmark.py "$NEW/starts" "$NEW/features" "$NEW/main" "$ROOT/matches" "$NEW/long_visual" --visual --seconds 5 --lanes "$NEW/lanes"
python identity_benchmark.py "$NEW/starts" "$NEW/features" "$NEW/main" "$ROOT/matches" "$NEW/short_visual" --visual --seconds 1 --lanes "$NEW/lanes"
python blind_review.py "$ROOT/matches" "$NEW/starts" "$NEW/short_visual/Trace.html"
python glendale_dashboard.py "$NEW/short_visual" --visual
```

## Corner track recovery

Run the local S1 reader on paired corner boxes when there are open slots. The [map extension](results/glendale_corner_track.csv) accepts a single same-color track between closely aligned endpoints, with at least two exact high-confidence reads of its team and camera observations for at least 40% of the missing frames. The field search limits adjustments to nine inches at observations and 21 inches elsewhere. It checks obstacles, speed and proximity to other mapped robots. Raw camera locations remain attached to the output.

Only QM57 changed. Team 10166 gained 19 corner observations and 24 motion estimates over frames 629–671. Three consecutive bumper reads supported the association. Shifting the number timestamps by 200 frames in either direction prevented recovery. All 45 readable main-view checks in that window still agreed with the map, but they did not independently establish the missing team's identity. The seven matches now have 32,813 of 34,230 scheduled positions. This result includes the low-confidence hidden start. Direct counts remain frozen to avoid double counting.

The [partial box experiment](results/glendale_corner_partial.csv) returned ten candidate additions from 2,479 queries. Circular time shifts returned 16 and 15. Exclude this method from coverage. Its score table is retained to document the failed control.

BASE is the synchronized pre-fusion map directory used to register the corner cameras. The first command needs the vision environment and the Parallax source tree on PYTHONPATH. Use fresh output directories. Save the track scores as glendale_corner_track.csv in the visual dashboard results directory. Run the review command for each match whose map changed.

```sh
python corner_digits.py "$ROOT/matches" "$MODELS/s1_digits.pt" "$DIRECT" "$SCALES" "$NEW/lanes" "$CORNERS" "$NEW/reads"
python corner_track.py "$NEW/short_visual" "$BASE" "$CORNERS" "$NEW/reads" "$NEW/tracks"
python corner_partial.py "$NEW/tracks" "$DIRECT" "$SCALES" "$NEW/lanes" "$CORNERS" "$NEW/reads" "$NEW/partial"
python review_crossings.py "$NEW/starts/57.json" "$NEW/short_visual/57.json" "$ROOT/matches/2026cagle_qm57/frames" "$NEW/short_visual/QM57.html" --lanes "$NEW/lanes/57.json" --extra "$NEW/tracks/57.json"
python glendale_dashboard.py "$NEW/short_visual" --visual
```

## Short gaps and corner identities

The [velocity pass](results/glendale_velocity.csv) adjusts 611 existing estimates. A cubic curve uses the robot's speed entering and leaving a gap of up to nine frames at 5 Hz. Blend 60% of its displacement from the straight line, reject terrain crossings and speeds over 36 inches per sample, and skip the gap if any adjustment exceeds 20 inches or either path comes within a meter of another mapped robot. Keep the old location in linear_inches. The detector boxes, names and coverage totals stay fixed.

The [masked position test](results/glendale_velocity_mask.csv) hid one second at a time between observations. Of 9,050 masked samples, 7,838 changed. Mean distance to the withheld observations fell from 5.89 to 4.46 inches on that subset. These are detector positions on relatively clear paths. Actual occlusions can be harder. The [main-camera replay](results/glendale_velocity_holdout.csv) kept 43 disagreements for one-second gaps and 50 for five-second gaps with 26 unmatched in each. The checks run before adding corner tracks. A rejected [separation rule](results/glendale_separation.csv) reduced overlaps below 16 inches from 278 to 59 but [increased errors](results/glendale_contact_mask.csv) from 11.10 to 14.00 inches on its 52 changed samples. It also [introduced disagreements](results/glendale_separation_holdout.csv).

The [camera audit](results/glendale_corner_audit.csv) used 5,920 paired crops from registered views, including times when all six robots were mapped. Keep a unique exact roster number per team and frame at confidence 0.98 or above. Assign positions by distance within one meter before checking the names. Both maps had 57 disagreements and 94 unmatched out of 2,298 reads. Excluding team-times with the same number readable from the main camera left 47 disagreements and 83 unmatched out of 1,498. QM50 alone accounts for 58 unmatched. Projection error can look like an identity error. The cameras share registration and tracking inputs. Neither set measures all visible time.

Use fresh outputs with the directories from the preceding experiments. Only the first command needs the local vision environment and Parallax reader. The two separation commands and the mask without --velocity reproduce the rejected control.

```sh
python corner_digits.py "$ROOT/matches" "$MODELS/s1_digits.pt" "$DIRECT" "$SCALES" "$NEW/lanes" "$CORNERS" "$NEW/registered" --registered "$BASE"
python velocity_bridge.py "$NEW/tracks" "$NEW/velocity"
python contact_mask.py "$NEW/tracks" "$NEW/mask.csv" --velocity
python separation_audit.py "$NEW/starts" "$NEW/features" "$NEW/main" "$NEW/holdout.csv" --velocity
python separate_tracks.py "$NEW/tracks" "$NEW/separated"
python contact_mask.py "$NEW/tracks" "$NEW/control.csv"
python separation_audit.py "$NEW/starts" "$NEW/features" "$NEW/main" "$NEW/control_holdout.csv"
python velocity_bridge.py "$NEW/short_visual" "$NEW/blind_velocity"
python corner_audit.py "$BASE" "$NEW/short_visual" "$NEW/blind_velocity" "$CORNERS" "$NEW/registered" "$NEW/features" "$NEW/main" "$NEW/camera.csv"
python corner_relabel.py "$BASE" "$NEW/starts" "$CORNERS" "$NEW/registered" "$NEW/features" "$NEW/main" "$NEW/linked"
```

The [second identity pass](results/glendale_corner_link.csv) favors mutually unique paths within 36 inches between adjacent frames. It accepts changes lasting up to 15 seconds with at least four frames of supporting numbers, no conflicting associated number on a changed slot and fewer implausible jumps. Corner votes fill only missing main votes where the nearest mapped robot is within 24 inches, matches the alliance, and leads the next closest by at least 12 inches. Names assigned by elimination are estimates.

Hide numbers from both cameras in the same time blocks, rebuilding the main appearance gallery for each fold. With one-second gaps, corner disagreements fell from 57 to 39 out of 2,298. All 18 improvements came from QM61. Main disagreements rose from 43 to 45 out of 5,918 due to QM38. With five-second gaps, corner disagreements fell from 57 to 54 and main disagreements stayed at 50. Unmatched counts held at 94 corner and 26 main. These samples overlap. Do not pool them. The fitted pass changed 114 names in the first 12 seconds of QM61 only. It preserved all 33,559 source boxes. Keep this experiment separate pending independent validation.

Copy linked/scores.csv to the dashboard results as glendale_corner_link.csv alongside glendale_velocity_mask.csv and glendale_corner_audit.csv. Generate the supplemental replay before rebuilding the visual dashboard.

```sh
python review_crossings.py "$NEW/short_visual/61.json" "$NEW/linked/61.json" "$ROOT/matches/2026cagle_qm61/frames" "$NEW/short_visual/QM61-corner.html"
python glendale_dashboard.py "$NEW/short_visual" --visual
```

## Track-guided box recovery

The [recovery pass](results/glendale_track_candidates.csv) looks for actual robot boxes in frames with fewer detections than mapped positions. It uses a one-to-one assignment and requires a nearby same-color observation scoring above 0.4 on both sides within one second. An unused detector box must match the alliance, clear other mapped robots by 23 inches and land within 16 inches of the unmatched path. Screen for duplicates by field distance and image overlap. The hidden start cannot guide a recovery. Keep the guiding team separate from the detector observation.

The replay added 16 vH2, three Parallax main and 12 paired corner candidates. Totals reached 31,189 of 34,230 scheduled robot samples. Coverage of estimated positions stayed at 32,813. The small labeled main-camera check increased from 161 to 162 of 168 centers with a new hit in QM38 frame 35. Circularly shifting the unused candidate pool by −200, +200, −81 and +81 frames yielded 1, 1, 3 and 0 additions respectively. These controls test timing dependence, leaving overall precision unknown.

The [guarded identity test](results/glendale_corner_guard.csv) additionally requires two different frames in which corner digits fill missing main votes and support the proposed change. This removed the two additional QM38 disagreements. The one-second main check now stays at 43 of 5,918 and the corner check improves from 57 to 39 of 2,298. Five-second counts stay at 50 for main and improve from 57 to 54 for corners. All reductions came from QM61. These are development results on overlapping camera samples. Correct and incorrect identity time still require independent visibility traces.

Use the preceding commands for the velocity maps and the guarded corner replay. VH points at the dense vH2 detector cache. Copy the two new scores tables from boxes and linked to the dashboard results directory as glendale_track_candidates.csv and glendale_corner_guard.csv. Use --candidates with the corresponding match file for each replay.

```sh
python track_candidates.py "$NEW/velocity" "$BASE" "$DIRECT" "$SCALES" "$NEW/lanes" "$VH" "$NEW/main" "$CORNERS" "$NEW/boxes"
python review_crossings.py "$NEW/starts/38.json" "$NEW/short_visual/38.json" "$ROOT/matches/2026cagle_qm38/frames" "$NEW/short_visual/QM38.html" --lanes "$NEW/lanes/38.json" --candidates "$NEW/boxes/38.json"
python glendale_dashboard.py "$NEW/short_visual" --visual
```

### Time per Glendale match

The [timing table](results/glendale_parallax_timing.csv) uses seconds. Each serial subtotal sums the archived app, vH2, gallery extraction, Parallax main and corner detectors, guided crops, both corner number passes, main number and appearance extraction, and cached box recovery for the same match. QM61 includes the first 80 frames before the identity job resumed. Median subtotal was 26 minutes 4 seconds, ranging from 21 minutes 35 seconds to 40 minutes 13 seconds. The archived app median was 4 minutes 3 seconds. The median interval excluding the overnight break after QM52 was 8 minutes 35 seconds.

The subtotal reconstructs separate experimental stages. Some ran concurrently with other work, some repeated crops, and some reused earlier outputs. It excludes evaluation folds, unlogged setup, map postprocessing and review rendering. It does not measure wall time for an integrated release. Box recovery was timed separately by loading cached inputs and running proposals and recover once without the negative controls. The median was 0.713 seconds including input reads and 0.454 seconds after loading. All seven additions files reproduced exactly. The largest median components were lower-camera detection at 499.53 seconds and main-camera number and appearance extraction at 327.69 seconds.

## Narrow corner boxes

The [seven-match test](results/glendale_narrow_camera.csv) examines gaps between two positions near the alliance's far trench. Only calibrated corner cameras qualify. The paired robot and bumper must each score at least 0.45. The minimum widths are 24 and 18 pixels, respectively. Reject multiple plausible candidates, competing mapped robots within 30 inches and breaks in box overlap or motion. At least 65% of the missing frames need measurements. One exact team number and a second roster assignment within one character on another frame must both reach 0.98 confidence within one second. Any opposing exact read vetoes the repair.

Use the existing terrain route solver with an optional handoff at the ends. An observation within two samples of an endpoint can act as a soft constraint when its projected location is too far from that endpoint. Require the adjusted path to stay within one meter of every measurement, with no step over 36 inches. The raw projection remains available in measurement_inches. These estimates inherit camera calibration error and may include partial robot views.

Only QM42 changed. Team 8033 gained frames 31–64, including 31 frames with corner observations and three motion estimates. The 15 additional direct candidates passed adjacent box overlap, field separation, image overlap and alliance capacity checks. Existing observations are unchanged. The exact number read on frame 62 contributed to this decision. During the repaired interval 18 main number checks continued to agree and the number of unmatched corner reads fell from one to zero out of 50. Those corner reads helped fit the track.

Four circular shifts of the projected corner observations and numbers returned no repairs. Separate tests hid nonoverlapping interiors of 10 or 34 frames from the path solver while retaining endpoint positions, the original calibration, other robots and all camera observations. The comparison uses high-confidence original positions inside recovered paths. In the two-second test, 221 of 227 checks across 28 segments were within a meter, with a mean distance of 12.48 inches. In the 6.8-second test, 102 of 105 checks across six segments were within a meter, with a mean distance of 12.40 inches. All misses came from team 8533 in QM57 at frames 629–634. The tests overlap and only score eligible recovered sections. They cannot establish independent identity accuracy.

Totals reached 32,847 estimated map positions and 31,204 direct candidates out of 34,230 scheduled robot samples. Repeating the recovery without the mask tests or controls reproduced the saved maps and additions. Median elapsed time including cached input reads was 0.422 seconds. QM42 took 0.754 seconds. This measurement excludes detector and number inference.

Use velocity maps, registered digits and the preceding candidate outputs. Copy narrow/scores.csv to results/glendale_narrow_camera.csv for the visual dashboard. The supplemental replay shows the original observations in cyan, newly counted boxes in pink and positions as field percentages.

```sh
python narrow_camera.py "$NEW/velocity" "$BASE" "$CORNERS" "$NEW/registered" "$DIRECT" "$SCALES" "$NEW/lanes" "$NEW/boxes" "$NEW/narrow"
python review_crossings.py "$NEW/velocity/42.json" "$NEW/velocity/42.json" "$ROOT/matches/2026cagle_qm42/frames" "$NEW/short_visual/QM42-narrow.html" --extra "$NEW/narrow/42.json" --candidates "$NEW/narrow/boxes_42.json"
python glendale_dashboard.py "$NEW/short_visual" --visual
```

## Verify weak detections against the field background

The [window test](results/glendale_windows.csv) uses a linear classifier trained locally on six matches, rotating the seventh out of training. Sample a main-camera frame every second for training. Use high-scoring detector boxes with a known alliance as positive examples. Use opposite colors, nearby and random locations, and time-shifted locations away from known detections as negative examples. These training labels inherit detector errors.

For each match, align eleven sampled frames to a common field view and take the median at each pixel. Compare a projected 36-inch window with this background using color, intensity, edges and foreground changes on a five-by-five grid. Search nine nearby windows for each eligible missing robot. The guide comes from a distinct unmatched position on the map. Skip the low-confidence hidden start.

The model needs a score of at least 0.8, an unoccupied location and a real vH2 or Parallax robot box in the same frame. Require at least 0.30 intersection over union with the window, centers within 20 inches, no opposing detector color, and separation from accepted detections. Export the raw robot box and preserve an unknown detector color separately from the estimated alliance. The guide team is not an identity observation. Window scores are uncalibrated.

The negative controls shift the requested time and detector pool together by 200 samples. Omit controls whose target is within 42 inches of an existing detection in the shifted frame. The resulting controls have smaller denominators and test background confusion only. Thresholds were selected during development on these seven matches. A clean control result cannot establish overall precision or team identity.

Out of 1,366 queries, 203 passed the window screen and 39 had distinct raw detector support. Of those, 22 had no color attribution from the original detector. Shifting earlier by 40 seconds gave 31 window hits over 1,082 eligible queries. Shifting later gave 39 over 1,129. Neither control had a surviving raw box. On the held-out noisy training labels, 4,727 of 5,596 positive crops and 137 of 17,294 negative crops passed the window score threshold.

Keep the 39 separate from the main benchmark. The two additions on annotated frames, QM38 frame 60 and QM52 frame 389, did not match a marked center. The existing check stayed at 162 of 168. Main coverage remains 31,204 of 34,230 with 31,243 experimental candidates. All original 33,559 boxes and all mapped positions are unchanged.

Median extraction time was 14.21 seconds per match including training examples and controls. This excludes fitting and scoring and is not an integrated app runtime. Use the directories above, then copy windows/scores.csv to results/glendale_windows.csv. Run the review command for each match. The window score appears beside the detector score when stepping through recovered boxes.

```sh
python window_detector.py "$ROOT/matches" "$NEW/narrow" "$DIRECT" "$SCALES" "$NEW/lanes" "$NEW/boxes" "$VH" "$NEW/main" "$NEW/windows"
python review_crossings.py "$NEW/starts/38.json" "$NEW/short_visual/38.json" "$ROOT/matches/2026cagle_qm38/frames" "$NEW/short_visual/QM38.html" --lanes "$NEW/lanes/38.json" --extra "$NEW/tracks/38.json" --candidates "$NEW/boxes/38.json" --windows "$NEW/windows/38.json"
python glendale_dashboard.py "$NEW/short_visual" --visual
```

## Cross-match appearance check

The [appearance audit](results/glendale_event_gallery.csv) keeps one exact S1 roster match per second per team per source match, requiring the correct alliance and a confidence of at least 0.98. For every query crop remove the entire current match from the S4 appearance gallery. Compare the mean of the two highest cosine similarities for each team across all other rosters. The winner needs a similarity of at least 0.68 and a lead of at least 0.15 before checking the current roster. This retrospective test uses later matches as well as earlier ones.

Of 27,803 main robot crops, 2,250 passing the field and appearance checks also had an exact high-confidence current number. None disagreed. The appearance test abstains on many crops. Five winning names were outside the current roster. Exclude duplicate predictions for the same team and frame from position checks. Of 3,968 additional appearance checks without an exact local number, 24 disagreed with the initial map and 30 lacked a one-to-one match within one meter. These are selected machine comparisons. The appearance and number models see the same pixels. Neither establishes correctness over visible time.

The experimental crossing rule requires a source track moving between two labels, three distinct matching frames, no contradictory appearance vote in the swapped segment and a match to the original team after the track ends. Only accept boundary changes with fewer steps over 36 inches, less total distance and a physically reachable path for the recognized robot. Preserve coordinates and mark the second team as inferred by elimination. In QM69 frames 379–385 this gives 8533 the continuous track. Team 9772 has an implausible jump of about 81 inches at the end. Keep the proposal separate. Only changed maps are written. All 33,559 source boxes were preserved.

The [withheld-number test](results/glendale_event_gallery_holdout.csv) reruns the main visual labeling stage for the changed match, separately withholding one- and five-second blocks in five folds. Other-match gallery predictions use no current number. The proposed swap appeared in four folds of each test. Disagreements fell from six to five out of 854 checks, with four unmatched in both tests. The fit used this event during development. No improvement is claimed on other events.

For the QM57 audit, 696 had no strong appearance match in 3,252 detector crops or 400 projected starting-area windows. The extra scan sampled 80 locations on the blue end every 40 seconds through 160 seconds. The same scan found six matches in QM38 and one in QM50. On exact local reads of 696 in those controls, a lead above 0.15 alone recognized 405 of 485. The stricter rule including absolute similarity recognized 392. An obstructed or unfamiliar robot could still evade detection. These observations do not prove absence. Keep all scheduled samples, including the 802 unresolved for 696 in QM57.

Run the optional grid extraction in the existing Parallax vision environment. The second command can omit both --grid and --focus. Copy scores.csv and holdout.csv from the new event_gallery directory to the dashboard results directory as glendale_event_gallery.csv and glendale_event_gallery_holdout.csv.

```sh
python gallery_grid.py "$ROOT/matches" "$MODELS" "$NEW/narrow" "$NEW/grid" --matches-to-test 57 38 50
python event_gallery.py "$NEW/narrow" "$NEW/features" "$NEW/main" "$NEW/event_gallery" --starts "$NEW/starts" --focus 696 --grid "$NEW/grid"
python review_crossings.py "$NEW/narrow/69.json" "$NEW/event_gallery/69.json" "$ROOT/matches/2026cagle_qm69/frames" "$NEW/short_visual/QM69-gallery.html"
python glendale_dashboard.py "$NEW/short_visual" --visual
```

## Stationary return

The [map audit](results/glendale_stationary_return.csv) changes QM50 only. A stable stop before a long gap, foreground structure after field subtraction and a nearby return support the reconstruction. Contradictory number reads veto the path. The replay retains the original observations. Of 116 reconstructed samples, 37 have existing box support, 50 have template support and 29 rely on motion. The map adds 91 positions and replaces 25 disputed ones. The [separate detector check](results/glendale_stop_boxes.csv) accepts 14 additional boxes with matching foreground and adjacent support. Four time shifts produced zero additions. No new box fell on an independently marked frame.

The seven-second mask test accepted 36 of 68 eligible windows. Of 1,009 comparable positions, 1,006 were within one meter of the original path. Only 13 comparable positions lacked detector support. All 13 were within one meter. These are reconstruction checks on selected windows, with observations available. Independent validation is still needed.

Continue from the narrow camera outputs in fresh directories. Use the same main, features and vH2 inputs as the earlier replay. Unchanged matches retain their narrow maps. The dashboard expects the seven replay pages and Trace.html produced earlier. Its shipped tables already include these two audits. For a new experiment use a separate results directory with matching upstream tables and the new scores.csv files under their corresponding audit names.

```sh
python stationary_return.py "$ROOT/matches" "$NEW/narrow" "$DIRECT" "$SCALES" "$NEW/lanes" "$NEW/boxes" "$NEW/features" "$NEW/main" "$NEW/stops"
python stop_candidates.py "$NEW/narrow" "$DIRECT" "$SCALES" "$NEW/lanes" "$NEW/boxes" "$NEW/stops" "$VH" "$NEW/main" "$NEW/stop_boxes"
python review_stop.py "$NEW/narrow/50.json" "$NEW/stops/50.json" "$ROOT/matches/2026cagle_qm50/frames" "$NEW/short_visual/QM50-stop.html" --boxes "$NEW/stop_boxes/50.json"
python glendale_dashboard.py "$NEW/short_visual" --visual
```
