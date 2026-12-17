# Windows port plan

Branch: `claude/windows-port` (from `main`). Status: step 1 done (2026-12-15); steps 2-4 to do.

Goal: the Auto Scout app runs on Windows 10/11 and gives results as good as on a Mac.

## What is Mac-only today

| Part | Where | Problem on Windows |
|---|---|---|
| Overlay reader (clock, scores, team numbers on the broadcast graphic) | `read_overlay_tokens.swift`, used by `scout_match.py` | Apple Vision. `swift_tools.py` exits on non-Mac, so scouting stops at the first step. |
| Bumper reader (team numbers on robots) | `read_team_numbers.swift`, used by `consistent_ids.py`, `team_paths.py`, `multicamera_tracks.py`, `train_temporal_appearance.py` | Apple Vision. |
| Mac app and installer | `app/macos_launcher.swift`, `app/build_macos.sh`, `release/build_mac_release.py`, `release/mac/` | Mac-only by design. Windows needs its own. |

Already fine: "show in folder" (`app/backend.py` uses `explorer /select,`), the Dock icon code skips non-Mac, `app/launch_windows.bat` exists (never run on Windows).

## Step 1: Compare text readers on the Mac (free, no API) — done

Result (`results/ocr_compare_v1.json`, DETAILS.md "Windows port: text readers"): RapidOCR read the right
team on 81 of 118 checked bumper crops against Apple Vision's 16, read the overlay as well or better on
three matches, and gave the same finished team names on Einstein (595 correct, 0 wrong on the mentor key;
0 boxes named differently over the whole match). It is about 10x slower (NorCal QM3 bumpers: 24 min vs 2).
Decision: RapidOCR on Windows and Linux, Apple Vision stays the Mac default. `ocr_reader.py` is in place for comparisons;
the pipeline itself now uses `local_ocr.py` from PR #18.

What was planned:

Candidate: **RapidOCR** (PaddleOCR models on ONNX Runtime). Runs on Mac and Windows, so it can be scored here against Apple Vision before anyone needs a Windows PC.

Windows' built-in OCR (`Windows.Media.Ocr`) is not a candidate: it is built for clean document text and is weak on small, blurred, angled text. It also cannot be tested on this Mac.

1. Write `ocr_reader.py` with one Python interface and two backends, `apple` (the existing Swift tools) and `rapid`, returning the same JSON the Swift tools print today.
2. **Bumpers:** run both readers on the 179 reviewed crops in `annotations/norcal_identity_v2/reviewed_v2.jsonl` (label = checked team number). Score: correct reads, wrong reads (a different team number), no read. Wrong reads matter most, since they put robots under the wrong team.
3. **Overlay:** run both readers on the overlay crops of matches already scouted (NorCal QM3, Glendale QM37, Einstein F1). Score clock, both scores and the six team numbers against the known rosters and final scores, frame by frame.
4. **Whole pipeline:** re-run `consistent_ids.py` on one match with each reader and score with the existing identity metric, so we see the effect on paths and not only on single reads.
5. Record speed (crops per second) and download size.
6. Write the results to `results/ocr_compare_v1.json`, add a row to DETAILS.md, and decide:
   - RapidOCR as good or better: use it on every platform (one reader, same results everywhere).
   - Apple Vision clearly better: keep it on Mac, RapidOCR on Windows only.
   - RapidOCR clearly worse on bumpers: look at fixes (upscaling crops, digit-only filtering, more votes per track) before going further.

## Step 2: Make the code run on Windows

- Route the remaining Swift calls through `ocr_reader.py` (`team_paths.py`, `multicamera_tracks.py`, `train_temporal_appearance.py`, `release/run.py`). `consistent_ids.py` and `scout_match.py` now use `local_ocr.py` (PR #18), which already does this; `ocr_reader.py` is kept for `compare_ocr.py`.
- Bumper reading speed on Windows CPUs (24 min per match on this Mac): try ONNX Runtime on a Python it supports, batching, or fewer crops per track.
- `rapidocr` installs `opencv-python-headless` next to `opencv-python`; check nothing needs OpenCV windows.
- Check paths, subprocess calls and `.venv/Scripts` vs `.venv/bin` across `app/`, `release/run.py` and the scouting scripts.
- ffmpeg: find it on PATH, or bundle a Windows build in the release.
- yt-dlp and pywebview (Edge WebView2) on Windows.
- Add Windows to the tests that can run anywhere (`test_app_backend.py`, `test_scout_match.py`).

## Step 3: Test on a real Windows PC

Needs a team member with Windows 10/11. Checklist: install, open the app, scout one match from a YouTube link and one from a video file, compare its report and paths with the Mac run of the same match.

## Step 4: Windows release

- `release/build_windows_release.py` making `Auto-Scout-<version>-windows.zip` with a one-click start (`.bat`, or a small `.exe` launcher later).
- Bundle Python (embeddable) or install it on first run; bundle ffmpeg and the OCR models.
- Update README.md and DETAILS.md (setup, commands, results).

## Open questions

- Who can test on Windows, and on what hardware (GPU or not)?
- Installer style: zip + `Start Auto Scout.bat`, or a real installer (`.exe`/`.msi`)?
