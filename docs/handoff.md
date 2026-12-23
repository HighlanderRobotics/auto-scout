# Auto Scout handoff

Start on `codex/auto-scout-handoff`. The integration commit `74bb8f9` combines main at `7d6b533`, the [QM9 timing work](qm9-cuda.md) at `b6ded83` and [Parallax replay](../DETAILS.md#parallax-benchmark) at `52ca41e`. The next commit adds the QM50 stop experiments and this guide. The published app defaults are unchanged. PRs #43 and #46 overlap this branch. Check ancestry before merging any of them.

## Choose the right run

- **Time a PC.** Follow [QM9 CUDA setup](qm9-cuda.md). Use a fresh output directory each time. Keep the JSON and log, including the active OCR providers. The M2 first run took 142.363 s and the repeat 89.064 s. A contributor reported about 44.77 s on a PC, roughly twice the repeat throughput if settings matched. Hardware, providers and the PC output have not been independently checked.
- **Scout an event.** The desktop entry is [app/backend.py](../app/backend.py). Start with Fast and compact output. Verify calibration, roster, scoreboard and raw observations before using a report. Compare the time from match end to report availability against the actual next match end. Include download delays, OCR, queue backlog, failed attempts and retries. The prepared QM9 benchmark excludes these upstream costs.
- **Investigate tracking.** Follow the replay sections in [DETAILS](../DETAILS.md#extended-coverage) in order. The app's optional extended mode, the seven-match research replay and Fast each run different work. The [serial timing estimate](../results/glendale_parallax_timing.csv) combines multiple runs and has a median of 26m04s on Mac. Do not apply the QM9 speedup to this whole workload.
- **Review identities.** Use [blind tracing](../DETAILS.md#guided-detection-and-blind-review) before viewing predicted labels. Review crossing, start, long-stop and reappearance cases. Preserve original detections and paths. Keep uncertain identities unknown and record the method for every estimate.

## Tracking evidence and goals

The research sample contains Glendale qualifications 38, 42, 50, 52, 57, 61 and 69. Each has six scheduled robots over 163 seconds at 5 Hz. The denominator is 34,230 robot samples. QM9 is the speed check and is outside this sample.

| Measure | Goal | Current evidence |
|---|---:|---|
| Map including estimates | ≥98% | 32,938 samples (96.23%), 608 short |
| Direct detection | ≥93% | 31,218 box candidates (91.20%), 616 short even if every candidate is valid |
| Correctly named visible robot time | ≥90% | Needs independent visible-time labels |
| Wrong identity time | <1% | Needs independent visible-time labels |

Direct candidates can include clutter or duplicates. A position inferred from motion or template matching contributes only to the map. Keep 39 [experimental detections](../results/glendale_windows.csv) separate. The [one-second](../results/glendale_visual_1s.csv) and [five-second](../results/glendale_visual_5s.csv) withholding checks found 43 and 50 conflicts among 5,918 readable observations respectively. These tests favor readable bumpers and precede the stop pass. Neither establishes a whole-match error rate.

### What to review next

1. **QM57, 696.** 802 of 815 samples unresolved for one robot cap aggregate coverage at 97.66% even if every other slot is filled. Check an independent angle or field record. A negative appearance scan cannot establish absence. Keep the scheduled denominator and publish any visible-only metric separately.
2. **QM50, 8533.** Review 3.8–26.8 seconds with the [stop replay](../DETAILS.md#stationary-return). Confirm the path through the obstruction, the competing track and the 14 new candidate boxes. A physically implausible jump alone cannot identify a robot.
3. **QM61 and QM69.** Keep the optional corner and appearance corrections separate until independent labels resolve both robots. Use the QM42 narrow-view recovery as a regression case.
4. **Measure precision before increasing coverage.** Freeze a held-out match set. Label visible robot centers and team numbers with unknown and occluded states. Use one-to-one assignments and separately count correct, wrong and unnamed visible samples. Track false positives, duplicate boxes, switches, long holes and per-match latency. Sample ordinary frames as well as hard cases.
5. **Meet the event deadline.** Profile actual CUDA stages first. Reuse extracted frames and features, run targeted recovery only on unresolved intervals, and publish the first report before optional video exports. Test late video availability and full scoreboard failures. Preserve restart support and clean intermediates only after validating final outputs.

## Reproduction and boundaries

The repository contains code and summary tables. Match frames, learned weights, private scouting data and generated HTML with embedded video frames stay outside Git. Follow [AGENTS.md](../AGENTS.md). Use local stages only for this workflow. Never overwrite the reference or previous runs. Compare identical detections with `compare_runs.py --local`. Test from the repo root with `python -m unittest discover` in the project environment.

For role analysis, retain raw observations separately from inferences. Field position, active scoring windows and proximity are evidence. They cannot by themselves prove defense, a foul or individual scoring. Keep the raw scoreboard channels and official reconciliation separate from team attribution.
