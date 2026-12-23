# Glendale QM9 on CUDA and Apple M2

Compare the time from prepared frames to a compact report for **2026cagle_qm9**. This uses the Fast frozen ResNet18 pipeline from [main at 7d6b533](https://github.com/HighlanderRobotics/auto-scout/tree/7d6b5338a9f5d33f8aa6666a8fed20f95de2fe78). Run the benchmark from the checkout containing this guide. It passes the GPU explicitly to tracking and appearance extraction. App defaults can select another device or retrain a model.

## Windows setup

1. Use a fresh checkout and Python 3.12. Copy the **contents** of the supplied QM9-inputs folder into the checkout. The following paths should exist at the repo root. If copying from the Mac manually, take these same paths from `~/Auto Scout`. Keep the JPEGs and JSON byte-for-byte unchanged. The benchmark verifies the combined SHA-256 before timing.

   - `matches/2026cagle_qm9/frames/f_0000.jpg` through `f_0824.jpg` at 5 Hz
   - `matches/2026cagle_qm9/match_config.json`, `calibration.json` and `timeline.json`
   - `runs/temporal_multicamera_v1/weights/best.pt`

2. In PowerShell, check the NVIDIA driver and create an isolated environment.

   ```powershell
   nvidia-smi
   py -3.12 -m venv .venv
   $py = ".\.venv\Scripts\python.exe"
   & $py -m pip install --upgrade pip
   ```

3. Use the [PyTorch installer](https://pytorch.org/get-started/locally/) for Windows, Pip, Python and a CUDA build compatible with your driver. Run its install command with `& $py -m pip` in place of `pip3`. Install **both torch and torchvision**. Then install the remaining dependencies and replace CPU ONNX Runtime in this environment.

   ```powershell
   & $py -m pip install -r requirements-paths.txt -r requirements-ocr.txt scipy
   & $py -m pip uninstall -y onnxruntime
   & $py -m pip install onnxruntime-gpu
   & $py -c "import torch, torchvision; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0), torch.__version__, torch.version.cuda)"
   ```

   If CUDA fails for OCR, check [CUDA and cuDNN compatibility](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html). The PyTorch check alone only verifies the tracking and appearance backend.

4. Close other GPU-heavy jobs. Run from the repo root with the PC plugged in.

   ```powershell
   & $py -u benchmark_qm9.py --device cuda --out runs/qm9_cuda_01 2>&1 | Tee-Object qm9_cuda_01.log
   if ($LASTEXITCODE -ne 0) { throw "Benchmark failed. Check qm9_cuda_01.log" }
   Select-String -Path qm9_cuda_01.log -Pattern "RapidOCR detector / recognizer"
   Get-Content runs/qm9_cuda_01/timing.json
   ```

   Look for **CUDAExecutionProvider / CUDAExecutionProvider**. A CPU provider means mixed execution. Keep the log with the JSON. Each repeat needs a new output directory and log name. For a stable estimate use the median of three runs and keep the first time separately.

## What the clock measures

The timer includes Python subprocess startup, tracking, bumper OCR, appearance extraction, assignment, gap bridging, a 163-second interactive map and the scouting report. Input verification and ResNet weight download happen before timing. The benchmark reuses the scoreboard timeline and excludes video acquisition, frame extraction, camera setup, fuel and scoreboard OCR, MP4 rendering and extended coverage. No hosted calls are made.

The Mac uses Apple Vision while the PC uses RapidOCR. The ratio measures system throughput including OCR. Different hardware and OCR engines may change detections or names. Check the frame count, detection count and report before interpreting a difference. No independent identity labels are supplied.

To reproduce on an Apple Silicon Mac with the desktop environment and Swift tools installed, run:

```sh
.venv/bin/python -u benchmark_qm9.py --device mps --out runs/qm9_mps_01 2>&1 | tee qm9_mps_01.log
```

## Mac reference

Use the [first run](../results/qm9_mps.json) for a fresh setup and the [repeat](../results/qm9_mps_repeat.json) for a run with the OCR helper already compiled. Both used fresh output directories. The command divides each Mac time by your elapsed time. A value of 2 means twice the throughput.

| Stage | First run (s) | Repeat (s) |
|---|---:|---:|
| Tracking, bumper OCR and frozen appearance | 136.774 | 85.511 |
| Team assignment | 2.794 | 1.977 |
| Gap bridging | 0.992 | 0.612 |
| Compact map | 1.355 | 0.648 |
| Report | 0.449 | 0.315 |
| **Total from elapsed clock** | **142.363** | **89.064** |

The first run compiled the Swift OCR helper. The frozen encoder also fell from 53.324 to 24.236 seconds within the first stage. Two runs cannot isolate the effect of compilation.

Both runs processed 825 frames. The local comparison found identical boxes and labels for all 5,506 detections and all 5,704 entries after gap bridging. The report JSON differed only in its predictions path. This checks repeatability. Independent identity accuracy remains unscored.
