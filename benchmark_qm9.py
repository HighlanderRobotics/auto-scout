"""Time Glendale QM9 from prepared frames. No hosted inference or video exports."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time


def fingerprint(paths):
    digest = hashlib.sha256()
    for path in paths:
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda", "mps"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    import torch
    import torchvision
    import ultralytics
    from torchvision.models import ResNet18_Weights

    gpu = args.device
    if gpu == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA unavailable. Check NVIDIA driver and CUDA PyTorch wheel.")
        hardware = torch.cuda.get_device_name(0)
    else:
        if not torch.backends.mps.is_available():
            parser.error("Metal unavailable")
        hardware = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    folder = Path("matches/2026cagle_qm9")
    cfg = folder / "match_config.json"
    cal = folder / "calibration.json"
    timeline = folder / "timeline.json"
    weights = Path("runs/temporal_multicamera_v1/weights/best.pt")
    frames = sorted((folder / "frames").glob("f_*.jpg"))
    if len(frames) != 825:
        parser.error("Expected 825 QM9 JPEGs")
    signature = fingerprint([cfg, cal, timeline, weights, *frames])
    print("Input SHA256", signature, flush=True)
    if signature != "e0642057781f6289913b74d2189e90041b8bb47dca8b20d061f62d8f73af8b51":
        parser.error("Inputs differ from the Mac benchmark. Copy the original files unchanged.")
    ResNet18_Weights.DEFAULT.get_state_dict(progress=True, check_hash=True)
    env = dict(os.environ, AUTO_SCOUT_OCR="rapid" if gpu == "cuda" else "vision")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    ids = out / "ids"
    common = ["--match", cfg]
    naming = [*common, "--out", ids, "--device", gpu, "--appearance", "frozen"]
    run = [*common, "--run", ids]
    stages = [
        ("track_ocr_features", ["consistent_ids.py", "local", *naming]),
        ("solve", ["consistent_ids.py", "solve", *naming]),
        ("bridge", ["gap_bridge.py", *run]),
        ("map", ["identity_paths.py", *run, "--calibration", cal, "--video", folder / "video.mp4",
                 "--start", "7", "--duration", "163", "--compact", "--out", out / "map"]),
        ("report", ["scout_report.py", *run, "--calibration", cal, "--timeline", timeline,
                    "--map-link", "../map/animation.html", "--out", out / "report"]),
    ]
    timings = {}
    result = dict(match=folder.name, device=gpu, hardware=hardware, system=platform.platform(),
                  python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                  torchvision=torchvision.__version__, ultralytics=ultralytics.__version__,
                  inputs=signature, ocr=env["AUTO_SCOUT_OCR"], seconds=timings)
    print(result, flush=True)
    start = time.perf_counter()
    for label, command in stages:
        print(label, flush=True)
        before = time.perf_counter()
        subprocess.run([sys.executable, "-u", *command], env=env, check=True)
        timings[label] = round(time.perf_counter() - before, 3)
        print(label, timings[label], "s", flush=True)
    timings["total"] = round(time.perf_counter() - start, 3)
    files = list((ids / "predictions").glob("f_*.json"))
    if len(files) != len(frames) or not (out / "report/report.json").is_file():
        raise RuntimeError("Incomplete QM9 output")
    result["frames"] = len(files)
    result["detections"] = sum(len(json.loads(p.read_text())["robots"]) for p in files)
    for suffix, label in [("", "first run"), ("_repeat", "repeat")]:
        baseline = Path(f"results/qm9_mps{suffix}.json")
        if baseline.exists():
            mac = json.loads(baseline.read_text())
            if mac["inputs"] == signature:
                ratio = mac["seconds"]["total"] / timings["total"]
                result["speed_relative_to_m2" + suffix] = round(ratio, 3)
                print(f"Throughput vs Mac M2 {label}: {ratio:.2f}x")
    print(json.dumps(result, indent=2))
    (out / "timing.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
