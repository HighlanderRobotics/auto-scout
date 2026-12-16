"""Robot appearance from a frozen encoder or the original per-match training loop.

In frozen mode the network runs only in evaluation mode. The solver still builds
team centroids from current detections. Training mode uses the following pairs.

Positives: two crops of the same tracklet a few seconds apart (one robot).
Negatives: crops of other tracklets visible in the SAME frame (certainly different robots).
Nothing else is assumed: two tracklets never seen together may be the same robot, so they are
never pushed apart. Starts from ImageNet ResNet18; trains only layer3/layer4 + a small head.
No API calls; a few minutes on Apple MPS.
"""
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from consistent_ids import ROOT, crop_box, frame_files, log

SIZE = (128, 160)  # (height, width) of the network input


def allocate_crops(tracks):
    """Share decoded frames when bounded by 384 MiB. Otherwise use the streaming path."""
    count = sum(len(frame["robots"]) for frame in tracks["frames"])
    shape = (count, SIZE[0] + 12, SIZE[1] + 16, 3)
    if not count or np.prod(shape) > 384 * 1024**2:
        return None
    return np.empty(shape, dtype=np.uint8)


def appearance_crop(image, box):
    c = crop_box(image, box, pad=0.1)
    return cv2.cvtColor(cv2.resize(c, (SIZE[1] + 16, SIZE[0] + 12)), cv2.COLOR_BGR2RGB)


def _crops(cfg, tracks):
    by_name = {p.name: p for _, p in frame_files(cfg)}
    for frame in tracks["frames"]:
        if not frame["robots"]:
            continue
        image = cv2.imread(str(by_name[frame["frame"]]))
        if image is None:
            raise ValueError(f"Could not decode {frame['frame']}")
        for robot in frame["robots"]:
            yield appearance_crop(image, robot["box"])


def load_crops(cfg, tracks):
    return np.stack(list(_crops(cfg, tracks)))


def _unit(x):
    return x / np.maximum(1e-7, np.linalg.norm(x, axis=1, keepdims=True))


def normalize_frozen(raw, tracks):
    """Suppress changes within a track (lighting, angle), then smooth nearby views."""
    from scipy.linalg import solve_triangular

    groups = defaultdict(list)
    count = 0
    for frame in tracks["frames"]:
        for robot in frame["robots"]:
            groups[robot["track"]].append((count, frame["t"]))
            count += 1
    if count != len(raw) or not count:
        raise ValueError("Expected one feature row per detection and at least one detection")
    x = _unit(np.sqrt(raw))
    x = _unit(x - x.mean(0))
    residual = x.copy()
    for group in groups.values():
        ids = [k for k, _ in group]
        residual[ids] -= x[ids].mean(0)
    # A regularized within-track covariance, computed once without OCR or team labels.
    # The diagonal floor keeps a short or nearly constant clip well conditioned.
    covariance = (residual.T @ residual) / count
    covariance += np.eye(x.shape[1], dtype=x.dtype) / x.shape[1]
    x = _unit(solve_triangular(np.linalg.cholesky(covariance), x.T, lower=True).T)
    nearby = np.empty_like(x)
    for group in groups.values():
        ids, times = map(np.asarray, zip(*sorted(group, key=lambda pair: pair[1])))
        lo = np.searchsorted(times, times - 1.0)
        hi = np.searchsorted(times, times + 1.0, side="right")
        for k, first, stop in zip(ids, lo, hi):
            nearby[k] = x[ids[first:stop]].mean(0)
    return _unit(nearby + .25 * x)


def frozen_features(cfg, tracks, device, chunk=128, crops=None):
    """One pass over bounded batches. Pool the upper and lower robot separately."""
    from itertools import islice
    import torch
    from torchvision.models import resnet18, ResNet18_Weights

    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        if torch.cuda.is_available():
            device = "cuda"
    log(f"Frozen ResNet18 on {device}: no training")
    net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    net.avgpool = torch.nn.AdaptiveAvgPool2d((2, 1))
    net.fc = torch.nn.Identity()
    net.eval().requires_grad_(False).to(device)
    mean = torch.tensor([.485, .456, .406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([.229, .224, .225], device=device).view(1, 3, 1, 1)
    crops = _crops(cfg, tracks) if crops is None else iter(crops)
    batches = []
    last = time.monotonic()
    with torch.inference_mode():
        while batch := list(islice(crops, chunk)):
            center = np.stack([c[6:6+SIZE[0], 8:8+SIZE[1]] for c in batch])
            x = torch.as_tensor(center, device=device).permute(0, 3, 1, 2).float() / 255
            batches.append(net((x - mean) / std).cpu().numpy())
            if time.monotonic() - last >= 15:
                log(f"Frozen encoder: {sum(map(len, batches))} crops")
                last = time.monotonic()
    if not batches:
        raise ValueError("No detections to encode")
    return normalize_frozen(np.concatenate(batches), tracks)


def prepare(cfg, tracks, out, device="auto", mode=None, steps=None, crops=None):
    """Reuse a matching archive on the solve step, including legacy untagged archives."""
    if mode not in (None, "train", "frozen"):
        raise ValueError(f"Unknown appearance mode: {mode}")
    target = out / "metric_embeddings.npz"
    if steps is not None:
        if mode == "frozen" or steps <= 0:
            raise ValueError("Training steps must be positive and require training mode")
        mode = "train"
    if target.exists():
        with np.load(target) as archive:
            stored = str(archive["mode"]) if "mode" in archive else "train"
            if mode is not None and mode != stored:
                raise ValueError(f"Cached {stored} appearance in {out}. Use a new run for {mode}.")
            features = archive["features"]
            if len(features) != sum(len(frame["robots"]) for frame in tracks["frames"]):
                raise ValueError("Detection count differs from cached features. Use a new run.")
            return features
    if mode != "frozen":
        return train(cfg, tracks, out, device, steps=steps or 1200, crops=crops)
    start = time.monotonic()
    features = frozen_features(cfg, tracks, device, crops=crops)
    tmp = out / "metric_embeddings.tmp.npz"
    np.savez(tmp, features=features, mode="frozen")
    metadata = dict(mode="frozen", encoder="ResNet18_IMAGENET1K_V1", input=SIZE,
                    steps=0, seconds=round(time.monotonic() - start, 3))
    (out / "metric_config.json").write_text(json.dumps(metadata, indent=1))
    tmp.replace(target)
    log(f"Frozen encoder: {len(features)} crops in {metadata['seconds']} s")
    return features


class Net:
    def __init__(self, device, dim=128):
        import torch
        from torchvision.models import resnet18, ResNet18_Weights
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)  # cached under ~/.cache/torch
        net.fc = torch.nn.Sequential(torch.nn.Linear(512, 256), torch.nn.ReLU(), torch.nn.Linear(256, dim))
        for name, param in net.named_parameters():
            param.requires_grad = name.startswith(("layer3", "layer4", "fc"))
        self.torch, self.net, self.device = torch, net.to(device), device
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def forward(self, batch):
        torch = self.torch
        x = torch.as_tensor(batch, device=self.device).permute(0, 3, 1, 2).float() / 255
        z = self.net((x - self.mean) / self.std)
        return torch.nn.functional.normalize(z, dim=1)

    def embed(self, crops, chunk=256):
        self.net.eval()
        out = []
        with self.torch.no_grad():
            for i in range(0, len(crops), chunk):
                c = crops[i:i + chunk, 6:6 + SIZE[0], 8:8 + SIZE[1]]
                out.append(self.forward(np.ascontiguousarray(c)).cpu().numpy())
        return np.concatenate(out)


_LEVELS = np.arange(256, dtype=np.float32)


def augment(crop, rng):
    h, w = SIZE
    y, x = rng.randint(0, crop.shape[0] - h), rng.randint(0, crop.shape[1] - w)
    c = crop[y:y + h, x:x + w]
    if rng.random() < .5:
        c = cv2.flip(c, 1)
    if rng.random() < .8:  # brightness/contrast only: hue identifies bumpers and robot colors
        # Compute the exact transform once per uint8 value rather than per pixel.
        table = np.clip(_LEVELS * rng.uniform(.75, 1.25) + rng.uniform(-20, 20), 0, 255).astype(np.uint8)
        c = cv2.LUT(c, table)
    return np.ascontiguousarray(c)


def train(cfg, tracks, out, device="auto", steps=1200, seed=0, positive_window_s=3.0, log_every=30, crops=None):
    import torch
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    target = out / "metric_embeddings.npz"
    if target.exists():
        return np.load(target)["features"]
    rng = random.Random(seed); torch.manual_seed(seed)
    if crops is None:
        crops = load_crops(cfg, tracks)
    det = []  # (track, t, frame position) per crop, same order as crops
    for fi, frame in enumerate(tracks["frames"]):
        for robot in frame["robots"]:
            det.append((robot["track"], frame["t"], fi))
    by_track = defaultdict(list)
    for k, (track, t, _) in enumerate(det):
        by_track[track].append(k)
    by_frame = defaultdict(list)
    for k, (_, _, fi) in enumerate(det):
        by_frame[fi].append(k)
    usable = [fi for fi, ks in by_frame.items() if sum(len(by_track[det[k][0]]) >= 3 for k in ks) >= 2]
    log(f"metric: {len(crops)} crops, {len(by_track)} tracklets, {len(usable)} frames with 2+ robots")

    def partner(k):
        track, t, _ = det[k]
        options = [j for j in by_track[track] if j != k and abs(det[j][1] - t) <= positive_window_s]
        return rng.choice(options) if options else k

    model = Net(device)
    params = [p for p in model.net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    temperature, started, last = 0.1, time.time(), time.time()
    model.net.train()
    for step in range(steps):
        anchors, positives, groups = [], [], []
        for g, fi in enumerate(rng.sample(usable, min(12, len(usable)))):
            ks = [k for k in by_frame[fi] if len(by_track[det[k][0]]) >= 3]
            for k in ks:
                anchors.append(augment(crops[k], rng)); positives.append(augment(crops[partner(k)], rng)); groups.append(g)
        za = model.forward(np.stack(anchors)); zp = model.forward(np.stack(positives))
        groups_t = torch.tensor(groups, device=device)
        same_frame = groups_t[:, None] == groups_t[None, :]
        logits = za @ zp.T / temperature
        # Only same-frame others are valid negatives; mask the rest out (they may be the same robot).
        eye = torch.eye(len(za), device=device, dtype=torch.bool)
        logits = logits.masked_fill(~same_frame, -1e4)
        loss = torch.nn.functional.cross_entropy(logits, torch.arange(len(za), device=device))
        logits2 = (za @ za.T / temperature).masked_fill(~same_frame | eye, -1e4)
        # Symmetric anchor-vs-anchor term spreads robots in one frame apart.
        loss = loss + 0.5 * torch.nn.functional.cross_entropy(
            torch.cat([(za * zp).sum(1, keepdim=True) / temperature, logits2], 1),
            torch.zeros(len(za), dtype=torch.long, device=device))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if time.time() - last > log_every or step == steps - 1:
            log(f"metric step {step + 1}/{steps} loss {loss.item():.3f} ({time.time() - started:.0f}s)"); last = time.time()
    features = model.embed(crops)
    np.savez_compressed(target, features=features)
    torch.save(model.net.state_dict(), out / "metric_net.pt")
    (out / "metric_config.json").write_text(json.dumps({"steps": steps, "seed": seed, "positive_window_s": positive_window_s,
                                                        "temperature": temperature, "input": SIZE}, indent=1))
    return features
