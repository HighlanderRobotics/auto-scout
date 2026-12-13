"""Per-match robot appearance embedding, learned with no labels from the match's own tracklets.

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


def load_crops(cfg, tracks):
    by_name = {p.name: p for _, p in frame_files(cfg)}
    crops = []
    for frame in tracks["frames"]:
        if not frame["robots"]:
            continue
        image = cv2.imread(str(by_name[frame["frame"]]))
        for robot in frame["robots"]:
            c = crop_box(image, robot["box"], pad=0.1)
            crops.append(cv2.cvtColor(cv2.resize(c, (SIZE[1] + 16, SIZE[0] + 12)), cv2.COLOR_BGR2RGB))
    return np.stack(crops)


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


def augment(crop, rng):
    h, w = SIZE
    y, x = rng.randint(0, crop.shape[0] - h), rng.randint(0, crop.shape[1] - w)
    c = crop[y:y + h, x:x + w]
    if rng.random() < .5:
        c = c[:, ::-1]
    if rng.random() < .8:  # brightness/contrast only: hue identifies bumpers and robot colors
        c = np.clip(c.astype(np.float32) * rng.uniform(.75, 1.25) + rng.uniform(-20, 20), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(c)


def train(cfg, tracks, out, device="auto", steps=1200, seed=0, positive_window_s=3.0, log_every=30):
    import torch
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    target = out / "metric_embeddings.npz"
    if target.exists():
        return np.load(target)["features"]
    rng = random.Random(seed); torch.manual_seed(seed)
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
        valid = same_frame | eye
        logits = logits.masked_fill(~valid, -1e4)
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
