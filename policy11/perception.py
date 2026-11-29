"""Run the perception network and decode its heatmaps into keypoint detections (full-res pixels)."""
from __future__ import annotations

import base64
import io
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .perception_net import N_CLS, N_FKP, N_POSE, STRIDE, TIP_SCALE

POSES = ("lying", "standing", "leaning", "on_edge", "upright", "held")


@dataclass
class Det:
    cls: int
    score: float
    uv: np.ndarray  # anchor, full-res pixels
    tip: np.ndarray | None = None  # bolt tip (refined against the tip heatmap when possible)
    pose: int = 0
    pose_p: np.ndarray | None = None
    ang: float | None = None  # nut flat-normal image direction (radians, mod 60 deg)


@dataclass
class ViewDets:
    parts: list[Det] = field(default_factory=list)
    fkp: np.ndarray = field(default_factory=lambda: np.zeros((N_FKP, 3)))  # u, v, score
    tips: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))


def decode_jpeg(b64: str) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"))


def _peaks(hm, thresh: float, k: int = 20):
    """hm: torch [C, H, W] sigmoid map -> list of (c, y, x, score) local maxima over thresh."""
    import torch
    import torch.nn.functional as F
    mx = F.max_pool2d(hm[None], 3, stride=1, padding=1)[0]
    keep = (hm == mx) & (hm > thresh)
    idx = keep.nonzero(as_tuple=False)
    if idx.shape[0] == 0:
        return []
    scores = hm[idx[:, 0], idx[:, 1], idx[:, 2]]
    order = torch.argsort(scores, descending=True)[: k * hm.shape[0]]
    idx, scores = idx[order], scores[order]
    return [(int(c), int(y), int(x), float(s)) for (c, y, x), s in zip(idx.tolist(), scores.tolist())]


def decode(out: dict, b: int, thresh: float = 0.3, fkp_thresh: float = 0.15) -> ViewDets:
    """Decode one image (batch index b) of the network output dict (torch tensors, sigmoid not yet applied)."""
    import torch
    hm = torch.sigmoid(out["hm"][b].float())
    off = out["off"][b].float()
    tipv = out["tip"][b].float()
    pose = out["pose"][b].float()
    ang = out["ang"][b].float()
    vd = ViewDets()
    # tip candidates (class-agnostic)
    tips = []
    for _c, y, x, s in _peaks(hm[N_CLS:N_CLS + 1], 0.2):
        u = (x + float(off[0, y, x]) + 0.5) * STRIDE
        v = (y + float(off[1, y, x]) + 0.5) * STRIDE
        tips.append((u, v, s))
    vd.tips = np.array(tips) if tips else np.zeros((0, 3))
    for c, y, x, s in _peaks(hm[:N_CLS], thresh):
        u = (x + float(off[0, y, x]) + 0.5) * STRIDE
        v = (y + float(off[1, y, x]) + 0.5) * STRIDE
        pp = torch.softmax(pose[:, y, x], 0).cpu().numpy()
        d = Det(c, s, np.array([u, v]), pose=int(np.argmax(pp)), pose_p=pp)
        tv = tipv[:, y, x].cpu().numpy() * TIP_SCALE * STRIDE
        if c < 3:  # bolts: anchor -> tip vector, snapped to a nearby tip peak
            guess = d.uv + tv
            if len(vd.tips):
                dist = np.linalg.norm(vd.tips[:, :2] - guess, axis=1)
                j = int(np.argmin(dist))
                if dist[j] < max(12.0, 0.25 * np.linalg.norm(tv)):
                    guess = vd.tips[j, :2].copy()
            d.tip = guess
        if 3 <= c <= 5 or c in (7, 8, 9):  # nuts
            a = ang[:, y, x].cpu().numpy()
            d.ang = math.atan2(float(a[1]), float(a[0])) / 6.0
        vd.parts.append(d)
    f = hm[N_CLS + 1:]
    fk = np.zeros((N_FKP, 3))
    for k in range(N_FKP):
        flat = int(torch.argmax(f[k]))
        y, x = divmod(flat, f.shape[2])
        s = float(f[k, y, x])
        fk[k] = [(x + float(off[0, y, x]) + 0.5) * STRIDE, (y + float(off[1, y, x]) + 0.5) * STRIDE,
                 s if s > fkp_thresh else 0.0]
    vd.fkp = fk
    return vd


class Perceiver:
    """Loads the network from the weights dir and runs it on batches of RGB frames."""

    def __init__(self, weights_dir: Path, device: str | None = None) -> None:
        import torch
        from safetensors.torch import load_file
        from .perception_net import PerceptionNet
        cfg = json.loads((weights_dir / "config.json").read_text()) if (weights_dir / "config.json").is_file() else {}
        self.cfg = cfg
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        net = PerceptionNet(width=int(cfg.get("width", 128)), depth=int(cfg.get("depth", 34)))
        sd = load_file(str(weights_dir / cfg.get("file", "perception.safetensors")))
        net.load_state_dict(sd, strict=True, assign=True)
        net.eval().to(self.device)
        if self.device == "cuda":
            net = net.to(memory_format=torch.channels_last)
        self.net = net
        self.thresh = float(cfg.get("thresh", 0.3))

    def run(self, frames: list[np.ndarray]) -> list[ViewDets]:
        import torch
        from .perception_net import preprocess
        x = torch.from_numpy(np.stack(frames)).to(self.device)
        with torch.inference_mode():
            xin = preprocess(x)
            if self.device == "cuda":
                xin = xin.to(memory_format=torch.channels_last)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = self.net(xin)
            else:
                out = self.net(xin)
        return [decode(out, b, self.thresh) for b in range(len(frames))]
