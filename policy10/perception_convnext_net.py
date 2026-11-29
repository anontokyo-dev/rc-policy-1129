# Vendored from the vision lane (rc-vision-lane, tasks/v2_vision_lane/code/perception_net.py, md5 9233042c), unchanged
# below this header. ConvNeXt-Tiny cross-image goal-diff network; loaded by perception_convnext.py.
"""Unified multi-head perception network for Reality Check (vision lane).

Pure PyTorch. No rc_engine import, no network access: the backbone is built with pretrained=False and every
weight is loaded from `perception.safetensors` (+ `config.json`) in one directory.

One forward pass takes, per view, the current RGB and the goal RGB (640x360 uint8) and the view role
(wrist=0, left=1, right=2). A shared ConvNeXt encoder runs on both images; the stride-32 tokens of the current
and goal images attend to each other (3-layer transformer: global current<->goal matching, needed for the wrist
view where the two images come from different arm poses); two FPN decoders (current / goal stream, inputs fused
as [x, other, x - other]) go down to stride 4 (90x160) with a raw-pixel detail stem and coordinate channels.

Heads per stream at stride 4:
  A  fixture keypoints: 12 heatmaps (spatial softmax) + 12x(du, dv) sub-cell offsets + 12 visibility logits
  B  parts (CenterNet): 2 centre heatmaps [active goal part (current) | seated goal target (goal), all parts],
     (du, dv), part_id (13), pose (5), seat kind (9), bolt head / tip vectors (px / 64), orientation
     (cos k psi, sin k psi) with psi the yaw relative to the camera heading (k = 6 lying nut flats, 2 on-edge
     nut axis, 1 bolt head direction).

`PerceptionModel.predict(cur, goal)` -> per view decoded keypoints and part lists (see `decode`).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FIXTURE_KP_NAMES = ("block_x0y0", "block_x1y0", "block_x1y1", "block_x0y1", "tray_x0y0", "tray_x0y1",
                    "bore_m24", "bore_m16", "bore_m30", "hex_m30", "hex_m36", "hex_m24")
GOAL_PARTS = ("bolt_m16x50", "bolt_m24x70", "bolt_m30x100", "nut_m24", "nut_m30", "nut_m36", "washer_m33")
CLUTTER_PARTS = ("nut_m12", "nut_m16", "nut_m20", "washer_m12", "washer_m16", "washer_m20")
ALL_PARTS = GOAL_PARTS + CLUTTER_PARTS
POSES = ("lying", "standing", "leaning", "on_edge", "seated")
SEAT_KINDS = ("table", "tray_flat", "tray_standing", "bore", "hex_pocket", "washer_over_bore", "on_standing_bolt",
              "bolt_on_washer", "held")
VIEWS = ("wrist", "left", "right")
IMG_H, IMG_W, PAD_H, STRIDE = 360, 640, 384, 4
OUT_H, OUT_W = IMG_H // STRIDE, IMG_W // STRIDE
N_KP, N_PART, N_POSE, N_SEAT = len(FIXTURE_KP_NAMES), len(ALL_PARTS), len(POSES), len(SEAT_KINDS)
VEC_SCALE = 64.0
# object head channel layout
OBJ = {"hm": (0, 2), "off": (2, 4), "pid": (4, 4 + N_PART), "pose": (4 + N_PART, 4 + N_PART + N_POSE),
       "seat": (4 + N_PART + N_POSE, 4 + N_PART + N_POSE + N_SEAT)}
_o = OBJ["seat"][1]
OBJ.update({"head": (_o, _o + 2), "tip": (_o + 2, _o + 4), "ang": (_o + 4, _o + 6)})
N_OBJ = _o + 6
KPC = {"hm": (0, N_KP), "off": (N_KP, 3 * N_KP), "vis": (3 * N_KP, 4 * N_KP)}
N_KPC = 4 * N_KP

DEFAULT_CONFIG = {"backbone": "convnext_tiny", "out_indices": [0, 1, 2, 3], "dec_ch": 128, "stem_ch": 48,
                  "tok_dim": 256, "tok_layers": 3, "tok_heads": 8, "version": 1}


def conv_gn(cin, cout, k=3, s=1, groups=16):
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, k // 2, bias=False), nn.GroupNorm(min(groups, cout), cout), nn.GELU())


def sincos_2d(h, w, dim, device):
    y, x = torch.meshgrid(torch.arange(h, device=device, dtype=torch.float32),
                          torch.arange(w, device=device, dtype=torch.float32), indexing="ij")
    q = dim // 4
    omega = 1.0 / (10000 ** (torch.arange(q, device=device, dtype=torch.float32) / q))
    out = [torch.sin(x.flatten()[:, None] * omega), torch.cos(x.flatten()[:, None] * omega),
           torch.sin(y.flatten()[:, None] * omega), torch.cos(y.flatten()[:, None] * omega)]
    return torch.cat(out, 1)  # [h*w, dim]


class Decoder(nn.Module):
    def __init__(self, chs, D, stem_ch):
        super().__init__()
        self.lat = nn.ModuleList([nn.Conv2d(3 * c, D, 1) for c in chs])
        self.smooth = nn.ModuleList([conv_gn(D, D) for _ in chs[:-1]])
        self.fuse4 = nn.Sequential(conv_gn(D + stem_ch + 2, D), conv_gn(D, D))
        self.film = nn.Embedding(3, 2 * D)
        nn.init.zeros_(self.film.weight)

    def forward(self, feats, others, top_add, stem, coords, view):
        lats = [lat(torch.cat([f, o, f - o], 1)) for lat, f, o in zip(self.lat, feats, others)]
        p = lats[-1] + top_add
        for i in range(len(lats) - 2, -1, -1):
            p = lats[i] + F.interpolate(p, size=lats[i].shape[-2:], mode="bilinear", align_corners=False)
            p = self.smooth[i](p)
        p = self.fuse4(torch.cat([p, stem, coords], 1))
        g, b = self.film(view).chunk(2, 1)
        return p * (1 + g[:, :, None, None]) + b[:, :, None, None]


class Heads(nn.Module):
    def __init__(self, D):
        super().__init__()
        self.kp = nn.Sequential(conv_gn(D, D), nn.Conv2d(D, N_KPC, 1))
        self.obj = nn.Sequential(conv_gn(D, D), conv_gn(D, D), nn.Conv2d(D, N_OBJ, 1))
        nn.init.zeros_(self.kp[-1].bias)
        with torch.no_grad():
            self.obj[-1].bias.zero_()
            self.obj[-1].bias[OBJ["hm"][0]:OBJ["hm"][1]] = -2.19

    def forward(self, x):
        return self.kp(x), self.obj(x)


class PerceptionNet(nn.Module):
    def __init__(self, cfg: dict | None = None, pretrained: bool = False):
        super().__init__()
        from .backbones import ConvNeXtTiny
        cfg = dict(DEFAULT_CONFIG, **(cfg or {}))
        if pretrained or cfg["backbone"] != "convnext_tiny" or tuple(cfg["out_indices"]) != (0,1,2,3):
            raise ValueError("Unsupported vision checkpoint architecture")
        self.cfg = cfg
        self.backbone = ConvNeXtTiny()
        chs = self.backbone.channels
        D, T = cfg["dec_ch"], cfg["tok_dim"]
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255, persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255, persistent=False)
        self.stem = nn.Sequential(conv_gn(3, 32, 3, 2), conv_gn(32, cfg["stem_ch"], 3, 2))
        self.tok_in = nn.Linear(chs[-1], T)
        self.view_emb = nn.Embedding(3, T)
        self.stream_emb = nn.Embedding(2, T)
        layer = nn.TransformerEncoderLayer(T, cfg["tok_heads"], 4 * T, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.tok = nn.TransformerEncoder(layer, cfg["tok_layers"], enable_nested_tensor=False)
        self.tok_out = nn.Linear(T, D)
        self.dec = nn.ModuleList([Decoder(chs, D, cfg["stem_ch"]), Decoder(chs, D, cfg["stem_ch"])])
        self.heads = nn.ModuleList([Heads(D), Heads(D)])

    def forward(self, cur: torch.Tensor, goal: torch.Tensor, view: torch.Tensor) -> dict:
        """cur, goal: [B, 3, 360, 640] float 0..255 (RGB); view: [B] long. Returns raw maps at [B, C, 90, 160]."""
        B = cur.shape[0]
        x = torch.cat([cur, goal], 0)
        x = (x - self.mean) / self.std
        x = F.pad(x, (0, 0, 0, PAD_H - x.shape[2]))
        feats = self.backbone(x)
        stem = self.stem(x)
        fc, fg = [f[:B] for f in feats], [f[B:] for f in feats]
        top = feats[-1]
        h, w = top.shape[-2:]
        tok = self.tok_in(top.flatten(2).transpose(1, 2))  # [2B, hw, T]
        pos = sincos_2d(h, w, tok.shape[-1], tok.device).to(tok.dtype)
        sv = self.view_emb(view)
        tok = tok + pos[None] + torch.cat([sv, sv], 0)[:, None]
        tok = torch.cat([tok[:B] + self.stream_emb.weight[0], tok[B:] + self.stream_emb.weight[1]], 1)  # [B, 2hw, T]
        tok = self.tok(tok)
        tok = self.tok_out(tok)
        tc = tok[:, :h * w].transpose(1, 2).reshape(B, -1, h, w)
        tg = tok[:, h * w:].transpose(1, 2).reshape(B, -1, h, w)
        sh, sw = stem.shape[-2:]
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, sh, device=x.device), torch.linspace(-1, 1, sw, device=x.device),
                                indexing="ij")
        coords = torch.stack([xx, yy])[None].expand(B, -1, -1, -1).to(stem.dtype)
        out = {}
        for s, (mine, other, t) in enumerate(((fc, fg, tc), (fg, fc, tg))):
            p = self.dec[s](mine, other, t, stem[s * B:(s + 1) * B], coords, view)
            kp, obj = self.heads[s](p)
            name = "cur" if s == 0 else "goal"
            out[name + "_kp"] = kp[:, :, :OUT_H]
            out[name + "_obj"] = obj[:, :, :OUT_H]
        return out


# =============================================================================== decoding
def decode_kp(kp: torch.Tensor, win: int = 2) -> dict:
    """kp: [B, 48, H, W] -> uv [B, 12, 2] (px, continuous; pixel i spans [i, i+1)), peak prob, vis prob."""
    B, _, H, W = kp.shape
    hm = kp[:, KPC["hm"][0]:KPC["hm"][1]].float()
    off = kp[:, KPC["off"][0]:KPC["off"][1]].float().view(B, N_KP, 2, H, W)
    vis = kp[:, KPC["vis"][0]:KPC["vis"][1]].float()
    flat = hm.flatten(2)
    prob = flat.softmax(-1)
    idx = flat.argmax(-1)
    cy, cx = idx // W, idx % W
    dy = torch.arange(-win, win + 1, device=kp.device)
    gy = (cy[..., None, None] + dy[:, None]).clamp(0, H - 1)  # [B, K, w, 1]
    gx = (cx[..., None, None] + dy[None, :]).clamp(0, W - 1)  # [B, K, 1, w]
    gy, gx = torch.broadcast_tensors(gy, gx)
    lin = (gy * W + gx).flatten(2)  # [B, K, w*w]
    logit = torch.gather(flat, 2, lin)
    wts = logit.softmax(-1)
    ox = torch.gather(off[:, :, 0].flatten(2), 2, lin)
    oy = torch.gather(off[:, :, 1].flatten(2), 2, lin)
    u = ((gx.flatten(2).float() + 0.5 + ox) * wts).sum(-1) * STRIDE
    v = ((gy.flatten(2).float() + 0.5 + oy) * wts).sum(-1) * STRIDE
    peak = torch.gather(prob, 2, lin).sum(-1)
    vis_p = torch.sigmoid(vis.flatten(2).amax(-1))
    return {"uv": torch.stack([u, v], -1), "peak": peak, "vis": vis_p}


def decode_obj(obj: torch.Tensor, thr: float = 0.3, topk: int = 24) -> list[list[dict]]:
    """obj: [B, N_OBJ, H, W] -> per image a list of part dicts (pixel coordinates). One GPU->CPU copy per call."""
    B, C, H, W = obj.shape
    hm = torch.sigmoid(obj[:, OBJ["hm"][0]:OBJ["hm"][1]].float())
    allm = hm[:, 1:2]
    keep = (F.max_pool2d(allm, 3, 1, 1) == allm) & (allm > thr)
    scores = (allm * keep).flatten(1)
    k = min(topk, scores.shape[1])
    top_s, top_i = scores.topk(k, 1)
    feats = torch.gather(obj.float().flatten(2), 2, top_i[:, None, :].expand(B, C, k))
    act = torch.gather(hm[:, 0].flatten(1), 1, top_i)
    top_s, top_i, feats, act = (t.cpu().numpy() for t in (top_s, top_i, feats, act))

    def softmax(x):
        e = np.exp(x - x.max())
        return e / e.sum()

    res = []
    for b in range(B):
        parts = []
        for j in range(k):
            s = float(top_s[b, j])
            if s <= thr:
                break
            cy, cx = divmod(int(top_i[b, j]), W)
            o = feats[b, :, j]
            u = (cx + 0.5 + float(o[OBJ["off"][0]])) * STRIDE
            v = (cy + 0.5 + float(o[OBJ["off"][0] + 1])) * STRIDE
            pid_p = softmax(o[OBJ["pid"][0]:OBJ["pid"][1]])
            pose_p = softmax(o[OBJ["pose"][0]:OBJ["pose"][1]])
            seat_p = softmax(o[OBJ["seat"][0]:OBJ["seat"][1]])
            pid, pose, seat = int(pid_p.argmax()), int(pose_p.argmax()), int(seat_p.argmax())
            name = ALL_PARTS[pid]
            h = o[OBJ["head"][0]:OBJ["head"][1]] * VEC_SCALE
            t = o[OBJ["tip"][0]:OBJ["tip"][1]] * VEC_SCALE
            a = o[OBJ["ang"][0]:OBJ["ang"][1]]
            kk = 1 if name.startswith("bolt") else (6 if POSES[pose] == "lying" else 2) if name.startswith("nut") else 0
            ang = math.atan2(float(a[1]), float(a[0])) / kk if kk else float("nan")
            bolt = name.startswith("bolt")
            parts.append({"uv": (u, v), "score": s, "active": float(act[b, j]), "part_id": name,
                          "part_prob": float(pid_p[pid]), "part_probs": pid_p, "pose": POSES[pose],
                          "pose_prob": float(pose_p[pose]), "seat_kind": SEAT_KINDS[seat], "seat_prob": float(seat_p[seat]),
                          "head_uv": (u + float(h[0]), v + float(h[1])) if bolt else None,
                          "tip_uv": (u + float(t[0]), v + float(t[1])) if bolt else None,
                          "ang_rel": ang, "ang_k": kk})
        res.append(parts)
    return res


def camera_heading(cam_xmat: np.ndarray) -> float:
    """Yaw of the camera's image-up direction projected on the table (the reference of `ang_rel`).
    cam_xmat: MuJoCo camera rotation (columns x right, y up, z back) in the world frame; OpenCV-convention
    rotations (y down, z forward) work too after R @ diag(1, -1, -1)."""
    R = np.asarray(cam_xmat, float).reshape(3, 3)
    hv = R[:2, 1]
    if np.linalg.norm(hv) < 0.15:
        hv = -R[:2, 2]
    return math.atan2(hv[1], hv[0])


# =============================================================================== loading / inference API
class PerceptionModel:
    """Load from a weights directory (config.json + perception.safetensors) and run batched 3-view inference."""

    def __init__(self, weights_dir: str | Path, device: str = "cuda", half: bool = True):
        from safetensors.torch import load_file
        weights_dir = Path(weights_dir)
        cfg = json.loads((weights_dir / "config.json").read_text())
        self.cfg = cfg
        self.device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
        net = PerceptionNet(cfg.get("model", cfg), pretrained=False)
        state = load_file(str(weights_dir / "perception.safetensors"))
        net.load_state_dict({k: v.float() for k, v in state.items()}, strict=True)
        self.half = half and self.device.type == "cuda"
        self.net = net.to(self.device).eval().to(memory_format=torch.channels_last)
        self.kp_thr = float(cfg.get("kp_vis_threshold", 0.5))
        self.part_thr = float(cfg.get("part_threshold", 0.3))

    @torch.no_grad()
    def predict(self, cur: dict, goal: dict | None = None, views=VIEWS) -> dict:
        """cur / goal: view -> HxWx3 uint8 RGB (640x360). goal None -> goal = current (no goal-diff).
        Returns view -> {kp_uv [12,2], kp_peak [12], kp_vis [12], parts [...], goal_kp_uv, goal_kp_vis, goal_parts}."""
        goal = goal or cur
        views = [v for v in views if v in cur]
        def stack(imgs):
            a = np.stack([np.ascontiguousarray(imgs[v]) for v in views])
            return torch.from_numpy(a).to(self.device).permute(0, 3, 1, 2).float()
        c, g = stack(cur), stack(goal)
        vid = torch.tensor([VIEWS.index(v) for v in views], device=self.device)
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.half):
            out = self.net(c.contiguous(memory_format=torch.channels_last), g.contiguous(memory_format=torch.channels_last), vid)
        ck, gk = decode_kp(out["cur_kp"]), decode_kp(out["goal_kp"])
        cp, gp = decode_obj(out["cur_obj"], self.part_thr), decode_obj(out["goal_obj"], self.part_thr)
        res = {}
        for i, v in enumerate(views):
            res[v] = {"kp_uv": ck["uv"][i].cpu().numpy(), "kp_peak": ck["peak"][i].cpu().numpy(),
                      "kp_vis": ck["vis"][i].cpu().numpy(), "parts": cp[i],
                      "goal_kp_uv": gk["uv"][i].cpu().numpy(), "goal_kp_peak": gk["peak"][i].cpu().numpy(),
                      "goal_kp_vis": gk["vis"][i].cpu().numpy(), "goal_parts": gp[i]}
        return res


# =============================================================================== geometry helpers (numpy only)
# Fixture v3 keypoints in the fixture frame (metres; origin = footprint centre at table level, +x away from robot),
# identical to policy.scene.fixture_keypoints_local().
FIXTURE_KP_LOCAL = np.array([
    [-0.026, -0.115, 0.115], [0.125, -0.115, 0.115], [0.125, 0.115, 0.115], [-0.026, 0.115, 0.115],
    [-0.125, -0.115, 0.022], [-0.125, 0.115, 0.022],
    [0.0072, 0.086, 0.115], [0.0072, 0.0035, 0.115], [0.0072, -0.0825, 0.115],
    [0.07735, 0.0775, 0.115], [0.07735, -0.005, 0.115], [0.07735, -0.0825, 0.115]])


def project_mj(points, cam_pos, cam_xmat, fovy_deg, w=IMG_W, h=IMG_H):
    """World points -> (uv [N,2] continuous px, depth [N]) for a MuJoCo camera (x right, y up, looks along -z)."""
    R = np.asarray(cam_xmat, float).reshape(3, 3)
    pc = (np.asarray(points, float) - np.asarray(cam_pos, float)) @ R
    d = -pc[:, 2]
    f = 0.5 * h / math.tan(math.radians(fovy_deg) / 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.stack([w / 2 + f * pc[:, 0] / d, h / 2 - f * pc[:, 1] / d], 1), d


def ray_to_plane(uv, cam_pos, cam_xmat, fovy_deg, z, w=IMG_W, h=IMG_H):
    """Back-project pixels (continuous coords) onto the horizontal plane world z = `z` (scalar or [N])."""
    R = np.asarray(cam_xmat, float).reshape(3, 3)
    f = 0.5 * h / math.tan(math.radians(fovy_deg) / 2)
    uv = np.atleast_2d(np.asarray(uv, float))
    dirs_c = np.stack([(uv[:, 0] - w / 2) / f, -(uv[:, 1] - h / 2) / f, -np.ones(len(uv))], 1)
    dirs = dirs_c @ R.T
    cam_pos = np.asarray(cam_pos, float)
    t = (np.asarray(z, float) - cam_pos[2]) / dirs[:, 2]
    return cam_pos[None] + t[:, None] * dirs


def _fixture_world(p):
    x, y, yaw = p
    c, s = math.cos(yaw), math.sin(yaw)
    L = FIXTURE_KP_LOCAL
    return np.stack([x + c * L[:, 0] - s * L[:, 1], y + s * L[:, 0] + c * L[:, 1], L[:, 2]], 1)


def fit_fixture_pose(obs, huber_px: float = 3.0, iters: int = 20, init=None):
    """Planar fixture pose (x, y, yaw) in the world from keypoint observations in one or more calibrated views.

    obs: list of dicts {uv [12,2], w [12] (0 = unused, e.g. visibility prob > 0.5), cam_pos [3], cam_xmat [9]
    (MuJoCo convention), fovy}. Returns (pose (x, y, yaw), rms reprojection px over weighted kps, n used) or None.
    Init: rays of the observed keypoints intersected with their planes (z = 115 / 22 mm), 2D Kabsch to the CAD
    layout; then Gauss-Newton with Huber weights on the reprojection error."""
    pts_w, pts_l = [], []
    for o in obs:
        m = np.asarray(o["w"]) > 0
        if m.sum() == 0:
            continue
        P = ray_to_plane(np.asarray(o["uv"])[m], o["cam_pos"], o["cam_xmat"], o["fovy"], FIXTURE_KP_LOCAL[m, 2])
        pts_w.append(P[:, :2]); pts_l.append(FIXTURE_KP_LOCAL[m, :2])
    if not pts_w or sum(len(p) for p in pts_w) < 3:
        return None
    if init is None:
        A, B = np.concatenate(pts_l), np.concatenate(pts_w)
        ca, cb = A.mean(0), B.mean(0)
        H = (A - ca).T @ (B - cb)
        yaw = math.atan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
        c, s = math.cos(yaw), math.sin(yaw)
        t = cb - np.array([[c, -s], [s, c]]) @ ca
        p = np.array([t[0], t[1], yaw])
    else:
        p = np.asarray(init, float).copy()

    def resid(p):
        Pw = _fixture_world(p)
        rs, ws = [], []
        for o in obs:
            m = np.asarray(o["w"]) > 0
            if m.sum() == 0:
                continue
            uv, _d = project_mj(Pw[m], o["cam_pos"], o["cam_xmat"], o["fovy"])
            rs.append((uv - np.asarray(o["uv"])[m]).ravel())
            ws.append(np.repeat(np.asarray(o["w"])[m], 2))
        return np.concatenate(rs), np.concatenate(ws)

    for _ in range(iters):
        r, w = resid(p)
        a = np.abs(r)
        hw = w * np.where(a <= huber_px, 1.0, huber_px / np.maximum(a, 1e-9))
        J = np.zeros((len(r), 3))
        for k, eps in enumerate((1e-4, 1e-4, 1e-4)):
            dp = np.zeros(3); dp[k] = eps
            J[:, k] = (resid(p + dp)[0] - r) / eps
        JtW = J.T * hw
        step = np.linalg.solve(JtW @ J + 1e-6 * np.eye(3), -JtW @ r)
        p = p + step
        if np.abs(step).max() < 1e-7:
            break
    r, w = resid(p)
    used = w > 0
    rms = float(np.sqrt((r[used] ** 2).mean())) if used.any() else float("nan")
    p[2] = (p[2] + math.pi) % (2 * math.pi) - math.pi
    return p, rms, int(used.sum() // 2)
