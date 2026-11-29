from __future__ import annotations
import json
import math
from pathlib import Path
import numpy as np
from .perception import POSES, Det, ViewDets
VIEWS = ('wrist', 'left', 'right')
_POSE = {'lying': 0, 'standing': 1, 'leaning': 2, 'on_edge': 3, 'seated': 4}

class ConvNeXtPerceiver:

    def __init__(self, weights_dir: Path, cfg: dict, device: str | None=None) -> None:
        import torch
        from safetensors.torch import load_file
        from .perception_convnext_net import ALL_PARTS, PerceptionNet
        from .scene import ALL_PARTS as OURS
        assert tuple(ALL_PARTS) == tuple(OURS), 'part order differs between the two perceivers'
        self.cfg = cfg
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        net = PerceptionNet(cfg.get('model', cfg), pretrained=False)
        sd = load_file(str(Path(weights_dir) / cfg.get('file', 'perception_convnext.safetensors')))
        net.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
        self.half = self.device == 'cuda'
        net = net.to(self.device).eval()
        if self.device == 'cuda':
            net = net.to(memory_format=torch.channels_last)
        self.net = net
        self.kp_thr = float(cfg.get('kp_vis_threshold', 0.5))
        self.part_thr = float(cfg.get('part_threshold', 0.3))

    def raw(self, cur: list[np.ndarray], goal: list[np.ndarray], views=VIEWS) -> dict:
        import torch
        from .perception_convnext_net import decode_kp, decode_obj
        c = torch.from_numpy(np.stack(cur)).to(self.device).permute(0, 3, 1, 2).float()
        g = torch.from_numpy(np.stack(goal)).to(self.device).permute(0, 3, 1, 2).float()
        vid = torch.tensor([VIEWS.index(v) for v in views], device=self.device)
        with torch.inference_mode():
            if self.device == 'cuda':
                c = c.contiguous(memory_format=torch.channels_last)
                g = g.contiguous(memory_format=torch.channels_last)
            with torch.autocast('cuda', dtype=torch.float16, enabled=self.half):
                out = self.net(c, g, vid)
            return {'cur_kp': decode_kp(out['cur_kp']), 'goal_kp': decode_kp(out['goal_kp']), 'cur_parts': decode_obj(out['cur_obj'], self.part_thr), 'goal_parts': decode_obj(out['goal_obj'], self.part_thr)}

    def _view(self, kp: dict, i: int, parts: list[dict]) -> ViewDets:
        uv = kp['uv'][i].float().cpu().numpy()
        vis = kp['vis'][i].float().cpu().numpy()
        fk = np.zeros((len(uv), 3))
        fk[:, :2] = uv
        fk[:, 2] = np.where(vis >= self.kp_thr, vis, 0.0)
        vd = ViewDets(fkp=fk)
        for p in parts:
            pid = p['part_id']
            from .scene import ALL_PARTS
            cls = ALL_PARTS.index(pid)
            pose = _POSE.get(p['pose'], 0)
            if p['seat_kind'] == 'held':
                pose = POSES.index('held')
            pp = np.zeros(len(POSES))
            pp[pose] = 1.0
            bolt = pid.startswith('bolt')
            anchor = np.array(p['head_uv'] if bolt and p['head_uv'] is not None else p['uv'], float)
            d = Det(cls, float(p['score']), anchor, tip=np.array(p['tip_uv'], float) if bolt and p['tip_uv'] else None, pose=pose, pose_p=pp, ang=None)
            d.seat_kind = p['seat_kind']
            d.active = float(p['active'])
            d.ang_rel = float(p['ang_rel']) if p['ang_k'] in (2, 6) else None
            d.ang_k = int(p['ang_k'])
            d.centre_uv = np.array(p['uv'], float)
            d.src = 'convnext'
            vd.parts.append(d)
        return vd

    def run_pairs(self, cur: list[np.ndarray], goal: list[np.ndarray], views=VIEWS) -> tuple[list[ViewDets], list[ViewDets]]:
        r = self.raw(cur, goal, views)
        cv = [self._view(r['cur_kp'], i, r['cur_parts'][i]) for i in range(len(views))]
        gv = [self._view(r['goal_kp'], i, r['goal_parts'][i]) for i in range(len(views))]
        return (cv, gv)

def camera_heading(cam) -> float:
    up = -cam.R[:, 1]
    hv = up[:2]
    if np.linalg.norm(hv) < 0.15:
        hv = cam.R[:2, 2]
    return math.atan2(hv[1], hv[0])

def image_ang(det: Det, cam, top_z: float) -> float | None:
    if getattr(det, 'ang_rel', None) is None or getattr(det, 'ang_k', 0) != 6:
        return None
    yaw = camera_heading(cam) + det.ang_rel
    p = cam.on_plane_z(getattr(det, 'centre_uv', det.uv), top_z)
    if p is None:
        return None
    a, b = cam.project(np.vstack([p, p + 0.02 * np.array([math.cos(yaw), math.sin(yaw), 0.0])]))
    return math.atan2(b[1] - a[1], b[0] - a[0])

def load_convnext(weights_dir: Path, cfg: dict | None=None, device: str | None=None) -> ConvNeXtPerceiver | None:
    weights_dir = Path(weights_dir)
    if cfg is None:
        p = weights_dir / 'config.json'
        cfg = json.loads(p.read_text()).get('convnext') if p.is_file() else None
    if not cfg or not (weights_dir / cfg.get('file', 'perception_convnext.safetensors')).is_file():
        return None
    return ConvNeXtPerceiver(weights_dir, cfg, device)
