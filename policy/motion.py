from __future__ import annotations
import math
from dataclasses import dataclass, field
import numpy as np
from .kinematics import FLANGE_STEP, JOINT_HI, JOINT_LO, MAX_STEP, Kinematics
V_JOINT = 0.0495
V_TCP_SAFE = 1.4
RAMP = 4
V_LIN_MAX = FLANGE_STEP / 0.05

@dataclass
class Step:
    q: np.ndarray
    grip: float
    tag: str = ''

@dataclass
class Plan:
    steps: list[Step] = field(default_factory=list)
    barriers: set[int] = field(default_factory=set)

    def end_q(self, default: np.ndarray) -> np.ndarray:
        return self.steps[-1].q.copy() if self.steps else np.array(default, float)

    def end_grip(self, default: float) -> float:
        return self.steps[-1].grip if self.steps else default

    def extend(self, qs, grip, tag: str='') -> None:
        for q in qs:
            self.steps.append(Step(np.array(q, float), float(grip), tag))

    def hold(self, n: int, grip: float | None=None, tag: str='hold', default_q=None, default_grip=1.0) -> None:
        q = self.end_q(default_q)
        g = self.end_grip(default_grip) if grip is None else grip
        for _ in range(n):
            self.steps.append(Step(q.copy(), float(g), tag))

    def grip_ramp(self, g_to: float, n: int, tag: str='grip', default_q=None, default_grip=1.0) -> None:
        q = self.end_q(default_q)
        g0 = self.end_grip(default_grip)
        for k in range(1, n + 1):
            self.steps.append(Step(q.copy(), g0 + (g_to - g0) * k / n, tag))

    def barrier(self) -> None:
        if self.steps:
            self.barriers.add(len(self.steps) - 1)

def _profile(n: int, ramp: int) -> np.ndarray:
    ramp = max(1, min(ramp, n // 2 if n >= 2 else 1))
    v = np.array([min(1.0, (k + 0.5) / ramp, (n - k - 0.5) / ramp) for k in range(n)])
    s = np.cumsum(v)
    return s / s[-1]

def _peak_step(n: int, ramp: int) -> float:
    s = _profile(n, ramp)
    return float(np.max(np.diff(np.concatenate([[0.0], s]))))

def joint_move(kin: Kinematics, q0, q1, *, v_joint: float=V_JOINT, ramp: int=RAMP, v_tcp: float=V_TCP_SAFE, min_steps: int=1) -> list[np.ndarray]:
    q0, q1 = (np.asarray(q0, float), np.asarray(q1, float))
    if not (np.all(np.isfinite(q0)) and np.all(np.isfinite(q1))):
        return []
    d = float(np.max(np.abs(q1 - q0)))
    if d < 1e-09:
        return []
    n = max(min_steps, int(math.ceil(d / v_joint)) + 1)
    for _ in range(60):
        while _peak_step(n, ramp) * d > v_joint and n < 4000:
            n += 1
        s = _profile(n, ramp)
        qs = [q0 + (q1 - q0) * si for si in s]
        if n >= 4000:
            return qs
        worst = flange_peak(kin, q0, qs)
        if worst > FLANGE_STEP:
            n = max(n + 1, int(math.ceil(n * worst / FLANGE_STEP)))
            continue
        if _speed_ok(kin, q0, qs, v_tcp):
            return qs
        n = int(n * 1.15) + 1
    return qs

def flange_peak(kin: Kinematics, q0, qs) -> float:
    prev = kin.flange(q0)
    worst = 0.0
    for q in qs:
        f = kin.flange(q)
        worst = max(worst, float(np.linalg.norm(f - prev)))
        prev = f
    return worst

def limit_flange(kin: Kinematics, q0, qs, step: float=FLANGE_STEP) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    prev_q = np.asarray(q0, float)
    prev_f = kin.flange(prev_q)
    for q in qs:
        q = np.asarray(q, float)
        f = kin.flange(q)
        k = max(1, int(math.ceil(float(np.linalg.norm(f - prev_f)) / step)))
        for j in range(1, k + 1):
            out.append(prev_q + (q - prev_q) * (j / k))
        prev_q, prev_f = (q, f)
    return out

def _speed_ok(kin: Kinematics, q0, qs, v_tcp: float) -> bool:
    prev = q0
    for q in qs:
        dq = q - prev
        if kin.speed_scale(q, dq * (1.5 / v_tcp)) < 1.0:
            return False
        prev = q
    return True

def cart_line(kin: Kinematics, q0, p1, R1=None, *, v_lin: float=0.5, ramp: int=RAMP, axis_only=None, min_steps: int=2, v_joint: float=V_JOINT) -> tuple[list[np.ndarray], bool]:
    q0 = np.asarray(q0, float)
    v_lin = min(v_lin, V_LIN_MAX)
    p0, R0 = kin.tcp(q0)
    p1 = np.asarray(p1, float)
    dist = float(np.linalg.norm(p1 - p0))
    ang = 0.0
    if R1 is not None:
        ang = _angle(R0.T @ R1)
    n = max(min_steps, int(math.ceil(max(dist / (v_lin * 0.05), ang / 0.06))) + 2)
    qs: list[np.ndarray] = []
    for _attempt in range(5):
        s = _profile(n, ramp)
        qs, q, ok = ([], q0.copy(), True)
        for si in s:
            p = p0 + (p1 - p0) * si
            R = _slerp(R0, R1, si) if R1 is not None else None
            ax = None
            if axis_only is not None:
                z0 = R0[:, 2]
                ax = _slerp_vec(z0, np.asarray(axis_only, float), si)
            q, conv = kin.ik(p, R, q, iters=60, axis_only=ax)
            if not conv:
                ok = False
            qs.append(q.copy())
        steps = np.abs(np.diff(np.vstack([q0] + qs), axis=0))
        worst = float(steps.max())
        if worst > 0.5:
            return ([], False)
        fl = flange_peak(kin, q0, qs)
        if worst <= v_joint and fl <= FLANGE_STEP and _speed_ok(kin, q0, qs, V_TCP_SAFE):
            return (qs, ok)
        n = min(900, int(n * min(2.0, max(1.2, worst / v_joint, fl / FLANGE_STEP))) + 1)
    return (qs, False)

def _angle(R: np.ndarray) -> float:
    return math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2)))

def _slerp(R0: np.ndarray, R1: np.ndarray, t: float) -> np.ndarray:
    from .kinematics import _rotvec
    rv = _rotvec(R0.T @ R1) * t
    return R0 @ _expm(rv)

def _expm(rv: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(rv))
    if th < 1e-12:
        return np.eye(3)
    k = rv / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K

def _slerp_vec(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    c = float(np.clip(a @ b, -1, 1))
    th = math.acos(c)
    if th < 1e-09:
        return b
    return (math.sin((1 - t) * th) * a + math.sin(t * th) * b) / math.sin(th)

def rot_from_axes(x=None, y=None, z=None) -> np.ndarray:
    if z is not None and y is not None:
        z = np.asarray(z, float) / np.linalg.norm(z)
        y = np.asarray(y, float) - np.dot(y, z) * z
        y /= np.linalg.norm(y)
        x = np.cross(y, z)
    elif z is not None and x is not None:
        z = np.asarray(z, float) / np.linalg.norm(z)
        x = np.asarray(x, float) - np.dot(x, z) * z
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
    elif x is not None and y is not None:
        x = np.asarray(x, float) / np.linalg.norm(x)
        y = np.asarray(y, float) - np.dot(y, x) * x
        y /= np.linalg.norm(y)
        z = np.cross(x, y)
    else:
        raise ValueError('need two axes')
    return np.column_stack([x, y, z])

def clip_limits(q) -> np.ndarray:
    return np.clip(q, JOINT_LO, JOINT_HI)
__all__ = ['Plan', 'Step', 'joint_move', 'cart_line', 'limit_flange', 'flange_peak', 'rot_from_axes', 'MAX_STEP']
