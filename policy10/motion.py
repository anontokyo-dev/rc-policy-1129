"""Joint-target trajectories for the 20 Hz servo: trapezoid-timed joint moves and Cartesian lines,
kept under the 0.05 rad/step clamp and the 1.5 m/s TCP / elbow limit so the commanded target is
exactly what was planned (no clamping, no scaling), and under FLANGE_STEP of flange travel per step so the
flange stays well below the real arm's 0.6 m/s protective stop."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .kinematics import FLANGE_STEP, JOINT_HI, JOINT_LO, MAX_STEP, Kinematics

V_JOINT = 0.0495  # rad per step, just under the clamp
V_TCP_SAFE = 1.40  # m/s planning cap (simulator limit 1.5)
RAMP = 4  # steps of speed ramp at both ends of every move
V_LIN_MAX = FLANGE_STEP / 0.05  # m/s: Cartesian lines never ask for more than the flange budget


# Published UR12e cabinet gains, torque limits, and 100 ms servoj target filter.
# The predictor uses only public joint encoders and our own outgoing commands.
_SERVO_DT = .005
_KP = np.array([2000., 2000., 2000., 500., 500., 500.])
_KV = np.array([237., 232., 105., 13., 11., 10.])
_TORQUE = np.array([330., 330., 150., 54., 54., 54.])
_FILTER_RETAIN = .95 ** 10
_MODEL_SPEED_LIMIT = .515  # .020 m/s allowance inside the .535 prediction budget


class ServoLookahead:
    """One chunk of free-space prediction, initialized with measured joint state.

    Ten 5 ms PD updates include velocity feedforward and changing tool0 Jacobians.
    A second 50 ms with a stationary target tests a following deceleration. Mass
    is frozen per tick, the gripper is rigid, and contact forces are unknown.
    """
    def __init__(self, kin, measured, velocity, filtered, *, hardware=False):
        self.kin = kin
        self.q = measured.copy()
        self.vel = velocity.copy()
        self.filtered = filtered.copy()
        self.hardware = hardware
        self.limit = .44 if hardware else _MODEL_SPEED_LIMIT

    def _tick(self, q, vel, filtered, target, desired_vel, response, mass):
        peak_sq = 0.
        for _ in range(10):
            filtered = .95 * filtered + .05 * target
            # Implicit velocity damping, as in the cabinet's implicitfast integrator.
            drive = _KP * (filtered - q) + _KV * (desired_vel - vel)
            dv = response @ drive
            torque = drive - _KV * dv
            if np.any(np.abs(torque) > _TORQUE):
                # Saturated joints have no local derivative of actuator force.
                saturated = np.abs(torque) > _TORQUE
                damping = np.where(saturated, 0., _KV)
                force = np.where(saturated, np.clip(torque, -_TORQUE, _TORQUE), drive)
                dv = np.linalg.solve(mass + np.diag(_SERVO_DT * damping), _SERVO_DT * force)
            vel = vel + dv
            speed = self.kin.flange_velocity(q, vel)
            peak_sq = max(peak_sq, float(speed @ speed))
            q = q + _SERVO_DT * vel
        return (q, vel, filtered), peak_sq

    def guard(self, target, delta):
        """Return an accepted increment and whether slowing it requires a new encoder sample."""
        initial_speed = self.kin.flange_velocity(self.q, self.vel)
        initial_peak = float(initial_speed @ initial_speed)
        mass = self.kin.nominal_mass(self.q)
        response = _SERVO_DT * np.linalg.inv(mass + np.diag(_SERVO_DT * _KV))
        max_factor = 1.
        if self.hardware and np.any(delta):
            # Reserve extra headroom for an uncalibrated drive. Sample the
            # commanded screw path as well as predicting measured motion below.
            points = [self.kin.flange(target + k * .1 * delta) for k in range(11)]
            travel = 10 * np.linalg.norm(np.diff(points, axis=0), axis=1).max()
            if travel > .018:
                max_factor = .999 * .018 / travel
        factors = (0.,) if initial_peak > self.limit ** 2 else (1., .92, .80, .65, .45, .20, 0.)
        for factor in factors:
            candidate = factor * max_factor * delta
            end = target + candidate
            state, peak = self._tick(self.q, self.vel, self.filtered, end, candidate / .05, response, mass)
            _, stop_peak = self._tick(*state, end, np.zeros(6), response, mass)
            worst = max(initial_peak, peak, stop_peak)
            if worst <= self.limit ** 2 or not np.any(delta):
                break
        # If every moving candidate exceeds the budget, hold the target and
        # re-observe. Existing momentum cannot be removed instantaneously.
        self.q, self.vel, self.filtered = state
        return candidate, factor * max_factor != 1. and bool(np.any(delta))


@dataclass
class Step:
    q: np.ndarray  # absolute joint target after this step
    grip: float  # gripper command for this step
    tag: str = ""


@dataclass
class Plan:
    """A queue of steps. `barrier` marks indices after which a fresh observation is wanted."""
    steps: list[Step] = field(default_factory=list)
    barriers: set[int] = field(default_factory=set)

    def end_q(self, default: np.ndarray) -> np.ndarray:
        return self.steps[-1].q.copy() if self.steps else np.array(default, float)

    def end_grip(self, default: float) -> float:
        return self.steps[-1].grip if self.steps else default

    def extend(self, qs, grip, tag: str = "") -> None:
        for q in qs:
            self.steps.append(Step(np.array(q, float), float(grip), tag))

    def hold(self, n: int, grip: float | None = None, tag: str = "hold", default_q=None, default_grip=1.0) -> None:
        q = self.end_q(default_q)
        g = self.end_grip(default_grip) if grip is None else grip
        for _ in range(n):
            self.steps.append(Step(q.copy(), float(g), tag))

    def grip_ramp(self, g_to: float, n: int, tag: str = "grip", default_q=None, default_grip=1.0) -> None:
        q = self.end_q(default_q)
        g0 = self.end_grip(default_grip)
        for k in range(1, n + 1):
            self.steps.append(Step(q.copy(), g0 + (g_to - g0) * k / n, tag))

    def barrier(self) -> None:
        if self.steps:
            self.barriers.add(len(self.steps) - 1)


def _profile(n: int, ramp: int) -> np.ndarray:
    """Cumulative path parameter s_1..s_n (s_n = 1) of a trapezoid speed profile with `ramp` steps up/down."""
    ramp = max(1, min(ramp, n // 2 if n >= 2 else 1))
    v = np.array([min(1.0, (k + 0.5) / ramp, (n - k - 0.5) / ramp) for k in range(n)])
    s = np.cumsum(v)
    return s / s[-1]


def _peak_step(n: int, ramp: int) -> float:
    s = _profile(n, ramp)
    return float(np.max(np.diff(np.concatenate([[0.0], s]))))


def joint_move(kin: Kinematics, q0, q1, *, v_joint: float = V_JOINT, ramp: int = RAMP, v_tcp: float = V_TCP_SAFE,
               min_steps: int = 1) -> list[np.ndarray]:
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    if not (np.all(np.isfinite(q0)) and np.all(np.isfinite(q1))):
        return []
    d = float(np.max(np.abs(q1 - q0)))
    if d < 1e-9:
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
    """Largest flange travel (m) of one step along q0 -> qs."""
    prev = kin.flange(q0)
    worst = 0.0
    for q in qs:
        f = kin.flange(q)
        worst = max(worst, float(np.linalg.norm(f - prev)))
        prev = f
    return worst


def limit_flange(kin: Kinematics, q0, qs, step: float = FLANGE_STEP) -> list[np.ndarray]:
    """Split every step whose flange travel is over `step` into equal joint-space parts."""
    out: list[np.ndarray] = []
    prev_q = np.asarray(q0, float)
    prev_f = kin.flange(prev_q)
    for q in qs:
        q = np.asarray(q, float)
        f = kin.flange(q)
        k = max(1, int(math.ceil(float(np.linalg.norm(f - prev_f)) / step)))
        for j in range(1, k + 1):
            out.append(prev_q + (q - prev_q) * (j / k))
        prev_q, prev_f = q, f
    return out


def _speed_ok(kin: Kinematics, q0, qs, v_tcp: float) -> bool:
    prev = q0
    for q in qs:
        dq = q - prev
        if kin.speed_scale(q, dq * (1.5 / v_tcp)) < 1.0:
            return False
        prev = q
    return True


def cart_line(kin: Kinematics, q0, p1, R1=None, *, v_lin: float = 0.5, ramp: int = RAMP, axis_only=None,
              min_steps: int = 2, v_joint: float = V_JOINT) -> tuple[list[np.ndarray], bool]:
    """Straight TCP line (base frame) from FK(q0) to p1, orientation slerped to R1 (or approach axis to
    `axis_only`). Returns (joint targets, ok)."""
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
        qs, q, ok = [], q0.copy(), True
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
        if worst > 0.5:  # an IK branch flip: no denser sampling fixes that
            return [], False
        fl = flange_peak(kin, q0, qs)
        if worst <= v_joint and fl <= FLANGE_STEP and _speed_ok(kin, q0, qs, V_TCP_SAFE):
            return qs, ok
        n = min(900, int(n * min(2.0, max(1.2, worst / v_joint, fl / FLANGE_STEP))) + 1)
    return qs, False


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
    if th < 1e-9:
        return b
    return (math.sin((1 - t) * th) * a + math.sin(t * th) * b) / math.sin(th)


def rot_from_axes(x=None, y=None, z=None) -> np.ndarray:
    """Right-handed rotation from two given (approximately orthogonal) axes; the third is derived."""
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
        raise ValueError("need two axes")
    return np.column_stack([x, y, z])


def clip_limits(q) -> np.ndarray:
    return np.clip(q, JOINT_LO, JOINT_HI)


__all__ = ["Plan", "Step", "joint_move", "cart_line", "limit_flange", "flange_peak", "rot_from_axes", "MAX_STEP"]
