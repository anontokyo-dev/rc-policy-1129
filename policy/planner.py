from __future__ import annotations
import json
import math
from dataclasses import dataclass, field
from typing import Callable
import numpy as np
from .kinematics import BASE_Z, FLANGE_STEP, HOME_Q, Kinematics, wrap_to
from .motion import Plan, Step, _slerp, cart_line, joint_move, rot_from_axes
from .scene import BLOCK_TOP, FIXTURE, DATA, KIT, TRAY_FLOOR, TRAY_WALL_TOP, FixturePose, GoalEst, PartEst, SceneEst, bolt_dims, footprint, footprint_half, seats_for, wrap_pi, yaw_of
W = np.array([0.0, 0.0, BASE_Z])
FIXTURE_BLOCK_X0 = FIXTURE['block']['x'][0] * 0.001
GRIP_TABLE = json.loads((DATA / 'gripper_table.json').read_text())
_CMD = np.array([r['cmd'] for r in GRIP_TABLE])[::-1]
_GAP = np.array([r['gap'] for r in GRIP_TABLE])[::-1]
_ZFAR = np.array([r['z_far'] for r in GRIP_TABLE])[::-1]
_OBS = np.array([r['obs'] for r in GRIP_TABLE])[::-1]
HOVER = 0.09
CLOSE_STEPS = 6
SETTLE_STEPS = 5
WAIT_TOL = 0.0012
WAIT_TOL_GRASP = 0.0025
LEAN_FACE_CLEAR = 0.007
LAY_CLEAR = 0.085
LAY_MIN_REACH = 0.45
M30_TIP_DZ = 0.003
CREEP = {'bolt_m30x100': 0.0014}
MAX_PREP = 2
WASHER_TIP_Z = 0.0016
WASHER_TIP_Z_THIN = 0.0007
WASHER_TIP_MIN = -0.0015
EMPTY_CLOSED = 0.073
WAIT_MAX = 14
WAIT_CHUNK = 2
TD_SEED = np.array([-3.409, -2.132, -2.068, -0.512, 1.571, 0.615])
HZ_SEED = np.array([-2.358, -2.342, -1.931, -2.01, 0.784, 3.534])
GUARD_SCALE = 0.25

def gap_for_cmd(cmd: float) -> float:
    return float(np.interp(cmd, _CMD, _GAP))

def cmd_for_gap(gap: float) -> float:
    return float(np.clip(np.interp(gap, _GAP, _CMD), 0.0, 1.0))

def zfar_for_gap(gap: float) -> float:
    return float(np.interp(gap, _GAP, _ZFAR))

def obs_for_gap(gap: float) -> float:
    return float(np.interp(gap, _GAP, _OBS))

def topdown(yaw_x: float) -> np.ndarray:
    return rot_from_axes(x=[math.cos(yaw_x), math.sin(yaw_x), 0.0], z=[0.0, 0.0, -1.0])

def topdown_y(yaw_y: float) -> np.ndarray:
    return rot_from_axes(y=[math.cos(yaw_y), math.sin(yaw_y), 0.0], z=[0.0, 0.0, -1.0])

def horizontal(approach_yaw: float) -> np.ndarray:
    return rot_from_axes(x=[0.0, 0.0, -1.0], z=[math.cos(approach_yaw), math.sin(approach_yaw), 0.0])

def _bolt_R(axis: np.ndarray) -> np.ndarray:
    x = axis / np.linalg.norm(axis)
    ref = np.array([0, 0, 1.0]) if abs(x[2]) < 0.9 else np.array([1.0, 0, 0])
    y = np.cross(ref, x)
    y /= np.linalg.norm(y)
    return np.column_stack([x, y, np.cross(x, y)])

def _axis_R(z: np.ndarray, yaw: float=0.0) -> np.ndarray:
    z = z / np.linalg.norm(z)
    ref = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    if abs(ref @ z) > 0.95:
        ref = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    x = ref - np.dot(ref, z) * z
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])

@dataclass
class Grasp:
    R: np.ndarray
    p: np.ndarray
    gap: float
    open_gap: float
    part_rel_R: np.ndarray = field(default_factory=lambda: np.eye(3))
    part_rel_p: np.ndarray = field(default_factory=lambda: np.zeros(3))
    style: str = ''

    def tcp_for_part(self, R_part: np.ndarray, p_part: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        R = R_part @ self.part_rel_R.T
        return (R, p_part - R @ self.part_rel_p)

    def part_for_tcp(self, R: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (R @ self.part_rel_R, p + R @ self.part_rel_p)

def make_grasp(R, p, gap, open_gap, part_R, part_p, style='') -> Grasp:
    g = Grasp(R, np.asarray(p, float), gap, open_gap, style=style)
    g.part_rel_R = R.T @ part_R
    g.part_rel_p = R.T @ (np.asarray(part_p, float) - g.p)
    return g

class Executor:
    MAX_RETRIES = 2

    def __init__(self, kin: Kinematics, perceive: Callable, log: Callable | None=None) -> None:
        self.kin = kin
        self.perceive = perceive
        self.log = log or (lambda *a: None)
        self.plan = Plan()
        self.cursor = 0
        self.state = 'start'
        self.scene: SceneEst | None = None
        self.goal_i = 0
        self.order: list[GoalEst] = []
        self.grasp: Grasp | None = None
        self.retries = 0
        self.held_part: str = ''
        self.pending: list[str] = []
        self.done = False
        self.last_q = HOME_Q.copy()
        self.last_g = 1.0
        self._waited = 0
        self.prep_tries = 0
        self.mode = ''
        self.safety_cuts = 0
        self.ik_unsafe = False
        self._ins_off = None

    def next_chunk(self, obs: dict, target: np.ndarray, max_len: int=16) -> list[Step]:
        if self.cursor >= len(self.plan.steps):
            self.plan = Plan()
            self.cursor = 0
            self.last_q = np.array(target, float)
            guard = 0
            while not self.plan.steps and guard < 6:
                self._advance(obs)
                guard += 1
            if not self.plan.steps:
                self.hold_q(self.last_q, self.last_g, 4)
            self._safety_pass(self.last_q, self.last_g)
        out = []
        while self.cursor < len(self.plan.steps) and len(out) < max_len:
            st = self.plan.steps[self.cursor]
            if st.tag == 'WAIT':
                if out:
                    break
                q_meas = np.asarray(obs['proprio']['joint_pos'], float)
                err = float(np.max(np.abs(q_meas - st.q)))
                if err <= getattr(st, 'tol', WAIT_TOL) or self._waited >= WAIT_MAX:
                    self._waited = 0
                    self.cursor += 1
                    continue
                self._waited += WAIT_CHUNK
                return [Step(st.q.copy(), st.grip, 'wait') for _ in range(WAIT_CHUNK)]
            out.append(st)
            self.cursor += 1
            if self.cursor - 1 in self.plan.barriers:
                break
        if out:
            self.last_q = out[-1].q.copy()
            self.last_g = out[-1].grip
        return out

    def _safety_pass(self, q_start, g_start) -> None:
        kin = self.kin
        steps, barriers = (self.plan.steps, self.plan.barriers)
        out: list[Step] = []
        nb: set[int] = set()
        prev_q = np.asarray(q_start, float)
        prev_g = float(g_start)
        prev_f = kin.flange(prev_q)
        prev_bad = kin.safety_violation(prev_q, GUARD_SCALE) is not None
        cut = None
        for i, st in enumerate(steps):
            q = np.asarray(st.q, float)
            moved = float(np.max(np.abs(q - prev_q))) > 1e-09
            if moved:
                bad = kin.safety_violation(q, GUARD_SCALE)
                if bad is not None and (not prev_bad):
                    cut = (i, st.tag, bad)
                    break
                prev_bad = bad is not None
                f = kin.flange(q)
                k = max(1, int(math.ceil(float(np.linalg.norm(f - prev_f)) / FLANGE_STEP)))
                tag = st.tag if st.tag != 'WAIT' else 'pre_wait'
                for j in range(1, k):
                    a = j / k
                    out.append(Step(prev_q + (q - prev_q) * a, prev_g + (st.grip - prev_g) * a, tag))
                prev_f = f
            out.append(st)
            if i in barriers:
                nb.add(len(out) - 1)
            prev_q, prev_g = (q, float(st.grip))
        if cut is not None:
            self.log(f"[safety] plan cut at step {cut[0]}/{len(steps)} ('{cut[1]}'): {cut[2]}")
            self.safety_cuts += 1
            for _ in range(2):
                out.append(Step(prev_q.copy(), prev_g, 'safety_hold'))
            nb.add(len(out) - 1)
        self.plan.steps = out
        self.plan.barriers = nb

    def _box_ok(self, qs, scale: float=1.0) -> bool:
        return all((self.kin.safety_violation(q, scale) is None for q in qs))

    def _clear(self, qs) -> bool:
        return all((self._config_ok(q, table_tol=-0.01) for q in qs[1:-1:2]))

    def _safe_joint_path(self, q0, q1) -> list[np.ndarray]:
        q0, q1 = (np.asarray(q0, float), np.asarray(q1, float))
        qs = joint_move(self.kin, q0, q1)
        if not qs or self._box_ok(qs, 0.6):
            return qs
        p0, R0 = self.kin.tcp(q0)
        p1, R1 = self.kin.tcp(q1)
        ql, _ok = cart_line(self.kin, q0, p1, R1)
        if ql and float(np.max(np.abs(ql[-1] - q1))) < 0.05:
            ql = ql + joint_move(self.kin, ql[-1], q1)
            if self._box_ok(ql, 0.6) and self._clear(ql):
                self.log('[safety] joint move leaves the box: straight line instead')
                return ql
        Rm = _slerp(R0, R1, 0.5)
        for shrink, dz in ((0.92, 0.04), (0.85, 0.08), (0.78, 0.12), (0.7, 0.18)):
            pm = 0.5 * (p0 + p1)
            pm[:2] *= shrink
            pm[2] = max(p0[2], p1[2], pm[2]) + dz
            qm, okm = self.kin.ik(pm, Rm, 0.5 * (q0 + q1), iters=200)
            if not okm:
                continue
            qm = wrap_to(qm, q0)
            if self.kin.safety_violation(qm) is not None:
                continue
            qa = joint_move(self.kin, q0, qm)
            qb = joint_move(self.kin, qm, q1)
            if self._box_ok(qa + qb, 0.6) and self._clear(qa + qb):
                self.log(f'[safety] joint move leaves the box: via a waypoint ({shrink:.2f}, +{dz:.2f} m)')
                return qa + qb
        self.log('[safety] joint move leaves the box and no safe detour was found')
        return qs

    def wait_converged(self, q, g, tol: float | None=None):
        st = Step(np.array(q, float), float(g), 'WAIT')
        st.tol = WAIT_TOL if tol is None else tol
        self.plan.steps.append(st)

    def hold_q(self, q, g, n, tag='hold'):
        for _ in range(n):
            self.plan.steps.append(Step(np.array(q, float), float(g), tag))

    def ik(self, p_world, R, seeds) -> tuple[np.ndarray, bool]:
        best, best_cost = (None, np.inf)
        ref = seeds[0]
        unsafe = None
        seeds = list(seeds)
        extra = [_with_w3(s_, s_) + np.array([0, 0, 0, 0, 0, dw]) for s_ in seeds[:1] for dw in (math.pi, -math.pi)]
        for k, s in enumerate(seeds + extra):
            if k >= len(seeds) and best is not None:
                break
            q, ok = self.kin.ik(np.asarray(p_world, float) - W, R, s, iters=300)
            q = wrap_to(q, ref)
            if not ok:
                continue
            low, _ = self.kin.min_clearance_z(q)
            if low + BASE_Z < 0.01:
                continue
            if self.kin.safety_violation(q) is not None:
                unsafe = q
                continue
            cost = float(np.abs(q - ref).max())
            if cost < best_cost:
                best, best_cost = (q, cost)
        self.ik_unsafe = best is None and unsafe is not None
        if best is None and unsafe is not None:
            return (unsafe, False)
        if best is None:
            q, ok = self.kin.ik(np.asarray(p_world, float) - W, R, seeds[0], iters=500)
            return (wrap_to(q, ref), False)
        return (best, True)

    def tcp_world(self, q) -> tuple[np.ndarray, np.ndarray]:
        p, R = self.kin.tcp(q)
        return (p + W, R)

    def line(self, q0, p1_world, R1, grip, *, v=0.5, tag='line', grip_to=None) -> np.ndarray:
        qs, ok = cart_line(self.kin, q0, np.asarray(p1_world, float) - W, R1, v_lin=v)
        if not qs:
            self.log(f"[plan] cartesian line '{tag}' discontinuous; joint move instead")
            q1, ok1 = self.ik(p1_world, R1, [q0]) if R1 is not None else (np.asarray(q0, float), False)
            qs = joint_move(self.kin, q0, q1)
        n = len(qs)
        for i, q in enumerate(qs):
            g = grip if grip_to is None else grip + (grip_to - grip) * min(1.0, (i + 1) / max(1, min(n, 5)))
            self.plan.steps.append(Step(q, g, tag))
        if not ok:
            self.log(f"[plan] cartesian line '{tag}' not fully converged")
        return qs[-1] if qs else np.asarray(q0, float)

    def move(self, q0, q1, g0, g1=None, tag='move') -> np.ndarray:
        qs = self._safe_joint_path(q0, q1)
        n = len(qs)
        g1 = g0 if g1 is None else g1
        for i, q in enumerate(qs):
            g = g0 + (g1 - g0) * min(1.0, (i + 1) / max(1, min(n, 6)))
            self.plan.steps.append(Step(q, g, tag))
        return np.asarray(q1, float)

    def grip_ramp(self, q, g0, g1, n, tag='grip'):
        for k in range(1, n + 1):
            self.plan.steps.append(Step(np.array(q, float), g0 + (g1 - g0) * k / n, tag))

    def end_q(self) -> np.ndarray:
        return self.plan.steps[-1].q.copy() if self.plan.steps else self.last_q.copy()

    def end_g(self) -> float:
        return self.plan.steps[-1].grip if self.plan.steps else self.last_g

    def lift_to(self, z_world: float, v=0.5, grip=None) -> np.ndarray:
        q0 = self.end_q()
        p, R = self.tcp_world(q0)
        if p[2] >= z_world - 0.001:
            return q0
        return self.line(q0, [p[0], p[1], z_world], R, self.end_g() if grip is None else grip, v=v, tag='lift')

    def transfer(self, q_goal, g_goal, *, z_safe=None, tag='transfer') -> np.ndarray:
        q0 = self.end_q()
        g0 = self.end_g()
        q_goal = np.asarray(q_goal, float)
        gaps = None if self.held_part else (gap_for_cmd(g0), gap_for_cmd(g_goal))
        if self._path_ok(q0, q_goal, gaps=gaps):
            return self.move(q0, q_goal, g0, g_goal, tag)
        p0, R0 = self.tcp_world(q0)
        p1, R1 = self.tcp_world(q_goal)
        for dz in (0.05, 0.1, 0.16, 0.24, 0.32):
            za = max(p0[2], p1[2]) + dz
            qa, oka = self.ik(np.array([p0[0], p0[1], za]), R0, [q0])
            qb, okb = self.ik(np.array([p1[0], p1[1], za]), R1, [q_goal, qa])
            if not (oka and okb):
                continue
            if self._path_ok(q0, qa, step=0.08, gaps=gaps) and self._path_ok(qa, qb, gaps=gaps) and self._path_ok(qb, q_goal, step=0.08, gaps=gaps):
                q = self.line(q0, [p0[0], p0[1], za], R0, g0, v=0.5, tag=tag + '_up')
                q = self.move(q, qb, g0, g_goal, tag)
                return self.line(q, p1, R1, g_goal, v=0.45, tag=tag + '_down')
        q = self._via_home(q0, q_goal, g0, g_goal, gaps, tag)
        if q is not None:
            return q
        for dz in (0.32, 0.24, 0.16, 0.1):
            za = max(p0[2], p1[2]) + dz
            qa, oka = self.ik(np.array([p0[0], p0[1], za]), R0, [q0])
            qb, okb = self.ik(np.array([p1[0], p1[1], za]), R1, [q_goal, qa])
            if oka and okb:
                self.log(f"[plan] transfer '{tag}': no fully clear path; going over at +{dz:.2f} m")
                q = self.line(q0, [p0[0], p0[1], za], R0, g0, v=0.5, tag=tag + '_up')
                q = self.move(q, qb, g0, g_goal, tag)
                return self.line(q, p1, R1, g_goal, v=0.45, tag=tag + '_down')
        self.log(f"[plan] transfer '{tag}': no clear path found; moving directly")
        return self.move(q0, q_goal, g0, g_goal, tag)

    def _safe_offset_line(self, q, offsets, grip, *, v=0.4, tag='retreat') -> np.ndarray:
        p, R = self.tcp_world(q)
        for off in offsets:
            _qe, ok = self.ik(p + off, R, [q])
            if ok:
                if off is not offsets[0]:
                    self.log(f"[safety] '{tag}' re-aimed inside the box")
                return self.line(q, p + off, R, grip, v=v, tag=tag)
        return self.line(q, p + offsets[-1], R, grip, v=v, tag=tag)

    def _via_home(self, q0, q_goal, g0, g_goal, gaps, tag) -> np.ndarray | None:
        p0, R0 = self.tcp_world(q0)
        p1, R1 = self.tcp_world(q_goal)
        qa, up = (np.asarray(q0, float), None)
        for dz in (0.08, 0.05, 0.03):
            q_up, ok = self.ik(p0 + np.array([0, 0, dz]), R0, [q0])
            if ok and self._path_ok(q0, q_up, step=0.08, gaps=gaps):
                qa, up = (q_up, p0 + np.array([0, 0, dz]))
                break
        if not self._path_ok(qa, HOME_Q, gaps=gaps):
            return None
        for dz in (0.16, 0.1, 0.06):
            qb, okb = self.ik(p1 + np.array([0, 0, dz]), R1, [q_goal, HOME_Q])
            if not okb:
                continue
            if self._path_ok(HOME_Q, qb, gaps=gaps) and self._path_ok(qb, q_goal, step=0.08, gaps=gaps):
                self.log(f"[plan] transfer '{tag}': via HOME")
                q = self.line(q0, up, R0, g0, v=0.3, tag=tag + '_up') if up is not None else qa
                q = self.move(q, HOME_Q, g0, g0, tag)
                q = self.move(q, qb, g0, g_goal, tag)
                return self.line(q, p1, R1, g_goal, v=0.3, tag=tag + '_down')
        return None

    def _path_ok(self, q0, q1, n: int | None=None, step: float=0.03, gaps=None) -> bool:
        q0, q1 = (np.asarray(q0, float), np.asarray(q1, float))
        if n is None:
            n = int(np.clip(np.max(np.abs(q1 - q0)) / step, 3, 80))
        for t in np.linspace(0.0, 1.0, n + 2)[1:-1]:
            if not self._config_ok(q0 + (q1 - q0) * t, table_tol=0.0 if 0.15 < t < 0.85 else -0.01, gaps=gaps):
                return False
        return True

    def _config_ok(self, q, margin: float=0.012, table_tol: float=0.0, gaps=None) -> bool:
        p, R = self.tcp_world(q)
        pts = [p + R @ v for v in self._tool_points(gaps)]
        frames = self.kin.geom_frames(q)
        for name in ('wrist_1_collision', 'wrist_2_collision', 'wrist_3_collision', 'forearm_collision'):
            c, Rg = frames[name]
            c = c + W
            r = 0.05
            pts += [c + np.array([0, 0, -r])]
        fx = self.scene.fixture if self.scene is not None else FixturePose()
        hx, hy = footprint_half()
        for pt in pts:
            if pt[2] < 0.004 + table_tol:
                return False
            lx, ly = fx.to_local(pt[:2])
            if abs(lx) < hx + margin and abs(ly) < hy + margin and (pt[2] < BLOCK_TOP + margin):
                bx0 = FIXTURE_BLOCK_X0
                if lx < bx0 - margin and pt[2] > TRAY_WALL_TOP + margin:
                    continue
                return False
        return True

    def _tool_points(self, gaps=None) -> list[np.ndarray]:
        g = self.grasp
        held = g is not None and self.held_part
        pts = []
        for gap in (g.gap,) if held else (0.13, *(gaps or ())):
            zf = zfar_for_gap(gap)
            half = 0.5 * gap + 0.0075
            pts += [np.array([sx, sy, zf]) for sx in (-0.0135, 0.0135) for sy in (-half, half)]
            pts += [np.array([sx, sy, zf - 0.025]) for sx in (-0.0135, 0.0135) for sy in (-half, half)]
        pts += [np.array([sx, sy, 0.03]) for sx in (-0.02, 0.02) for sy in (-0.085, 0.085)]
        pts += [np.array([sx, sy, -0.06]) for sx in (-0.045, 0.045) for sy in (-0.045, 0.045)]
        pts += [np.array([-0.14, 0.0, -0.07]), np.array([-0.14, 0.045, -0.07]), np.array([-0.14, -0.045, -0.07])]
        if self.held_part and g is not None:
            part = self.scene.parts[self.held_part]
            k = KIT[part.part_id]
            Rr, pr = (g.part_rel_R, g.part_rel_p)
            if part.kind == 'bolt':
                d = bolt_dims(part.part_id)
                for x in (d['head_x'] + 0.5 * d['hh'], d['tip_x'], 0.0):
                    for r in (np.zeros(3), Rr[:, 1] * 0.5 * d['af'], -Rr[:, 1] * 0.5 * d['af'], Rr[:, 2] * 0.5 * d['af'], -Rr[:, 2] * 0.5 * d['af']):
                        pts.append(pr + Rr[:, 0] * x + r)
            else:
                rad = 0.5 * (k.get('outer_diameter') or k['across_flats'] * 1.155)
                th = k['thickness']
                for a in np.linspace(0, 2 * math.pi, 8, endpoint=False):
                    v = Rr[:, 0] * math.cos(a) + Rr[:, 1] * math.sin(a)
                    for h in (-0.5 * th, 0.5 * th):
                        pts.append(pr + v * rad + Rr[:, 2] * h)
        return pts

    def _advance(self, obs: dict) -> None:
        st = self.state
        self.log(f'[exec] state={st} goal={self.goal_i}')
        if st == 'start':
            self.scene = self.perceive(obs, 'scene')
            self.order = self._order_goals(self.scene)
            self.goal_i = 0
            self.state = 'goal'
            return
        if st == 'goal':
            if self.goal_i >= len(self.order):
                self.state = 'finished'
                return
            self._begin_goal(obs)
            return
        if st == 'at_hover':
            self._refine_and_grasp(obs)
            return
        if st == 'closed':
            self._check_grasp_and_transport(obs)
            return
        if st == 'at_preplace':
            self._place(obs)
            return
        if st == 'placed':
            self.goal_i += 1
            self.retries = 0
            self.prep_tries = 0
            self.held_part = ''
            self.state = 'goal'
            if self.goal_i < len(self.order):
                self.scene = self.perceive(obs, 'scene_update', self.scene)
            return
        if st == 'knocked' or st == 'laid':
            self.scene = self.perceive(obs, 'scene_update', self.scene)
            goal = self.order[self.goal_i] if self.goal_i < len(self.order) else None
            if goal is not None:
                sc = self.perceive(obs, 'refine:' + goal.part, self.scene)
                if isinstance(sc, SceneEst):
                    self.scene = sc
            self.state = 'goal'
            return
        if st == 'finished':
            self.done = True
            self.hold_q(self.end_q(), self.end_g(), 8, 'done')
            return
        raise RuntimeError(f'unknown state {st}')

    def _order_goals(self, scene: SceneEst) -> list[GoalEst]:
        goals = list(scene.goals)
        ordered: list[GoalEst] = []
        remaining = goals[:]
        while remaining:
            for g in remaining:
                deps = [h for h in remaining if h is not g and g.on and (h.part == g.on)]
                if not deps:
                    ordered.append(g)
                    remaining.remove(g)
                    break
            else:
                ordered.extend(remaining)
                break
        return ordered

    def _begin_goal(self, obs) -> None:
        self.mode = ''
        goal = self.order[self.goal_i]
        part = self.scene.parts.get(goal.part)
        if part is None:
            self.log(f'[exec] goal part {goal.part} not found; skipping')
            self.goal_i += 1
            return
        seat = self.scene.seats.get(goal.seat) if goal.seat else None
        needs_flat_nut = part.kind == 'nut' and part.pose == 'on_edge' and (seat is not None) and (seat.kind == 'hex_pocket')
        needs_lying_bolt = part.kind == 'bolt' and part.pose in ('standing', 'leaning') and (seat is not None) and (seat.kind == 'hole_vertical')
        if needs_flat_nut or needs_lying_bolt:
            self.prep_tries += 1
            if self.prep_tries > MAX_PREP:
                self.log(f'[exec] giving up on goal {goal.part} after {MAX_PREP} re-orientation tries')
                self.prep_tries = 0
                self.goal_i += 1
                return
        if needs_flat_nut:
            self._knock_over(part)
            self.state = 'knocked'
            return
        if needs_lying_bolt:
            if part.pose == 'standing' and self._topple(part):
                self.state = 'laid'
                return
            self._lay_down(part)
            return
        self.grasp = self._choose_grasp(part, goal)
        if not self._approach(self.grasp):
            self.goal_i += 1
            self.state = 'goal'
            return
        self.state = 'at_hover'

    def _choose_grasp(self, part: PartEst, goal: GoalEst) -> Grasp:
        k = KIT[part.part_id]
        kind = k['kind']
        seat = self.scene.seats.get(goal.seat) if goal.seat else None
        if kind == 'bolt':
            d = bolt_dims(part.part_id)
            pts = part.bolt_points()
            axis = part.axis / np.linalg.norm(part.axis)
            gap = d['d']
            if part.pose == 'lying':
                standing_goal = goal.pose == 'standing'
                toward_tip = -axis
                if standing_goal:
                    centre = pts['tip'] + axis * 0.022
                    yaw_x = yaw_of(axis[:2])
                elif seat is not None and seat.kind == 'hole_vertical':
                    centre = pts['under'] + toward_tip * 0.018
                    yaw_x = yaw_of(toward_tip[:2])
                else:
                    centre = part.pos + toward_tip * 0.0
                    yaw_x = yaw_of(toward_tip[:2])
                    yaw_x = self._closest_yaw(yaw_x, math.pi)
                R = topdown(yaw_x)
                z = 0.003 + zfar_for_gap(gap)
                p = np.array([centre[0], centre[1], max(z, centre[2] - 0.005 + zfar_for_gap(gap) - 0.06)])
                p[2] = z
                return make_grasp(R, p, gap, gap + 0.032, _bolt_R(axis), part.pos, 'bolt_lying')
            if part.pose == 'leaning':
                return self._grasp_leaning(part)
            yaw_x = self._closest_yaw(0.0, math.pi)
            R = topdown(yaw_x)
            head_top = pts['head'] + axis * 0.5 * d['hh']
            low = max(float(pts['under'][2]), float(head_top[2])) + 0.006
            z = low + zfar_for_gap(gap)
            mid_h = low + 0.022
            t = (mid_h - pts['tip'][2]) / max(1e-06, pts['under'][2] - pts['tip'][2])
            on_axis = pts['tip'] + float(np.clip(t, 0, 1)) * (pts['under'] - pts['tip'])
            p = np.array([on_axis[0], on_axis[1], z])
            return make_grasp(R, p, gap, gap + 0.032, _bolt_R(axis), part.pos, f'bolt_{part.pose}')
        if kind == 'nut':
            af, th = (k['across_flats'], k['thickness'])
            if part.pose == 'on_edge':
                ax = part.axis / np.linalg.norm(part.axis)
                y = np.array([ax[0], ax[1], 0.0])
                R = rot_from_axes(y=y, z=[0, 0, -1.0])
                R = self._closest_R_about_z(R, math.pi)
                z = 0.012 + zfar_for_gap(th)
                return make_grasp(R, [part.pos[0], part.pos[1], z], th, th + 0.03, _axis_R(part.axis), part.pos, 'nut_edge')
            ref = self._current_yaw_y()
            if seat is not None and seat.kind == 'hex_pocket':
                ref = seat.flat_normal_yaw
            cands = [part.yaw + j * math.pi / 3 for j in range(-6, 7)]
            y_yaw = min(cands, key=lambda a: abs(wrap_pi(a - ref)))
            R = topdown_y(y_yaw)
            z = 0.008 + zfar_for_gap(af)
            return make_grasp(R, [part.pos[0], part.pos[1], z], af, af + 0.026, _axis_R(part.axis, part.yaw), part.pos, 'nut_flat')
        gap = k['outer_diameter']
        R = topdown(self._closest_yaw(0.0, math.pi / 2))
        tip = WASHER_TIP_Z if k['thickness'] >= 0.004 else WASHER_TIP_Z_THIN
        z = max(tip - 0.0025 * min(self.retries, 2), WASHER_TIP_MIN) + zfar_for_gap(gap)
        return make_grasp(R, [part.pos[0], part.pos[1], z], gap, gap + 0.024, np.eye(3), part.pos, 'washer')

    def _grasp_leaning(self, part: PartEst) -> Grasp:
        d = bolt_dims(part.part_id)
        pts = part.bolt_points()
        axis = part.axis / np.linalg.norm(part.axis)
        fx = self.scene.fixture
        (bx0, bx1), (by0, by1) = (np.array(FIXTURE['block']['x']) * 0.001, np.array(FIXTURE['block']['y']) * 0.001)
        tl = fx.to_local(pts['tip'][:2])
        faces = [(tl[0] - bx1, np.array([1.0, 0.0]), bx1, 0), (bx0 - tl[0], np.array([-1.0, 0.0]), bx0, 0), (tl[1] - by1, np.array([0.0, 1.0]), by1, 1), (by0 - tl[1], np.array([0.0, -1.0]), by0, 1)]
        _dist, n_loc, plane, ax_i = max(faces, key=lambda f: f[0])

        def face_dist(p_world):
            loc = fx.to_local(p_world[:2])
            return float((loc[ax_i] - plane) * n_loc[ax_i])
        tip = pts['tip']
        a_loc = fx.to_local(tip[:2] + axis[:2]) - fx.to_local(tip[:2])
        rate = float(a_loc @ n_loc)
        need = 0.0135 + LEAN_FACE_CLEAR
        s_ = (need - face_dist(tip)) / max(rate, 0.001)
        s_ = float(np.clip(s_, 0.012, d['L'] - 0.006))
        c = tip + axis * s_
        n_w = np.append(fx.dir_world(n_loc), 0.0)
        R = topdown(yaw_of(-n_w[:2]))
        gap = d['d']
        z = float(c[2]) - 0.004 + zfar_for_gap(gap)
        return make_grasp(R, [c[0], c[1], z], gap, gap + 0.032, _bolt_R(axis), part.pos, 'bolt_leaning')

    def _current_yaw_y(self) -> float:
        _p, R = self.tcp_world(self.end_q())
        return yaw_of(R[:2, 1])

    def _closest_yaw(self, yaw_x: float, period: float) -> float:
        _p, R = self.tcp_world(self.end_q())
        cur = yaw_of(R[:2, 0])
        cands = [yaw_x + k * period for k in range(-4, 5)]
        return min(cands, key=lambda a: abs(wrap_pi(a - cur)))

    def _closest_R_about_z(self, R, period) -> np.ndarray:
        yaw = yaw_of(R[:2, 0])
        best = self._closest_yaw(yaw, period)
        Rz = _rz(best - yaw)
        return Rz @ R

    def _approach(self, g: Grasp) -> bool:
        a = g.R[:, 2]
        hover_p = g.p - a * HOVER
        q0 = self.end_q()
        seeds = [q0, _with_w3(TD_SEED, q0), TD_SEED]
        q_h, ok = self.ik(hover_p, g.R, seeds)
        if ok:
            _qg, ok_g = self.ik(g.p, g.R, [q_h])
            if not ok_g and self.ik_unsafe:
                ok = False
        if not ok and self.ik_unsafe:
            self.log('[safety] grasp outside the safety box; goal skipped')
            return False
        if not ok:
            self.log('[plan] hover IK failed')
        g_open = cmd_for_gap(g.open_gap)
        self.transfer(q_h, g_open, tag='approach')
        self.plan.barrier()
        return True

    def _refine_and_grasp(self, obs) -> None:
        goal = self.order[self.goal_i]
        sc = self.perceive(obs, 'refine:' + goal.part, self.scene)
        if sc is not None:
            self.scene = sc
            part = sc.parts.get(goal.part)
            if part is not None:
                self.grasp = self._choose_grasp(part, GoalEst(goal.part, 'tray') if self.mode == 'laydown' else goal)
        g = self.grasp
        q0 = self.end_q()
        g_open = cmd_for_gap(g.open_gap)
        q = self.line(q0, g.p - g.R[:, 2] * HOVER, g.R, g_open, v=0.5, tag='rehover')
        q = self.line(q, g.p - g.R[:, 2] * 0.03, g.R, g_open, v=0.45, tag='descend')
        q = self.line(q, g.p, g.R, g_open, v=0.2, tag='descend_slow')
        self.wait_converged(q, g_open, tol=WAIT_TOL_GRASP)
        g_close = 0.0
        self.grip_ramp(q, g_open, g_close, 3, 'close')
        self.hold_q(q, g_close, CLOSE_STEPS - 3, 'close')
        self.plan.barrier()
        self.state = 'closed'

    def _check_grasp_and_transport(self, obs) -> None:
        goal = self.order[self.goal_i]
        g = self.grasp
        grip_obs = float(obs['proprio']['gripper'])
        expect = obs_for_gap(g.gap)
        holding = EMPTY_CLOSED + 0.03 < grip_obs < obs_for_gap(g.open_gap) - 0.03
        self.log(f'[exec] grasp check: gripper {grip_obs:.3f} (expect ~{expect:.3f}) holding={holding}')
        if not holding:
            self.retries += 1
            g_open = cmd_for_gap(g.open_gap)
            self.lift_to(self.tcp_world(self.end_q())[0][2] + 0.08, grip=g_open)
            if self.retries > self.MAX_RETRIES:
                self.goal_i += 1
                self.state = 'goal'
                return
            self.state = 'regrasp'
            self.scene = self.perceive(obs, 'scene_update', self.scene)
            self.state = 'goal'
            return
        rel = self.perceive(obs, 'inhand:' + goal.part, self.scene)
        if isinstance(rel, tuple):
            g.part_rel_R, g.part_rel_p = rel
        if self.mode == 'laydown':
            self.mode = ''
            part = self.scene.parts[goal.part]
            self.held_part = goal.part
            self._lay_down_held(part)
            self.state = 'laid'
            return
        self.held_part = goal.part
        creep = CREEP.get(self.scene.parts[goal.part].part_id, 0.0) if goal.part in self.scene.parts and goal.on else 0.0
        if creep:
            g.part_rel_p = g.part_rel_p + np.array([0.0, 0.0, creep])
        self._transport(goal)
        self.state = 'at_preplace'

    def _place_target(self, goal: GoalEst) -> dict:
        sc = self.scene
        g = self.grasp
        part = sc.parts[goal.part]
        k = KIT[part.part_id]
        kind = k['kind']
        seats = sc.seats
        seat = seats.get(goal.seat) if goal.seat else None
        fx = sc.fixture
        if seat is not None and seat.kind == 'tray':
            slot_parts = [h.part for h in self.order if h.seat == 'tray']
            n = len(slot_parts)
            i = slot_parts.index(goal.part)
            v = -seat.half[1] + (i + 0.5) * 2 * seat.half[1] / n
            lx = 0.0
            c = seat.xy + fx.dir_world((lx, v))
            long_axis = np.append(fx.dir_world((0.0, 1.0)), 0.0)
            if kind == 'bolt' and goal.pose == 'standing':
                d = bolt_dims(part.part_id)
                R_part = _bolt_R(np.array([0, 0, -1.0]))
                R_part = self._best_part_R_about_z(g, R_part)
                p_part = np.array([c[0], c[1], TRAY_FLOOR + 0.5 * d['full'] + 0.02])
                return self._target_from_part(g, R_part, p_part, drop_dir=np.array([0, 0, 1.0]), pre=0.1)
            if kind == 'bolt':
                d = bolt_dims(part.part_id)
                cur_R, _ = g.part_for_tcp(*self._held_tcp())
                head = cur_R[:, 0]
                if g.style in ('bolt_standing',):
                    R_part = cur_R
                    p_part = np.array([c[0], c[1], TRAY_FLOOR + 0.5 * d['full'] + 0.012])
                    return self._target_from_part(g, R_part, p_part, drop_dir=np.array([0, 0, 1.0]), pre=0.12)
                sgn = 1.0 if head[:2] @ long_axis[:2] >= 0 else -1.0
                if g.style == 'bolt_leaning':
                    hxy = head[:2] / max(np.linalg.norm(head[:2]), 1e-06)
                    target = sgn * long_axis[:2]
                    dyaw = math.atan2(target[1], target[0]) - math.atan2(hxy[1], hxy[0])
                    R_part = _rz(dyaw) @ cur_R
                    ext = np.array([R_part[:, 0] @ np.array([0, 0, 1.0]) * x for x in (d['head_x'] + 0.5 * d['hh'], d['tip_x'])])
                    low = float(min(ext))
                    p_part = np.array([c[0], c[1], TRAY_FLOOR + 0.012 - low + 0.5 * d['af'] * abs(R_part[2, 1])])
                    return self._target_from_part(g, R_part, p_part, drop_dir=np.array([0, 0, 1.0]), pre=0.1)
                p_part = np.array([c[0], c[1], TRAY_FLOOR + 0.5 * d['af'] + 0.014])
                best = None
                for sg in (sgn, -sgn):
                    Rt, pt = self._fix_tcp_roll(g, _bolt_R(sg * long_axis), p_part, check_ik=True)
                    if Rt is not None:
                        best = (Rt, pt)
                        break
                if best is None:
                    Rt, pt = g.tcp_for_part(_bolt_R(sgn * long_axis), p_part)
                else:
                    Rt, pt = best
                return {'R': Rt, 'p': pt, 'pre': pt + np.array([0, 0, 0.1]), 'retreat': None, 'slow': 0.3}
            cur_R, _ = g.part_for_tcp(*self._held_tcp())
            R_part = cur_R
            if not (kind == 'nut' and part.pose == 'on_edge'):
                y_tcp = (cur_R @ g.part_rel_R.T)[:, 1]
                if abs(y_tcp[2]) < 0.5:
                    th = yaw_of(long_axis) - yaw_of(y_tcp)
                    th = (th + math.pi / 2) % math.pi - math.pi / 2
                    R_part = _rz(th) @ cur_R
            h = k['thickness'] if kind != 'nut' or part.pose != 'on_edge' else k['across_flats']
            p_part = np.array([c[0], c[1], TRAY_FLOOR + 0.5 * h + 0.012])
            return self._target_from_part(g, R_part, p_part, drop_dir=np.array([0, 0, 1.0]), pre=0.1)
        if seat is not None and seat.kind == 'hole_vertical' and (kind == 'bolt'):
            base_yaw = yaw_of(fx.dir_world((1.0, 0.0)))
            if self._ins_off is not None and self._ins_off[0] == (goal.part, goal.seat):
                return self._bolt_hole_target(goal, part, seat, base_yaw + self._ins_off[1])
            first = None
            for off in (0.0, 0.35, -0.35, 0.7, -0.7, 1.05, -1.05):
                tgt = self._bolt_hole_target(goal, part, seat, base_yaw + off)
                if first is None:
                    first = tgt
                if self._target_safe(tgt):
                    if off != 0.0:
                        self.log(f'[safety] insertion yaw {math.degrees(off):+.0f} deg off the fixture x (box)')
                    self._ins_off = ((goal.part, goal.seat), off)
                    return tgt
            self.log('[safety] no insertion yaw keeps the arm inside the box with margins; fixture x')
            self._ins_off = ((goal.part, goal.seat), 0.0)
            return first
        if seat is not None and seat.kind == 'hole_vertical' and (kind == 'washer'):
            p_part = np.array([seat.xy[0], seat.xy[1], seat.top_z + 0.5 * k['thickness'] + 0.0015])
            cur_R, _ = g.part_for_tcp(*self._held_tcp())
            return self._target_from_part(g, _flat_like(cur_R), p_part, drop_dir=np.array([0, 0, 1.0]), pre=0.08)
        if seat is not None and seat.kind == 'hex_pocket':
            cur_R, _ = g.part_for_tcp(*self._held_tcp())
            tcp_y = self._held_tcp()[0][:, 1]
            cur = yaw_of(tcp_y[:2])
            cands = [seat.flat_normal_yaw + j * math.pi / 3 for j in range(-6, 7)]
            best = min(cands, key=lambda a: abs(wrap_pi(a - cur)))
            R_part = _rz(wrap_pi(best - cur)) @ _flat_like(cur_R)
            nut_bottom = BLOCK_TOP - 0.006
            p_part = np.array([seat.xy[0], seat.xy[1], nut_bottom + 0.5 * k['thickness']])
            return self._target_from_part(g, R_part, p_part, drop_dir=np.array([0, 0, 1.0]), pre=0.07)
        if not goal.seat and goal.on:
            base = sc.parts[goal.on]
            pts = base.bolt_points()
            bd = bolt_dims(base.part_id)
            tip = pts['tip']
            cur_R, _ = g.part_for_tcp(*self._held_tcp())
            p_part = np.array([tip[0], tip[1], bd['hh'] + 0.5 * k['thickness'] + 0.018])
            pre_h = float(tip[2]) + 0.03 - p_part[2]
            return self._target_from_part(g, _flat_like(cur_R), p_part, drop_dir=np.array([0, 0, 1.0]), pre=pre_h, slow=0.2)
        raise RuntimeError(f'no placement for goal {goal}')

    def _bolt_hole_target(self, goal: GoalEst, part: PartEst, seat, approach_yaw: float) -> dict:
        sc = self.scene
        g = self.grasp
        d = bolt_dims(part.part_id)
        R_ref = horizontal(approach_yaw)
        R_part = R_ref @ g.part_rel_R
        R_part = _bolt_R_up_like(R_part)
        rest = seat.top_z
        if goal.on:
            rest += KIT[sc.parts[goal.on].part_id]['thickness'] if goal.on in sc.parts else 0.005
        entry_face = rest if goal.on else BLOCK_TOP
        heavy = part.part_id == 'bolt_m30x100'
        if goal.on:
            tip_z = entry_face - 0.01
        elif heavy:
            tip_z = entry_face + M30_TIP_DZ
        else:
            tip_z = entry_face - 0.016
        p_part = np.array([seat.xy[0], seat.xy[1], tip_z - d['tip_x']])
        tgt = self._target_from_part(g, R_part, p_part, drop_dir=np.array([0, 0, 1.0]), pre=0.07, retreat_dir=-R_ref[:, 2], slow=0.07 if goal.on else 0.12)
        entry_rise = entry_face + 0.012 - tip_z
        tgt['entry'] = tgt['p'] + np.array([0, 0, entry_rise])
        return tgt

    def _target_safe(self, tgt: dict) -> bool:
        q0 = self.end_q()
        seeds = [q0, _with_w3(HZ_SEED, q0), HZ_SEED, _with_w3(TD_SEED, q0), TD_SEED]
        q_pre, ok = self.ik(tgt['pre'], tgt['R'], seeds)
        if not ok:
            return False
        if 'entry' in tgt:
            q_e, ok = self.ik(tgt['entry'], tgt['R'], [q_pre])
            if not ok:
                return False
            q_pre = q_e
        q_p, ok = self.ik(tgt['p'], tgt['R'], [q_pre])
        if not ok:
            return False
        back = tgt['retreat'] if tgt.get('retreat') is not None else -tgt['R'][:, 2]
        up = np.array([0.0, 0.0, 1.0])
        for off in (back * 0.07, back * 0.05, back * 0.035 + up * 0.04):
            _q_r, ok = self.ik(tgt['p'] + off, tgt['R'], [q_p])
            if ok:
                return True
        return False

    def _insertion_yaw(self, g: Grasp, base_yaw: float, seat) -> float:
        q0 = self.end_q()
        best = (np.inf, base_yaw)
        for off in (0.0, 0.35, -0.35, 0.7, -0.7):
            yaw = base_yaw + off
            R = horizontal(yaw)
            Rp = _bolt_R_up_like(R @ g.part_rel_R)
            Rt, _ = g.tcp_for_part(Rp, np.zeros(3))
            pt = np.array([seat.xy[0], seat.xy[1], BLOCK_TOP + 0.1]) - Rt @ g.part_rel_p + Rp @ np.zeros(3)
            q, ok = self.ik(pt, Rt, [q0, _with_w3(HZ_SEED, q0), HZ_SEED])
            if not ok or not self._config_ok(q):
                continue
            cost = float(np.max(np.abs(q - q0))) + 0.3 * abs(off)
            if cost < best[0]:
                best = (cost, yaw)
        return best[1]

    def _held_tcp(self) -> tuple[np.ndarray, np.ndarray]:
        p, R = self.tcp_world(self.end_q())
        return (R, p)

    def _best_part_R_about_z(self, g: Grasp, R_part) -> np.ndarray:
        _p, Rc = self.tcp_world(self.end_q())
        best, best_c = (R_part, np.inf)
        for k in range(12):
            Rp = _rz(k * math.pi / 6) @ R_part
            Rt = Rp @ g.part_rel_R.T
            c = math.acos(max(-1, min(1, (np.trace(Rc.T @ Rt) - 1) / 2)))
            if c < best_c:
                best, best_c = (Rp, c)
        return best

    def _target_from_part(self, g: Grasp, R_part, p_part, *, drop_dir, pre, retreat_dir=None, slow=0.3) -> dict:
        R, p = g.tcp_for_part(R_part, p_part)
        return {'R': R, 'p': p, 'pre': p + drop_dir * pre, 'retreat': retreat_dir, 'slow': slow}

    def _transport(self, goal: GoalEst) -> None:
        g = self.grasp
        g_hold = self.end_g()
        tgt = self._place_target(goal)
        self._tgt = tgt
        q_now = self.end_q()
        p_now, R_now = self.tcp_world(q_now)
        clear = BLOCK_TOP + 0.035
        lift_z = max(p_now[2] + 0.05, clear + self._low_extent(R_now))
        place_hi = max(tgt['pre'][2], clear + self._low_extent(tgt['R']))
        turn = _angle_between(R_now, tgt['R'])
        if turn > math.radians(45) and goal.seat and (self.scene.seats[goal.seat].kind == 'hole_vertical'):
            pivot = np.array([0.0, 0.0, zfar_for_gap(g.gap) - 0.03])
            rise = max(0.16, clear + self._low_extent(tgt['R']) - p_now[2] + 0.02)
            heavy = self.scene.parts[goal.part].part_id == 'bolt_m30x100'
            ups = (0.04,) if heavy else (0.04, 0.08, 0.12)
            ok = self.turn_lift(pivot, rise, tgt['R'], g_hold, ups) or self.pivot_lift(pivot, rise, tgt['R'], g_hold)
            if not ok:
                self.lift_to(min(lift_z, 0.45), grip=g_hold)
        else:
            self.lift_to(min(lift_z, 0.45), grip=g_hold)
        q0 = self.end_q()
        seeds = [q0, _with_w3(HZ_SEED, q0), HZ_SEED, _with_w3(TD_SEED, q0), TD_SEED]
        q_pre, ok = self.ik(tgt['pre'], tgt['R'], seeds)
        if not ok:
            self.log('[plan] pre-place IK failed')
        self.transfer(q_pre, g_hold, tag='transport')
        self.plan.barrier()

    def turn_lift(self, pivot_tcp: np.ndarray, rise: float, R1: np.ndarray, grip: float, ups: tuple=(0.04, 0.08, 0.12)) -> bool:
        q0 = self.end_q()
        p0, R0 = self.tcp_world(q0)
        c0 = p0 + R0 @ pivot_tcp
        c1 = c0 + np.array([0.0, 0.0, rise])
        q1, ok = self.ik(c1 - R1 @ pivot_tcp, R1, [q0, _with_w3(HZ_SEED, q0), HZ_SEED])
        if not ok:
            return False
        n0 = len(self.plan.steps)
        for up in ups:
            qa = self.line(q0, p0 + np.array([0.0, 0.0, up]), R0, grip, v=0.4, tag='lift')
            if self._path_ok(qa, q1, n=24):
                self.move(qa, q1, grip, tag='turn_lift')
                return True
            del self.plan.steps[n0:]
        return False

    def pivot_lift(self, pivot_tcp: np.ndarray, rise: float, R1: np.ndarray, grip: float, n_min: int=14) -> bool:
        from .motion import _profile, _slerp
        q0 = self.end_q()
        p0, R0 = self.tcp_world(q0)
        c0 = p0 + R0 @ pivot_tcp
        ang = _angle_between(R0, R1)
        n = max(n_min, int(math.ceil(max(rise / 0.022, ang / 0.075))) + 3)
        for _ in range(4):
            s = _profile(n, 4)
            qs, q, good = ([], q0.copy(), True)
            for si in s:
                r = float(np.clip((si - 0.25) / 0.75, 0.0, 1.0))
                R = _slerp(R0, R1, r)
                c = c0 + np.array([0.0, 0.0, rise * si])
                q, conv = self.kin.ik(c - R @ pivot_tcp - W, R, q, iters=80)
                if not conv:
                    good = False
                    break
                qs.append(q.copy())
            if good:
                steps = np.abs(np.diff(np.vstack([q0] + qs), axis=0))
                if steps.max() <= 0.0495:
                    if all((self._config_ok(qq, table_tol=-0.01) for qq in qs[2::3])):
                        for qq in qs:
                            self.plan.steps.append(Step(qq, grip, 'pivot_lift'))
                        return True
                    return False
                if steps.max() > 0.5:
                    return False
                n = int(n * min(2.0, steps.max() / 0.0495)) + 2
            else:
                return False
        return False

    def _low_extent(self, R: np.ndarray) -> float:
        g = self.grasp
        pts = []
        zf = zfar_for_gap(g.gap if g is not None else 0.0)
        half = 0.5 * (g.gap if g is not None else 0.0) + 0.0075
        for sx in (-0.0135, 0.0135):
            for sy in (-half, half):
                pts.append(np.array([sx, sy, zf]))
        if self.held_part and g is not None:
            part = self.scene.parts[self.held_part]
            k = KIT[part.part_id]
            Rr, pr = (g.part_rel_R, g.part_rel_p)
            if part.kind == 'bolt':
                d = bolt_dims(part.part_id)
                for x in (d['head_x'] + 0.5 * d['hh'], d['tip_x']):
                    for r in (np.zeros(3), Rr[:, 1] * 0.5 * d['af'], -Rr[:, 1] * 0.5 * d['af'], Rr[:, 2] * 0.5 * d['af'], -Rr[:, 2] * 0.5 * d['af']):
                        pts.append(pr + Rr[:, 0] * x + r)
            else:
                rad = 0.5 * (k.get('outer_diameter') or k['across_flats'] * 1.155)
                th = k['thickness']
                for a in np.linspace(0, 2 * math.pi, 8, endpoint=False):
                    v = Rr[:, 0] * math.cos(a) + Rr[:, 1] * math.sin(a)
                    for h in (-0.5 * th, 0.5 * th):
                        pts.append(pr + v * rad + Rr[:, 2] * h)
        return float(max((-(R @ p)[2] for p in pts))) + 0.005

    def _path_clear(self, q0, q1, n: int=12) -> bool:
        for t in np.linspace(0.0, 1.0, n):
            q = q0 + (q1 - q0) * t
            p, R = self.tcp_world(q)
            low = p[2] - self._low_extent(R)
            if low < BLOCK_TOP + 0.012 and self.scene.fixture_distance(p[:2]) < 0.06:
                return False
            if low < 0.01:
                return False
        return True

    def _place(self, obs) -> None:
        goal = self.order[self.goal_i]
        grip_obs = float(obs['proprio']['gripper'])
        if self.held_part and grip_obs < EMPTY_CLOSED + 0.03:
            self.log(f'[exec] {goal.part} dropped in transit (gripper {grip_obs:.3f}); re-perceiving')
            self.held_part = ''
            self.retries += 1
            g_open = cmd_for_gap(self.grasp.open_gap) if self.grasp is not None else 1.0
            self.grip_ramp(self.end_q(), self.end_g(), g_open, 3, 'drop_open')
            self.plan.barrier()
            if self.retries > self.MAX_RETRIES:
                self.goal_i += 1
                self.state = 'goal'
                return
            self.scene = self.perceive(obs, 'scene_update', self.scene)
            self.state = 'goal'
            return
        sc = self.perceive(obs, 'preplace:' + goal.part, self.scene)
        if sc is not None and sc is not self.scene:
            self.scene = sc
            self._tgt = self._place_target(goal)
        rel = self.perceive(obs, 'inhand_late:' + goal.part, self.scene)
        if isinstance(rel, tuple):
            self.grasp.part_rel_R, self.grasp.part_rel_p = rel
            self._tgt = self._place_target(goal)
        tgt = self._tgt
        g = self.grasp
        g_hold = self.end_g()
        q = self.end_q()
        q = self.line(q, tgt['pre'], tgt['R'], g_hold, v=0.4, tag='align')
        if 'entry' in tgt:
            q = self.line(q, tgt['entry'], tgt['R'], g_hold, v=0.3, tag='entry')
            self.wait_converged(q, g_hold)
            q = self.line(q, tgt['p'], tgt['R'], g_hold, v=tgt['slow'], tag='insert')
        else:
            mid = tgt['p'] + (tgt['pre'] - tgt['p']) * 0.35
            q = self.line(q, mid, tgt['R'], g_hold, v=0.4, tag='place')
            q = self.line(q, tgt['p'], tgt['R'], g_hold, v=tgt['slow'], tag='place_slow')
        if goal.seat == 'tray' and goal.pose != 'standing':
            self.hold_q(q, g_hold, 2, 'settle')
        else:
            self.wait_converged(q, g_hold)
        rel_gap = g.gap + 0.022
        part = self.scene.parts.get(goal.part)
        seat_kind = self.scene.seats[goal.seat].kind if goal.seat and goal.seat in self.scene.seats else ''
        if part is not None and part.kind == 'washer' and (seat_kind == 'hole_vertical'):
            rel_gap = g.gap + 0.008
        if part is not None and part.kind == 'bolt':
            rel_gap = max(rel_gap, 2 * bolt_dims(part.part_id)['af'] / math.sqrt(3.0) + 0.014)
        g_rel = cmd_for_gap(rel_gap)
        n_open = int(math.ceil(abs(g_rel - g_hold) / 0.055)) + 1
        precise = 'entry' in tgt or (goal.seat and goal.seat != 'tray') or (goal.on and (not goal.seat))
        if precise:
            q = self.parallel_release(q, g.gap, rel_gap, g_hold, n_open)
            self.hold_q(q, g_rel, 2 if 'entry' in tgt else 1, 'release')
        else:
            self.grip_ramp(q, g_hold, g_rel, n_open, 'release')
            self.hold_q(q, g_rel, 1, 'release')
        p, R = self.tcp_world(q)
        back = tgt['retreat'] if tgt['retreat'] is not None else -R[:, 2]
        up = np.array([0.0, 0.0, 1.0])
        diag = back + up
        diag = diag / max(np.linalg.norm(diag), 1e-09)
        q = self._safe_offset_line(q, [back * 0.07, back * 0.05, back * 0.035 + up * 0.04, diag * 0.06], g_rel, v=0.4, tag='retreat')
        self.held_part = ''
        self.plan.barrier()
        self.state = 'placed'

    def parallel_release(self, q, gap0: float, gap1: float, g_hold: float, n: int) -> np.ndarray:
        p0, R = self.tcp_world(q)
        a = R[:, 2]
        z0 = zfar_for_gap(gap0)
        g1 = cmd_for_gap(gap1)
        for k in range(1, n + 1):
            gk = g_hold + (g1 - g_hold) * k / n
            gap_k = gap0 + (gap1 - gap0) * max(0.0, k - 1.5) / n
            shift = max(0.0, z0 - zfar_for_gap(gap_k))
            q, _ok = self.kin.ik(p0 + a * shift - W, R, q, iters=40)
            self.plan.steps.append(Step(q.copy(), gk, 'release'))
        return q

    def _knock_over(self, part: PartEst) -> None:
        k = KIT[part.part_id]
        af, th = (k['across_flats'], k['thickness'])
        ax = part.axis / np.linalg.norm(part.axis)
        a = np.array([ax[0], ax[1], 0.0])
        a /= np.linalg.norm(a)
        fxy = np.array([self.scene.fixture.x, self.scene.fixture.y])
        if (part.pos[:2] + a[:2] * 0.03 - fxy) @ (part.pos[:2] - fxy) < (part.pos[:2] - fxy) @ (part.pos[:2] - fxy):
            a = -a
        R = rot_from_axes(y=a, z=[0, 0, -1.0])
        R = self._closest_R_about_z(R, math.pi)
        if R[:, 1] @ a < 0:
            pass
        h = 0.95 * af
        z_tcp = h + zfar_for_gap(0.0) - 0.004
        start = part.pos[:2] - a[:2] * (0.5 * th + 0.022)
        end = part.pos[:2] + a[:2] * (0.5 * th + 0.045)
        q0 = self.end_q()
        hover = np.array([start[0], start[1], z_tcp + 0.08])
        q_h, _ok = self.ik(hover, R, [q0, _with_w3(TD_SEED, q0), TD_SEED])
        self.transfer(q_h, 0.0, tag='knock_approach')
        q = self.line(q_h, [start[0], start[1], z_tcp], R, 0.0, v=0.4, tag='knock_down')
        self.wait_converged(q, 0.0)
        q = self.line(q, [end[0], end[1], z_tcp], R, 0.0, v=0.1, tag='knock_push')
        q = self.line(q, [end[0], end[1], z_tcp + 0.09], R, 0.0, v=0.4, tag='knock_up')
        self.hold_q(q, 0.0, 6, 'knock_wait')
        self.plan.barrier()
        part.pose = 'lying'
        part.conf = 0.3
        part.pos = np.array([part.pos[0] + a[0] * 0.5 * af, part.pos[1] + a[1] * 0.5 * af, 0.5 * th])
        part.axis = np.array([0.0, 0.0, 1.0])

    def _topple(self, part: PartEst) -> bool:
        d = bolt_dims(part.part_id)
        pts = part.bolt_points()
        head_xy = np.asarray(pts['head'][:2], float)
        top_z = float(pts['tip'][2])
        fx = self.scene.fixture
        away = head_xy - np.array([fx.x, fx.y])
        away /= max(np.linalg.norm(away), 1e-06)
        best = None
        for k in range(16):
            ang = k * math.pi / 8
            u = np.array([math.cos(ang), math.sin(ang)])
            seg = [head_xy + u * t for t in np.linspace(0.0, d['full'] + 0.01, 6)]
            clear = min((self.scene.fixture_distance(p_) for p_ in seg))
            obst = min([np.linalg.norm(o - p_) - r for o, r in self.scene.obstacles for p_ in seg] + [1.0])
            reach = float(np.hypot(*seg[-1]))
            score = min(clear - 0.04, obst - 0.03) + 0.02 * float(u @ away) - (1.0 if reach > 0.97 else 0.0)
            score -= 1.0 if min((_region_margin(p_) for p_ in seg)) < 0.0 else 0.0
            if best is None or score > best[0]:
                best = (score, u)
        score, u = best
        if score < 0.0:
            return False
        u3 = np.array([u[0], u[1], 0.0])
        R = rot_from_axes(y=u3, z=[0, 0, -1.0])
        R = self._closest_R_about_z(R, math.pi)
        h = 0.82 * top_z
        z_tcp = h + zfar_for_gap(0.0) - 0.004
        start = head_xy - u * (0.5 * d['d'] + 0.022)
        end = head_xy + u * (0.5 * d['full'])
        q0 = self.end_q()
        hover = np.array([start[0], start[1], z_tcp + 0.06])
        q_h, ok = self.ik(hover, R, [q0, _with_w3(TD_SEED, q0), TD_SEED])
        if not ok:
            return False
        self.transfer(q_h, 0.0, tag='topple_approach')
        q = self.line(q_h, [start[0], start[1], z_tcp], R, 0.0, v=0.4, tag='topple_down')
        self.wait_converged(q, 0.0, tol=WAIT_TOL_GRASP)
        q = self.line(q, [end[0], end[1], z_tcp - 0.02], R, 0.0, v=0.15, tag='topple_push')
        q = self.line(q, [end[0], end[1], z_tcp + 0.08], R, 0.0, v=0.4, tag='topple_up')
        self.hold_q(q, 0.0, 4, 'topple_wait')
        self.plan.barrier()
        part.pose = 'lying'
        part.conf = 0.3
        part.axis = -u3
        part.pos = np.array([head_xy[0] + u[0] * d['head_x'], head_xy[1] + u[1] * d['head_x'], 0.5 * (0.5 * d['af'] + 0.5 * d['d'])])
        return True

    def _lay_down(self, part: PartEst) -> None:
        self.mode = 'laydown'
        self.grasp = self._choose_grasp(part, GoalEst(part.name, 'tray'))
        if not self._approach(self.grasp):
            self.mode = ''
            self.goal_i += 1
            self.state = 'goal'
            return
        self.state = 'at_hover'

    def _lay_down_held(self, part: PartEst) -> None:
        g = self.grasp
        q = self.end_q()
        g_close = self.end_g()
        d = bolt_dims(part.part_id)
        q = self.lift_to(0.04 + d['full'] + 0.12, grip=g_close)
        fx = self.scene.fixture
        away = np.array(part.pos[:2]) - np.array([fx.x, fx.y])
        away /= max(np.linalg.norm(away), 1e-06)
        cands = []
        for r in (0.0, 0.04, 0.08, 0.12):
            for da in (0.0, 0.5, -0.5, 1.0, -1.0):
                ca, sa = (math.cos(da), math.sin(da))
                dirv = np.array([ca * away[0] - sa * away[1], sa * away[0] + ca * away[1]])
                centre = np.array(part.pos[:2]) + dirv * r
                for k_ in range(12):
                    yaw = k_ * math.pi / 6
                    hd = np.array([math.cos(yaw), math.sin(yaw), 0.0])
                    seg = [centre + hd[:2] * t for t in np.linspace(d['tip_x'], d['head_x'], 5)]
                    clear = min((self.scene.fixture_distance(pt_) for pt_ in seg))
                    obst = min([np.linalg.norm(o_xy - pt_) - rad for o_xy, rad in self.scene.obstacles for pt_ in seg] + [1.0])
                    reach = float(np.hypot(*centre))
                    score = min(clear - LAY_CLEAR, obst - 0.045) - 0.3 * r - (0.5 if reach > 0.95 or reach < LAY_MIN_REACH else 0.0) - (0.5 if min((_region_margin(pt_) for pt_ in seg)) < 0.0 else 0.0)
                    cands.append((score, centre, hd))
        cands.sort(key=lambda c: -c[0])
        pick = None
        for score, centre, hd in cands[:16]:
            R_part = _bolt_R(hd)
            p_part = np.array([centre[0], centre[1], 0.5 * d['af'] + 0.045])
            Rt, pt = self._fix_tcp_roll(g, R_part, p_part)
            q_d, ok = self.ik(pt + np.array([0, 0, 0.05]), Rt, [q, _with_w3(HZ_SEED, q), HZ_SEED])
            if not ok:
                continue
            q_l, ok = self.ik(pt, Rt, [q_d])
            if not ok:
                continue
            _q_r, ok = self.ik(pt - Rt[:, 2] * 0.06 + np.array([0, 0, 0.06]), Rt, [q_l])
            if not ok:
                continue
            Rg = topdown(yaw_of(hd[:2]))
            zg = 0.003 + zfar_for_gap(d['d'])
            okp = True
            for c_ in (centre, centre + hd[:2] * d['head_x'], centre + hd[:2] * d['tip_x']):
                q_hv, okh = self.ik(np.array([c_[0], c_[1], zg + HOVER]), Rg, [q_l, TD_SEED])
                _q_g, okg = self.ik(np.array([c_[0], c_[1], zg]), Rg, [q_hv]) if okh else (None, False)
                if not (okh and okg):
                    okp = False
                    break
            if okp:
                pick = (centre, hd, Rt, pt, q_d)
                break
        if pick is None:
            self.log('[safety] no lay-down spot keeps the arm inside the box with margins; best by clearance')
            _score, centre, hd = cands[0]
            R_part = _bolt_R(hd)
            p_part = np.array([centre[0], centre[1], 0.5 * d['af'] + 0.045])
            Rt, pt = self._fix_tcp_roll(g, R_part, p_part)
            q_d, ok = self.ik(pt + np.array([0, 0, 0.05]), Rt, [q, _with_w3(HZ_SEED, q), HZ_SEED])
        else:
            centre, hd, Rt, pt, q_d = pick
        self.transfer(q_d, g_close, tag='laydown_turn')
        q = self.line(q_d, pt, Rt, g_close, v=0.3, tag='laydown_lower')
        self.grip_ramp(q, g_close, cmd_for_gap(d['d'] + 0.03), 4, 'laydown_release')
        p, R = self.tcp_world(q)
        up = np.array([0.0, 0.0, 1.0])
        q = self._safe_offset_line(q, [-R[:, 2] * 0.06 + up * 0.06, -R[:, 2] * 0.03 + up * 0.07, up * 0.08], cmd_for_gap(d['d'] + 0.03), v=0.4, tag='laydown_retreat')
        self.hold_q(q, self.end_g(), 4, 'laydown_wait')
        self.plan.barrier()
        part.pose = 'lying'
        part.conf = 0.3
        part.axis = hd / np.linalg.norm(hd)
        part.pos = np.array([centre[0], centre[1], 0.5 * (0.5 * d['af'] + 0.5 * d['d'])])
        self.held_part = ''

    def _fix_tcp_roll(self, g: Grasp, R_part, p_part, check_ik: bool=False):
        cands = []
        for k in range(24):
            spin = _rot_axis(R_part[:, 0], k * math.pi / 12)
            Rp = spin @ R_part
            Rt, pt = g.tcp_for_part(Rp, p_part)
            score = -Rt[2, 0] - 1.5 * Rt[2, 2]
            cands.append((score, Rt, pt))
        cands.sort(key=lambda c: -c[0])
        if not check_ik:
            return (cands[0][1], cands[0][2])
        q0 = self.end_q()
        for _score, Rt, pt in cands[:10]:
            q, ok = self.ik(pt + np.array([0, 0, 0.1]), Rt, [q0, _with_w3(TD_SEED, q0), TD_SEED, HZ_SEED])
            if ok and self._config_ok(q):
                return (Rt, pt)
        return (None, None)
SAFE_REGION_X = (0.25, 0.85)
SAFE_REGION_Y = (-0.42, 0.32)

def _region_margin(xy) -> float:
    x, y = (float(xy[0]), float(xy[1]))
    return min(x - SAFE_REGION_X[0], SAFE_REGION_X[1] - x, y - SAFE_REGION_Y[0], SAFE_REGION_Y[1] - y)

def _angle_between(R0: np.ndarray, R1: np.ndarray) -> float:
    return math.acos(max(-1.0, min(1.0, (np.trace(R0.T @ R1) - 1) / 2)))

def _with_w3(seed: np.ndarray, q_ref: np.ndarray) -> np.ndarray:
    s = np.array(seed, float)
    s[5] = q_ref[5]
    return s

def _rz(a: float) -> np.ndarray:
    c, s = (math.cos(a), math.sin(a))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])

def _rot_axis(axis, ang) -> np.ndarray:
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K

def _flat_like(R: np.ndarray) -> np.ndarray:
    z = R[:, 2]
    target = np.array([0.0, 0.0, 1.0 if z[2] >= 0 else -1.0])
    v = np.cross(z, target)
    sv = float(np.linalg.norm(v))
    c = float(np.clip(z @ target, -1.0, 1.0))
    if sv < 1e-09:
        return R.copy()
    return _rot_axis(v / sv, math.atan2(sv, c)) @ R

def _flat_like_old(R: np.ndarray) -> np.ndarray:
    x = R[:, 0].copy()
    x[2] = 0.0
    if np.linalg.norm(x) < 1e-06:
        x = np.array([1.0, 0, 0])
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross([0, 0, 1.0], x), [0, 0, 1.0]])

def _bolt_R_up_like(R_part: np.ndarray) -> np.ndarray:
    y = R_part[:, 1].copy()
    y[2] = 0.0
    if np.linalg.norm(y) < 1e-06:
        y = np.array([0, 1.0, 0])
    y /= np.linalg.norm(y)
    x = np.array([0, 0, 1.0])
    return np.column_stack([x, y, np.cross(x, y)])
