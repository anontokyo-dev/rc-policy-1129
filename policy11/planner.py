"""Task planner/executor: per goal a sequence of skills (approach, grasp, lift, transport, place,
release), emitted as exact joint targets for the 20 Hz servo. It works from a SceneEst (ground truth in
the oracle benchmark, perception in the policy); barriers end a chunk so the next call sees a fresh
observation (wrist refinement, grasp check).

Frames: world (table top z = 0); the kinematics works in the base frame (world - BASE_Z).
TCP axes: z = approach, y = finger opening, x = y x z. The wrist camera bracket sits on -x.
"""
from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field, replace
from typing import Callable

import numpy as np

from .motion import _profile
from .kinematics import BASE_Z, FLANGE_STEP, HOME_Q, Kinematics, wrap_to
from .motion import Plan, Step, _slerp, cart_line, joint_move, rot_from_axes
from .scene import (BLOCK_TOP, FIXTURE, DATA, KIT, TRAY_FLOOR, TRAY_WALL_TOP, FixturePose, GoalEst, PartEst, SceneEst,
                    bolt_dims, footprint, footprint_half, seats_for, wrap_pi, yaw_of)

W = np.array([0.0, 0.0, BASE_Z])
FIXTURE_BLOCK_X0 = FIXTURE["block"]["x"][0] * 0.001
GRIP_TABLE = json.loads((DATA / "gripper_table.json").read_text())
_CMD = np.array([r["cmd"] for r in GRIP_TABLE])[::-1]
_GAP = np.array([r["gap"] for r in GRIP_TABLE])[::-1]
_ZFAR = np.array([r["z_far"] for r in GRIP_TABLE])[::-1]
_OBS = np.array([r["obs"] for r in GRIP_TABLE])[::-1]

HELD_BIAS = json.loads((DATA / "held_bias.json").read_text())
LEAN_BIAS = {'bolt_m16x50': {'position': [3.429e-05, 0.00071958, -0.00056263], 'shaft_pitch': 0.01700052}, 'bolt_m24x70': {'position': [-0.00047713, 0.00071198, -0.00010996], 'shaft_pitch': 0.00777279}, 'bolt_m30x100': {'position': [-0.00030938, 0.00070603, -9.122e-05], 'shaft_pitch': 0.00368087}}
EDGE_BIAS = {'nut_m24': [-6.22e-05, 0.00073343, 0.00067026], 'nut_m30': [0.00078029, 0.00070806, 0.00144421], 'nut_m36': [0.00023135, 0.00069738, 0.00066832]}
_HULLS = json.loads((DATA/"gripper_hull.json").read_text())
_HULL_GAPS = np.array([p["gap"] for p in _HULLS])
_HULL_POINTS = [np.asarray(p["points"]) for p in _HULLS]
PINCH_Y_BIAS = 0.0007
HOVER = 0.060  # pre-grasp offset along -approach
CLOSE_STEPS = 6
SETTLE_STEPS = 5
WAIT_TOL = 0.0012  # rad
TRANSIT_TOL = .0038
WAIT_TOL_GRASP = 0.0025
LEAN_FACE_CLEAR = 0.007
LAY_CLEAR = 0.085
LAY_MIN_REACH = 0.45  # lay-down spots closer to the base fold the arm onto itself on the regrasp
M30_TIP_DZ = -.016  # engage the chamfer before releasing a heavy free-standing insertion
CREEP = {"bolt_m30x100": 0.0014}  # measured slide along the pads while carried; used where the play is 2 mm
MAX_PREP = 2
WASHER_TIP_Z = 0.0016  # pad tips above the table when grasping a washer (M33, 5 mm thick)
WASHER_TIP_Z_THIN = 0.0007  # thin washers (< 4 mm: M12/M16/M20): the pads must cover most of the rim
WASHER_TIP_MIN = -0.0015  # retries never put the pad tips further below the assumed table top
EMPTY_CLOSED = 0.073  # gripper reading closed on nothing
WAIT_MAX = 14
WAIT_CHUNK = 2
TD_SEED = np.array([-3.409, -2.132, -2.068, -0.512, 1.571, 0.615])  # top-down branch near HOME
HZ_SEED = np.array([-2.358, -2.342, -1.931, -2.010, 0.784, 3.534])  # horizontal tool, bracket up
GUARD_SCALE = 0.25  # last check before a step is planned: the real limits plus a quarter of the planning margins


def gap_for_cmd(cmd: float) -> float:
    """Finger gap (m) the gripper reaches at command `cmd` with nothing between the pads."""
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
    """Approach horizontal at `approach_yaw`, TCP x straight down (camera bracket up)."""
    return rot_from_axes(x=[0.0, 0.0, -1.0], z=[math.cos(approach_yaw), math.sin(approach_yaw), 0.0])


def _bolt_R(axis: np.ndarray) -> np.ndarray:
    x = axis / np.linalg.norm(axis)
    ref = np.array([0, 0, 1.0]) if abs(x[2]) < 0.9 else np.array([1.0, 0, 0])
    y = np.cross(ref, x)
    y /= np.linalg.norm(y)
    return np.column_stack([x, y, np.cross(x, y)])


def _axis_R(z: np.ndarray, yaw: float = 0.0) -> np.ndarray:
    z = z / np.linalg.norm(z)
    ref = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    if abs(ref @ z) > 0.95:
        ref = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    x = ref - np.dot(ref, z) * z
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


@dataclass
class Grasp:
    R: np.ndarray  # TCP orientation at the grasp (world)
    p: np.ndarray  # TCP position at the grasp (world)
    gap: float  # pad gap at contact
    open_gap: float  # pre-grasp gap
    part_rel_R: np.ndarray = field(default_factory=lambda: np.eye(3))
    part_rel_p: np.ndarray = field(default_factory=lambda: np.zeros(3))
    style: str = ""

    def tcp_for_part(self, R_part: np.ndarray, p_part: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        R = R_part @ self.part_rel_R.T
        return R, p_part - R @ self.part_rel_p

    def part_for_tcp(self, R: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return R @ self.part_rel_R, p + R @ self.part_rel_p


def make_grasp(R, p, gap, open_gap, part_R, part_p, style="") -> Grasp:
    g = Grasp(R, np.asarray(p, float), gap, open_gap, style=style)
    g.part_rel_R = R.T @ part_R
    g.part_rel_p = R.T @ (np.asarray(part_p, float) - g.p)
    return g


# ====================================================================== executor
class NoClearPath(Exception):
    """The current approach cannot be emitted with the observed clearances."""

class Executor:
    """One episode. `perceive(obs, what)` returns a SceneEst (what: "scene" | "part:<name>" | ...)."""

    MAX_RETRIES = 2

    def __init__(self, kin: Kinematics, perceive: Callable, log: Callable | None = None) -> None:
        self.kin = kin
        self.perceive = perceive
        self.log = log or (lambda *a: None)
        self.plan = Plan()
        self.cursor = 0
        self.state = "start"
        self.scene: SceneEst | None = None
        self.goal_i = 0
        self.order: list[GoalEst] = []
        self.grasp: Grasp | None = None
        self.retries = 0
        self.held_part: str = ""
        self.pending: list[str] = []  # extra stages for the current goal (knock, laydown)
        self.done = False
        self.last_q = HOME_Q.copy()
        self.last_g = 1.0
        self._waited = 0
        self.grip_sample = None
        self.grip_quiet = 0
        self.prep_tries = 0
        self.mode = ""
        self.safety_cuts = 0
        self.ik_unsafe = False
        self._ins_off = None
        self.rejected_insertion_yaws = {}
        self.looks = 0
        self.retry_views = 0
        self.released = {}
        self.recovery_counts = {}
        self.finished_step = None
        self.round_checked = False
        self.finish_checks = 0
        self.support_sample = None
        self.fast_layout = None
        self.capture_sample = None
        self.checked_supports = set()
        self.release_views = set()
        self.clear_job = None
        self.clear_attempts = set()
        self.direct_attempts = set()
        self.reoriented_bolts = set()
        self.survey_return = "goal"
        self.reference_counts = {}
        self.expected_placements = 0

    # ------------------------------------------------------------------ chunk interface
    def requires_observation(self):
        return (self.cursor >= len(self.plan.steps) or
                self.plan.steps[self.cursor].tag in ("WAIT", "WAIT_M16", "WAIT_MOUTH", "WAIT_RELEASE", "CHECK_HELD", "CHECK_CLOSE"))

    def next_chunk(self, obs: dict, target: np.ndarray, max_len: int = 16) -> list[Step]:
        if self.cursor >= len(self.plan.steps):
            self.plan = Plan()
            self.cursor = 0
            self.last_q = np.array(target, float)
            guard = 0
            while not self.plan.steps and guard < 6:
                try:
                    self._advance(obs)
                except NoClearPath as exc:
                    self.log(f"[safety] {exc}")
                    self.plan = Plan()
                    self.cursor = 0
                    self.safety_cuts += 1
                    self.hold_q(self.last_q, self.last_g, 3, "clearance_hold")
                    self.state = "retry_insertion" if self.held_part and self.goal_i < len(self.order) and self.order[self.goal_i].seat.startswith("bore_") else "goal"
                guard += 1
            if not self.plan.steps:
                self.hold_q(self.last_q, self.last_g, 4)
            self._safety_pass(self.last_q, self.last_g)
        out = []
        while self.cursor < len(self.plan.steps) and len(out) < max_len:
            st = self.plan.steps[self.cursor]
            if st.tag == "CHECK_CLOSE":
                if out:
                    break
                reading = float(obs["proprio"]["gripper"])
                loaded = EMPTY_CLOSED + .03 < reading < obs_for_gap(self.grasp.open_gap) - .03
                quiet = self.grip_sample is not None and abs(reading - self.grip_sample) < .0025
                self.grip_quiet = self.grip_quiet + 1 if loaded and quiet else 0
                self.grip_sample = reading
                self.cursor += 1
                if self.grip_quiet >= 2:
                    while self.cursor < len(self.plan.steps) and self.plan.steps[self.cursor].tag == "CHECK_CLOSE":
                        self.cursor += 1
                    self.grip_quiet, self.grip_sample = 0, None
                    continue
                return [Step(st.q.copy(), st.grip, "close")]
            if st.tag == "CHECK_HELD":
                if out:
                    break
                self.cursor += 1
                if not self._verify_held(obs):
                    self.plan = Plan()
                    self.cursor = 0
                    self.last_q = np.asarray(target, float).copy()
                    self.last_g = st.grip
                    self._recover_drop(obs)
                continue
            if st.tag in ("WAIT_MOUTH", "WAIT_RELEASE"):
                if out:
                    break
                measured = np.asarray(obs["proprio"]["joint_pos"], float)
                velocity = np.asarray(obs["proprio"]["joint_vel"], float)
                actual, _ = self.tcp_world(measured)
                wanted, _ = self.tcp_world(st.q)
                lateral = np.linalg.norm(actual[:2] - wanted[:2])
                quiet = np.max(np.abs(velocity)) < .004
                if quiet and (st.tag == "WAIT_RELEASE" or lateral < .00030):
                    self._waited = 0
                    self.cursor += 1
                    continue
                self._waited += 1
                return [Step(st.q.copy(), st.grip, "seat_settle")]
            if st.tag in ("WAIT", "WAIT_M16"):
                if out:  # a wait needs a fresh observation: end the chunk here
                    break
                q_meas = np.asarray(obs["proprio"]["joint_pos"], float)
                err = float(np.max(np.abs(q_meas - st.q)))
                if st.tag == "WAIT_M16":
                    velocity = np.max(np.abs(obs["proprio"]["joint_vel"]))
                    ready = velocity < .014 and (err < .004 or self._waited >= WAIT_MAX)
                else:
                    ready = err <= getattr(st, "tol", WAIT_TOL) or self._waited >= WAIT_MAX
                if ready:
                    self._waited = 0
                    self.cursor += 1
                    continue
                # Near convergence between goals, request the next encoder sample
                # after one tick. Keep the same release tolerances.
                ticks = 1 if self.goal_i + 1 < len(self.order) and err < 2 * getattr(st, "tol", WAIT_TOL) else WAIT_CHUNK
                if getattr(self.perceive, "real_robot_mode", False):
                    ticks = 1
                self._waited += ticks
                return [Step(st.q.copy(), st.grip, "wait") for _ in range(ticks)]
            out.append(st)
            self.cursor += 1
            if (self.cursor - 1) in self.plan.barriers:
                break
        if out:
            self.last_q = out[-1].q.copy()
            self.last_g = out[-1].grip
        return out

    def travel_budget(self, tag):
        """Maximum flange travel per control period for this phase of the current goal."""
        if self._independent_fasteners() or self._two_free_bores() or self._m24_tray_pair():
            if self._fast_motion() and (tag in ("lift","knock_up","knock_approach","laydown_turn")
                    or tag.startswith(("approach_", "transport_", "knock_approach_", "laydown_turn_"))):
                return FLANGE_STEP
            if tag in ("approach", "transport", "turn_lift", "pivot_lift", "transfer"):
                return FLANGE_STEP
            if (tag in ("align", "place", "place_slow", "release", "retreat")
                    and self.goal_i < len(self.order) and self.order[self.goal_i].pose == "standing"):
                return .015
            return .0175
        if len(self.order) == 1 and self.order[0].seat == "tray" and not self.order[0].pose and tag == "place":
            return .021
        if (self._air_move(tag) and not self._precise_transit()) or tag in ("approach", "transport", "turn_lift", "pivot_lift", "transfer"):
            return FLANGE_STEP
        if (tag in ("align", "place", "place_slow", "release", "retreat")
                and self.goal_i < len(self.order) and self.order[self.goal_i].pose == "standing"):
            return .015
        return .0175

    def _single_washer_bore(self):
        if len(self.order) != 1:
            return False
        goal = self.order[0]
        part = self.scene.parts.get(goal.part)
        return part is not None and part.kind == "washer" and goal.seat.startswith("bore_")

    def _precise_transit(self):
        # A partially rolled bolt and a washer supporting a second part both need
        # a repeatable pickup attitude. Retain the longer approach there.
        wide_pocket = len(self.order) > 1 and any(goal.seat == "hex_m36" for goal in self.order)
        return (wide_pocket or self._single_washer_bore() or (self.held_part and getattr(self, "narrow_washer", False))
                or getattr(self,"close_assembly",False) or self.mode == "laydown" or self.state == "laid"
                or any(g.on for g in self.order))

    @staticmethod
    def _air_move(tag):
        return (tag in ("approach", "transport", "turn_lift", "pivot_lift", "transfer",
                        "knock_approach", "topple_approach", "laydown_turn") or
                tag.startswith(("approach_", "transport_", "transfer_")))

    def _retime_air(self, start, grip):
        """Sample the feasible joint path by both joint displacement and flange arc length."""
        steps, barriers = self.plan.steps, self.plan.barriers
        output, ends = [], set()
        i = 0
        while i < len(steps):
            first = steps[i]
            j = i + 1
            if self._air_move(first.tag):
                while j < len(steps) and j-1 not in barriers and (steps[j].tag == first.tag or (self._air_move(steps[j].tag) and
                        first.tag.split("_")[0] == steps[j].tag.split("_")[0] and first.tag.split("_")[0] in ("approach","transport"))):
                    j += 1
            segment = steps[i:j]
            planned = segment
            fine_turn = (first.tag in ("turn_lift", "pivot_lift") and self.held_part and self.grasp
                         and self.grasp.style != "direct_lean" and self.order[self.goal_i].seat == "bore_m16")
            far_bore = fine_turn and self.scene.seats[self.order[self.goal_i].seat].xy[0] > .72
            if len(segment) >= 5 and not far_bore:
                joints = np.array([start] + [st.q for st in segment])
                flange = np.array([self.kin.flange(q) for q in joints])
                joint_limit = .0365 if fine_turn else (.041 if first.tag == "turn_lift" else .0485)
                costs = np.maximum(np.max(np.abs(np.diff(joints, axis=0)), axis=1) / joint_limit,
                                   np.linalg.norm(np.diff(flange, axis=0), axis=1) / .0240)
                travel = np.r_[0., np.cumsum(costs)]
                n = max(4, math.ceil(travel[-1]) + 3)
                if n < len(segment) and np.min(costs) > 1e-8:
                    # Preserve the original polyline and stop with a three-tick taper at its endpoint.
                    distance = _profile(n, 3) * travel[-1]
                    indices = np.minimum(np.searchsorted(travel, distance, side="left"), len(segment))
                    grips = np.array([grip] + [st.grip for st in segment])
                    fraction = (distance - travel[indices-1]) / costs[indices-1]
                    sampled = joints[indices-1] + fraction[:,None] * (joints[indices]-joints[indices-1])
                    apertures = grips[indices-1] + fraction * (grips[indices]-grips[indices-1])
                    # Reject shortcuts around a kink. This also bounds corner error at IK branch changes.
                    safe = True
                    for k in range(1, len(distance)):
                        a, b = indices[k-1], indices[k]
                        if b > a:
                            u = (travel[a:b] - distance[k-1]) / (distance[k] - distance[k-1])
                            chord = sampled[k-1] + u[:,None] * (sampled[k]-sampled[k-1])
                            if np.max(np.abs(joints[a:b] - chord)) > .003:
                                left, right = sampled[k-1], sampled[k]
                                gap = self.grasp.gap if self.held_part and self.grasp else max(
                                    gap_for_cmd(apertures[k-1]), gap_for_cmd(apertures[k]))
                                flank = np.linalg.norm(self.kin.flange(left)-self.kin.flange(right))
                                if (flank > .025 or not self._path_ok(left,right) or
                                        not self._pad_sweep_ok(left,[right],gap)):
                                    safe = False
                                    break
                    if safe and self._box_ok(sampled, GUARD_SCALE):
                        planned = [Step(q, float(g), segment[ix-1].tag) for q,g,ix in zip(sampled, apertures, indices)]
                        planned[-1] = segment[-1]
            output.extend(planned)
            if j-1 in barriers:
                ends.add(len(output)-1)
            start, grip = segment[-1].q, segment[-1].grip
            i = j
        self.plan.steps, self.plan.barriers = output, ends

    def _safety_pass(self, q_start, g_start) -> None:
        """Last check of a freshly built plan against the real arm's protective stop (contestants/SAFETY.md):
        every step whose flange travel is over FLANGE_STEP is split into equal joint-space parts, and the plan is
        cut before the first step that would put a joint origin outside the safety box or J1 / J3 out of range."""
        single_washer = self._single_washer_bore()
        calibrated_seats = self._independent_fasteners() or self._two_free_bores() or self._m24_tray_pair()
        empty_approach = self.state == "at_hover" and not self.held_part and self.goal_i < len(self.order)
        # Keep the pickup approach repeatable when a matching nut is already seated.
        matched_m24 = (len(self.order) == 2 and self.order[0].seat == "hex_m24" and self.order[1].seat == "bore_m24"
                       and all(not g.on for g in self.order))
        if not matched_m24 and not single_washer and (not calibrated_seats and (not self._precise_transit() or (empty_approach and
                (not any(g.on for g in self.order) or any(g.on and g.seat == "bore_m30" for g in self.order))))
                or calibrated_seats and empty_approach and self.mode != "laydown"):
            self._retime_air(q_start, g_start)
        kin = self.kin
        steps, barriers = self.plan.steps, self.plan.barriers
        out: list[Step] = []
        nb: set[int] = set()
        prev_q = np.asarray(q_start, float)
        prev_g = float(g_start)
        prev_f = kin.flange(prev_q)
        prev_bad = kin.safety_violation(prev_q, GUARD_SCALE) is not None
        cut = None
        for i, st in enumerate(steps):
            q = np.asarray(st.q, float)
            moved = float(np.max(np.abs(q - prev_q))) > 1e-9
            if moved:
                bad = kin.safety_violation(q, GUARD_SCALE)
                if bad is not None and not prev_bad:
                    cut = (i, st.tag, bad)
                    break
                prev_bad = bad is not None
                f = kin.flange(q)
                budget = self.travel_budget(st.tag)
                k = max(1, int(math.ceil(float(np.linalg.norm(f - prev_f)) / budget)),
                        int(math.ceil(float(np.max(np.abs(q - prev_q))) / .0495)))
                tag = st.tag if st.tag != "WAIT" else "pre_wait"
                for j in range(1, k):
                    a = j / k
                    out.append(Step(prev_q + (q - prev_q) * a, prev_g + (st.grip - prev_g) * a, tag))
                prev_f = f
            out.append(st)
            if i in barriers:
                nb.add(len(out) - 1)
            prev_q, prev_g = q, float(st.grip)
        if cut is not None:
            self.log(f"[safety] plan cut at step {cut[0]}/{len(steps)} ('{cut[1]}'): {cut[2]}")
            self.safety_cuts += 1
            if (self.state in ("at_entry", "placed") and self.goal_i < len(self.order)
                    and self._ins_off and self.grasp and not any(step.tag == "release" for step in out)):
                goal = self.order[self.goal_i]
                key = (goal.part, goal.seat)
                if self._ins_off[0] == key and self.scene.parts[goal.part].kind == "bolt":
                    self.rejected_insertion_yaws.setdefault(key, set()).add(self._ins_off[1])
                    self._ins_off = None
                    self.held_part = goal.part
                    self.state = "retry_insertion"
            for _ in range(2):
                out.append(Step(prev_q.copy(), prev_g, "safety_hold"))
            nb.add(len(out) - 1)
        self.plan.steps = out
        self.plan.barriers = nb

    def _box_ok(self, qs, scale: float = 1.0) -> bool:
        return all(self.kin.safety_violation(q, scale) is None for q in qs)

    def _clear(self, qs) -> bool:
        return all(self._config_ok(q, table_tol=-0.01) for q in qs[1:-1:2])

    def _safe_joint_path(self, q0, q1, fine_turn=False) -> list[np.ndarray]:
        """Joint move q0 -> q1; when its swept joint origins leave the safety box (a long-reach arc bulging past
        the front plane, say), a straight Cartesian line or a route via a waypoint pulled toward the base."""
        q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
        fast_seats = self._independent_fasteners() or (self._two_free_bores() and any(g.seat == "bore_m24" for g in self.order)) or getattr(self, "narrow_landing_goal", None) == self.goal_i
        if fast_seats and self._fast_motion() and not (fine_turn and self.scene.seats[self.order[self.goal_i].seat].xy[0] > .72):
            qs = joint_move(self.kin, q0, q1, v_joint=.044 if fine_turn else .049, ramp=3)
        else:
            qs = joint_move(self.kin, q0, q1, v_joint=.030, ramp=7) if fine_turn else joint_move(self.kin, q0, q1)
        if not qs or self._box_ok(qs, 0.6):
            return qs
        p0, R0 = self.kin.tcp(q0)
        p1, R1 = self.kin.tcp(q1)
        ql, _ok = cart_line(self.kin, q0, p1, R1)
        if ql and float(np.max(np.abs(ql[-1] - q1))) < 0.05:
            ql = ql + joint_move(self.kin, ql[-1], q1)
            if self._box_ok(ql, 0.6) and self._clear(ql):
                self.log("[safety] joint move leaves the box: straight line instead")
                return ql
        Rm = _slerp(R0, R1, 0.5)
        for shrink, dz in ((0.92, 0.04), (0.85, 0.08), (0.78, 0.12), (0.70, 0.18)):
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
                self.log(f"[safety] joint move leaves the box: via a waypoint ({shrink:.2f}, +{dz:.2f} m)")
                return qa + qb
        self.log("[safety] joint move leaves the box and no safe detour was found")
        return qs

    def wait_converged(self, q, g, tol: float | None = None):
        """Hold q until the measured joints are within tol (WAIT_TOL) of it (closed loop, checked per call)."""
        st = Step(np.array(q, float), float(g), "WAIT")
        st.tol = WAIT_TOL if tol is None else tol
        self.plan.steps.append(st)

    def hold_q(self, q, g, n, tag="hold"):
        for _ in range(n):
            self.plan.steps.append(Step(np.array(q, float), float(g), tag))

    # ------------------------------------------------------------------ helpers
    def ik(self, p_world, R, seeds) -> tuple[np.ndarray, bool]:
        best, best_cost = None, np.inf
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
            if self.kin.safety_violation(q) is not None or self.kin.self_clearance(q) < .008:
                unsafe = q
                continue
            cost = float(np.abs(q - ref).max())
            if cost < best_cost:
                best, best_cost = q, cost
        self.ik_unsafe = best is None and unsafe is not None
        if best is None and unsafe is not None:
            return unsafe, False
        if best is None:
            q, ok = self.kin.ik(np.asarray(p_world, float) - W, R, seeds[0], iters=500)
            return wrap_to(q, ref), False
        return best, True

    def tcp_world(self, q) -> tuple[np.ndarray, np.ndarray]:
        p, R = self.kin.tcp(q)
        return p + W, R

    def line(self, q0, p1_world, R1, grip, *, v=0.5, tag="line", grip_to=None) -> np.ndarray:
        p0, R0 = self.tcp_world(q0)
        if grip_to is None and np.linalg.norm(p0 - p1_world) < .0004 and (R1 is None or _angle_between(R0, R1) < .004):
            return np.asarray(q0, float)
        tray = len(self.order) == 1 and self.order[0].seat == "tray" and not self.order[0].pose
        ramp = 2 if tray and tag in ("lift","place","retreat") else 4
        qs, ok = cart_line(self.kin, q0, np.asarray(p1_world, float) - W, R1, v_lin=v, ramp=ramp)
        if not qs:  # no continuous Cartesian path: joint-space move to the end pose instead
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

    def move(self, q0, q1, g0, g1=None, tag="move") -> np.ndarray:
        fine_turn = (tag == "turn_lift" and self.held_part and self.scene.parts[self.held_part].part_id == "bolt_m16x50"
                     and self.order[self.goal_i].seat == "bore_m16")
        qs = self._safe_joint_path(q0, q1, fine_turn)
        n = len(qs)
        g1 = g0 if g1 is None else g1
        for i, q in enumerate(qs):
            g = g0 + (g1 - g0) * min(1.0, (i + 1) / max(1, min(n, 6)))
            self.plan.steps.append(Step(q, g, tag))
        return np.asarray(q1, float)

    def grip_ramp(self, q, g0, g1, n, tag="grip"):
        for k in range(1, n + 1):
            self.plan.steps.append(Step(np.array(q, float), g0 + (g1 - g0) * k / n, tag))

    def end_q(self) -> np.ndarray:
        return self.plan.steps[-1].q.copy() if self.plan.steps else self.last_q.copy()

    def end_g(self) -> float:
        return self.plan.steps[-1].grip if self.plan.steps else self.last_g

    def lift_to(self, z_world: float, v=0.5, grip=None) -> np.ndarray:
        q0 = self.end_q()
        p, R = self.tcp_world(q0)
        if p[2] >= z_world - 1e-3:
            return q0
        return self.line(q0, [p[0], p[1], z_world], R, self.end_g() if grip is None else grip, v=v, tag="lift")

    def transfer(self, q_goal, g_goal, *, z_safe=None, tag="transfer") -> np.ndarray:
        """Collision-checked joint move to q_goal (gripper ramping to g_goal): goes straight when the swept
        gripper, held part and arm stay clear of the fixture and table; else via raised points."""
        q0 = self.end_q()
        g0 = self.end_g()
        q_goal = np.asarray(q_goal, float)
        # an empty gripper may be part-open: check its pads at the start and end gaps too (fully open is
        # the highest pad pose, not the lowest)
        gaps = None if self.held_part else (gap_for_cmd(g0), gap_for_cmd(g_goal))
        near_parts = bool(self.released or getattr(self, "loose_neighbours", ()))
        gap = self.grasp.gap if self.held_part and self.grasp else max(gaps or (0.,))
        swept = not near_parts or self._pad_sweep_ok(q0, [q_goal], gap)
        if self._path_ok(q0, q_goal, gaps=gaps) and swept:
            return self.move(q0, q_goal, g0, g_goal, tag)
        if self._independent_fasteners() and not self.held_part and self._short_transfer(q0,q_goal,g0,g_goal,gaps,tag):
            return q_goal
        p0, R0 = self.tcp_world(q0)
        p1, R1 = self.tcp_world(q_goal)
        if self.held_part and near_parts and not swept:
            raised = p0 + np.array([0., 0., .070])
            lift, ok = cart_line(self.kin, q0, raised - W, R0, v_lin=.25)
            if ok and lift and self._box_ok(lift, .6) and self._pad_sweep_ok(q0, lift, gap):
                for yaw in (0., math.pi / 4, -math.pi / 4, math.pi / 2, -math.pi / 2):
                    qturn, ok = self.ik(raised, _rot_axis(np.array([0., 0., 1.]), yaw) @ R0, [lift[-1]])
                    if (ok and self._path_ok(lift[-1], qturn) and self._path_ok(qturn, q_goal)
                            and self._pad_sweep_ok(lift[-1], [qturn, q_goal], gap)):
                        self.plan.extend(lift, g0, tag + "_lift")
                        self.move(lift[-1], qturn, g0, tag=tag + "_yaw")
                        return self.move(qturn, q_goal, g0, g_goal, tag)
        # First try clearing the previous fixture vertically and crossing directly
        # to the next hover. The existing routes remain available at crowded seats.
        if not (self._independent_fasteners() or self._two_free_bores() or self._m24_tray_pair()) and not self._precise_transit() and tag in ("approach", "transport", "knock_approach", "topple_approach"):
            for rise in (.035, .065):
                above = p0 + np.array([0., 0., rise])
                raised, reached = cart_line(self.kin, q0, above-W, R0, v_lin=.38)
                if (reached and raised and self._box_ok(raised, .6)
                        and self._pad_sweep_ok(q0, raised, gap)
                        and self._path_ok(raised[-1], q_goal, gaps=gaps)
                        and self._pad_sweep_ok(raised[-1], [q_goal], gap)
                        and self._box_ok([raised[-1] + t*(q_goal-raised[-1]) for t in np.linspace(0,1,20)], .6)):
                    self.plan.extend(raised, g0, tag+"_up")
                    return self.move(raised[-1], q_goal, g0, g_goal, tag)
        for dz in ((.06, .11, .17, .24, .32) if self._precise_transit() or self._independent_fasteners() or self._m24_tray_pair() else (.020, .06, .11, .17, .24, .32)):
            za = max(p0[2], p1[2]) + dz
            qa, oka = self.ik(np.array([p0[0], p0[1], za]), R0, [q0])
            qb, okb = self.ik(np.array([p1[0], p1[1], za]), R1, [q_goal, qa])
            if not (oka and okb):
                continue
            # the vertical legs end at given poses near the table: legacy 0.08 rad sampling there
            if (self._path_ok(q0, qa, step=0.08, gaps=gaps) and self._path_ok(qa, qb, gaps=gaps)
                    and self._path_ok(qb, q_goal, step=0.08, gaps=gaps)):
                q = self.line(q0, [p0[0], p0[1], za], R0, g0, v=0.5, tag=tag + "_up")
                q = self.move(q, qb, g0, g_goal, tag)
                return self.line(q, p1, R1, g_goal, v=0.45, tag=tag + "_down")
        # via HOME, a clear pose well inside the safety box: a short lift, over HOME, then down onto q_goal
        q = self._via_home(q0, q_goal, g0, g_goal, gaps, tag)
        if q is not None:
            return q
        if tag == "approach" and self.released:
            raise NoClearPath("no clear open-gripper approach")
        # nothing passes the check: the highest reachable raised route still beats sweeping through the obstacle
        # (a direct 'laydown_turn' sweep hit 275 N / 993 W)
        for dz in (0.32, 0.24, 0.16, 0.10):
            za = max(p0[2], p1[2]) + dz
            qa, oka = self.ik(np.array([p0[0], p0[1], za]), R0, [q0])
            qb, okb = self.ik(np.array([p1[0], p1[1], za]), R1, [q_goal, qa])
            if oka and okb:
                self.log(f"[plan] transfer '{tag}': no fully clear path; going over at +{dz:.2f} m")
                q = self.line(q0, [p0[0], p0[1], za], R0, g0, v=0.5, tag=tag + "_up")
                q = self.move(q, qb, g0, g_goal, tag)
                return self.line(q, p1, R1, g_goal, v=0.45, tag=tag + "_down")
        self.log(f"[plan] transfer '{tag}': no clear path found; moving directly")
        return self.move(q0, q_goal, g0, g_goal, tag)

    def _safe_offset_line(self, q, offsets, grip, *, v=0.4, tag="retreat") -> np.ndarray:
        """Straight TCP line from FK(q) by the first offset (world, m) whose end pose is inside the safety box
        with margins (a level tool backing off along -approach can push wrist 2 through a side plane)."""
        p, R = self.tcp_world(q)
        guarded = tag == "retreat" and self.held_part and (self.released or self.scene.parts[self.held_part].kind == "bolt")
        extra = None
        if guarded:
            goal = self.order[self.goal_i]
            seat = self.scene.seats.get(goal.seat)
            if seat and seat.kind == "hole_vertical" and self.scene.parts[self.held_part].kind == "bolt":
                kit = KIT[self.scene.parts[self.held_part].part_id]
                extra = (seat.xy,seat.top_z+kit["head_height"],kit["across_flats"]*.5)
        for off in offsets:
            _qe, ok = self.ik(p + off, R, [q])
            if ok and guarded:
                path, ready = cart_line(self.kin,q,p + off - W,R,v_lin=v)
                ok = ready and self._pad_sweep_ok(q,path,gap_for_cmd(grip),extra)
            if ok:
                if off is not offsets[0]:
                    self.log(f"[safety] '{tag}' re-aimed inside the box")
                return self.line(q, p + off, R, grip, v=v, tag=tag)
        if guarded:
            self.hold_q(q,grip,2,"clearance_hold")
            return q
        return self.line(q, p + offsets[-1], R, grip, v=v, tag=tag)

    def _via_home(self, q0, q_goal, g0, g_goal, gaps, tag) -> np.ndarray | None:
        p0, R0 = self.tcp_world(q0)
        p1, R1 = self.tcp_world(q_goal)
        qa, up = np.asarray(q0, float), None
        for dz in (0.08, 0.05, 0.03):
            q_up, ok = self.ik(p0 + np.array([0, 0, dz]), R0, [q0])
            if ok and self._path_ok(q0, q_up, step=0.08, gaps=gaps):
                qa, up = q_up, p0 + np.array([0, 0, dz])
                break
        if not self._path_ok(qa, HOME_Q, gaps=gaps):
            return None
        for dz in (0.16, 0.10, 0.06):
            qb, okb = self.ik(p1 + np.array([0, 0, dz]), R1, [q_goal, HOME_Q])
            if not okb:
                continue
            if self._path_ok(HOME_Q, qb, gaps=gaps) and self._path_ok(qb, q_goal, step=0.08, gaps=gaps):
                self.log(f"[plan] transfer '{tag}': via HOME")
                q = self.line(q0, up, R0, g0, v=0.3, tag=tag + "_up") if up is not None else qa
                q = self.move(q, HOME_Q, g0, g0, tag)
                q = self.move(q, qb, g0, g_goal, tag)
                return self.line(q, p1, R1, g_goal, v=0.3, tag=tag + "_down")
        return None

    def _path_ok(self, q0, q1, n: int | None = None, step: float = 0.03, gaps=None) -> bool:
        """Interior samples only (the endpoints are given poses, e.g. a grasp with the pads near the table)."""
        q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
        if n is None:  # every 0.03 rad (~2 cm at the tool): 0.08 rad let a pad clip a fixture corner (202 N)
            n = int(np.clip(np.max(np.abs(q1 - q0)) / step, 3, 80))
        for t in np.linspace(0.0, 1.0, n + 2)[1:-1]:
            if not self._config_ok(q0 + (q1 - q0) * t, table_tol=0.0 if 0.15 < t < 0.85 else -0.01, gaps=gaps):
                return False
        return True

    def _config_ok(self, q, margin: float = 0.012, table_tol: float = 0.0, gaps=None) -> bool:
        """Gripper envelope, held part and arm primitives above the table and off the fixture block."""
        if self.kin.self_clearance(q) < .012:
            return False
        p, R = self.tcp_world(q)
        pts = [p + R @ v for v in self._tool_points(gaps)]
        frames = self.kin.geom_frames(q)
        for name in ("wrist_1_collision", "wrist_2_collision", "wrist_3_collision", "forearm_collision"):
            c, Rg = frames[name]
            c = c + W
            r = 0.05
            pts += [c + np.array([0, 0, -r])]
        fx = self.scene.fixture if self.scene is not None else FixturePose()
        hx, hy = footprint_half()
        for pt in pts:
            for centre, height, radius in self.released.values():
                if pt[2] < height + margin and np.linalg.norm(pt[:2] - centre) < radius + margin:
                    return False
            if pt[2] < 0.004 + table_tol:
                return False
            lx, ly = fx.to_local(pt[:2])
            if abs(lx) < hx + margin and abs(ly) < hy + margin and pt[2] < BLOCK_TOP + margin:
                # over the tray (fixture local x < -26 mm) the walls are only 22 mm high
                bx0 = FIXTURE_BLOCK_X0
                if lx < bx0 - margin and pt[2] > TRAY_WALL_TOP + margin:
                    continue
                return False
        return True

    def _pad_clearance(self, q, gap, extra=None):
        """Signed clearance of the actual open pads from fixture walls and previously released parts."""
        pos, rot = self.tcp_world(q)
        ztip = zfar_for_gap(gap)
        points = np.array([[x, sign*(gap*.5+t), ztip-z] for sign in (-1,1)
                           for x in (-.0135, 0., .0135) for t in (0., .009) for z in (0., .015, .032)])
        # The parallel linkage's outer followers extend past the pad edges during approach.
        hull = _HULL_POINTS[int(np.argmin(np.abs(_HULL_GAPS-gap)))]
        points = np.vstack((points,hull)) @ rot.T + pos
        fx = self.scene.fixture
        offsets = points[:,:2] - np.array([fx.x, fx.y])
        c,s = math.cos(fx.yaw), math.sin(fx.yaw)
        x = offsets[:,0]*c + offsets[:,1]*s
        y = -offsets[:,0]*s + offsets[:,1]*c
        z = points[:,2]
        block = np.maximum.reduce((-.026-x, x-.125, np.abs(y)-.115, z-BLOCK_TOP))
        wall = np.maximum.reduce((-.125-x, x+.026, np.abs(y)-.115, z-TRAY_WALL_TOP,
                                  np.minimum.reduce((x+.121, -.026-x, .111-np.abs(y)))))
        clearance = min(float(block.min()), float(wall.min()))
        objects = list(self.released.values())
        if extra is not None:
            objects.append(extra)
        for centre,height,radius in getattr(self,"loose_neighbours",()):
            objects.append((centre,height,radius))
        for centre, height, radius in objects:
            cylinder = np.maximum(np.linalg.norm(points[:,:2]-centre,axis=1)-radius,z-height)
            clearance = min(clearance,float(cylinder.min()))
        return clearance

    def _pad_sweep_ok(self, q0, qs, gap, extra=None):
        start = self._pad_clearance(q0,gap,extra)
        floor = min(.0005,start-.00025)
        prev = q0
        for q in qs:
            n = max(1,int(math.ceil(np.max(np.abs(q-prev))/.015)))
            for t in range(1,n+1):
                if self._pad_clearance(prev + (q-prev)*(t/n),gap,extra) < floor:
                    return False
            prev = q
        return True

    def _tool_points(self, gaps=None) -> list[np.ndarray]:
        """Sample points (TCP frame) of the gripper envelope, open pads and the held part."""
        g = self.grasp
        held = g is not None and self.held_part
        pts = []
        for gap in ((g.gap,) if held else (gaps if gaps else (.13,))):
            zf = zfar_for_gap(gap)
            half = 0.5 * gap + 0.0075
            pts += [np.array([sx, sy, zf]) for sx in (-0.0135, 0.0135) for sy in (-half, half)]
            pts += [np.array([sx, sy, zf - 0.025]) for sx in (-0.0135, 0.0135) for sy in (-half, half)]  # pad mid
        pts += [np.array([sx, sy, 0.03]) for sx in (-0.02, 0.02) for sy in (-0.085, 0.085)]  # finger links
        pts += [np.array([sx, sy, -0.06]) for sx in (-0.045, 0.045) for sy in (-0.045, 0.045)]  # palm
        pts += [np.array([-0.14, 0.0, -0.07]), np.array([-0.14, 0.045, -0.07]), np.array([-0.14, -0.045, -0.07])]
        if self.held_part and g is not None:
            part = self.scene.parts[self.held_part]
            k = KIT[part.part_id]
            Rr, pr = g.part_rel_R, g.part_rel_p
            if part.kind == "bolt":
                d = bolt_dims(part.part_id)
                for x in (d["head_x"] + 0.5 * d["hh"], d["tip_x"], 0.0):
                    for r in (np.zeros(3), Rr[:, 1] * 0.5 * d["af"], -Rr[:, 1] * 0.5 * d["af"],
                              Rr[:, 2] * 0.5 * d["af"], -Rr[:, 2] * 0.5 * d["af"]):
                        pts.append(pr + Rr[:, 0] * x + r)
            else:
                rad = 0.5 * (k.get("outer_diameter") or k["across_flats"] * 1.155)
                th = k["thickness"]
                for a in np.linspace(0, 2 * math.pi, 8, endpoint=False):
                    v = Rr[:, 0] * math.cos(a) + Rr[:, 1] * math.sin(a)
                    for h in (-0.5 * th, 0.5 * th):
                        pts.append(pr + v * rad + Rr[:, 2] * h)
        return pts

    # ------------------------------------------------------------------ state machine
    def contact_retreat(self, measured, grip, obs):
        if self.scene is None:
            return False
        current = self.order[self.goal_i] if self.goal_i < len(self.order) else None
        was_held = self.held_part
        if current and self.grasp and self.state in ("at_entry", "at_preplace", "placed", "closed", "laid", "blocker_cleared"):
            opening = float(obs["proprio"]["gripper"])
            if (grip < cmd_for_gap(self.grasp.gap + .005)
                    and EMPTY_CLOSED+.03 < opening < obs_for_gap(self.grasp.open_gap)-.03):
                self.held_part = current.part
        pos, rot = self.tcp_world(measured)
        end = pos + np.array([0., 0., .04])
        path, ok = cart_line(self.kin, measured, end-W, rot, v_lin=.10)
        if not ok or not path or np.linalg.norm(self.tcp_world(path[-1])[0]-end) > .002:
            self.held_part = was_held
            return False
        gap = gap_for_cmd(grip)
        if not (self._box_ok(path, GUARD_SCALE) and self._pad_sweep_ok(measured, path, gap)
                and all(self._config_ok(q, margin=0., table_tol=-.002, gaps=(gap,)) for q in path)):
            self.held_part = was_held
            return False
        self.contact_next = "goal"
        if self.state == "closed":
            self.contact_next = "closed"
        elif self.held_part and self.grasp and grip < cmd_for_gap(self.grasp.open_gap) - .02 and self._verify_held(obs):
            self.contact_next = "held"
        elif self.state == "placed":
            self.contact_next = "placed"
        self.last_q, self.last_g = measured.copy(), grip
        self.plan, self.cursor, self._waited = Plan(), 0, 0
        self.plan.steps.extend(Step(q, grip, "contact_retreat") for q in path)
        self.wait_converged(path[-1], grip, tol=.004)
        self.plan.barrier()
        cuts = self.safety_cuts
        self._safety_pass(measured, grip)
        if self.safety_cuts != cuts:
            self.plan, self.cursor = Plan(), 0
            self.held_part = was_held
            return False
        self.state = "contact_resume"
        return True

    def _advance(self, obs: dict) -> None:
        st = self.state
        self.log(f"[exec] state={st} goal={self.goal_i}")
        if st == "retry_insertion":
            if self._verify_held(obs):
                self._transport(self.order[self.goal_i])
                self.state = "at_preplace"
            else:
                self._recover_drop(obs)
            return
        if st == "contact_resume":
            if self.scene is None:
                self.state = "start"
            elif self.contact_next == "closed":
                self.state = "closed"
            elif self.contact_next == "held" and self._verify_held(obs):
                goal = self.order[self.goal_i]
                if self.clear_job and self.clear_job[0] == goal.part:
                    self._park_blocker(self.scene.parts[goal.part])
                else:
                    self._transport(goal)
                    self.state = "at_preplace"
            elif self.contact_next == "placed":
                self.state = "placed"
            else:
                self.held_part = ""
                self._refresh_remaining(obs)
                self.state = "goal"
            return
        if st == "resurvey":
            self._refresh_remaining(obs)
            self.state=self.survey_return
            return
        if st == "blocker_cleared":
            name,spot=self.clear_job
            self.order.pop(self.goal_i)
            self.clear_job=None
            self.scene.parts[name].pos[:2]=spot
            self.held_part=""
            self.retries=0
            self.scene=self.perceive(obs,"scene_update",self.scene)
            self.state="goal"
            return
        if st == "start":
            from .lang_order import survey_requirements
            self.expected_placements, self.reference_counts = survey_requirements(obs.get("instruction", ""))
        if st in ("start", "looking"):
            self._scene_instruction = obs.get("instruction", "")
            self.scene = self.perceive(obs, "scene") if st == "start" else self.perceive(obs, "expand_scene", self.scene)
            from .instruction import normalize_goal_text
            normalized = normalize_goal_text(self._scene_instruction, self.scene.parts.values())
            if re.search(r"\bthe other (?:nut|bolt|washer)\b", self._scene_instruction, re.I) and normalized != self._scene_instruction:
                from .lang_order import survey_requirements
                self.expected_placements, self.reference_counts = survey_requirements(normalized)
            if self.looks < 4 and self._needs_view(obs.get("instruction","")):
                if self._move_toward_missing():
                    self.state = "looking"
                    return
            self.order = self._order_goals(self.scene)
            bores = [g for g in self.order if g.seat.startswith("bore_")]
            self.close_assembly = (len(bores) > 1 or any(
                self.scene.parts[g.part].part_id == "bolt_m24x70" and self.scene.parts[g.part].pose != "lying"
                for g in bores if g.part in self.scene.parts))
            self.lean_observations = {}
            for g in bores:
                part = self.scene.parts.get(g.part)
                if part and part.part_id=="bolt_m16x50" and part.pose=="leaning" and not g.on:
                    fit = self.perceive(obs, "lean_axis:" + g.part, self.scene)
                    if fit is not None and fit[1] @ part.axis > .94:
                        self.lean_observations[g.part] = fit
            self.goal_i = 0
            self.state = "goal"
            return
        if st == "goal":
            if self.goal_i >= len(self.order):
                if self.finished_step is None:
                    self.finished_step = int(obs["step"])
                self.state = "finished"
                return
            self._begin_goal(obs)
            return
        if st == "at_hover":
            self._refine_and_grasp(obs)
            return
        if st == "closed":
            self._check_grasp_and_transport(obs)
            return
        if st == "at_nut_release":
            self._align_held_nut_for_release(obs)
            return
        if st in ("at_preplace", "at_entry"):
            self._place(obs)
            return
        if st == "placed":
            goal = self.order[self.goal_i]
            part = self.scene.parts[goal.part]
            old_centre = self.scene.placed_centres.get(goal.part)
            bounced = self.perceive(obs, "placement:" + goal.part, self.scene)
            observed = self.scene.placed_centres.get(goal.part)
            check = (self.goal_i, self.recovery_counts.get(goal.part, 0))
            if (self.goal_i+1 < len(self.order) and goal.seat and goal.seat != "tray"
                    and (bounced is not None or (part.kind == "washer" and old_centre is not None
                                                 and observed is old_centre)) and check not in self.release_views
                    and int(obs["step"]) < 1000):
                self.release_views.add(check)
                if self._move_toward_missing(self.scene.seats[goal.seat].xy):
                    return
                self.hold_q(self.end_q(), self.end_g(), 16, "verify_release")
                return
            support = any(g.on == goal.part for g in self.order[self.goal_i+1:])
            if support and self.support_sample is None:
                self.support_sample = (goal.part, bounced)
                self.hold_q(self.end_q(), self.end_g(), 4, "settle")
                return
            if support and self.support_sample is not None:
                _, previous = self.support_sample
                self.support_sample = None
                if bounced is not None and (previous is None or np.linalg.norm(previous.pos[:2]-bounced.pos[:2]) > .003):
                    bounced = None
            if bounced is not None and int(obs["step"]) < 1050 and not self.recovery_counts.get(goal.part, 0):
                self.released.pop(goal.part,None)
                self.recovery_counts[goal.part] = self.recovery_counts.get(goal.part, 0) + 1
                self.scene.parts[goal.part] = bounced
                self.state = "goal"
                return
            if part.kind == "bolt" and goal.seat:
                seat = self.scene.seats[goal.seat]
                if goal.pose == "standing":
                    self.released[goal.part] = (self.scene.placed_centres.get(goal.part,seat.xy), seat.floor_z + bolt_dims(part.part_id)["full"], footprint(part.part_id) if part.pose=="leaning" else KIT[part.part_id]["across_flats"] / math.sqrt(3))
                elif seat.kind == "hole_vertical":
                    self.released[goal.part] = (seat.xy, seat.top_z + KIT[part.part_id]["head_height"], .022)
            if part.kind in ("nut","washer") and goal.seat:
                seat=self.scene.seats[goal.seat];k=KIT[part.part_id]
                centre=self.scene.placed_centres.get(goal.part,seat.xy)
                top=(seat.top_z+k["thickness"] if part.kind=="washer" and seat.kind=="hole_vertical" else seat.floor_z+k["thickness"])
                self.released[goal.part]=(centre,top,footprint(part.part_id))
            if (len(self.order) == self.expected_placements == 1 and goal.seat == "tray"
                    and goal.pose == "standing" and getattr(self.perceive, "upright_release", "") == goal.part
                    and float(obs["proprio"]["gripper"]) > obs_for_gap(self.grasp.gap + .008)):
                self.round_checked = True
            self.goal_i += 1
            self.retries = 0
            self.prep_tries = 0
            self.held_part = ""
            self.state = "goal"
            self.perceive.completed = {g.part: self.scene.placed_centres.get(g.part, self.scene.seats[g.seat].xy)
                                      for g in self.order[:self.goal_i] if g.seat in self.scene.seats}
            if self.goal_i < len(self.order):
                self.scene = self.perceive(obs, "scene_update", self.scene)
            if (self.goal_i < len(self.order) or self.expected_placements > self.goal_i) and self.looks < 4:
                pending_unseen = any(g.part not in self.perceive.seen_in_update for g in self.order[self.goal_i:])
                if pending_unseen or self._needs_view(obs.get("instruction", "")):
                    self._survey_again()
            return
        if st == "local_landing":
            if not self._capture_ready(obs):
                self.hold_q(self.end_q(),self.end_g(),1,"camera_settle")
                return
            target = self.order[self.goal_i].part
            if not self.perceive(obs,"landing:"+target,self.scene) and self._survey_again():
                return
            self.state = "goal"
            return
        if st == "knocked" or st == "laid":
            active = self.order[self.goal_i] if self.goal_i < len(self.order) else None
            predicted = self.scene.parts.get(active.part) if active else None
            landing = predicted.pos.copy() if st == "laid" and predicted and predicted.pose == "lying" else None
            self.scene = self.perceive(obs, "scene_update", self.scene)
            if landing is not None:
                part = self.scene.parts[active.part]
                if (part.pose == "leaning" and self.scene.fixture_distance(landing[:2]) > footprint(part.part_id)
                        and np.linalg.norm(landing[:2] - part.pos[:2]) < .09):
                    part.pose, part.pos, part.conf = "lying", landing, .45
            # the wrist looks at the drop zone right after the re-orientation: measure the part there too
            goal = self.order[self.goal_i] if self.goal_i < len(self.order) else None
            if goal is not None:
                previous = self.perceive.wrist_refined.get(goal.part)
                sc = self.perceive(obs, "refine:" + goal.part, self.scene)
                if isinstance(sc, SceneEst):
                    self.scene = sc
                available = self.perceive.wrist_refined.get(goal.part)
                if (self._independent_fasteners() and not getattr(self.perceive, "real_robot_mode", False)
                        and available is previous and self._local_landing_view(self.scene.parts[goal.part])):
                    self.state = "local_landing"
                    return
            self.state = "goal"
            return
        if st == "finished":
            step = int(obs["step"])
            if not self.round_checked and step < 1100:
                delay = (15, 40, 80)[self.finish_checks]
                if step - self.finished_step < delay:
                    self.hold_q(self.end_q(), self.end_g(), min(16, delay - (step - self.finished_step)), "done")
                    return
                self.finish_checks += 1
                self.round_checked = self.finish_checks == 3
                wire = str(obs.get("task_id", ""))
                hidden = wire in ("1", "2", "3", "4")
                local = os.getenv("RC_RECOVER") == "all" and wire not in ("bolt_to_tray", "bolt_and_nut_to_fixture")
                remaining = list(self.scene.goals)
                if hidden or local:
                    # Re-read the current three images and all three goal images.
                    fresh = self.perceive(obs, "scene")
                    identities = {}
                    for name, current in fresh.parts.items():
                        same = [p for p in self.scene.parts.values() if p.part_id == current.part_id]
                        if len(same) == 1 and sum(p.part_id == current.part_id for p in fresh.parts.values()) == 1:
                            identities[name] = same[0].name
                        elif not same and name not in self.scene.parts:
                            identities[name] = name
                            self.scene.parts[name] = current
                    goals = {g.part: g for g in remaining}
                    for g in fresh.goals:
                        if len(goals) >= self.expected_placements and self.expected_placements > 0 and identities.get(g.part) not in goals:
                            continue
                        if g.part in identities and (not g.on or g.on in identities):
                            name = identities[g.part]
                            goals[name] = GoalEst(name, g.seat, identities.get(g.on, ""), g.pose)
                    self.scene.goals = list(goals.values())
                    remaining = self._order_goals(self.scene)
                retry = []
                for g in remaining:
                    if g.part not in self.scene.parts:
                        continue
                    new_goal=all(h.part!=g.part for h in self.order)
                    missed = self.perceive(obs, "placement:" + g.part, self.scene)
                    if missed is not None or new_goal:
                        if missed is not None:
                            self.scene.parts[g.part] = missed
                        self.released.pop(g.part, None)
                        retry.append(g)
                if retry:
                    self.finished_step = None
                    self.goal_i = len(self.order)
                    self.order.extend(retry)
                    self.retries = self.prep_tries = 0
                    self.done = False
                    self.state = "goal"
                    return
            self.done = True
            self.hold_q(self.end_q(), self.end_g(), 8, "done")
            return
        raise RuntimeError(f"unknown state {st}")

    def _refresh_remaining(self, obs):
        before=list(self.order[self.goal_i:])
        self.scene=self.perceive(obs,"expand_scene",self.scene)
        seen={g.part for g in self.order[:self.goal_i]} | set(self.released)
        remaining=[]
        for g in before+self._order_goals(self.scene):
            if self.expected_placements and len(seen) >= self.expected_placements and g not in before:
                continue
            if g.part not in seen:
                remaining.append(g)
                seen.add(g.part)
        self.order[self.goal_i:]=remaining

    def _capture_ready(self, obs):
        q = self.end_q()
        measured = np.asarray(obs["proprio"]["joint_pos"], float)
        current = int(obs["step"])
        stationary = (np.max(np.abs(obs["proprio"]["joint_vel"])) < .03 and np.max(np.abs(measured-q)) <= WAIT_TOL)
        # The camera pose is reconstructed from measured joints. Compare two encoder
        # samples at the same hold target to reject an image from before the stop.
        previous = self.capture_sample
        self.capture_sample = (current, q.copy(), measured.copy()) if stationary else None
        return (stationary and previous is not None and previous[0] == current - 1
                and np.max(np.abs(previous[1]-q)) < 1e-6
                and np.max(np.abs(previous[2]-measured)) <= WAIT_TOL)

    def _local_landing_view(self, part):
        from .geometry import wrist_cam
        q0, grip = self.end_q(), self.end_g()
        candidates = []
        for yaw in (self._current_yaw_y() - math.pi/2, 0., math.pi/2, math.pi, -math.pi/2):
            rotation = topdown(yaw)
            point = np.r_[part.pos[:2], .24]
            q, ok = self.ik(point, rotation, [q0, TD_SEED])
            if not ok:
                continue
            cam = wrist_cam(self.kin, q)
            # Place the camera optical centre 24 cm above the landing plane.
            point[2] += part.pos[2] + .24 - cam.pos[2]
            q, ok = self.ik(point, rotation, [q])
            if not ok:
                continue
            centre = wrist_cam(self.kin, q).on_plane_z([320.,180.], part.pos[2])
            if centre is None:
                continue
            point[:2] += part.pos[:2] - centre[:2]
            q, ok = self.ik(point, rotation, [q, q0])
            gap = gap_for_cmd(grip)
            if ok and self._path_ok(q0, q, gaps=(gap,gap)) and self._pad_sweep_ok(q0,[q],gap):
                candidates.append((float(np.max(np.abs(q-q0))),q))
        if not candidates:
            return False
        target = min(candidates, key=lambda c:c[0])[1]
        self.move(q0, target, grip, tag="approach")
        self.wait_converged(target, grip)
        self.plan.barrier()
        return True

    def _survey_again(self, return_to="goal"):
        if self.looks<4 and self._move_toward_missing():
            self.survey_return=return_to
            self.state="resurvey"
            return True
        return False

    def _order_goals(self, scene: SceneEst) -> list[GoalEst]:
        goals = list(scene.goals)
        # bases first: a goal whose part is the `on` of another goal goes before it
        ordered: list[GoalEst] = []
        remaining = goals[:]
        while remaining:
            for g in remaining:
                deps = [h for h in remaining if h is not g and g.on and h.part == g.on]
                if not deps:
                    ordered.append(g)
                    remaining.remove(g)
                    break
            else:
                ordered.extend(remaining)
                break
        return ordered

    # ------------------------------------------------------------------ goal start
    def _begin_goal(self, obs) -> None:
        self.mode = ""
        goal = self.order[self.goal_i]
        if goal.on and goal.on in self.released and goal.on not in self.checked_supports:
            self.checked_supports.add(goal.on)
            base = next((h for h in self.order[:self.goal_i] if h.part == goal.on), None)
            if base and base.seat and self.scene.parts[base.part].kind == "washer":
                missed = self.perceive(obs, "placement:" + base.part, self.scene)
                if missed is not None and np.linalg.norm(missed.pos[:2]-self.scene.seats[base.seat].xy) > .0043:
                    self.scene.parts[base.part] = missed
                    self.scene.placed_centres.pop(base.part, None)
                    self.released.pop(base.part, None)
                    self.perceive.completed.pop(base.part, None)
                    self.order.insert(self.goal_i, base)
                    return
        part = self.scene.parts.get(goal.part)
        if part is None:
            self._retry_observation(obs, goal.part)
            return
        seat = self.scene.seats.get(goal.seat) if goal.seat else None
        needs_flat_nut = part.kind == "nut" and part.pose == "on_edge" and seat is not None and seat.kind == "hex_pocket"
        needs_lying_bolt = (part.kind == "bolt" and part.pose in ("standing", "leaning") and seat is not None
                            and seat.kind == "hole_vertical")
        if needs_lying_bolt:
            self.reoriented_bolts.add(part.name)
        crowded_landing = (
            len(self.order) == 2 and part.pose == "leaning" and part.part_id == "bolt_m30x100"
            and not getattr(self.perceive, "real_robot_mode", False)
            and any(other.name != part.name and np.linalg.norm(other.pos[:2] - part.pos[:2])
                    < bolt_dims(part.part_id)["full"] + .045 for other in self.scene.parts.values())
        )
        self.narrow_landing_goal = self.goal_i if crowded_landing else None
        if (needs_lying_bolt and part.pose == "leaning" and part.part_id == "bolt_m30x100"
                and (len(self.order) == 1 or crowded_landing) and not goal.on and goal.part not in self.direct_attempts):
            self.direct_attempts.add(goal.part)
            if self._pick_leaning_shank(obs, part):
                return
        if needs_flat_nut or needs_lying_bolt:
            self.prep_tries += 1
            if self.prep_tries > MAX_PREP:
                self.log(f"[exec] re-observing {goal.part} after {MAX_PREP} orientation attempts")
                self.prep_tries = 0
                self._defer_and_view(goal.part)
                return
        if needs_flat_nut:
            if self._knock_over(part):
                self.state = "knocked"
                return
            # A guarded edge pinch can turn the nut in free space when neither push is reachable.
        if needs_lying_bolt:
            if part.pose == "standing" and self._topple(part):
                self.state = "laid"
                return
            self._lay_down(part)
            return
        self.grasp = self._choose_grasp(part, goal)
        self.direct_tray = (part.kind=="bolt" and part.pose=="lying" and len(self.order)==1 and goal.seat=="tray" and not goal.pose and
                            self.retries==0 and self.retry_views==0 and
                            part.name in getattr(self.perceive,"tray_agreement",set()))
        if not self._approach(self.grasp):
            if self.clear_job is None and self._clear_blocker(goal,part):
                return
            self._retry_observation(obs, goal.part)
            return
        if self.direct_tray:
            self._refine_and_grasp(obs)
        else:
            self.state = "at_hover"

    def _needs_view(self, instruction):
        from .spatial_instruction import CLUTTER, parse
        from .lang_order import needs_reference_view
        if not self.scene.goals or self.perceive.last_fixture is None:
            return True
        from .instruction import normalize_goal_text
        observed = {g.part for g in getattr(self.perceive, "image_goals", ()) or ()}
        if not self.goal_i and needs_reference_view(
                normalize_goal_text(instruction, self.scene.parts.values()), self.scene, observed):
            return True
        if len({g.part for g in self.scene.goals}) < self.expected_placements:
            return True
        for kind, count in self.reference_counts.items():
            available = [p for p in self.scene.parts.values() if p.kind == kind and
                         (p.part_id not in CLUTTER or any(g.part == p.name for g in self.scene.goals))]
            if len(available) < count:
                return True
        if getattr(self.perceive, "expected_classes", set()) - {p.part_id for p in self.scene.parts.values()}:
            return True
        # Explicit dependency chains can hide a washer in every goal picture under the bolt head.
        if self.expected_placements > 1 and not self.reference_counts and self.perceive.last_fixture is not None:
            named = set(re.findall(r"\bm(\d+)(?:x\d+)?\s+(bolt|washer|nut)\b", instruction.lower()))
            grounded = {(self.scene.parts[g.part].part_id.split("_m")[-1].split("x")[0],
                         self.scene.parts[g.part].kind) for g in self.scene.goals if g.part in self.scene.parts}
            if len(named) >= self.expected_placements and named <= grounded:
                return False
        if self.looks == 0 and (self.reference_counts or self.expected_placements > 1):
            if not self._confirmed_targets():
                return True
        if re.search(r"\bboth parts\b",instruction,re.I) and len(self.scene.goals)<2:
            return True
        if self.looks==0 and getattr(self.perceive,"missing_xy",None) is not None:
            if re.search(r"\b(farthest|furthest|closest|nearest)\b",instruction,re.I):
                if not self._confirmed_targets():
                    return True
            if re.search(r"\b(both|parts)\b",instruction,re.I) and len(self.scene.goals)<2:return True
        rank=re.search(r"\b(?:two (?:smaller|larger)|both the smallest and largest|(?:all|every) (?:bolts?|nuts?) except)\b",instruction,re.I)
        if rank:
            kind="nut" if re.search(r"\bnuts?\b",instruction,re.I) else "bolt"
            if len({p.part_id for p in self.scene.parts.values() if p.kind==kind and p.part_id not in CLUTTER})<3:
                self.search_rank=kind
                return True
        if not any(self.scene.parts[g.part].part_id not in CLUTTER for g in self.scene.goals if g.part in self.scene.parts):
            if getattr(self.perceive,"image_goals",None):return False
            if any(re.search(r"\bM(?:12|16|20)\b",instruction,re.I) and g.part in self.scene.parts for g in self.scene.goals):return False
            return True
        if not self.perceive.report.get("visual_goals") and any(
                self.scene.parts[g.part].conf < 1.2 for g in self.scene.goals if g.part in self.scene.parts):
            return True
        parsed = parse(instruction)
        for g in parsed.goals:
            sel = g.sel
            parts = [p for p in self.scene.parts.values() if p.kind == sel.kind and p.part_id not in CLUTTER]
            if sel.kind in ("bolt","nut","washer") and not parts:
                return True
            if (sel.every or sel.extreme or sel.near or sel.far) and len(parts) < 2:
                return True
        return False

    def _confirmed_targets(self):
        observations = getattr(self.perceive, "goal_observations", ())
        from .scene import ALL_PARTS
        for goal in self.scene.goals:
            part = self.scene.parts.get(goal.part)
            if part is None or not goal.seat:
                return False
            views = {g.view for g in observations if ALL_PARTS[g.cls] == part.part_id and g.where == goal.seat
                     and g.score > .65 and g.err_px < 6. and (not goal.pose or goal.pose == g.pose)}
            if len(views) < 2:
                return False
        return bool(self.scene.goals)

    def _move_toward_missing(self, aim=None):
        from .geometry import wrist_cam
        q0 = self.end_q()
        # Centre the wrist over the region beyond the fixture while remaining on the home elbow branch.
        survey = aim is None
        if survey:
            hint = getattr(self.perceive, "missing_xy", None)
            if self.perceive.last_fixture is None:
                hint = getattr(self.perceive, "fixture_hint", None)
                if hint is None:
                    hint = np.array([.76, .01])
            side=1. if self.scene.fixture.y<=0 else -1.
            far_x=float(np.clip(self.scene.fixture.x+.23,.76,.87))
            points=[hint if hint is not None else np.array([.38,-.12]),
                    np.array([.38,.07]),np.array([far_x,self.scene.fixture.y+.085*side]),
                    np.array([far_x,self.scene.fixture.y-.085*side])]
            words = getattr(self, "_scene_instruction", "").lower()
            tray_search = ("tray" in words or "basket" in words or "goal image" in words or
                          self.scene.goals and all(g.seat == "tray" for g in self.scene.goals))
            if tray_search and self.looks < 2:
                points[0] = hint if hint is not None else np.array([min(.94,self.scene.fixture.x+.34),-.38])
                points[1] = np.array([min(.94,self.scene.fixture.x+.34),-.38 if hint is not None else .15])
            if (hint is None and "washer" in words and "through" in words
                    and not any(part.kind == "washer" for part in self.scene.parts.values())):
                # Cover the open foreground missed by the fixture-centred side views.
                # Check both ends of the allowed workspace before revisiting the block.
                points = [np.array([.80,-.36]), np.array([.49,-.34]),
                          np.array([.80,.19]), np.array([.49,.16])]
            fixture_hint = getattr(self.perceive, "fixture_search_xy", None)
            aim=np.asarray(fixture_hint if fixture_hint is not None else points[self.looks%len(points)])
            self.looks += 1
        candidates = []
        for yaw in (0., math.pi/2, -math.pi/2, math.pi):
            R = topdown(yaw)
            if aim[0]>.73 and (not survey or (fixture_hint is None and (not tray_search or self.looks>2))):
                tilt=.36 if self.looks%2 else -.36
                R=_rot_axis([1.,0.,0.],tilt)@R
            p = np.array([.66, -.12, .42])
            q, ok = self.ik(p, R, [q0, TD_SEED])
            if not ok:
                continue
            cam = wrist_cam(self.kin, q)
            centre = cam.on_plane_z([320.,180.], .025)
            if centre is None:
                continue
            p[:2] += aim-centre[:2]
            q, ok = self.ik(p, R, [q, q0, TD_SEED])
            if ok and self._config_ok(q):
                candidates.append((float(np.max(np.abs(q-q0))),q))
        if not candidates:
            return self._move_toward_missing() if survey and self.looks < 4 else False
        target = min(candidates,key=lambda c:c[0])[1]
        self.transfer(target, 1.0, tag="approach")
        self.wait_converged(target, 1.0, tol=.0038)
        self.plan.barrier()
        return True

    def _defer_and_view(self, name):
        if self.clear_job is not None and name==self.clear_job[0]:
            self.order.pop(self.goal_i)
            self.clear_job=None
            self.retries=0
            self.state="goal"
            return
        if self.retry_views<4:
            self.retry_views+=1
            if self._survey_again():
                self.retries=0
                return
        # The observation carries no ordered flag. Only explicit permission
        # to use either order allows a required goal to move behind another.
        if (not any(g.on for g in self.order) and
                re.search(r"\b(?:in (?:any|either) order|order (?:does not|doesn't) matter)\b",
                          self._scene_instruction, re.I)):
            self.order.append(self.order.pop(self.goal_i))
        self.retries = 0
        self.state = "goal"
        part = self.scene.parts.get(name)
        if part is not None and self.retry_views < 3:
            self.retry_views += 1
            self._move_toward_missing(part.pos[:2])
        else:
            self.hold_q(self.end_q(), self.end_g(), 4, "reobserve")

    def _retry_observation(self, obs, name):
        part = self.scene.parts.get(name)
        previous = (part.pos.copy(), part.pose) if part is not None else None
        self.scene = self.perceive(obs, "scene_update", self.scene)
        self.retries += 1
        if self.retries > self.MAX_RETRIES:
            self._defer_and_view(name)
            return
        part = self.scene.parts.get(name)
        unchanged = (previous is not None and part is not None and part.pose == previous[1]
                     and np.linalg.norm(part.pos - previous[0]) < .004)
        only_goal = self.goal_i + 1 == len(self.order)
        # After all survey positions have been tried, give a stationary part
        # time to move before running the same expensive reachability search.
        wait = 32 if unchanged and only_goal and self.retry_views >= 3 else 2
        self.hold_q(self.end_q(), self.end_g(), wait, "reobserve")

    def _choose_grasp(self, part: PartEst, goal: GoalEst) -> Grasp:
        if part.kind=="bolt" and part.pose=="leaning":
            ends=part.bolt_points()
            d=bolt_dims(part.part_id)
            horizontal=math.sqrt(max(0.,1.-float(part.axis[2])**2))
            lowest=min(ends["tip"][2]-horizontal*d["d"]*.5, ends["head"][2]-horizontal*d["af"]*.5)
            if lowest < -.004:
                part.pos=part.pos.copy()
                part.pos[2]-=lowest
        g = self._nominal_grasp(part, goal)
        if part.support_z:
            shift = np.array([0., 0., part.support_z])
            g.p += shift
            g.part_rel_p -= g.R.T @ shift
        if part.pos[0] > 0.87 and g.R[2, 2] < -0.9:
            # Rotate about the pad contact rather than the TCP. This retracts tool0 toward the base.
            fraction = np.clip((part.pos[0] - 0.87) / 0.09, 0., 1.)
            self._rotate_grasp(g, _rot_axis([0, 1, 0], -math.radians(10. + 12. * fraction)))
        return g

    def _rotate_grasp(self, g, rotation):
        part_R, part_p = g.part_for_tcp(g.R, g.p)
        pad = np.array([0., 0., zfar_for_gap(g.gap)])
        anchor = g.p + g.R @ pad
        g.R = rotation @ g.R
        g.p = anchor - g.R @ pad
        g.part_rel_R = g.R.T @ part_R
        g.part_rel_p = g.R.T @ (part_p - g.p)

    def _nominal_grasp(self, part: PartEst, goal: GoalEst) -> Grasp:
        k = KIT[part.part_id]
        kind = k["kind"]
        seat = self.scene.seats.get(goal.seat) if goal.seat else None
        if kind == "bolt":
            d = bolt_dims(part.part_id)
            pts = part.bolt_points()
            axis = part.axis / np.linalg.norm(part.axis)
            gap = d["d"]
            if part.pose == "raised":
                head=pts["head"]
                gap=d["af"]+.001
                R=topdown(self._closest_yaw(0.,math.pi/3))
                p=np.r_[head[:2],head[2]-.003+zfar_for_gap(gap)]
                return make_grasp(R,p,gap,gap+.022,_bolt_R(axis),part.pos,"bolt_head")
            if part.pose == "lying":
                standing_goal = goal.pose == "standing"
                toward_tip = -axis
                if (self._m24_fixture_pair() and goal.seat == "bore_m24" and
                        self.order[0].seat != "hex_m36" and self.retries == 0 and abs(axis[2]) < .18):
                    # Keep the pad edge above the bearing face after reorientation.
                    grip = d["af"] * 2 / math.sqrt(3)
                    # The hex bearing face and the shank tip both rest on the table.
                    # Their height difference fixes pitch independently of detector foreshortening.
                    planar = axis[:2] / max(1e-8, np.linalg.norm(axis[:2]))
                    head_z = d["af"] / 2
                    pitch = np.clip((head_z - d["d"]/2) / (d["L"] + d["hh"]/2), -.15, .15)
                    axis = np.r_[planar * np.sqrt(1-pitch*pitch), pitch]
                    origin = np.r_[pts["head"][:2], head_z] - axis * d["head_x"]
                    toward_tip = -axis
                    centre = origin + axis * (d["under_x"] + .0135 + .003)
                    rotation = rot_from_axes(x=toward_tip, y=np.cross([0., 0., -1.], toward_tip))
                    pad = np.r_[centre[:2], .003 + .0135 * abs(rotation[2, 0])]
                    tcp = pad - rotation[:, 2] * zfar_for_gap(grip)
                    held = make_grasp(rotation, tcp, grip, grip + .022, _bolt_R(axis), origin, "head_flat")
                    held.part_rel_p[2] += .0013
                    return held
                if (((part.part_id == "bolt_m30x100" and goal.seat == "bore_m30") or (goal.on and seat is not None and seat.kind == "hole_vertical") or (part.part_id == "bolt_m24x70" and goal.seat == "bore_m30")) and self.retries == 0
                        and abs(axis[2]) < .18 and not any(other.name != part.name and
                        np.linalg.norm(other.pos[:2] - pts["head"][:2]) < .085 for other in self.scene.parts.values())):
                    # Square the pads to the shank, with the pad edge above the
                    # underside of the head after the bolt is turned vertical.
                    rotation = rot_from_axes(x=toward_tip, y=np.cross([0., 0., -1.], toward_tip))
                    gap = d["af"] / math.cos(math.pi / 6)
                    centre = pts["under"] + (.0135 + .003) * axis
                    low = max(.0018 if part.part_id == "bolt_m16x50" else .003, centre[2] - .010)
                    pad = np.r_[centre[:2], low + .0135 * abs(rotation[2, 0])]
                    pos = pad - rotation[:, 2] * zfar_for_gap(gap)
                    return make_grasp(rotation, pos, gap, gap + .027, _bolt_R(axis), part.pos, "head_flat")
                if standing_goal:  # hold near the tip, x toward the head (head ends down, bracket up)
                    centre = pts["tip"] + axis * 0.022
                    yaw_x = yaw_of(axis[:2])
                elif seat is not None and seat.kind == "hole_vertical":
                    centre = (part.pos + axis*k["com"][0] if part.part_id == "bolt_m30x100"
                              else pts["under"] + toward_tip * 0.018)
                    yaw_x = yaw_of(toward_tip[:2])
                else:  # tray: grasp near the middle, x along the bolt (either way)
                    centre = part.pos + axis*(k["com"][0] if part.part_id == "bolt_m30x100" else 0.)
                    yaw_x = yaw_of(toward_tip[:2])
                    yaw_x = self._closest_yaw(yaw_x, math.pi)
                R = topdown(yaw_x)
                z = (.0042 if gap<=.0161 else .003) + zfar_for_gap(gap)
                p = np.array([centre[0], centre[1], z])
                matched_shank = (part.part_id == "bolt_m16x50" and goal.seat == "bore_m16") or (
                    part.part_id == "bolt_m24x70" and goal.seat == "bore_m24" and part.name not in self.reoriented_bolts)
                if matched_shank and not goal.on and abs(axis[2]) < .18:
                    R = rot_from_axes(x=toward_tip, y=np.cross([0., 0., -1.], toward_tip))
                    pad = np.r_[centre[:2], (.0042 if gap <= .0161 else .003) + .0135*abs(R[2,0])]
                    p = pad - R[:,2]*zfar_for_gap(gap)
                return make_grasp(R, p, gap, gap + 0.032, _bolt_R(axis), part.pos, "bolt_lying")
            # standing on its head or leaning: from above, on the shank
            if part.pose == "leaning":
                return self._grasp_leaning(part)
            yaw_x = self._closest_yaw(0.0, math.pi)
            R = topdown(yaw_x)
            head_top = pts["head"] + axis * 0.5 * d["hh"]
            low = max(float(pts["under"][2]), float(head_top[2])) + 0.006
            z = low + zfar_for_gap(gap)
            mid_h = low + 0.022
            upright_tray = goal.seat == "tray" and part.pose == "standing"
            if upright_tray:
                # A centred mid-shank grasp leaves the head clear throughout the descent.
                low = float(pts["under"][2]) + .28*d["L"]
                z, mid_h = low + zfar_for_gap(gap), low + .019
            span = float(pts["under"][2] - pts["tip"][2])
            t = ((mid_h - pts["tip"][2]) / span if upright_tray and abs(span) > 1e-6
                 else (mid_h - pts["tip"][2]) / max(1e-6, span))
            on_axis = pts["tip"] + float(np.clip(t, 0, 1)) * (pts["under"] - pts["tip"])
            p = np.array([on_axis[0], on_axis[1], z])
            return make_grasp(R, p, gap, gap + (.052 if upright_tray else .032), _bolt_R(axis), part.pos, f"bolt_{part.pose}")
        if kind == "nut":
            af, th = k["across_flats"], k["thickness"]
            if part.pose == "on_edge":
                ax = part.axis / np.linalg.norm(part.axis)
                y = np.array([ax[0], ax[1], 0.0])
                R = rot_from_axes(y=y, z=[0, 0, -1.0])
                R = self._closest_R_about_z(R, math.pi)
                z = 0.012 + zfar_for_gap(th)
                return make_grasp(R, [part.pos[0], part.pos[1], z], th, th + 0.03, _axis_R(part.axis), part.pos,
                                  "nut_edge")
            ref = self._current_yaw_y()
            if seat is not None and seat.kind == "hex_pocket":
                ref = seat.flat_normal_yaw
            cands = [part.yaw + j * math.pi / 3 for j in range(-6, 7)]
            y_yaw = min(cands, key=lambda a: abs(wrap_pi(a - ref)))
            R = topdown_y(y_yaw)
            z = (min(.008,max(.002,.25*th)) if af<.030 else .008) + zfar_for_gap(af)
            return make_grasp(R, [part.pos[0], part.pos[1], z], af, af + 0.026, _axis_R(part.axis, part.yaw),
                              part.pos, "nut_flat")
        # washer
        gap = k["outer_diameter"]
        ring = (seat and seat.kind=="hole_vertical") and k["inner_diameter"] > 2 * 0.0135
        offset = 0.0
        if ring:
            inner = math.sqrt((k["inner_diameter"]/2)**2 - 0.0135**2)
            offset = (gap/2 + inner)/2
            gap = gap/2 - inner
        R = topdown(self._closest_yaw(0.0, math.pi / 2))
        if seat is not None and seat.kind == "tray" and not goal.pose:
            along = self.scene.fixture.dir_world((0., 1.))
            R = topdown(self._closest_yaw(yaw_of(along) + math.pi/2, math.pi))
        # an empty grasp on a 5 mm washer means the pads passed above it (the table is lower than modelled, a few
        # mm on a real cell): each retry goes 2.5 mm lower
        tip = WASHER_TIP_Z if k["thickness"] >= 0.004 else WASHER_TIP_Z_THIN
        z = max(tip - 0.0025 * min(self.retries, 2), WASHER_TIP_MIN) + zfar_for_gap(gap)
        return make_grasp(R, np.r_[part.pos[:2], z] - R[:, 1] * offset, gap, gap + (0.008 if ring else 0.024),
                          np.eye(3), part.pos, "ring" if ring else "washer")

    def _pick_edge_nut(self, obs, part):
        if len(getattr(self.perceive, "calibrated_sides", ())) < 2:
            return False
        fit = self.perceive(obs, "edge_axis:" + part.name, self.scene)
        if fit is None:
            return False
        part = replace(part, pos=fit[0], axis=fit[1])
        self._source_obstacles(part)
        if self.loose_neighbours:
            return False
        q0 = self.end_q()
        self.direct_tray = False
        candidates = list(self._edge_grasps(part))
        _, start_rot = self.tcp_world(q0)
        candidates.sort(key=lambda grasp: _angle_between(start_rot, grasp.R))
        from .sweep_guard import SweepGuard
        guard = SweepGuard(self.scene, self.released, part.name, _HULLS)
        for g in candidates:
            path = self._shank_path(g, q0)
            if path is None:
                continue
            qh, descent, lift = path
            opened = cmd_for_gap(g.open_gap)
            gaps = (g.open_gap, gap_for_cmd(self.end_g()))
            if (not guard.clear(self.kin, descent[-1], [descent[-1]], (g.gap, g.open_gap))
                    or not guard.clear(self.kin, qh, descent, (g.open_gap, g.open_gap))
                    or not guard.clear(self.kin, descent[-1], lift, (g.gap, g.gap))):
                continue
            saved = self.plan
            self.plan = Plan()
            try:
                if np.max(np.abs(qh - q0)) < 2.4 and self._path_ok(q0, qh, gaps=gaps):
                    self.move(q0, qh, self.last_g, opened, tag="approach")
                else:
                    continue
                approach = list(self.plan.steps)
            finally:
                self.plan = saved
            previous_q, previous_gap = q0, gaps[1]
            for step in approach:
                gap = gap_for_cmd(step.grip)
                if not guard.clear(self.kin, previous_q, [step.q], (previous_gap, gap)):
                    break
                previous_q, previous_gap = step.q, gap
            else:
                self.plan.steps.extend(approach)
                break
        else:
            self.loose_neighbours = []
            return False
        self.grasp = g
        self.source_neighbours = list(self.loose_neighbours)
        self.direct_lift = lift
        self.plan.extend(descent, opened, "descend_slow")
        self.wait_converged(descent[-1], opened)
        self.grip_ramp(descent[-1], opened, 0., 3, "close")
        self.grip_sample, self.grip_quiet = None, 0
        self.hold_q(descent[-1], 0., 9, "CHECK_CLOSE")
        self.plan.barrier()
        self.state = "closed"
        self.log(f"[direct] {g.style} {part.part_id}")
        return True

    def _edge_grasps(self, part):
        """Opposed side flats allow an edge-standing nut to turn flat in hand."""
        up = np.array([0., 0., 1.])
        kit = KIT[part.part_id]
        axis = part.axis
        axis = np.r_[axis[:2], 0.]
        axis /= np.linalg.norm(axis)
        gap = kit["across_flats"]
        for pitch in ((15., 25., 35.) if part.part_id == "nut_m24" else (15., 25., 35., 45., 8., 55.)):
            for sign in (1., -1.):
                bore = sign * axis
                tangent = np.cross(up, bore)
                for roll in (30., -30.):
                    flat = _rot_axis(bore, math.radians(roll)) @ tangent
                    level = rot_from_axes(z=bore, y=flat)
                    rot = _rot_axis(flat, math.radians(pitch)) @ level
                    # Tool x is down. Shift the pad centre within its contact face
                    # until both moving jaws and the linkage clear the support.
                    centre = part.pos - .006 * rot[:, 0]
                    depth = -.003
                    p = centre - rot[:, 2] * (zfar_for_gap(gap) - depth)
                    lo = max(0, np.searchsorted(_HULL_GAPS, gap)-1)
                    hi = min(len(_HULL_GAPS)-1, np.searchsorted(_HULL_GAPS, gap+.008))
                    lowest = min(np.min(h @ rot[2]) for h in _HULL_POINTS[lo:hi+1])
                    if p[2] + lowest < .006:
                        p -= rot[:, 0] * ((.006 - p[2]-lowest) / max(.2, -rot[2,0]))
                    if abs((p + rot[:,2]*(zfar_for_gap(gap)-depth) - part.pos) @ rot[:,0]) > .019:
                        continue
                    yield make_grasp(rot, p, gap, gap+.008, rot_from_axes(x=flat,z=bore), part.pos, "direct_edge")

    def _pick_leaning_shank(self, obs, part):
        if part.part_id != "bolt_m30x100":
            if not {"left", "right"} <= self.perceive.calibrated_sides:
                return False
            fit = self.perceive(obs, "lean_axis:" + part.name, self.scene)
            if fit is None:
                previous = getattr(self,"lean_observations",{}).get(part.name)
                if previous is not None and np.linalg.norm(previous[0]-part.pos) < .006:
                    fit = previous
            if fit is None or np.dot(fit[1], part.axis) < .94:
                return False
            part = replace(part, pos=fit[0], axis=fit[1])
        from .sweep_guard import SweepGuard
        guard = SweepGuard(self.scene, self.released, part.name, _HULLS)
        self._source_obstacles(part)
        q0 = self.end_q()
        self.direct_tray = False
        for g in self._shank_grasps(part):
            path = self._shank_path(g, q0)
            if path is None:
                continue
            qh, descent, lift = path
            if not (guard.clear(self.kin, qh, descent, (g.open_gap, g.open_gap)) and
                    guard.clear(self.kin, descent[-1], [descent[-1]], (g.gap, g.open_gap)) and
                    guard.clear(self.kin, descent[-1], lift, (g.gap, g.gap))):
                continue
            opened = cmd_for_gap(g.open_gap)
            gaps = (g.open_gap, gap_for_cmd(self.end_g()))
            direct = self._path_ok(q0, qh, gaps=gaps) and self._pad_sweep_ok(q0,[qh],max(gaps))
            if not direct:
                before = self.plan
                self.plan = Plan()
                try:
                    self.transfer(qh, opened, tag="approach")
                    approach = self.plan.steps
                except NoClearPath:
                    continue
                finally:
                    self.plan = before
                if not approach or np.max(np.abs(approach[-1].q - qh)) > .004:
                    continue
                previous_q, previous_gap = q0, gaps[1]
                clear = True
                for step in approach:
                    gap = gap_for_cmd(step.grip)
                    if not guard.clear(self.kin, previous_q, [step.q], (previous_gap, gap)):
                        clear = False
                        break
                    previous_q, previous_gap = step.q, gap
                if not clear:
                    continue
                self.plan.steps.extend(approach)
            self.grasp = g
            self.source_neighbours = list(self.loose_neighbours)
            self.direct_lift = lift
            if direct:
                self.move(q0, qh, self.end_g(), opened, tag="approach")
            self.plan.extend(descent, opened, "descend_slow")
            self.wait_converged(descent[-1], opened)
            self.grip_ramp(descent[-1], opened, 0., 3, "close")
            self.grip_sample, self.grip_quiet = None, 0
            self.hold_q(descent[-1], 0., 9, "CHECK_CLOSE")
            self.plan.barrier()
            self.state = "closed"
            self.log(f"[direct] {g.style} {part.part_id}")
            return True
        self.loose_neighbours = []
        return False

    def _shank_grasps(self, part):
        axis = part.axis / np.linalg.norm(part.axis)
        towards_tip = -axis
        side = np.cross([0.,0.,-1.],towards_tip)
        if np.linalg.norm(side) < .15:
            return
        rot = rot_from_axes(x=towards_tip,y=side)
        kit = KIT[part.part_id]
        gap = kit["diameter"]
        if part.part_id == "bolt_m30x100":
            for fraction in (.46,.55,.36,.63):
                centre = part.bolt_points()["under"] + towards_tip * (kit["length"]*fraction)
                for depth in (.005,.001):
                    p = centre - rot[:,2] * (zfar_for_gap(gap)-depth)
                    yield make_grasp(rot,p,gap,gap+.012,_bolt_R(axis),part.pos,"direct_lean")
            return
        under = part.bolt_points()["under"]
        toward_tip = towards_tip
        first = .016 / kit["length"] if part.part_id == "bolt_m16x50" else .46
        reference = rot
        for roll in (0., 12., -12., 22., -22.):
            rot = _rot_axis(axis, math.radians(roll)) @ reference
            for fraction in dict.fromkeys((first, .46, .55, .36, .63, .22, .30)):
                centre = under + toward_tip * (kit["length"] * fraction)
                for depth in (.005, .001, -.003, -.006):
                    p = centre - rot[:, 2] * (zfar_for_gap(gap) - depth)
                    lo = max(0, np.searchsorted(_HULL_GAPS, gap)-1)
                    hi = min(len(_HULL_GAPS)-1, np.searchsorted(_HULL_GAPS, gap+.012))
                    bottom = p[2] + min(np.min(h @ rot[2]) for h in _HULL_POINTS[lo:hi+1])
                    raise_by = max(0., .0055-bottom)
                    if raise_by <= .0045:
                        yield make_grasp(rot, p+[0.,0.,raise_by], gap, gap+.012, _bolt_R(axis), part.pos, "direct_lean")

    def _shank_path(self, g, q0):
        """Check the approach, closure and straight extraction before committing to a direct pick."""
        seeds = [q0, _with_w3(HZ_SEED, q0), _with_w3(TD_SEED, q0)]
        hover = g.p - .055 * g.R[:, 2] + np.array([0., 0., .020])
        qh, ok = self.ik(hover, g.R, seeds)
        if not ok:
            return None
        descent, ok = cart_line(self.kin, qh, g.p-W, g.R, v_lin=.19)
        if not ok or not descent:
            return None
        lift, ok = cart_line(self.kin, descent[-1], g.p + [0., 0., .06] - W, g.R, v_lin=.32)
        if not ok or not lift:
            return None
        floor = .003 if g.style == "direct_edge" else .004
        gaps = (g.open_gap, (g.gap+g.open_gap)/2, g.gap)
        for path, widths in (([qh], (g.open_gap,)), (descent, (g.open_gap,)), ([descent[-1]], gaps), (lift, (g.gap,))):
            for q in path:
                p, r = self.tcp_world(q)
                for width in widths:
                    hull = _HULL_POINTS[int(np.argmin(abs(_HULL_GAPS-width)))]
                    if p[2] + np.min(hull @ r[2]) < floor or self._pad_clearance(q, width) < .002:
                        return None
                if not self._config_ok(q, margin=.001, table_tol=floor-.004, gaps=widths):
                    return None
        return qh, descent, lift

    def _grasp_leaning(self, part: PartEst) -> Grasp:
        """A bolt leaning on the block: from above, x along the lean toward the face, the pads' face-side
        edge kept LEAN_FACE_CLEAR off the block face."""
        d = bolt_dims(part.part_id)
        pts = part.bolt_points()
        axis = part.axis / np.linalg.norm(part.axis)
        fx = self.scene.fixture
        (bx0, bx1), (by0, by1) = (np.array(FIXTURE["block"]["x"]) * 1e-3, np.array(FIXTURE["block"]["y"]) * 1e-3)
        tl = fx.to_local(pts["tip"][:2])
        faces = [(tl[0] - bx1, np.array([1.0, 0.0]), bx1, 0), (bx0 - tl[0], np.array([-1.0, 0.0]), bx0, 0),
                 (tl[1] - by1, np.array([0.0, 1.0]), by1, 1), (by0 - tl[1], np.array([0.0, -1.0]), by0, 1)]
        _dist, n_loc, plane, ax_i = max(faces, key=lambda f: f[0])

        def face_dist(p_world):
            loc = fx.to_local(p_world[:2])
            return float((loc[ax_i] - plane) * n_loc[ax_i])

        tip = pts["tip"]
        a_loc = fx.to_local(tip[:2] + axis[:2]) - fx.to_local(tip[:2])
        rate = float(a_loc @ n_loc)  # face distance gained per metre down the shank toward the head
        need = 0.0135 + LEAN_FACE_CLEAR
        s_ = (need - face_dist(tip)) / max(rate, 1e-3)
        s_ = float(np.clip(s_, 0.012, d["L"] - 0.006))
        c = tip + axis * s_
        n_w = np.append(fx.dir_world(n_loc), 0.0)
        yaw = yaw_of(-n_w[:2]) + (math.pi if part.part_id == "bolt_m30x100" else 0.0)
        if len(self.order) == 1 and self.order[0].pose == "standing" and self.order[0].seat == "tray":
            yaw = self._closest_yaw(yaw, math.pi)
        R = topdown(yaw)
        gap = d["d"]
        z = float(c[2]) - 0.004 + zfar_for_gap(gap)
        tilt = math.degrees(math.acos(np.clip(abs(axis[2]),0.,1.)))
        if part.part_id == "bolt_m16x50" and 20. < tilt < 55.:
            radial = part.pos[:2] - np.array([fx.x, fx.y])
            c = c.copy()
            c[:2] += .008 * radial / max(1.e-9,np.linalg.norm(radial))
            z += .012
        return make_grasp(R, [c[0], c[1], z], gap, gap + 0.032, _bolt_R(axis), part.pos, "bolt_leaning")

    def _current_yaw_y(self) -> float:
        _p, R = self.tcp_world(self.end_q())
        return yaw_of(R[:2, 1])

    def _closest_yaw(self, yaw_x: float, period: float) -> float:
        """Among yaw_x + k * period, the one nearest the current TCP x yaw."""
        _p, R = self.tcp_world(self.end_q())
        cur = yaw_of(R[:2, 0])
        cands = [yaw_x + k * period for k in range(-4, 5)]
        return min(cands, key=lambda a: abs(wrap_pi(a - cur)))

    def _closest_R_about_z(self, R, period) -> np.ndarray:
        yaw = yaw_of(R[:2, 0])
        best = self._closest_yaw(yaw, period)
        Rz = _rz(best - yaw)
        return Rz @ R

    # ------------------------------------------------------------------ approach / grasp
    def _standing_bolt_choice(self):
        if (len(self.order) != 1 or self.order[0].seat != "tray" or self.order[0].pose != "standing"
                or getattr(self.perceive, "real_robot_mode", False)):
            return False
        part = self.scene.parts.get(self.order[0].part)
        return (part is not None and part.kind == "bolt" and part.pose == "lying"
                and any(p.kind == "bolt" and p.name != part.name for p in self.scene.parts.values()))

    def _hover_height(self):
        goal = self.order[self.goal_i]
        part = self.scene.parts[goal.part]
        if (goal.seat == "tray" and part.pose == "standing"
                and self.grasp is not None):
            return max(HOVER, float(part.bolt_points()["tip"][2] - self.grasp.p[2] + zfar_for_gap(self.grasp.open_gap)) + .025)
        if (self._standing_bolt_choice() and getattr(self, "clear_source", False)
                and self.scene.fixture_distance(part.pos[:2]) > .10):
            return .025
        if getattr(self,"direct_tray",False):
            return .020
        open_pick = (part.kind=="bolt" and part.pose=="lying" and part.conf>1.5
                     and self.scene.fixture_distance(part.pos[:2])>.145
                     and getattr(self, "clear_source", False))
        fast = len(self.order)==1 and goal.seat=="tray" and not goal.pose and (
            part.kind=="washer" or (part.kind=="bolt" and part.pose=="lying" and part.pos[0]>.87) or open_pick)
        return .025 if fast else HOVER

    def _source_obstacles(self, part):
        self.loose_neighbours=[]
        neighbours={}
        self.blockers=set()
        self.approach_tilt=0.
        for other in self.scene.parts.values():
            if other.name==part.name or other.name in self.released or other.conf < .9 or np.linalg.norm(other.pos[:2]-part.pos[:2])>.135:
                continue
            dims=KIT[other.part_id]
            geometry=[]
            if other.kind in ("nut","washer"):
                r=footprint(other.part_id)
                top=other.pos[2]+(r if other.pose=="on_edge" else dims["thickness"]*.5)
                geometry.append((other.pos[:2],top+.001,r+.001))
            elif other.kind=="bolt":
                bp=other.bolt_points()
                for t in (0.,.25,.5,.75,1.):
                    centre=t*bp["head"]+(1-t)*bp["tip"]
                    r=(dims["across_flats"] if t==1 else dims["diameter"])*.5
                    geometry.append((centre[:2],centre[2]+r,r+.001))
            neighbours[other.name]=geometry
            self.loose_neighbours.extend(geometry)
        self.clear_source = not any(other.name != part.name and np.linalg.norm(other.pos[:2] - part.pos[:2]) < .135
                                    for other in self.scene.parts.values())
        return neighbours

    def _approach(self, g: Grasp) -> bool:
        q0=self.end_q()
        seeds=[q0,_with_w3(TD_SEED,q0),TD_SEED]
        part=self.scene.parts[self.order[self.goal_i].part]
        neighbours = self._source_obstacles(part)
        choices=(0.,math.pi) if part.kind=="bolt" and part.pose!="standing" else (
            (0.,math.pi,math.pi/3,-math.pi/3,2*math.pi/3,-2*math.pi/3) if part.kind=="nut" else
            (0.,math.pi,math.pi/2,-math.pi/2,math.pi/4,-math.pi/4,3*math.pi/4,-3*math.pi/4))
        if len(self.order) > 1 and self._fast_motion() and part.kind == "nut" and part.pos[0] <= .85:
            rotation = self.tcp_world(q0)[1]
            choices = sorted(choices, key=lambda a: _angle_between(rotation, _rot_axis(g.R[:,2],a) @ g.R))
        if part.pos[0] > .85:
            choices=sorted(choices,key=lambda a:-(_rot_axis(g.R[:,2],a) @ g.R[:,0])[0])
        original=replace(g)
        if (len(self.order) == 1 and self.order[self.goal_i].seat == "tray" and not self.order[self.goal_i].pose and not neighbours
                and part.pos[0] < .85 and self.scene.fixture_distance(part.pos[:2]) > .10):
            # Select an equivalent orientation using the travel of the slowest
            # joint. A washer or upright bolt is axially symmetric.
            if part.kind == "washer":
                choices = tuple(np.arange(8) * math.pi / 4)
            elif part.pose == "standing":
                choices = tuple(np.arange(12) * math.pi / 6)
            def approach_cost(yaw):
                trial = replace(g)
                if yaw:
                    self._rotate_grasp(trial, _rot_axis(trial.R[:,2],yaw))
                joints, ok = self.ik(trial.p-trial.R[:,2]*self._hover_height(), trial.R, seeds)
                return np.max(np.abs(joints-q0)) if ok else float("inf")
            choices = sorted(choices, key=approach_cost)
        tilts=(0.,12.,-12.,23.,-23.,32.,-32.) if part.pos[0]<.46 or part.pos[0]>.85 else (0.,)
        if len(self.scene.parts) > 4 and part.kind == "bolt" and part.pose == "lying" and len(tilts) == 1:
            tilts = (0., 12., -12., 23., -23.)
        for tilt in tilts:
            for yaw in choices:
                trial=replace(original)
                if yaw:self._rotate_grasp(trial,_rot_axis(trial.R[:,2],yaw))
                if tilt:
                    self._tilt_pick(trial,tilt)
                q_h,ok=self.ik(trial.p-trial.R[:,2]*self._hover_height(),trial.R,seeds)
                if not ok:continue
                qg,ok=self.ik(trial.p,trial.R,[q_h,*seeds])
                if not ok or (part.pos[0]>.87 and max(self.kin.flange(q_h)[0],self.kin.flange(qg)[0])>.940):continue
                if self._pad_clearance(qg,trial.open_gap)>=-.0005 and self._pad_sweep_ok(q_h,[qg],trial.open_gap):
                    self.grasp=g=trial
                    self.approach_tilt=tilt
                    break
                if neighbours and self.clear_job is None:
                    all_obstacles=self.loose_neighbours
                    try:
                        for name in neighbours:
                            self.loose_neighbours=[item for n,items in neighbours.items() if n!=name for item in items]
                            if self._pad_clearance(qg,trial.open_gap)>=-.0005 and self._pad_sweep_ok(q_h,[qg],trial.open_gap):
                                self.blockers.add(name)
                    finally:
                        self.loose_neighbours=all_obstacles
            else:
                continue
            break
        else:
            self.log("[plan] no clear finger approach")
            return False
        g_open = cmd_for_gap(g.open_gap)
        self.transfer(q_h, g_open, tag="approach")
        self.plan.barrier()
        return True

    def _tilt_pick(self,g,degrees):
        angle=math.radians(degrees)
        self._rotate_grasp(g,_rot_axis(g.R[:,1],angle))
        shift=np.array([0.,0.,.0135*abs(math.sin(angle))])
        g.p=g.p+shift
        g.part_rel_p=g.part_rel_p-g.R.T@shift

    def _clear_blocker(self,goal,part):
        # A candidate is admitted only when removing that observed volume makes
        # an otherwise valid approach clear. Never move the base of a stack.
        protected = set(self.released) | {g.on for g in self.order} | {g.part for g in self.order}
        for name in sorted(self.blockers - protected, key=lambda n: np.linalg.norm(self.scene.parts[n].pos - part.pos)):
            other=self.scene.parts[name]
            if (part.name,name) in self.clear_attempts or other.support_z or other.pose!="lying":
                continue
            if self.scene.fixture_distance(other.pos[:2])<footprint(other.part_id)+.012:
                continue
            spot=self._clear_spot(other)
            if spot is None:continue
            self.clear_attempts.add((part.name,name))
            self.log(f"[plan] relocating {name} from the approach to {part.name}")
            self.clear_job=(name,spot)
            self.order.insert(self.goal_i,GoalEst(name,"tray"))
            self.retries=0
            self.state="goal"
            return True
        return False

    def _clear_spot(self,part):
        radius=footprint(part.part_id)+.035
        pool=[np.array([x,y]) for x in (.48,.58,.68,.78) for y in (-.34,-.23,.23)]
        for pos in sorted(pool,key=lambda p:np.linalg.norm(p-part.pos[:2])):
            if np.linalg.norm(pos-part.pos[:2])<.14 or self.scene.fixture_distance(pos)<radius+.025:
                continue
            if any(np.linalg.norm(pos-q.pos[:2])<radius+footprint(q.part_id)
                   for q in self.scene.parts.values() if q.name!=part.name):
                continue
            if all(np.linalg.norm(pos-c)>radius+r for c,h,r in self.released.values()):
                return pos
        return None

    def _park_blocker(self,part):
        g=self.grasp
        name,spot=self.clear_job
        hold=self.end_g()
        q=self.end_q()
        tcp,R=self.tcp_world(q)
        target=tcp+np.r_[spot-part.pos[:2],.004]
        high=target+np.array([0.,0.,.11])
        lift,ok=cart_line(self.kin,q,tcp+np.array([0.,0.,.11])-W,R,v_lin=.28)
        if not ok or not lift or not self._box_ok(lift,.6) or not self._pad_sweep_ok(q,lift,g.gap):
            raise NoClearPath("cannot extract loose blocker vertically")
        qh,ok=self.ik(high,R,[lift[-1],TD_SEED])
        if not ok or not self._path_ok(lift[-1],qh):
            raise NoClearPath("cannot carry loose blocker to open table")
        down,ok=cart_line(self.kin,qh,target-W,R,v_lin=.14)
        opened=cmd_for_gap(g.gap+.022)
        if not (ok and down and self._box_ok(down,.6) and self._pad_sweep_ok(qh,down,g.gap)):
            raise NoClearPath("blocker drop site has insufficient clearance")
        self.plan.extend(lift,hold,"lift")
        self.plan.steps.append(Step(lift[-1].copy(),hold,"CHECK_HELD"))
        self.move(lift[-1],qh,hold,tag="transport")
        self.plan.extend(down,hold,"place_slow")
        self.wait_converged(down[-1],hold,tol=WAIT_TOL)
        self.grip_ramp(down[-1],hold,opened,6,"release")
        self.plan.extend(list(reversed([qh]+down[:-1])),opened,"retreat")
        self.plan.barrier()
        self.state="blocker_cleared"

    def _refine_and_grasp(self, obs) -> None:
        goal = self.order[self.goal_i]
        part = self.scene.parts.get(goal.part)
        sc = None if getattr(self,"direct_tray",False) else self.perceive(obs, "refine:" + goal.part, self.scene)
        if sc is not None:
            self.scene = sc
            part = sc.parts.get(goal.part)
            if part is not None:
                old_R = self.grasp.R
                self.grasp = self._choose_grasp(part, GoalEst(goal.part, "tray") if self.mode == "laydown" else goal)
                period = math.pi / 3 if self.grasp.style == "nut_flat" else (math.pi / 4 if self.grasp.style in ("washer", "ring") else math.pi)
                basis = self.grasp.R
                delta = math.atan2(basis[:,1] @ old_R[:,0], basis[:,0] @ old_R[:,0])
                turn = (delta if goal.seat == "tray" and not goal.pose and self.grasp.style == "washer"
                        else period * round(delta / period))
                if abs(turn) > .1:
                    self._rotate_grasp(self.grasp, _rot_axis(basis[:,2], turn))
                if self.approach_tilt:
                    self._tilt_pick(self.grasp,self.approach_tilt)
        g = self.grasp
        q0 = self.end_q()
        if self.loose_neighbours or self.scene.fixture_distance(g.p[:2])<.145 or any(np.linalg.norm(g.p[:2]-c)<.12 for c,h,r in self.released.values()):
            approach_q, valid = self.ik(g.p, g.R, [q0,TD_SEED])
            if not valid or self._pad_clearance(approach_q,g.open_gap)<-.0005 or not self._pad_sweep_ok(q0,[approach_q],g.open_gap):
                self._retry_observation(obs, goal.part)
                if self.state=="at_hover":self.state="goal"
                return
        if part is not None and part.pos[0] > .87 and goal.seat and goal.seat != "tray":
            flat = self._nominal_grasp(part, goal)
            if g.R[:,0] @ flat.R[:,0] < 0:
                self._rotate_grasp(flat, _rot_axis(flat.R[:,2], math.pi))
            qh, ok = self.ik(flat.p - flat.R[:,2] * self._hover_height(), flat.R, [q0, TD_SEED])
            qg, end_ok = self.ik(flat.p, flat.R, [qh]) if ok else (qh,False)
            if (end_ok and max(self.kin.flange(qh)[0], self.kin.flange(qg)[0]) <= .940
                    and self._pad_clearance(qg, flat.open_gap) >= -.0005
                    and self._pad_sweep_ok(q0, [qh, qg], flat.open_gap)):
                self.grasp = g = flat
        adjacent = bool(self.loose_neighbours)
        self.source_neighbours = list(self.loose_neighbours)
        self.loose_neighbours=[]
        g_open = cmd_for_gap(g.open_gap)
        # re-hover if the refined grasp moved (cheap: straight line)
        hover = g.p - g.R[:, 2] * self._hover_height()
        pos, rotation = self.tcp_world(q0)
        clear_tray = (goal.seat == "tray" and not goal.pose and self.scene.fixture_distance(g.p[:2]) > .145
                      and not adjacent and np.linalg.norm(pos - hover) < .003
                      and np.linalg.norm(rotation - g.R) < .035)
        if (len(self.order) == 1 and goal.seat == "tray" and not goal.pose and not adjacent
                and part.kind == "washer" and np.linalg.norm(pos[:2]-hover[:2]) < .006):
            bottom, reached = self.ik(g.p,g.R,[q0])
            clear_tray = clear_tray or (reached and self._box_ok([bottom],GUARD_SCALE)
                                        and self._pad_sweep_ok(q0,[bottom],g.open_gap))
        q = q0 if clear_tray else self.line(q0, hover, g.R, g_open, v=0.5, tag="rehover")
        if self._hover_height() < HOVER:
            q = self.line(q, g.p, g.R, g_open, v=.24, tag="descend_slow")
            self.wait_converged(q, g_open, tol=.010 if getattr(self,"direct_tray",False) else .007)
        else:
            q = self.line(q, g.p - g.R[:, 2]*.018, g.R, g_open, v=.35, tag="descend")
            q = self.line(q, g.p, g.R, g_open, v=.13 if g.style=="bolt_leaning" or (g.style=="bolt_lying" and g.gap<=.0161) else .2, tag="descend_slow")
            grasp_tol = .004 if goal.seat == "tray" and not goal.pose else WAIT_TOL_GRASP
            if g.style == "washer" and KIT[part.part_id]["thickness"] <= .0031:
                grasp_tol = WAIT_TOL
            self.wait_converged(q, g_open, tol=grasp_tol)
        dims = KIT[part.part_id] if part is not None else {}
        tiny = (g.style in ("washer","ring") and dims.get("thickness",1.)<=.0031 or
                g.style=="nut_flat" and dims.get("across_flats",1.)<.029)
        compression = .006
        if tiny and g.style == "washer":
            compression = .0015 if goal.on else .0035
        g_close = cmd_for_gap(max(0., g.gap - compression)) if tiny else 0.
        self.grip_ramp(q, g_open, g_close, 3, "close")
        self.grip_sample, self.grip_quiet = None, 0
        monitored = len(self.order) == 1 and not self._precise_transit()
        self.hold_q(q, g_close, (9 if tiny else CLOSE_STEPS) - 3, "CHECK_CLOSE" if monitored and not self._single_washer_bore() else "close")
        self.plan.barrier()
        self.state = "closed"

    def _check_matching_size(self, obs, goal, reading):
        """Use loaded width only for an unambiguously matching pocket or bore."""
        from .grasp_size import measured_size
        from .lang_order import Parser
        from .scene import INTENDED, part_width

        part = self.scene.parts[goal.part]
        if (getattr(self.perceive, "real_robot_mode", False) and self.grasp.style == "nut_flat"
                and part.part_id in ("nut_m30", "nut_m36") and not goal.on
                and any(np.linalg.norm(part.pos[:2] - xy) < .035 for xy in self.perceive.nut_disputes)):
            physical = measured_size(self.grasp.style, reading, _OBS, _GAP)
            if physical in ("nut_m30", "nut_m36") and physical != part.part_id:
                # Preserve an explicitly designated pocket or part. For an
                # unqualified matching seat, the measured load identifies its size.
                text = obs.get("instruction", "")
                if (not re.search(r"\bm\s*\d+\b", text, re.I) and
                        not any(p is not part and p.kind == "nut" for p in self.scene.parts.values())):
                    old = part.part_id
                    part.part_id = physical
                    for placement in self.scene.goals + self.order:
                        if placement.part == part.name and INTENDED.get(placement.seat) == old:
                            placement.seat = "hex_" + physical.split("_")[1]
                    self.log(f"[size] cross-view dispute resolved by loaded pads: {physical}")
        if goal.on or self.mode or self.clear_job or INTENDED.get(goal.seat) != part.part_id:
            return False
        measured = measured_size(self.grasp.style, reading, _OBS, _GAP)
        if measured is None or measured == part.part_id:
            return False
        related = [g for g in self.order if g.part in self.scene.parts and self.scene.parts[g.part].kind == part.kind]
        events = [e for e in Parser().parse(obs.get("instruction","")).events
                  if not (e.negated or e.exclude or e.describe) and e.ref.kind == part.kind]
        if len(related) != 1 or len(events) != 1:
            return False
        event = events[0]
        wording = " ".join(event.words)
        if (event.dest.designation or event.dest.of_part or event.dest.size in ("small","medium","large","middle")
                or not re.search(r"\b(matching|own|fits)\b", wording)):
            return False
        other = [p for p in self.scene.parts.values() if p.kind == part.kind and p.name != part.name
                 and p.name not in self.released and np.linalg.norm(p.pos[:2]-part.pos[:2]) > .035]
        votes = getattr(self.perceive, "goal_seat_votes", set())
        wanted = part.part_id
        if other:
            if (wanted,goal.seat) not in votes:
                return False
            # A same-sized candidate which remains on the table in the goal is a decoy.
            from .scene import ALL_PARTS
            fixed = [o for o in self.perceive.goal_observations if o.where == "table" and o.score > .65]
            alt = [p for p in other if p.name not in getattr(self,"width_rejected",set())
                   and not any(ALL_PARTS[o.cls] == p.part_id and np.linalg.norm(o.xy-p.pos[:2]) < .035 for o in fixed)]
            same = [p for p in alt if p.part_id == wanted]
            if len(same) == 1:
                alt = same
            if len(alt) != 1:
                return False
            replacement = alt[0]
            self.width_rejected = getattr(self,"width_rejected",set()) | {part.name}
            part.part_id, replacement.part_id = measured, wanted
            old = goal.part
            for g in self.scene.goals + self.order:
                if g.part == old:
                    g.part = replacement.name
                if g.on == old:
                    g.on = replacement.name
            # The object is still supported at its original grasp pose.
            opened = cmd_for_gap(self.grasp.open_gap)
            self.grip_ramp(self.end_q(),self.end_g(),opened,6,"release")
            self.lift_to(self.tcp_world(self.end_q())[0][2]+.065,grip=opened)
            self.plan.barrier()
            self.log(f"[size] returned {measured} at source, selecting {replacement.name} for {goal.seat}")
            self.state = "goal"
            return True
        new_seat = next((s for s,pid in INTENDED.items() if pid == measured), "")
        if not new_seat or event.ref.designation or any(pid == wanted and seat == goal.seat for pid,seat in votes):
            return False
        if any(pid == measured and seat != new_seat for pid,seat in votes):
            return False
        if part.kind == "bolt":
            # The detector anchors a bolt at the head. Preserve that point when changing length.
            delta = part.axis * (bolt_dims(wanted)["head_x"] - bolt_dims(measured)["head_x"])
            part.pos = part.pos + delta
            self.grasp.part_rel_p += self.grasp.R.T @ delta
        part.part_id = measured
        for g in self.scene.goals + self.order:
            if g.part == goal.part:
                g.seat = new_seat
        self.grasp.gap = part_width(measured)
        self.log(f"[size] contact identifies {measured}, using {new_seat}")
        return False

    def _check_grasp_and_transport(self, obs) -> None:
        goal = self.order[self.goal_i]
        g = self.grasp
        grip_obs = float(obs["proprio"]["gripper"])
        expect = obs_for_gap(g.gap)
        kit=KIT[self.scene.parts[goal.part].part_id]
        low = .066 if g.style=="nut_flat" and kit["across_flats"]<.029 else EMPTY_CLOSED+.03
        holding = low < grip_obs < obs_for_gap(g.open_gap) - 0.03
        self.log(f"[exec] grasp check: gripper {grip_obs:.3f} (expect ~{expect:.3f}) holding={holding}")
        if not holding:
            self.retries += 1
            g_open = cmd_for_gap(g.open_gap)
            self.lift_to(self.tcp_world(self.end_q())[0][2] + 0.08, grip=g_open)
            if self.retries > self.MAX_RETRIES:
                self._defer_and_view(goal.part)
                return
            self.state = "regrasp"
            self.scene = self.perceive(obs, "scene_update", self.scene)
            self.state = "goal"
            return
        self.full_shank_grip = (g.style == "bolt_lying" and
                self.scene.parts[goal.part].part_id == "bolt_m16x50" and np.interp(grip_obs, _OBS, _GAP) > .65 * g.gap)
        self.narrow_washer = (g.style in ("washer", "ring") and np.interp(grip_obs, _OBS, _GAP) < .65 * g.gap)
        if self._check_matching_size(obs, goal, grip_obs):
            return
        kit = KIT[self.scene.parts[goal.part].part_id]
        # Refine the estimated pose in hand when the wrist view supports it.
        rel = self.perceive(obs, "inhand:" + goal.part, self.scene)
        if isinstance(rel, tuple):
            g.part_rel_R, g.part_rel_p = rel
        if self.mode == "laydown":
            self.mode = ""
            part = self.scene.parts[goal.part]
            self.held_part = goal.part
            self._lay_down_held(part)
            self.state = "laid"
            return
        self.held_part = goal.part
        if self.clear_job is not None and self.clear_job[0] == goal.part:
            try:
                self._park_blocker(self.scene.parts[goal.part])
            except NoClearPath as exc:
                # No parking motion has been emitted. Open at the original supported pose.
                self.log(f"[plan] {exc}")
                self.grip_ramp(self.end_q(), self.end_g(), cmd_for_gap(g.open_gap), 8)
                self.lift_to(self.tcp_world(self.end_q())[0][2] + .06, grip=cmd_for_gap(g.open_gap))
                self.clear_job = (goal.part, self.scene.parts[goal.part].pos[:2].copy())
                self.state = "blocker_cleared"
            return
        if g.style == "washer" and kit["thickness"] <= .0031 and (goal.on or goal.seat.startswith("bore")):
            pitch = (.30 if goal.on else .22) if g.gap < .033 else .14
            g.part_rel_R = _rot_axis([1., 0., 0.], pitch) @ g.part_rel_R
            g.part_rel_p += np.array([-.0004, .00065, -.0072])
        if g.style == "ring":
            # Pad corners touch the inner circle; the rim settles against the asymmetric moving jaw.
            g.part_rel_p[1] += math.copysign(.0015, g.part_rel_p[1])
        if g.style == "direct_lean":
            # Loaded transform measured for the opposed M30 shaft pinch.
            calibration = LEAN_BIAS[self.scene.parts[goal.part].part_id]
            g.part_rel_p += np.asarray(calibration["position"])
            g.part_rel_R = _rot_axis([0.,1.,0.], calibration["shaft_pitch"]) @ g.part_rel_R
            self.plan.extend(self.direct_lift,self.end_g(),"lift")
            self.plan.steps.append(Step(self.direct_lift[-1].copy(),self.end_g(),"CHECK_HELD"))
        elif g.style == "direct_edge":
            g.part_rel_p += EDGE_BIAS[self.scene.parts[goal.part].part_id]
            self.plan.extend(self.direct_lift, self.end_g(), "lift")
            self.plan.steps.append(Step(self.end_q().copy(), self.end_g(), "CHECK_HELD"))
            self.loose_neighbours = []
        elif self.scene.parts[goal.part].kind in ("bolt", "nut"):
            g.part_rel_p[1] += PINCH_Y_BIAS
        if g.style == "head_flat" and not self._m24_fixture_pair():
            # The unsupported shaft rotates against the fingertips according to head width.
            pad_offset = {"bolt_m16x50": (.0000,.00085), "bolt_m24x70": (.00045,.00220)}
            side, axial = pad_offset.get(self.scene.parts[goal.part].part_id, (.00010,.00170))
            g.part_rel_p += np.array([0.,side,axial])
        bias = HELD_BIAS.get(g.style)
        if bias is not None:
            g.part_rel_p[:2] += [bias["dx"], bias["dy"]]
            if g.style == "nut_flat":
                g.part_rel_R = g.part_rel_R @ _rz(bias["yaw"])
            elif g.style == "bolt_lying":
                g.part_rel_R = _rz(bias["yaw"]) @ g.part_rel_R
        creep = (CREEP.get(self.scene.parts[goal.part].part_id, 0.0)
                 if goal.part in self.scene.parts and goal.on and g.style != "head_flat" else 0.0)
        if creep:  # heavy bolts slide this far out along the pads while carried (measured in sim)
            g.part_rel_p = g.part_rel_p + np.array([0.0, 0.0, creep])
        self._transport(goal)
        self.state = "at_preplace"

    # ------------------------------------------------------------------ place targets
    def _place_target(self, goal: GoalEst) -> dict:
        """TCP pre-place and place poses + release behaviour for the held part and its goal."""
        sc = self.scene
        g = self.grasp
        part = sc.parts[goal.part]
        k = KIT[part.part_id]
        kind = k["kind"]
        seats = sc.seats
        seat = seats.get(goal.seat) if goal.seat else None
        fx = sc.fixture
        if seat is not None and seat.kind == "tray":
            slot_parts = list(dict.fromkeys(h.part for h in self.order if h.seat == "tray"))
            n = len(slot_parts)
            i = slot_parts.index(goal.part)
            v = -seat.half[1] + (i + 0.5) * 2 * seat.half[1] / n
            lx = 0.0
            c = seat.xy + fx.dir_world((lx, v))
            long_axis = np.append(fx.dir_world((0.0, 1.0)), 0.0)
            if kind == "bolt" and goal.pose == "standing":
                d = bolt_dims(part.part_id)
                if self._standing_bolt_choice():
                    toward = part.pos[:2] - c
                    c = c + toward * min(.045, min(seat.half) * .4) / max(np.linalg.norm(toward), 1e-9)
                R_part = _bolt_R(np.array([0, 0, -1.0]))
                p_part = np.r_[c, TRAY_FLOOR + .5*d["full"] + .009]
                p_part[2] += .008
                opening = max(g.gap + .022, 2*d["af"]/math.sqrt(3) + .014)
                for phase in (0., math.pi/12):
                    poses = [_rz(i*math.pi/6 + phase) @ R_part for i in range(12)]
                    poses.sort(key=lambda r: _angle_between(self._held_tcp()[0], r @ g.part_rel_R.T))
                    for rise in (0., .012, .024):
                        for rp in poses:
                            tgt = self._target_from_part(g, rp, p_part + np.array([0.,0.,rise]), drop_dir=np.array([0.,0.,1.]), pre=.018 if self._standing_bolt_choice() else .075)
                            q, ok = self.ik(tgt["p"], tgt["R"], [self.end_q(), HZ_SEED, TD_SEED])
                            if ok and min(self._pad_clearance(q, gap) for gap in (g.gap, (g.gap+opening)/2, opening)) > .003 and self._target_safe(tgt):
                                return tgt
                raise NoClearPath("standing release intersects fixture")
            if kind == "bolt":
                d = bolt_dims(part.part_id)
                cur_R, _ = g.part_for_tcp(*self._held_tcp())
                head = cur_R[:, 0]
                if g.style in ("bolt_standing",):
                    # keep it standing: any pose in the tray counts
                    R_part = cur_R
                    p_part = np.array([c[0], c[1], TRAY_FLOOR + 0.5 * d["full"] + 0.012])
                    return self._target_from_part(g, R_part, p_part, drop_dir=np.array([0, 0, 1.0]), pre=0.055)
                sgn = 1.0 if (head[:2] @ long_axis[:2]) >= 0 else -1.0
                if g.style == "bolt_leaning":
                    # keep the gripper top-down: yaw the held (tilted) bolt so it leans along the tray's long
                    # side, lower its head into the tray and let it tip over inside
                    hxy = head[:2] / max(np.linalg.norm(head[:2]), 1e-6)
                    target = sgn * long_axis[:2]
                    dyaw = math.atan2(target[1], target[0]) - math.atan2(hxy[1], hxy[0])
                    R_part = _rz(dyaw) @ cur_R
                    ext = np.array([R_part[:, 0] @ np.array([0, 0, 1.0]) * x for x in (d["head_x"] + 0.5 * d["hh"],
                                                                                       d["tip_x"])])
                    low = float(min(ext))  # lowest point relative to the body origin
                    p_part = np.array([c[0], c[1], TRAY_FLOOR + 0.012 - low + 0.5 * d["af"] * abs(R_part[2, 1])])
                    return self._target_from_part(g, R_part, p_part, drop_dir=np.array([0, 0, 1.0]), pre=0.055)
                p_part = np.array([c[0], c[1], TRAY_FLOOR + 0.5 * d["af"] + .014])
                fast = self._tray_yaw_target(g, part, cur_R, p_part, seat, v, n)
                if fast is not None:
                    return fast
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
                return {"R": Rt, "p": pt, "pre": pt + np.array([0, 0, 0.10]), "retreat": None, "slow": 0.3}
            # nut / washer: centre over the slot, turned about the vertical so the fingers close along the tray's
            # long side (95 mm across, 222 mm along): closing across it put the open 2F-140 fingers of a 60 mm
            # washer against the tray wall / block face (114 N measured; over 150 N with a 3 mm table error)
            cur_R, _ = g.part_for_tcp(*self._held_tcp())
            R_part = cur_R
            # If both open pad corners fit well inside the tray, preserve the current yaw.
            R_hold = self._held_tcp()[0]
            half_open = .5 * (g.gap + .022) + .012
            width = (abs(fx.to_local(c + R_hold[:2,1] * half_open)[0] - fx.to_local(c)[0])
                     + abs(fx.to_local(c + R_hold[:2,0] * .014)[0] - fx.to_local(c)[0]))
            if width > seat.half[0] - .005 and not (kind == "nut" and part.pose == "on_edge"):
                y_tcp = (cur_R @ g.part_rel_R.T)[:, 1]
                if abs(y_tcp[2]) < 0.5:  # tool roughly vertical: the closing axis is horizontal
                    th = yaw_of(long_axis) - yaw_of(y_tcp)
                    th = (th + math.pi / 2) % math.pi - math.pi / 2  # +-90 deg: the nearer of the two alignments
                    R_part = _rz(th) @ cur_R
            h = k["thickness"] if kind != "nut" or part.pose != "on_edge" else k["across_flats"]
            p_part = np.array([c[0], c[1], TRAY_FLOOR + 0.5 * h + .012])
            return self._target_from_part(g, R_part, p_part, drop_dir=np.array([0, 0, 1.0]), pre=0.055)
        if seat is not None and seat.kind == "hole_vertical" and kind == "bolt":
            base_yaw = yaw_of(fx.dir_world((1.0, 0.0)))
            # (_insertion_yaw: a +-40 deg search for reach helped bolt_and_nut, hurt h1/h2 -> off.) The fixture's +x
            # is kept whenever its pre-place, insertion and retreat poses are inside the real arm's safety box;
            # with the tool level, wrist 2 sits ~0.35 m behind the TCP and can cross the left/right plane, so
            # otherwise the nearest safe yaw is used.
            if self._ins_off is not None and self._ins_off[0] == (goal.part, goal.seat):
                return self._bolt_hole_target(goal, part, seat, base_yaw + self._ins_off[1])
            first = None
            offsets = [0.,.35,-.35,.7,-.7,1.05,-1.05] + [i*math.pi/4 for i in (1,-1,2,-2,3,-3,4)]
            if seat.xy[0] > .76 or abs(seat.xy[1]) > .43:
                offsets.sort(key=lambda off: -math.cos(base_yaw+off))
            if self._independent_fasteners() and part.part_id == "bolt_m16x50" and seat.xy[0] <= .72:
                start = self.end_q()
                def approach_cost(off):
                    target = self._bolt_hole_target(goal,part,seat,base_yaw+off)
                    q, valid = self.ik(target["pre"],target["R"],[start,_with_w3(HZ_SEED,start)])
                    return np.max(np.abs(q-start)) + .12*abs(off) if valid else math.inf
                offsets.sort(key=approach_cost)
            rejected = self.rejected_insertion_yaws.get((goal.part, goal.seat), set())
            for off in offsets:
                if off in rejected:
                    continue
                tgt = self._bolt_hole_target(goal, part, seat, base_yaw + off)
                if first is None:
                    first = tgt
                if self._target_safe(tgt):
                    if off != 0.0:
                        self.log(f"[safety] insertion yaw {math.degrees(off):+.0f} deg off the fixture x (box)")
                    self._ins_off = ((goal.part, goal.seat), off)
                    return tgt
            if rejected:
                raise NoClearPath("no safe alternate insertion yaw")
            self.log("[safety] no insertion yaw keeps the arm inside the box with margins; fixture x")
            self._ins_off = ((goal.part, goal.seat), 0.0)
            return first
        if seat is not None and seat.kind == "hole_vertical" and kind == "washer":
            target_xy = seat.xy.copy()
            if g.style == "ring" and abs(g.part_rel_p[1]) > .012 and goal.seat != "bore_m30":
                target_xy += .0015 * seat.xy / max(.001, np.linalg.norm(seat.xy))
            drop = (0.014 if self._single_washer_bore() else .014) if k["thickness"] <= .0031 else .0015
            p_part = np.r_[target_xy, seat.top_z + 0.5 * k["thickness"] + drop]
            cur_R, _ = g.part_for_tcp(*self._held_tcp())
            target = self._target_from_part(g, _flat_like(cur_R), p_part, drop_dir=np.array([0, 0, 1.0]), pre=0.08)
            if g.style == "ring" and goal.seat == "bore_m30":
                # Rim pinches unload toward the moving jaw. Correct in the
                # gripper frame, keeping the ring centred at its support.
                shift = .0006 * target["R"][:, 1]
                target["p"] += shift
                target["pre"] += shift
            if k["thickness"] <= .0031 and g.style == "washer":
                # The outer pinch unloads toward the moving finger as the thin rim escapes.
                shift = .001 * target["R"][:, 1]
                target["p"] += shift
                target["pre"] += shift
            return self._edge_target(target, p_part, math.pi/4)
        if seat is not None and seat.kind == "hex_pocket":
            if g.style == "direct_edge":
                # At pickup, part x is a side-flat normal and part z points along the approach face.
                # Mapping these independently keeps the jaws on opposite sides of the pocket.
                bottom = seat.top_z - .006
                centre = np.r_[seat.xy, bottom + .5*k["thickness"]]
                normal = self._closest_yaw(seat.flat_normal_yaw, math.pi/3)
                part_rotation = topdown(normal)
                target = self._target_from_part(g, part_rotation, centre, drop_dir=np.array([0.,0.,1.]), pre=.065)
                # Both pad tips stay above the fixture lip through opening.
                lowest = min(target["p"][2]+min(_HULL_POINTS[np.argmin(abs(_HULL_GAPS-w))]@target["R"][2])
                             for w in (g.gap,g.gap+.011,g.gap+.022))
                dz = max(0.,seat.top_z+.0015-lowest)
                for key in ("p","pre"):
                    target[key] = target[key] + [0.,0.,dz]
                centre[2] += dz
                return self._edge_target(target, centre, math.pi/3)
            cur_R, _ = g.part_for_tcp(*self._held_tcp())
            # nut flats: rotate the held nut about z so a flat normal matches the pocket's
            tcp_y = self._held_tcp()[0][:, 1]
            cur = yaw_of(tcp_y[:2])
            cands = [seat.flat_normal_yaw + j * math.pi / 3 for j in range(-6, 7)]
            best = min(cands, key=lambda a: abs(wrap_pi(a - cur)))
            R_part = _rz(wrap_pi(best - cur)) @ _flat_like(cur_R)
            nut_bottom = (seat.top_z+.004 if k["across_flats"] < .030 and seat.across_flats-k["across_flats"] > .012 else BLOCK_TOP-.006)
            p_part = np.array([seat.xy[0], seat.xy[1], nut_bottom + 0.5 * k["thickness"]])
            target = self._target_from_part(g, R_part, p_part, drop_dir=np.array([0, 0, 1.0]), pre=0.07)
            return self._edge_target(target, p_part, math.pi/3)
        if not goal.seat and goal.on:  # washer onto a standing bolt
            base = sc.parts[goal.on]
            pts = base.bolt_points()
            bd = bolt_dims(base.part_id)
            tip = pts["tip"]
            cur_R, _ = g.part_for_tcp(*self._held_tcp())
            thin = k["thickness"] <= .0031
            head_surface = pts["head"][2] + bd["hh"] / 2
            p_part = np.r_[tip[:2], head_surface + .5 * k["thickness"] + (.014 if thin else .003)]
            pre_h = float(tip[2]) + .03 - p_part[2]
            target = self._target_from_part(g, _flat_like(cur_R), p_part, drop_dir=np.array([0, 0, 1.0]),
                                            pre=pre_h, slow=.065 if thin else .2)
            if thin and k["inner_diameter"] - bd["d"] > .003:
                shift = -.0008 * target["R"][:, 1]
                target["p"] += shift
                target["pre"] += shift
            return self._edge_target(target, p_part, math.pi/4)
        raise RuntimeError(f"no placement for goal {goal}")

    def _tray_yaw_target(self, g: Grasp, part: PartEst, cur_R, p_part, seat, v_slot: float, n_slots: int):
        """A lying bolt dropped in the tray: anywhere inside counts (head, tip and centre in the inner rectangle),
        so instead of turning it along the tray's long side, keep the held yaw or turn it only as far as needed to
        fit its slot with margins: the transport's wrist turn (0.05 rad / step clamp) is what sets its duration.
        Returns the target of the fitting yaw with the shortest joint move, or None."""
        d = bolt_dims(part.part_id)
        fx = self.scene.fixture
        x_flat = np.array([cur_R[0, 0], cur_R[1, 0], 0.0])
        if np.linalg.norm(x_flat) < 0.5:
            return None
        x_flat /= np.linalg.norm(x_flat)
        r_head = d["af"] / math.sqrt(3.0)
        half_u, half_v = seat.half[0], seat.half[1] / max(n_slots, 1)
        c_loc = fx.to_local(p_part[:2])
        q0 = self.end_q()
        seeds = [q0, _with_w3(TD_SEED, q0), TD_SEED]
        g_rel_half = 0.5 * (g.gap + 0.022) + 0.0075 + 0.004  # open pads' outer faces
        cands = []
        for k_ in range(-12, 13):
            th = k_ * math.pi / 24  # +-90 deg in 7.5 deg steps (the drop is symmetric under 180 deg)
            hx = _rz(th) @ x_flat
            nx = np.array([-hx[1], hx[0], 0.0])
            pts = []
            for s_, rr in ((0.5 * d["full"], r_head), (-0.5 * d["full"], 0.5 * d["d"])):
                for sgn_ in (-1.0, 1.0):
                    pts.append(p_part[:2] + hx[:2] * s_ + nx[:2] * rr * sgn_)
            ok = True
            for p_ in pts:
                lu, lv = fx.to_local(p_)
                lu0, lv0 = fx.to_local(seat.xy)
                if abs(lu - lu0) > half_u - 0.007 or abs(lv - c_loc[1]) > half_v - 0.004 or \
                        abs(lv - lv0) > seat.half[1] - 0.007:
                    ok = False
                    break
            if not ok:
                continue
            Rt, pt = g.tcp_for_part(_rz(th) @ cur_R, p_part)  # the held pose turned about the vertical
            if Rt[2, 2] > -0.95:  # keep the tool top-down
                continue
            pads = [pt[:2] + Rt[:2, 1] * g_rel_half * s_ for s_ in (-1.0, 1.0)]
            lu0, _lv0 = fx.to_local(seat.xy)
            if any(abs(fx.to_local(p_)[0] - lu0) > half_u - 0.003 for p_ in pads):
                continue
            cands.append((abs(th), th, Rt, pt))
        if not cands:
            self.log("[plan] tray drop: no yaw fits the slot; along the long side")
            return None
        cands.sort(key=lambda c_: c_[0])
        best = None
        for _a, th, Rt, pt in cands[:8]:
            pre = pt + np.array([0, 0, 0.07])
            q_pre, ok = self.ik(pre, Rt, seeds)
            if not ok:
                continue
            q_p, ok = self.ik(pt, Rt, [q_pre])
            if not ok:
                continue
            # duration of the joint move there: the joint clamp or the flange budget, whichever binds
            cost = max(float(np.max(np.abs(q_pre - q0))) / 0.0495,
                       float(np.linalg.norm(self.kin.flange(q_pre) - self.kin.flange(q0))) / FLANGE_STEP)
            if best is None or cost < best[0] - 0.5:
                best = (cost, th, Rt, pt)
        if best is None:
            self.log(f"[plan] tray drop: {len(cands)} fitting yaws, none reachable; along the long side")
            return None
        _c, th, Rt, pt = best
        self.log(f"[plan] tray drop: bolt turned {math.degrees(th):+.0f} deg (fits its slot; no long-side turn)")
        return {"R": Rt, "p": pt, "pre": pt + np.array([0, 0, .035]), "retreat": None, "slow": 0.3}

    def _bolt_hole_target(self, goal: GoalEst, part: PartEst, seat, approach_yaw: float) -> dict:
        """Bolt into a vertical hole, head up, the TCP level along `approach_yaw`."""
        sc = self.scene
        g = self.grasp
        d = bolt_dims(part.part_id)
        R_ref = horizontal(approach_yaw)
        # bolt head up, its yaw chosen so the TCP is horizontal along approach_yaw
        R_part = R_ref @ g.part_rel_R
        R_part = _bolt_R_up_like(R_part)
        rest = seat.top_z
        if goal.on:
            rest += KIT[sc.parts[goal.on].part_id]["thickness"] if goal.on in sc.parts else 0.005
        # release with the tip just above the entry: the bore's 45 deg chamfer (10 mm capture) or the washer
        # hole guides the falling bolt, whatever the bolt crept along the pads while carried
        entry_face = rest if goal.on else BLOCK_TOP
        heavy = part.part_id == "bolt_m30x100"  # 65 g: creeps along the pads, so let the chamfer guide it
        if g.style == "head_flat":
            tip_z = entry_face - d["L"] - .0012 if self._m24_fixture_pair() else rest - d["L"] + .0015
        elif goal.on:
            tip_z = seat.top_z - 0.016  # establish bore engagement before opening the pads
        elif part.part_id == "bolt_m24x70":
            tip_z = entry_face - (.032 if part.name in self.reoriented_bolts else (0.028 if part.pose == "lying" and self._qualified_layout() and not getattr(self.perceive, "real_robot_mode", False) else .030))
        elif heavy:
            # Guide a long free bolt through the mouth before an unsupported release.
            tip_z = entry_face + M30_TIP_DZ - .014
        elif part.part_id == "bolt_m16x50" and self._fast_motion():
            tip_z = entry_face - 0.012
        else:
            tip_z = entry_face - 0.016
        axis_xy = seat.xy
        if goal.on in self.scene.placed_centres:
            # Aim through the shared aperture. This estimate comes from two stationary side camera rays.
            error = self.scene.placed_centres[goal.on] - axis_xy
            distance = float(np.linalg.norm(error))
            if heavy and goal.on in sc.parts and .001 < distance <= .006:
                bore_room = max(0., (seat.diameter - d["d"])/2)
                washer_room = max(0., (KIT[sc.parts[goal.on].part_id]["inner_diameter"] - d["d"])/2)
                fraction = min(bore_room/max(1e-6,bore_room+washer_room), .8*bore_room/distance)
                axis_xy = axis_xy + fraction*error
            elif not heavy:
                axis_xy = axis_xy + .5*error*min(1., .004/max(distance,1e-9))
        p_part = np.r_[axis_xy, tip_z-d["tip_x"]]
        tgt = self._target_from_part(g, R_part, p_part, drop_dir=np.array([0, 0, 1.0]), pre=0.07,
                                     retreat_dir=-R_ref[:, 2], slow=0.07 if goal.on else 0.12)
        entry_rise = (entry_face + 0.012) - tip_z  # tip 12 mm above the entry face
        if g.style == "head_flat" and self._m24_fixture_pair():
            correction = -.00010*tgt["R"][:, 1] - .00045*tgt["R"][:, 2]
            for key in ("p", "pre"):
                tgt[key][:2] += correction[:2]
        tgt["entry"] = tgt["p"] + np.array([0, 0, entry_rise])
        if g.style == "head_flat" and not self._m24_fixture_pair():
            tgt["pre"] = tgt["entry"] + np.array([0., 0., .035])
        return tgt

    def _target_safe(self, tgt: dict) -> bool:
        """Pre-place, place and retreat poses of a target all reachable inside the safety box (with margins)."""
        q0 = self.end_q()
        seeds = [q0, _with_w3(HZ_SEED, q0), HZ_SEED, _with_w3(TD_SEED, q0), TD_SEED]
        q_pre, ok = self.ik(tgt["pre"], tgt.get("pre_R",tgt["R"]), seeds)
        if not ok:
            return False
        if "pre_R" in tgt:
            path, ok = cart_line(self.kin,q_pre,tgt["level"]-W,tgt["R"],v_lin=.20)
            if not (ok and path and self._box_ok(path) and self._pad_sweep_ok(q_pre,path,self.grasp.gap)):
                return False
            q_pre = path[-1]
        if "entry" in tgt:
            q_e, ok = self.ik(tgt["entry"], tgt["R"], [q_pre])
            if not ok:
                return False
            q_pre = q_e
        q_p, ok = self.ik(tgt["p"], tgt["R"], [q_pre])
        if not ok:
            return False
        if self.released:
            # The intended support can share the target axis; other seated parts must clear the jaws.
            pos, rot = self.tcp_world(q_p)
            jaw = _HULL_POINTS[int(np.argmin(np.abs(_HULL_GAPS - (self.grasp.gap + .018))))]
            jaw = jaw @ rot.T + pos
            goal = self.order[self.goal_i]
            for name, (centre, height, radius) in self.released.items():
                if name != goal.on and np.any((jaw[:,2] < height+.003) &
                                              (np.linalg.norm(jaw[:,:2]-centre,axis=1) < radius+.003)):
                    return False
        back = tgt["retreat"] if tgt.get("retreat") is not None else -tgt["R"][:, 2]
        up = np.array([0.0, 0.0, 1.0])
        for off in (back * 0.07, back * 0.05, back * 0.035 + up * 0.04):  # the retreats _place may use
            _q_r, ok = self.ik(tgt["p"] + off, tgt["R"], [q_p])
            if ok and self._box_ok([q_p*(1-t)+_q_r*t for t in (.25,.5,.75)],1.0):
                if "entry" not in tgt or self._box_ok([q_pre*(1-t)+q_p*t for t in (.25,.5,.75)],1.0):
                    return True
        return False

    def _edge_target(self, target, centre, symmetry):
        nearby = [(pos, radius) for pos, height, radius in self.released.values()
                  if height > centre[2] - .02 and np.linalg.norm(pos - centre[:2]) < .15]
        if centre[0] <= .76 and abs(centre[1]) <= .43:
            if not nearby or self._target_safe(target):
                return target
        pool=[]
        for index in range(round(2*math.pi/symmetry)):
            yaw=_rz(index*symmetry)
            candidate=dict(target,R=yaw@target["R"])
            for key in ("p","pre"):
                candidate[key]=centre+yaw@(target[key]-centre)
            pool.append(candidate)
        def clearance_cost(candidate):
            bracket = (candidate["p"] - .14 * candidate["R"][:,0])[:2]
            gap = min((np.linalg.norm(bracket - pos) - r for pos, r in nearby), default=.15)
            return max(0., .09-gap), bracket[0] if centre[0] > .76 else 0.
        pool.sort(key=clearance_cost)
        for candidate in pool:
            if self._target_safe(candidate):
                return candidate
        if centre[0] > .81:
            for degrees in (8,11,14):
                for candidate in pool:
                    rot=_rot_axis([0,1,0],-math.radians(degrees))
                    angled=rot@candidate["R"]
                    # Tilt about the held object at hover. Level well above the final release.
                    pre=candidate["pre"]+(candidate["R"]-angled)@self.grasp.part_rel_p
                    trial=dict(candidate,pre=pre,pre_R=angled,level=.55*candidate["pre"]+.45*candidate["p"])
                    if self._target_safe(trial):
                        return trial
        raise NoClearPath("no clear symmetric edge placement")

    def _insertion_yaw(self, g: Grasp, base_yaw: float, seat) -> float:
        """Approach yaw for a horizontal bolt insertion: the fixture's +x (from the tray side) or up to 40 deg
        off it, whichever pose is reachable, collision-free and nearest in joint space to the current one."""
        q0 = self.end_q()
        best = (np.inf, base_yaw)
        for off in (0.0, 0.35, -0.35, 0.7, -0.7):
            yaw = base_yaw + off
            R = horizontal(yaw)
            Rp = _bolt_R_up_like(R @ g.part_rel_R)
            Rt, _ = g.tcp_for_part(Rp, np.zeros(3))
            # the TCP sits back from the bolt axis along -approach; evaluate at a mid-insertion height
            pt = np.array([seat.xy[0], seat.xy[1], BLOCK_TOP + 0.10]) - Rt @ g.part_rel_p + Rp @ np.zeros(3)
            q, ok = self.ik(pt, Rt, [q0, _with_w3(HZ_SEED, q0), HZ_SEED])
            if not ok or not self._config_ok(q):
                continue
            cost = float(np.max(np.abs(q - q0))) + 0.3 * abs(off)
            if cost < best[0]:
                best = (cost, yaw)
        return best[1]

    def _held_tcp(self) -> tuple[np.ndarray, np.ndarray]:
        p, R = self.tcp_world(self.end_q())
        return R, p

    def _best_part_R_about_z(self, g: Grasp, R_part) -> np.ndarray:
        """Spin the desired part orientation about world z to the TCP yaw nearest the current one."""
        _p, Rc = self.tcp_world(self.end_q())
        best, best_c = R_part, np.inf
        for k in range(12):
            Rp = _rz(k * math.pi / 6) @ R_part
            Rt = Rp @ g.part_rel_R.T
            c = math.acos(max(-1, min(1, (np.trace(Rc.T @ Rt) - 1) / 2)))
            if c < best_c:
                best, best_c = Rp, c
        return best

    def _target_from_part(self, g: Grasp, R_part, p_part, *, drop_dir, pre, retreat_dir=None, slow=0.3) -> dict:
        R, p = g.tcp_for_part(R_part, p_part)
        return {"R": R, "p": p, "pre": p + drop_dir * pre, "retreat": retreat_dir, "slow": slow}

    # ------------------------------------------------------------------ transport / place
    def _qualified_layout(self):
        from .scene import INTENDED
        if not self.order or self.scene is None:
            return False
        if len(self.order) == 1:
            return True
        if self._m24_fixture_pair():
            return True
        if self.fast_layout is None:
            parts = [self.scene.parts.get(g.part) for g in self.order]
            self.fast_layout = all(part is not None for part in parts)
            for goal,part in zip(self.order,parts):
                if part is None:
                    continue
                if (goal.on or goal.seat in ("bore_m30", "hex_m36") or
                        goal.seat.startswith("bore_") and part.kind == "bolt" and INTENDED.get(goal.seat) != part.part_id or
                        part.part_id == "bolt_m24x70" and part.pose != "lying"):
                    self.fast_layout = False
        return self.fast_layout

    def _independent_fasteners(self):
        """Two separate seats, with an observed source for both placements."""
        if len(self.order) != 2 or not self._qualified_layout() or any(g.on or g.part not in self.scene.parts for g in self.order):
            return False
        kinds = {self.scene.seats[g.seat].kind for g in self.order if g.seat in self.scene.seats}
        if kinds == {"hex_pocket","hole_vertical"}:
            return True
        if (self.order[0].seat == self.order[1].seat or any(g.seat not in self.scene.seats for g in self.order)
                or not any(self.scene.parts[g.part].part_id in ("nut_m24","bolt_m24x70") for g in self.order)):
            return False
        return kinds == {"hex_pocket"}

    def _m24_tray_pair(self):
        return (len(self.order) == 2 and self.order[0].seat == "tray" and self.order[1].seat == "bore_m24"
                and all(not g.on and g.seat in self.scene.seats for g in self.order))

    def _m24_fixture_pair(self):
        if (len(self.order) != 2 or self.scene is None or getattr(self.perceive, "real_robot_mode", False)
                or len(self.scene.obstacles) >= 3 or len(self.scene.parts) - len(self.order) >= 3):
            return False
        from .scene import INTENDED
        seats = {g.seat for g in self.order}
        return ("bore_m24" in seats and (self.order[0].seat == "hex_m24" or bool(seats & {"hex_m30", "hex_m36"})) and
                all(not g.on and g.part in self.scene.parts and
                    INTENDED.get(g.seat) == self.scene.parts[g.part].part_id for g in self.order))

    def _two_free_bores(self):
        return (len(self.order) == 2 and self.order[0].seat != self.order[1].seat
                and all(not g.on and g.part in self.scene.parts and g.seat in self.scene.seats
                        and self.scene.seats[g.seat].kind == "hole_vertical" for g in self.order))

    def _fast_motion(self):
        if self.mode != "laydown" and getattr(self, "narrow_landing_goal", None) == self.goal_i:
            return True
        if (getattr(self.perceive, "real_robot_mode", False) or not self.order or not self._qualified_layout()
                or self.mode == "laydown" or self.state == "laid"):
            return False
        if self.held_part and self.grasp and self.grasp.style == "bolt_leaning" and any(g.seat.startswith("bore_") for g in self.order):
            return False
        if (len(self.order) == 1 and self.order[0].part in self.scene.parts and
                self.scene.parts[self.order[0].part].kind == "washer" and not self.held_part
                and self.state not in ("at_preplace","placed")):
            return False
        if (self._two_free_bores() and any(self.scene.parts[g.part].part_id=="bolt_m24x70" for g in self.order)
                and all(self.scene.parts[g.part].pose in ("lying","flat") for g in self.order)):
            return True
        return self._independent_fasteners() or (len(self.order) == 1 and
                self.order[0].seat == "tray" and not self.order[0].pose)

    def _append_carry(self, start, lift, crossing, grip):
        from .motion import flange_peak
        selected_lift, selected_crossing = lift, crossing
        base_z = self.tcp_world(start)[0][2]
        first = next((i for i,q in enumerate(lift) if self.tcp_world(q)[0][2] >= base_z+.035), len(lift))
        if 0 < first < len(lift)-1 and len(crossing) >= 5:
            end = min(6, len(crossing)-2)
            q0, q3 = lift[first], crossing[end]
            ticks = max(4, len(lift)-first+end-1)
            q1 = q0 + (lift[first]-lift[first-1]) * ticks/3
            q2 = q3 - (crossing[end+1]-q3) * ticks/3
            curved = [(1-u)**3*q0 + 3*u*(1-u)**2*q1 + 3*u*u*(1-u)*q2 + u**3*q3
                      for u in np.arange(1, ticks+1)/ticks]
            if (np.max(np.abs(np.diff(np.vstack([q0, *curved]),axis=0))) < .0495
                    and flange_peak(self.kin, q0, curved) <= FLANGE_STEP and self._box_ok(curved, .6)
                    and all(self._config_ok(q) for q in curved)
                    and self._pad_sweep_ok(q0, curved, self.grasp.gap)):
                selected_lift = lift[:first+1]
                selected_crossing = curved + crossing[end+1:]
        self.plan.extend(selected_lift, grip, "lift")
        high = selected_lift[-1] if selected_lift else start
        self.plan.steps.append(Step(high.copy(), grip, "CHECK_HELD"))
        self.plan.extend(selected_crossing, grip, "transport")

    def _short_transfer(self, q0, q1, grip0, grip1, gaps, tag):
        p0, r0 = self.tcp_world(q0)
        p1, r1 = self.tcp_world(q1)
        gap = self.grasp.gap if self.held_part else max(gaps)
        best = None
        for fraction in (.27, .53, .76):
            rotation = _slerp(r0, r1, fraction)
            point = (1.-fraction)*p0 + fraction*p1
            for height in (.035,.080,.14):
                waypoint = point.copy()
                waypoint[2] = max(point[2]+height, min(p0[2],p1[2])+.05)
                q, ok = self.ik(waypoint, rotation, [q0 + fraction*(q1-q0),q0,q1])
                if not ok:
                    continue
                cost = np.max(np.abs(q-q0)) + np.max(np.abs(q1-q))
                if best is not None and cost >= best[0]:
                    continue
                if (self._path_ok(q0,q,gaps=gaps) and self._path_ok(q,q1,gaps=gaps)
                        and self._pad_sweep_ok(q0,[q,q1],gap)):
                    best = (cost,q)
        if best is None:
            return False
        mid = best[1]
        self.move(q0, mid, grip0, grip1, tag)
        self.move(mid, q1, grip1, tag=tag)
        return True

    def _carry_to_seat(self, target, grip, lifted):
        """Lift clear of the pickup, then rotate while crossing to the seat on one IK branch."""
        q = self.end_q()
        tcp, rotation = self.tcp_world(q)
        gap = self.grasp.gap
        goal = self.order[self.goal_i]
        seat = self.scene.seats[goal.seat]
        center = np.r_[seat.xy, target["p"][2]]
        angles = (0, 60, -60)
        options = []
        for degrees in angles:
            yaw = _rz(math.radians(degrees))
            candidate = dict(target, R=yaw @ target["R"])
            if "pre_R" in target:
                candidate["pre_R"] = yaw @ target["pre_R"]
            for key in ("p", "pre", "entry", "level"):
                if key in target:
                    candidate[key] = center + yaw @ (target[key]-center)
            if target.get("retreat") is not None:
                candidate["retreat"] = yaw @ target["retreat"]
            end, ok = self.ik(candidate["pre"], candidate.get("pre_R",candidate["R"]),
                              [q, _with_w3(HZ_SEED,q), _with_w3(TD_SEED,q)])
            if ok:
                cost = np.max(np.abs(end-q)) + .05*np.linalg.norm(end-q)
                options.append((float(cost), int(degrees), end, candidate))
        for _, degrees, end, candidate in sorted(options, key=lambda x:x[0]):
            if degrees and not self._target_safe(candidate):
                continue
            for rise in ((0., .045, .095, .15) if lifted else (.035, .08, .16)):
                extraction = []
                if rise:
                    extraction, ok = cart_line(self.kin, q, tcp + [0., 0., rise] - W, rotation, v_lin=.43)
                    if not ok or not extraction or not self._box_ok(extraction, .6) or not self._pad_sweep_ok(q, extraction, gap):
                        continue
                high = extraction[-1] if extraction else q
                if not (self._path_ok(high, end) and self._pad_sweep_ok(high, [end], gap)):
                    continue
                crossing = joint_move(self.kin, high, end)
                if not crossing or not self._box_ok(crossing, .6):
                    continue
                self._append_carry(q, extraction, crossing, grip)
                self._tgt = candidate
                self.plan.barrier()
                return True
        return False

    def _unobstructed_tray_carry(self, target, grip):
        """Lift, cross the fixture and descend once from a checked clearance height."""
        if self.released or getattr(self, "source_neighbours", []):
            return False
        q0 = self.end_q()
        p0, rotation = self.tcp_world(q0)
        gap = self.grasp.gap
        upright = self.order[self.goal_i].pose == "standing"
        if not upright:
            # Cross directly to the release pose when both the full carried
            # assembly and the pad sweep clear the lip throughout the crossing.
            for rise in (.035, .060, .085):
                lift, ok = cart_line(self.kin, q0, p0+[0., 0., rise]-W, rotation, v_lin=.42)
                if not ok or not lift or not self._box_ok(lift, .6) or not self._pad_sweep_ok(q0, lift, gap):
                    continue
                end, ok = self.ik(target["p"], target["R"], [lift[-1], TD_SEED])
                if not ok or not self._path_ok(lift[-1], end):
                    continue
                crossing = joint_move(self.kin, lift[-1], end)
                if (crossing and self._box_ok(crossing, .6) and self._pad_sweep_ok(lift[-1], crossing, gap)
                        and all(self._config_ok(q) for q in crossing)):
                    self.plan.extend(lift, grip, "lift")
                    self.plan.steps.append(Step(lift[-1].copy(), grip, "CHECK_HELD"))
                    self.plan.extend(crossing, grip, "transport")
                    target["pre"] = target["p"]
                    self.plan.barrier()
                    return True
        low_clearance = () if self.grasp.style == "bolt_leaning" else ((.035, .012), (.050, .018))
        for rise, clearance in low_clearance + ((.035, .030), (.045, .045), (.065, .065), (.085, .085), (.11, .11), (.11, .15), (.15, .11), (.15, .15)):
            raised = p0 + np.array([0., 0., rise])
            lift, reached = cart_line(self.kin, q0, raised - W, rotation, v_lin=.35)
            if not reached or not lift or not self._box_ok(lift, .6):
                continue
            if not self._pad_sweep_ok(q0, lift, gap):
                continue
            above = target["p"] + np.array([0., 0., clearance])
            top, reached = self.ik(above, target["R"], [lift[-1], TD_SEED])
            if not reached:
                continue
            crossing = joint_move(self.kin, lift[-1], top)
            end, reached = cart_line(self.kin, top, target["p"] - W, target["R"], v_lin=.35)
            if not (crossing and end and reached and self._box_ok(crossing + end, .6)
                    and all(self._config_ok(q) for q in crossing)
                    and self._pad_sweep_ok(top, end, gap)):
                continue
            target["pre"] = above
            self.plan.extend(lift, grip, "lift")
            self.plan.steps.append(Step(lift[-1].copy(), grip, "CHECK_HELD"))
            self.plan.extend(crossing, grip, "transport")
            self.plan.barrier()
            return True
        return False

    def _carry_edge_to_pocket(self, goal, target, grip):
        """Turn the pinched nut while moving from its checked lift to a symmetric pocket approach."""
        from .sweep_guard import SweepGuard
        q = self.end_q()
        seat = self.scene.seats[goal.seat]
        centre = np.r_[seat.xy, target["p"][2]]
        guard = SweepGuard(self.scene, self.released, goal.part, _HULLS, self.grasp)
        choices = []
        for i in range(6):
            yaw = _rz(i * math.pi / 3)
            candidate = dict(target, R=yaw @ target["R"])
            for key in ("p", "pre", "level"):
                if key in target:
                    candidate[key] = centre + yaw @ (target[key] - centre)
            if "pre_R" in target:
                candidate["pre_R"] = yaw @ target["pre_R"]
            if target.get("retreat") is not None:
                candidate["retreat"] = yaw @ target["retreat"]
            end, ok = self.ik(candidate["pre"], candidate.get("pre_R", candidate["R"]),
                              [q, _with_w3(HZ_SEED, q), _with_w3(TD_SEED, q)])
            if ok:
                choices.append((np.max(np.abs(q-end)), end, candidate))
        gap = self.grasp.gap
        for _, end, candidate in sorted(choices, key=lambda item: item[0]):
            if not self._target_safe(candidate):
                continue
            crossing = joint_move(self.kin, q, end)
            if (crossing and self._box_ok(crossing, .6) and self._path_ok(q, end)
                    and guard.clear(self.kin, q, crossing, (gap, gap))):
                self.plan.extend(crossing, grip, "transport")
                self.plan.barrier()
                self._tgt = candidate
                return True
        return False

    def _transport(self, goal: GoalEst) -> None:
        g = self.grasp
        g_hold = self.end_g()
        tgt = self._place_target(goal)
        self._tgt = tgt
        q_now = self.end_q()
        p_now, R_now = self.tcp_world(q_now)
        clear = BLOCK_TOP + (0.06 if any(v[1] > BLOCK_TOP for v in self.released.values()) else 0.035)
        lift_z = max(p_now[2] + 0.05, clear + self._low_extent(R_now))
        place_hi = max(tgt["pre"][2], clear + self._low_extent(tgt["R"]))
        turn = _angle_between(R_now, tgt["R"])
        if goal.pose == "standing" and goal.seat == "tray" and len(self.order) == 1:
            if (self._standing_bolt_choice() and not self.source_neighbours
                    and self._carry_to_seat(tgt, g_hold, False)):
                return
            if self._unobstructed_tray_carry(tgt,g_hold):
                return
        if goal.seat == "tray" and not goal.pose and len(self.order)>1 and not self._m24_tray_pair() and self.scene.parts[goal.part].kind == "bolt":
            # Leave clearance for the low hex head, particularly above a first deposited bolt.
            tgt = self._tgt = dict(tgt, p=tgt["p"] + np.array([0., 0., .016]))
        if goal.seat == "tray" and not goal.pose and len(self.order)==1:
            if g.style in ("bolt_lying", "bolt_standing", "bolt_leaning", "washer"):
                # Open above the lip. A jaw still holding the bolt can otherwise
                # compress the bolt against the tray during the final descent.
                height = .039 if g.style == "washer" else (.031 if g.style == "bolt_leaning" else .035)
                tgt = self._tgt = dict(tgt, p=tgt["p"] + np.array([0., 0., height]))
            if g.style in ("bolt_lying", "bolt_leaning", "bolt_standing", "washer") and self._unobstructed_tray_carry(tgt, g_hold):
                return
            # A short vertical extraction is sufficient before a checked diagonal carry to the tray.
            q0 = self.lift_to(p_now[2] + .035, v=.35, grip=g_hold)
            qpre, ok = self.ik(tgt["pre"], tgt["R"], [q0,TD_SEED])
            if ok and self._path_ok(q0, qpre):
                self.plan.steps.append(Step(q0.copy(), g_hold, "CHECK_HELD"))
                self.move(q0,qpre,g_hold,tag="transport")
                self.plan.barrier()
                return
        if (self._fast_motion() and self._independent_fasteners() and not self.source_neighbours
                and g.style == "nut_flat" and self._carry_to_seat(tgt, g_hold, False)):
            return
        if g.style == "direct_edge" and not self.source_neighbours and self._carry_edge_to_pocket(goal, tgt, g_hold):
            return
        if g.style == "direct_lean" and not self.source_neighbours:
            qp, reached = self.ik(tgt["pre"],tgt["R"],[q_now,_with_w3(HZ_SEED,q_now),_with_w3(TD_SEED,q_now)])
            if (reached and math.sin(qp[4])*math.sin(q_now[4]) > 0 and self._path_ok(q_now,qp)
                    and self._pad_sweep_ok(q_now,[qp],g.gap)):
                self.move(q_now,qp,g_hold,tag="transport")
                self.plan.barrier()
                return
        if turn > math.radians(45) and goal.seat and (self.scene.seats[goal.seat].kind == "hole_vertical" or g.style == "direct_edge"):
            # turn to the insertion orientation while lifting, pivoting about the grasp point: the part spends
            # little time hanging along the pads (it creeps) and the turn overlaps the lift
            pivot = np.array([0.0, 0.0, zfar_for_gap(g.gap) - 0.03])
            rise = max(0.16, clear + self._low_extent(tgt["R"]) - p_now[2] + 0.02)
            heavy = self.scene.parts[goal.part].part_id == "bolt_m30x100"
            ups = (0.,) if g.style in ("direct_lean", "direct_edge") else (0.04,) if heavy else (0.04, 0.08, 0.12)  # (M30: only the low turn; else the smooth pivot)
            fine = self.scene.parts[goal.part].part_id == "bolt_m16x50" and not goal.on
            retracted = False
            if fine and p_now[0] > .74:
                # An in-place pivot can sweep the flange through the front plane. Bring it back
                # toward the base before rotating, with the bolt safely lifted off the table.
                high = p_now + np.array([0., 0., .07])
                lift, ok = cart_line(self.kin, q_now, high-W, R_now, v_lin=.30)
                inside = high + np.array([-.10, 0., .015])
                if ok and lift and self._box_ok(lift,.6) and self._pad_sweep_ok(q_now,lift,g.gap):
                    path, ok = cart_line(self.kin,lift[-1],inside-W,R_now,v_lin=.35)
                    if ok and path and self._box_ok(path,.6) and self._path_ok(lift[-1],path[-1]):
                        self.plan.extend(lift,g_hold,"lift")
                        self.plan.extend(path,g_hold,"transport")
                        rise = max(.09, rise-.07)
                        retracted = True
            ok = self.turn_lift(pivot, rise, tgt, g_hold, ups) or self.pivot_lift(
                pivot, rise, tgt["R"], g_hold,
                n_min=(32 if retracted or self._independent_fasteners() and self.scene.seats[goal.seat].xy[0] <= .72 else (88 if abs(q_now[4]) < 2.9 else 48)) if fine else 14)
            if not ok:
                self.lift_to(min(lift_z, 0.45), grip=g_hold)
        else:
            self.lift_to(min(lift_z, 0.45), grip=g_hold)
        q0 = self.end_q()
        seeds = [q0, _with_w3(HZ_SEED, q0), HZ_SEED, _with_w3(TD_SEED, q0), TD_SEED]
        q_pre, ok = self.ik(tgt["pre"], tgt.get("pre_R",tgt["R"]), seeds)
        if not ok:
            self.log("[plan] pre-place IK failed")
        self.plan.steps.append(Step(q0.copy(), g_hold, "CHECK_HELD"))
        self.loose_neighbours = getattr(self, "source_neighbours", [])
        try:
            self.transfer(q_pre, g_hold, tag="transport")
        finally:
            self.loose_neighbours = []
        self.plan.barrier()

    def turn_lift(self, pivot_tcp, rise, target, grip, ups=(.04, .08, .12)):
        q0 = self.end_q()
        p0, R0 = self.tcp_world(q0)
        pivot = p0 + R0 @ pivot_tcp + np.array([0., 0., rise])
        goal = self.order[self.goal_i]
        part = self.scene.parts[goal.part]
        seat = self.scene.seats[goal.seat]
        axisymmetric = part.kind == "bolt" and seat.kind == "hole_vertical"
        check_side = part.part_id == "bolt_m16x50" and goal.seat == "bore_m16" and not goal.on
        options = [(0., target)]
        if axisymmetric:
            # Rotate the TCP AND its offset about the actual part axis. This keeps the tip on the bore.
            centre = np.r_[seat.xy, 0.]
            rotation = _rz(math.pi)
            turned = dict(target, R=rotation @ target["R"])
            for key in ("pre", "entry", "p"):
                turned[key] = centre + rotation @ (target[key] - centre)
            if target.get("retreat") is not None:
                turned["retreat"] = rotation @ target["retreat"]
            options.append((math.pi, turned))
        n0 = len(self.plan.steps)
        for offset, candidate in options:
            rotation = candidate["R"]
            q1, ok = self.ik(pivot - rotation @ pivot_tcp, rotation, [q0, _with_w3(HZ_SEED, q0), HZ_SEED])
            if not ok or (offset and not self._target_safe(candidate)):
                continue
            if offset:
                qp, ok = self.ik(candidate["pre"], rotation, [q1, _with_w3(HZ_SEED,q1)])
                if not ok or not self._path_ok(q1,qp) or not self._pad_sweep_ok(q1,[qp],self.grasp.gap):
                    continue
            for up in ups:
                qa = self.line(q0, p0 + np.array([0., 0., up]), R0, grip, v=.4, tag="lift")
                same_side = math.sin(qa[4]) * math.sin(q1[4]) > 0
                if (same_side or not (check_side or offset)) and self._path_ok(qa, q1, n=24):
                    self.move(qa, q1, grip, tag="turn_lift")
                    if offset:
                        target.update(candidate)
                        self.log("[plan] same-side half turn to insertion")
                    return True
                del self.plan.steps[n0:]
        return False

    def pivot_lift(self, pivot_tcp: np.ndarray, rise: float, R1: np.ndarray, grip: float, n_min: int = 14) -> bool:
        """Raise the point `pivot_tcp` (TCP frame) straight up by `rise` while the TCP turns to R1 (the turn
        starts after 25% of the rise). Emits the steps only if the whole path is IK-continuous and clear."""
        from .motion import _profile, _slerp
        q0 = self.end_q()
        p0, R0 = self.tcp_world(q0)
        c0 = p0 + R0 @ pivot_tcp
        ang = _angle_between(R0, R1)
        n = max(n_min, int(math.ceil(max(rise / 0.022, ang / 0.075))) + 3)
        for _ in range(4):
            s = _profile(n, 4)
            qs, q, good = [], q0.copy(), True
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
                if n_min >= 48:
                    limit = .026 if np.min(np.abs(np.sin(np.asarray(qs)[:,4]))) < .35 else .0495
                    if steps.max() > limit and steps.max() < .5:
                        n = int(n * min(2., steps.max() / .0495)) + 2
                        continue
                    if steps.max() <= limit and self._box_ok(qs,.6) and all(
                            self._config_ok(qq,table_tol=-.01) for qq in qs[2::3]):
                        self.plan.extend(qs,grip,"pivot_lift")
                        return True
                    return False
                if steps.max() <= .15:
                    path = []
                    prev = q0
                    for q in qs:
                        a, b = math.sin(prev[4]), math.sin(q[4])
                        limit = .024 if a*b <= 0 or min(abs(a), abs(b)) < .35 else .046
                        nseg = max(1, math.ceil(np.max(np.abs(q-prev))/limit))
                        path.extend(prev+(q-prev)*j/nseg for j in range(1,nseg+1))
                        prev = q
                    if self._box_ok(path,.6) and all(self._config_ok(qq, table_tol=-.01) for qq in path[::3]):
                        self.plan.extend(path,grip,"pivot_lift")
                        return True
                    return False
                if steps.max() > 0.5:
                    return False
                n = int(n * min(2.0, steps.max() / 0.0495)) + 2
            else:
                return False
        return False

    def _low_extent(self, R: np.ndarray) -> float:
        """How far below the TCP the pads and the held part reach with the TCP at orientation R (world)."""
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
            Rr, pr = g.part_rel_R, g.part_rel_p
            if part.kind == "bolt":
                d = bolt_dims(part.part_id)
                for x in (d["head_x"] + 0.5 * d["hh"], d["tip_x"]):
                    for r in (np.zeros(3), Rr[:, 1] * 0.5 * d["af"], -Rr[:, 1] * 0.5 * d["af"],
                              Rr[:, 2] * 0.5 * d["af"], -Rr[:, 2] * 0.5 * d["af"]):
                        pts.append(pr + Rr[:, 0] * x + r)
            else:
                rad = 0.5 * (k.get("outer_diameter") or k["across_flats"] * 1.155)
                th = k["thickness"]
                for a in np.linspace(0, 2 * math.pi, 8, endpoint=False):
                    v = Rr[:, 0] * math.cos(a) + Rr[:, 1] * math.sin(a)
                    for h in (-0.5 * th, 0.5 * th):
                        pts.append(pr + v * rad + Rr[:, 2] * h)
        return float(max(-(R @ p)[2] for p in pts)) + 0.005

    def _path_clear(self, q0, q1, n: int = 12) -> bool:
        """The pads / held part stay above the block top while over the fixture (+4 cm)."""
        for t in np.linspace(0.0, 1.0, n):
            q = q0 + (q1 - q0) * t
            p, R = self.tcp_world(q)
            low = p[2] - self._low_extent(R)
            if low < BLOCK_TOP + 0.012 and self.scene.fixture_distance(p[:2]) < 0.06:
                return False
            if low < 0.01:
                return False
        return True

    def _verify_held(self, obs) -> bool:
        if not self.held_part:return True
        part=self.scene.parts[self.held_part]
        low=.066 if part.kind=="nut" and KIT[part.part_id]["across_flats"]<.029 else EMPTY_CLOSED+.03
        return float(obs["proprio"]["gripper"]) > low

    def _recover_drop(self, obs):
        name = self.order[self.goal_i].part
        self.log(f"[exec] {name} slipped during transport")
        self.held_part = ""
        self.retries += 1
        g_open = cmd_for_gap(self.grasp.open_gap) if self.grasp else 1.
        self.grip_ramp(self.end_q(), self.end_g(), g_open, 3, "drop_open")
        self.plan.barrier()
        self.scene = self.perceive(obs, "scene_update", self.scene)
        self.state = "goal"

    def _place(self, obs) -> None:
        goal = self.order[self.goal_i]
        if not self._verify_held(obs):
            self._recover_drop(obs)
            return
        sc = self.perceive(obs, "preplace:" + goal.part, self.scene)
        if sc is not None and sc is not self.scene:
            self.scene = sc
            self._tgt = self._place_target(goal)
        rel = self.perceive(obs, "inhand_late:" + goal.part, self.scene)
        if isinstance(rel, tuple):
            self.grasp.part_rel_R, self.grasp.part_rel_p = rel
            self._tgt = self._place_target(goal)
        tgt = self._tgt
        g = self.grasp
        g_hold = self.end_g()
        q = self.end_q()
        # Align the pads before the short descent. Preserve the commanded tip
        # position while leveling so the M16 head can hang between the pads.
        guided_bolt = "entry" in tgt and self.scene.parts[goal.part].part_id == "bolt_m16x50"
        if (self.state == "at_preplace" and guided_bolt
                and abs(tgt["R"][2, 0]) > math.cos(math.radians(6))):
            heading = np.r_[tgt["R"][:2, 2], 0.]
            level = rot_from_axes(x=[0.,0.,np.sign(tgt["R"][2,0])], z=heading)
            hand_tip = g.part_rel_p + g.part_rel_R[:,0] * bolt_dims(self.scene.parts[goal.part].part_id)["tip_x"]
            shift = (tgt["R"] - level) @ hand_tip
            aligned = dict(tgt, R=level, p=tgt["p"]+shift, pre=tgt["pre"]+shift, entry=tgt["entry"]+shift)
            if self._target_safe(aligned):
                tgt = self._tgt = aligned
        support_washer = self.scene.parts[goal.part].kind == "washer" and any(h.on == goal.part for h in self.order)
        if support_washer or (goal.seat.startswith("hex_") and g.style == "nut_flat"):
            from .nut_alignment import held_center
            from .perception import decode_jpeg
            measured = np.asarray(obs["proprio"]["joint_pos"],float)
            tcp,rot = self.tcp_world(measured)
            pr,pc = g.part_for_tcp(rot,tcp)
            kit = KIT[self.scene.parts[goal.part].part_id]
            if support_washer:
                kit = dict(kit, hole=kit["inner_diameter"])
            observed = held_center(decode_jpeg(obs["images"]["wrist"]),self.perceive._cur_wrist(obs),pc,pr[:,2],kit)
            if observed is not None:
                delta = observed - pc[:2]
                gain = .85 if support_washer else .2
                trial = dict(tgt, p=tgt["p"]-np.r_[gain*delta,0.])
                if np.linalg.norm(delta)<.004 and self._target_safe(trial):
                    tgt = trial
        if goal.seat.startswith("hex_") and g.style == "direct_edge":
            part = self.scene.parts[goal.part]
            # A standing nut slides out along the pitching pads during the carry.
            # Correct the height before projecting its upper rim at pre-place.
            slip = np.array([-.0010, 0., .0030])
            g.part_rel_p = g.part_rel_p + slip
            shift = -(tgt["R"] @ slip)
            tgt = dict(tgt, p=tgt["p"]+shift, pre=tgt["pre"]+shift)
            from .nut_alignment import pocket_alignment
            measured = np.asarray(obs["proprio"]["joint_pos"], float)
            tcp, rot = self.tcp_world(measured)
            pr, pc = g.part_for_tcp(rot, tcp)
            frames = self.perceive._frames(obs, "images")
            cameras = [self.perceive._cur_wrist(obs), self.perceive.side["left"], self.perceive.side["right"]]
            seat = self.scene.seats[goal.seat]
            delta, yaw = pocket_alignment(frames, cameras, pc, pr, KIT[part.part_id], seat)
            delta *= .35
            turn = _rz(.25*yaw)
            # Rotate around the held centre; the TCP is offset from it on the tilted pinch.
            trial = dict(tgt, R=turn@tgt["R"])
            shift = np.r_[delta, 0.] + (tgt["R"]-trial["R"])@g.part_rel_p
            # The opening pad carries the tilted part slightly along the tool x axis.
            shift[:2] -= .0008*tgt["R"][:2,0]
            trial.update(p=tgt["p"]+shift, pre=tgt["pre"]+shift)
            if self._target_safe(trial):
                self.log(f"[hex] XY {delta*1000} mm, yaw {math.degrees(yaw):.2f} deg")
                tgt = trial
        if self.state != "at_entry":
            q = self.line(q, tgt["pre"], tgt.get("pre_R",tgt["R"]), g_hold, v=0.35, tag="align")
            if "pre_R" in tgt:
                q=self.line(q,tgt["level"],tgt["R"],g_hold,v=.20,tag="align")
        if "entry" in tgt:
            if self.state != "at_entry":
                q = self.line(q, tgt["entry"], tgt["R"], g_hold, v=.22, tag="entry")
                self.wait_converged(q, g_hold, tol=WAIT_TOL)
                self.plan.barrier()
                self.state = "at_entry"
                return
            from .bolt_alignment import alignment_offset
            from .geometry import wrist_cam
            from .perception import decode_jpeg
            measured = np.asarray(obs["proprio"]["joint_pos"])
            pos, rot = self.tcp_world(measured)
            part_rot, centre = g.part_for_tcp(rot, pos)
            part = self.scene.parts[goal.part]
            axis = part_rot[:,0]
            tip = centre + axis * bolt_dims(part.part_id)["tip_x"]
            off = alignment_offset(decode_jpeg(obs["images"]["wrist"]), self.perceive._cur_wrist(obs),
                                   tip, axis, self.scene.seats[goal.seat], KIT[part.part_id])
            if not goal.on or self.scene.parts[goal.on].kind == "washer":
                from .placement_check import held_bolt_segment
                frames=self.perceive._frames(obs,"images")
                dets=self.perceive.p.run(frames)
                cams=[self.perceive._cur_wrist(obs),self.perceive.side["left"],self.perceive.side["right"]]
                segment = held_bolt_segment(dets, cams, part, tip)
                measured_tip = segment[0] if segment is not None else None
                align_m30 = part.part_id == "bolt_m30x100" and goal.seat == "bore_m30"
                if (segment is not None and (g.style == "head_flat" or align_m30 or (part.part_id == "bolt_m24x70" and not goal.on
                        and part.name not in self.reoriented_bolts)) and {"left", "right"} <= self.perceive.calibrated_sides):
                    tip_seen, head_seen = segment
                    shaft = head_seen - tip_seen
                    if (shaft[2] > np.cos(np.deg2rad(7)) * np.linalg.norm(shaft)
                            and np.linalg.norm(tip - tip_seen) < .009):
                        # Preserve the insertion orientation. Re-estimate the tip-to-tool
                        # lever arm from the two cameras before the free shank enters.
                        observed_rel = rot.T @ (tip_seen - pos)
                        nominal_rel = g.part_rel_p + g.part_rel_R[:, 0] * bolt_dims(part.part_id)["tip_x"]
                        adjust = tgt["R"] @ nominal_rel - tgt["R"] @ observed_rel
                        gain, maximum = (.75, .006) if part.part_id == "bolt_m24x70" else (.45, .003)
                        if align_m30 or g.style == "head_flat":
                            adjust[2] = 0.
                        adjust *= min(gain, maximum / max(1e-8, np.linalg.norm(adjust)))
                        aligned = dict(tgt, p=tgt["p"] + adjust, entry=tgt["entry"] + adjust)
                        if self._target_safe(aligned):
                            tgt = self._tgt = aligned
                            q = self.line(q, tgt["entry"], tgt["R"], g_hold, v=.12, tag="align")
                            off = None
                            measured_tip = None
                if (segment is not None and part.part_id == "bolt_m16x50" and g.style == "bolt_lying"
                        and goal.seat == "bore_m16"
                        and all(self.scene.seats[g.seat].xy[0] < .765 for g in self.order if g.seat in self.scene.seats)
                        and {"left","right"} <= self.perceive.calibrated_sides):
                    tip_seen, head_seen = segment
                    shaft = head_seen-tip_seen
                    delta = self.scene.seats[goal.seat].xy - tip_seen[:2]
                    distance = np.linalg.norm(delta)
                    if shaft[2] > .995 * np.linalg.norm(shaft) and .0012 < distance < .006:
                        off = delta * min(0.55,.0021/distance)
                        measured_tip = None
                if (segment is not None and part.part_id == "bolt_m16x50" and g.style == "direct_lean"
                        and not goal.on and {"left", "right"} <= self.perceive.calibrated_sides):
                    seen_tip, seen_head = segment
                    shaft = seen_head - seen_tip
                    length = np.linalg.norm(shaft)
                    if length > .035 and shaft[2] > .996 * length and np.linalg.norm(seen_tip-tip) < .007:
                        up = np.array([0., 0., 1.])
                        axis_correction = np.cross(shaft / length, up)
                        sine = np.linalg.norm(axis_correction)
                        if .008 < sine < .085:
                            turn = _rot_axis(axis_correction/sine, min(.028, .7*math.asin(sine)))
                            desired = turn @ tgt["R"]
                            lever = rot.T @ (seen_tip-pos)
                            shift = (tgt["R"]-desired) @ lever
                            aligned = dict(tgt, R=desired, p=tgt["p"]+shift, entry=tgt["entry"]+shift)
                            if self._target_safe(aligned):
                                tgt = self._tgt = aligned
                                q = self.line(q,tgt["entry"],desired,g_hold,v=.08,tag="align")
                if measured_tip is not None:
                    centre = self.scene.seats[goal.seat].xy
                    if goal.on and goal.on in self.scene.placed_centres:
                        shift = self.scene.placed_centres[goal.on] - centre
                        centre = centre + shift * min(.25,.0009/max(np.linalg.norm(shift),1e-8))
                    external=centre-measured_tip[:2]
                    length=np.linalg.norm(external)
                    if .002<length<.014 and (off is None or goal.on and length > .003) and {"left","right"} <= self.perceive.calibrated_sides:
                        off=external*min(.80,.0054/length)
            if off is not None and np.isfinite(off).all() and np.linalg.norm(off) < .006:
                trial = dict(tgt, p=tgt["p"]+np.r_[off,0.],entry=tgt["entry"]+np.r_[off,0.])
                if not self._target_safe(trial):
                    off = None
            if off is not None and np.isfinite(off).all() and np.linalg.norm(off) < .006:
                self.log(f"[align] correction {off*1000} mm")
                tgt["p"] = tgt["p"] + np.r_[off,0.]
                q = self.line(q, tgt["entry"] + np.r_[off,0.], tgt["R"], g_hold, v=.10, tag="align")
            if part.part_id == "bolt_m16x50" and g.style == "direct_lean" and not goal.on:
                # Counter the shank sliding back along the open pads. Move only
                # inside the bore clearance and while the held tip is at its mouth.
                bias = .00045 * tgt["R"][:, 2]
                bias[2] = 0.
                aligned = dict(tgt, p=tgt["p"]+bias, entry=tgt["entry"]+bias)
                if self._target_safe(aligned):
                    tgt = self._tgt = aligned
                    q = self.line(q, tgt["entry"], tgt["R"], g_hold, v=.08, tag="align")
                    self.wait_converged(q,g_hold,tol=WAIT_TOL)
            if (getattr(self, "full_shank_grip", False) and g.style == "bolt_lying" and not goal.on
                    and self._independent_fasteners() and goal.seat == "bore_m16"):
                # Full-width shank contact leaves the bolt behind the opening fingertips.
                # Apply the offset along the tool axis, after the camera has centred the tip.
                correction = tgt["R"][:, 2].copy() * 0.00135
                correction[2] = 0.
                candidate = dict(tgt, p=tgt["p"]+correction, entry=tgt["entry"]+correction)
                if self._target_safe(candidate):
                    tgt = self._tgt = candidate
                    q = self.line(q, tgt["entry"], tgt["R"], g_hold, v=.08, tag="align")
            precision_bore = g.style == "head_flat" or (part.part_id == "bolt_m30x100" and goal.seat == "bore_m30")
            if precision_bore:
                self.plan.steps.append(Step(q.copy(), g_hold, "WAIT_MOUTH"))
                entry_point, entry_rotation = self.tcp_world(q)
                depth = entry_point[2] - tgt["p"][2]
                if depth <= 0:
                    raise NoClearPath("M30 descent starts below the support")
                end = entry_point - np.array([0., 0., depth])
                # Solve each short vertical increment from the preceding wrist
                # pose. Keep the deepest reachable point above pad contact.
                previous = q
                descent = []
                for distance in np.linspace(0., depth, int(math.ceil(depth / .00285)) + 1)[1:]:
                    point = entry_point - np.array([0., 0., distance])
                    joint, reached = self.kin.ik(point-W, entry_rotation, previous, iters=60)
                    if (not reached or np.max(np.abs(joint-previous)) > .048 or
                            not self._box_ok([joint], GUARD_SCALE) or self._pad_clearance(joint,g.gap) < .00065):
                        break
                    descent.append(joint)
                    previous = joint
                if not descent:
                    raise NoClearPath("M30 gripper cannot clear the bore mouth")
                self.plan.extend(descent, g_hold, "insert")
                q = descent[-1]
            elif part.part_id == "bolt_m30x100" and not goal.on:
                q = self.line(q, tgt["p"] + [0.,0.,.014], tgt["R"], g_hold, v=tgt["slow"], tag="insert")
            if not precision_bore:
                q = self.line(q, tgt["p"], tgt["R"], g_hold, v=tgt["slow"], tag="insert")
            if part.part_id == "bolt_m16x50" and not goal.on and g.style == "direct_lean":
                engaged = tgt["p"] - np.array([0.,0.,.0025])
                path, reached = cart_line(self.kin, q, engaged-W, tgt["R"], v_lin=.05)
                if (reached and path and self._box_ok(path,GUARD_SCALE) and
                        self._pad_clearance(path[-1],g.gap) > .004 and self._pad_sweep_ok(q,path,g.gap)):
                    self.plan.extend(path,g_hold,"insert")
                    q = path[-1]
            if goal.on and part.part_id == "bolt_m30x100" and (not precision_bore or g.style != "head_flat"):
                # Maintain the vertical guide while the shank engages. Stop
                # above the support when the measured gripper hull limits depth.
                gap = g.gap
                for depth in (.024, .018, .012):
                    end = tgt["p"] - np.array([0., 0., depth])
                    path, reached = cart_line(self.kin, q, end-W, tgt["R"], v_lin=.055)
                    if (reached and path and self._box_ok(path, GUARD_SCALE)
                            and self._pad_clearance(path[-1], gap) > .004
                            and self._pad_sweep_ok(q, path, gap)):
                        self.wait_converged(q, g_hold, tol=.003)
                        self.plan.extend(path, g_hold, "insert")
                        q = path[-1]
                        break
        elif goal.seat == "tray" and goal.pose != "standing":
            q = self.line(q, tgt["p"], tgt["R"], g_hold, v=.40, tag="place")
        else:
            mid = tgt["p"] + (tgt["pre"] - tgt["p"]) * 0.35
            q = self.line(q, mid, tgt["R"], g_hold, v=0.4, tag="place")
            q = self.line(q, tgt["p"], tgt["R"], g_hold, v=tgt["slow"], tag="place_slow")
        if goal.seat == "tray" and goal.pose != "standing":
            self.hold_q(q, g_hold, 1, "settle")  # a tray drop needs no millimetres: no convergence wait
        else:
            self.wait_converged(q, g_hold)
        if (g.style == "direct_edge" or (g.style == "nut_flat" and self._independent_fasteners())) and goal.seat.startswith("hex_"):
            self._tgt = tgt
            self.plan.barrier()
            self.state = "at_nut_release"
            return
        self._release(goal, tgt, q, g_hold)

    def _align_held_nut_for_release(self, obs):
        from .nut_alignment import pocket_alignment
        goal = self.order[self.goal_i]
        part = self.scene.parts[goal.part]
        seat = self.scene.seats[goal.seat]
        g, tgt = self.grasp, self._tgt
        q, grip = self.end_q(), self.end_g()
        measured = np.asarray(obs["proprio"]["joint_pos"],float)
        tcp, rot = self.tcp_world(measured)
        part_rot, center = g.part_for_tcp(rot,tcp)
        cameras = [self.perceive._cur_wrist(obs),self.perceive.side["left"],self.perceive.side["right"]]
        delta, yaw = pocket_alignment(self.perceive._frames(obs,"images"),cameras,center,part_rot,KIT[part.part_id],seat)
        off = .35 * delta
        # The two smaller edge pinches unload toward the negative tool x direction.
        # Correct the measured release drift in the hand frame before opening.
        if g.style == "direct_edge" and part.part_id in ("nut_m24", "nut_m30"):
            direction = tgt["R"][:2,0]
            off += (.0003 if part.part_id == "nut_m30" else .0016) * direction / max(.001, np.linalg.norm(direction))
        if .00025 < np.linalg.norm(off) < .004:
            turn = _rz(.15*yaw)
            desired = turn@tgt["R"]
            point = tgt["p"]+np.r_[off,0.] + (tgt["R"]-desired)@g.part_rel_p
            candidate = dict(tgt, p=point, R=desired)
            if self._target_safe(candidate):
                self.log(f"[hex release] correction {off*1000} mm")
                q = self.line(q,point,desired,grip,v=.06,tag="align")
                self.wait_converged(q,grip,tol=WAIT_TOL)
                tgt = candidate
        self._release(goal,tgt,q,grip)

    def _release(self, goal, tgt, q, g_hold):
        g = self.grasp
        guided_bolt = "entry" in tgt and self.scene.parts[goal.part].part_id == "bolt_m16x50"
        if "entry" in tgt and self.scene.parts[goal.part].part_id == "bolt_m30x100" and goal.seat == "bore_m30":
            self.plan.steps.append(Step(q.copy(), g_hold, "WAIT_RELEASE"))
        rel_gap = g.gap + 0.022
        part = self.scene.parts.get(goal.part)
        seat_kind = self.scene.seats[goal.seat].kind if goal.seat and goal.seat in self.scene.seats else ""
        if g.style == "ring":
            # washer over a bore: open only 8 mm and lift straight off, so the pads do not drag it off-centre
            rel_gap = g.gap + 0.008
        if part is not None and part.kind == "bolt" and not (goal.seat == "tray" and not goal.pose and g.style == "bolt_lying"):  # clear the hex head's corners as it drops past the pads
            rel_gap = max(rel_gap, 2 * bolt_dims(part.part_id)["af"] / math.sqrt(3.0) + 0.014)
        if "entry" in tgt and (goal.on or part.part_id == "bolt_m30x100"):
            rel_gap = max(g.gap + .010, bolt_dims(part.part_id)["af"] + .008)
        if guided_bolt and not goal.on:
            rel_gap = max(g.gap + .010, bolt_dims(part.part_id)["af"] + .008)
        g_rel = cmd_for_gap(rel_gap)
        if goal.seat == "tray" and not goal.pose:
            g_hold = max(g_hold, min(cmd_for_gap(g.gap) - .03, g_rel))
        aperture_step = .085 if goal.seat == "tray" and not self._precise_transit() else .055
        n_open = max(3, int(math.ceil(abs(g_rel - g_hold) / aperture_step)) + 1)
        precise = "entry" in tgt or (goal.seat and goal.seat != "tray") or (goal.on and not goal.seat)
        if g.style == "head_flat" and part.part_id != "bolt_m30x100":
            self.plan.steps.append(Step(q.copy(), g_hold, "WAIT_RELEASE"))
            self.grip_ramp(q, g_hold, g_rel, max(4, n_open), "release")
            self.hold_q(q, g_rel, 4, "release")
        elif guided_bolt:
            self.plan.steps.append(Step(q.copy(), g_hold, "WAIT_M16"))
            if g.style == "direct_lean" or (abs(tgt["R"][2, 1]) < .025 and abs(tgt["R"][2, 2]) < .035):
                hanging = cmd_for_gap(g.gap + .002)
                self.grip_ramp(q, g_hold, hanging, 3, "hang")
                self.hold_q(q, hanging, 7 if g.style == "direct_lean" else 3, "hang")
                g_hold = hanging
            if g.style == "direct_lean":
                self.grip_ramp(q, g_hold, g_rel, max(7, n_open), "release")
            else:
                self.grip_ramp(q, g_hold, g_rel, max(4, n_open), "release")
        elif "entry" in tgt and (goal.on or part.part_id in ("bolt_m24x70", "bolt_m30x100")):
            if (part.part_id == "bolt_m24x70" and self._two_free_bores()
                    and part.name not in self.reoriented_bolts and not getattr(self.perceive, "real_robot_mode", False)):
                hanging = cmd_for_gap(g.gap + .002)
                self.grip_ramp(q,g_hold,hanging,3,"hang")
                self.hold_q(q,hanging,3,"hang")
                g_hold = hanging

            self.grip_ramp(q, g_hold, g_rel, max(4, n_open), "release")
            self.hold_q(q, g_rel, 4, "release")
        elif precise:
            if g.style=="washer" and part.kind=="washer" and KIT[part.part_id]["thickness"]<=.0031:
                self.wait_converged(q,g_hold,tol=WAIT_TOL)
                self.hold_q(q,g_hold,3,"settle_small_washer")
                self.grip_ramp(q,g_hold,g_rel,max(4,n_open),"release")
            else:
                q = self.parallel_release(q, g.gap, rel_gap, g_hold, n_open)
            self.hold_q(q, g_rel, 2 if "entry" in tgt else 1, "release")
        else:
            # Open during the last few millimetres of an unconstrained tray drop
            # once the object is centered and every previous seating is clear.
            overlap = 0
            if len(self.order) == 1 and goal.seat == "tray" and not goal.pose and g.style in ("washer", "bolt_lying"):
                seat = self.scene.seats[goal.seat]
                for st in reversed(self.plan.steps):
                    if st.tag not in ("settle", "place") or overlap >= min(4, n_open - 1):
                        break
                    tcp, frame = self.tcp_world(st.q)
                    _, center = g.part_for_tcp(frame, tcp)
                    if np.linalg.norm(tcp - tgt["p"]) > .008 or np.linalg.norm(center[:2] - seat.xy) > .024:
                        break
                    overlap += 1
                for j, st in enumerate(self.plan.steps[-overlap:] if overlap else (), 1):
                    st.grip = g_hold + (g_rel-g_hold) * j/n_open
            start = g_hold + (g_rel-g_hold) * overlap/n_open
            self.grip_ramp(q, start, g_rel, n_open-overlap, "release")
            self.hold_q(q, g_rel, 1, "release")
        p, R = self.tcp_world(q)
        back = tgt["retreat"] if tgt["retreat"] is not None else -R[:, 2]
        up = np.array([0.0, 0.0, 1.0])
        diag = back + up
        diag = diag / max(np.linalg.norm(diag), 1e-9)
        offsets = [back*.07, back*.05, back*.035+up*.04, diag*.06]
        if self._m24_fixture_pair() and self.goal_i + 1 < len(self.order):
            gap = gap_for_cmd(g_rel)
            hull = _HULL_POINTS[int(np.argmin(np.abs(_HULL_GAPS - gap)))]
            lowest = np.min((hull @ R.T)[:, 2]) + p[2]
            rise = max(.045, self.scene.seats[goal.seat].top_z + .046 - lowest)
            path, reached = cart_line(self.kin, q, p + up * rise - W, R, v_lin=.30)
            if (reached and path and self._box_ok(path, GUARD_SCALE)
                    and (part.kind != "bolt" or g.style == "head_flat")
                    and self._pad_sweep_ok(q, path, gap)):
                self.plan.extend(path, g_rel, "retreat")
                self.held_part = ""
                self.plan.barrier()
                self.state = "placed"
                return
            if part.kind == "bolt" and g.style != "head_flat":
                q = self._safe_offset_line(q, [back*.055, back*.070], g_rel, v=.25, tag="retreat")
                pt, rot = self.tcp_world(q)
                path, reached = cart_line(self.kin,q,pt + up*rise - W,rot,v_lin=.32)
                if reached and path and self._box_ok(path,GUARD_SCALE) and self._pad_sweep_ok(q,path,gap):
                    self.plan.extend(path,g_rel,"retreat")
                    self.held_part = ""
                    self.plan.barrier()
                    self.state = "placed"
                    return
        if self._fast_motion() and self.goal_i+1 < len(self.order) and self._independent_fasteners():
            following = self.scene.parts[self.order[self.goal_i+1].part]
            seat_xy = self.scene.seats[goal.seat].xy
            if following.conf >= 1. and np.linalg.norm(following.pos[:2]-seat_xy) > .14:
                # Clear the seated head or pocket lip before sweeping toward the next known source.
                offsets = [up*.055, back*.025 + up*.045] + offsets
        if g.style == "ring" and goal.seat == "bore_m30":
            offsets = [up * .065, up * .045] + offsets
        q = self._safe_offset_line(q, offsets, g_rel, v=.4, tag="retreat")
        self.held_part = ""
        self.plan.barrier()
        self.state = "placed"

    def parallel_release(self, q, gap0: float, gap1: float, g_hold: float, n: int) -> np.ndarray:
        """Open from gap0 to gap1 while advancing the TCP along the approach by the pads' retraction, so the
        pads leave the part sideways instead of dragging it toward the palm."""
        p0, R = self.tcp_world(q)
        a = R[:, 2]
        z0 = zfar_for_gap(gap0)
        g1 = cmd_for_gap(gap1)
        for k in range(1, n + 1):
            gk = g_hold + (g1 - g_hold) * k / n
            gap_k = gap0 + (gap1 - gap0) * max(0.0, (k - 1.5)) / n  # the fingers lag the command ~1.5 steps
            shift = max(0.0, z0 - zfar_for_gap(gap_k))
            q, _ok = self.kin.ik(p0 + a * shift - W, R, q, iters=40)
            self.plan.steps.append(Step(q.copy(), gk, "release"))
        return q

    # ------------------------------------------------------------------ re-orientation stages
    def _push_clear(self, q_hover, poses, R):
        prev=q_hover
        for position in poses:
            qs,ok=cart_line(self.kin,prev,np.asarray(position)-W,R,v_lin=.30)
            if not ok or not qs or not self._pad_sweep_ok(prev,qs,0.):
                return False
            prev=qs[-1]
        return True

    def _knock_over(self, part: PartEst) -> bool:
        """Tip an on-edge nut onto a face: push its top along its axis, away from the fixture."""
        k = KIT[part.part_id]
        af, th = k["across_flats"], k["thickness"]
        ax = part.axis / np.linalg.norm(part.axis)
        a = np.array([ax[0], ax[1], 0.0])
        a /= np.linalg.norm(a)
        fxy = np.array([self.scene.fixture.x, self.scene.fixture.y])
        # Prefer a clear landing spot. At the workspace boundary the far side of the part is unreachable.
        def push_clearance(direction):
            landing = part.pos[:2] + direction[:2] * (.5 * th + .045)
            limits = min(.934 - landing[0], landing[0] - .29, landing[1] + .48, .36 - landing[1])
            return min(limits, self.scene.fixture_distance(landing), .10) + .01*np.linalg.norm(landing-fxy)
        if push_clearance(-a) > push_clearance(a):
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
        # After a completed independent placement, approach the next source without crossing
        # the occupied seat. Keep the established opening stroke for the first placement.
        between = self.goal_i > 0 and self._fast_motion()
        clear = .055 if between and self.scene.fixture_distance(start)>.105 else .08
        hover = np.array([start[0], start[1], z_tcp + clear])
        q_h, _ok = self.ik(hover, R, [q0, _with_w3(TD_SEED, q0), TD_SEED])
        if between:
            # The two opposed jaw orientations push the same face along the same stroke.
            # Choose the nearer collision-checked IK branch from the current measured approach.
            options = []
            for candidate in (R,_rz(math.pi)@R):
                trial_q,ok = self.ik(hover,candidate,[q0,_with_w3(TD_SEED,q0),TD_SEED])
                if (ok and self._path_ok(q0,trial_q,gaps=(gap_for_cmd(self.end_g()),gap_for_cmd(0.)))
                        and self._push_clear(trial_q,[np.r_[start,z_tcp],np.r_[end,z_tcp+.010],np.r_[end,z_tcp+.09]],candidate)):
                    options.append((float(np.max(np.abs(trial_q-q0))),trial_q,candidate))
            if options:
                _,q_h,R=min(options,key=lambda item:item[0])
                _ok=True
        if not _ok or not self._push_clear(q_h, [np.r_[start,z_tcp],np.r_[end,z_tcp+.010],np.r_[end,z_tcp+.09]], R):
            return False
        self.transfer(q_h, 0.0, tag="knock_approach")
        q = self.line(q_h, [start[0], start[1], z_tcp], R, 0.0, v=0.4, tag="knock_down")
        self.wait_converged(q, 0.0)
        push_speed = .13 if self._fast_motion() else .08
        q = self.line(q, [end[0], end[1], z_tcp + .010], R, 0.0, v=push_speed, tag="knock_push")
        q = self.line(q, [end[0], end[1], z_tcp + 0.09], R, 0.0, v=0.4, tag="knock_up")
        self.hold_q(q, 0.0, 4 if between else 6, "knock_wait")
        self.plan.barrier()
        # it falls onto a face roughly half its width along the push
        part.pose = "lying"
        part.conf = 0.3
        part.pos = np.array([part.pos[0] + a[0] * 0.5 * af, part.pos[1] + a[1] * 0.5 * af, 0.5 * th])
        part.axis = np.array([0.0, 0.0, 1.0])
        return True

    def _topple(self, part: PartEst) -> bool:
        """Tip a bolt standing on its head over by pushing its shank top sideways (closed pads), toward free
        table: it pivots on a head edge and lies down along the push. Returns False if no push is planned."""
        d = bolt_dims(part.part_id)
        pts = part.bolt_points()
        head_xy = np.asarray(pts["head"][:2], float)
        top_z = float(pts["tip"][2])
        fx = self.scene.fixture
        away = head_xy - np.array([fx.x, fx.y])
        away /= max(np.linalg.norm(away), 1e-6)
        best = None
        for k in range(16):
            ang = k * math.pi / 8
            u = np.array([math.cos(ang), math.sin(ang)])
            seg = [head_xy + u * t for t in np.linspace(0.0, d["full"] + 0.01, 6)]
            clear = min(self.scene.fixture_distance(p_) for p_ in seg)
            obst = min([np.linalg.norm(o - p_) - r for o, r in self.scene.obstacles for p_ in seg] + [1.0])
            reach = float(np.hypot(*seg[-1]))
            score = min(clear - 0.04, obst - 0.03) + 0.02 * float(u @ away) - (1.0 if reach > 0.97 else 0.0)
            start_margin = _region_margin(seg[0])
            score -= 1.0 if _region_margin(seg[-1]) < min(0.0, start_margin + .025) else 0.0
            if best is None or score > best[0]:
                best = (score, u)
        score, u = best
        if score < 0.0:
            return False
        u3 = np.array([u[0], u[1], 0.0])
        R = rot_from_axes(y=u3, z=[0, 0, -1.0])  # pads' broad faces push along u
        R = self._closest_R_about_z(R, math.pi)
        h = max(top_z - .015, .65*top_z)
        z_tcp = h + zfar_for_gap(0.0) - 0.004
        start = head_xy - u * (0.5 * d["d"] + 0.022)
        end = start + u * .082
        q0 = self.end_q()
        hover = np.array([start[0], start[1], z_tcp + 0.06])
        q_h, ok = self.ik(hover, R, [q0, _with_w3(TD_SEED, q0), TD_SEED])
        if not ok or not self._push_clear(q_h,[np.r_[start,z_tcp],np.r_[end,z_tcp],np.r_[end,z_tcp+.08]], R):
            return False
        self.transfer(q_h, 0.0, tag="topple_approach")
        q = self.line(q_h, [start[0], start[1], z_tcp], R, 0.0, v=0.4, tag="topple_down")
        self.wait_converged(q, 0.0, tol=WAIT_TOL_GRASP)
        q = self.line(q, [end[0], end[1], z_tcp], R, 0.0, v=0.14, tag="topple_push")
        q = self.line(q, [end[0], end[1], z_tcp + 0.08], R, 0.0, v=0.4, tag="topple_up")
        self.hold_q(q, 0.0, 4, "topple_wait")
        self.plan.barrier()
        # expected: head where it stood, shank along the push
        part.pose = "lying"
        part.conf = 0.3  # landing spot predicted, not measured
        part.axis = -u3
        part.pos = np.array([head_xy[0] + u[0] * d["head_x"], head_xy[1] + u[1] * d["head_x"],
                             0.5 * (0.5 * d["af"] + 0.5 * d["d"])])
        return True

    def _lay_down(self, part: PartEst) -> None:
        """Pick a standing / leaning bolt from above (standard pick: wrist refine, grasp check), then lay it down."""
        self.mode = "laydown"
        self.grasp = self._choose_grasp(part, GoalEst(part.name, "tray"))  # from above, on the shank
        if not self._approach(self.grasp):
            self.mode = ""
            self._defer_and_view(part.name)
            return
        self.state = "at_hover"

    def _lay_down_held(self, part: PartEst) -> None:
        """The bolt is held from above: turn it horizontal and drop it flat in free table space."""
        g = self.grasp
        q = self.end_q()
        g_close = self.end_g()
        d = bolt_dims(part.part_id)
        q = self.lift_to(0.04 + d["full"] + 0.12, grip=g_close)
        if part.pose == "leaning":
            # With the tool pointing down, the inclined shank already has a gravitational moment.
            # Lower it over clear table at the measured inclination; opening there lets it fall onto its side.
            current, R = self.tcp_world(q)
            outward = part.pos[:2]-np.array([self.scene.fixture.x,self.scene.fixture.y])
            outward /= max(np.linalg.norm(outward),1e-9)
            crowded = len(self.scene.parts) > 4
            radii = (.15, .19, .13) if crowded else (.13,)
            approaches = [(radius, angle) for radius in radii for angle in (0., .7, -.7, 1.4, -1.4, math.pi)]
            for radius, angle in approaches:
                direction = _rz(angle)[:2,:2] @ outward
                xy = np.clip(part.pos[:2]+radius*direction,[.43,-.43],[.84,.28])
                other = [(o.pos[:2],footprint(o.part_id)) for o in self.scene.parts.values() if o.name != part.name and o.name not in self.released]
                other += [(centre,radius) for centre,_,radius in self.released.values()]
                swept = [xy + frac * part.axis[:2] * d["full"] for frac in (-.5,0.,.5)]
                if (min(self.scene.fixture_distance(pt) for pt in swept)<.035 or
                    any(np.linalg.norm(pt-c)<r+(.048 if crowded else .020) for c,r in other for pt in swept)):
                    continue
                drop = np.r_[xy, self._low_extent(R)+.009]
                hover=drop+np.array([0.,0.,.050])
                qh, ok=self.ik(hover,R,[q,TD_SEED])
                qd, reached=self.ik(drop,R,[qh]) if ok else (q, False)
                if not reached or not self._path_ok(q,qh):
                    continue
                self.move(q,qh,g_close,tag="transport")
                q=self.line(qh,drop,R,g_close,v=.16,tag="laydown_lower")
                self.wait_converged(q,g_close,tol=TRANSIT_TOL)
                opened=cmd_for_gap(g.gap+.035)
                self.grip_ramp(q,g_close,opened,5,"laydown_open")
                self.hold_q(q,opened,4,"laydown_open")
                q = self.line(q,hover+np.array([0.,0.,.025]),R,opened,v=.20,tag="retreat")
                if part.part_id == "bolt_m16x50":
                    rolling = abs(part.axis[2]) >= .80
                    ticks = 14 if rolling and self._independent_fasteners() else (45 if rolling else 22)
                    self.hold_q(q, opened, ticks, "laydown_settle")
                elif crowded:
                    self.hold_q(q, opened, 15, "laydown_settle")
                self.plan.barrier()
                self.held_part=""
                part.pos=np.r_[xy, .5*d["d"]]
                part.pose="lying"
                part.conf=.25
                return
        # where to lay it: free table, >= LAY_CLEAR from the fixture and other parts, near the bolt
        fx = self.scene.fixture
        away = np.array(part.pos[:2]) - np.array([fx.x, fx.y])
        away /= max(np.linalg.norm(away), 1e-6)
        cands = []
        for r in ((0., .04, .08, .12, .16, .20) if len(self.scene.parts) > 4 else (0., .04, .08, .12)):
            for da in (0.0, 0.5, -0.5, 1.0, -1.0):
                ca, sa = math.cos(da), math.sin(da)
                dirv = np.array([ca * away[0] - sa * away[1], sa * away[0] + ca * away[1]])
                centre = np.array(part.pos[:2]) + dirv * r
                for k_ in range(12):
                    yaw = k_ * math.pi / 6
                    hd = np.array([math.cos(yaw), math.sin(yaw), 0.0])
                    seg = [centre + hd[:2] * t for t in np.linspace(d["tip_x"], d["head_x"], 5)]
                    clear = min(self.scene.fixture_distance(pt_) for pt_ in seg)
                    obst = min([np.linalg.norm(o_xy - pt_) - rad for o_xy, rad in self.scene.obstacles
                                for pt_ in seg] + [1.0])
                    reach = float(np.hypot(*centre))
                    score = (min(clear - LAY_CLEAR, obst - 0.045) - 0.3 * r
                             - (0.5 if reach > 0.95 or reach < LAY_MIN_REACH else 0.0)
                             - (0.5 if min(_region_margin(pt_) for pt_ in seg) < 0.0 else 0.0))
                    cands.append((score, centre, hd))
        cands.sort(key=lambda c: -c[0])
        pick = None
        for score, centre, hd in cands[:16]:
            R_part = _bolt_R(hd)
            p_part = np.array([centre[0], centre[1], 0.5 * d["af"] + 0.045])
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
            # the regrasp from above at the new spot must be inside the box too
            Rg = topdown(yaw_of(hd[:2]))
            zg = 0.003 + zfar_for_gap(d["d"])
            okp = True
            for c_ in (centre, centre + hd[:2] * d["head_x"], centre + hd[:2] * d["tip_x"]):
                q_hv, okh = self.ik(np.array([c_[0], c_[1], zg + HOVER]), Rg, [q_l, TD_SEED])
                _q_g, okg = self.ik(np.array([c_[0], c_[1], zg]), Rg, [q_hv]) if okh else (None, False)
                if not (okh and okg):
                    okp = False
                    break
            if okp:
                pick = (centre, hd, Rt, pt, q_d)
                break
        if pick is None:
            self.log("[safety] no lay-down spot keeps the arm inside the box with margins; best by clearance")
            self.hold_q(q,g_close,3,"clearance_hold")
            self.plan.barrier()
            return
        centre, hd, Rt, pt, q_d = pick
        self.transfer(q_d, g_close, tag="laydown_turn")
        q = self.line(q_d, pt, Rt, g_close, v=0.3, tag="laydown_lower")
        self.grip_ramp(q, g_close, cmd_for_gap(d["d"] + 0.03), 4, "laydown_release")
        p, R = self.tcp_world(q)
        up = np.array([0.0, 0.0, 1.0])
        q = self._safe_offset_line(q, [-R[:, 2] * 0.06 + up * 0.06, -R[:, 2] * 0.03 + up * 0.07, up * 0.08],
                                   cmd_for_gap(d["d"] + 0.03), v=0.4, tag="laydown_retreat")
        self.hold_q(q, self.end_g(), 4, "laydown_wait")
        self.plan.barrier()
        # where it should now lie (perception refines it at the next hover)
        part.pose = "lying"
        part.conf = 0.3
        part.axis = hd / np.linalg.norm(hd)
        part.pos = np.array([centre[0], centre[1], 0.5 * (0.5 * d["af"] + 0.5 * d["d"])])
        self.held_part = ""

    def _fix_tcp_roll(self, g: Grasp, R_part, p_part, check_ik: bool = False):
        """The held bolt may be spun about its own axis freely: pick the spin whose TCP pose keeps the
        bracket up and the approach pointing down (and, with check_ik, is reachable)."""
        cands = []
        for k in range(24):
            spin = _rot_axis(R_part[:, 0], k * math.pi / 12)
            Rp = spin @ R_part
            Rt, pt = g.tcp_for_part(Rp, p_part)
            score = -Rt[2, 0] - 1.5 * Rt[2, 2]  # bracket up, approach down
            cands.append((score, Rt, pt))
        cands.sort(key=lambda c: -c[0])
        if not check_ik:
            return cands[0][1], cands[0][2]
        q0 = self.end_q()
        for _score, Rt, pt in cands[:10]:
            q, ok = self.ik(pt + np.array([0, 0, 0.10]), Rt, [q0, _with_w3(TD_SEED, q0), TD_SEED, HZ_SEED])
            if ok and self._config_ok(q):
                return Rt, pt
        return None, None


# Table region where a part can be picked top-down with every joint origin inside the safety box (base frame xy;
# tool0 sits over the part, wrists up to ~0.13 m to the side): lay-down and topple spots stay in it.
SAFE_REGION_X = (0.25, 0.85)
SAFE_REGION_Y = (-0.42, 0.32)


def _region_margin(xy) -> float:
    x, y = float(xy[0]), float(xy[1])
    return min(x - SAFE_REGION_X[0], SAFE_REGION_X[1] - x, y - SAFE_REGION_Y[0], SAFE_REGION_Y[1] - y)


def _angle_between(R0: np.ndarray, R1: np.ndarray) -> float:
    return math.acos(max(-1.0, min(1.0, (np.trace(R0.T @ R1) - 1) / 2)))


def _with_w3(seed: np.ndarray, q_ref: np.ndarray) -> np.ndarray:
    s = np.array(seed, float)
    s[5] = q_ref[5]
    return s


def _rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _rot_axis(axis, ang) -> np.ndarray:
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def _flat_like(R: np.ndarray) -> np.ndarray:
    """The minimal rotation of R that makes its z axis vertical (up or down, whichever is nearer)."""
    z = R[:, 2]
    target = np.array([0.0, 0.0, 1.0 if z[2] >= 0 else -1.0])
    v = np.cross(z, target)
    sv = float(np.linalg.norm(v))
    c = float(np.clip(z @ target, -1.0, 1.0))
    if sv < 1e-9:
        return R.copy()
    return _rot_axis(v / sv, math.atan2(sv, c)) @ R


def _flat_like_old(R: np.ndarray) -> np.ndarray:
    """Keep the yaw of R's x axis but make its z axis vertical (a part lying flat)."""
    x = R[:, 0].copy()
    x[2] = 0.0
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0, 0])
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross([0, 0, 1.0], x), [0, 0, 1.0]])


def _bolt_R_up_like(R_part: np.ndarray) -> np.ndarray:
    """A head-up bolt orientation (x = +z) with the spin of R_part's y axis (projected)."""
    y = R_part[:, 1].copy()
    y[2] = 0.0
    if np.linalg.norm(y) < 1e-6:
        y = np.array([0, 1.0, 0])
    y /= np.linalg.norm(y)
    x = np.array([0, 0, 1.0])
    return np.column_stack([x, y, np.cross(x, y)])
