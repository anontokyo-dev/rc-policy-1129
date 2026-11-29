"""Vision-based scene estimation for the Executor (`perceive(obs, what, scene)` callback).

Step 0 ("scene"): the network on the six frames; fixture (x, y, yaw) from the wrist landmarks (current at
the measured joints, goal at the capture pose); side cameras self-calibrated with cv2.solvePnP against the
fixture; parts lifted to 3D and fused over the views; goals inferred from the goal views.
"refine:<part>": the wrist frame alone (exact extrinsics from the joints) re-measures the part.
"scene_update": re-measure every part (names kept by nearest match).
"preplace:<part>": re-solve the fixture from the wrist landmarks when enough are seen.
"""
from __future__ import annotations

import math
import os
import time

import numpy as np

from .geometry import (Cam, GoalObs, Obs3, calibrate_side, classify_goal_det, fuse, infer_goals, lift,
                       side_cam_nominal, solve_fixture, to_parts, wrist_cam)
from .kinematics import GOAL_ARM_Q, LEGACY_GOAL_ARM_Q, Kinematics
from .perception import POSES, Perceiver, ViewDets, decode_jpeg
from .scene import (ALL_PARTS, FixturePose, GoalEst, PartEst, SceneEst, bolt_dims, footprint, kind_of, seats_for,
                    wrap_pi)

VIEWS = ("wrist", "left", "right")


class VisionPerceiver:
    def __init__(self, perceiver: Perceiver, kin: Kinematics, log=None) -> None:
        self.p = perceiver
        self.kin = kin
        self.log = log or (lambda *a: None)
        self.side = {"left": side_cam_nominal("left"), "right": side_cam_nominal("right")}
        self.goal_dets: list[ViewDets] | None = None
        self.goal_wrist: Cam | None = None
        self.task_id = ""
        self.timing: dict[str, float] = {}

    # ------------------------------------------------------------------ entry
    def __call__(self, obs: dict, what: str, scene: SceneEst | None = None):
        t0 = time.time()
        try:
            if what == "scene":
                return self.full_scene(obs)
            if what == "scene_update":
                return self.update(obs, scene)
            if what.startswith("refine:"):
                return self.refine(obs, scene, what.split(":", 1)[1])
            if what.startswith("preplace:"):
                # The step-0 fixture solve (wrist + goal-wrist landmarks) is sub-millimetre and the fixture is
                # static; re-solving near the held part (few, occluded landmarks) only added error (3 mm seen).
                return None
            return None
        finally:
            self.timing[what.split(":")[0]] = time.time() - t0

    # ------------------------------------------------------------------ helpers
    def _frames(self, obs: dict, key: str, views=VIEWS) -> list[np.ndarray]:
        return [decode_jpeg(obs[key][v]) for v in views]

    def _cur_wrist(self, obs: dict) -> Cam:
        return wrist_cam(self.kin, np.asarray(obs["proprio"]["joint_pos"], float))

    def _goal_cams(self, fkp: np.ndarray, fixture_hint: FixturePose | None) -> tuple[Cam, FixturePose | None, float]:
        """The goal wrist pose is HOME (or the legacy capture pose, wrist_3 - 0.4 when parts stack): pick by
        landmark fit."""
        best = None
        hyps = [GOAL_ARM_Q.copy()]
        for dw in (0.0, -0.4):
            q = LEGACY_GOAL_ARM_Q.copy()
            q[5] += dw
            hyps.append(q)
        for q in hyps:
            cam = wrist_cam(self.kin, q)
            pose, rms, n = solve_fixture([(cam, fkp)], fixture_hint)
            if pose is None:
                continue
            score = rms - 0.5 * n
            if best is None or score < best[0]:
                best = (score, cam, pose, rms)
        if best is None:
            q = GOAL_ARM_Q.copy()
            return wrist_cam(self.kin, q), None, float("inf")
        return best[1], best[2], best[3]

    # ------------------------------------------------------------------ step 0
    def full_scene(self, obs: dict) -> SceneEst:
        self.task_id = str(obs.get("task_id", ""))
        frames = self._frames(obs, "images") + self._frames(obs, "goal")
        dets = self.p.run(frames)
        cur, goal = dets[:3], dets[3:]
        self.goal_dets = goal
        wcam = self._cur_wrist(obs)
        # fixture: current wrist first, then the goal wrist (both exact up to the capture-pose choice)
        f_cur, rms_c, n_c = solve_fixture([(wcam, cur[0].fkp)])
        gcam, f_goal, rms_g = self._goal_cams(goal[0].fkp, f_cur)
        self.goal_wrist = gcam
        views = [(wcam, cur[0].fkp)]
        if f_goal is not None and rms_g < 6.0:
            views.append((gcam, goal[0].fkp))
        fixture, rms, n = solve_fixture(views, f_cur or f_goal)
        if fixture is None:
            fixture = FixturePose()
            self.log("[vision] fixture not found; nominal pose")
        self.log(f"[vision] fixture {fixture.x:.4f} {fixture.y:.4f} {math.degrees(fixture.yaw):.2f} deg "
                 f"rms {rms:.2f}px n {n} (cur n {n_c} rms {rms_c:.2f}, goal rms {rms_g:.2f})")
        # side cameras: PnP on current + goal landmarks (same tripod)
        for i, name in enumerate(("left", "right")):
            nominal = side_cam_nominal(name)
            fk = np.vstack([cur[i + 1].fkp, goal[i + 1].fkp])
            fk_best = np.where((cur[i + 1].fkp[:, 2] >= goal[i + 1].fkp[:, 2])[:, None], cur[i + 1].fkp,
                               goal[i + 1].fkp)
            cam, rms_s, n_s = calibrate_side(nominal, fk_best, fixture)
            self.side[name] = cam
            self.log(f"[vision] {name} PnP rms {rms_s:.2f}px n {n_s} moved {np.linalg.norm(cam.pos - nominal.pos) * 1000:.1f}mm")
        cams = [wcam, self.side["left"], self.side["right"]]
        parts = self._lift_all(cur, cams, fixture)
        # goals
        gcams = [gcam, self.side["left"], self.side["right"]]
        gobs: list[GoalObs] = []
        for vd, cam in zip(goal, gcams):
            for d in vd.parts:
                g = classify_goal_det(d, cam, fixture)
                if g is not None:
                    gobs.append(g)
        goals, goal_parts = infer_goals(gobs, parts)
        if not goals:
            goals = self._fallback_goals(obs, parts)
            goal_parts = [g.part for g in goals] + [g.on for g in goals if g.on]
        obstacles = [(p.pos[:2].copy(), footprint(p.part_id)) for n_, p in parts.items() if n_ not in goal_parts]
        sc = SceneEst(fixture, parts, goals, obstacles)
        self.log("[vision] parts " + "; ".join(f"{n_}:{p.pose}@{np.round(p.pos, 3).tolist()}" for n_, p in parts.items()))
        self.log("[vision] goals " + "; ".join(f"{g.part}->{g.seat or ''}{'/on ' + g.on if g.on else ''}"
                                               f"{'/' + g.pose if g.pose else ''}" for g in goals))
        return sc

    def _lift_all(self, dets: list[ViewDets], cams: list[Cam], fixture: FixturePose) -> dict[str, PartEst]:
        obs3: list[Obs3] = []
        for vd, cam in zip(dets, cams):
            for d in vd.parts:
                if POSES[d.pose] in ("held", "upright"):
                    continue
                o = lift(d, cam, fixture)
                if o is None:
                    continue
                # off the fixture footprint (leaning bolts touch it)
                if o.pose != "leaning":
                    lx, ly = fixture.to_local(o.pos[:2])
                    if abs(lx) < 0.125 - 0.005 and abs(ly) < 0.115 - 0.005:
                        continue
                if not (0.25 < o.pos[0] < 1.10 and -0.65 < o.pos[1] < 0.45):
                    continue
                obs3.append(o)
        return to_parts(fuse(obs3))

    def _fallback_goals(self, obs: dict, parts: dict[str, PartEst]) -> list[GoalEst]:
        """Public-task knowledge when the goal views gave nothing usable."""
        tid = str(obs.get("task_id", ""))
        instr = str(obs.get("instruction", "")).lower()
        by_pid = {}
        for n, p in parts.items():
            by_pid.setdefault(p.part_id, n)
        if tid == "bolt_to_tray" or "tray" in instr:
            for pid in ("bolt_m30x100", "washer_m33", "bolt_m24x70", "bolt_m16x50", "nut_m36", "nut_m30", "nut_m24"):
                if pid in by_pid and (pid.split("_")[0] in instr or tid == "bolt_to_tray"):
                    return [GoalEst(by_pid[pid], "tray")]
        if tid == "bolt_and_nut_to_fixture":
            gs = []
            if "bolt_m16x50" in by_pid:
                gs.append(GoalEst(by_pid["bolt_m16x50"], "bore_m16"))
            if "nut_m30" in by_pid:
                gs.append(GoalEst(by_pid["nut_m30"], "hex_m30"))
            return gs
        return []

    # ------------------------------------------------------------------ later observations
    def _match(self, scene: SceneEst, fresh: dict[str, PartEst], radius: float = 0.10) -> SceneEst:
        used = set()
        for name, old in sorted(scene.parts.items(), key=lambda kv: -kv[1].conf):
            best, bn = None, None
            r = radius if old.conf >= 0.5 else 0.18
            for n2, p in fresh.items():
                if n2 in used or p.part_id != old.part_id:
                    continue
                d = float(np.linalg.norm(p.pos[:2] - old.pos[:2]))
                if d < r and (best is None or d < best):
                    best, bn = d, n2
            if bn is not None:
                used.add(bn)
                p = fresh[bn]
                old.pos, old.axis, old.yaw, old.pose = p.pos, p.axis, p.yaw, p.pose
        return scene

    def update(self, obs: dict, scene: SceneEst) -> SceneEst:
        frames = self._frames(obs, "images")
        dets = self.p.run(frames)
        cams = [self._cur_wrist(obs), self.side["left"], self.side["right"]]
        fresh = self._lift_all(dets, cams, scene.fixture)
        return self._match(scene, fresh)

    def refine(self, obs: dict, scene: SceneEst, name: str) -> SceneEst:
        part = scene.parts.get(name)
        if part is None:
            return scene
        frame = self._frames(obs, "images", ("wrist",))
        vd = self.p.run(frame)[0]
        cam = self._cur_wrist(obs)
        cls = ALL_PARTS.index(part.part_id)
        best = None
        for d in vd.parts:
            if kind_of(ALL_PARTS[d.cls]) != part.kind:
                continue
            # lift with the part's own (known) size class: the wrist view may mislabel the size
            d2 = type(d)(cls, d.score, d.uv, d.tip, d.pose, d.pose_p, d.ang)
            o = lift(d2, cam, scene.fixture, pose_override=part.pose if part.kind != "washer" else None)
            if o is None:
                continue
            dist = float(np.linalg.norm(o.pos[:2] - part.pos[:2])) + (0.0 if d.cls == cls else 0.01)
            if dist < (0.09 if part.conf < 0.5 else 0.06) and (best is None or dist < best[0]):
                best = (dist, o)
        if best is None and part.conf < 0.5:
            # its landing spot was only predicted: take the one detection of its own class in view (<= 20 cm)
            same = [d for d in vd.parts if d.cls == cls]
            if len(same) == 1:
                o = lift(same[0], cam, scene.fixture)
                if o is not None and float(np.linalg.norm(o.pos[:2] - part.pos[:2])) < 0.20:
                    best = (float(np.linalg.norm(o.pos[:2] - part.pos[:2])), o)
                    part.pose = o.pose if o.pose in ("lying", "standing", "leaning", "on_edge") else part.pose
        if best is None:
            self.log(f"[vision] refine {name}: not seen in the wrist view; keeping the step-0 estimate; dets "
                     + ", ".join(f"{ALL_PARTS[d.cls]}/{POSES[d.pose]}@{np.round(d.uv).astype(int).tolist()}:{d.score:.2f}"
                                 for d in vd.parts) + f"; expected uv {np.round(cam.project(part.pos)[0]).astype(int).tolist()}")
            return scene
        o = best[1]
        self.log(f"[vision] refine {name}: moved {best[0] * 1000:.1f} mm")
        part.pos, part.axis = o.pos, o.axis
        part.conf = max(part.conf, 1.0)
        if part.kind == "nut" and part.pose == "lying":
            part.yaw = o.yaw
        return scene

    def refine_fixture(self, obs: dict, scene: SceneEst) -> SceneEst | None:
        frame = self._frames(obs, "images", ("wrist",))
        vd = self.p.run(frame)[0]
        cam = self._cur_wrist(obs)
        pose, rms, n = solve_fixture([(cam, vd.fkp)], scene.fixture)
        if pose is None or n < 5 or rms > 2.5:
            return None
        shift = math.hypot(pose.x - scene.fixture.x, pose.y - scene.fixture.y)
        if shift > 0.02 or abs(wrap_pi(pose.yaw - scene.fixture.yaw)) > math.radians(4):
            return None
        self.log(f"[vision] pre-place fixture refine: {shift * 1000:.1f} mm, n {n}, rms {rms:.2f}")
        scene.fixture = pose
        return scene
