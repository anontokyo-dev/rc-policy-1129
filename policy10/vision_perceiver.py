"""Unified scene perception for the Executor: two perceivers, real-arm-safe goal-wrist handling, and the
instruction orderer.

Step 0 ("scene"):
  1. Detections. The ConvNeXt-Tiny cross-image goal-diff network (one (current, goal) pair per view) and the
     ResNet-34 FPN network (six single frames) both run. Per view the ConvNeXt keypoints and parts are primary
     (head-to-head on engine scenes: wrist fixture keypoints 0.18 vs 0.32 px median, part class 100% vs
     96-98%); the ResNet fills keypoints the ConvNeXt does not see and parts it missed (`fuse_fkp`,
     `fuse_parts`). Without perception_convnext.safetensors the ResNet runs alone, as before.
  2. Fixture from the live wrist view (exact FK at the measured joints).
  3. Goal-wrist camera by hypothesis test. The goal photos are taken at HOME (GOAL_ARM_Q, engine 60b22aca); the
     earlier capture pose (LEGACY_GOAL_ARM_Q, wrist_3 - 0.4 when parts stack) is kept as a fallback, and on the
     real arm they may come from any pose. Each hypothesis solves the
     fixture from the goal-wrist keypoints alone and must agree with the live-wrist fixture (a wrist_3 error
     shows up as a fixture rotation, so residuals alone cannot tell the poses apart). If neither agrees, the
     goal-wrist camera is recovered by solvePnP against the live-wrist fixture and used for goal
     classification only; if that fails too, the goal-wrist view is dropped. A rejected goal wrist never
     enters the fixture solve, so (x, y, yaw) stays anchored on the live wrist.
  4. Side cameras self-calibrated by cv2.solvePnP on the fixture landmarks (current + goal frames).
  5. Parts lifted to 3D and fused across views; goals from seated goal-view detections.
  6. Goals reconciled with and ordered by the instruction (instruction.InstructionOrderer: spatial rules, temporal grounding and visual goals).
Later calls ("refine:<part>", "preplace:<part>", "scene_update") are the ResNet lane's, unchanged except
"scene_update", which uses the fused detections.
"""
from __future__ import annotations

import math
import os
import time

import numpy as np

from .geometry import (Cam, GoalObs, calibrate_side, classify_goal_det, infer_goals, lift, side_cam_nominal,
                       solve_fixture, wrist_cam)
from .kinematics import GOAL_ARM_Q, K_WRIST, LEGACY_GOAL_ARM_Q, Kinematics
from .perception import Det, Perceiver, ViewDets
from .scene import ALL_PARTS, KIT, FixturePose, GoalEst, PartEst, SceneEst, fits_seat, footprint, wrap_pi
from .vision import VIEWS, VisionPerceiver

GOAL_AGREE_XY = 0.008  # m: a goal-wrist hypothesis must reproduce the live-wrist fixture this closely
GOAL_AGREE_YAW = math.radians(1.5)


def fuse_fkp(primary: np.ndarray, secondary: np.ndarray, sec_thr: float = 0.15) -> np.ndarray:
    """[12, 3] keypoints: the primary perceiver where it sees the landmark, else the secondary's."""
    out = np.array(primary, float, copy=True)
    fill = (out[:, 2] <= 0) & (secondary[:, 2] > sec_thr)
    out[fill] = secondary[fill]
    return out


def fuse_parts(primary: list[Det], secondary: list[Det], radius: float = 10.0, min_score: float = 0.45) -> list[Det]:
    """Primary detections, plus confident secondary detections with no primary detection within `radius` px."""
    out = list(primary)
    for d in secondary:
        if d.score < min_score:
            continue
        if all(np.linalg.norm(d.uv - p.uv) > radius for p in primary):
            out.append(d)
    return out


def pnp_camera(fkp: np.ndarray, fixture: FixturePose, K: np.ndarray, name: str, thr: float = 0.2,
               max_rms: float = 3.0) -> tuple[Cam | None, float, int]:
    """Camera pose from the fixture landmarks with no prior pose (SQPNP RANSAC + LM refine), sanity-gated:
    at least 6 inliers under max_rms px, camera above the table and looking down at the fixture."""
    import cv2
    from .geometry import fixture_world_points
    m = np.isfinite(fkp).all(axis=1) & (fkp[:, 2] > thr)
    if m.sum() < 6:
        return None, float("inf"), int(m.sum())
    obj = fixture_world_points(fixture)[m].astype(np.float64)
    img = fkp[m, :2].astype(np.float64)
    ok, rvec, tvec, inl = cv2.solvePnPRansac(obj, img, K, None, reprojectionError=4.0, iterationsCount=300,
                                             flags=cv2.SOLVEPNP_SQPNP)
    if not ok or inl is None or len(inl) < 6:
        return None, float("inf"), 0
    inl = inl.ravel()
    rvec, tvec = cv2.solvePnPRefineLM(obj[inl], img[inl], K, None, rvec, tvec)
    Rcw, _ = cv2.Rodrigues(rvec)
    cam = Cam(K, (-Rcw.T @ tvec).ravel(), Rcw.T, name)
    e = np.linalg.norm(cam.project(obj[inl]) - img[inl], axis=1)
    rms = float(np.sqrt(np.mean(e ** 2)))
    centre = np.array([fixture.x, fixture.y, 0.05])
    looks_at = float(cam.R[:, 2] @ (centre - cam.pos)) > 0
    if not np.isfinite(rms) or rms > max_rms or cam.pos[2] < 0.10 or not looks_at:
        return None, rms, len(inl)
    return cam, rms, len(inl)


class UnifiedPerceiver(VisionPerceiver):
    def __init__(self, perceiver: Perceiver, kin: Kinematics, convnext=None, orderer=None, log=None) -> None:
        super().__init__(perceiver, kin, log=log)
        self.cx = convnext
        self.orderer = orderer
        self.detector_errors = 0
        self.goal_wrist_mode = ""
        self.last_fixture = None
        self.home_fixture = None
        self.wrist_correction = None
        self.report: dict = {}
        self.calibrated_sides = set()
        self.completed = {}
        self.wrist_refined = {}
        self.seen_in_update = set()
        self.fixture_hint = None
        self.real_robot_mode = False
        self.real_anchor = None
        self.nut_disputes = []

    def identify_mount(self, obs, q):
        from .real_camera import identify_rig, photographic_pair, side_mounts
        images = obs.get("images") or {}
        if not all(name in images for name in ("left", "right", "wrist")):
            return
        left, right = self._frames(obs, "images", ("left", "right"))
        if not photographic_pair(left, right):
            return
        frames = self._frames(obs, "images", ("wrist",)) + [left, right]
        views, _ = self._detect(frames, frames)
        mounts = side_mounts()
        anchor = identify_rig(self.kin, q, [v.fkp for v in views], mounts)
        if anchor is not None:
            self.real_robot_mode = True
            self.real_anchor = anchor
            self.side.update(mounts)
            self.calibrated_sides.update(mounts)
            self.log("[vision] calibrated UR12e wrist and fixed camera pair")

    def _cur_wrist(self, obs):
        if self.real_robot_mode:
            from .real_camera import wrist_in_table_frame
            return wrist_in_table_frame(self.kin, obs["proprio"]["joint_pos"])
        fk = super()._cur_wrist(obs)
        if self.wrist_correction is None:
            return fk
        rotation, translation = self.wrist_correction
        return Cam(fk.K, fk.pos + fk.R @ translation, fk.R @ rotation, fk.name)

    def _close_camera(self, obs, fkp, fixture):
        if self.real_robot_mode:
            return self._cur_wrist(obs)
        fk = super()._cur_wrist(obs)
        if self.home_fixture is not None:
            measured, rms, n = solve_fixture([(fk, fkp)], self.home_fixture)
            if measured is not None and n >= 8 and rms < 2.0:
                drift = math.hypot(measured.x - self.home_fixture.x, measured.y - self.home_fixture.y)
                if drift > .006:
                    fitted, err, support = pnp_camera(fkp, fixture, K_WRIST, "wrist", max_rms=2.)
                    if fitted is not None and support >= 8 and err < 2.:
                        self.wrist_correction = (fk.R.T @ fitted.R, fk.R.T @ (fitted.pos - fk.pos))
                        return fitted
        return self._cur_wrist(obs)

    def __call__(self, obs: dict, what: str, scene: SceneEst | None = None):
        if what.startswith("landing:") and scene is not None:
            name = what.split(":", 1)[1]
            part = scene.parts[name]
            current, _ = self._detect(self._frames(obs, "images"), self._frames(obs, "goal"))
            cams = [self._close_camera(obs, current[0].fkp, scene.fixture), self.side["left"], self.side["right"]]
            points = []
            for view, cam in zip(current, cams):
                self._set_angles(view, cam)
                candidates = [lift(d, cam, scene.fixture) for d in view.parts
                              if ALL_PARTS[d.cls] == part.part_id and d.score > .65]
                flat = [c for c in candidates if c is not None and c.pose == "lying"
                        and np.linalg.norm(c.pos[:2]-part.pos[:2]) < .085]
                points.append(flat[0] if len(flat) == 1 else None)
            wrist = points[0]
            if wrist is None:
                return False
            fixed = [d for d, cam in zip(points[1:], cams[1:]) if d is not None and
                     cam.name in self.calibrated_sides and np.linalg.norm(d.pos[:2]-wrist.pos[:2]) < .012]
            if not fixed:
                return False
            # Wrist supplies the axis and hex yaw. Calibrated side views check the identity and centre.
            part.pos = .8*wrist.pos + .2*np.mean([d.pos for d in fixed], axis=0)
            part.axis, part.yaw, part.pose, part.conf = wrist.axis.copy(), wrist.yaw, "lying", max(1.,part.conf)
            self.wrist_refined[name] = part.pos.copy()
            return True
        if what.startswith("lean_axis:") and scene is not None:
            from .edge_orientation import fit_leaning_bolt
            from .scene import FIXTURE
            part = scene.parts[what.split(":", 1)[1]]
            cams = [self._cur_wrist(obs), self.side["left"], self.side["right"]]
            views = self.p.run(self._frames(obs, "images"))
            return fit_leaning_bolt(views, cams, part, scene.fixture, FIXTURE["block"], KIT[part.part_id])
        if what.startswith("edge_axis:") and scene is not None:
            from .edge_orientation import fit_edge_nut
            part = scene.parts[what.split(":", 1)[1]]
            cams = [self._cur_wrist(obs), self.side["left"], self.side["right"]]
            return fit_edge_nut(self._frames(obs, "images"), cams, part, KIT[part.part_id])
        if what == "expand_scene":
            if self.last_fixture is None and not self.completed:
                # A camera centred on the far fixture can anchor a scene that HOME could not.
                # Rebuild the side extrinsics and goal projections in this new wrist frame.
                self.first_wrist_parts = dict(scene.parts)
                return self.full_scene(obs)
            cur, _ = self._detect(self._frames(obs, "images"), self._frames(obs, "goal"))
            cams = [self._cur_wrist(obs), self.side["left"], self.side["right"]]
            for view, cam in zip(cur, cams):
                self._set_angles(view, cam)
            fresh = self._lift_all(cur, cams, scene.fixture)
            # Associate each old identity once. A second object in the same
            # new view cannot be another observation of its matched neighbour.
            pairs = sorted((float(np.linalg.norm(part.pos[:2]-self.completed.get(n, old.pos[:2]))), name, n)
                           for name, part in fresh.items() for n, old in scene.parts.items()
                           if part.part_id == old.part_id)
            matched, used = set(), set()
            for distance, name, n in pairs:
                if distance < .030 and name not in matched and n not in used:
                    matched.add(name)
                    used.add(n)
            for name,part in fresh.items():
                if name in matched:
                    continue
                name = part.name
                while name in scene.parts:
                    name += "_"
                part.name = name
                scene.parts[name] = part
            locked = getattr(self,"image_goals",None)
            if getattr(self,"change_context",None):
                from .goal_difference import difference_goals
                cur,goal,cams,gcam=self.change_context
                inferred,_=infer_goals(self.goal_observations,scene.parts)
                prior=scene.goals
                scene.goals=inferred
                measured=difference_goals(obs.get("instruction",""),cur,goal,cams,gcam,scene)
                if measured:
                    locked=measured+[g for g in inferred if (g.seat=="tray" or g.on) and all(g.part!=h.part for h in measured)]
                scene.goals=prior
            if locked and all(g.part in scene.parts for g in locked):
                inferred, _ = infer_goals(self.goal_observations, scene.parts)
                scene.goals = list(locked) + [g for g in inferred if all(g.part != h.part for h in locked)]
            else:
                scene.goals,_ = infer_goals(self.goal_observations, scene.parts)
            from .goal_difference import occupied_part_goals
            cur, target, cameras, wrist = self.initial_images
            self.occupied_goals = occupied_part_goals(obs.get("instruction",""), scene, self.goal_observations,
                                                       cur, target, cameras, wrist, self.calibrated_sides)
            scene.goals = self.orderer.order(obs.get("instruction",""), scene, self.occupied_goals)
            goal_parts = {g.part for g in scene.goals} | {g.on for g in scene.goals}
            scene.obstacles = [(p.pos[:2].copy(), footprint(p.part_id)) for n,p in scene.parts.items() if n not in goal_parts]
            return scene
        if what.startswith("preplace:") and scene is not None and self.home_fixture is not None:
            view = self.p.run(self._frames(obs, "images", ("wrist",)))[0]
            self._close_camera(obs, view.fkp, scene.fixture)
            return None
        if what.startswith("placement:") and scene is not None:
            from .placement_check import displaced
            name = what.split(":",1)[1]
            goal = next((g for g in scene.goals if g.part == name), None)
            if goal is None:
                return None
            frames=self._frames(obs,"images")
            current,_=self._detect(frames,self._frames(obs,"goal"))
            cams=[self._close_camera(obs, current[0].fkp, scene.fixture),self.side["left"],self.side["right"]]
            part=scene.parts[name]
            hypotheses = []
            centres = []
            upright = []
            self.upright_release = ""
            original = scene.placed_centres.copy()
            for i, j in ((0,1),(0,2),(1,2)):
                if any(cams[k].name != "wrist" and cams[k].name not in self.calibrated_sides for k in (i,j)):
                    continue
                if min(frames[i].std(), frames[j].std()) < 6:
                    continue
                scene.placed_centres = original.copy()
                miss = displaced(part, goal, scene, [cams[i],cams[j]], [current[i],current[j]], upright if i == 0 else None)
                if miss is not None:
                    hypotheses.append(miss)
                elif name in scene.placed_centres and scene.placed_centres[name] is not original.get(name):
                    centres.append((i == 0, scene.placed_centres[name]))
            scene.placed_centres = original
            wrist_centres = [xy for wrist, xy in centres if wrist]
            if wrist_centres:
                self.upright_release = name if name in upright else ""
                scene.placed_centres[name] = np.median(wrist_centres, axis=0)
                return None
            if centres and name not in original:
                scene.placed_centres[name] = centres[0][1]
            if not hypotheses:return None
            best=min(hypotheses,key=lambda p:sum(np.linalg.norm(p.pos-other.pos) for other in hypotheses))
            if len(hypotheses)>1 and np.median([np.linalg.norm(best.pos-o.pos) for o in hypotheses])>.012:return None
            return best
        if what.startswith("inhand:") and os.environ.get("RC_WASHER_INHAND") == "1":  # opt-in: no gain measured
            t0 = time.time()
            try:
                return self.inhand(obs, scene, what.split(":", 1)[1])
            except Exception as exc:  # noqa: BLE001  never fail the planner on a measurement
                self.log(f"[vision] inhand failed: {type(exc).__name__}: {exc}")
                return None
            finally:
                self.timing["inhand"] = time.time() - t0
        return super().__call__(obs, what, scene)

    # ------------------------------------------------------------------ detections
    def _detect(self, cur: list[np.ndarray], goal: list[np.ndarray]) -> tuple[list[ViewDets], list[ViewDets]]:
        rn = self.p.run(cur + goal)
        rc, rg = rn[:3], rn[3:]
        if self.cx is None:
            return rc, rg
        try:
            cc, cg = self.cx.run_pairs(cur, goal)
        except Exception as exc:  # never lose the episode to the second perceiver
            self.detector_errors += 1
            self.log(f"[vision] convnext failed ({type(exc).__name__}: {exc}); resnet only")
            return rc, rg
        out = []
        for c_list, r_list in ((cc, rc), (cg, rg)):
            out.append([ViewDets(parts=fuse_parts(c.parts, r.parts), fkp=fuse_fkp(c.fkp, r.fkp), tips=r.tips)
                        for c, r in zip(c_list, r_list)])
        return out[0], out[1]

    def _tray_ray_agreement(self, part, cams, detects):
        """Require three independently observed rays for both endpoints of a loose bolt."""
        from .placement_check import triangulate
        if part.kind=="bolt":
            if part.pose=="leaning":return False
            points = part.bolt_points()
            anchors=(("head","uv"),("tip","tip"))
        elif part.pose=="lying" and part.kind in ("nut","washer"):
            points={"centre":part.pos}
            anchors=(("centre","uv"),)
        else:return False
        for name, attr in anchors:
            target = points[name]
            uv = []
            for cam,view in zip(cams,detects):
                projected=cam.project(target)[0]
                choices=[getattr(d,attr) for d in view.parts if ALL_PARTS[d.cls]==part.part_id and d.score>.85 and getattr(d,attr) is not None]
                if not choices:return False
                uv.append(min(choices,key=lambda v:np.linalg.norm(v-projected)))
            for i,j in ((0,1),(0,2),(1,2)):
                point=triangulate(cams[i],uv[i],cams[j],uv[j])
                if point is None or np.linalg.norm(point-target)>.004:return False
        return True

    def _set_angles(self, vd: ViewDets, cam: Cam) -> None:
        """ConvNeXt nut angles are yaw relative to the camera heading: convert to image directions."""
        from .perception_convnext import image_ang
        from .scene import ALL_PARTS, KIT
        for d in vd.parts:
            if getattr(d, "src", "") == "convnext" and d.ang is None and getattr(d, "ang_k", 0) == 6:
                d.ang = image_ang(d, cam, KIT[ALL_PARTS[d.cls]].get("thickness", 0.0))

    # ------------------------------------------------------------------ goal wrist
    def _goal_wrist(self, gfkp: np.ndarray, f_cur: FixturePose | None, stacked_first: bool
                    ) -> tuple[Cam | None, bool, str]:
        """(goal-wrist camera or None, use it in the fixture solve?, mode)."""
        if self.real_robot_mode:
            from .real_camera import K_REAL
            cam, _, _ = pnp_camera(gfkp, f_cur or self.real_anchor, K_REAL, "wrist")
            return cam, False, "registered goal photo"
        legacy = (-0.4, 0.0) if stacked_first else (0.0, -0.4)
        hyps = [("HOME", GOAL_ARM_Q.copy(), 0.0)]
        for dw in legacy:
            q = LEGACY_GOAL_ARM_Q.copy()
            q[5] += dw
            hyps.append(("legacy", q, dw))
        cands = []
        for tag, q, dw in hyps:
            cam = wrist_cam(self.kin, q)
            pose, rms, n = solve_fixture([(cam, gfkp)], f_cur)
            if pose is None or n < 5 or rms > 4.0:
                continue
            if f_cur is None:
                continue
            dxy = math.hypot(pose.x - f_cur.x, pose.y - f_cur.y)
            dyaw = abs(wrap_pi(pose.yaw - f_cur.yaw))
            if dxy < GOAL_AGREE_XY and dyaw < GOAL_AGREE_YAW:
                cands.append((dxy / GOAL_AGREE_XY + dyaw / GOAL_AGREE_YAW, cam, f"capture pose {tag} w3{dw:+.1f}"))
        if cands:
            cands.sort(key=lambda c: c[0])
            return cands[0][1], True, cands[0][2]
        if f_cur is not None:
            # real arm: the goal photo came from another pose. Recover that camera against the live fixture.
            cam, rms, n = pnp_camera(gfkp, f_cur, K_WRIST, "wrist")
            if cam is not None:
                return cam, False, f"solvePnP vs live fixture (rms {rms:.2f}px, n {n})"
        return None, False, "rejected"

    def _lift_all(self, views, cams, fixture):
        # Supplement inverse-plane fusion when a view misses a bolt tip or votes for a decoy size.
        from .placement_check import triangulate
        from .scene import bolt_dims, PartEst
        trusted = [(v, c) for v, c in zip(views, cams) if c.name == "wrist" or c.name in self.calibrated_sides]
        views, cams = ([v for v, _ in trusted], [c for _, c in trusted])
        parts=super()._lift_all(views,cams,fixture)
        for cls in range(3):
            pid=ALL_PARTS[cls]
            if any(p.part_id==pid for p in parts.values()):
                continue
            obs=[[(cam,d) for d in view.parts if d.cls==cls and d.score>.65 and d.tip is not None]
                 for view,cam in zip(views,cams)]
            groups=[group[0] for group in obs if len(group)==1]
            d=bolt_dims(pid)
            for j,(cam_b,b) in enumerate(groups):
                for cam_a,a in groups[:j]:
                    head=triangulate(cam_a,a.uv,cam_b,b.uv)
                    tip=triangulate(cam_a,a.tip,cam_b,b.tip)
                    if head is None or tip is None:
                        continue
                    axis=head-tip
                    length=np.linalg.norm(axis)
                    if abs(length-(d["head_x"]-d["tip_x"]))>.010:
                        continue
                    axis/=length
                    pos=head-axis*d["head_x"]
                    if not (.30<pos[0]<1.03 and -.55<pos[1]<.40 and -.003<pos[2]<.095):
                        continue
                    if abs(axis[2])<.20 and abs(head[2]-.5*d["af"])<.014:
                        pose="lying"
                    elif axis[2]<-.86 and abs(head[2]-.5*d["hh"])<.012:
                        pose="standing"
                    else:
                        continue
                    lx,ly=fixture.to_local(pos[:2])
                    if abs(lx)<.125 and abs(ly)<.115:
                        continue
                    if any(p.kind=="bolt" and np.linalg.norm(p.pos[:2]-pos[:2])<.040 for p in parts.values()):
                        continue
                    name=pid+"#0"
                    parts[name]=PartEst(name,pid,pose,pos,axis,conf=min(a.score,b.score))
                    break
                if any(p.part_id==pid for p in parts.values()):
                    break
        return parts

    def _match_goal_classes(self, parts, observations, views, cams, fixture):
        """Resolve conflicting source-size detections with independent goal views."""
        votes = {}
        for g in observations:
            if g.where != "table" and g.score > .75 and g.err_px < 6:
                votes.setdefault((g.cls, g.where), set()).add(g.view)
        expected = {cls for (cls, _), cameras in votes.items() if len(cameras) >= 2}
        for cls in expected:
            pid = ALL_PARTS[cls]
            if any(p.part_id == pid for p in parts.values()):
                continue
            sources = [lift(d, cam, fixture) for view, cam in zip(views, cams) for d in view.parts
                       if d.cls == cls and d.score > .88 and d.pose in (0, 1, 2, 3)]
            sources = [s for s in sources if s is not None and .26 < s.pos[0] < 1.04 and -.59 < s.pos[1] < .41
                       and (s.pose == "leaning" or any(abs(v) > bound for v, bound in
                            zip(fixture.to_local(s.pos[:2]), (.14, .13))))]
            if not sources or any(np.linalg.norm(s.pos[:2] - sources[0].pos[:2]) > .032 for s in sources):
                continue
            best = max(sources, key=lambda s: s.score)
            neighbours = [p for p in parts.values() if np.linalg.norm(p.pos[:2] - best.pos[:2]) < .040]
            if any(p.conf >= 1.1 or p.kind != KIT[pid]["kind"] for p in neighbours):
                continue
            for p in neighbours:
                del parts[p.name]
            name = pid + "#0"
            parts[name] = PartEst(name, pid, best.pose, best.pos, best.axis, best.yaw, best.score)
        self.expected_classes = {ALL_PARTS[c] for c in expected}
        self.goal_seat_votes = {(ALL_PARTS[c], seat) for (c, seat), cameras in votes.items() if len(cameras) >= 2}

    # ------------------------------------------------------------------ step 0
    def full_scene(self, obs: dict) -> SceneEst:
        t0 = time.time()
        self.task_id = str(obs.get("task_id", ""))
        instruction = str(obs.get("instruction", ""))
        cur_f = self._frames(obs, "images")
        goal_f = self._frames(obs, "goal")
        cur, goal = self._detect(cur_f, goal_f)
        self.goal_dets = goal
        t_det = time.time() - t0
        wcam = self._cur_wrist(obs)
        f_cur, rms_c, n_c = solve_fixture([(wcam, cur[0].fkp)], self.last_fixture)
        if self.real_robot_mode:
            # Both surveyed side cameras locate the live fixture independently.
            side_views = [(self.side[name], cur[i].fkp) for i, name in enumerate(("left", "right"), 1)]
            anchored, _, _ = solve_fixture(side_views, self.real_anchor)
            anchor = anchored or self.real_anchor
            if f_cur is not None and np.hypot(f_cur.x - anchor.x, f_cur.y - anchor.y) < .012 and rms_c < 2.5:
                fused, _, _ = solve_fixture(side_views + [(wcam, cur[0].fkp)], anchor)
                anchor = fused or anchor
            f_cur = self.real_anchor = anchor
        self.fixture_search_xy=None
        if f_cur is None and self.last_fixture is None:
            import cv2
            estimates=[]
            for frame,name in zip(cur_f[1:],("left","right")):
                rgb=frame.astype(np.int16)
                mask=((rgb[:,:,2]-rgb[:,:,0]>24)&(rgb[:,:,1]-rgb[:,:,0]>16)).astype(np.uint8)
                _,_,stats,centres=cv2.connectedComponentsWithStats(mask)
                cam=side_cam_nominal(name)
                proposals=[]
                for idx in np.argsort(-stats[1:,cv2.CC_STAT_AREA])+1:
                    if stats[idx,cv2.CC_STAT_AREA]<250:break
                    xyz=cam.on_plane_z(centres[idx],.07)
                    if xyz is not None and .37<xyz[0]<1.0 and abs(xyz[1])<.30:
                        proposals.append(xyz[:2])
                estimates.append(proposals)
            pairs=[(np.linalg.norm(a-b),(a+b)/2) for a in estimates[0] for b in estimates[1]]
            if pairs:
                err,centre=min(pairs,key=lambda x:x[0])
                if err < .15 and centre[0] > .70:
                    self.fixture_search_xy=centre
        if (self.home_fixture is None and f_cur is not None and n_c >= 8 and rms_c < 2.
                and np.max(np.abs(np.asarray(obs["proprio"]["joint_pos"]) - GOAL_ARM_Q)) < .08):
            self.home_fixture = f_cur
        if f_cur is not None and self.last_fixture is not None:
            previous=self.last_fixture
            if math.hypot(f_cur.x-previous.x,f_cur.y-previous.y)>.008 or abs(wrap_pi(f_cur.yaw-previous.yaw))>GOAL_AGREE_YAW:
                f_cur=None
        anchor = f_cur or self.last_fixture
        stacked = False
        try:
            from .lang_order import stacking_hint
            stacked = stacking_hint(instruction)
        except Exception:  # noqa: BLE001
            pass
        gcam, g_in_fixture, mode = self._goal_wrist(goal[0].fkp, anchor, stacked)
        self.goal_wrist_mode = mode
        self.goal_wrist = gcam
        views = [(wcam, cur[0].fkp)]
        if gcam is not None and g_in_fixture:
            views.append((gcam, goal[0].fkp))
        fixture, rms, n = (solve_fixture(views, anchor) if len(views) > 1 and f_cur is not None
                           else (f_cur, rms_c, n_c))
        fixture = fixture or anchor
        if fixture is not None:
            self.last_fixture = fixture
        else:
            fixture = FixturePose()
            self.log("[vision] no accepted fixture yet; using nominal proposal")
        self.log(f"[vision] fixture {fixture.x:.4f} {fixture.y:.4f} {math.degrees(fixture.yaw):.2f} deg rms {rms:.2f}px "
                 f"n {n} (live wrist n {n_c} rms {rms_c:.2f}); goal wrist: {mode}")
        if self.last_fixture is None:
            # Side rays provide a search direction until a wrist observation fixes the fixture pose.
            hints = []
            for v, name in zip(cur[1:], ("left", "right")):
                rough, err, count = solve_fixture([(side_cam_nominal(name), v.fkp)])
                if rough is not None and count >= 6:
                    hints.append((err, np.array([rough.x,rough.y])))
            self.fixture_hint = min(hints, key=lambda item: item[0])[1] if hints else None
        for i, name in enumerate(("left", "right")):
            if self.real_robot_mode:
                continue
            nominal = side_cam_nominal(name)
            fk_best = np.where((cur[i + 1].fkp[:, 2] >= goal[i + 1].fkp[:, 2])[:, None], cur[i + 1].fkp,
                               goal[i + 1].fkp)
            cam, rms_s, n_s = calibrate_side(nominal, fk_best, fixture)
            if self.last_fixture is not None and cam is not nominal and rms_s < 2.5 and n_s >= 6:
                self.side[name] = cam
                self.calibrated_sides.add(name)
            self.log(f"[vision] {name} PnP rms {rms_s:.2f}px n {n_s} moved "
                     f"{np.linalg.norm(cam.pos - nominal.pos) * 1000:.1f}mm")
        cams = [wcam, self.side["left"], self.side["right"]]
        for vd, cam in zip(cur, cams):
            self._set_angles(vd, cam)
        if self.real_robot_mode:
            from .real_camera import resolve_nut_sizes
            self.nut_disputes = resolve_nut_sizes(cur_f, cur, cams)
        parts = self._lift_all(cur, cams, fixture)
        prior = getattr(self, "first_wrist_parts", {})
        if prior and self.last_fixture is not None:
            import re
            for old in prior.values():
                designation = old.part_id.split("_m")[-1].split("x")[0]
                if not re.search(r"\bM" + designation + r"(?:x\d+)?\s+" + old.kind + r"\b", instruction, re.I):
                    continue
                neighbours = [q for q in parts.values() if q.kind == old.kind
                              and np.linalg.norm(q.pos[:2] - old.pos[:2]) < .030]
                if len(neighbours) == 1 and neighbours[0].part_id != old.part_id:
                    parts.pop(neighbours[0].name)
                    parts[old.name] = old
                elif not neighbours and old.name not in parts:
                    parts[old.name] = old
            self.first_wrist_parts = {}
        self.tray_agreement = {p.name for p in parts.values() if len(self.calibrated_sides) == 2
                               and self._tray_ray_agreement(p,cams,cur)}
        gcams = [gcam, self.side["left"], self.side["right"]]
        if self.real_robot_mode:
            resolve_nut_sizes(goal_f, goal, gcams)
        gobs: list[GoalObs] = []
        for vd, cam in zip(goal, gcams):
            if cam is None or (cam.name != "wrist" and cam.name not in self.calibrated_sides):
                continue
            for d in vd.parts:
                g = classify_goal_det(d, cam, fixture)
                if g is not None:
                    gobs.append(g)
        self.goal_observations = gobs
        trusted = [(v,c) for v,c in zip(cur,cams) if c.name == "wrist" or c.name in self.calibrated_sides]
        self._match_goal_classes(parts, gobs, [v for v,c in trusted], [c for v,c in trusted], fixture)
        goals, goal_parts = infer_goals(gobs, parts)
        sc = SceneEst(fixture, parts, goals, [])
        vis_goals = [f"{g.part}->{g.seat or ''}{'/on ' + g.on if g.on else ''}" for g in goals]
        from .goal_difference import difference_goals
        from .goal_difference import visual_request,missing_change
        import re
        survey_text=re.search(r"\b(two|both|each|except|middle|medium|nearest|farthest|closest|furthest)\b",instruction,re.I)
        self.change_context=(cur_f,goal_f,cams,gcam) if visual_request(instruction) else None
        self.missing_xy=missing_change(cur_f,goal_f,cams,gcam,parts,fixture) if survey_text or self.change_context else None
        measured_goals = difference_goals(instruction, cur_f, goal_f, cams, gcam, sc)
        open_seat = re.search(r"\b(?:open|vacant|empty) (?:round |hex(?:agonal)? )?(hole|bore|pocket|recess|socket)\b",
                              instruction, re.I)
        if open_seat and not measured_goals:
            kind = "bolt" if open_seat[1].lower() in ("hole", "bore") else "nut"
            sources = [p for p in parts.values() if p.kind == kind and p.conf > .75]
            if len(sources) == 1:
                part = sources[0]
                seats = {s for pid, s in self.goal_seat_votes if KIT[pid]["kind"] == kind and s != "tray"
                         and fits_seat(part.part_id, sc.seats[s])}
                if len(seats) == 1:
                    measured_goals = [GoalEst(part.name, seats.pop())]
        if measured_goals:
            retained = [g for g in sc.goals if (g.seat=="tray" or g.on) and not any(h.part==g.part for h in measured_goals)]
            sc.goals = measured_goals + retained
        self.image_goals = list(sc.goals) if measured_goals else None
        if open_seat and measured_goals:
            explained = {(parts[g.part].kind, g.seat) for g in measured_goals}
            self.expected_classes = {pid for pid in self.expected_classes if
                                     any((KIT[pid]["kind"], s) not in explained for p, s in self.goal_seat_votes if p == pid)}
        from .goal_difference import occupied_part_goals
        self.initial_images = (cur_f, goal_f, cams, gcam)
        self.occupied_goals = occupied_part_goals(instruction, sc, gobs, cur_f, goal_f, cams, gcam, self.calibrated_sides)
        if self.orderer is not None:
            sc.goals = self.orderer.order(instruction, sc, self.occupied_goals)
        for g in sc.goals:
            if g.on and not g.seat and g.part in parts and parts[g.part].kind=="washer":
                opening=KIT[parts[g.part].part_id]["inner_diameter"]
                standing=[p for p in parts.values() if p.kind=="bolt" and p.pose=="standing"
                          and KIT[p.part_id]["diameter"] < opening]
                if len(standing)==1:
                    g.on=standing[0].name
        if not sc.goals and not (self.orderer and self.orderer.last.get("only_exclusions")):
            sc.goals = self._fallback_goals(obs, parts)
        goal_parts = {g.part for g in sc.goals} | {g.on for g in sc.goals if g.on}
        sc.obstacles = [(p.pos[:2].copy(), footprint(p.part_id)) for n_, p in parts.items() if n_ not in goal_parts]
        self.report = {"detect_ms": round(1e3 * t_det, 1), "scene_ms": round(1e3 * (time.time() - t0), 1),
                       "fixture_inliers": int(n), "fixture_rms_px": float(rms) if np.isfinite(rms) else None,
                       "current_inliers": int(n_c), "current_rms_px": float(rms_c) if np.isfinite(rms_c) else None,
                       "goal_wrist": mode, "visual_goals": vis_goals,
                       "order": getattr(self.orderer, "last", {}) if self.orderer is not None else {}}
        self.log("[vision] parts " + "; ".join(f"{n_}:{p.pose}@{np.round(p.pos, 3).tolist()}" for n_, p in parts.items()))
        self.log("[vision] goals visual [" + ", ".join(vis_goals) + "] -> ordered " + "; ".join(
            f"{g.part}->{g.seat or ''}{'/on ' + g.on if g.on else ''}{'/' + g.pose if g.pose else ''}" for g in sc.goals)
            + f" ({self.report['detect_ms']} ms detect, {self.report['scene_ms']} ms total)")
        return sc

    # ------------------------------------------------------------------ later observations
    def _refine_candidate(self, dets: list[Det], part, cam: Cam, scene: SceneEst):
        """The ResNet lane's matching rule: same kind, lifted with the part's own size class and pose, within
        6 cm of the current estimate (9 cm when that estimate is only a predicted landing spot, conf < 0.5; a
        1 cm penalty when the detected size class differs). Returns (distance, Obs3, pose to adopt or None)."""
        from .geometry import lift
        from .scene import ALL_PARTS, kind_of
        cls = ALL_PARTS.index(part.part_id)
        best = None
        for d in dets:
            if kind_of(ALL_PARTS[d.cls]) != part.kind:
                continue
            d2 = type(d)(cls, d.score, d.uv, d.tip, d.pose, d.pose_p, d.ang)
            o = lift(d2, cam, scene.fixture, pose_override=part.pose if part.kind != "washer" else None)
            if o is None:
                continue
            dist = float(np.linalg.norm(o.pos[:2] - part.pos[:2])) + (0.0 if d.cls == cls else 0.01)
            if any(q.name != part.name and q.part_id == part.part_id
                   and np.linalg.norm(o.pos[:2]-q.pos[:2]) + .004 < dist for q in scene.parts.values()):
                continue
            if dist < (0.09 if part.conf < 0.5 else 0.06) and (best is None or dist < best[0]):
                best = (dist, o, None)
        if best is None and (part.conf < 0.5 or sum(q.part_id == part.part_id for q in scene.parts.values()) == 1):
            # its landing spot was only predicted: take the one detection of its own class in view (<= 20 cm)
            same = [d for d in dets if d.cls == cls]
            if len(same) == 1:
                o = lift(same[0], cam, scene.fixture)
                limit = .20 if part.conf < .5 else .11
                if o is not None and same[0].score > .65 and float(np.linalg.norm(o.pos[:2] - part.pos[:2])) < limit:
                    pose = o.pose if o.pose in ("lying", "standing", "leaning", "on_edge") else None
                    best = (float(np.linalg.norm(o.pos[:2] - part.pos[:2])), o, pose)
        return best

    def refine(self, obs: dict, scene: SceneEst, name: str) -> SceneEst:
        """Pre-grasp wrist re-measurement: the ResNet (trained on planner-matched finger-open hovers) first;
        when it does not see the part, the ConvNeXt on the (wrist, goal wrist) pair."""
        part = scene.parts.get(name)
        if part is None or part.support_z or part.pose=="raised":
            # The side-pair stereo estimate is on the fixture; the floor-plane wrist model is inapplicable.
            return scene
        frame = self._frames(obs, "images", ("wrist",))
        vd = self.p.run(frame)[0]
        cam = self._close_camera(obs, vd.fkp, scene.fixture)
        if part.kind == "nut" and not self.report.get("visual_goals") and self.cx is not None:
            # A far, edge-on nut can have the wrong three-dimensional scale in just one side view.
            # At the hover require both independently trained wrist detectors to agree before changing size.
            def nearby_size(dets):
                matches=[]
                for det in dets:
                    pid=ALL_PARTS[det.cls]
                    if pid not in ("nut_m24","nut_m30","nut_m36") or det.score < .6:
                        continue
                    lifted=lift(det,cam,scene.fixture,pose_override=part.pose)
                    if lifted is not None:
                        dist=np.linalg.norm(lifted.pos[:2]-part.pos[:2])
                        if dist < .035:
                            matches.append((dist,pid))
                return min(matches)[1] if matches else None
            size=nearby_size(vd.parts)
            if size and size != part.part_id:
                close,_=self.cx.run_pairs(frame,self._frames(obs,"goal",("wrist",)),("wrist",))
                if nearby_size(close[0].parts)==size:
                    old=part.part_id
                    part.part_id=size
                    for goal in scene.goals:
                        if goal.part==name and goal.seat=="hex_"+old.split("_")[1]:
                            goal.seat="hex_"+size.split("_")[1]
                    self.log(f"[vision] close wrist class {old} -> {size}")
        best = self._refine_candidate(vd.parts, part, cam, scene)
        src = "resnet"
        if best is None and self.cx is not None:
            try:
                cv, _ = self.cx.run_pairs(frame, self._frames(obs, "goal", ("wrist",)), ("wrist",))
                self._set_angles(cv[0], cam)
                best = self._refine_candidate(cv[0].parts, part, cam, scene)
                src = "convnext"
            except Exception as exc:  # noqa: BLE001
                self.log(f"[vision] convnext refine failed: {exc}")
        if best is None:
            self.log(f"[vision] refine {name}: not seen in the wrist view by either perceiver; keeping the "
                     f"estimate (conf {part.conf:.1f}); expected uv {np.round(cam.project(part.pos)[0]).astype(int).tolist()}")
            return scene
        dist, o, pose = best
        self.log(f"[vision] refine {name} ({src}): moved {dist * 1000:.1f} mm")
        if (part.pose == "standing" and part.kind == "bolt" and part.conf > 1.4 and pose in (None,"standing")
                and any(g.part == name and g.pose == "standing" for g in scene.goals)
                and np.linalg.norm(o.pos[:2] - part.pos[:2]) > .006):
            return scene
        part.pos, part.axis = o.pos, o.axis
        self.wrist_refined[name] = o.pos.copy()
        part.conf = max(part.conf, 1.0)
        if pose:
            part.pose = pose
        if part.kind == "nut" and part.pose == "lying":
            part.yaw = o.yaw
        return scene

    def inhand(self, obs: dict, scene: SceneEst | None, name: str):
        """Washer just gripped, still lying on the table between the pads: its centre measured in the wrist view
        (ResNet, else ConvNeXt), lifted to the table plane, expressed in the TCP frame. The pads close on the
        rim and slide the washer along them by several mm; with only 2 mm radial play between the M33 washer
        and an M30 shank, a washer placed with that error blocks the bolt that has to pass through it."""
        part = scene.parts.get(name) if scene is not None else None
        if part is None or part.kind != "washer":
            return None
        from .kinematics import BASE_Z
        frame = self._frames(obs, "images", ("wrist",))
        cam = self._cur_wrist(obs)
        q = np.asarray(obs["proprio"]["joint_pos"], float)
        p_tcp, R_tcp = self.kin.tcp(q)
        p_tcp = p_tcp + np.array([0.0, 0.0, BASE_Z])
        view = self.p.run(frame)[0]
        cam = self._close_camera(obs, view.fkp, scene.fixture)
        best = self._refine_candidate(view.parts, part, cam, scene)
        src = "resnet"
        if best is None and self.cx is not None:
            cv, _ = self.cx.run_pairs(frame, self._frames(obs, "goal", ("wrist",)), ("wrist",))
            best = self._refine_candidate(cv[0].parts, part, cam, scene)
            src = "convnext"
        if best is None:
            self.log(f"[vision] inhand {name}: washer not seen between the pads; nominal grasp kept")
            return None
        o = best[1]
        off = o.pos - part.pos
        if float(np.linalg.norm(off[:2])) > 0.015:
            self.log(f"[vision] inhand {name}: implausible slip {np.round(off * 1000, 1).tolist()} mm; nominal kept")
            return None
        rel_p = R_tcp.T @ (o.pos - p_tcp)
        self.log(f"[vision] inhand {name} ({src}): slip {np.round(off[:2] * 1000, 1).tolist()} mm in the grasp")
        part.pos = o.pos.copy()
        return R_tcp.T.copy(), rel_p

    def update(self, obs: dict, scene: SceneEst) -> SceneEst:
        cur, _goal = self._detect(self._frames(obs, "images"), self._frames(obs, "goal"))
        cams = [self._cur_wrist(obs), self.side["left"], self.side["right"]]
        for vd, cam in zip(cur, cams):
            self._set_angles(vd, cam)
        fresh = self._lift_all(cur, cams, scene.fixture)
        previous = {n: (p.pos.copy(), p.axis.copy(), p.yaw, p.pose)
                    for n,p in scene.parts.items() if n in self.wrist_refined or n in self.completed}
        scene = self._match(scene, fresh)
        self.seen_in_update = {n for n,p in scene.parts.items() if any(
            f.part_id == p.part_id and np.linalg.norm(f.pos[:2] - p.pos[:2]) < .045 for f in fresh.values())}
        wrist = [(d, lift(d, cams[0], scene.fixture)) for d in cur[0].parts]
        for n, prior in previous.items():
            p = scene.parts[n]
            if n in self.completed:
                p.pos, p.axis, p.yaw, p.pose = prior
                continue
            matches = [o for d,o in wrist if o is not None and ALL_PARTS[d.cls] == p.part_id
                       and np.linalg.norm(o.pos[:2] - p.pos[:2]) < .040]
            if matches:
                observed = min(matches, key=lambda o: np.linalg.norm(o.pos[:2]-prior[0][:2]))
                p.pos, p.axis, p.yaw, p.pose = observed.pos, observed.axis, observed.yaw, observed.pose
            elif np.linalg.norm(prior[0] - self.wrist_refined[n]) < .004:
                p.pos, p.axis, p.yaw, p.pose = prior
        return scene
