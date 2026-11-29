from __future__ import annotations
import math
import os
import time
import numpy as np
from .geometry import Cam, GoalObs, calibrate_side, classify_goal_det, infer_goals, side_cam_nominal, solve_fixture, wrist_cam
from .kinematics import GOAL_ARM_Q, K_WRIST, LEGACY_GOAL_ARM_Q, Kinematics
from .perception import Det, Perceiver, ViewDets
from .scene import FixturePose, GoalEst, SceneEst, footprint, wrap_pi
from .vision import VIEWS, VisionPerceiver
GOAL_AGREE_XY = 0.008
GOAL_AGREE_YAW = math.radians(1.5)

def fuse_fkp(primary: np.ndarray, secondary: np.ndarray, sec_thr: float=0.15) -> np.ndarray:
    out = np.array(primary, float, copy=True)
    fill = (out[:, 2] <= 0) & (secondary[:, 2] > sec_thr)
    out[fill] = secondary[fill]
    return out

def fuse_parts(primary: list[Det], secondary: list[Det], radius: float=10.0, min_score: float=0.45) -> list[Det]:
    out = list(primary)
    for d in secondary:
        if d.score < min_score:
            continue
        if all((np.linalg.norm(d.uv - p.uv) > radius for p in primary)):
            out.append(d)
    return out

def pnp_camera(fkp: np.ndarray, fixture: FixturePose, K: np.ndarray, name: str, thr: float=0.2, max_rms: float=3.0) -> tuple[Cam | None, float, int]:
    import cv2
    from .geometry import fixture_world_points
    m = fkp[:, 2] > thr
    if m.sum() < 6:
        return (None, float('inf'), int(m.sum()))
    obj = fixture_world_points(fixture)[m].astype(np.float64)
    img = fkp[m, :2].astype(np.float64)
    ok, rvec, tvec, inl = cv2.solvePnPRansac(obj, img, K, None, reprojectionError=4.0, iterationsCount=300, flags=cv2.SOLVEPNP_SQPNP)
    if not ok or inl is None or len(inl) < 6:
        return (None, float('inf'), 0)
    inl = inl.ravel()
    rvec, tvec = cv2.solvePnPRefineLM(obj[inl], img[inl], K, None, rvec, tvec)
    Rcw, _ = cv2.Rodrigues(rvec)
    cam = Cam(K, (-Rcw.T @ tvec).ravel(), Rcw.T, name)
    e = np.linalg.norm(cam.project(obj[inl]) - img[inl], axis=1)
    rms = float(np.sqrt(np.mean(e ** 2)))
    centre = np.array([fixture.x, fixture.y, 0.05])
    looks_at = float(cam.R[:, 2] @ (centre - cam.pos)) > 0
    if rms > max_rms or cam.pos[2] < 0.1 or (not looks_at):
        return (None, rms, len(inl))
    return (cam, rms, len(inl))

class UnifiedPerceiver(VisionPerceiver):

    def __init__(self, perceiver: Perceiver, kin: Kinematics, convnext=None, orderer=None, log=None) -> None:
        super().__init__(perceiver, kin, log=log)
        self.cx = convnext
        self.orderer = orderer
        self.goal_wrist_mode = ''
        self.report: dict = {}

    def __call__(self, obs: dict, what: str, scene: SceneEst | None=None):
        if what.startswith('inhand:') and os.environ.get('RC_WASHER_INHAND') == '1':
            t0 = time.time()
            try:
                return self.inhand(obs, scene, what.split(':', 1)[1])
            except Exception as exc:
                self.log(f'[vision] inhand failed: {type(exc).__name__}: {exc}')
                return None
            finally:
                self.timing['inhand'] = time.time() - t0
        return super().__call__(obs, what, scene)

    def _detect(self, cur: list[np.ndarray], goal: list[np.ndarray]) -> tuple[list[ViewDets], list[ViewDets]]:
        rn = self.p.run(cur + goal)
        rc, rg = (rn[:3], rn[3:])
        if self.cx is None:
            return (rc, rg)
        try:
            cc, cg = self.cx.run_pairs(cur, goal)
        except Exception as exc:
            self.log(f'[vision] convnext failed ({type(exc).__name__}: {exc}); resnet only')
            return (rc, rg)
        out = []
        for c_list, r_list in ((cc, rc), (cg, rg)):
            out.append([ViewDets(parts=fuse_parts(c.parts, r.parts), fkp=fuse_fkp(c.fkp, r.fkp), tips=r.tips) for c, r in zip(c_list, r_list)])
        return (out[0], out[1])

    def _set_angles(self, vd: ViewDets, cam: Cam) -> None:
        from .perception_convnext import image_ang
        from .scene import ALL_PARTS, KIT
        for d in vd.parts:
            if getattr(d, 'src', '') == 'convnext' and d.ang is None and (getattr(d, 'ang_k', 0) == 6):
                d.ang = image_ang(d, cam, KIT[ALL_PARTS[d.cls]].get('thickness', 0.0))

    def _goal_wrist(self, gfkp: np.ndarray, f_cur: FixturePose | None, stacked_first: bool) -> tuple[Cam | None, bool, str]:
        legacy = (-0.4, 0.0) if stacked_first else (0.0, -0.4)
        hyps = [('HOME', GOAL_ARM_Q.copy(), 0.0)]
        for dw in legacy:
            q = LEGACY_GOAL_ARM_Q.copy()
            q[5] += dw
            hyps.append(('legacy', q, dw))
        cands = []
        for tag, q, dw in hyps:
            cam = wrist_cam(self.kin, q)
            pose, rms, n = solve_fixture([(cam, gfkp)], f_cur)
            if pose is None or n < 5 or rms > 4.0:
                continue
            if f_cur is None:
                cands.append((rms - 0.5 * n + (0.0 if tag == 'HOME' else 0.25), cam, f'capture pose {tag} w3{dw:+.1f} (no live fixture)'))
                continue
            dxy = math.hypot(pose.x - f_cur.x, pose.y - f_cur.y)
            dyaw = abs(wrap_pi(pose.yaw - f_cur.yaw))
            if dxy < GOAL_AGREE_XY and dyaw < GOAL_AGREE_YAW:
                cands.append((dxy / GOAL_AGREE_XY + dyaw / GOAL_AGREE_YAW, cam, f'capture pose {tag} w3{dw:+.1f}'))
        if cands:
            cands.sort(key=lambda c: c[0])
            return (cands[0][1], True, cands[0][2])
        if f_cur is not None:
            cam, rms, n = pnp_camera(gfkp, f_cur, K_WRIST, 'wrist')
            if cam is not None:
                return (cam, False, f'solvePnP vs live fixture (rms {rms:.2f}px, n {n})')
        return (None, False, 'rejected')

    def full_scene(self, obs: dict) -> SceneEst:
        t0 = time.time()
        self.task_id = str(obs.get('task_id', ''))
        instruction = str(obs.get('instruction', ''))
        cur_f = self._frames(obs, 'images')
        goal_f = self._frames(obs, 'goal')
        cur, goal = self._detect(cur_f, goal_f)
        self.goal_dets = goal
        t_det = time.time() - t0
        wcam = self._cur_wrist(obs)
        f_cur, rms_c, n_c = solve_fixture([(wcam, cur[0].fkp)])
        stacked = False
        try:
            from .lang_order import stacking_hint
            stacked = stacking_hint(instruction)
        except Exception:
            pass
        gcam, g_in_fixture, mode = self._goal_wrist(goal[0].fkp, f_cur, stacked)
        self.goal_wrist_mode = mode
        self.goal_wrist = gcam
        views = [(wcam, cur[0].fkp)]
        if gcam is not None and g_in_fixture:
            views.append((gcam, goal[0].fkp))
        fixture, rms, n = solve_fixture(views, f_cur)
        if fixture is None:
            fixture = FixturePose()
            self.log('[vision] fixture not found; nominal pose')
        self.log(f'[vision] fixture {fixture.x:.4f} {fixture.y:.4f} {math.degrees(fixture.yaw):.2f} deg rms {rms:.2f}px n {n} (live wrist n {n_c} rms {rms_c:.2f}); goal wrist: {mode}')
        for i, name in enumerate(('left', 'right')):
            nominal = side_cam_nominal(name)
            fk_best = np.where((cur[i + 1].fkp[:, 2] >= goal[i + 1].fkp[:, 2])[:, None], cur[i + 1].fkp, goal[i + 1].fkp)
            cam, rms_s, n_s = calibrate_side(nominal, fk_best, fixture)
            self.side[name] = cam
            self.log(f'[vision] {name} PnP rms {rms_s:.2f}px n {n_s} moved {np.linalg.norm(cam.pos - nominal.pos) * 1000:.1f}mm')
        cams = [wcam, self.side['left'], self.side['right']]
        for vd, cam in zip(cur, cams):
            self._set_angles(vd, cam)
        parts = self._lift_all(cur, cams, fixture)
        gcams = [gcam, self.side['left'], self.side['right']]
        gobs: list[GoalObs] = []
        for vd, cam in zip(goal, gcams):
            if cam is None:
                continue
            for d in vd.parts:
                g = classify_goal_det(d, cam, fixture)
                if g is not None:
                    gobs.append(g)
        goals, goal_parts = infer_goals(gobs, parts)
        sc = SceneEst(fixture, parts, goals, [])
        vis_goals = [f'{g.part}->{g.seat or ''}{('/on ' + g.on if g.on else '')}' for g in goals]
        if self.orderer is not None:
            if goals:
                sc.goals = self.orderer.order(instruction, sc)
            else:
                sc.goals = self._text_goals(instruction, sc)
        if not sc.goals:
            sc.goals = self._fallback_goals(obs, parts)
        goal_parts = {g.part for g in sc.goals} | {g.on for g in sc.goals if g.on}
        sc.obstacles = [(p.pos[:2].copy(), footprint(p.part_id)) for n_, p in parts.items() if n_ not in goal_parts]
        self.report = {'detect_ms': round(1000.0 * t_det, 1), 'scene_ms': round(1000.0 * (time.time() - t0), 1), 'goal_wrist': mode, 'visual_goals': vis_goals, 'order': getattr(self.orderer, 'last', {}) if self.orderer is not None else {}}
        self.log('[vision] parts ' + '; '.join((f'{n_}:{p.pose}@{np.round(p.pos, 3).tolist()}' for n_, p in parts.items())))
        self.log('[vision] goals visual [' + ', '.join(vis_goals) + '] -> ordered ' + '; '.join((f'{g.part}->{g.seat or ''}{('/on ' + g.on if g.on else '')}{('/' + g.pose if g.pose else '')}' for g in sc.goals)) + f' ({self.report['detect_ms']} ms detect, {self.report['scene_ms']} ms total)')
        return sc

    def _text_goals(self, instruction: str, sc: SceneEst) -> list[GoalEst]:
        o = self.orderer
        try:
            if getattr(o, 'llm', None) is not None:
                gs = o.llm.select_and_order_goals(instruction, sc)
                if gs:
                    self.log('[vision] goals from text (llm): ' + ', '.join((f'{g.part}->{g.seat}' for g in gs)))
                    return gs
            gs = o.rules.goals_from_text(instruction, sc)
            gs = [g for g in gs if g.part in sc.parts]
            if gs:
                self.log('[vision] goals from text (rules): ' + ', '.join((f'{g.part}->{g.seat}' for g in gs)))
            return gs
        except Exception as exc:
            self.log(f'[vision] text goals failed: {exc}')
            return []

    def _refine_candidate(self, dets: list[Det], part, cam: Cam, scene: SceneEst):
        from .geometry import lift
        from .scene import ALL_PARTS, kind_of
        cls = ALL_PARTS.index(part.part_id)
        best = None
        for d in dets:
            if kind_of(ALL_PARTS[d.cls]) != part.kind:
                continue
            d2 = type(d)(cls, d.score, d.uv, d.tip, d.pose, d.pose_p, d.ang)
            o = lift(d2, cam, scene.fixture, pose_override=part.pose if part.kind != 'washer' else None)
            if o is None:
                continue
            dist = float(np.linalg.norm(o.pos[:2] - part.pos[:2])) + (0.0 if d.cls == cls else 0.01)
            if dist < (0.09 if part.conf < 0.5 else 0.06) and (best is None or dist < best[0]):
                best = (dist, o, None)
        if best is None and part.conf < 0.5:
            same = [d for d in dets if d.cls == cls]
            if len(same) == 1:
                o = lift(same[0], cam, scene.fixture)
                if o is not None and float(np.linalg.norm(o.pos[:2] - part.pos[:2])) < 0.2:
                    pose = o.pose if o.pose in ('lying', 'standing', 'leaning', 'on_edge') else None
                    best = (float(np.linalg.norm(o.pos[:2] - part.pos[:2])), o, pose)
        return best

    def refine(self, obs: dict, scene: SceneEst, name: str) -> SceneEst:
        part = scene.parts.get(name)
        if part is None:
            return scene
        frame = self._frames(obs, 'images', ('wrist',))
        cam = self._cur_wrist(obs)
        vd = self.p.run(frame)[0]
        best = self._refine_candidate(vd.parts, part, cam, scene)
        src = 'resnet'
        if best is None and self.cx is not None:
            try:
                cv, _ = self.cx.run_pairs(frame, self._frames(obs, 'goal', ('wrist',)), ('wrist',))
                self._set_angles(cv[0], cam)
                best = self._refine_candidate(cv[0].parts, part, cam, scene)
                src = 'convnext'
            except Exception as exc:
                self.log(f'[vision] convnext refine failed: {exc}')
        if best is None:
            self.log(f'[vision] refine {name}: not seen in the wrist view by either perceiver; keeping the estimate (conf {part.conf:.1f}); expected uv {np.round(cam.project(part.pos)[0]).astype(int).tolist()}')
            return scene
        dist, o, pose = best
        self.log(f'[vision] refine {name} ({src}): moved {dist * 1000:.1f} mm')
        part.pos, part.axis = (o.pos, o.axis)
        part.conf = max(part.conf, 1.0)
        if pose:
            part.pose = pose
        if part.kind == 'nut' and part.pose == 'lying':
            part.yaw = o.yaw
        return scene

    def inhand(self, obs: dict, scene: SceneEst | None, name: str):
        part = scene.parts.get(name) if scene is not None else None
        if part is None or part.kind != 'washer':
            return None
        from .kinematics import BASE_Z
        frame = self._frames(obs, 'images', ('wrist',))
        cam = self._cur_wrist(obs)
        q = np.asarray(obs['proprio']['joint_pos'], float)
        p_tcp, R_tcp = self.kin.tcp(q)
        p_tcp = p_tcp + np.array([0.0, 0.0, BASE_Z])
        best = self._refine_candidate(self.p.run(frame)[0].parts, part, cam, scene)
        src = 'resnet'
        if best is None and self.cx is not None:
            cv, _ = self.cx.run_pairs(frame, self._frames(obs, 'goal', ('wrist',)), ('wrist',))
            best = self._refine_candidate(cv[0].parts, part, cam, scene)
            src = 'convnext'
        if best is None:
            self.log(f'[vision] inhand {name}: washer not seen between the pads; nominal grasp kept')
            return None
        o = best[1]
        off = o.pos - part.pos
        if float(np.linalg.norm(off[:2])) > 0.015:
            self.log(f'[vision] inhand {name}: implausible slip {np.round(off * 1000, 1).tolist()} mm; nominal kept')
            return None
        rel_p = R_tcp.T @ (o.pos - p_tcp)
        self.log(f'[vision] inhand {name} ({src}): slip {np.round(off[:2] * 1000, 1).tolist()} mm in the grasp')
        part.pos = o.pos.copy()
        return (R_tcp.T.copy(), rel_p)

    def update(self, obs: dict, scene: SceneEst) -> SceneEst:
        cur, _goal = self._detect(self._frames(obs, 'images'), self._frames(obs, 'goal'))
        cams = [self._cur_wrist(obs), self.side['left'], self.side['right']]
        for vd, cam in zip(cur, cams):
            self._set_angles(vd, cam)
        fresh = self._lift_all(cur, cams, scene.fixture)
        return self._match(scene, fresh)
