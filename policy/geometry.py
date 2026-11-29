from __future__ import annotations
import json
import math
from dataclasses import dataclass
import numpy as np
from .kinematics import BASE_Z, GOAL_ARM_Q, K_SIDE, K_WRIST, Kinematics
from .perception import POSES, Det, ViewDets
from .scene import ALL_PARTS, BLOCK_TOP, DATA, FIXTURE, KIT, TRAY_FLOOR, FixturePose, GoalEst, PartEst, SceneEst, bolt_dims, fixture_keypoints_local, footprint, footprint_half, kind_of, seats_for, wrap_pi
FKP_LOCAL = np.array(list(fixture_keypoints_local().values()))
LYING_Z = {'bolt_m16x50': 0.01023, 'bolt_m24x70': 0.0155, 'bolt_m30x100': 0.0196}
LYING_AZ = 0.08
SIDE_NOMINAL = json.loads((DATA / 'side_cameras.json').read_text())

@dataclass
class Cam:
    K: np.ndarray
    pos: np.ndarray
    R: np.ndarray
    name: str = ''

    def project(self, P) -> np.ndarray:
        P = np.atleast_2d(np.asarray(P, float))
        pc = (P - self.pos) @ self.R
        z = np.maximum(pc[:, 2], 1e-06)
        return np.stack([self.K[0, 0] * pc[:, 0] / z + self.K[0, 2], self.K[1, 1] * pc[:, 1] / z + self.K[1, 2]], 1)

    def ray(self, uv) -> np.ndarray:
        d = np.array([(uv[0] - self.K[0, 2]) / self.K[0, 0], (uv[1] - self.K[1, 2]) / self.K[1, 1], 1.0])
        d = self.R @ d
        return d / np.linalg.norm(d)

    def on_plane_z(self, uv, z: float) -> np.ndarray | None:
        d = self.ray(uv)
        if abs(d[2]) < 1e-06:
            return None
        t = (z - self.pos[2]) / d[2]
        if t <= 0:
            return None
        return self.pos + t * d

    def on_plane(self, uv, point, normal) -> np.ndarray | None:
        d = self.ray(uv)
        den = float(d @ normal)
        if abs(den) < 1e-06:
            return None
        t = float((point - self.pos) @ normal) / den
        return self.pos + t * d if t > 0 else None

def wrist_cam(kin: Kinematics, q) -> Cam:
    f = kin.fk(q)
    return Cam(K_WRIST, f.cam_pos + np.array([0, 0, BASE_Z]), f.cam_rot_cv, 'wrist')

def side_cam_nominal(name: str) -> Cam:
    c = SIDE_NOMINAL[name]
    x = np.array(c['xyaxes'][:3], float)
    y = np.array(c['xyaxes'][3:], float)
    x /= np.linalg.norm(x)
    y -= y @ x * x
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    R = np.column_stack([x, -y, -z])
    return Cam(K_SIDE, np.array(c['pos'], float) + np.array([0, 0, BASE_Z]), R, name)

def fixture_world_points(pose: FixturePose) -> np.ndarray:
    c, s = (math.cos(pose.yaw), math.sin(pose.yaw))
    x = pose.x + c * FKP_LOCAL[:, 0] - s * FKP_LOCAL[:, 1]
    y = pose.y + s * FKP_LOCAL[:, 0] + c * FKP_LOCAL[:, 1]
    return np.stack([x, y, FKP_LOCAL[:, 2]], 1)

def solve_fixture(views: list[tuple[Cam, np.ndarray]], init: FixturePose | None=None, min_pts: int=4) -> tuple[FixturePose | None, float, int]:
    obs = [(cam, i, f[i, :2], f[i, 2]) for cam, f in views for i in range(len(f)) if f[i, 2] > 0]
    if len(obs) < min_pts:
        return (None, float('inf'), 0)
    init = init or FixturePose()
    best = None
    for dyaw in (0.0, 0.35, -0.35, 0.7, -0.7):
        p = np.array([init.x, init.y, init.yaw + dyaw])
        for _it in range(30):
            r, J, w = _residuals(p, obs)
            a = np.abs(r)
            hw = np.where(a < 6.0, 1.0, 6.0 / np.maximum(a, 1e-09))
            W = w * hw
            A = J.T @ (J * W[:, None]) + 1e-06 * np.eye(3)
            g = J.T @ (W * r)
            dp = -np.linalg.solve(A, g)
            p = p + dp
            if np.linalg.norm(dp[:2]) < 1e-06 and abs(dp[2]) < 1e-06:
                break
        r, _J, w = _residuals(p, obs)
        e = np.sqrt(r[0::2] ** 2 + r[1::2] ** 2)
        inl = e < 8.0
        cost = float(np.sum(np.minimum(e, 12.0) ** 2 * w[0::2]))
        if best is None or cost < best[0]:
            rms = float(np.sqrt(np.mean(e[inl] ** 2))) if inl.any() else float('inf')
            best = (cost, p.copy(), rms, int(inl.sum()))
    _c, p, rms, n = best
    return (FixturePose(float(p[0]), float(p[1]), float(wrap_pi(p[2]))), rms, n)

def _residuals(p, obs):
    pose = FixturePose(p[0], p[1], p[2])
    P = fixture_world_points(pose)
    eps = 1e-06
    rs, Js, ws = ([], [], [])
    for cam, i, uv, s in obs:
        base = cam.project(P[i])[0]
        rs.extend((base - uv).tolist())
        cols = []
        for k in range(3):
            q = p.copy()
            q[k] += eps
            Pk = fixture_world_points(FixturePose(q[0], q[1], q[2]))[i]
            cols.append((cam.project(Pk)[0] - base) / eps)
        Js.append(np.array(cols).T)
        ws.extend([s, s])
    return (np.array(rs), np.vstack(Js), np.array(ws))

def calibrate_side(cam0: Cam, fkp: np.ndarray, pose: FixturePose, min_pts: int=6, max_rms: float=3.0) -> tuple[Cam, float, int]:
    import cv2
    P = fixture_world_points(pose)
    m = fkp[:, 2] > 0.2
    if m.sum() < min_pts:
        return (cam0, float('inf'), int(m.sum()))
    obj = P[m].astype(np.float64)
    img = fkp[m, :2].astype(np.float64)
    Rcw = cam0.R.T
    rvec, _ = cv2.Rodrigues(Rcw)
    tvec = -Rcw @ cam0.pos
    ok, rvec, tvec = cv2.solvePnP(obj, img, cam0.K, None, rvec.copy(), tvec.copy(), useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return (cam0, float('inf'), int(m.sum()))
    Rcw, _ = cv2.Rodrigues(rvec)
    cam = Cam(cam0.K, (-Rcw.T @ tvec).ravel(), Rcw.T, cam0.name)
    e = np.linalg.norm(cam.project(obj) - img, axis=1)
    keep = e < 6.0
    if keep.sum() >= min_pts and keep.sum() < len(keep):
        ok, rvec, tvec = cv2.solvePnP(obj[keep], img[keep], cam0.K, None, rvec, tvec, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
        Rcw, _ = cv2.Rodrigues(rvec)
        cam = Cam(cam0.K, (-Rcw.T @ tvec).ravel(), Rcw.T, cam0.name)
        e = np.linalg.norm(cam.project(obj[keep]) - img[keep], axis=1)
    rms = float(np.sqrt(np.mean(e[e < 6.0] ** 2))) if (e < 6.0).any() else float('inf')
    if rms > max_rms or np.linalg.norm(cam.pos - cam0.pos) > 0.12:
        return (cam0, rms, int(m.sum()))
    return (cam, rms, int(keep.sum()))

@dataclass
class Obs3:
    cls: int
    pose: str
    pos: np.ndarray
    axis: np.ndarray
    yaw: float
    score: float
    view: str
    pose_p: np.ndarray | None = None
    tip3: np.ndarray | None = None
    head3: np.ndarray | None = None
    sigma: float = 0.003

def lift_sigma(cam: Cam, p: np.ndarray, px: float=1.0) -> float:
    v = np.asarray(p, float) - cam.pos
    dist = float(np.linalg.norm(v))
    s = abs(v[2]) / max(dist, 1e-06)
    return px * dist / cam.K[0, 0] / max(s, 0.12)

def lift(det: Det, cam: Cam, fixture: FixturePose | None, pose_override: str | None=None) -> Obs3 | None:
    o = _lift(det, cam, fixture, pose_override)
    if o is not None:
        o.sigma = lift_sigma(cam, o.pos)
    return o

def _lift(det: Det, cam: Cam, fixture: FixturePose | None, pose_override: str | None=None) -> Obs3 | None:
    pid = ALL_PARTS[det.cls]
    kind = kind_of(pid)
    k = KIT[pid]
    pose = pose_override or POSES[det.pose]
    if kind == 'bolt':
        d = bolt_dims(pid)
        if det.tip is None:
            return None
        if pose == 'standing':
            head = cam.on_plane_z(det.uv, 0.5 * d['hh'])
            tip = cam.on_plane_z(det.tip, d['full'])
        elif pose == 'leaning':
            return _lift_leaning(det, cam, fixture, d)
        elif pose == 'lying':
            z0 = LYING_Z.get(pid)
            if z0 is not None:
                head = cam.on_plane_z(det.uv, z0 + LYING_AZ * d['head_x'])
                tip = cam.on_plane_z(det.tip, z0 + LYING_AZ * d['tip_x'])
            else:
                head = cam.on_plane_z(det.uv, 0.5 * d['af'])
                tip = cam.on_plane_z(det.tip, 0.5 * d['d'])
        else:
            return None
        if head is None or tip is None:
            return None
        axis = head - tip
        n = np.linalg.norm(axis)
        if n < 1e-06:
            return None
        axis /= n
        pos = head - axis * d['head_x']
        if abs(n - (d['head_x'] - d['tip_x'])) > 0.035:
            return None
        return Obs3(det.cls, pose, pos, axis, math.atan2(axis[1], axis[0]), det.score, cam.name, det.pose_p, tip, head)
    if kind == 'nut':
        if pose == 'on_edge':
            c = cam.on_plane_z(det.uv, 0.5 * k['across_flats'])
            if c is None:
                return None
            return Obs3(det.cls, pose, c, np.array([1.0, 0, 0]), 0.0, det.score, cam.name, det.pose_p)
        c = cam.on_plane_z(det.uv, 0.5 * k['thickness'])
        if c is None:
            return None
        yaw = 0.0
        if det.ang is not None:
            top = cam.on_plane_z(det.uv, k['thickness'])
            b = cam.on_plane_z(det.uv + 20.0 * np.array([math.cos(det.ang), math.sin(det.ang)]), k['thickness'])
            if top is not None and b is not None:
                yaw = math.atan2(b[1] - top[1], b[0] - top[0])
        return Obs3(det.cls, 'lying', c, np.array([0, 0, 1.0]), yaw, det.score, cam.name, det.pose_p)
    c = cam.on_plane_z(det.uv, 0.5 * k['thickness'])
    if c is None:
        return None
    return Obs3(det.cls, 'lying', c, np.array([0, 0, 1.0]), 0.0, det.score, cam.name, det.pose_p)

def _lift_leaning(det: Det, cam: Cam, fixture: FixturePose | None, d: dict) -> Obs3 | None:
    if fixture is None:
        return None
    (bx0, bx1), (by0, by1) = (np.array(FIXTURE['block']['x']) * 0.001, np.array(FIXTURE['block']['y']) * 0.001)
    head = cam.on_plane_z(det.uv, 0.5 * d['af'] * 0.6)
    if head is None:
        return None
    hl = fixture.to_local(head[:2])
    faces = [(hl[0] - bx1, np.array([1.0, 0.0]), bx1, 0), (bx0 - hl[0], np.array([-1.0, 0.0]), bx0, 0), (hl[1] - by1, np.array([0.0, 1.0]), by1, 1), (by0 - hl[1], np.array([0.0, -1.0]), by0, 1)]
    _dist, n_loc, plane, ax_i = max(faces, key=lambda f: f[0])
    n_w = np.append(fixture.dir_world(n_loc), 0.0)
    pt_loc = np.zeros(2)
    pt_loc[ax_i] = plane
    pt_loc[1 - ax_i] = hl[1 - ax_i]
    face_pt = np.append(fixture.to_world(pt_loc), 0.0) + n_w * (0.45 * d['d'])
    theta = math.radians(30.0)
    tip = head
    for _ in range(3):
        zh = 0.5 * d['hh'] * math.cos(theta) + 0.5 * d['af'] * math.sin(theta)
        head = cam.on_plane_z(det.uv, zh)
        tip = cam.on_plane(det.tip, face_pt, n_w) if det.tip is not None else None
        if head is None or tip is None:
            return None
        v = tip - head
        theta = math.acos(np.clip(v[2] / max(np.linalg.norm(v), 1e-06), -1, 1))
    axis = head - tip
    axis /= np.linalg.norm(axis)
    pos = head - axis * d['head_x']
    return Obs3(det.cls, 'leaning', pos, axis, math.atan2(axis[1], axis[0]), det.score, cam.name, det.pose_p, tip, head)
VIEW_W = {'wrist': 3.0, 'left': 1.0, 'right': 1.0}

def fuse(obs: list[Obs3], radius: float=0.035) -> list[Obs3]:
    out: list[Obs3] = []
    used = [False] * len(obs)
    wgt = [o.score / max(o.sigma, 0.0005) ** 2 for o in obs]
    order = sorted(range(len(obs)), key=lambda i: -wgt[i])
    kinds = [kind_of(ALL_PARTS[o.cls]) for o in obs]
    for i in order:
        if used[i]:
            continue
        group = [i]
        used[i] = True
        for j in order:
            if not used[j] and kinds[j] == kinds[i] and (np.linalg.norm(obs[j].pos[:2] - obs[i].pos[:2]) < radius):
                group.append(j)
                used[j] = True
        cvote: dict[int, float] = {}
        for g in group:
            cvote[obs[g].cls] = cvote.get(obs[g].cls, 0.0) + obs[g].score * math.sqrt(wgt[g] / max(obs[g].score, 1e-06))
        cls = max(cvote, key=cvote.get)
        members = [g for g in group if obs[g].cls == cls] or group
        ws = np.array([wgt[g] for g in members])
        pos = np.sum([obs[g].pos * w for g, w in zip(members, ws)], 0) / ws.sum()
        best = obs[members[int(np.argmax(ws))]]
        votes: dict[str, float] = {}
        for g, w in zip(members, ws):
            votes[obs[g].pose] = votes.get(obs[g].pose, 0.0) + math.sqrt(w)
        pose = max(votes, key=votes.get)
        axs = [obs[g].axis * w for g, w in zip(members, ws) if obs[g].pose == pose]
        axis = best.axis
        if kinds[i] == 'bolt' and axs:
            a = np.sum([x if x @ best.axis >= 0 else -x for x in axs], 0)
            axis = a / np.linalg.norm(a)
        conf = float(sum((obs[g].score for g in members)))
        o = Obs3(cls, pose, pos, axis, best.yaw, conf, best.view, best.pose_p, best.tip3, best.head3, float(1.0 / math.sqrt(ws.sum() / max(conf, 1e-06))))
        out.append(o)
    return out

def to_parts(fused: list[Obs3]) -> dict[str, PartEst]:
    parts = {}
    counts: dict[int, int] = {}
    for o in sorted(fused, key=lambda o: -o.score):
        pid = ALL_PARTS[o.cls]
        i = counts.get(o.cls, 0)
        counts[o.cls] = i + 1
        name = f'{pid}#{i}'
        parts[name] = PartEst(name, pid, o.pose, o.pos.copy(), o.axis.copy(), o.yaw, o.score)
    return parts

def seated_anchor(pid: str, seat, on_pid: str | None=None) -> np.ndarray | None:
    k = KIT[pid]
    kind = k['kind']
    if seat.kind == 'hole_vertical':
        if kind == 'bolt':
            d = bolt_dims(pid)
            if on_pid is not None:
                rest = seat.top_z + KIT[on_pid]['thickness']
            else:
                corner = d['af'] / math.sqrt(3.0)
                sink = float(np.clip(0.5 * seat.diameter + seat.chamfer - corner, 0.0, seat.chamfer))
                rest = seat.top_z - sink
            return np.array([seat.xy[0], seat.xy[1], rest + 0.5 * d['hh']])
        if kind == 'washer':
            return np.array([seat.xy[0], seat.xy[1], seat.top_z + 0.5 * k['thickness']])
        return None
    if seat.kind == 'hex_pocket':
        if kind != 'nut':
            return None
        return np.array([seat.xy[0], seat.xy[1], seat.floor_z + 0.5 * k['thickness']])
    return None

@dataclass
class GoalObs:
    cls: int
    where: str
    pose: str
    xy: np.ndarray
    err_px: float
    score: float
    view: str
    on: str = ''

def classify_goal_det(det: Det, cam: Cam, fixture: FixturePose, gate_px: float=14.0) -> GoalObs | None:
    pid = ALL_PARTS[det.cls]
    kind = kind_of(pid)
    seats = seats_for(fixture)
    best = None
    for sid, seat in seats.items():
        if seat.kind == 'tray':
            continue
        cands = [None]
        if kind == 'bolt' and seat.kind == 'hole_vertical':
            cands = [None, 'washer_m33']
        for on in cands:
            a = seated_anchor(pid, seat, on)
            if a is None:
                continue
            uv = cam.project(a)[0]
            e = float(np.linalg.norm(uv - det.uv))
            if best is None or e < best[0]:
                best = (e, sid, on)
    if best is not None and best[0] < gate_px:
        return GoalObs(det.cls, best[1], POSES[det.pose], np.asarray(seats[best[1]].xy), best[0], det.score, cam.name, 'washer' if best[2] else '')
    tray = seats['tray']
    pose = POSES[det.pose]
    k = KIT[pid]
    if kind == 'bolt':
        d = bolt_dims(pid)
        z = TRAY_FLOOR + (0.5 * d['hh'] if pose == 'standing' else 0.5 * d['af'])
    else:
        z = TRAY_FLOOR + 0.5 * k['thickness']
    p = cam.on_plane_z(det.uv, z)
    if p is not None:
        u, v = (tray.xy, None)
        loc = fixture.to_local(p[:2]) - fixture.to_local(tray.xy)
        if abs(loc[0]) < tray.half[0] + 0.01 and abs(loc[1]) < tray.half[1] + 0.01:
            return GoalObs(det.cls, 'tray', pose, p[:2], 0.0, det.score, cam.name)
    if kind == 'bolt':
        d = bolt_dims(pid)
        z = 0.5 * d['hh'] if pose == 'standing' else 0.5 * d['af']
    else:
        z = 0.5 * k['thickness']
    p = cam.on_plane_z(det.uv, z)
    if p is None:
        return None
    return GoalObs(det.cls, 'table', pose, p[:2], 0.0, det.score, cam.name)

def infer_goals(goal_obs: list[GoalObs], parts: dict[str, PartEst]) -> tuple[list[GoalEst], list[str]]:
    votes: dict[tuple[int, str], list[GoalObs]] = {}
    for g in goal_obs:
        votes.setdefault((g.cls, g.where), []).append(g)
    seated = []
    for (cls, where), gs in votes.items():
        if where == 'table':
            continue
        w = sum((g.score * VIEW_W.get(g.view, 1.0) for g in gs))
        if w < 0.6:
            continue
        poses = {}
        for g in gs:
            poses[g.pose] = poses.get(g.pose, 0.0) + g.score
        on = max((g.on for g in gs), key=lambda o: sum((1 for g in gs if g.on == o)))
        seated.append((cls, where, max(poses, key=poses.get), on, w, gs))
    by_seat: dict[str, tuple] = {}
    for s in seated:
        if s[1] == 'tray':
            continue
        if s[1] not in by_seat or s[4] > by_seat[s[1]][4]:
            by_seat.setdefault(s[1], s)
            if s[4] > by_seat[s[1]][4]:
                by_seat[s[1]] = s
    final = [s for s in seated if s[1] == 'tray'] + list(by_seat.values())
    goals: list[GoalEst] = []
    taken: set[str] = set()
    static_table = [g for g in goal_obs if g.where == 'table']
    for cls, where, pose, on, w, gs in sorted(final, key=lambda s: 0 if kind_of(ALL_PARTS[s[0]]) == 'washer' else 1):
        pid = ALL_PARTS[cls]
        cands = [p for n, p in parts.items() if p.part_id == pid and n not in taken]
        if not cands:
            continue

        def moved(p):
            same = [g for g in static_table if g.cls == cls and np.linalg.norm(g.xy - p.pos[:2]) < 0.04]
            return 0 if same else 1
        cands.sort(key=lambda p: (-moved(p), -p.conf))
        part = cands[0]
        taken.add(part.name)
        g = GoalEst(part.name, where)
        if where == 'tray' and kind_of(pid) == 'bolt' and (pose == 'standing'):
            g.pose = 'standing'
        if kind_of(pid) == 'bolt' and where != 'tray':
            wash = [x for x in goals if x.seat == where and kind_of(parts[x.part].part_id) == 'washer']
            if wash:
                g.on = wash[0].part
        goals.append(g)
    table_obs = [g for g in goal_obs if g.where == 'table']

    def static(p: PartEst) -> bool:
        return any((kind_of(ALL_PARTS[g.cls]) == p.kind and np.linalg.norm(g.xy - p.pos[:2]) < 0.035 for g in table_obs))
    for n, p in sorted(parts.items(), key=lambda kv: -kv[1].conf):
        if n in taken or p.part_id != 'washer_m33' or static(p):
            continue
        bolt_goal = next((g for g in goals if g.seat.startswith('bore') and kind_of(parts[g.part].part_id) == 'bolt' and (not g.on)), None)
        if bolt_goal is not None:
            goals.insert(0, GoalEst(n, bolt_goal.seat))
            bolt_goal.on = n
            taken.add(n)
            continue
        standing = [m for m, q in parts.items() if q.kind == 'bolt' and q.pose == 'standing' and (m not in taken)]
        if standing and (not any((g.on == standing[0] for g in goals))):
            goals.append(GoalEst(n, '', standing[0]))
            taken.add(n)
            taken.add(standing[0])
    for gobs in goal_obs:
        if gobs.where != 'table' or kind_of(ALL_PARTS[gobs.cls]) != 'washer' or gobs.cls != ALL_PARTS.index('washer_m33'):
            continue
        for n, p in parts.items():
            if p.kind == 'bolt' and p.pose == 'standing' and (np.linalg.norm(p.pos[:2] - gobs.xy) < 0.035):
                ws = [x for x in parts.values() if x.part_id == 'washer_m33' and x.name not in taken and (np.linalg.norm(x.pos[:2] - gobs.xy) > 0.05)]
                if ws and (not any((gg.on == n for gg in goals))):
                    taken.add(ws[0].name)
                    goals.append(GoalEst(ws[0].name, '', n))
    return (goals, sorted(taken))
