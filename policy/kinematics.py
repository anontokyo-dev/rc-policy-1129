from __future__ import annotations
import math
from dataclasses import dataclass
import mujoco
import numpy as np
HOME_Q = np.array([-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307])
BASE_Z = 0.187
TABLE_Z_BASE = -BASE_Z
MAX_STEP = 0.05
JOINT_LO = np.array([-6.28319, -6.28319, -2.792526803190927, -6.28319, -6.28319, -6.28319])
JOINT_HI = -JOINT_LO
SPEED_LIMIT = 1.5
CONTROL_DT = 0.05
TOOL_MOUNT_YAW = 7 * math.pi / 8
GRIPPER_SPACER_M = 0.0244
WRIST_CAMERA_POS = (0.014, 0.1103, 0.0649)
WRIST_CAMERA_XYAXES = (-1.0, 0.0, 0.0, 0.0, 0.92388, 0.38268)
WRIST_FOVY = 61.1
SIDE_FOVY = 54.9
IMG_W, IMG_H = (640, 360)
GOAL_ARM_Q = HOME_Q.copy()
LEGACY_GOAL_ARM_Q = np.array([-0.5729, -1.8367, 1.9775, -1.935, -1.1251, 1.8863 - TOOL_MOUNT_YAW])
SAFE_J1 = (HOME_Q[0] - math.pi / 2, HOME_Q[0] + math.pi / 2)
SAFE_J3 = (math.radians(-160.0), math.radians(-30.0))
SAFE_PLANES = {'bottom': (2, -0.2, 1), 'left': (1, 0.45, -1), 'right': (1, -0.6, 1), 'back': (0, -0.5, 1), 'front': (0, 0.95, -1)}
BOX_BODIES = ('shoulder_link', 'upper_arm_link', 'forearm_link', 'wrist_1_link', 'wrist_2_link', 'wrist_3_link', 'tool0')
SAFE_MARGIN_J = math.radians(3.5)
SAFE_MARGIN_BOX = {'bottom': 0.015, 'left': 0.02, 'right': 0.02, 'back': 0.02, 'front': 0.02}
STOP_SPEED = 0.6
FLANGE_STEP = 0.0175
_TM = (math.cos(TOOL_MOUNT_YAW / 2), 0.0, 0.0, math.sin(TOOL_MOUNT_YAW / 2))
_XML = f'\n<mujoco model="ur12e_kin">\n  <compiler angle="radian" autolimits="true"/>\n  <option timestep="0.005"/>\n  <default>\n    <geom contype="0" conaffinity="0" density="0" group="3"/>\n  </default>\n  <worldbody>\n    <body name="base_link">\n      <body name="base_link_inertia" quat="0 0 0 1">\n        <body name="shoulder_link" pos="0 0 0.1807">\n          <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>\n          <joint name="shoulder_pan_joint" axis="0 0 1" range="-6.28319 6.28319"/>\n          <geom name="shoulder_collision" type="capsule" size="0.078 0.07"/>\n          <body name="upper_arm_link" quat="0.707107 0.707107 0 0">\n            <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>\n            <joint name="shoulder_lift_joint" axis="0 0 1" range="-6.28319 6.28319"/>\n            <geom name="upper_arm_joint_collision" type="capsule" pos="0 0 0.08" size="0.075 0.07"/>\n            <geom name="upper_arm_collision" type="capsule" fromto="-0.08 0 0.1762 -0.54 0 0.1762" size="0.065"/>\n            <body name="forearm_link" pos="-0.6127 0 0">\n              <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>\n              <joint name="elbow_joint" axis="0 0 1" range="-2.792526803190927 2.792526803190927"/>\n              <geom name="forearm_collision" type="capsule" fromto="-0.08 0 0.04 -0.48 0 0.04" size="0.048"/>\n              <body name="wrist_1_link" pos="-0.57155 0 0.17415">\n                <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>\n                <joint name="wrist_1_joint" axis="0 0 1" range="-6.28319 6.28319"/>\n                <geom name="wrist_1_collision" type="capsule" fromto="0 -0.02 0 0 -0.10 0" size="0.045"/>\n                <body name="wrist_2_link" pos="0 -0.11985 -2.45816e-11" quat="0.707107 0.707107 0 0">\n                  <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>\n                  <joint name="wrist_2_joint" axis="0 0 1" range="-6.28319 6.28319"/>\n                  <geom name="wrist_2_collision" type="capsule" fromto="0 0.02 0 0 0.08 0" size="0.042"/>\n                  <body name="wrist_3_link" pos="0 0.11655 -2.39048e-11" quat="0.707107 -0.707107 0 0">\n                    <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>\n                    <joint name="wrist_3_joint" axis="0 0 1" range="-6.28319 6.28319"/>\n                    <geom name="wrist_3_collision" type="cylinder" pos="0 0 -0.025" size="0.045 0.025"/>\n                    <body name="flange" quat="0.5 -0.5 -0.5 -0.5">\n                      <body name="tool0" quat="0.5 0.5 0.5 0.5">\n                        <body name="tool_mount" quat="{_TM[0]} 0 0 {_TM[3]}">\n                          <geom name="wrist_mount_puck_collision" type="cylinder" pos="0 0 0.0058" size="0.045 0.0122"/>\n                          <geom name="wrist_mount_tube_collision" type="cylinder" fromto="0 0.045 0.0056 0 0.113 0.0056" size="0.011"/>\n                          <geom name="wrist_mount_plate_collision" type="box" pos="0 0.12465 0.0136" size="0.045 0.01175 0.019"/>\n                          <camera name="wrist" pos="{WRIST_CAMERA_POS[0]} {WRIST_CAMERA_POS[1]} {WRIST_CAMERA_POS[2]}"\n                                  xyaxes="{' '.join((str(v) for v in WRIST_CAMERA_XYAXES))}" fovy="{WRIST_FOVY}"/>\n                          <body name="gripper_mount" pos="0 0 {GRIPPER_SPACER_M}">\n                            <body name="base_mount" pos="0 0 0.007">\n                              <site name="gripperframe" pos="0 0 0.100" quat="0.7071 0 0 -0.7071"/>\n                              <!-- gripper envelope for planning: palm housing and the finger span -->\n                              <geom name="grip_palm" type="cylinder" pos="0 0 0.045" size="0.045 0.045"/>\n                              <geom name="grip_fingers" type="box" pos="0 0 0.115" size="0.085 0.022 0.035"/>\n                            </body>\n                          </body>\n                        </body>\n                      </body>\n                    </body>\n                  </body>\n                </body>\n              </body>\n            </body>\n          </body>\n        </body>\n      </body>\n    </body>\n  </worldbody>\n</mujoco>\n'
ARM_COLLIDERS = ('shoulder_collision', 'upper_arm_joint_collision', 'upper_arm_collision', 'forearm_collision', 'wrist_1_collision', 'wrist_2_collision', 'wrist_3_collision')

def build_model() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(_XML)

def intrinsics(fovy_deg: float, w: int=IMG_W, h: int=IMG_H) -> np.ndarray:
    f = 0.5 * h / math.tan(math.radians(fovy_deg) / 2)
    return np.array([[f, 0.0, w / 2], [0.0, f, h / 2], [0.0, 0.0, 1.0]])
K_WRIST = intrinsics(WRIST_FOVY)
K_SIDE = intrinsics(SIDE_FOVY)

def mj_cam_to_cv(R_mj: np.ndarray) -> np.ndarray:
    return R_mj @ np.diag([1.0, -1.0, -1.0])

@dataclass
class FK:
    tcp_pos: np.ndarray
    tcp_rot: np.ndarray
    cam_pos: np.ndarray
    cam_rot_cv: np.ndarray
    elbow_pos: np.ndarray

class Kinematics:

    def __init__(self) -> None:
        self.model = build_model()
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.site = m.site('gripperframe').id
        self.elbow = m.body('forearm_link').id
        self.cam = m.camera('wrist').id
        self.geom_ids = {m.geom(i).name: i for i in range(m.ngeom)}
        self._jp = np.zeros((3, m.nv))
        self._jr = np.zeros((3, m.nv))
        self._je = np.zeros((3, m.nv))
        self._box = np.array([m.body(b).id for b in BOX_BODIES])
        self._flange = m.body('tool0').id
        lo, hi = (JOINT_LO.copy(), JOINT_HI.copy())
        lo[0], hi[0] = (SAFE_J1[0] + SAFE_MARGIN_J, SAFE_J1[1] - SAFE_MARGIN_J)
        lo[2], hi[2] = (SAFE_J3[0] + SAFE_MARGIN_J, SAFE_J3[1] - SAFE_MARGIN_J)
        self.safe_lo, self.safe_hi = (lo, hi)

    def _set(self, q) -> None:
        self.data.qpos[:6] = q
        mujoco.mj_kinematics(self.model, self.data)

    def fk(self, q) -> FK:
        self._set(q)
        mujoco.mj_camlight(self.model, self.data)
        d = self.data
        cam_rot = d.cam_xmat[self.cam].reshape(3, 3).copy()
        return FK(d.site_xpos[self.site].copy(), d.site_xmat[self.site].reshape(3, 3).copy(), d.cam_xpos[self.cam].copy(), mj_cam_to_cv(cam_rot), d.xpos[self.elbow].copy())

    def tcp(self, q) -> tuple[np.ndarray, np.ndarray]:
        self._set(q)
        d = self.data
        return (d.site_xpos[self.site].copy(), d.site_xmat[self.site].reshape(3, 3).copy())

    def geom_frames(self, q) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        self._set(q)
        d = self.data
        return {n: (d.geom_xpos[i].copy(), d.geom_xmat[i].reshape(3, 3).copy()) for n, i in self.geom_ids.items()}

    def min_clearance_z(self, q, names=ARM_COLLIDERS) -> tuple[float, str]:
        self._set(q)
        m, d = (self.model, self.data)
        low, who = (np.inf, '')
        for n in names:
            i = self.geom_ids[n]
            pos, rot = (d.geom_xpos[i], d.geom_xmat[i].reshape(3, 3))
            size = m.geom_size[i]
            t = m.geom_type[i]
            if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
                z = pos[2] - abs(rot[2, 2]) * size[1] - size[0]
            elif t == mujoco.mjtGeom.mjGEOM_CYLINDER:
                z = pos[2] - abs(rot[2, 2]) * size[1] - math.sqrt(max(0.0, 1 - rot[2, 2] ** 2)) * size[0]
            else:
                z = pos[2] - float(np.abs(rot[2, :]) @ size[:3])
            if z < low:
                low, who = (float(z), n)
        return (low, who)

    def box_points(self, q) -> np.ndarray:
        self._set(q)
        return self.data.xpos[self._box].copy()

    def flange(self, q) -> np.ndarray:
        self._set(q)
        return self.data.xpos[self._flange].copy()

    def box_margin(self, q, scale: float=1.0) -> float:
        out = min(q[0] - SAFE_J1[0], SAFE_J1[1] - q[0], q[2] - SAFE_J3[0], SAFE_J3[1] - q[2]) - scale * SAFE_MARGIN_J
        out *= 0.2
        pts = self.box_points(q)
        for name, (axis, bound, sign) in SAFE_PLANES.items():
            out = min(out, float((sign * (pts[:, axis] - bound)).min()) - scale * SAFE_MARGIN_BOX[name])
        return float(out)

    def safety_violation(self, q, scale: float=1.0) -> str | None:
        mj = scale * SAFE_MARGIN_J
        if not SAFE_J1[0] + mj <= q[0] <= SAFE_J1[1] - mj:
            return 'joint:J1'
        if not SAFE_J3[0] + mj <= q[2] <= SAFE_J3[1] - mj:
            return 'joint:J3'
        pts = self.box_points(q)
        for name, (axis, bound, sign) in SAFE_PLANES.items():
            v = pts[:, axis]
            worst = float(v.min() if sign > 0 else v.max())
            if sign * (worst - bound) < scale * SAFE_MARGIN_BOX[name]:
                return 'plane:' + name
        return None

    def jac_tcp(self, q) -> tuple[np.ndarray, np.ndarray]:
        self._set(q)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_jacSite(self.model, self.data, self._jp, self._jr, self.site)
        return (self._jp[:, :6].copy(), self._jr[:, :6].copy())

    def speed_scale(self, target_new, dq) -> float:
        self._set(target_new)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_jacSite(self.model, self.data, self._jp, None, self.site)
        mujoco.mj_jacBody(self.model, self.data, self._je, None, self.elbow)
        dq = np.asarray(dq, float)
        tcp = float(np.linalg.norm(self._jp[:, :6] @ dq)) / CONTROL_DT
        elbow = float(np.linalg.norm(self._je[:, :6] @ dq)) / CONTROL_DT
        if tcp <= SPEED_LIMIT and elbow <= SPEED_LIMIT:
            return 1.0
        return 1.0 / max(tcp / SPEED_LIMIT, elbow / SPEED_LIMIT)

    def ik(self, pos, rot=None, q0=None, *, iters: int=200, tol_p: float=2e-05, tol_r: float=0.0002, rot_weight: float=0.3, axis_only: np.ndarray | None=None, damping: float=0.001, limits: tuple[np.ndarray, np.ndarray] | None=None) -> tuple[np.ndarray, bool]:
        q = np.array(HOME_Q if q0 is None else q0, float)
        lo, hi = limits if limits is not None else (self.safe_lo, self.safe_hi)
        q = np.clip(q, lo, hi)
        pos = np.asarray(pos, float)
        for _ in range(iters):
            p, R = self.tcp(q)
            ep = pos - p
            if axis_only is not None:
                z = R[:, 2]
                er = np.cross(z, axis_only)
            elif rot is not None:
                Re = rot @ R.T
                er = _rotvec(Re)
            else:
                er = np.zeros(3)
            if np.linalg.norm(ep) < tol_p and np.linalg.norm(er) < tol_r:
                return (q, True)
            Jp, Jr = self.jac_tcp(q)
            if rot is None and axis_only is None:
                J, e = (Jp, ep)
            else:
                J = np.vstack([Jp, rot_weight * Jr])
                e = np.concatenate([ep, rot_weight * er])
            JJt = J @ J.T + damping * np.eye(J.shape[0])
            dq = J.T @ np.linalg.solve(JJt, e)
            n = np.linalg.norm(dq)
            if n > 0.4:
                dq *= 0.4 / n
            q = np.clip(q + dq, lo, hi)
        p, R = self.tcp(q)
        ok = np.linalg.norm(pos - p) < 0.001
        if axis_only is not None:
            ok = ok and np.linalg.norm(np.cross(R[:, 2], axis_only)) < 0.005
        elif rot is not None:
            ok = ok and np.linalg.norm(_rotvec(rot @ R.T)) < 0.005
        return (q, ok)

def _rotvec(R: np.ndarray) -> np.ndarray:
    c = (np.trace(R) - 1) / 2
    c = min(1.0, max(-1.0, c))
    ang = math.acos(c)
    if ang < 1e-09:
        return np.zeros(3)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s = math.sin(ang)
    if s < 1e-06:
        w = np.sqrt(np.maximum(0.0, (np.diag(R) + 1) / 2))
        i = int(np.argmax(w))
        axis = w.copy()
        for j in range(3):
            if j != i:
                axis[j] = (R[i, j] + R[j, i]) / (4 * w[i]) if w[i] > 1e-09 else 0.0
        axis /= np.linalg.norm(axis)
        return axis * ang
    return v / (2 * s) * ang

def wrap_to(q: np.ndarray, ref: np.ndarray) -> np.ndarray:
    q = np.array(q, float)
    for i in range(6):
        if i == 2:
            continue
        while q[i] - ref[i] > math.pi and q[i] - 2 * math.pi >= JOINT_LO[i]:
            q[i] -= 2 * math.pi
        while ref[i] - q[i] > math.pi and q[i] + 2 * math.pi <= JOINT_HI[i]:
            q[i] += 2 * math.pi
    return q

class TargetTracker:

    def __init__(self, kin: Kinematics) -> None:
        self.kin = kin
        self.target = HOME_Q.copy()

    def apply(self, values) -> np.ndarray:
        start = self.target
        v = np.clip(np.asarray(values, float), -MAX_STEP, MAX_STEP)
        new = np.clip(start + v, JOINT_LO, JOINT_HI)
        dq = new - start
        s = self.kin.speed_scale(new, dq)
        if s < 1.0:
            new = start + s * dq
        self.target = new
        return new - start
