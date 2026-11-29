"""Standalone UR12e + Robotiq 2F-140 kinematics (no rc_engine import, no mesh files).

Reproduces the judged simulator's kinematic tree (engine/rc_engine/embodiment.py) in the UR
`base_link` frame: the six arm joints, the bracket's tool_mount (Rz(7pi/8) about tool0 +z), the
24.4 mm spacer, the 2F-140 base_mount, the `gripperframe` TCP site, the `forearm_link` origin (elbow,
for the speed limit) and the wrist camera. Arm collision primitives are kept as geoms so planners can
check clearances against the table and the fixture.

World frame of the simulator = base frame raised by BASE_Z (the table top is world z = 0).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

HOME_Q = np.array([-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307])
BASE_Z = 0.187  # base plane above the table top (world z of base_link)
TABLE_Z_BASE = -BASE_Z
MAX_STEP = 0.05  # rad per control step
JOINT_LO = np.array([-6.28319, -6.28319, -2.792526803190927, -6.28319, -6.28319, -6.28319])
JOINT_HI = -JOINT_LO
SPEED_LIMIT = 1.5  # m/s, TCP and elbow
CONTROL_DT = 0.05
TOOL_MOUNT_YAW = 7 * math.pi / 8
GRIPPER_SPACER_M = 0.0244
WRIST_CAMERA_POS = (0.0140, 0.1103, 0.0649)
WRIST_CAMERA_XYAXES = (-1.0, 0.0, 0.0, 0.0, 0.92388, 0.38268)
WRIST_FOVY = 61.1
SIDE_FOVY = 54.9
IMG_W, IMG_H = 640, 360
# Goal pictures are taken at HOME (engine 60b22aca: tabletop.GOAL_ARM_Q = HOME_Q, no wrist turn for stacks).
GOAL_ARM_Q = HOME_Q.copy()
# The capture pose of earlier simulator builds (wrist_3 - 0.4 when a goal stacked parts): a fallback hypothesis.
LEGACY_GOAL_ARM_Q = np.array([-0.5729, -1.8367, 1.9775, -1.9350, -1.1251, 1.8863 - TOOL_MOUNT_YAW])

# Real-arm safety configuration (contestants/SAFETY.md, engine arm_limits.SafetyBox, always on). Any 5 ms substep
# outside it is a protective stop that ends the repetition, so the planner keeps margins inside every limit.
SAFE_J1 = (HOME_Q[0] - math.pi / 2, HOME_Q[0] + math.pi / 2)
SAFE_J3 = (math.radians(-160.0), math.radians(-30.0))
SAFE_PLANES = {"bottom": (2, -0.20, 1), "left": (1, 0.45, -1), "right": (1, -0.60, 1),
               "back": (0, -0.50, 1), "front": (0, 0.95, -1)}
BOX_BODIES = ("shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link",
              "tool0")
SAFE_MARGIN_J = math.radians(3.5)
SAFE_MARGIN_BOX = {"bottom": 0.015, "left": 0.020, "right": 0.020, "back": 0.020, "front": 0.007}
STOP_SPEED = 0.6  # m/s at the flange (tool0 origin), instantaneous: a stop, not scaled
FLANGE_STEP = 0.025  # m of flange travel per 50 ms step (0.50 m/s): headroom for the servo's in-step overshoot

_TM = (math.cos(TOOL_MOUNT_YAW / 2), 0.0, 0.0, math.sin(TOOL_MOUNT_YAW / 2))

_XML = f"""
<mujoco model="ur12e_kin">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.005"/>
  <default>
    <joint armature="0.1"/>
    <geom contype="0" conaffinity="0" density="0" group="3"/>
  </default>
  <worldbody>
    <body name="base_link">
      <body name="base_link_inertia" quat="0 0 0 1">
        <body name="shoulder_link" pos="0 0 0.1807">
          <inertial pos="0.021 -0.027 0" quat="0.988634 -0.000680926 0.148578 -0.0229591" mass="7.369" diaginertia="0.0353866 0.0352903 0.0202532" />
          <joint name="shoulder_pan_joint" axis="0 0 1" range="-6.28319 6.28319"/>
          <geom name="shoulder_collision" type="capsule" size="0.078 0.07"/>
          <body name="upper_arm_link" quat="0.707107 0.707107 0 0">
            <inertial pos="-0.2327 0 0.158" quat="0.500033 0.499784 0.489585 0.510381" mass="13.051" diaginertia="0.77068 0.769758 0.0278114" />
            <joint name="shoulder_lift_joint" axis="0 0 1" range="-6.28319 6.28319"/>
            <geom name="upper_arm_joint_collision" type="capsule" pos="0 0 0.08" size="0.075 0.07"/>
            <geom name="upper_arm_collision" type="capsule" fromto="-0.08 0 0.1762 -0.54 0 0.1762" size="0.065"/>
            <body name="forearm_link" pos="-0.6127 0 0">
              <inertial pos="-0.33155 0 0.068" quat="0.492051 0.507971 0.507346 0.492394" mass="3.989" diaginertia="0.30928 0.306743 0.00985709" />
              <joint name="elbow_joint" axis="0 0 1" range="-2.792526803190927 2.792526803190927"/>
              <geom name="forearm_collision" type="capsule" fromto="-0.08 0 0.04 -0.48 0 0.04" size="0.048"/>
              <body name="wrist_1_link" pos="-0.57155 0 0.17415">
                <inertial pos="0 -0.018 0.007" quat="0.525776 0.850564 -0.0100431 9.45801e-05" mass="2.1" diaginertia="0.00296017 0.00269992 0.00209991" />
                <joint name="wrist_1_joint" axis="0 0 1" range="-6.28319 6.28319"/>
                <geom name="wrist_1_collision" type="capsule" fromto="0 -0.02 0 0 -0.10 0" size="0.045"/>
                <body name="wrist_2_link" pos="0 -0.11985 -2.45816e-11" quat="0.707107 0.707107 0 0">
                  <inertial pos="0 0.018 -0.007" quat="0.525776 0.850564 -0.0100431 9.45801e-05" mass="1.98" diaginertia="0.00296017 0.00269992 0.00209991" />
                  <joint name="wrist_2_joint" axis="0 0 1" range="-6.28319 6.28319"/>
                  <geom name="wrist_2_collision" type="capsule" fromto="0 0.02 0 0 0.08 0" size="0.042"/>
                  <body name="wrist_3_link" pos="0 0.11655 -2.39048e-11" quat="0.707107 -0.707107 0 0">
                    <inertial pos="0 0 -0.026" quat="0.707107 0 0 0.707107" mass="0.615" diaginertia="0.00041 0.0004 0.00034" />
                    <joint name="wrist_3_joint" axis="0 0 1" range="-6.28319 6.28319"/>
                    <geom name="wrist_3_collision" type="cylinder" pos="0 0 -0.025" size="0.045 0.025"/>
                    <body name="flange" quat="0.5 -0.5 -0.5 -0.5">
                      <body name="tool0" quat="0.5 0.5 0.5 0.5">
                        <body name="tool_mount" quat="{_TM[0]} 0 0 {_TM[3]}">
                          <geom name="wrist_mount_puck_collision" type="cylinder" pos="0 0 0.0058" size="0.045 0.0122"/>
                          <geom name="wrist_mount_tube_collision" type="cylinder" fromto="0 0.045 0.0056 0 0.113 0.0056" size="0.011"/>
                          <geom name="wrist_mount_plate_collision" type="box" pos="0 0.12465 0.0136" size="0.045 0.01175 0.019"/>
                          <camera name="wrist" pos="{WRIST_CAMERA_POS[0]} {WRIST_CAMERA_POS[1]} {WRIST_CAMERA_POS[2]}"
                                  xyaxes="{' '.join(str(v) for v in WRIST_CAMERA_XYAXES)}" fovy="{WRIST_FOVY}"/>
                          <body name="gripper_mount" pos="0 0 {GRIPPER_SPACER_M}">
                            <body name="base_mount" pos="0 0 0.007">
                              <!-- Rigid nominal 2F-140 payload for the free-space servo estimate. -->
                              <inertial pos="0 0 .052" mass="1.05" diaginertia=".003 .003 .002"/>
                              <site name="gripperframe" pos="0 0 0.100" quat="0.7071 0 0 -0.7071"/>
                              <!-- gripper envelope for planning: palm housing and the finger span -->
                              <geom name="grip_palm" type="cylinder" pos="0 0 0.045" size="0.045 0.045"/>
                              <geom name="grip_fingers" type="box" pos="0 0 0.115" size="0.085 0.022 0.035"/>
                            </body>
                          </body>
                        </body>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

ARM_COLLIDERS = ("shoulder_collision", "upper_arm_joint_collision", "upper_arm_collision",
                 "forearm_collision", "wrist_1_collision", "wrist_2_collision", "wrist_3_collision")


def build_model() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(_XML)


def intrinsics(fovy_deg: float, w: int = IMG_W, h: int = IMG_H) -> np.ndarray:
    """Pinhole K of a MuJoCo camera (square pixels, principal point at the centre)."""
    f = 0.5 * h / math.tan(math.radians(fovy_deg) / 2)
    return np.array([[f, 0.0, w / 2], [0.0, f, h / 2], [0.0, 0.0, 1.0]])


K_WRIST = intrinsics(WRIST_FOVY)
K_SIDE = intrinsics(SIDE_FOVY)


def mj_cam_to_cv(R_mj: np.ndarray) -> np.ndarray:
    """MuJoCo camera frame (x right, y up, looks along -z) -> OpenCV (x right, y down, looks along +z)."""
    return R_mj @ np.diag([1.0, -1.0, -1.0])


@dataclass
class FK:
    tcp_pos: np.ndarray  # gripperframe, base frame
    tcp_rot: np.ndarray  # columns: x, y (finger opening), z (approach)
    cam_pos: np.ndarray  # wrist camera centre, base frame
    cam_rot_cv: np.ndarray  # camera->base rotation, OpenCV convention
    elbow_pos: np.ndarray


class Kinematics:
    """FK, Jacobians, damped least-squares IK and the simulator's speed-limit scaling."""

    def __init__(self) -> None:
        self.model = build_model()
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.site = m.site("gripperframe").id
        self.elbow = m.body("forearm_link").id
        self.cam = m.camera("wrist").id
        self.geom_ids = {m.geom(i).name: i for i in range(m.ngeom)}
        self._jp = np.zeros((3, m.nv))
        self._jr = np.zeros((3, m.nv))
        self._je = np.zeros((3, m.nv))
        self._box = np.array([m.body(b).id for b in BOX_BODIES])
        self._flange = m.body("tool0").id
        self._wrist_check = np.array([self.geom_ids[n] for n in ("wrist_1_collision","wrist_2_collision","wrist_3_collision","forearm_collision")])
        self._proximal = np.array([self.geom_ids[n] for n in ("shoulder_collision","upper_arm_joint_collision","upper_arm_collision","forearm_collision")])
        self._caps = m.geom_size[self._proximal,:2].copy()
        # Cover fingers at full extension as well as a partly closed grip, in gripperframe coordinates.
        self._grip_points = np.array([[0., y, z] for z in (.035,.090,.135) for y in (-.066,-.026,0.,.026,.066)]
                                     + [[-.125,0.,-.07]])

        lo, hi = JOINT_LO.copy(), JOINT_HI.copy()
        lo[0], hi[0] = SAFE_J1[0] + SAFE_MARGIN_J, SAFE_J1[1] - SAFE_MARGIN_J
        lo[2], hi[2] = SAFE_J3[0] + SAFE_MARGIN_J, SAFE_J3[1] - SAFE_MARGIN_J
        self.safe_lo, self.safe_hi = lo, hi

    # ------------------------------------------------------------------ forward
    def _set(self, q) -> None:
        self.data.qpos[:6] = q
        mujoco.mj_kinematics(self.model, self.data)

    def fk(self, q) -> FK:
        self._set(q)
        mujoco.mj_camlight(self.model, self.data)
        d = self.data
        cam_rot = d.cam_xmat[self.cam].reshape(3, 3).copy()
        return FK(d.site_xpos[self.site].copy(), d.site_xmat[self.site].reshape(3, 3).copy(),
                  d.cam_xpos[self.cam].copy(), mj_cam_to_cv(cam_rot), d.xpos[self.elbow].copy())

    def tcp(self, q) -> tuple[np.ndarray, np.ndarray]:
        self._set(q)
        d = self.data
        return d.site_xpos[self.site].copy(), d.site_xmat[self.site].reshape(3, 3).copy()

    def geom_frames(self, q) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        self._set(q)
        d = self.data
        return {n: (d.geom_xpos[i].copy(), d.geom_xmat[i].reshape(3, 3).copy()) for n, i in self.geom_ids.items()}

    def min_clearance_z(self, q, names=ARM_COLLIDERS) -> tuple[float, str]:
        """Lowest point (base-frame z) over the named collision primitives, and which one."""
        self._set(q)
        m, d = self.model, self.data
        low, who = np.inf, ""
        for n in names:
            i = self.geom_ids[n]
            pos, rot = d.geom_xpos[i], d.geom_xmat[i].reshape(3, 3)
            size = m.geom_size[i]
            t = m.geom_type[i]
            if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
                z = pos[2] - abs(rot[2, 2]) * size[1] - size[0]
            elif t == mujoco.mjtGeom.mjGEOM_CYLINDER:
                z = pos[2] - abs(rot[2, 2]) * size[1] - math.sqrt(max(0.0, 1 - rot[2, 2] ** 2)) * size[0]
            else:  # box
                z = pos[2] - float(np.abs(rot[2, :]) @ size[:3])
            if z < low:
                low, who = float(z), n
        return low, who

    # ------------------------------------------------------------------ real-arm safety box
    def box_points(self, q) -> np.ndarray:
        """The seven UR joint origins the safety box watches, base frame (rows)."""
        self._set(q)
        return self.data.xpos[self._box].copy()

    def self_clearance(self, q):
        self._set(q)
        centre = self.data.site_xpos[self.site]
        origins = self.data.geom_xpos[self._proximal]
        if np.all(np.sum((origins-centre)**2,axis=1) > (.24+self._caps[:,0]+self._caps[:,1])**2):
            return .15
        pts = centre + self._grip_points @ self.data.site_xmat[self.site].reshape(3,3).T
        delta = pts[None,:,:] - origins[:,None,:]
        axes = self.data.geom_xmat[self._proximal].reshape(-1,3,3)[:,:,2]
        axial = np.clip(np.einsum("ijk,ik->ij",delta,axes),-self._caps[:,1,None],self._caps[:,1,None])
        nearest = delta-axial[:,:,None]*axes[:,None,:]
        return float(np.min(np.linalg.norm(nearest,axis=2)-self._caps[:,0,None]-.012))

    def tool0_pose(self, q):
        self._set(q)
        return self.data.xpos[self._flange].copy(), self.data.xmat[self._flange].reshape(3, 3).copy()

    def flange(self, q) -> np.ndarray:
        """Flange (tool0 origin) position, base frame: the point the 0.6 m/s stop watches."""
        self._set(q)
        return self.data.xpos[self._flange].copy()

    def flange_velocity(self, q, velocity):
        """Linear velocity of the tool0 origin from the six revolute joint axes."""
        self._set(q)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_jacBody(self.model, self.data, self._jp, None, self._flange)
        return self._jp @ velocity

    def nominal_mass(self, q):
        """Arm mass matrix with a rigid nominal gripper and motor armatures."""
        self._set(q)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_crb(self.model, self.data)
        mass = np.empty((6, 6))
        for i, column in enumerate(np.eye(6)):
            mujoco.mj_mulM(self.model, self.data, mass[i], column)
        return mass

    def box_margin(self, q, scale: float = 1.0) -> float:
        """Smallest margin (m, joints as rad x 0.2 m) of `q` inside the safety limits after the planning margins
        (times `scale`); negative when a limit or its margin is crossed."""
        out = min(q[0] - SAFE_J1[0], SAFE_J1[1] - q[0], q[2] - SAFE_J3[0], SAFE_J3[1] - q[2]) - scale * SAFE_MARGIN_J
        out *= 0.2
        pts = self.box_points(q)
        for name, (axis, bound, sign) in SAFE_PLANES.items():
            out = min(out, float((sign * (pts[:, axis] - bound)).min()) - scale * SAFE_MARGIN_BOX[name])
        return float(out)

    def safety_violation(self, q, scale: float = 1.0) -> str | None:
        """Which real-arm safety limit `q` crosses with the planning margins (times `scale`), else None."""
        mj = scale * SAFE_MARGIN_J
        if not SAFE_J1[0] + mj <= q[0] <= SAFE_J1[1] - mj:
            return "joint:J1"
        if not SAFE_J3[0] + mj <= q[2] <= SAFE_J3[1] - mj:
            return "joint:J3"
        pts = self.box_points(q)
        for name, (axis, bound, sign) in SAFE_PLANES.items():
            v = pts[:, axis]
            worst = float(v.min() if sign > 0 else v.max())
            if sign * (worst - bound) < scale * SAFE_MARGIN_BOX[name]:
                return "plane:" + name
        return None

    def jac_tcp(self, q) -> tuple[np.ndarray, np.ndarray]:
        self._set(q)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_jacSite(self.model, self.data, self._jp, self._jr, self.site)
        return self._jp[:, :6].copy(), self._jr[:, :6].copy()

    # ------------------------------------------------------------------ speed limit
    def speed_scale(self, target_new, dq) -> float:
        """The simulator's step scale: 1, or the factor that brings the faster of TCP / elbow to 1.5 m/s,
        with position Jacobians at the commanded target (arm_limits.SpeedScaler)."""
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

    # ------------------------------------------------------------------ inverse
    def ik(self, pos, rot=None, q0=None, *, iters: int = 200, tol_p: float = 2e-5, tol_r: float = 2e-4,
           rot_weight: float = 0.3, axis_only: np.ndarray | None = None, damping: float = 1e-3,
           limits: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[np.ndarray, bool]:
        """TCP to `pos` (base frame) with orientation `rot` (3x3, columns x, y, z of gripperframe).

        `axis_only`: constrain only the approach (z) axis to this unit vector (yaw free).
        Returns (q, converged)."""
        q = np.array(HOME_Q if q0 is None else q0, float)
        # J1 and J3 stay inside the real arm's safety ranges (with margins) during the whole solve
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
                return q, True
            Jp, Jr = self.jac_tcp(q)
            if rot is None and axis_only is None:
                J, e = Jp, ep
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
        ok = np.linalg.norm(pos - p) < 1e-3
        if axis_only is not None:
            ok = ok and np.linalg.norm(np.cross(R[:, 2], axis_only)) < 5e-3
        elif rot is not None:
            ok = ok and np.linalg.norm(_rotvec(rot @ R.T)) < 5e-3
        return q, ok


def _rotvec(R: np.ndarray) -> np.ndarray:
    c = (np.trace(R) - 1) / 2
    c = min(1.0, max(-1.0, c))
    ang = math.acos(c)
    if ang < 1e-9:
        return np.zeros(3)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s = math.sin(ang)
    if s < 1e-6:  # near pi
        w = np.sqrt(np.maximum(0.0, (np.diag(R) + 1) / 2))
        i = int(np.argmax(w))
        axis = w.copy()
        for j in range(3):
            if j != i:
                axis[j] = (R[i, j] + R[j, i]) / (4 * w[i]) if w[i] > 1e-9 else 0.0
        axis /= np.linalg.norm(axis)
        return axis * ang
    return v / (2 * s) * ang


def wrap_to(q: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Shift each joint by multiples of 2 pi to be nearest to `ref` (within the ±2 pi limits)."""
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
    """Exact copy of the simulator's commanded joint target: HOME at step 0, then every applied
    (clamped, limit-clipped, speed-scaled) increment."""

    def __init__(self, kin: Kinematics) -> None:
        self.kin = kin
        self.target = HOME_Q.copy()

    def apply(self, values) -> np.ndarray:
        """Apply one joint_delta the way the engine does; returns the increment actually added."""
        start = self.target
        v = np.clip(np.asarray(values, float), -MAX_STEP, MAX_STEP)
        new = np.clip(start + v, JOINT_LO, JOINT_HI)
        dq = new - start
        s = self.kin.speed_scale(new, dq)
        if s < 1.0:
            new = start + s * dq
        self.target = new
        return new - start
