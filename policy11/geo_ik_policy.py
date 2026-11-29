"""GeoIKPolicy: two keypoint perceivers (ResNet-34 FPN + ConvNeXt-T goal-diff) + fixture / camera self-calibration
+ instruction grounding and ordering (spatial and temporal rules) + IK planner, served as a Policy class.

act() returns an action_chunk of up to 16 joint_delta actions planned as exact joint targets; the commanded
target is tracked exactly (HOME at step 0, each applied increment after the simulator's clamps and speed
scaling). Responses are memoised per (episode_id, step).
"""
from __future__ import annotations

import faulthandler
import os
for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    try:
        _limit = int(os.environ.get(_variable, "1"))
    except ValueError:
        _limit = 1
    os.environ[_variable] = str(max(1, min(4, _limit)))
import threading
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

try:
    from rc_sdk.policy import Policy
except ImportError:  # local tools without rc_sdk
    class Policy:  # type: ignore[no-redef]
        pass

from .kinematics import HOME_Q, MAX_STEP, Kinematics, TargetTracker


def weights_dir() -> Path:
    return Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights") / "b3"


def _log(*a) -> None:
    if os.environ.get("RC_POLICY_QUIET") != "1":
        print(*a, flush=True)


class GeoIKPolicy(Policy):
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.fault_count = 0
        self.kin: Kinematics | None = None
        self.perceiver = None
        self.convnext = None
        self.orderer = None
        self.ep: str | None = None
        self.cache: dict[tuple[str, int], dict] = {}

    # ------------------------------------------------------------------ load
    def load(self) -> None:
        import json
        import cv2
        import torch
        faulthandler.enable()
        threads = int(os.environ["OMP_NUM_THREADS"])
        torch.set_num_threads(threads)
        try:
            torch.set_num_interop_threads(min(4, torch.get_num_interop_threads()))
        except RuntimeError:
            if torch.get_num_interop_threads() > 4:
                raise
        cv2.setNumThreads(threads)
        from .instruction import InstructionOrderer
        from .perception import Perceiver
        from .perception_convnext import load_convnext
        wd = weights_dir()
        cfg = json.loads((wd / "config.json").read_text()) if (wd / "config.json").is_file() else {}
        rfile = cfg.get("file", "perception.safetensors")
        if not (wd / rfile).is_file():
            raise RuntimeError(f"{wd}/{rfile} is missing")
        t0 = time.time()
        self.kin = Kinematics()
        self.perceiver = Perceiver(wd)
        self.convnext = load_convnext(wd, cfg.get("convnext"))
        if self.convnext is None:
            raise RuntimeError("Missing goal-difference checkpoint")
        self.orderer = InstructionOrderer(wd, log=_log).load()
        _log(f"[geo_ik] loaded both vision models on {self.perceiver.device} in {time.time()-t0:.2f}s")
    # ------------------------------------------------------------------ episode state
    def _new_episode(self, ep: str) -> None:
        from .planner import Executor
        from .vision_perceiver import UnifiedPerceiver
        self.ep = ep
        self.cache = {}
        self.tracker = TargetTracker(self.kin)
        self.vision = UnifiedPerceiver(self.perceiver, self.kin, convnext=self.convnext, orderer=self.orderer,
                                       log=_log)
        self.executor = Executor(self.kin, self.vision, log=_log)
        self.expected_step = 0
        self.last_gripper = 1.0
        self.real_robot_mode = False
        self.previous_measured = None
        self.still_steps = 0
        self.fault_count = 0
        self.contact_hold = None
        self.servo_filtered = HOME_Q.copy()
        self.deferred_steps = []
        self.contact_recoveries = 0
        self.contact_fault = False
        self.last_chunk_start_target = HOME_Q.copy()
        self.last_chunk_len = 0
        self.t_act = 0.0

    def _safe_dq(self, target, step):
        dq = np.clip(step.q - target, -MAX_STEP, MAX_STEP)
        if not np.isfinite(dq).all() or not np.any(dq):
            return np.zeros(6)
        budget = self.executor.travel_budget(step.tag)
        start = self.kin.flange(target)
        for _ in range(7):
            mid, end = target + .5*dq, target + dq
            positions = [start, *(self.kin.flange(target + k*.1*dq) for k in range(1, 11))]
            segment = np.diff(positions, axis=0)
            max_substep = float(np.sqrt(np.max(np.einsum("ij,ij->i", segment, segment))))
            if 10*max_substep > budget + 1e-8:
                dq *= .999 * budget / (10*max_substep)
                continue
            if self.kin.safety_violation(mid, 0.) is None and self.kin.safety_violation(end, 0.) is None:
                if self.kin.self_clearance(end) < .004 and self.kin.self_clearance(end) < self.kin.self_clearance(target):
                    dq *= .5
                    continue
                return dq
            dq *= .5
        return np.zeros(6)

    # ------------------------------------------------------------------ act
    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        key = (str(obs["episode_id"]), int(obs["step"]))
        with self.lock:
            if key in self.cache:
                return self.cache[key]
            t0 = time.time()
            if key[0] != self.ep or key[1] == 0:
                self._new_episode(key[0])
            step = key[1]
            if step != self.expected_step:
                start = self.expected_step - self.last_chunk_len
                previous = self.cache.get((self.ep, start))
                if previous is not None and start < step < self.expected_step:
                    suffix = previous.get("actions", [previous])[step - start:]
                    reply = suffix[0] if len(suffix) == 1 else {"type": "action_chunk", "actions": suffix}
                    self.cache[key] = reply
                    return reply
                self.fault_count += 1
                return {"type": "joint_delta", "values": [0.0] * 6, "gripper": self.last_gripper}
            try:
                from .motion import Step
                measured = np.asarray(obs["proprio"]["joint_pos"], float)
                vel = np.asarray(obs["proprio"]["joint_vel"], float)
                if measured.shape != (6,) or vel.shape != (6,) or not (np.isfinite(measured).all() and np.isfinite(vel).all()):
                    raise ValueError("Invalid arm encoder observation")
                if step == 0:
                    self.vision.identify_mount(obs, measured)
                    self.real_robot_mode = self.vision.real_robot_mode
                    if self.real_robot_mode:
                        self.tracker.target = measured.copy()
                        self.servo_filtered = measured.copy()
                if self.real_robot_mode:
                    quiet = (self.previous_measured is not None and
                             np.max(np.abs(measured - self.previous_measured)) < .002)
                    self.still_steps = self.still_steps + 1 if quiet else 0
                    self.previous_measured = measured.copy()
                error = self.tracker.target - measured
                # A wedged wrist can accumulate a large position-servo error during a chunk.
                # Unload that spring before resuming a trajectory, using the actual commanded target.
                blocked = np.max(np.abs(error)) > .22 and np.max(np.abs(error - .06*vel)) > .16
                residual = error - .05*vel
                if self.contact_hold is None and (blocked or (np.max(np.abs(residual))>.041 and np.max(np.abs(error))>.051)):
                    self.contact_hold = measured.copy()
                if self.contact_hold is not None:
                    self.deferred_steps = []
                    back=np.clip(self.contact_hold-self.tracker.target,-.009,.009)
                    chunk=[Step(self.tracker.target+back,self.last_gripper,"unload")]
                    if (not self.contact_fault and self.contact_recoveries < 2 and step < 1100
                            and np.max(np.abs(error)) < .006 and np.max(np.abs(vel)) < .025
                            and (not self.real_robot_mode or self.still_steps >= 2)):
                        self.contact_recoveries += 1
                        if self.executor.contact_retreat(measured, self.last_gripper, obs):
                            # Send the synchronization delta through the normal actuator
                            # path so the target on the runner and our copy stay identical.
                            chunk = [Step(measured.copy(), self.last_gripper, "unload")]
                            self.contact_hold = None
                elif self.deferred_steps:
                    chunk, self.deferred_steps = self.deferred_steps, []
                else:
                    close = self.kin.self_clearance(measured) < .085
                    standing_carry = self.executor.held_part and any(g.pose == "standing" for g in self.executor.order)
                    near=False
                    if self.executor.scene is not None:
                        p,_=self.executor.tcp_world(measured)
                        fx=self.executor.scene.fixture
                        near=p[2]<.32 and np.linalg.norm(p[:2]-[fx.x,fx.y])<.24
                    if self.real_robot_mode and self.executor.requires_observation() and self.still_steps < 2:
                        chunk = [Step(self.tracker.target.copy(), self.last_gripper, "camera_settle")]
                    else:
                        length = 1 if self.real_robot_mode else 2 if near or standing_carry else 3 if close else 16
                        chunk = self.executor.next_chunk(obs, self.tracker.target, max_len=length)
            except Exception:
                self.fault_count += 1
                _log("[geo_ik] planner error:\n" + traceback.format_exc())
                self.contact_hold=self.tracker.target.copy()
                self.contact_fault = True
                from .motion import Step
                chunk=[Step(self.contact_hold.copy(),self.last_gripper,"fault_hold")]
            self.last_chunk_start_target = self.tracker.target.copy()
            from .motion import ServoLookahead, _FILTER_RETAIN
            predictor = None
            if self.contact_hold is None and not self.contact_fault:
                predictor = ServoLookahead(self.kin, measured, vel, self.servo_filtered, hardware=self.real_robot_mode)
            actions = []
            for index, st in enumerate(chunk):
                delta = self._safe_dq(self.tracker.target, st)
                slowed = False
                if predictor is not None:
                    try:
                        delta, slowed = predictor.guard(self.tracker.target, delta)
                    except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError):
                        self.fault_count += 1
                        _log("[geo_ik] servo estimate failed, holding for fresh encoders")
                        delta, slowed = np.zeros(6), True
                self.tracker.apply(delta)
                self.servo_filtered = _FILTER_RETAIN * self.servo_filtered + (1. - _FILTER_RETAIN) * self.tracker.target
                actions.append({"type": "joint_delta", "values": [float(v) for v in delta],
                                "gripper": float(np.clip(st.grip, 0.0, 1.0))})
                if slowed:
                    # Resume the same absolute waypoint from fresh encoders. In
                    # particular a following grip/release must not overtake it.
                    self.deferred_steps = chunk[index:]
                    break
            if not actions:
                g = self.last_gripper
                actions = [{"type": "joint_delta", "values": [0.0] * 6, "gripper": float(np.clip(g, 0, 1))}]
                self.tracker.apply(np.zeros(6))
                self.servo_filtered = _FILTER_RETAIN * self.servo_filtered + (1. - _FILTER_RETAIN) * self.tracker.target
            self.last_gripper = actions[-1]["gripper"]
            self.last_chunk_len = len(actions)
            self.expected_step = step + len(actions)
            resp = actions[0] if len(actions) == 1 else {"type": "action_chunk", "actions": actions}
            self.cache[key] = resp
            self.t_act += time.time() - t0
            return resp
