from __future__ import annotations
import os
import threading
import time
import traceback
from pathlib import Path
from typing import Any
import numpy as np
try:
    from rc_sdk.policy import Policy
except ImportError:

    class Policy:
        pass
from .kinematics import HOME_Q, MAX_STEP, Kinematics, TargetTracker

def weights_dir() -> Path:
    return Path(os.environ.get('RC_WEIGHTS_DIR') or '/weights')

def _log(*a) -> None:
    if os.environ.get('RC_POLICY_QUIET') != '1':
        print(*a, flush=True)

class GeoIKPolicy(Policy):

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.kin: Kinematics | None = None
        self.perceiver = None
        self.convnext = None
        self.orderer = None
        self.ep: str | None = None
        self.cache: dict[tuple[str, int], dict] = {}

    def load(self) -> None:
        import json
        from .instruction import InstructionOrderer
        from .perception import Perceiver
        from .perception_convnext import load_convnext
        wd = weights_dir()
        cfg = json.loads((wd / 'config.json').read_text()) if (wd / 'config.json').is_file() else {}
        rfile = cfg.get('file', 'perception.safetensors')
        if not (wd / rfile).is_file():
            raise RuntimeError(f'{wd}/{rfile} is missing')
        t0 = time.time()
        self.kin = Kinematics()
        self.perceiver = Perceiver(wd)
        self.convnext = None
        if os.environ.get('RC_USE_CONVNEXT', '1') != '0':
            try:
                self.convnext = load_convnext(wd, cfg.get('convnext'))
            except Exception:
                _log('[geo_ik] convnext perceiver failed to load:\n' + traceback.format_exc())
        blank = np.zeros((360, 640, 3), np.uint8)
        for _ in range(2):
            self.perceiver.run([blank] * 6)
            if self.convnext is not None:
                self.convnext.run_pairs([blank] * 3, [blank] * 3)
        t1 = time.time()
        self.orderer = InstructionOrderer(wd, log=_log).load()
        mem = ''
        try:
            import torch
            if torch.cuda.is_available():
                mem = f'; GPU {torch.cuda.memory_allocated() / 2 ** 30:.2f} GiB allocated, {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB peak'
        except Exception:
            pass
        _log(f'[geo_ik] loaded from {wd} on {self.perceiver.device}: resnet + {('convnext' if self.convnext is not None else 'no convnext')} {t1 - t0:.1f}s, instruction orderer ({('rules + Qwen3-4B' if self.orderer.llm is not None else 'rules only')}) {time.time() - t1:.1f}s{mem}')

    def _new_episode(self, ep: str) -> None:
        from .planner import Executor
        from .vision_perceiver import UnifiedPerceiver
        self.ep = ep
        self.cache = {}
        self.tracker = TargetTracker(self.kin)
        self.vision = UnifiedPerceiver(self.perceiver, self.kin, convnext=self.convnext, orderer=self.orderer, log=_log)
        self.executor = Executor(self.kin, self.vision, log=_log)
        self.expected_step = 0
        self.last_chunk_start_target = HOME_Q.copy()
        self.last_chunk_len = 0
        self.t_act = 0.0

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        key = (str(obs['episode_id']), int(obs['step']))
        with self.lock:
            if key in self.cache:
                return self.cache[key]
            t0 = time.time()
            if key[0] != self.ep or key[1] == 0:
                self._new_episode(key[0])
            step = key[1]
            if step != self.expected_step:
                _log(f'[geo_ik] step {step} != expected {self.expected_step}; resync')
                self.tracker.target = self.last_chunk_start_target.copy()
                self.executor.cursor = max(0, self.executor.cursor - self.last_chunk_len)
            try:
                chunk = self.executor.next_chunk(obs, self.tracker.target, max_len=16)
            except Exception:
                _log('[geo_ik] planner error:\n' + traceback.format_exc())
                chunk = []
            self.last_chunk_start_target = self.tracker.target.copy()
            actions = []
            for st in chunk:
                delta = np.clip(st.q - self.tracker.target, -MAX_STEP, MAX_STEP)
                if not np.all(np.isfinite(delta)):
                    delta = np.zeros(6)
                self.tracker.apply(delta)
                actions.append({'type': 'joint_delta', 'values': [float(v) for v in delta], 'gripper': float(np.clip(st.grip, 0.0, 1.0))})
            if not actions:
                g = float(obs['proprio'].get('gripper', 1.0))
                actions = [{'type': 'joint_delta', 'values': [0.0] * 6, 'gripper': float(np.clip(g, 0, 1))}]
                self.tracker.apply(np.zeros(6))
            self.last_chunk_len = len(actions)
            self.expected_step = step + len(actions)
            resp = actions[0] if len(actions) == 1 else {'type': 'action_chunk', 'actions': actions}
            self.cache[key] = resp
            self.t_act += time.time() - t0
            return resp
