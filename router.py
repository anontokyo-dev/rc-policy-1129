"""Per-task CAP routing with the model snapshots used in the team's scored submissions."""
from __future__ import annotations

import os
import threading
import traceback
from unittest.mock import patch

try:
    from rc_sdk.policy import Policy
except ImportError:
    class Policy:
        pass


ROUTE = {
    "bolt_to_tray": "B10T",
    "bolt_and_nut_to_fixture": "B10T",
    "1": "B10T",
    "2": "B10T",
    "3": "B",
    "4": "B11M",
}
DEFAULT = "B10T"


class RouterPolicy(Policy):
    def load(self) -> None:
        # Import the two new policies first so their original thread cap is applied
        # before the numerical libraries and transformers initialize.
        from policy10.geo_ik_policy import GeoIKPolicy as B10T
        from policy11.geo_ik_policy import GeoIKPolicy as B11M
        from policy.geo_ik_policy import GeoIKPolicy as B
        import cv2
        import torch
        from threadpoolctl import threadpool_limits
        from transformers import AutoModelForCausalLM

        self.p = {"B10T": B10T(), "B11M": B11M(), "B": B()}
        self._lock = threading.Lock()
        self._episode = None
        self._gripper = 1.0

        # The language weights are identical. Keep each policy's grounding,
        # prompt cache, vision models and episode state independent.
        original = AutoModelForCausalLM.from_pretrained
        models = {}

        def load_once(path, *args, **kwargs):
            key = (os.path.realpath(str(path)), repr(args), repr(sorted(kwargs.items())))
            if key not in models:
                models[key] = original(path, *args, **kwargs)
            return models[key]

        with patch.object(AutoModelForCausalLM, "from_pretrained", staticmethod(load_once)):
            self.p["B10T"].load()
            self.p["B11M"].load()
            self._cap_native = threadpool_limits(limits=None)
            self._cap_torch = torch.get_num_threads()
            self._cap_cv = cv2.getNumThreads()
            self._threads(legacy=True)
            self.p["B"].load()
        self._threads(legacy=True)

    def _threads(self, *, legacy: bool) -> None:
        import cv2
        import torch
        from threadpoolctl import threadpool_limits

        if legacy:
            # These are #297's final thread settings for its B policy.
            torch.set_num_threads(8)
            cv2.setNumThreads(2)
            threadpool_limits(8)
        else:
            self._cap_native.restore_original_limits()
            torch.set_num_threads(self._cap_torch)
            cv2.setNumThreads(self._cap_cv)
        self._legacy_threads = legacy

    def act(self, obs: dict) -> dict:
        name = ROUTE.get(str(obs.get("task_id") or ""), DEFAULT)
        legacy = name == "B"
        with self._lock:
            if legacy != self._legacy_threads:
                self._threads(legacy=legacy)
            episode = obs.get("episode_id")
            if episode != self._episode:
                self._episode, self._gripper = episode, 1.0
            try:
                result = self.p[name].act(obs)
                last = result["actions"][-1] if result.get("type") == "action_chunk" else result
                self._gripper = float(last["gripper"])
                return result
            except Exception:
                print(f"[router] {name} act failed\n{traceback.format_exc()[-600:]}", flush=True)
                return {"type": "joint_delta", "values": [0.0] * 6, "gripper": self._gripper}
