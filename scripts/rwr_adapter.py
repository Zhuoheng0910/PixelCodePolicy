"""Robot-side adapter: runs a Pixel Code Policy bundle on the RWR Franka + ORCA setup.

No ROS here. The ROS node (rwr_system/experiments/pixel_policy_inference_node.py)
calls predict_action() once per control period (10 Hz) with the latest measurements
and publishes what it returns.

    adapter = PixelPolicyAdapter("runs/tower/candidate_1", "dataset/tower.meta.json")
    adapter.reset_policy()
    out = adapter.predict_action({
        "qpos_arm": pose,            # (7,)  [x, y, z, qx, qy, qz, qw], as on the pose topic
        "qpos_hand": joints,         # (17,) radians
        "images": {"head": front_rgb, "wrist_1": wrist_rgb},   # raw uint8 HWC RGB frames
        "depth": {"head": front_depth},  # raw uint16 HW depth (mm), only for cameras in manifest "observation_depth"
    })
    out["actions_arm"]   # (1, 7)  absolute pose [x, y, z, qx, qy, qz, qw], or None
    out["actions_hand"]  # (1, 17) joint targets in radians, or None
    out["terminal"]      # True once the policy reports the episode finished

Images must have the same size and orientation as the frames in the recordings;
they go through the same preprocessing as the demonstrations (rwr_common). The same
holds for depth frames (/oakd_front_view/depth: OAK-D, aligned to color; /oakd_wrist_view/depth:
Orbbec, not aligned to color; meta["depth"]["aligned_to_color"]).
"""
from __future__ import annotations

import sys
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pcp_runtime as rt  # noqa: E402
import rwr_common as rc  # noqa: E402

HORIZON = 16


class PixelPolicyAdapter:
    def __init__(self, bundle_dir, meta_path, max_step_m=None, max_step_rad=0.35,
                 workspace_margin_m=0.08, log=print):
        self.policy, self.manifest = rt.load_bundle(bundle_dir)
        self.meta = rc.load_meta(meta_path)
        self.hand_map = rc.HandMap.from_json(self.meta["hand_map"])
        self.cameras = self.meta["cameras"]
        self.declared = self.manifest.get("observation_cameras") or ["head"]
        unknown = [name for name in self.declared if name not in self.cameras]
        if unknown:
            raise ValueError(f"Policy declares cameras {unknown} that the recording does not have")
        self.depth_declared = list(self.manifest.get("observation_depth") or [])
        depth_meta = self.meta.get("depth") or {}
        recorded_depth = [name[:-len("_depth")] for name in depth_meta.get("arrays", [])]
        unknown = [name for name in self.depth_declared if name not in recorded_depth]
        if unknown:
            raise ValueError(f"Policy declares depth for {unknown}; the recording has depth for {recorded_depth}")
        self.depth_shapes = depth_meta.get("source_shape", {})
        self.reference_quat = np.asarray(self.meta["quaternion_reference_wxyz"], dtype=np.float64)
        if "execution_prefix" in self.manifest:
            self.prefix = int(self.manifest["execution_prefix"])
        else:
            self.prefix = int(self.manifest.get("execution_stride", HORIZON))
        if not 1 <= self.prefix <= HORIZON:
            raise ValueError(f"Execution prefix {self.prefix} is outside 1..{HORIZON}")
        # Safety limits derived from the demonstrations.
        recorded_step = float(self.meta["max_commanded_step_m"])
        self.max_step_m = float(max_step_m) if max_step_m is not None else max(1.5 * recorded_step, 0.03)
        self.max_step_rad = float(max_step_rad)
        self.box_low = np.asarray(self.meta["workspace_min"]) - workspace_margin_m
        self.box_high = np.asarray(self.meta["workspace_max"]) + workspace_margin_m
        self.log = log
        self.reset_policy()

    def reset_policy(self):
        self.policy.reset()
        self._queue = deque()
        self._issued = 0
        self._first = True
        self._terminal = False
        self._last_quat = self.reference_quat.copy()
        self._last_command = None  # last issued arm pose, wxyz

    @property
    def terminal(self):
        return self._terminal

    def initial_targets(self):
        """Typical first command of the demonstrations: (arm pose xyzw (7,), hand joints (17,))."""
        row = np.asarray(self.meta["initial_action"], dtype=np.float64)
        return rc.wxyz_pose_to_xyzw(row[8:15]), self.hand_map.joints(row[rc.GRASP_SLOT], row[rc.WRIST_SLOT])

    def _state(self, qpos_arm, qpos_hand):
        arm = rc.xyzw_pose_to_wxyz(np.asarray(qpos_arm, dtype=np.float64).reshape(7))
        if np.dot(arm[3:], self._last_quat) < 0:  # same hemisphere as the demonstrations
            arm[3:] = -arm[3:]
        self._last_quat = arm[3:].copy()
        grasp, wrist = self.hand_map.scalars(np.asarray(qpos_hand, dtype=np.float64).reshape(rc.HAND_JOINTS))
        return rc.pack_raw16(arm, grasp, wrist), arm

    def _limit(self, target, measured):
        """Clamp one arm target (wxyz pose) to the workspace box and the per-step limits."""
        target = target.copy()
        boxed = np.clip(target[:3], self.box_low, self.box_high)
        if not np.allclose(boxed, target[:3]):
            self.log(f"[pixel policy] target {np.round(target[:3], 3)} clipped to the workspace box")
            target[:3] = boxed
        anchor = self._last_command if self._last_command is not None else measured
        step = target[:3] - anchor[:3]
        distance = float(np.linalg.norm(step))
        # The first command may be further from the measured pose than one step.
        limit = self.max_step_m if self._last_command is not None else 4 * self.max_step_m
        if distance > limit:
            self.log(f"[pixel policy] step of {distance * 1000:.0f} mm limited to {limit * 1000:.0f} mm")
            target[:3] = anchor[:3] + step * (limit / distance)
        quat = target[3:] / np.linalg.norm(target[3:])
        dot = float(np.dot(quat, anchor[3:]))
        if dot < 0:
            quat, dot = -quat, -dot
        angle = 2.0 * np.arccos(min(1.0, dot))
        angle_limit = self.max_step_rad if self._last_command is not None else 4 * self.max_step_rad
        if angle > angle_limit:
            self.log(f"[pixel policy] rotation of {np.degrees(angle):.0f} deg limited")
            fraction = angle_limit / angle
            omega = angle / 2.0  # slerp from the anchor toward the target
            quat = (np.sin((1 - fraction) * omega) * anchor[3:] + np.sin(fraction * omega) * quat) / np.sin(omega)
            quat /= np.linalg.norm(quat)
        target[3:] = quat
        return target

    def predict_action(self, obs, dbg_info=None):
        """One control step. Returns the arm and hand targets to publish now."""
        idle = {"actions_arm": None, "actions_hand": None, "terminal": True}
        if self._terminal:
            return idle
        state, measured = self._state(obs["qpos_arm"], obs["qpos_hand"])
        if not self._queue:
            images = obs["images"]
            for name in self.declared:
                expected = self.cameras[name].get("source_shape")
                if expected and list(np.shape(images[name])[:2]) != list(expected):
                    raise ValueError(f"Camera {name} delivers {np.shape(images[name])[:2]} frames, "
                                     f"the demonstrations were recorded at {tuple(expected)}")
            views = {name: rc.preprocess_image(images[name], self.cameras[name]) for name in self.declared}
            head = views["head"] if "head" in views else rc.preprocess_image(images["head"], self.cameras["head"])
            depth = {}
            for name in self.depth_declared:
                frame = (obs.get("depth") or {}).get(name)
                if frame is None:
                    raise ValueError(f"Depth for camera {name} is missing; the policy declares observation_depth")
                expected = self.depth_shapes.get(name)
                if expected and list(np.shape(frame)[:2]) != list(expected):
                    raise ValueError(f"Depth {name} delivers {np.shape(frame)[:2]} frames, "
                                     f"the demonstrations were recorded at {tuple(expected)}")
                depth[name] = rc.preprocess_depth(frame, self.cameras[name], self.cameras[name]["source_shape"])
            observation = rt.make_observation(self.manifest, head, state, views=views, first=self._first,
                                              action_index=self._issued, timestamp=self._issued / rc.CONTROL_HZ,
                                              depth=depth)
            chunk = rt.check_actions(self.policy.predict(observation, horizon=HORIZON), HORIZON)
            self._first = False
            debug = rt.debug_state(self.policy)
            if isinstance(dbg_info, dict):
                dbg_info["policy_debug"] = debug
            if isinstance(debug, dict) and debug.get("terminal"):
                self._terminal = True
                return idle  # a terminal decision issues no action
            self._queue.extend(chunk[: self.prefix])
        raw = np.asarray(self._queue.popleft(), dtype=np.float64)
        target = self._limit(raw[8:15], measured)
        issued = raw.copy()
        issued[8:15] = target
        issued[0:7] = rc.LEFT_POSE
        self.policy.on_action_issued(issued.astype(np.float32))
        self._issued += 1
        self._last_command = target
        hand = self.hand_map.joints(issued[rc.GRASP_SLOT], issued[rc.WRIST_SLOT])
        return {"actions_arm": rc.wxyz_pose_to_xyzw(target)[None].astype(np.float32),
                "actions_hand": hand[None].astype(np.float32),
                "terminal": False}
