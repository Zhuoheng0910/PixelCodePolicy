"""Offline round-trip test of the converter and the robot-side adapter.

    python scripts/test_rwr_adapter.py --h5 dataset/20261130_224040.h5 \
        --zarr dataset/tower.zarr --meta dataset/tower.meta.json

Builds a throw-away policy bundle that replays the recorded action targets, feeds
the adapter the raw frames and measurements of the HDF5 episode exactly as the ROS
node would, and checks that
  * the observations the policy receives equal the converted demonstration, and
  * the published arm pose and 17 hand joints reproduce the recorded commands.
It tests the plumbing only; it says nothing about a real policy.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rwr_common as rc  # noqa: E402
from rwr_adapter import PixelPolicyAdapter  # noqa: E402

REPLAY_POLICY = '''
import json
from pathlib import Path
import numpy as np
import zarr


class Replay:
    def __init__(self, bundle_dir):
        config = json.loads((Path(bundle_dir) / "replay.json").read_text())
        group = zarr.open_group(config["zarr"], mode="r")
        stop = int(group["meta/episode_ends"][0])
        self.actions = np.asarray(group["data/action"][:stop], dtype=np.float32)
        self.states = np.asarray(group["data/state"][:stop], dtype=np.float32)
        self.head = np.asarray(group["data/head_camera"][:stop])
        self.wrist = np.asarray(group["data/wrist_1_camera"][:stop])
        self.reset()

    def reset(self):
        self.issued = 0
        self.terminal = False
        self.mismatches = []

    def predict(self, observation, horizon=16):
        index = observation.action_index
        if index >= len(self.actions):
            self.terminal = True
            index = len(self.actions) - 1
        else:
            if not np.array_equal(observation.rgb, self.head[index]):
                self.mismatches.append(("head", index))
            if not np.array_equal(observation.rgb_views["wrist_1"], self.wrist[index]):
                self.mismatches.append(("wrist_1", index))
            if not np.allclose(observation.robot_state, self.states[index], atol=1e-5):
                self.mismatches.append(("state", index))
        rows = np.clip(np.arange(index, index + horizon), 0, len(self.actions) - 1)
        return self.actions[rows].copy()

    def on_action_issued(self, action):
        self.issued += 1

    def get_debug_state(self):
        return {"terminal": self.terminal, "issued": self.issued}


def load_policy(bundle_dir):
    return Replay(bundle_dir)
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--h5", type=Path, required=True, help="the first episode of the converted recording")
    parser.add_argument("--zarr", type=Path, required=True)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--prefix", type=int, default=1,
                        help="actions executed per decision; 1 checks every observation")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as folder:
        bundle = Path(folder)
        (bundle / "policy.py").write_text(REPLAY_POLICY)
        (bundle / "replay.json").write_text(json.dumps({"zarr": str(args.zarr.resolve())}))
        (bundle / "manifest.json").write_text(json.dumps({
            "task": "replay_test", "entrypoint": "policy.py:load_policy",
            "observation_mode": "current_rgb", "robot_state_mode": "current",
            "observation_cameras": ["head", "wrist_1"], "execution_prefix": args.prefix,
            "artifacts": {}}))
        messages = []
        adapter = PixelPolicyAdapter(bundle, args.meta, log=messages.append)
        adapter.reset_policy()
        arm_error, hand_error, steps = [], [], 0
        with h5py.File(args.h5, "r") as handle:
            qpos_arm = handle["observations/right/qpos_arm"][:]
            qpos_hand = handle["observations/right/qpos_hand"][:]
            actions_arm = handle["right/actions_arm"][:]
            actions_hand = handle["right/actions_hand"][:]
            front = handle["observations/images/oakd_front_view/color"]
            wrist = handle["observations/images/oakd_wrist_view/color"]
            for index in range(len(qpos_arm) + 1):
                row = min(index, len(qpos_arm) - 1)
                out = adapter.predict_action({
                    "qpos_arm": qpos_arm[row], "qpos_hand": qpos_hand[row],
                    "images": {"head": front[row], "wrist_1": wrist[row]}})
                if out["terminal"] or index >= len(qpos_arm):
                    break  # with a prefix above 1 the last chunk runs past the recording
                pose = out["actions_arm"][0].astype(np.float64)
                expected = actions_arm[index]
                expected_quat = expected[3:] / np.linalg.norm(expected[3:])
                arm_error.append(max(np.abs(pose[:3] - expected[:3]).max(),
                                     1.0 - abs(float(pose[3:] @ expected_quat))))
                hand_error.append(np.abs(out["actions_hand"][0] - actions_hand[index]))
                steps += 1
        policy = adapter.policy
        hand_error = np.asarray(hand_error)
        fingers = np.arange(rc.HAND_JOINTS) != rc.WRIST_JOINT
        report = {
            "steps_issued": steps,
            "expected_steps": int(len(qpos_arm)),
            "terminal_reached": bool(adapter.terminal),
            "observation_mismatches": len(policy.mismatches),
            "arm_max_error": float(np.max(arm_error)),
            "hand_finger_max_error_rad": float(hand_error[:, fingers].max()),
            "hand_wrist_max_error_rad": float(hand_error[:, rc.WRIST_JOINT].max()),
            "safety_limit_messages": len(messages),
        }
        for key, value in report.items():
            print(f"{key}: {value}")
        ok = (steps == len(qpos_arm) and not messages
              and (args.prefix != 1 or (adapter.terminal and not policy.mismatches))
              and report["arm_max_error"] < 1e-5
              and report["hand_finger_max_error_rad"] < 0.06
              and report["hand_wrist_max_error_rad"] < 1e-4)
        print("OK" if ok else "FAILED")
        for message in messages[:5]:
            print(message)
        return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
