"""Load one released policy and run policy decisions on recorded or synthetic inputs.

Examples
--------
Check that a policy loads and answers (synthetic gray images, so this tests the
interface, not task behaviour):

    python scripts/run_policy.py real_world/small_pin_insertion/policy

Run one decision on your own recorded observation:

    python scripts/run_policy.py real_world/small_pin_insertion/policy --observation obs.npz

``obs.npz`` holds ``state`` (16 values, RAW16 measured robot state with grippers
in [0, 1]) and one uint8 HxWx3 RGB image per camera the policy declares, named
``head``, ``wrist_1``, ``wrist_2`` (ALOHA) or ``head``, ``left_wrist``,
``right_wrist`` (YAM). The policy's manifest lists the cameras it uses. A policy that
declares ``observation_depth`` also needs ``<camera>_depth`` (uint16 HxW, millimetres)
for each of those cameras.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pcp_runtime as rt  # noqa: E402


def recorded_state_guess(bundle_dir):
    """A plausible measured state for synthetic checks: the first finite RAW16 row
    stored in the policy's own parameter files, else a neutral pose."""
    for path in sorted(Path(bundle_dir).rglob("*.npz")):
        try:
            with np.load(path, allow_pickle=False) as data:
                for key in data.files:
                    array = data[key]
                    if array.dtype.kind != "f" or array.ndim < 2 or array.shape[-1] != 16:
                        continue
                    rows = array.reshape(-1, 16)
                    for row in rows[:64]:
                        if not np.isfinite(row).all():
                            continue
                        quats_ok = all(np.linalg.norm(row[p]) > 0.5 for p in rt.QUATERNIONS)
                        grippers_ok = all(0.0 <= row[g] <= 1.0 for g in rt.GRIPPERS)
                        if quats_ok and grippers_ok:
                            return row.astype(np.float32), f"{path.name}:{key}"
        except Exception:
            continue
    neutral = np.array([0.0, 0.25, 0.25, 1, 0, 0, 0, 0.0,
                        0.0, -0.25, 0.25, 1, 0, 0, 0, 0.0], dtype=np.float32)
    return neutral, "neutral pose"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bundle", type=Path, help="policy directory (contains policy.py and manifest.json)")
    parser.add_argument("--observation", type=Path,
                        help="NPZ with 'state', one image per declared camera and '<camera>_depth' per declared depth")
    parser.add_argument("--decisions", type=int, default=3, help="number of policy decisions to run")
    parser.add_argument("--execute", type=int, default=16,
                        help="actions reported as issued after each decision (the task's execution prefix)")
    parser.add_argument("--json", action="store_true", help="print one JSON summary line")
    args = parser.parse_args()

    summary = {"bundle": str(args.bundle), "loaded": False, "decisions": 0}
    try:
        started = time.perf_counter()
        policy, manifest = rt.load_bundle(args.bundle)
        summary.update(loaded=True, load_seconds=round(time.perf_counter() - started, 3),
                       task=manifest.get("task"), version=manifest.get("version"),
                       cameras=manifest.get("observation_cameras") or ["head"])
        cameras = manifest.get("observation_cameras") or ["head"]
        depth_cameras = manifest.get("observation_depth") or []
        summary["depth"] = depth_cameras
        if args.observation:
            data = np.load(args.observation, allow_pickle=False)
            state = data["state"]
            images = {name: data[name] for name in cameras}
            depth = {name: data[f"{name}_depth"] for name in depth_cameras}
            summary["inputs"] = str(args.observation)
        else:
            state, source = recorded_state_guess(args.bundle)
            gray = np.full((rt.IMAGE_SIZE[1], rt.IMAGE_SIZE[0], 3), 128, dtype=np.uint8)
            images = {name: gray for name in cameras}
            flat = np.full((rt.IMAGE_SIZE[1], rt.IMAGE_SIZE[0]), 800, dtype=np.uint16)  # a plane 0.8 m away
            depth = {name: flat for name in depth_cameras}
            summary["inputs"] = f"synthetic gray images; state from {source}"
        policy.reset()
        issued = 0
        latencies = []
        for decision in range(args.decisions):
            observation = rt.make_observation(manifest, images["head"], state, views=images,
                                              first=decision == 0, action_index=issued,
                                              timestamp=float(decision), depth=depth)
            started = time.perf_counter()
            chunk = rt.check_actions(policy.predict(observation, horizon=16))
            latencies.append(time.perf_counter() - started)
            summary["decisions"] = decision + 1
            debug = rt.debug_state(policy)
            if decision == 0 and not args.json:
                np.set_printoptions(precision=3, suppress=True, linewidth=140)
                print(f"Loaded {manifest.get('task')} ({manifest.get('version')}), cameras {cameras}")
                print("First action chunk (16 x RAW16):")
                print(chunk)
            if isinstance(debug, dict) and debug.get("terminal"):
                summary["terminal_at_decision"] = decision
                break  # a terminal decision issues no action
            for action in chunk[: args.execute]:
                policy.on_action_issued(action.copy())
                issued += 1
        summary["predict_ms_median"] = round(1000 * float(np.median(latencies)), 2)
        summary["debug_keys"] = sorted(debug)[:12] if isinstance(debug, dict) else []
        summary["ok"] = True
    except Exception as error:  # report, do not hide
        summary["ok"] = False
        summary["stage"] = "decision" if summary["loaded"] else "load"
        summary["error"] = f"{type(error).__name__}: {error}"[:500]
    if args.json:
        print(json.dumps(summary))
    else:
        for key, value in summary.items():
            print(f"{key}: {value}")
    return 0 if summary.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
