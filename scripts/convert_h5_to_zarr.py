"""Convert RWR teleoperation recordings (HDF5, Franka + ORCA hand) to the Zarr layout
that pixel_policy.demonstrations reads.

    python scripts/convert_h5_to_zarr.py --input dataset --output dataset/tower.zarr

Every *.h5 file in --input is one episode. Episodes not marked good / successful
are skipped. See scripts/rwr_common.py for the RAW16 layout used on this robot.
Next to the Zarr store a <output>.meta.json file is written; the robot-side
adapter needs it (hand map, camera preprocessing, workspace statistics).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np
import zarr
from numcodecs import Blosc

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rwr_common as rc  # noqa: E402

SIDE = "right"
HAND_FIT_TOLERANCE_RAD = 0.06  # accepted |actions_hand - affine(grasp)| at HAND_FIT_PERCENTILE, finger joints
HAND_FIT_PERCENTILE = 99.9  # the hand lags the grasp scalar for a frame or two while it snaps open/closed
HAND_FIT_MAX_RAD = 0.15  # no single frame may be further off than this


def text(value):
    return value.decode() if isinstance(value, bytes) else str(value)


def episode_is_usable(handle):
    if "good" in handle and not bool(handle["good"][()]):
        return False, "good flag is false"
    result = handle["episode"].attrs.get("result") if "episode" in handle else None
    if result is not None and text(result) != "success":
        return False, f"result is {text(result)!r}"
    mode = handle["episode"].attrs.get("hand_mode") if "episode" in handle else None
    if mode is not None and text(mode) != "grasp":
        return False, f"hand_mode is {text(mode)!r}, expected 'grasp'"
    return True, ""


def read_low_dim(handle):
    data = {
        "qpos_arm": handle[f"observations/{SIDE}/qpos_arm"][:],
        "qpos_hand": handle[f"observations/{SIDE}/qpos_hand"][:],
        "actions_arm": handle[f"{SIDE}/actions_arm"][:],
        "actions_hand": handle[f"{SIDE}/actions_hand"][:],
        "actions_grasp": handle[f"{SIDE}/actions_grasp"][:].reshape(-1),
    }
    length = len(data["qpos_arm"])
    for name, values in data.items():
        if len(values) != length or not np.isfinite(values).all():
            raise ValueError(f"{name} is misaligned or not finite")
    if data["qpos_arm"].shape[1] != 7 or data["actions_arm"].shape[1] != 7:
        raise ValueError("Arm poses must have 7 values")
    if data["qpos_hand"].shape[1] != rc.HAND_JOINTS or data["actions_hand"].shape[1] != rc.HAND_JOINTS:
        raise ValueError("Hand vectors must have 17 values")
    # The recorded float32 scalar overshoots 1 by about 1e-5; it is clipped to [0, 1] when packed.
    if data["actions_grasp"].min() < -1e-3 or data["actions_grasp"].max() > 1 + 1e-3:
        raise ValueError("actions_grasp leaves [0, 1]")
    return data


def fit_hand_map(episodes):
    """Least-squares affine map grasp scalar -> commanded finger joints, pooled over episodes."""
    grasp = np.concatenate([e["actions_grasp"] for e in episodes])
    hand = np.concatenate([e["actions_hand"] for e in episodes])
    if np.ptp(grasp) < 0.05:
        raise ValueError("The grasp scalar barely changes; cannot fit the hand map")
    design = np.c_[grasp, np.ones_like(grasp)]
    coefficients, *_ = np.linalg.lstsq(design, hand, rcond=None)
    slope, intercept = coefficients[0].copy(), coefficients[1].copy()
    errors = np.abs(design @ coefficients - hand)
    residual = errors.max(axis=0)
    slope[rc.WRIST_JOINT] = intercept[rc.WRIST_JOINT] = 0.0
    fingers = np.arange(rc.HAND_JOINTS) != rc.WRIST_JOINT
    per_frame = errors[:, fingers].max(axis=1)
    typical = float(np.percentile(per_frame, HAND_FIT_PERCENTILE))
    worst = float(per_frame.max())
    if typical > HAND_FIT_TOLERANCE_RAD or worst > HAND_FIT_MAX_RAD:
        raise ValueError(
            f"actions_hand is not an affine function of actions_grasp (residual {typical:.3f} rad at the "
            f"{HAND_FIT_PERCENTILE}th percentile, worst {worst:.3f} rad). "
            "Were all episodes recorded in the same grasp mode with the same hand poses?")
    return rc.HandMap(slope, intercept), residual


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=Path("dataset"), help="folder with one *.h5 file per episode")
    parser.add_argument("--output", type=Path, default=Path("dataset/tower.zarr"))
    parser.add_argument("--overwrite", action="store_true", help="replace an existing output store")
    parser.add_argument("--include-unsuccessful", action="store_true")
    args = parser.parse_args()

    files = sorted(args.input.glob("*.h5"))
    if not files:
        sys.exit(f"No .h5 files in {args.input}")
    meta_path = args.output.with_suffix(".meta.json")
    if args.output.exists():
        if not args.overwrite:
            sys.exit(f"{args.output} exists; pass --overwrite to replace it")
        shutil.rmtree(args.output)

    kept, skipped = [], []
    for path in files:
        with h5py.File(path, "r") as handle:
            usable, reason = episode_is_usable(handle)
            if not usable and not args.include_unsuccessful:
                skipped.append((path.name, reason))
                continue
            rate = float(handle.attrs.get("sampling_frequency", rc.CONTROL_HZ))
            if abs(rate - rc.CONTROL_HZ) > 1e-6:
                skipped.append((path.name, f"sampled at {rate} Hz, expected {rc.CONTROL_HZ}"))
                continue
            episode = read_low_dim(handle)
            episode["path"] = path
            episode["has_depth"] = all(f"observations/images/{spec['source']}/depth" in handle
                                       for spec in rc.DEFAULT_CAMERAS.values())
            kept.append(episode)
    for name, reason in skipped:
        print(f"skipped {name}: {reason}")
    if not kept:
        sys.exit("No usable episodes")

    hand_map, residual = fit_hand_map(kept)

    # One quaternion hemisphere for the whole dataset, taken from the first measured pose.
    reference = rc.xyzw_pose_to_wxyz(kept[0]["qpos_arm"][0])[3:]

    root = zarr.open_group(str(args.output), mode="w")
    data = root.create_group("data")
    total = sum(len(e["qpos_arm"]) for e in kept)
    compressor = Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE)
    cameras = {
        name: data.create_dataset(f"{name}_camera", shape=(total, rc.IMAGE_HEIGHT, rc.IMAGE_WIDTH, 3),
                                  chunks=(32, rc.IMAGE_HEIGHT, rc.IMAGE_WIDTH, 3), dtype=np.uint8,
                                  compressor=compressor)
        for name in rc.DEFAULT_CAMERAS
    }
    # Depth (uint16 mm, 0 = invalid) is written only when every kept episode has it for every camera.
    with_depth = all(e["has_depth"] for e in kept)
    if not with_depth and any(e["has_depth"] for e in kept):
        print("note: only some episodes have depth; writing color only")
    depths = {
        name: data.create_dataset(f"{name}_depth", shape=(total, rc.IMAGE_HEIGHT, rc.IMAGE_WIDTH),
                                  chunks=(32, rc.IMAGE_HEIGHT, rc.IMAGE_WIDTH), dtype=np.uint16,
                                  compressor=compressor)
        for name in rc.DEFAULT_CAMERAS
    } if with_depth else {}
    depth_shapes = {}
    states, actions, ends = [], [], []
    source_shapes = {}
    cursor = 0
    for episode in kept:
        length = len(episode["qpos_arm"])
        measured = rc.xyzw_pose_to_wxyz(episode["qpos_arm"])
        commanded = rc.xyzw_pose_to_wxyz(episode["actions_arm"])
        measured[:, 3:] = rc.align_quaternion_signs(measured[:, 3:], reference)
        for index in range(length):  # each command on the hemisphere of the state it was issued from
            if np.dot(commanded[index, 3:], measured[index, 3:]) < 0:
                commanded[index, 3:] = -commanded[index, 3:]
        measured_grasp, measured_wrist = hand_map.scalars(episode["qpos_hand"])
        _, commanded_wrist = hand_map.scalars(episode["actions_hand"])
        states.append(rc.pack_raw16(measured, measured_grasp, measured_wrist))
        actions.append(rc.pack_raw16(commanded, np.clip(episode["actions_grasp"], 0, 1), commanded_wrist))
        with h5py.File(episode["path"], "r") as handle:
            for name, spec in rc.DEFAULT_CAMERAS.items():
                source = handle[f"observations/images/{spec['source']}/color"]
                if source.shape[0] != length:
                    raise ValueError(f"{episode['path'].name}: camera {spec['source']} is misaligned")
                if source_shapes.setdefault(name, list(source.shape[1:3])) != list(source.shape[1:3]):
                    raise ValueError(f"{episode['path'].name}: camera {spec['source']} changed resolution")
                for start in range(0, length, 32):
                    block = source[start:start + 32]
                    cameras[name][cursor + start:cursor + start + len(block)] = np.stack(
                        [rc.preprocess_image(frame, spec) for frame in block])
                if name in depths:
                    source = handle[f"observations/images/{spec['source']}/depth"]
                    if source.shape[0] != length:
                        raise ValueError(f"{episode['path'].name}: depth {spec['source']} is misaligned")
                    if depth_shapes.setdefault(name, list(source.shape[1:3])) != list(source.shape[1:3]):
                        raise ValueError(f"{episode['path'].name}: depth {spec['source']} changed resolution")
                    for start in range(0, length, 32):
                        block = source[start:start + 32]
                        depths[name][cursor + start:cursor + start + len(block)] = np.stack(
                            [rc.preprocess_depth(frame, spec, source_shapes[name]) for frame in block])
        cursor += length
        ends.append(cursor)
        print(f"converted {episode['path'].name}: {length} frames")

    states = np.concatenate(states)
    actions = np.concatenate(actions)
    data.create_dataset("state", data=states, chunks=(4096, 16), dtype=np.float32)
    data.create_dataset("action", data=actions, chunks=(4096, 16), dtype=np.float32)
    root.create_group("meta").create_dataset("episode_ends", data=np.asarray(ends, dtype=np.int64))
    root.attrs["episodes"] = [e["path"].name for e in kept]

    starts = [0] + ends[:-1]
    steps = np.concatenate([np.diff(actions[a:b], axis=0)
                            for a, b in zip(starts, ends) if b - a > 1])
    positions = np.concatenate([states[:, rc.RIGHT_POS], actions[:, rc.RIGHT_POS]])
    meta = {
        "schema": "rwr_single_arm_orca_grasp_in_raw16_v1",
        "control_hz": rc.CONTROL_HZ,
        "episodes": [e["path"].name for e in kept],
        "frames": int(total),
        "cameras": {name: dict(spec, source_shape=source_shapes[name])
                    for name, spec in rc.DEFAULT_CAMERAS.items()},
        "initial_state": np.median([states[a] for a in starts], axis=0).tolist(),
        "initial_action": np.median([actions[a] for a in starts], axis=0).tolist(),
        "image_size": [rc.IMAGE_WIDTH, rc.IMAGE_HEIGHT],
        "depth": {"arrays": [f"{name}_depth" for name in depths], "dtype": "uint16", "unit": "mm",
                  "invalid_value": 0, "source_shape": depth_shapes,
                  "aligned_to_color": {name: bool(rc.DEFAULT_CAMERAS[name].get("depth_aligned", False))
                                       for name in depths},
                  "note": "same crop (scaled) and rotation as the color view, nearest-neighbour resize; "
                          "pixel-aligned with the color view only where aligned_to_color is true"}
                 if depths else None,
        "hand_map": hand_map.to_json(),
        "hand_fit_max_residual_rad": residual.tolist(),
        "quaternion_reference_wxyz": reference.tolist(),
        "arm_action_source": "actions_arm (commanded end-effector pose)",
        "workspace_min": positions.min(axis=0).tolist(),
        "workspace_max": positions.max(axis=0).tolist(),
        "max_commanded_step_m": float(np.linalg.norm(steps[:, rc.RIGHT_POS], axis=1).max()),
    }
    root.attrs["rwr_meta"] = meta
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {args.output} ({len(kept)} episodes, {total} frames) and {meta_path}")
    print(f"hand map worst finger residual: {np.delete(residual, rc.WRIST_JOINT).max():.4f} rad")


if __name__ == "__main__":
    main()
