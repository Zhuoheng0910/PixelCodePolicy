"""Check a converted RWR recording and write preview images.

    python scripts/check_dataset.py dataset/tower.zarr --preview runs/tower/preview

Opens the store with the same reader the coding agent uses, checks the RAW16
conventions of scripts/rwr_common.py and writes, per episode, a contact sheet of
both cameras and a plot of the end-effector position and hand scalars.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rwr_common as rc  # noqa: E402
from pixel_policy.demonstrations import iter_episodes  # noqa: E402

COLORS = [(40, 40, 220), (40, 160, 40), (220, 120, 40), (160, 40, 160), (0, 150, 200)]  # BGR


def check_rows(rows, label):
    problems = []
    if not np.isfinite(rows).all():
        problems.append(f"{label}: non-finite values")
    if not np.allclose(rows[:, 0:7], rc.LEFT_POSE, atol=1e-6):
        problems.append(f"{label}: unused left-arm slots are not the constant placeholder")
    norms = np.linalg.norm(rows[:, rc.RIGHT_QUAT], axis=1)
    if not np.allclose(norms, 1.0, atol=1e-4):
        problems.append(f"{label}: quaternion norms in [{norms.min():.5f}, {norms.max():.5f}]")
    for slot, name in ((rc.WRIST_SLOT, "wrist"), (rc.GRASP_SLOT, "grasp")):
        if rows[:, slot].min() < 0 or rows[:, slot].max() > 1:
            problems.append(f"{label}: {name} scalar leaves [0, 1]")
    flips = int((np.sum(rows[1:, rc.RIGHT_QUAT] * rows[:-1, rc.RIGHT_QUAT], axis=1) < 0).sum())
    if flips:
        problems.append(f"{label}: {flips} quaternion sign flips")
    return problems


def tool_axis_z(quats_wxyz):
    """World z component of the tool z axis; about -1 when the hand points down."""
    w, x, y, _ = quats_wxyz.T
    return 1.0 - 2.0 * (x * x + y * y)


def plot(series, title, width=900, height=260):
    """Small line plot drawn with OpenCV: series is a list of (name, values)."""
    canvas = np.full((height, width, 3), 255, np.uint8)
    values = np.concatenate([v for _, v in series])
    low, high = float(values.min()), float(values.max())
    span = max(high - low, 1e-6)
    left, top, bottom = 60, 30, height - 25
    cv2.rectangle(canvas, (left, top), (width - 10, bottom), (200, 200, 200), 1)
    for index, (name, data) in enumerate(series):
        xs = np.linspace(left, width - 10, len(data))
        ys = bottom - (np.asarray(data) - low) / span * (bottom - top)
        points = np.stack([xs, ys], axis=1).astype(np.int32)
        cv2.polylines(canvas, [points], False, COLORS[index % len(COLORS)], 1, cv2.LINE_AA)
        cv2.putText(canvas, name, (left + 10 + 150 * index, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    COLORS[index % len(COLORS)], 1, cv2.LINE_AA)
    cv2.putText(canvas, f"{high:.3f}", (2, top + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    cv2.putText(canvas, f"{low:.3f}", (2, bottom), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    cv2.putText(canvas, title, (width - 330, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("demonstrations", type=Path)
    parser.add_argument("--preview", type=Path, help="folder for the preview images")
    args = parser.parse_args()

    problems, lengths = [], []
    if args.preview:
        args.preview.mkdir(parents=True, exist_ok=True)
    for episode in iter_episodes(args.demonstrations):
        tag = f"episode {episode.index} ({episode.id})"
        lengths.append(len(episode.actions))
        problems += check_rows(episode.states, f"{tag} state")
        problems += check_rows(episode.actions, f"{tag} action")
        for name, frames in episode.rgb_views.items():
            if frames.shape[1:] != (rc.IMAGE_HEIGHT, rc.IMAGE_WIDTH, 3):
                problems.append(f"{tag}: camera {name} has shape {frames.shape[1:]}")
        down = tool_axis_z(episode.states[:, rc.RIGHT_QUAT].astype(np.float64))
        if down.max() > -0.5:
            problems.append(f"{tag}: tool z axis is not pointing down (max {down.max():.2f}); "
                            "check the quaternion order")
        gap = np.linalg.norm(episode.actions[:, rc.RIGHT_POS] - episode.states[:, rc.RIGHT_POS], axis=1)
        if gap.max() > 0.15:
            problems.append(f"{tag}: command is up to {gap.max():.3f} m away from the measured pose")
        print(f"{tag}: {lengths[-1]} frames, command-state gap mean {gap.mean() * 1000:.1f} mm "
              f"max {gap.max() * 1000:.1f} mm, grasp {episode.actions[:, rc.GRASP_SLOT].min():.2f}"
              f"..{episode.actions[:, rc.GRASP_SLOT].max():.2f}, wrist "
              f"{episode.actions[:, rc.WRIST_SLOT].min():.2f}..{episode.actions[:, rc.WRIST_SLOT].max():.2f}")
        if args.preview:
            picks = np.linspace(0, lengths[-1] - 1, 5).astype(int)
            rows = [np.concatenate([frames[i] for i in picks], axis=1) for frames in episode.rgb_views.values()]
            sheet = cv2.cvtColor(np.concatenate(rows, axis=0), cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(args.preview / f"episode_{episode.index:03d}_frames.png"), sheet)
            position = plot([(axis, episode.states[:, 8 + i]) for i, axis in enumerate("xyz")],
                            "measured EEF position [m]")
            hand = plot([("grasp cmd", episode.actions[:, rc.GRASP_SLOT]),
                         ("grasp meas", episode.states[:, rc.GRASP_SLOT]),
                         ("wrist cmd", episode.actions[:, rc.WRIST_SLOT]),
                         ("wrist meas", episode.states[:, rc.WRIST_SLOT])], "hand scalars")
            cv2.imwrite(str(args.preview / f"episode_{episode.index:03d}_signals.png"),
                        np.concatenate([position, hand], axis=0))

    print(f"{len(lengths)} episodes, {sum(lengths)} frames "
          f"(min {min(lengths)}, max {max(lengths)}) at {rc.CONTROL_HZ:g} Hz")
    if len(lengths) < 20:
        print(f"note: only {len(lengths)} episode(s); the method was reported with about 50 demonstrations")
    for problem in problems:
        print("PROBLEM:", problem)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
