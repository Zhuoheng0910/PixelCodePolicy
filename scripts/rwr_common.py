"""Shared conventions between the RWR recordings (Franka + ORCA hand) and RAW16.

Both the HDF5 -> Zarr converter and the robot-side adapter import this module,
so that demonstrations and live observations go through identical code.

RAW16 row used for this single-arm platform:

    [0:3]   0, 0, 0            unused left-arm position (constant)
    [3:7]   1, 0, 0, 0         unused left-arm quaternion (constant, wxyz)
    [7]     hand wrist         ORCA wrist joint, normalised over its range to [0, 1]
    [8:11]  x, y, z            Franka end-effector position, metres
    [11:15] qw, qx, qy, qz     Franka end-effector orientation
    [15]    grasp              hand closure scalar, 0 open ... 1 closed

The recordings store poses as [x, y, z, qx, qy, qz, qw]; RAW16 uses wxyz.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IMAGE_WIDTH, IMAGE_HEIGHT = 320, 240
CONTROL_HZ = 10.0
HAND_JOINTS = 17
WRIST_JOINT = 0  # index of the ORCA wrist joint in the 17-vector
# ORCA v2 wrist range of motion (orcahand_v2/right/config.yaml: -65 .. 35 deg).
WRIST_RANGE_RAD = (float(np.deg2rad(-65.0)), float(np.deg2rad(35.0)))

LEFT_POSE = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
LEFT = slice(0, 8)
RIGHT_POS = slice(8, 11)
RIGHT_QUAT = slice(11, 15)
WRIST_SLOT = 7
GRASP_SLOT = 15

# How each recorded camera becomes a 320x240 policy view.
#   crop  = [top, bottom, left, right] in source pixels (None keeps the full frame)
#   rot90 = number of counter-clockwise quarter turns applied after the crop
# The front camera is stored upright in portrait (960x540). Dropping the top 240
# rows (ceiling) leaves 720x540, which turned on its side is exactly 4:3.
#   depth_aligned = whether the recorded depth of this camera is registered to its color image. The front
#   OAK-D publishes depth aligned to color; the wrist camera is an Orbbec Gemini 305 (published as
#   oakd_wrist_view) whose depth comes from its own sensor and field of view, NOT aligned to color.
DEFAULT_CAMERAS = {
    "head": {"source": "oakd_front_view", "crop": [240, 960, 0, 540], "rot90": 1, "depth_aligned": True},
    "wrist_1": {"source": "oakd_wrist_view", "crop": None, "rot90": 0, "depth_aligned": False},
}


def preprocess_image(image, spec):
    """uint8 HWC RGB frame from a recording or a live topic -> 240x320x3 policy view."""
    image = np.asarray(image)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a uint8 HWC RGB image")
    crop = spec.get("crop")
    if crop is not None:
        top, bottom, left, right = (int(v) for v in crop)
        if not (0 <= top < bottom <= image.shape[0] and 0 <= left < right <= image.shape[1]):
            raise ValueError(f"Crop {crop} does not fit an image of shape {image.shape}")
        image = image[top:bottom, left:right]
    turns = int(spec.get("rot90", 0)) % 4
    if turns:
        image = np.rot90(image, turns)
    image = cv2.resize(np.ascontiguousarray(image), (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(image)


def preprocess_depth(depth, spec, color_shape):
    """uint16 HW depth (mm, 0 = invalid) -> 240x320 view with the same crop / rotation as preprocess_image.

    The color crop is scaled by depth/color size. For a camera with depth_aligned (OAK-D) the result is
    pixel-aligned with the color view; otherwise (Orbbec wrist) it only shares the orientation and framing
    convention. Nearest-neighbour resizing keeps invalid pixels from mixing with valid ones.
    """
    depth = np.asarray(depth)
    if depth.dtype != np.uint16 or depth.ndim != 2:
        raise ValueError("Expected a uint16 HW depth image")
    crop = spec.get("crop")
    if crop is not None:
        sy, sx = depth.shape[0] / color_shape[0], depth.shape[1] / color_shape[1]
        top, bottom = round(crop[0] * sy), round(crop[1] * sy)
        left, right = round(crop[2] * sx), round(crop[3] * sx)
        if not (0 <= top < bottom <= depth.shape[0] and 0 <= left < right <= depth.shape[1]):
            raise ValueError(f"Scaled crop {crop} does not fit a depth image of shape {depth.shape}")
        depth = depth[top:bottom, left:right]
    turns = int(spec.get("rot90", 0)) % 4
    if turns:
        depth = np.rot90(depth, turns)
    depth = cv2.resize(np.ascontiguousarray(depth), (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=cv2.INTER_NEAREST)
    return np.ascontiguousarray(depth)


def xyzw_pose_to_wxyz(pose):
    """[x, y, z, qx, qy, qz, qw] -> [x, y, z, qw, qx, qy, qz], quaternion normalised."""
    pose = np.asarray(pose, dtype=np.float64)
    quat = pose[..., [6, 3, 4, 5]]
    norm = np.linalg.norm(quat, axis=-1, keepdims=True)
    if np.any(norm < 1e-6):
        raise ValueError("Pose has a zero quaternion")
    return np.concatenate([pose[..., :3], quat / norm], axis=-1)


def wxyz_pose_to_xyzw(pose):
    pose = np.asarray(pose, dtype=np.float64)
    quat = pose[..., [4, 5, 6, 3]]
    quat = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
    return np.concatenate([pose[..., :3], quat], axis=-1)


def align_quaternion_signs(quats, reference):
    """Flip signs so the wxyz sequence is continuous and starts on the reference's hemisphere."""
    quats = np.array(quats, dtype=np.float64, copy=True)
    previous = np.asarray(reference, dtype=np.float64)
    for index in range(len(quats)):
        if np.dot(quats[index], previous) < 0:
            quats[index] = -quats[index]
        previous = quats[index]
    return quats


@dataclass
class HandMap:
    """Maps the two hand scalars of RAW16 to the 17 ORCA joint targets (radians) and back.

    In the grasp teleoperation mode every joint except the wrist is an affine
    function of the recorded grasp scalar: joints = intercept + slope * grasp.
    The converter fits slope and intercept from the demonstrations. The wrist
    joint moves independently and is carried normalised over its range.
    """
    slope: np.ndarray       # (17,), zero at the wrist index
    intercept: np.ndarray   # (17,), zero at the wrist index
    wrist_range: tuple = WRIST_RANGE_RAD

    def __post_init__(self):
        self.slope = np.asarray(self.slope, dtype=np.float64)
        self.intercept = np.asarray(self.intercept, dtype=np.float64)
        if self.slope.shape != (HAND_JOINTS,) or self.intercept.shape != (HAND_JOINTS,):
            raise ValueError("Hand map needs 17 slopes and 17 intercepts")
        self._fingers = np.arange(HAND_JOINTS) != WRIST_JOINT
        if float(self.slope[self._fingers] @ self.slope[self._fingers]) < 1e-9:
            raise ValueError("Hand map has no dependence on the grasp scalar")

    def joints(self, grasp, wrist):
        """Scalars in [0, 1] (arrays allowed) -> [..., 17] joint targets in radians."""
        grasp = np.clip(np.asarray(grasp, dtype=np.float64), 0.0, 1.0)
        wrist = np.clip(np.asarray(wrist, dtype=np.float64), 0.0, 1.0)
        out = self.intercept + grasp[..., None] * self.slope
        low, high = self.wrist_range
        out[..., WRIST_JOINT] = low + wrist * (high - low)
        return out

    def scalars(self, joints):
        """[..., 17] measured joints in radians -> (grasp, wrist), both clipped to [0, 1]."""
        joints = np.asarray(joints, dtype=np.float64)
        if joints.shape[-1] != HAND_JOINTS:
            raise ValueError("Expected 17 hand joints")
        slope = self.slope[self._fingers]
        delta = joints[..., self._fingers] - self.intercept[self._fingers]
        grasp = delta @ slope / float(slope @ slope)
        low, high = self.wrist_range
        wrist = (joints[..., WRIST_JOINT] - low) / (high - low)
        return np.clip(grasp, 0.0, 1.0), np.clip(wrist, 0.0, 1.0)

    def to_json(self):
        return {"slope": self.slope.tolist(), "intercept": self.intercept.tolist(),
                "wrist_range_rad": list(self.wrist_range)}

    @classmethod
    def from_json(cls, data):
        return cls(np.array(data["slope"]), np.array(data["intercept"]), tuple(data["wrist_range_rad"]))


def pack_raw16(arm_wxyz, grasp, wrist):
    """Arm pose(s) [..., 7] in wxyz plus the two hand scalars -> RAW16 row(s), float32."""
    arm_wxyz = np.asarray(arm_wxyz, dtype=np.float64)
    rows = np.zeros(arm_wxyz.shape[:-1] + (16,), dtype=np.float64)
    rows[..., 0:7] = LEFT_POSE
    rows[..., WRIST_SLOT] = wrist
    rows[..., 8:15] = arm_wxyz
    rows[..., GRASP_SLOT] = grasp
    return rows.astype(np.float32)


def load_meta(path):
    """Read the JSON side file the converter writes next to the Zarr recording."""
    return json.loads(Path(path).read_text())
