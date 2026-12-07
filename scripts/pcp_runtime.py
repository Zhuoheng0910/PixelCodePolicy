"""Minimal runtime for released Pixel Code Policy programs.

A released policy is a directory written by the coding agent. It contains
``policy.py`` with ``load_policy(bundle_dir)``, a ``manifest.json`` and the
fitted parameter files that the manifest declares with SHA-256 hashes.

This module loads such a directory, builds the observation packet the policy
expects and checks the action chunk it returns. It contains no robot driver:
sending the actions to a robot (or simulator) is up to the caller.

Load one policy per Python process. Policies ship their own helper modules
(for example ``geometry.py``), and different policies may use the same
module names.
"""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    # The generic interface package given to the coding agent.
    sys.path.insert(0, str(REPO_ROOT))
from pixel_policy.observation import Observation  # noqa: E402

IMAGE_SIZE = (320, 240)  # (width, height) of every RGB view at the policy interface
GRIPPERS = (7, 15)  # gripper entries of a RAW16 row
QUATERNIONS = (slice(3, 7), slice(11, 15))  # left and right wxyz quaternions


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def restore_compressed_artifacts(bundle_dir):
    """Unpack declared artifacts that are stored as ``<name>.gz`` in this repository.

    GitHub rejects files above 100 MB, so a few large diagnostic records are kept
    gzip-compressed. The restored file must match the hash in the manifest.
    """
    bundle_dir = Path(bundle_dir)
    manifest = json.loads((bundle_dir / "manifest.json").read_text())
    restored = []
    for name, digest in (manifest.get("artifacts") or {}).items():
        target = bundle_dir / name
        packed = target.with_name(target.name + ".gz")
        if target.exists() or not packed.exists():
            continue
        partial = target.with_name(target.name + ".partial")
        with gzip.open(packed, "rb") as source, open(partial, "wb") as sink:
            shutil.copyfileobj(source, sink)
        if sha256(partial) != digest:
            partial.unlink()
            raise ValueError(f"{packed} does not restore the declared {name}")
        partial.rename(target)
        restored.append(name)
    return restored


def verify_artifacts(bundle_dir):
    """Check that every artifact declared in the manifest is present and unchanged."""
    bundle_dir = Path(bundle_dir)
    manifest = json.loads((bundle_dir / "manifest.json").read_text())
    for name, digest in (manifest.get("artifacts") or {}).items():
        path = bundle_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"Declared artifact is missing: {path}")
        if sha256(path) != str(digest).lower():
            raise ValueError(f"Declared artifact was modified: {path}")
    return manifest


def load_bundle(bundle_dir):
    """Load a released policy directory. Returns ``(policy, manifest)``."""
    bundle_dir = Path(bundle_dir).expanduser().resolve()
    restore_compressed_artifacts(bundle_dir)
    manifest = verify_artifacts(bundle_dir)
    file_name, function_name = manifest.get("entrypoint", "policy.py:load_policy").split(":")
    module_name = "pcp_bundle_" + hashlib.sha256(str(bundle_dir).encode()).hexdigest()[:12]
    spec = importlib.util.spec_from_file_location(
        module_name, bundle_dir / file_name, submodule_search_locations=[str(bundle_dir)])
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {bundle_dir / file_name}")
    if str(bundle_dir) not in sys.path:
        sys.path.insert(0, str(bundle_dir))  # policies import their own helper modules
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    policy = getattr(module, function_name)(bundle_dir)
    for method in ("reset", "predict", "on_action_issued"):
        if not callable(getattr(policy, method, None)):
            raise TypeError(f"Policy lacks the required method {method}()")
    return policy, manifest


def prepare_image(image):
    """uint8 HWC RGB at 320x240 (PIL bilinear resize when needed)."""
    image = np.asarray(image)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("Images must be uint8 HWC RGB arrays")
    if image.shape[:2] != (IMAGE_SIZE[1], IMAGE_SIZE[0]):
        image = np.asarray(Image.fromarray(image).resize(IMAGE_SIZE, Image.Resampling.BILINEAR))
    return np.ascontiguousarray(image)


def prepare_depth(depth):
    """uint16 HW depth in millimetres at 320x240 (nearest-neighbour resize when needed; 0 = no reading)."""
    depth = np.asarray(depth)
    if depth.dtype != np.uint16 or depth.ndim != 2:
        raise ValueError("Depth images must be uint16 HW arrays in millimetres")
    if depth.shape != (IMAGE_SIZE[1], IMAGE_SIZE[0]):
        depth = np.asarray(Image.fromarray(depth).resize(IMAGE_SIZE, Image.Resampling.NEAREST), dtype=np.uint16)
    return np.ascontiguousarray(depth)


def prepare_state(state):
    """Measured RAW16 state: [left xyz, left wxyz, left gripper, right xyz, right wxyz, right gripper].

    Positions are in metres. Quaternions are normalized here. Grippers must already
    be mapped to [0, 1] (0 open, 1 closed for the released robots' conventions).
    """
    state = np.asarray(state, dtype=np.float32).copy()
    if state.shape != (16,) or not np.isfinite(state).all():
        raise ValueError("Expected one finite RAW16 state with 16 values")
    for part in QUATERNIONS:
        norm = np.linalg.norm(state[part])
        if norm <= np.finfo(np.float32).eps:
            raise ValueError("Robot state has a zero quaternion")
        state[part] /= norm
    if np.any(state[list(GRIPPERS)] < 0) or np.any(state[list(GRIPPERS)] > 1):
        raise ValueError("Gripper readings must be mapped to [0, 1]")
    return np.ascontiguousarray(state)


def make_observation(manifest, head_rgb, robot_state, views=None, first=False,
                     action_index=None, timestamp=None, depth=None):
    """Build the observation for one policy decision.

    ``views`` maps the camera names declared in ``manifest["observation_cameras"]``
    (for example ``head``, ``wrist_1``) to images. ``depth`` maps the camera names declared
    in ``manifest["observation_depth"]`` to uint16 depth images in millimetres, aligned with
    the RGB view of the same name. ``first`` marks the first decision of an episode, which
    also receives ``initial_state`` when the manifest asks for it. ``action_index`` is the
    number of actions issued so far in the episode.
    """
    state = prepare_state(robot_state)
    declared = manifest.get("observation_cameras")
    rgb_views = None
    if declared is not None:
        views = dict(views or {})
        views.setdefault("head", head_rgb)
        missing = [name for name in declared if name not in views]
        if missing:
            raise ValueError(f"Missing camera views {missing}; this policy declares {declared}")
        rgb_views = {name: prepare_image(views[name]) for name in declared}
    depth_views = None
    declared_depth = manifest.get("observation_depth")
    if declared_depth:
        depth = dict(depth or {})
        missing = [name for name in declared_depth if name not in depth]
        if missing:
            raise ValueError(f"Missing depth views {missing}; this policy declares {declared_depth}")
        depth_views = {name: prepare_depth(depth[name]) for name in declared_depth}
    mode = manifest.get("robot_state_mode", "bootstrap_only")
    return Observation(
        rgb=prepare_image(head_rgb),
        initial_state=state.copy() if first and manifest.get("initial_state", False) else None,
        robot_state=state.copy() if mode == "current" else None,
        rgb_views=rgb_views,
        depth_views=depth_views,
        robot_state_mode=mode,
        action_index=action_index,
        timestamp=timestamp,
    )


def check_actions(actions, horizon=16):
    """Validate one action chunk: finite RAW16 rows, unit quaternions, grippers in [0, 1]."""
    actions = np.asarray(actions, dtype=np.float64)
    if actions.shape != (horizon, 16) or not np.isfinite(actions).all():
        raise ValueError(f"Expected finite actions of shape ({horizon}, 16), got {actions.shape}")
    if np.any(actions[:, list(GRIPPERS)] < 0) or np.any(actions[:, list(GRIPPERS)] > 1):
        raise ValueError("Gripper commands must lie in [0, 1]")
    for part in QUATERNIONS:
        if not np.allclose(np.linalg.norm(actions[:, part], axis=1), 1.0, atol=1e-3):
            raise ValueError("Actions contain a non-unit quaternion")
    return actions


def debug_state(policy):
    """The policy's optional JSON-safe diagnostics (stage, progress, terminal flag, ...)."""
    method = getattr(policy, "get_debug_state", None)
    return method() if callable(method) else {}
