"""Generic aligned Zarr reader. Only the supplied dataset is opened.

RGB streams use lazy HWC episode views. Optional depth streams (data/<camera>_depth,
uint16 millimetres, 0 = no reading) use lazy [T,H,W] views in Episode.depth_views. Sequential individual frame reads cache
up to two source chunks per view. For bulk feature extraction, use np.asarray
on an episode or a contiguous episode slice to batch decompression efficiently.
"""
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import json
import numpy as np
import zarr


class RGBFrames:
    """Read-only, lazy [T,H,W,3] view of one aligned camera episode."""
    def __init__(self, array, start, stop, cache=None):
        self._array = array
        self._start = int(start)
        self._stop = int(stop)
        self._chw = len(array.shape) == 4 and array.shape[1] == 3
        height, width = array.shape[2:4] if self._chw else array.shape[1:3]
        self.shape = (self._stop - self._start, int(height), int(width), 3)
        self.dtype = np.dtype(np.uint8)
        self.ndim = 4
        self._cache = OrderedDict() if cache is None else cache

    def __len__(self):
        return self.shape[0]

    def _hwc(self, values):
        if self._chw:
            axes = (1, 2, 0) if values.ndim == 3 else (0, 2, 3, 1)
            return np.ascontiguousarray(values.transpose(axes))
        return np.ascontiguousarray(values)

    def _frame(self, index):
        index = int(index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        absolute = self._start + index
        chunk_size = int(self._array.chunks[0])
        chunk_index = absolute // chunk_size
        if chunk_index not in self._cache:
            start = chunk_index * chunk_size
            stop = min(start + chunk_size, self._array.shape[0])
            self._cache[chunk_index] = self._hwc(self._array[start:stop])
            if len(self._cache) > 2:
                self._cache.popitem(last=False)
        self._cache.move_to_end(chunk_index)
        return self._cache[chunk_index][absolute % chunk_size]

    def __getitem__(self, key):
        if isinstance(key, tuple):
            temporal, spatial = key[0], key[1:]
            values = self[temporal]
            return values[spatial] if isinstance(temporal, (int, np.integer)) else values[(slice(None),) + spatial]
        if isinstance(key, (int, np.integer)):
            return self._frame(key)
        if isinstance(key, slice):
            start, stop, step = key.indices(len(self))
            if step == 1:
                return self._hwc(self._array[self._start + start:self._start + max(start, stop)])
            indices = np.arange(len(self))[key]
        else:
            indices = np.arange(len(self))[key]
        indices = np.asarray(indices)
        if indices.size == 0:
            return np.empty((0,) + self.shape[1:], dtype=self.dtype)
        return np.stack([self._frame(index) for index in indices.reshape(-1)]).reshape(indices.shape + self.shape[1:])

    def __array__(self, dtype=None, copy=None):
        values = self[:]
        if dtype is not None:
            values = values.astype(dtype, copy=False)
        return values.copy() if copy else values


class DepthFrames(RGBFrames):
    """Read-only, lazy [T,H,W] uint16 view of one aligned depth episode (millimetres, 0 = no reading)."""
    def __init__(self, array, start, stop, cache=None):
        if len(array.shape) != 3:
            raise ValueError("Depth arrays must be [T, H, W]")
        self._array = array
        self._start = int(start)
        self._stop = int(stop)
        self._chw = False
        self.shape = (self._stop - self._start, int(array.shape[1]), int(array.shape[2]))
        self.dtype = np.dtype(np.uint16)
        self.ndim = 3
        self._cache = OrderedDict() if cache is None else cache


@dataclass
class Episode:
    index: int
    rgb: RGBFrames
    actions: np.ndarray
    states: Optional[np.ndarray] = None
    rgb_views: Optional[dict] = None
    episode_id: Optional[str] = None
    action_provenance: str = "stored_target"
    depth_views: Optional[dict] = None  # camera name -> DepthFrames, when the recording has depth

    @property
    def id(self):
        return self.episode_id


def _open(demonstrations):
    path = Path(demonstrations)
    if not path.exists():
        raise FileNotFoundError(path)
    group = zarr.open_group(str(path), mode="r")
    ends = np.asarray(group["meta/episode_ends"], dtype=np.int64)
    if ends.ndim != 1 or len(ends) == 0 or ends[0] <= 0 or np.any(np.diff(ends) <= 0):
        raise ValueError("Episode ends must be a nonempty, strictly increasing positive vector")
    total = int(ends[-1])
    for name in ("action", "state", "head_camera"):
        if group[f"data/{name}"].shape[0] != total:
            raise ValueError(f"Row alignment mismatch for {name}")
    return group, ends


def iter_episodes(demonstrations):
    """Yield every selected episode in recorded order, with no subsampling."""
    group, ends = _open(demonstrations)
    ids = group.attrs.get("episodes", [])
    if isinstance(ids, str):
        ids = json.loads(ids)
    if ids and len(ids) != len(ends):
        raise ValueError("Episode identifier count does not match episode boundaries")
    actions = np.asarray(group["data/action"], dtype=np.float32)
    states = np.asarray(group["data/state"], dtype=np.float32)
    if actions.shape != (int(ends[-1]), 16) or states.shape != actions.shape:
        raise ValueError("Expected aligned RAW16 state/action arrays")
    aliases = {"head": "head_camera", "wrist_1": "wrist_1_camera", "wrist_2": "wrist_2_camera"}
    cameras = {alias: group[f"data/{name}"] for alias, name in aliases.items() if f"data/{name}" in group}
    for alias, camera in cameras.items():
        if camera.shape[0] != int(ends[-1]) or np.dtype(camera.dtype) != np.dtype(np.uint8):
            raise ValueError(f"Invalid camera alignment or dtype for {alias}")
    depths = {alias: group[f"data/{alias}_depth"] for alias in aliases if f"data/{alias}_depth" in group}
    for alias, depth in depths.items():
        if (len(depth.shape) != 3 or depth.shape[0] != int(ends[-1])
                or np.dtype(depth.dtype) != np.dtype(np.uint16)):
            raise ValueError(f"Invalid depth alignment or dtype for {alias}")
    caches = {alias: OrderedDict() for alias in cameras}
    depth_caches = {alias: OrderedDict() for alias in depths}
    start = 0
    for index, end in enumerate(ends):
        stop = int(end)
        views = {alias: RGBFrames(camera, start, stop, caches[alias]) for alias, camera in cameras.items()}
        depth_views = {alias: DepthFrames(depth, start, stop, depth_caches[alias]) for alias, depth in depths.items()}
        yield Episode(index=index, episode_id=ids[index] if ids else str(index),
                      rgb=views["head"], actions=actions[start:stop],
                      states=states[start:stop], rgb_views=views,
                      action_provenance="stored_target",
                      depth_views=depth_views or None)
        start = stop


def first_observation(demonstrations):
    return next(iter_episodes(demonstrations)).rgb[0].copy()


def first_observation_views(demonstrations):
    return {name: frames[0].copy() for name, frames in next(iter_episodes(demonstrations)).rgb_views.items()}


def first_initial_state(demonstrations):
    return next(iter_episodes(demonstrations)).states[0].copy()
