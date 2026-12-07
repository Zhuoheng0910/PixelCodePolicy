"""Generic real-platform observation packet."""
from dataclasses import dataclass
from typing import Mapping, Optional
import numpy as np


@dataclass
class Observation:
    rgb: Optional[np.ndarray]
    initial_state: Optional[np.ndarray] = None
    robot_state: Optional[np.ndarray] = None
    rgb_views: Optional[Mapping[str, np.ndarray]] = None
    robot_state_mode: str = "current"
    timestamp: Optional[float] = None
    action_index: Optional[int] = None
    # Optional depth per camera view: uint16 [H, W] millimetres, prepared like the RGB view
    # of the same name; 0 marks pixels without a depth reading. Whether it is pixel-aligned
    # with that RGB view depends on the camera (see the platform notes).
    depth_views: Optional[Mapping[str, np.ndarray]] = None

    def __getitem__(self, name):
        if name not in self.__dataclass_fields__:
            raise KeyError(name)
        return getattr(self, name)

    def get(self, name, default=None):
        return getattr(self, name, default)
