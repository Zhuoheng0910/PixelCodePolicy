# Technical interface

## Demonstrations
Read all selected episodes with
pixel_policy.demonstrations.iter_episodes(demonstrations_path).
Each episode has an index, RGB observations and aligned robot
action targets. Preserve episode boundaries and record episode
counts and identifiers. RGB arrays are uint8 HWC.

For the RoboTwin HDF5 recordings, pair RGB at frame t with the
measured end-effector pose and gripper state at t+1. Drop the
last image, which has no successor target. These targets are
successor measured states, not logged collection-time commands.
The initial robot state must align with the first image.
The generic reader also supports aligned Zarr observations and
stored targets. Interpret target provenance from the dataset.

## Runtime interface
A policy directory contains policy.py, a manifest and the
declared local fitted parameters.

def load_policy(bundle_dir): ...

class Policy:
    def reset(self): ...
    def predict(self, observation, horizon=16): ...
    def on_action_issued(self, action): ...
    # Optional JSON-safe diagnostic hook
    def get_debug_state(self): ...

Observation.rgb is the current RGB image.
Observation.robot_state is the current measured robot state.
For the reported RoboTwin setting, the RGB observation comes
from the head camera and the robot state is a float32 RAW16
vector. The optional initial_state is a first-decision
bootstrap field aligned with the initial observation.
Other backends may expose named RGB camera views when those
views are present in both the demonstration and runtime data.

Some recordings also store depth for a camera view. The reader
then provides Episode.depth_views: camera name -> uint16 [T,H,W]
depth in millimetres, prepared like the RGB view of that name;
0 marks pixels without a reading. At runtime a policy receives
Observation.depth_views for the camera names it lists under
"observation_depth" in its manifest (omit it to use no depth).
Whether a depth view is pixel-aligned with its RGB view is a
property of the platform; check it before relying on it.
The generic interface also supports historical first-frame
and bootstrap-only compatibility modes.

The program itself maintains any task progress, historical
features and issued-command history. The environment does not
supply task progress or object state. Reset clears episode-
specific state.

## Action targets
Return exactly horizon finite floating-point rows, each with
16 values in the following order:
[left x,y,z, left qw,qx,qy,qz, left gripper,
 right x,y,z, right qw,qx,qy,qz, right gripper]

Positions are absolute end-effector coordinates in meters.
Orientations are unit quaternions in wxyz order. The gripper
value lies in [0,1]. The quaternions q and -q represent the
same orientation. The standard horizon is 16.

The adapter may execute only a prefix of a predicted chunk.
on_action_issued is called only for a target actually issued.
A command accepted by the execution interface does not
establish that the robot reached that target. Use measured
robot state to assess attainment. Preserve the platform's
execution and observation cadence.

## Policy artifacts and offline checks
Save the policy, reproducible fitting code, fitted parameters,
manifest, fitting report, data and source provenance, and an
implementation README. Declare the artifact hashes and use
local relative paths to load fitted parameters. Keep rollout
records separate from the demonstrations used to write the policy.

The generic offline validator checks loading, reset, declared
observations, action shape and values, and issued-command
callbacks using recorded observations. It does not simulate
physical tracking or establish rollout success. Environment
evaluation uses the completed policy through the native
platform adapter.
