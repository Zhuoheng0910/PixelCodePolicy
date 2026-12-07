# Platform notes for this recording (interface facts only)

Optional addendum to the prompt. It describes how this robot is mapped onto the
generic RAW16 interface. It says nothing about the task.

## Robot
One Franka arm with an ORCA dexterous hand. There is no second arm.

## RAW16 layout on this platform
| Slots | Content |
| --- | --- |
| 0:7 | unused: constant `[0, 0, 0, 1, 0, 0, 0]`. Return these values unchanged. |
| 7 | hand wrist joint, normalised over its range to [0, 1] |
| 8:11 | end-effector position x, y, z in metres, in the robot base frame: +x forward from the base, +y to the robot's left, +z up |
| 11:15 | end-effector orientation, unit quaternion wxyz |
| 15 | hand closure, 0 open ... 1 closed. The recorded commands span the full range [0, 1]. |

The adapter expands slots 7 and 15 into the 17 hand joint targets.
`state` holds measured values, `action` the commanded targets of the same step
(`action_provenance = "stored_target"`). Commands lead the measured pose by a
few centimetres while the arm moves.

## Timing
Observations and actions run at 10 Hz (not 15 Hz). One action is issued per 100 ms.

## Cameras (uint8 RGB, 320x240)
- `head`: fixed external camera. The image is rotated by 90 degrees: the table
  surface is vertical in the image and the robot base is at the top.
- `wrist_1`: camera mounted on the hand. Its image is also rotated.

Declare the views you use in `manifest.json` under `observation_cameras`.

## Runtime environment on the robot
Python 3.12, NumPy 1.26, SciPy 1.17, OpenCV 5.0. Use only APIs available in both
this environment and the fitting environment (Python 3.10, NumPy 1.23, OpenCV 4.11).
Load fitted parameters from `.npz` / `.json`, not pickles.

## Manifest
Set `"action_schema": "rwr_single_arm_orca_grasp_in_raw16_v1"` and
`"execution_prefix"` to the number of actions to execute per predicted chunk.
