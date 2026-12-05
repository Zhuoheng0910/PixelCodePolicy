# Robust Task-Aware Pixel Policy from Demonstrations

Build a robust, executable robot policy from the supplied demonstrations. Use a lightweight **TAMP-inspired structure** to organize reusable skills, verify meaningful outcomes, and support replanning when necessary.

**The primary objective is reliable task completion across diverse manipulation tasks.** Autonomously discover task goals, robust visual features, motion constraints, and suitable controllers from demonstration evidence.

The final policy must be interpretable, non-neural Python code, without pretrained perception models, neural policies, or manually provided task solutions.

Prioritize **robust feature discovery, accurate complete motions, and stable execution** over architectural complexity.

## Inputs & Objective

- **Demonstrations:** `dataset/tower.zarr`
- **Interface:** See the accompanying technical interface.
- **Output:** `runs/tower/candidate_3`

Read the complete specified dataset using `pixel_policy.demonstrations.iter_episodes(demonstrations_path)`. Verify and record its episode count and identifiers. Do not silently substitute or subsample demonstrations.

At every policy decision, predict the next 16 RAW16 robot actions:

`policy(current_rgb, measured_robot_state) -> actions [16, 16]`

The policy maintains its history internally from earlier observations and issued commands; it is not supplied by the environment.

Each action contains xyz position, unit wxyz quaternion, and gripper command for both robot arms. Preserve the existing execution and observation cadence.

**Information boundary:** While writing and fitting the policy, use only the specified demonstrations and generic interface/adapter code. Do not inspect existing task policies, simulator task/expert implementations, privileged task metadata, task descriptions, or previous rollout results. Rollout evaluation requires separate authorization and a frozen candidate.

## 1. Understand the Task & Discover Skills

Analyze the demonstrations to infer:

- **Task goals:** Relevant entities, identities, positions, orientations, spatial relationships, and desired outcomes.
- **Execution constraints:** Grasp consistency, contact geometry, motion ordering, bimanual coordination, and relationships to preserve.
- **Avoidance constraints:** Undesirable contacts or object movements.
- **Subskills:** Preconditions, subgoals, expected effects, completion evidence, and dependencies.
- **Precision-critical intervals:** Motions where small position, orientation, contact, or gripper-timing errors may affect success.

Express important goals and constraints as measurable geometric or state-based relationships when supported by the data. Distinguish necessary requirements from incidental patterns and uncertain hypotheses.

**Use task understanding to guide feature selection, action fitting, and trajectory accuracy**, rather than turning approximate constraints into strict runtime gates.

Segment and align corresponding skills across demonstrations using RGB, robot states, actions, and interaction events. Preserve variable durations and distinct motion modes. Do not assume fixed objects, skill counts, arm roles, or task-specific primitives.

Before fitting, audit observation/action alignment, coordinate frames, units, quaternion ordering, gripper semantics, and recorded-command versus measured-pose meanings.

## 2. Discover, Compare & Validate Robust Visual Features

**Robust feature discovery is a primary requirement, not an implementation detail.**

Autonomously identify explicit, interpretable features that reliably support the task's actual decisions: object identification, correspondence, target selection, geometric control, interaction monitoring, and outcome verification.

Explore appropriate classical vision and numerical methods, for example:

- **Appearance:** HSV/Lab, color distributions, template matching, normalized descriptors, shape descriptors.
- **Geometry:** Contours, edges, PCA, corners, keypoints, dimensions, orientation, relative positions.
- **Correspondence:** SIFT/ORB, local matching, affine/homography transforms, RANSAC, fitted cross-view mappings.
- **Temporal reasoning:** Optical flow, tracking, motion consistency, historical geometry.
- **Visual-to-robot geometry:** Relative pose estimation, coordinate transformations, calibration, fitted geometric mappings.

These are suggestions, not mandatory algorithms. Select or combine methods based on the specific demonstrations rather than applying the same feature extractor to every task.

### Cross-Demonstration Feature Reliability

**Do not accept a feature merely because it works on a few selected images.**

Systematically compare its behavior across multiple demonstrations and the relevant skill phases. Validate:

- **Detection stability:** Does it reliably identify the intended feature across demonstrated configurations, viewpoints, appearances, and occlusions?
- **Semantic correctness:** Does it distinguish the correct object, target, or correspondence rather than merely detecting something visually similar?
- **Geometric accuracy:** Are the measured positions, orientations, and relationships sufficiently precise for the actions that depend on them?
- **Temporal consistency:** Does the feature behave consistently across observations and interactions, accounting for camera and robot motion?
- **Confidence reliability:** Can the policy recognize ambiguous, incorrect, or missing detections rather than confidently accepting them?

Evaluate features according to the **decisions and actions they support**, not just detection availability. Compare alternatives using held-out demonstrations and relevant intermediate frames.

Prefer a smaller set of reliable, discriminative features over a larger set of weak or unstable measurements. If a feature is unreliable, improve or replace its representation before compensating with arbitrary control heuristics.

### Camera Usage & Causal Feature Memory

Use only camera streams available in both the demonstrations and runtime interface.

Head cameras may provide global geometry. Wrist cameras may assist with local alignment, grasp/contact states, and interaction verification. Account for wrist-camera motion when interpreting visual changes. Wrist-based action correction is optional and must be supported by evidence.

Maintain a compact shared **causal Feature State** containing current features, reliable historical geometry, measured robot state, and execution history.

**Feature updates must be confidence-aware and geometrically consistent:**

- Update estimates using new observations only when their identity, geometry, and reliability are sufficiently supported.
- Preserve previously reliable estimates through temporary occlusion or ambiguous observations.
- Correct or invalidate old estimates when stronger evidence contradicts them or interactions may have changed their validity.
- Track source, observation age, confidence, and validity where relevant; never represent stale geometry as a fresh detection.
- Avoid large or inconsistent motion corrections caused by uncertain feature updates.

Confidence and update rules should be calibrated against demonstration evidence rather than arbitrary image scores. Do not permanently freeze historical estimates when reliable new observations become available.

Use the same feature extraction and update logic during fitting and deployment, respecting the actual observation cadence. Never use future observations to construct earlier Feature States.

## 3. Learn Accurate, Stable & Reusable Skill Controllers

For each skill, choose an appropriate action-generation method based on the demonstrations:

- Retrieval and geometric adaptation.
- Regression to actions or motion parameters.
- Parameterized trajectories or movement primitives.
- Visual servoing or feedback control.
- Hybrid approaches.

**Do not force a particular method.** Prefer simple, stable, interpretable controllers supported by cross-demonstration validation.

Fit each skill using its own **causal entry Feature State** and aligned action segment. Reliable earlier observations may contribute through memory, but later skills must not be fitted solely from episode-initial features.

Generate accurate complete trajectories while preserving:

- Position and orientation throughout motion, especially precision-critical intervals.
- Object-relative geometry, grasp offsets, contact relationships, and motion direction.
- Arm roles, bimanual coordination, motion phases, and gripper timing.
- Execution/avoidance constraints and cross-skill physical consistency.

When an object remains grasped across skills, maintain its object-to-gripper relationship. Switching references or controllers must preserve compatible interaction geometry.

**Validate complete trajectories on held-out demonstrations, not just endpoints.** Check intermediate position/orientation errors, interaction geometry, numerical conditioning, extrapolation, and demonstrated motion support.

Finite outputs, smooth trajectories, and accurate endpoints alone do not establish a reliable controller. Prefer improving geometry and action fitting over masking errors with loose completion thresholds or arbitrary clipping.

### Stable Skill Execution

**Prioritize reliable skill-entry planning and consistent execution over frequent online corrections.**

Each skill should normally:

1. Initialize from the current reliable Feature State and measured robot state.
2. Generate a complete, accurate motion trajectory.
3. Execute consistently while preserving completed progress.
4. Verify meaningful outcomes near appropriate skill boundaries.

**A planned motion segment may execute without visual correction at every action.**

Use measured robot state and actual issued-command history to estimate execution progress and maintain trajectory continuity. Do not confuse issued actions with measured attainment.

Do not repeatedly regenerate trajectories because of minor tracking deviations or unreliable visual changes.

Adjust remaining motion only when new evidence is sufficiently reliable, task-relevant, and the correction is supported by the demonstrated behavior. Continuous feedback is allowed when clearly beneficial and validated.

Distinguish continuing unfinished motion from restarting a skill. Restart only when the current state supports a valid new invocation; do not automatically reset progress because of execution error.

## 4. Reliable Execution & Lightweight TAMP

Use TAMP primarily for **skill composition, task-aware verification, and occasional supported replanning**.

At each policy decision:

1. Update relevant Feature State using current observations and measured robot state.
2. Maintain the active skill and estimate its execution progress.
3. Generate the next 16 actions from the planned motion, applying only justified corrections.
4. At meaningful skill boundaries, verify expected effects and select the next applicable skill.
5. Reconsider the plan earlier only when reliable evidence indicates significant failure, invalid applicability, or a safety concern.

### Task-Aware Verification

Distinguish **trajectory progress, measured robot attainment, and actual task effects**.

Skill completion should reflect meaningful task outcomes, not merely elapsed time, gripper commands, or final wrist positions. A correct endpoint must not conceal a missed critical interaction.

Use task-relevant geometric relationships, reliable visual evidence, measured robot state, and causal history to assess outcomes.

**Avoid unnecessarily strict runtime gates.** Occlusion, noisy detections, or minor deviations should not interrupt supported nominal execution. Missing evidence remains `unknown`, not automatically failure or success.

Use inferred task constraints primarily to improve motion and guide verification. Safety-critical constraints remain strict.

### Skill Reuse & Replanning

Prefer completing the current skill before replanning. When necessary, select a supported retry, earlier skill, or next skill according to current conditions and task progress.

Every valid reinvocation must use updated Feature State and recomputed motion. Do not impose arbitrary skill-visit limits or permanent holds that block supported progress.

Prevent unproductive repetition based on lack of progress, unsupported configurations, and documented execution budgets. Do not invent unsupported recovery behavior.

A linear skill graph is acceptable when supported by the demonstrations. Learned conditions must genuinely influence transitions without unnecessary planning complexity.

**TAMP must support reliable task completion, not repeatedly interrupt otherwise valid execution.**

## 5. Implementation & Offline Validation

Follow the accompanying technical interface:

```python
def load_policy(bundle_dir): ...

class Policy:
    def reset(self): ...
    def predict(self, observation, horizon=16): ...
    def on_action_issued(self, action): ...
    def get_debug_state(self): ...
```

Use authorized current RGB observations and measured robot state at each policy decision. Document any interface mismatch and make only necessary authorized generic changes.

Return finite `[horizon,16]` RAW16 actions with valid xyz positions, unit wxyz quaternions, and gripper values in `[0,1]`.

Record only actually issued commands, not unexecuted predictions. Preserve the existing adapter, low-level controller, and execution cadence. Reset episode-specific memory, features, skill progress, and cached plans.

### Deliverables

Save `policy.py`, reproducible `fit.py`, fitted parameters, learned task/skill structure, `manifest.json`, `fit_report.json`, and an English `README.md`.

Document inferred goals and constraints, discovered features, cross-demonstration reliability, critical motion intervals, controller fitting, execution assumptions, and known limitations.

### Required Offline Checks

1. **Feature robustness:** Validate detection, identity matching, geometric accuracy, temporal stability, and confidence across held-out demonstrations.
2. **Feature updates:** Test reliable updates, ambiguous detections, occlusion handling, historical estimate preservation, and correction/invalidation from contradictory evidence.
3. **Motion accuracy:** Evaluate complete trajectories, precision-critical intervals, orientations, interaction geometry, gripper timing, and cross-skill consistency.
4. **Controller stability:** Check numerical conditioning, extrapolation, demonstrated motion support, and sensitivity to relevant versus irrelevant feature changes.
5. **Execution continuity:** Test partial execution and remaining-motion generation from recorded intermediate measured states, without assuming perfect tracking.
6. **TAMP:** Verify task-effect checks, appropriate skill transitions, supported retries, and avoidance of unnecessary restarts or stopping.
7. **Interface:** Validate RAW16 outputs, reset, issued-command history, partial chunks, and terminal behavior.

Exclude held-out demonstrations from fitting and model selection, then refit final parameters on all supplied data. Distinguish ideal tracking from measured execution; unlabelled perturbations establish numerical stability, not successful physical recovery.

Offline validation does not establish autonomous rollout success. Keep separately authorized rollout results outside the policy bundle.

**Final requirement:** Deliver a complete, fitted, executable policy—not merely a task graph or design proposal.

**Prioritize robust, cross-demonstration-validated visual features; accurate, stable skill trajectories; and confidence-aware geometric updates. Allow planned motion segments to execute consistently when appropriate, and use lightweight TAMP for meaningful transitions and supported replanning. The primary goal is reliable task completion, not architectural complexity.**

---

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
