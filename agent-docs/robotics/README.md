# Robotics

Halo's robot post-training stores every episode as one versioned record, whatever produced it: a RoboCasa365
demonstration, a policy rollout, or a rollout with corrective feedback. SFT, RL and evaluation read the same
record, so a trajectory collected for evaluation can train a policy without conversion. The simulator runs in
its own environment behind an HTTP server: [RoboCasa simulator server](robocasa-simulator.md). Demonstrations
arrive through an export and an ingestion step: [RoboCasa demonstrations](demonstrations.md). Qwen3.5 and Ministral 3
act as [chat policies](chat-policies.md).

## Episode records

`halo/robotics/schema.py` defines the records as frozen dataclasses.

| Record | Holds |
|---|---|
| `EpisodeSpec` | task, scene split, seed, horizon, cameras and frame size; `scene` holds RoboCasa's `ep_meta` when an exact scene is rebuilt instead of drawn from the seed, and a recorded demonstration has a scene and no seed |
| `RobotObservation` | the frames (as `ImageRef`s), the named state vectors in the simulator's own frames and order, and the instruction shown before step `step_index` |
| `ActionSpec` | the action vector the simulator executes: named components that tile it, bounds, control frequency |
| `PolicyOutput` | one policy call: the predicted action chunk, sampling settings, sampled token ids and log-probabilities (token policies) or per-element action log-densities (continuous policies), and whether it decoded to a valid action |
| `PolicyDecision` | a call made before a step: the digest of its exact input, the rendered prompt ids, the feedback it was shown, and how many actions of its chunk ran |
| `FeedbackEvent` | a corrective instruction with its mode (`rule`, `vlm`, `self`, `oracle`), trigger, source, the steps it read and whether it used privileged simulator state |
| `RobotTransition` | one executed step: observation before it, executed action, native success after it, reward terms, and the decision and chunk offset that produced it |
| `RobotTrajectory` | the episode: source, spec, action spec, steps, decisions, feedback, final observation, termination, success, initial-state digest and provenance |

Each record checks its invariants on construction, so a trajectory that loads is consistent:

- Steps are numbered from 0 in order and stay within the horizon, and every executed action is inside the `ActionSpec` bounds.
- `success` equals the native success the last step reported. A `demonstration` or `recovery_demonstration` must succeed; record a failed episode as a `policy_rollout`.
- In a rollout, every step names a decision, and a decision's executed offsets 0 to `executed_steps - 1` run on consecutive steps starting at its own `step_index`.
- A decision conditions only on feedback issued at or before its step. `oracle` feedback is always `privileged`.
- Reward terms live on the steps and feedback lives in its own list; feedback never writes a reward.

## JSON envelope and versions

`to_json_dict` wraps a record as `{"schema_version": "1.0", "type": "<Record>", "data": {...}}`, and
`from_json_dict` reads it back. A reader accepts its own major version at an equal or older minor, and raises on
a newer one, an unknown or missing field, or a value of the wrong type. `to_json_dict` makes the same checks
against each field's annotation, so a record holding a value the reader would refuse (a float in an `int` field, an
integer in a `bool` field, a string outside a `Literal`) raises on write instead of leaving the immutable store a
file it cannot read. Numbers round-trip bit for bit, including float32 values widened to float64. NaN and infinity
are refused on write. A `float` field holding an integer is written as a float, so a record read back writes the
same bytes whether its producer passed `20` or `20.0`.

## Stores and manifests

`halo/robotics/artifacts.py` stores episodes by content:

- `ImageStore` names a frame by the sha256 of its shape and uint8 pixels and keeps it as lossless PNG. Reading
  re-hashes the decoded pixels, so a changed or swapped file raises instead of feeding a policy the wrong frame.
  A frame file another writer stored first stays, whatever its PNG bytes, since the name covers the pixels.
- `TrajectoryStore` writes one canonical JSON file per trajectory beside its `images/` store. It refuses a
  trajectory whose frames are not stored, and rewriting an id with different content raises. A record is
  published with a hard link, which never replaces a file, so of two writers racing on a new id the second
  compares against the first.
- `ArtifactManifest` lists files by path, size and sha256; its `digest` names the whole list. `verify_manifest`
  raises when a listed file is missing or changed, so a split manifest recorded in a config pins every byte the
  run reads. An entry keeps the path it was given, so a symbolic link is pinned by the bytes it names, and a path
  that leaves the root, by `..` or a link, is refused.
