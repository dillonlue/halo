# Corrective feedback

Feedback is a corrective instruction shown to the policy at a decision, recorded as a `FeedbackEvent` with its mode,
trigger, source and the steps it read. It never changes a reward or an action: a rollout's reward terms are the
same with feedback on and off, which `tests/cpu/robotics/test_feedback_workers.py` checks.

## Modes

`halo/robotics/feedback/feedback_workers.py` holds one worker per mode. Each one reads the episode so far and either
returns one instruction or nothing.

| Mode | Worker | Reads | Privileged |
|---|---|---|---|
| `rule` | `RuleFeedbackWorker` | what the policy observes: the end effector has moved less than `progress_m` over `window` steps, or the last action that ran closed the gripper on nothing | no |
| `oracle` | `OracleFeedbackWorker` | the simulator's privileged object offsets from the end effector, through the server's `privileged` route; RoboCasa reports them in the gripper frame, and the worker rotates them into the base frame by `robot0_base_to_eef_quat` before naming a direction | yes, always |
| `vlm` | `ModelFeedbackWorker(mode="vlm")` | the current frames, critiqued by another chat VLM's inference worker | no |
| `self` | `ModelFeedbackWorker(mode="self")` | the current frames, critiqued by the policy's own weights | no |

A model worker treats an answer of exactly `OK` (case, surrounding space and a closing `.` or `!` aside) as on track;
any other answer, `Okay, ...` included, is the correction.

`oracle` feedback is for diagnosis, not deployment: the schema refuses an oracle event that is not marked
privileged, and evaluation reports how many privileged events a run used.

## Trigger

`FeedbackTrigger` decides when a worker is asked. It asks every `every_decisions` decisions, never at the first
one, at most `max_events` times per episode, and never twice within `min_gap_steps` steps. `build_feedback_hook`
turns a worker and a trigger into the episode runner's hook. The event lands on the trajectory, and every later
decision lists it in `feedback_indices` and shows its text in the prompt ([Chat policies](chat-policies.md)).

`scripts/robocasa/collect_rollouts.py` takes `--feedback {none,rule,oracle,self}`, `--feedback-every` and
`--feedback-max`.

## Feedback-conditioned training

A decision that followed a correction carries the correction in its prompt, so SFT rows built from such a
trajectory teach the policy to act on feedback. Only demonstrations and successful recovery demonstrations are SFT
sources. A rollout that recovered after feedback becomes a `recovery_demonstration` only when someone has checked
it; nothing relabels a rollout automatically, and a failed episode can only be a `policy_rollout`.
