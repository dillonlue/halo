# Corrective feedback

Feedback is a corrective instruction shown to the policy at a decision, recorded as a `FeedbackEvent` with its mode,
trigger, source and the steps it read. It never changes a reward or an action: a rollout's reward terms are the
same with feedback on and off, which `tests/cpu/robotics/test_feedback_workers.py` checks.

## Modes

`halo/robotics/feedback/feedback_workers.py` holds one worker per mode. Each one reads the episode so far and either
returns one instruction or nothing.

| Mode | Worker | Reads | Privileged |
|---|---|---|---|
| `rule` | `RuleFeedbackWorker` | what the policy observes: the last action that ran closed the gripper on nothing, the end effector has moved less than `progress_m` over `window` steps, or, with `stalled_holding`, both the arm stopped that way and the gripper closed on something | no |
| `oracle` | `OracleFeedbackWorker` | the simulator's privileged object offsets from the end effector, through the server's `privileged` route; RoboCasa reports them in the gripper frame, and the worker rotates them into the base frame by `robot0_base_to_eef_quat` before naming a direction | yes, always |
| `vlm` | `ModelFeedbackWorker(mode="vlm")` | the current frames, critiqued by another chat VLM's inference worker | no |
| `self` | `ModelFeedbackWorker(mode="self")` | the current frames, critiqued by the policy's own weights | no |

### Rule detectors

`RuleFeedbackWorker` reads the embodiment's own vectors: the end-effector position from `position_key` and the
gripper command from the `gripper_close` component of `action_spec`. Both default to RoboCasa's PandaOmron
(`robot0_base_to_eef_pos`). `collect_rollouts.py` passes the simulator backend's `end_effector_position_key` and the
binding's action spec, so on native LIBERO it tracks the world-frame `robot0_eef_pos`.

It checks in this order, and the first that holds is the correction. With `wait_for_gripper`, which
`collect_rollouts.py` turns on for native LIBERO, a still arm gets no correction while its finger gap moves 1 mm or
more over the window (`is_gripper_settled` over every gap): a LIBERO gripper takes over a dozen steps to close or open,
which `no_progress` would read as a stop.

| Trigger | When | Text |
|---|---|---|
| `empty_grasp` | the last action that ran closed the gripper, and the finger gap is below `empty_grip_m` | "The gripper closed on nothing. Open it and approach the object again." |
| `stalled_holding` | only with `stalled_holding`: the last action closed the gripper, the gap is at least `empty_grip_m` and moved less than 1 mm over the window, the end effector rose at least `LIFT_MIN_RISE_M` (2 cm) above where it stood when the gripper last started closing, and the arm stopped as `no_progress` reads it | "Open the gripper to release the object." |
| `no_progress` | the end effector moved less than `progress_m` over the last `window` steps | "The arm has moved … cm in the last … steps. Move toward the target." |

`stalled_holding` targets a policy that holds an object over its target without letting go. A grasp the arm has not
lifted yet is no hold, and gets `no_progress`. The detector is off unless asked for. A worker records
`+wait_for_gripper` and `+stalled_holding` in its events' `source` for the options it runs with.

Asked at every step of the 886 LIBERO-Object and LIBERO-Spatial training demonstrations, all successful, `no_progress`
corrects 105 of them, and none once the worker waits for the gripper.
`stalled_holding` corrects none, and `empty_grasp` 32 whose gripper closed fully at some step.

A model worker treats an answer of exactly `OK` (case, surrounding space and a closing `.` or `!` aside) as on track;
any other answer, `Okay, ...` included, is the correction.

`oracle` feedback is for diagnosis, not deployment: the schema refuses an oracle event that is not marked
privileged, and evaluation reports how many privileged events a run used.

## Trigger

`FeedbackTrigger` decides when a worker is asked. It asks every `every_decisions` decisions, never at the first
one, at most `max_events` times per episode, and never twice within `min_gap_steps` steps. `build_feedback_hook`
turns a worker and a trigger into the episode runner's hook. The event lands on the trajectory, and a later
decision lists it in `feedback_indices` while the policy still shows it ([below](#policies-that-read-feedback)).

`scripts/robocasa/collect_rollouts.py` takes `--feedback {none,rule,oracle,self}`, `--feedback-every`,
`--feedback-max` and `--feedback-stalled-holding` (rule only). `oracle` and `self` read RoboCasa's privileged offsets
and cameras, so on native LIBERO the script exits on them before any model loads. Its summary counts the corrections
issued (`feedback_events`, and by trigger `feedback_triggers`) and the decisions that showed one
(`feedback_decisions`). Each rollout's provenance records the mode it was collected under and its worker's `source`
(`feedback`), which the [update](rl.md#the-policy-update) checks against its recipe.

## Policies that read feedback

A policy class declares `feedback_shown`: how many of the latest corrections its `prepare` writes into the model's
input, an int of 0 or more, checked when the class is defined. The base leaves it 0. `ChatPolicy` shows one, the
latest ([Chat policies](chat-policies.md#prompt-format)). The LIBERO command flow expert shows the latest, and a new
one has it plan again, so the span it samples next is written with the correction shown and the motor decisions
carrying that span show it too ([Command decisions on native LIBERO](vlm-conditioning.md#command-decisions-on-native-libero)).
GEM-4 shows none, on RoboCasa's row or through the LIBERO adapter: its only text input is the task instruction.

`RobotPolicyBase.resolve_shown_feedback` picks those latest corrections, and every path that builds a
`DecisionContext` hands `prepare` its pick: the episode runner, the SFT decisions of `demonstrated_decisions` and the
rescoring rebuild of `decision_context`. The runner lists exactly them in each decision's `feedback_indices`, an
undecodable decision's included. A decision therefore lists only corrections its input held, and rescoring rebuilds
that input from the list; a decision that lists every correction issued so far rebuilds the same input. After two
corrections, a chat decision lists the second alone.

`run_policy_episode` refuses a feedback hook for a class that shows none before it first asks the hook, and
`collect_rollouts` refuses before any session opens. `collect_rollouts.py` exits on the same check before any model
loads, naming `--feedback none` or a policy that shows feedback, so every mode but `none` is refused for GEM-4.

## Feedback-conditioned training

A chat decision that followed a correction carries the latest one in its prompt, so SFT rows built from such a
trajectory teach the policy to act on feedback. Only demonstrations and successful recovery demonstrations are SFT
sources. A rollout that recovered after feedback becomes a `recovery_demonstration` only when someone has checked
it; nothing relabels a rollout automatically, and a failed episode can only be a `policy_rollout`.

An RL run collects its rounds with corrections through its recipe's `rollout_feedback` fields, and two runs that
differ only there are the arms of a [matched feedback comparison](rl.md#matched-feedback-comparison). The update
scores a decision's sampled tokens and transitions, never its feedback line, and rebuilds that line from
`feedback_indices`.

`tests/cpu/robotics/test_libero_rule_feedback.py` runs a tiny Ministral 3 command expert with rule corrections on the
fake LIBERO server through `collect_rollouts.py`. It pins that a correction shows only from its step on and has the
policy plan again, that earlier inputs rebuild with `Feedback: none.`, that a record listing it earlier fails the
schema and the rebuild, that its text changes no scored unit, and that replayed actions earn the same with and without it.
