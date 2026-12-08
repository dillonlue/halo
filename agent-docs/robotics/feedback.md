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
turns a worker and a trigger into the episode runner's hook. The event lands on the trajectory, and a later
decision lists it in `feedback_indices` while the policy still shows it ([below](#policies-that-read-feedback)).

`scripts/robocasa/collect_rollouts.py` takes `--feedback {none,rule,oracle,self}`, `--feedback-every` and
`--feedback-max`.

## Policies that read feedback

A policy class declares `feedback_shown`: how many of the latest corrections its `prepare` writes into the model's
input, an int of 0 or more, checked when the class is defined. The base leaves it 0. `ChatPolicy` shows one, the
latest ([Chat policies](chat-policies.md#prompt-format)). GEM-4 shows none, on RoboCasa's row or through the LIBERO
adapter: its only text input is the task instruction.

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
