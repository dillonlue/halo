# Chat policies

Qwen3.5-4B and Ministral 3 3B act on RoboCasa as chat models: each decision is one chat turn, rendered by the
model's own processor and chat template, and answered with an action chunk. On native LIBERO a chat policy answers
in Neso-18K's tool transcript instead ([LIBERO chat turns](#libero-chat-turns)). `halo/robotics/policies/` holds the
policy interface, the two action formats and the training view. SFT rows and rollout prompts are built by the same
function, so a policy trains on exactly the conditioning it acts on.

## Policy interface

`RobotPolicyBase` (`policy_base.py`) has two methods, and inference runs in workers between them:

- `prepare(DecisionContext)` returns a `PreparedDecision`: the worker payload, the sha256 of the exact model input
  (recorded as the decision's `conditioning_digest`), for a token policy the rendered prompt ids, and for a decision
  that carries an earlier decision's command, that decision's index, recorded as `command_from`.
- `interpret(prepared, raw, policy_version, sampling)` returns a `PolicyOutput`. An output that does not decode is
  recorded with `valid: false` and the reason, and no actions.

A policy that picks each action from the observation before it also returns a
[step controller](rollouts.md#step-controllers) from `build_step_controller`; the base returns none.

A `DecisionContext` holds the instruction, the observations the policy is shown (the current one last), its earlier
outputs in the episode with the observation each was decided on (`decision_observations`, which the episode runner and
the rescoring rebuild fill), and the corrections it may show. A class declares in `feedback_shown` how many of the latest
corrections its `prepare` shows, one for `ChatPolicy`, and only a class that shows some takes
[corrective feedback](feedback.md#policies-that-read-feedback).

## Prompt format

`ChatPromptFormat` fixes how a decision is written: the cameras, the state vectors (written with a fixed number of
decimals), `history` earlier observations, `actions_per_decision` and the action format. `decision_messages` turns a
context into a system turn and one user turn holding the task, a label and an image per camera, the state, and the
latest feedback. Images are placeholders until a consumer fills them: `with_images` puts decoded frames in for a
processor, and `engine_messages` writes them as PNG `image_url` data URIs for a vLLM chat request.

`prompt_version` sets how those texts are separated, as chat templates join adjacent text parts differently: Qwen3.5's
(and Neso-4B's) with nothing, so version 1 reads `...the fridge doors.robot0_agentview_left at step 40:`, and Ministral
3's with a blank line. Version 2, the default, starts every text on a line of its own and leaves no two text parts
adjacent, so both families render `Task: ...` and each `<camera> at step <n>:`, its frame, the state and the feedback on
lines of their own; `tests/cpu/robotics/test_chat_policy.py` pins both renderings. A `ChatPolicy` records its version
as its `embodiment_adapter`, `{"prompt_version": 2}`, in every rollout's provenance; version 1 records none, as every
rollout recorded before versions does. `prepare_recorded` refuses a rollout recorded under another version than the
scoring policy renders, naming both, so a store recorded before version 2 rescores only under `prompt_version=1`.

A checkpoint acts under the version it was fine-tuned on. `resolve_chat_prompt_version` (`policy_loading.py`) reads
it from the `robocasa_prompt.json` in the checkpoint's directory or its run directory, the record the SFT builder
writes beside a dataset ([RoboCasa SFT](robocasa-sft.md)); a record without the field is version 1. A requested
version that differs raises, naming both. A local checkpoint that records none raises unless the version is named,
since every checkpoint fine-tuned before versions were recorded was trained on version 1; a Hub release, a base
model, takes the default. `collect_rollouts.py`, `rl_update_check.py` and `check_likelihood_parity.py` resolve it for
`--model` (`--prompt-version` names one), and `robocasa_chat.py` for `model_name_or_path`, setting the environment's
`prompt_version`.

## Action formats

- `action_tokens` (`action_tokens.py`): an `<actions>` block of one line per action, 12 integer bins per line. Bin
  `b` of 256 decodes to `2b/255 - 1`, so a round trip moves an action by at most 1/255 per dimension. The gripper
  and the control mode keep their side of 0: 256 bins have none at 0, and rounding a mode of 0 up would turn arm mode
  into base mode. A bin must be ASCII digits; any other line makes the output invalid.
- `robot_tools` (`robot_tools.py`): calls to `move_by`, `move_to` and `set_gripper` (Neso's robot tool names, with
  metres and degrees in the robot base frame) plus `move_base`, which also raises or lowers the torso. Each call
  expands into a 20 Hz chunk in which no step exceeds the controller's full-scale delta: 0.05 m and 0.5 rad per arm
  step, 0.05 m and 0.075 rad per base step, 0.05 m per torso step, and ten steps for a gripper change, since
  robosuite's `PandaGripper` moves its command 0.2 per step across [-1, 1]. A decision's calls expand to at most 64
  steps, and a call that would pass that is refused before its chunk is built. A call must name a declared tool and
  only its declared arguments, numbers as JSON numbers: a misspelled key, `true` or a string where a number belongs,
  or a `move_base` that names no motion makes the whole output invalid instead of moving less than asked.
  `validate_tool_call` holds that check, and the [LIBERO commands](vlm-conditioning.md#commands) run it too.
  `parse_tool_calls` reads Qwen3.5's XML calls and Ministral 3's `[TOOL_CALLS]name[ARGS]{json}` calls from the
  completion text, in the syntax `TOOL_CALL_SYNTAXES` names for the family's `model_type`. Every `<tool_call>` or
  `[TOOL_CALLS]` must begin a complete call, and every Qwen `<parameter=...>` must close, so an answer cut off mid-call
  is invalid and none of its earlier calls run.
  `ChatPolicy.decode` takes the calls a server's tool parser returned in their place.

`RobotToolCodec.encode` turns a demonstrated chunk into the calls that reproduce its net motion, for SFT targets. It
keeps each part's net displacement, summed over every step, and the gripper change, not the per-step timing:
robosuite's composite controller drives every part on every step, and the mode only sets how the arm goal updates.
Those calls can take more steps than the chunk: a rotation on all three axes at once runs at most 0.5 rad per step
in total, and the base, arm and gripper calls run one after another. `encode` refuses a chunk whose calls would
expand past the 64 steps the policy decodes, so no target is one the policy would reject.

## Prompt and training parity

For Qwen3.5-4B at `851bf6e8` and Ministral 3 3B at `ef287ce8`, under both action formats, the prompt ids of a
decision are the exact prefix of the SFT row for that decision, and the rendered completion decodes back to the
same actions. Prompts render with `enable_thinking=False`. `tests/cpu/robotics/test_chat_policy.py` checks this
with the real processors.

## Training rows

`chat_training_rows` (`chat_training_rows.py`) writes one row per decision of a demonstration, every
`actions_per_decision` steps. Each row holds `messages` (JSON, with the demonstrated chunk as the assistant turn),
`images` (the frames in placeholder order, each read back through the image store's digest check) and `tools` (JSON, for `robot_tools`). That is the
format Halo's VLM SFT path reads. A `policy_rollout` is refused as an SFT source, because its actions are not
known to be correct. Under `robot_tools`, a decision whose calls would pass the 64-step budget raises, naming its
trajectory and step; fewer `actions_per_decision` fixes it. At the default of 8, a chunk with every part at full
scale on every step still fits.

## LIBERO chat turns

`LiberoChatPolicy` (`libero_chat_policy.py`) writes each decision on native LIBERO the way Neso-18K's transcripts
show a robot episode, which recovery-75 and other Ministral 3 checkpoints fine-tuned on them learned:

- a system turn naming the robot tools, then the task as a user turn in Neso's first wording;
- the last call as an assistant turn: its reasoning as content and one `mcp__robot.`-named call with JSON arguments.
  Before the first decision this is Neso's opening `mcp__robot.init`, shown as already made;
- the call's result as a tool turn: `Wall time: <steps / 20 Hz> seconds`, then `Output:` and JSON holding
  `task_success` and the state, then the `agentview` and `robot0_eye_in_hand` frames as the server renders them,
  unturned. The init's result states `environment_info` in place of `task_success`.

The state is `eef_position`, `eef_rotation_deg` and `gripper` at five decimals: `robot0_eef_pos`, the fixed-axis XYZ
Euler degrees of `robot0_eef_quat`, and the finger gap. Neso's positions are in the robot base frame. LIBERO records
no base position, so these are world-frame, as `environment_info` says, and `move_to` is refused. The base sits
unrotated, so a `move_by` delta means the same in both frames. The base positions read off LIBERO's environments, in
metres at y = 0, are not one per suite:

- Spatial, Goal and LIBERO-10's kitchen scenes: x = -0.66, z = 0.912;
- Object: x = -0.6, z = 0;
- LIBERO-10's living-room scenes: x = -0.51, z = 0.42, and its study scene: x = -0.75, z = 0.912.

The answer is one span of reasoning and a call ending at the turn's end, read back by `find_tool_command` and run as
[`LiberoToolCommandPolicy`](vlm-conditioning.md#executing-commands) runs it. The policy renders each decision's prompt
ids with its processor, and `verify_tool_result_images` refuses a template that writes a tool result as text. A
Ministral 3 fine-tuned on Neso-18K renders the result's images, and the base Ministral 3 template does not.
