# RL on RoboCasa rollouts

RoboCasa rollouts carry what a policy-gradient step needs:

- groups of rollouts that share an initial state (`collect_rollouts.py --group-size`);
- each decision's exact input digest;
- the sampled output, with the log-likelihood the inference worker gave it.

`halo/robotics/rl/` turns those into rewards, trainer-side likelihoods and update rows. `ContinuousPolicyTrainer`
(`halo/trainers/continuous_policy/`) updates GEM-4-VLA on them, and SmolVLA on its native LIBERO rollouts, with GRPO
or PPO, one synchronous round at a time. Two
scripts check the pieces before a run: whether the trainer scores a rollout as the worker did, and whether one GRPO
update moves the policy toward its advantages. Chat policies train on their own episodes online, through
[environmental GRPO](#chat-policies-under-environmental-grpo).

## Rewards

`episode_reward` (`episode_rewards.py`) sums weighted terms read from the trajectory, the same for token and
continuous policies:

- `task_success`: the simulator's native success.
- `valid_outputs`: the share of decisions whose output decoded into actions, a format reward.
- `actions_in_bounds`: the share of sampled action elements inside the action space, before the rollout clipped them.
- `action_smoothness`: minus the mean absolute change between consecutive executed actions.

Feedback is not a term, so an episode earns the same with corrections shown or not. The update's first logged step
carries the store's `native_success_rate` apart from its mean `episode_reward` and from `shaping_reward`, what the
terms other than `task_success` earn, so a run that learned only its shaping term shows as one.

## Recomputing recorded likelihoods

`recorded_likelihoods.py` rebuilds a decision's context from the trajectory, the action executed just before it and
the observation each earlier decision was made on included, as the rollout built it. The rebuilt input must hash to
the digest the rollout recorded and carry the command of the decision its `command_from` names, under the recorded
`replan_reason`, or the trainer would score another input than the policy acted on. A chat policy must also render it to the prompt ids the decision
recorded: the digest covers the messages, frames and tools, not a processor or chat template changed under the same
model path.

`sampled_decisions` picks every decision whose [`trace_kind`](README.md#sampling-traces) is `categorical`,
`gaussian`, `flow_sde` or `command_flow` and skips `deterministic` ones. A `flow_sde` decision's likelihood is the
behavior log-density of each denoising transition, a tensor in the trajectory store, so the call takes the store's
`TensorStore` and raises on a flow decision without it; a `command_flow` decision's is its span's token
log-probabilities followed by those densities. A chat completion that decoded into no action counts: it
ended its episode as `invalid_action`, and the `valid_outputs` penalty has to reach its tokens.

- A chat decision is scored by teacher forcing the sampled token ids after the prompt the inference worker rendered,
  through the same `render_chat_inputs`. Logits are divided by the sampling temperature, the distribution the
  worker draws from with top-k off ([Inference workers](rollouts.md#inference-workers)). `top_p < 1` raises,
  because truncation reshapes the distribution token by token.
- A GEM-4 decision is scored by the Gaussian log-density of its recorded `policy_actions`, the chunk as sampled in
  the policy's normalized space. The denormalized chunk cannot be used: a dimension the demonstrations hold
  constant (q01 = q99, as PandaOmron's torso is in CloseFridge) maps every sample to one value. Scoring the
  denormalized chunk put the gap at up to 84 nats.

`scripts/robocasa/check_likelihood_parity.py` reports the gap between the worker's and the trainer's log-likelihoods
over a store's sampled decisions, a GEM-4 chunk scored in eval mode at the batch size the store recorded, or one
decision a forward where it recorded none. Both check scripts take the `--action-format` a chat store was collected
with, since the format sets the system prompt and tools the digest covers.

## RL bindings

`RL_POLICY_BINDINGS` (`policy_bindings.py`) lists the combinations a run trains, each an `RLPolicyBinding` of the
model (`policy`), the action expert, the simulator (`environment`), the action distribution its update scores and
the `collect_rollouts.py --policy` that samples it ([Robot-policy RL](../../human-docs/robot-rl.md) tables the ones
a user runs). A recipe sets the four fields of `RobotPolicyRLScriptArguments` of the same names, and `resolve_rl_binding` fills
each unset one from the policy's one binding. Both `robot_policy_rl.py`, before it starts the run, and
`rl_rounds.py`, before the first collection, refuse a combination no binding registers, listing the registered
ones. The script keeps one update builder per binding, keyed by `(policy, action_expert, environment)`, and a test
holds its keys to the table's. A flow policy on native LIBERO loads for its update through a `LiberoFlowLoading`
protocol: `load`, `resolve`, `numerics`, `binding` and `observations`, the functions its rollout worker loads it
with. `SMOLVLA_LIBERO_LOADING` is SmolVLA's. GEM-4's regression head trains on RoboCasa and on native LIBERO: there the
update loads the release, or a policy an update of one saved, through `load_native_libero_gem4`, and collates through
the worker's `build_gem4_libero_batch`. A new combination trains once its binding row and its builder are registered.

### Flow experts

A `flow_expert` row (Ministral 3, Neso-4B, GEM-4-VLA) names its `flow_family`, the `LIBERO_FLOW_FAMILIES` entry
([Flow expert](flow-expert.md)) that loads, binds and saves the expert `libero_flow_sft.py` trained, and the
`backbone_model_type` its `policy` names. The update refuses an expert on another backbone. By default it trains the
expert in fp32, as the SFT saved it, beside the frozen bf16 backbone ([Trainable scope](#trainable-scope)), and refuses
any `save_strategy` but `no`: the trainer's checkpoint would write the whole policy in a layout no family loads. Once
training ends, every rank calls the family's `save_updated_expert` with the expert the update loaded and whether any
backbone parameter trained. It writes into `<output_dir>/checkpoint-<step>`, where `rl_rounds.py` takes the next round's
policy from, so the next round loads the export through the family. Both the worker and the update load through
`load_flow_heads`, which pins fp32 matmul and cuDNN precision as every other loader does, so their numerics agree. A
`command_flow_expert` row trains the `vlm_command` family's experts, their spans and paths together:
[Joint token-and-flow GRPO](#joint-token-and-flow-grpo).

## The policy update

`scripts/training/robot_policy_rl.py` (`halo launch robot-policy-rl`) trains the checkpoint the rollouts in
`rollout_store` were sampled from ([RobotPolicyRLScriptArguments](../reference/configuration-reference.md#robotpolicyrlscriptarguments),
[ContinuousPolicyConfig](../reference/configuration-reference.md#continuouspolicyconfig)). Its RL binding picks what
the trainer receives, the model, rows, collator and evaluator: GEM-4's Gaussian, below, or a flow policy's Flow-SDE
([SmolVLA on LIBERO](#smolvla-on-libero)). Both share the reward, the grouping and the step. Before any weight
loads, the script refuses a store collected under another feedback mode than the recipe's `rollout_feedback`, which
each trajectory's provenance records, or holding a correction of another mode. Neither arm of a
[feedback comparison](#matched-feedback-comparison) can then update on the other arm's store.

`gem4_update_rows` (`gem4_update_rows.py`) makes one row per sampled decision and raises on any of these:

- the rebuilt input does not hash to the recorded digest, which also holds `model_name_or_path` to the path the
  rollouts named;
- another policy version sampled the decision, so a round trains only on its own rollouts;
- the decision recorded no sample, which a temperature of 0 never does.

A row holds the sample in the policy's normalized space, its recorded per-element log-densities, and which steps of
the chunk the environment executed. The ratio is taken over executed steps only, at `logprob_level`. Under
`mask_constant_action_dims`, the default, it also leaves out every normalized dimension whose q01 equals its q99 in
the store's bounds: every sample of one executes as the same action. PandaOmron's base yaw and torso are such
dimensions in CloseFridge, 16 of a chunk's 96 elements. No ratio, parity gap or KL reads them.

- `chunk` (the default): one ratio per decision, the log-densities summed over its steps and dimensions. RLinf's pi0
  recipes, its RoboCasa one included, and πRL treat the chunk as one action this way.
- `action`: one ratio per step, summed over the 12 dimensions, as CleanRL and Stable-Baselines3 sum a Gaussian.
- `element`: one ratio per element.

The loss is PPO's clipped surrogate, `max(-A r, -A clip(r, 1 - clip_epsilon_low, 1 + clip_epsilon_high))`. The
training forward passes `perturb_head_input=False`: in training mode GEM-4 adds noise to its action head's input,
and on the tiny policy that put recorded samples up to 69,691 nats off.

A unit's log-ratio is the sum of its elements' differences, each masked before any sum, so a NaN or inf at an
unexecuted step or a constant dimension reaches nothing. A unit whose log-ratio is non-finite or larger than
`max_log_ratio` either way enters no term, and is masked before the exponent. Once a step's micro-batches are done,
the ranks sum their refused units in one all-reduce, and the step applies nothing on any rank: the trainer's
`create_optimizer` gates the optimizer's step on that verdict, so a skipped step never reaches it, and rank 0 warns.

A step in which no unit carries a gradient is skipped the same way. Every advantage is then 0, as in a store of tied
groups under `drop_tied_groups: false`, or every ratio is clipped past where its advantage pushes, and the step would
apply only weight decay and Adam momentum. The optimizer does not run, so no weight, moment or AdamWBF16 step count
moves, and its gradients are dropped. The step's loss is logged as computed, and `global_step` and the learning rate
schedule still advance. A skipped step leaves the policy where it was, so more than `max_consecutive_skipped_steps` of
them in a row raise on every rank. A step whose gradient norm is non-finite stays [the non-finite step
guard](../reference/trainer-architecture.md#non-finite-steps)'s to skip, count and report.

`target_kl` ends the update at the first step whose approx KL, over its usable units on every rank, exceeds it,
a step skipped for another reason included; that step applies nothing, and a run saving by steps saves there.

`loss_reduction` states how units weigh. Under `decision` and `trajectory`, a step's policy loss is the sum over its
units of each unit's weight times its clipped surrogate, divided by the step's number of units on every rank; the
value loss is the sum over its real rows divided by their number. The trainer counts both before the step's first forward, in one all-reduce, so a step
is one mean however its rows split over micro-batches, gradient accumulation and data-parallel ranks. Under
`decision`, the default, every unit weighs 1, so a rollout weighs in proportion to its units: a short successful
episode counts less than a 48-step failure. Under `trajectory`, a unit weighs the mean number of units per rollout
over its own rollout's, so every rollout's units weigh the same in total over the update.

Under `fixed`, every unit weighs 1, and the policy and KL terms divide by the decisions a full step holds instead of
by the step's unit count: `per_device_train_batch_size × gradient_accumulation_steps ×` the data-parallel size. The
config gives that count, so no collective computes it, and every unit's gradient takes the same share of its
surrogate's at every step. A policy whose decisions hold a varying number of units, such as sampled command tokens,
trains at one scale whatever lengths a step drew. Under `decision` that scale moves with the step's unit count. An
epoch's short last step divides by the same count, so it weighs less. The value loss is unchanged.

A step logs each of these as a mean over its micro-batches and ranks. `ratio`, `approx_kl`, `clip_fraction`,
`ess_fraction` and the percentiles read a micro-batch's usable units alone, and a micro-batch with none is left out
of their mean:

- `ratio`; `approx_kl`, the k3 estimate of KL(denominator ‖ policy) from the recorded samples; and `analytic_kl`,
  the closed-form KL(old ‖ new) of the two Gaussians at each decision's state, from the means and log standard
  deviation the trainer scored before the first step, over every active unit. Neither is a KL to the SFT checkpoint.
- `clip_fraction`, the share of units whose clip holds the gradient at 0, not of every clipped ratio.
- `ess_fraction`, `(Σ r)² / (n Σ r²)`, and the 1st, 50th and 99th percentiles of the log-ratio, each a micro-batch's
  own.
- `refused_units`, `skipped_step`, and `rollout_gap`, the mean gap per unit between the trainer's pre-update
  log-densities and the worker's.

An evaluation that labels its units by branch ([The evaluation seam](#the-evaluation-seam)) also logs `ratio`,
`clip_fraction`, `approx_kl`, `refused_units` and `rollout_gap` per branch, as `<metric>/<branch>`. Each is the pooled
metric over that branch's units alone, a mean over the micro-batches that hold one. A step whose micro-batches hold no
unit of a branch logs none of its keys, and the pooled metrics do not change.

The ratio's denominator is `old_log_prob_source`. Under `behavior`, the default, it is the log-density the inference
worker recorded for the sample. Under `trainer`, it is the trainer's own score from before the first step, as verl and
molt take theirs.

Before the first step every rank runs every row through the wrapped policy at training's batch size and in training
mode. No autocast runs on either side: the worker and the trainer compute in the dtype the policy loaded in. The
forward returns the Gaussian's mean and log standard deviation, and the trainer scores the recorded fp32 sample
against them outside the forward. Inside it, FSDP2's cast of every floating input would round the sample to bf16
first, about 0.1 nats per chunk at the SFT checkpoint's means.

The parity gate then compares these scores with the worker's over every executed element. A chunk sums 96
log-densities at a standard deviation of 0.1, so one bf16 step of a mean near 1 moves it by about 0.2 nats. On one
A100 the worker scored one decision at a time and the trainer eight, and their chunks sat 0.15 to 0.24 nats apart. The
gate logs the largest gap per element and per ratio unit. Under `behavior`, or with `behavior_correction`, a gap above
`behavior_gap_tolerance` raises on every rank before any step. Three things make both sides compute alike:

- The worker pads every sampling forward to `max_batch` rows by repeating its last decision ([Inference
  workers](rollouts.md#inference-workers)). The update pads every micro-batch to `per_device_train_batch_size` with
  copies of its last row that execute no step. At one batch shape a row's result does not depend on the others, a
  VLM flow expert's included ([VLM conditioning → Encoding](vlm-conditioning.md#encoding)).
- Every sampled output records `PolicyFingerprints` of the weights rounded to bf16, so the dtype they load in stays a
  numerics setting (a value head left out: it samples nothing), of the tokenizer with GEM-4's prompt template and
  frame transform, and of the bounds (`halo/robotics/policies/gem4/provenance.py`). The weights and tokenizer
  fingerprints live in `halo/robotics/policies/fingerprints.py`, which the
  [VLM flow expert's checkpoints](vlm-conditioning.md#saving-and-loading) share. The rollout's provenance records
  the worker's numerics under `inference`: the dtype, each tower's attention kernel, the batch size,
  `fp32_action_decoder` and the exploration standard deviation of each action dimension.
- The script computes both from the policy it loaded and refuses a decision sampled with other weights, tokenizer or
  bounds. Under `behavior` or the correction it also refuses other numerics, and a store that recorded neither, which
  trains under `old_log_prob_source: trainer` only. A resume checks the numerics alone, its weights being partly
  trained. A rollout run with fp32 action decoders turns them on for every launch of the update, a resume's included,
  and its checkpoint carries them into the next round.

The update scores every sample in training mode, so a dropout above 0 anywhere in the policy raises when the trainer
is built.

`behavior_correction` keeps the trainer's denominator and multiplies each unit's clipped surrogate by
`exp(trainer - behavior)` of its pre-update log-densities, a constant per unit. It corrects a small numeric difference
between two implementations of one policy on the states the rollouts visited. It does not correct for another policy
version or another state distribution, and the gate's tolerance bounds the weight's log.

The trainer's scores, and under `value` the values, advantages and returns computed from them, are frozen before the
first step in `behavior_snapshot.json` in `output_dir` (`behavior_snapshot.py`), with a digest of each row and the
settings that computed them or decided what divides the ratio: `advantage_estimator`, `discount`, `discount_unit`,
`gae_lambda`, `truncation`, `action_std`, `action_std_bounds`, `old_log_prob_source`, `behavior_correction`,
`behavior_gap_tolerance`, `mask_constant_action_dims`, `loss_reduction` and `kl_coef`, the resolved `logprob_level`,
the evaluator's own settings and the digest of the reference's weights. Its format is 3, and a format-2 snapshot is
refused by name. A resume restores the snapshot of its checkpoint's run directory and
rescores nothing. The weights it loads are partly trained: their scores would fail the parity gate, or under `trainer`
put the ratio back at 1 and reset the trust region.

A resume raises when that directory holds no snapshot, or one computed for other rows or settings; the round's update
then reruns from the checkpoint its rollouts came from. A frame file counts by its name, its content digest, so a
store read through another path still matches. A run resumed into another `output_dir` writes the snapshot there too.

`advantage_estimator` picks the advantage:

- `group`, GRPO. `group_rollouts` (`rollout_groups.py`) groups the rollouts by episode and refuses groups of unequal
  size, a member that recorded no start digest or simulator identity, and members that differ in start digest,
  episode spec (task and horizon included), first instruction, action spec, simulator identity, realized scene or
  the reward terms their steps record. The start digest hashes the physical state alone, so a scene that renders
  another style is caught by the scene comparison. A group that holds one rollout twice, by its
  [identity](README.md#stores-and-manifests), is refused, since the copy would count twice.
  A LIBERO start runs settle steps after the state its digest pins, and its scene's `settled_state_digest` names the
  state they reached. Settle physics can differ in its last bits between CPU types, so the scene is compared without
  it. Members whose provenance records one `simulator_host` must agree on it. Members of different hosts, or with no
  host recorded, share the pre-settle start digest only. The rollout loop records no `simulator_host`, so a LIBERO group
  is held to the start digest alone.
  Each rollout's `episode_reward` goes through Halo's `group_relative_advantages`, and every decision of the rollout
  takes its advantage. `advantage_std_floor` sits under the group's standard deviation, so a group of two that a
  shaping term spreads by 1e-3 gets advantages of 0.005 rather than 0.62. Under `drop_tied_groups`, groups whose
  rewards all tie are skipped, as RLinf's `filter_rewards` skips groups that all succeed or all fail; a store whose
  groups all tie raises.
- `value`, PPO. The script attaches a value head when the checkpoint has none: an MLP (512, 256, 128) over the action
  head's states pooled over the chunk, with its input detached, as RLinf's pi0 critic is. A checkpoint that has one
  keeps it, so the critic carries over from round to round. Before the first step, with the weights the rollouts came
  from, the trainer runs every row through the policy for its value and computes GAE over each rollout's decisions
  ([PPO targets](#ppo-targets)). The advantages are normalized over all rows. The value loss is a clipped Huber loss
  (`value_clip`, `value_huber_delta`) weighted by `value_loss_coef`.

### The evaluation seam

`ContinuousPolicyTrainer` scores every batch through the evaluator its script passes as `evaluator`, a
`PolicyEvaluatorBase` (`policy_evaluation.py`). `clipped_policy_objective`
(`halo/trainers/continuous_policy/objective.py`) computes the loss, the metrics and the counts a step's verdict reads
from the `PolicyEvaluation` the evaluator returns and the rows' targets alone. GEM-4's evaluator is
`Gem4GaussianEvaluator` (`gem4_evaluation.py`): it runs the forward with `perturb_head_input=False` and takes the
per-element Gaussian log-densities outside it.

A `PolicyEvaluation` holds `N` decisions of `U` likelihood units of `E` log-density terms each:

- `log_probs [N, U, E]`, fp32, under the policy being trained, carrying its gradient;
- `behavior_log_probs`, fp32 and detached, as the behavior policy recorded them;
- `old_log_probs`, fp32 and detached, the trainer's scores from before the first step, or None until it has them;
- `term_mask [N, U, E]`, the terms that count, and `decision_mask [N]`, the decisions that are not padding; a
  padding decision counts no term, and the evaluation raises on one that does;
- `values [N]`, the critic's value of each decision's pre-action state, or None;
- `old_kl [N, U, E]`, the closed-form KL from the policy before the update per term, or None;
- `reference_kl [N, U, E]`, the closed-form KL to a frozen reference policy per term, or None;
- `unit_branch [N, U]`, int64, each unit's index into the evaluator's `BRANCHES`, or None.

`log_ratios(denominator)` is each unit's log-ratio against `behavior` or `trainer`: the sum over its counted terms of
each term's difference, taken before the sum, and exactly 0 on a unit with none. Summed first, a chunk of large
log-densities would round the difference to the fp32 spacing of its sums. GEM-4's `chunk` is one unit of every
element, `[N, 1, T·D]`; `action` is one unit per step, `[N, T, D]`; and `element` one unit per element, `[N, T·D, 1]`.
An evaluator names the `logprob_level` values it scores in `LOGPROB_LEVELS`, and the trainer refuses any other.
Every evaluation counts the terms the evaluator's `term_mask` reads from the batch without a forward, the same mask
the step's divisor counts, and the trainer raises on a micro-batch whose evaluation counts other units or decisions.
`FROZEN_FIELDS` names the row fields the evaluator freezes before the first step, which the behavior snapshot holds
beside the targets, and the trainer refuses any field it froze unnamed.

An evaluator whose units come from different parts of the policy, such as command tokens and flow transitions, names
those parts in `BRANCHES` and labels every evaluation's units with `unit_branch`, as `CommandFlowSdeEvaluator` does
([Joint token-and-flow GRPO](#joint-token-and-flow-grpo)). GEM-4's and the Flow-SDE evaluator declare none and label
nothing, and the objective raises on an evaluation that does not match its evaluator. A labeled
unit clips at its branch's `[low, high]` from `branch_clip_epsilons`, or at `clip_epsilon_low` and
`clip_epsilon_high` where its branch is not named. The trainer refuses a key that names no branch of the evaluator.
Each branch's metrics are logged beside the pooled ones ([The policy update](#the-policy-update)).

`tests/cpu/robotics/test_joint_policy_gradient.py` checks the objective's gradient at ratio 1 against an exact
derivative where a Bernoulli token unit and a Gaussian transition unit share a parameter: the gradient sums both
units' scores under one advantage.

### Exploration

The Gaussian baseline learns the mean only, at a configured exploration standard deviation. GEM-4 reads `temperature`
as a mode: 0 decodes the mean chunk and 1 samples the Gaussian, and the worker, `collect_rollouts.py` and
`rl_rounds.py` take no other value. `--gem4-action-std` on `collect_rollouts.py` sets every dimension's standard
deviation before sampling and records it in each decision's sampling settings as `action_std`; without it the
checkpoint's own is used. The worker refuses settings naming a standard deviation its policy does not hold, and the
numerics every rollout records carry it.

The update sets the recorded value before it scores, unless it resumes from its own checkpoint, and so do the two
check scripts. `action_std` in the config must name the same one, else the update raises. The script then freezes the
log standard deviation, so the checkpoint it saves samples the next round at the same spread; `action_std_trainable`
trains it with the policy again, clamped and weight-decayed as the other weights are. `rl_rounds.py --action-std`, or
the recipe's `action_std`, sets round 0's.

`action_std_bounds` clamps the Gaussian's standard deviation into `[low, high]`, saved in the policy's config so the
next round samples inside them too. The update refuses bounds that would move the standard deviation the rollouts
were sampled at, and bounds other than the checkpoint carries unless `allow_action_std_bounds_change`.

`examples/rl/robocasa/gem4-grpo.yaml` and `gem4-ppo.yaml` take their shape from RLinf's embodied recipes: a constant
schedule, weight decay 0.01 and Adam beta2 0.95. GRPO runs 2 epochs with an upper clip of 0.28, and PPO runs 4. Their
noise bounds, [0.08, 0.16], are the range πRL holds its learned noise in.

Their learning rate, 2e-7, is measured rather than borrowed. RLinf's pi0 recipes use 5e-6 at a noise std of 0.5 over
35 terms per chunk. GEM-4's chunk sums 96 terms at a std of 0.1, so each term is about 25 times as sensitive. Six GRPO
steps on one round of CloseFridge rollouts from the SFT checkpoint (one A100, batch 8, 2 accumulation steps):

| Learning rate | Approx. KL, steps 2 to 6 | Clip fraction |
|---|---|---|
| 5e-6 | 4.1 to 20.3 | 0.94 to 1 |
| 1e-6 | 0.10 to 0.69 | 0.69 to 1 |
| 2e-7 | 0.013 to 0.069 | 0.19 to 0.63 |

These runs took the trainer's scores as the denominator, so every first step had a ratio of exactly 1.

On GEM-4's release grown for RoboCasa at 2e-7 (one H200, 16 decisions, no unit left out), step 2 reads approx KL 0.8
to 2.9 and step 3 up to 7.4, with log-ratios down to -38. AdamWBF16's stochastic rounding drives it: a step of 2e-7
moves a bf16 weight by a whole ulp with a probability near the step over the ulp, a change no gradient chose, which
the chunk density magnifies. `fp32_action_decoder` leaves it where it is. FP32 master weights (`fp32_non_ep_params`,
measured under FSDP2 at 2 ranks) bring step 2 to 0.3 to 0.6 and keep the log-ratios above -2.4.

### PPO targets

A rollout's reward lands on its last executed step. A decision that ran `m` primitive steps is one macro-action: the
chunk's executed prefix, shorter on the last decision or under `--executed-steps`. Under `discount_unit:
primitive_step` it earns its steps' rewards discounted within it, `R_t = sum_k gamma^k r_k`, and discounts the next
decision's value by `gamma^m`, the semi-Markov convention:

```text
delta_t = R_t + gamma^(m_t) V(o_(t+1)) - V(o_t)
A_t     = delta_t + gamma^(m_t) lambda A_(t+1)
```

`gamma` counts environment steps and `lambda` weighs decisions, so `discount` sets the horizon in steps: 0.99 per
step halves a reward 69 steps out, and a success at step 900 of an episode reaches its first decision at 1.2e-4.
`gem4-ppo.yaml` takes 0.99^(1/8) per step, 0.99 per 8-step decision, the gamma RLinf's RoboCasa PPO applies once per
chunk of 5 actions. `discount_unit: decision` discounts by `gamma` once per decision, whatever its length.

A rollout that succeeded terminates, and the value after its last decision is 0. One its horizon cut continues:
under `truncation: bootstrap` the script builds a value-only row from the trajectory's final observation, and the
trainer reads its value before the update with the others. `truncation: terminal` ends a cut rollout at 0, which fits
a policy that sees the time it has left; GEM-4 does not. A rollout that ended any other way raises.

`value_learning_rate` puts the value head into optimizer groups of its own at that rate; unset, it trains at
`learning_rate`. `gem4-ppo.yaml` runs it at 20 times the policy's rate, as RLinf runs its critic. A checkpoint saved
without it does not resume with it, and `optim: muon` refuses it: Muon steps its 1-D parameters in a nested AdamW whose
groups a split cannot reach.

The first logged step carries the targets' diagnostics: `explained_variance` of the returns by the values from before
the update, the returns' mean, spread and range (`value_target_*`), the old values' mean and spread, the spread of the
advantages before normalization (`advantage_std_raw`) and the share of rollouts continued from a value
(`bootstrapped_rollouts`).

## Flow-SDE decisions

A flow policy's decision is scored transition by transition: each of its K stochastic denoising steps carries one
log-density term ([Densities and ratios](flow-sde.md#densities-and-ratios)). `FlowSdeEvaluator(schedule,
fingerprints)` (`flow_evaluation.py`) is its [`PolicyEvaluatorBase`](#the-evaluation-seam), so
`ContinuousPolicyTrainer` trains it on GEM-4's objective, advantages, critic, reductions and step verdicts. It freezes
each decision's per-transition `old_log_probs` before the first step, whatever the level. GEM-4's Gaussian settings
(`action_std`, `action_std_trainable`, `action_std_bounds`, `mask_constant_action_dims`) are its `UNREAD_SETTINGS`,
which the trainer refuses off their defaults. Its
`logprob_level` is `transition`, the default, one unit of one term per transition, `[N, K, 1]`; or `path`, one unit
of K terms per decision, `[N, 1, K]`, whose ratio is the product of its transitions'. `robot_policy_rl.py` builds
it for SmolVLA ([SmolVLA on LIBERO](#smolvla-on-libero)).

`flow_update_rows` (`flow_update_rows.py`) makes one row per decision of a rollout. A row holds the prepared payload,
checked against the recorded digest as GEM-4's rows are. It also holds the recorded path (`flow_states`,
`flow_times`, `flow_diffusion`) and the behavior log-density of each transition (`rollout_log_probs`), all read back
through the `TensorStore`, which re-hashes every tensor. The schedule and policy fingerprints, `executed_steps` and
`decisions_to_end` complete it. It raises on a decision another policy version sampled, on one without a
stochastic flow path, and on a changed input.

`FlowUpdateCollator` stacks rows and builds the policy's observation tensors through the policy's own
`build_observations`. With `decisions_per_batch`, it pads a short batch with copies of its last row that
`decision_mask` marks False. `outer_targets.py` attaches the outer targets for the whole decision, which every
transition of the decision takes: `attach_group_advantages` gives every row its rollout's group-relative advantage and
`trajectory_index`, and `attach_gae_inputs` gives the `trajectory_index`, `step_rewards` and `terminated` that
[PPO targets](#ppo-targets) read, the rollout's reward on its last executed step. Under `truncation: bootstrap` each
rollout its horizon cut also needs `flow_bootstrap_row`, the policy's input at the observation it stopped on, passed
under its `trajectory_index` in the trainer's `value_bootstrap_rows`. `FlowUpdateCollator` collates such rows to
their observations alone, and the critic values the state from the conditioning there, before the first step; the
returns it enters are frozen in the snapshot, so a resume reads none of it again.

`evaluate_flow_rows(policy, batch, *, schedule, fingerprints, with_values=False, level="transition")`
(`flow_evaluation.py`) rescores the recorded transitions with `rescore_flow_trace`, never on a resampled path. It
returns the log-densities carrying the policy's gradient and the rows' `rollout_log_probs` as the behavior
log-densities, with the trainer's frozen `old_log_probs` when the batch holds them. Every transition of a real
decision counts, and every padding decision is masked. The policy is a
[`FlowPolicy`](flow-expert.md#the-flowpolicy-interface), the module a wrap such as FSDP2 shards in place. Each of its
methods runs as exactly one call of the module itself, `self(...)`, so the wrap's hooks unshard what it reads:

- `encode_observation(observations)` runs once per batch and returns the conditioning;
- `state_values(conditioning)`, under `with_values`, values the pre-action state from the conditioning alone,
  before any velocity call: PPO's critic never sees a sampled action or a denoising state;
- `velocity(noisy_actions, timesteps, conditioning)` runs once per step, passes both inputs to that call by
  keyword and leaves the conditioning unchanged.

A forward pre-hook, which runs after FSDP2's input cast, checks every call. It raises before the forward runs when
`noisy_actions` or `timesteps` arrives in a dtype other than fp32, and the evaluator raises when a method runs no
forward or several or the velocity passes its inputs positionally. FSDP2's `cast_forward_inputs` rounds τ=0.7 to
0.6992 in bf16, and Halo's FSDP2 wrap sets it unless a layer class declares `FP32_INTERLAYER_RESIDUAL_ATTR`, so a
flow policy needs that cast off before it trains under FSDP2. SmolVLA's and the flow expert's layers declare it. On two
gloo ranks the toy below, sampled at the bf16 numerics a bf16 FSDP2 update computes at, scores its just-sampled
transitions at ratio 1 with both inputs fp32 at the wrapped forward. Sampled in fp32, its transitions sit 0.002 nats
from the bf16 update's, and the parity gate refuses them.

A row sampled under another schedule fingerprint or time grid also raises, and so does one sampled with another
checkpoint, processor or normalization fingerprint than `fingerprints`, which names the files the trained policy
loaded. The densities are fp32, computed outside the policy's forward.

### The flow surrogate

Each unit `u` of decision `d` takes the decision's outer advantage `A_d`: its rollout's group-relative advantage, or
its GAE advantage normalized over the update. With `r_u` the unit's ratio against `old_log_prob_source`, `w_u` its
weight (1 under `loss_reduction: decision`; under `trajectory`, the mean units per rollout over its own rollout's) and
`U` the step's active units on every rank, a step minimizes

`(1/U) Σ_u w_u [max(-A_d r_u, -A_d clip(r_u, 1 - ε_low, 1 + ε_high)) + kl_coef · KL_u]
+ value_loss_coef · (1/D) Σ_d huber(V_d)`,

where the surrogate term counts usable units only, `D` is the step's real decisions and the value term is PPO's
clipped Huber loss. Under `loss_reduction: fixed`, `w_u` is 1 and the first term divides by the decisions a full
step holds instead of by `U`. Under `decision` every transition weighs 1, and every decision holds K of them, so every
decision weighs the same. `group_rollouts` refuses groups of unequal size and `drop_tied_groups` drops whole groups, so under
`trajectory` every group weighs the same too, and under `decision` a group weighs its decisions.

`kl_coef` above 0 adds the closed-form KL from the policy's transition to a frozen reference's at the same recorded
state, `KL_u = Σ_k |m_θ,k - m_ref,k|² / (2 g_k² Δ)` over the unit's transitions, and the trainer then needs a
`reference_model`, refusing one at 0. The reference runs unwrapped, so it must hold its weights in the dtype the policy
computes in (bf16 under `bf16`), and the trainer refuses another: in any other dtype its transitions would differ from
the policy's by rounding alone. Before the first step, and again on a resume, every rank runs every row through the
reference without gradient (`FlowSdeEvaluator.reference_means`) and holds each row's transition means in memory.
They are never stored: the reference is frozen and the states recorded, so a resume computes them alike, and a batch
without them raises rather than leave the KL out. The step logs their mean as `reference_kl`. Against a reference
equal to the starting weights the first step's KL is exactly 0, on two bf16 FSDP2 ranks too. Every active unit then
carries a gradient, so a step whose advantages are all 0 still applies the KL's. GEM-4's evaluator reads no
`kl_coef`, and the trainer refuses one off its default. The flow path logs no analytic
KL to the old policy, whose transition means the snapshot would have to hold; `approx_kl` drives `target_kl` on both
paths.

Under `old_log_prob_source: behavior` the parity gate holds the trainer's pre-update transition densities against the
recorded ones, per transition and per unit, as it holds GEM-4's per element. `verify_behavior_policy`
(`recorded_likelihoods.py`) compares the numerics a store recorded in its provenance's `inference` with the update's
and refuses a store at other numerics, or under the behavior denominator one recording none; an entry script calls it
before building rows, whatever the policy. The behavior snapshot records the resolved `logprob_level`, `kl_coef`, the
evaluator's schedule fingerprint and the digest of the reference's weights, and a flow row's digest covers its path
tensors and fingerprints.

`tests/common/target_reaching.py` is a toy with a known optimum. A point starts at the origin and takes 4 steps, in
chunks of 2, toward a target in [-0.75, 0.75]²; the reward is minus the final squared distance, and a constant
action reaches 0. A small flow policy implements the interface, and its rollouts are recorded in schema 1.3 with
each path in a `TensorStore`. `tests/cpu/robotics/test_flow_rl.py` runs a reference GRPO loop, which is not the
trainer: rows, Halo's `group_relative_advantages` and the evaluator's clipped per-transition surrogate. At a
`sqrt_tau` schedule of scale 0.4 over 4 steps, 25 rounds of 8 groups of 8 rollouts raise the expected reward on
held-out targets from -0.64 to -0.26. Negated advantages lower it. `tests/cpu/robotics/test_flow_sde_update.py` trains
the toy through `ContinuousPolicyTrainer` instead, two epochs a round: 25 rounds raise the same reward to -0.26 under
GRPO and to -0.27 under PPO, and 10 rounds of negated advantages lower it to -0.84.

### SmolVLA on LIBERO

Under `policy: smolvla` (`examples/rl/libero/smolvla-grpo.yaml`) `robot_policy_rl.py` trains SmolVLA on the rollouts
`collect_rollouts.py --policy smolvla` sampled on native LIBERO ([SmolVLA](smolvla.md)). The update loads the
checkpoint at the dtypes it is stored in, as the worker ran it: a starting checkpoint holds the release's bf16 trunk
and its action expert in fp32 ([Trainable scope](#trainable-scope)). Before
building rows, `verify_behavior_policy` holds the store's recorded numerics against `smolvla_numerics` at
`per_device_train_batch_size`, so the update must batch the worker's 8 rows. `FlowSdeEvaluator` takes the one
Flow-SDE schedule the decisions recorded and the fingerprints of `model_name_or_path`'s files, the ones the rollouts
name, a resume's included. `flow_update_rows` and `attach_group_advantages`, or `attach_gae_inputs` under PPO, make
the rows, and `FlowUpdateCollator` builds their observations on the training device, where the worker built them.
`kl_coef` above 0 loads `reference_model_name_or_path` as the frozen reference, cast to the dtype the update computes
in. The policy must be stored in that dtype too. Against a uniform reference the release's mixed dtypes would leave a
rounding floor in the KL, so a KL run samples from and updates a checkpoint saved in one dtype. The trainer saves the
policy as `save_pretrained` writes it, which `load_smolvla_checkpoint` reloads at the same dtypes for the next round. Under PPO
each rollout its horizon cut adds a `flow_bootstrap_row` under its `attach_gae_inputs` index, and the trainer values
it from there under `truncation: bootstrap`. `smolvla-grpo.yaml` and `smolvla-ppo.yaml` take 256 decisions a step at
5e-7 and set `target_kl: 0.15`, so an update ends where its approx KL passes the bound rather than skipping steps.

### Trainable scope

`trainable_scope` picks what the update trains, `action_expert` unless set: the modules the policy's class names in
`ACTION_EXPERT_MODULES`, SmolVLA's expert layers and norm with its state, action and time projections, as lerobot's
`train_expert_only` trains them. `backbone` trains the policy's other top-level modules beside a frozen expert: a flow
expert's `backbone`, SmolVLA's vision tower, connector, embeddings and text layers. `full` trains the whole policy.
`apply_trainable_scope` (`trainable_scope.py`)
freezes the rest and refuses a scope holding any parameter not stored in fp32, and the recipe steps it with fp32
AdamW (`bf16_optimizer: false`). A bf16 step moves a weight by a whole ulp or not at all, and a transition's density
sums those jumps over every action coordinate: job 19230537 fine-tuned the whole release under AdamWBF16 at 5e-6, and
its second step logged an approx KL of 6.2, a median log-ratio of -6.0 and 15 refused units, and skipped until
`max_consecutive_skipped_steps` stopped it. `scripts/robocasa/prepare_flow_rl.py` writes the starting checkpoint
with the scope stored in fp32 and the rest as it was; the worker samples from it at those numerics, and every
update saves them unchanged. A PPO critic trains in fp32 beside the expert.

A [flow expert](#flow-experts) under `full` or `backbone` trains its backbone, so the backbone must be stored in fp32:
an expert SFT saved over a backbone loaded at fp32 (`bf16: false`). The VLM family then saves the trained backbone
inside the export ([Saving and loading](vlm-conditioning.md#saving-and-loading)), and every later update of that export
saves it again.

Every trained parameter shares one dtype, the one the update computes in (`bf16: false` for fp32). The update runs
data parallel under FSDP2 at any world size. There no frozen parameter may share the trained dtype: the trainer keeps
the frozen trunk out of the shard groups by its dtype alone, so each group holds fp32 parameters only. Under
`backbone` the frozen expert holds fp32 weights, SmolVLA's projections and cross-attention keys and values among them,
and so does a `vlm_command` expert's backbone under `action_expert`: those scopes train on one process. GPU job
19232297 trained SmolVLA and the flow expert this way, bf16 trunk frozen and fp32 expert under fp32 AdamW. Its first
two steps were bit-identical on one and two H200s.

Before any weight loads, the update refuses:

- `model_revision`: the port loads the release at its pinned revision;
- DataLoader workers and pinned memory, which cannot hold tensors built on the GPU;
- `kl_coef` and `reference_model_name_or_path` given apart;
- PPO under `truncation: bootstrap`: no Flow-SDE row values the observation a horizon cut a rollout on;
- tensor, context, pipeline or expert parallelism: a Flow-SDE update runs data parallel only, under FSDP2;
- a scope that trains the backbone of a flow family whose `saves_trained_backbone` is False, GEM-4-VLA's: no save of
  it holds a trained release, so no round could load the export;
- a checkpoint another flow family saved than the binding's `action_expert` trains, or whose record names another
  backbone than `policy`;
- rollouts sampled under more than one setting, or under settings the policy's distribution does not take.

`tests/cpu/robotics/test_rl_rounds_lifecycle.py` runs two rounds of a tiny SmolVLA, saved at the release's dtypes, on
the fake LIBERO server through `rl_rounds.py`, every stage in-process. Each update's first step logs `ratio` 1 and
`rollout_gap` 0 exactly, and its weights move. Round 1 samples from round 0's saved update at the same numerics and
the same dtypes, and its own update passes the same gate. A tiny policy saved in fp32, with its starting weights as
the reference, logs a first-step `reference_kl` of exactly 0. A tiny VLM expert saved over its fp32 backbone and
updated under `full` exports a backbone and an expert that both moved; the family loads the export, whose
`derived_from` names the checkpoint fingerprint its rollouts record.

## Joint token-and-flow GRPO

A [command flow expert](vlm-conditioning.md#command-decisions-on-native-libero) writes a tool-call span at a planning
decision and samples the Flow-SDE path under it; a motor decision samples only a path, under the span it carries. Its
binding, `action_expert: command_flow_expert` with `distribution: command_flow_sde` and family `vlm_command` (Ministral 3
and Neso-4B), trains both in one loss: every sampled span token and every transition is a unit of one term under its
rollout's group advantage, the policy factors the joint objective sums.

`command_flow_update_rows` (`command_flow_update_rows.py`) makes one row per decision of either kind, rebuilt and held
to its digest and to the prompt ids its decision recorded:

- a planning decision's row encodes its span as sampled, with each token's behavior log-probability;
- a motor decision's row encodes the span of the decision its `command_from` names, the span the digest covers;
- a span that parsed to no command has no path, and its row holds zeros on the schedule's grid in the path's place.

A plain `flow_sde` path or one under the `zero` schedule is refused. `CommandFlowUpdateCollator` builds the
observations through the family's builder and marks each sampled span.

`CommandFlowSdeEvaluator(sampling, fingerprints)` (`command_flow_evaluation.py`) scores at `logprob_level: factor`, `M +
K` units per decision with `M` the adapter's span bound, from one encode of each decision's prompt and span:

- slot `j` is `log_softmax(span_logits / T)` at its recorded token. `sample_span` drew the token from that softmax
  and recorded it from the encode that verified the span, the evaluator's own encode at the worker's batch shape, so
  the first step's ratio is exactly 1. It counts on a decision that sampled its span, for `j` below the span's length,
  the terminator included. On one H200 (job 19369520) the phase-1 Ministral 3 expert collected two episodes of
  `libero-spatial-joint-parity-sde-1x1-h64` in 24 s, its spans in 6.6 s of it, and the update's first step logged
  `ratio` 1 and `rollout_gap` 0 on both branches.
- transition `k` is rescored on the recorded path under that encode's conditioning through `rescore_recorded_paths`,
  which `FlowSdeEvaluator` shares. It counts where the decision sampled a path.

Each unit is labeled `command` or `flow` (`BRANCHES`), so each branch clips at its `branch_clip_epsilons` range and logs
its `<metric>/<branch>`, `rollout_gap/<branch>` among them ([The evaluation seam](#the-evaluation-seam)). The evaluator
freezes `old_log_probs [M + K]` and refuses rows sampled at another temperature, schedule, grid or files.

The flow branch reaches the expert and the backbone up to the read layer, the vision tower and the embeddings, a motor
decision's through its carried span's positions too. Only the token branch reaches the layers at or above the read
layer and the final norm. An expert that reads [command features](vlm-conditioning.md#command-features) reads, in
each row, the features its rollout's worker read, rebuilt from the payload's `command_state` and `command_steps` and
the row's span; the flow branch alone reaches its command projection.

The update trains the whole policy unless `trainable_scope` names a part ([Ablations](#ablations)), and exports
through the family, which saves the backbone beside the expert once it trained. Before any weight loads it refuses:

- the `command` branch scored under `trainable_scope: action_expert`: a frozen backbone writes the span, so its tokens
  would count as units no trained parameter reads;
- PPO: a value head pools every feature position, the span's among them, so its baseline would depend on the action it
  scores;
- `kl_coef` or a reference: the evaluator holds no KL for a token, and the objective is reward-only;
- `bf16` or `bf16_optimizer`: a bf16 step moves a weight by whole ulps, which each token's and transition's ratio
  magnifies.

The recipe is [`ministral3-3b-joint-grpo.yaml`](../../examples/rl/libero/ministral3-3b-joint-grpo.yaml). It steps the
backbone at `learning_rate` 2e-7 and the expert, its command projection included, at `expert_learning_rate` 5e-7, the
expert-only flow recipes' rate, each decaying over the round's update under `cosine_with_min_lr` to a tenth of its own
rate. `expert_learning_rate` takes a flow policy's `ACTION_EXPERT_MODULES` ([Trainer Architecture → Optimizer
construction](../reference/trainer-architecture.md#optimizer-construction)); GEM-4's update refuses it.
[`ministral3-3b-command-flow-grpo.yaml`](../../competition/recipes/ministral3-3b-command-flow-grpo.yaml) scores the
`flow` branch alone under `trainable_scope: action_expert`, the expert at `learning_rate` 5e-7 decaying to 5e-8.

`scripts/robocasa/check_joint_gradients.py` (`halo run robocasa/check-joint-gradients`) checks the update on
`--decisions` of a store, its first planning, motor and unparsed decision leading, scored in batches of the rows the
worker ran. It reports each branch's largest gap to the worker's log-densities, and the norm of the token, flow
(planning and motor apart) and joint log-likelihood gradients per parameter group: the vision tower and projector, the
text layers below the read layer, those at or above it, the embeddings and head, and the expert. It fails when a gap
passes `--gap-tolerance` (the update's `behavior_gap_tolerance`), when in a group the joint gradient differs from the
token gradient plus the flow gradient, when a branch reaches a group above it should not or misses one it should, and
when a motor decision's transitions send no gradient to its carried span's input positions. Each gradient is
accumulated in the parameters' own `grad` and read before the next, so the check holds one gradient copy beside the
model.

`tests/cpu/robotics/test_command_flow_update.py` collects tiny Ministral 3 and Neso-4B command experts on the fake
LIBERO server, their spans forced to a `move_to`. The update's first step logs `ratio` 1 and `rollout_gap` 0 for each
branch, and its export moves every group. It also pins each kind's unit masks, the joint gradient against its branches'
sum, the refusals, exact scores of spans drawn from the policy's own softmax, and the check script, which fails on
tokens scored at another temperature, a detached branch and a motor decision that carries no span. A token-only update
of the whole policy at `weight_decay` 0 hands the trainer no motor decision and leaves the expert's weights as they
were, a flow-only update of the expert logs no token metric and leaves the backbone, and a backbone update moves every
group but the expert.

`tests/cpu/robotics/test_rl_rounds_lifecycle.py` runs two joint rounds of a tiny Ministral 3 command expert through
`rl_rounds.py` on the fake LIBERO server under rule feedback. Each update's first step logs `ratio` 1 and `rollout_gap`
0 for both branches, and its export moves every group. Round 1's collection and update each load round 0's export,
backbone and expert, bit for bit as the export wrote them, and its decisions name the export's fingerprints, which hold
its `backbone_file_sha256`. A rollout carries its first command into the next chunk and plans again at a later one,
and the first decision shown a rule correction plans again for it.

### Ablations

`scored_branches` names the branches the update scores, `[command, flow]` unless set. `CommandFlowSdeEvaluator` leaves
every unit of another branch out of its term mask and its row units, so no loss, divisor, gate or metric counts it,
and a step logs `<metric>/<branch>` for the scored branches alone. A decision holding no scored unit, a token-only run's
motor decision or a flow-only run's unparsed span, enters no batch, and a store left with none raises. The behavior
snapshot records the branches, so a resume under others raises. With `trainable_scope`, they set the attribution runs
apart from the joint one:

| Run | `scored_branches` | `trainable_scope` | What trains |
|---|---|---|---|
| Joint | `[command, flow]` | unset (`full`) | the expert from the transitions, the backbone from both |
| Token-only | `[command]` | `backbone`, or unset | the backbone; unset, the expert's gradient is 0 and only `weight_decay` moves it |
| Flow-only | `[flow]` | unset, or `action_expert` for the expert alone | the expert, and under `full` the backbone up to the read layer |
| VLM alone | `[command, flow]` | `backbone` | the backbone from both branches, beside a frozen expert |

`backbone` and `action_expert` train on one process ([Trainable scope](#trainable-scope)). Every run keeps the joint
recipe's other fields, cohort, seeds and rounds, so their evaluations compare at one budget.

### The commanded-reaching toy

`tests/common/commanded_reaching.py` is a hierarchical toy: a point must end on whichever of two targets a bit names.
A shared trunk embeds the point's position with each target. The command head scores each target from its embedding
and whether the bit names it, one scorer for both, and draws `left` or `right`, then the terminator. The velocity reads
the named target's embedding with the span's token embeddings and never the bit. A rollout's first decision plans and
its second carries the command, and both are recorded as schema 1.4 command flow rollouts.
`tests/cpu/robotics/test_command_flow_update.py` trains them through `command_flow_update_rows`,
`CommandFlowSdeEvaluator` and `ContinuousPolicyTrainer` under `loss_reduction: fixed`, from a flow-matching warm start
whose motor follows its command and whose head names either target alike. 40 rounds of 8 groups of 8 rollouts at 3e-4
raise the held-out expected reward from -0.734 to -0.323 and the probability of naming the bit's target from 0.486 to
0.742; over policy seeds 0 to 2 they rose by 0.38 to 0.42 and 0.26 to 0.29. 15 rounds of negated advantages lower them
to -1.138 and 0.394.

## Synchronous rounds

`scripts/robocasa/rl_rounds.py` (`halo run robocasa/rl-rounds`) alternates the two halves for the policy its
`--config` recipe names. Round `r` runs these steps:

1. `collect_rollouts.py` samples `--group-size` rollouts per episode from the newest checkpoint, at
   `--policy-version r`. GEM-4 runs `--task` episodes from seed `--seed + r * --episodes`, so each round sees new
   start states. A flow policy runs a frozen Flow-SDE `--cohort` with its noise, and a command flow expert's span
   tokens, seeded at `--seed + r`. A recipe's `rollout_feedback: rule` has every collection run the rule worker's
   [corrections](feedback.md), with `rollout_feedback_every`, `rollout_feedback_max` and
   `rollout_feedback_stalled_holding` passed as `--feedback-every`, `--feedback-max` and `--feedback-stalled-holding`.
   A `--feedback` flag in `--collect-args` is refused before the first collection, since it would reach the
   evaluations too.
2. `robot_policy_rl.py` updates that checkpoint on the round's store under torchrun.
3. The update's last checkpoint becomes the next round's policy. The worker reloads it from disk; no weights are
   pushed.
4. Under `--eval-cohort`, `collect_rollouts.py` runs the update once on that deterministic cohort into
   `<round>/eval`, a flow policy's noise seeded at `--seed` every round, without corrections, so each round's
   evaluation draws the same noise at each decision ([Decision draws](rollouts.md#decision-draws)). Under rule
   feedback it runs it again with them into `<round>/eval-feedback`.

Only the last `--keep-policies` rounds keep their weights. A round starts from fresh optimizer state.
`<out>/rounds.jsonl` records one line per round:

- `sampled_from` and `policy`, the checkpoints the round collected from and saved;
- `settings`: the recipe as written, without the fields the round sets on the update's command line, the commit the
  repository was checked out at (`code_commit`), the `cohort` and `eval_cohort` by their digests, `task`, `episodes`,
  `horizon`, `group_size`, `nproc` and the round's `seed`;
- `rollouts`, the collection's summary, with the sampling and executed steps it resolved, the fingerprints its
  decisions recorded and the corrections it issued;
- `evaluation` and, under rule feedback, `evaluation_with_feedback`, the evaluations' summaries.

## Matched feedback comparison

Two `rl_rounds.py` runs compare RL without corrections against RL whose rollouts carry the rule worker's, from one
start checkpoint at one environment budget. Their recipes differ only in the `rollout_feedback` fields
([RobotPolicyRLScriptArguments](../reference/configuration-reference.md#robotpolicyrlscriptarguments)) and
`output_dir`, as `examples/rl/libero/ministral3-3b-joint-grpo.yaml` and `ministral3-3b-joint-grpo-feedback.yaml` do for
joint GRPO. Both runs take the same commit, `--model`, `--cohort`, `--eval-cohort`, `--group-size`, `--rounds`,
`--seed` and `--nproc`. Each round then collects the cohort's episodes `--group-size` times in both arms, each up to its frozen horizon. The steps an arm
used differ, since a success ends an episode, and the summaries report them. Rule feedback needs a binding whose
collected policy reads it, as the command flow expert does: `collect_rollouts.py` stops on any other before loading a
model ([Policies that read feedback](feedback.md#policies-that-read-feedback)).

Both arms evaluate each update without corrections. The feedback arm also evaluates it with them, which tells a
better policy from one that leans on corrections at test time. The update scores no feedback text: a correction
changes the prompt a decision conditions on, never its scored units or its reward.

`scripts/robocasa/compare_feedback_arms.py --baseline <a>/rounds.jsonl --feedback <b>/rounds.jsonl` refuses, naming
what differs with both values, unless:

- both arms ran the same rounds, the baseline without corrections and the other arm with them every round;
- each arm's rounds each sampled from its last round's update, under one set of feedback fields;
- their first rounds sampled from one checkpoint, by the fingerprints its decisions recorded;
- each round ran under the same `settings`, the code commit included and the recipe compared without its feedback
  fields, and collected and evaluated the same number of episodes under the same sampling and executed steps.

It prints one JSON line per round with each arm's success, episodes, steps, corrections and evaluation success, then
a summary of the steps and corrections each arm used and its last evaluations.

## One GRPO update

`scripts/robocasa/rl_update_check.py` groups a store's rollouts by episode through `group_rollouts`, with the same
refusals. It scores the episodes with the `--reward` terms and takes group-relative
advantages with Halo's own `group_relative_advantages` (group-scaled). Then it applies one AdamW step, on the
parameters matching `--trainable`, to the clipped surrogate over sampled tokens or action elements, with the
recorded log-likelihoods as the old policy. It rescores the same decisions afterwards and fails unless the
advantage-weighted change of their log-likelihoods is positive.

This is a check run in one process, not a training path: it shares the objective's pieces with the trainer but none
of its batching, sharding or weight sync.

## Chat policies under environmental GRPO

`scripts/training/grpo/robocasa_chat.py` (`halo launch robocasa-chat`) trains Qwen3.5 or Ministral 3 with
[async environmental GRPO](../training-methods/async-grpo/README.md) on RoboCasa or native LIBERO, sampled by Halo's
vLLM image. Each episode of `episode_cohort` (`build_cohort.py`) is one prompt row, so a generation group starts from
the one scene the cohort froze
([RoboCasaChatGRPOScriptArguments](../reference/configuration-reference.md#robocasachatgrposcriptarguments)). The
simulator the cohort was frozen against picks the environment, `robocasa_chat` or `libero_chat`, which the YAML's
`environment_type` must name. The recipes are `examples/rl/robocasa/chat-grpo-*.yaml` and
`examples/rl/libero/chat-grpo-*.yaml`; each header gives the simulator, cohort, vLLM and trainer launch lines. Image
rows train under plain FSDP2 data parallelism.

### The environment

`RobotChatEnvironmentBase` (`chat_environment.py`) holds what both simulators share, and each subclass names its
backend, state layout and chat policy. The script registers the cohort's environment before its first build. Each
episode holds one simulator session, opened round-robin on the servers with a free slot under an id the environment
names, and closed when the episode is released or its start fails. Before training, `verify_backend` checks every
server against the simulator `episode_cohort` was frozen against, which the script hands the environment as
`simulator_identity`: round-robin would otherwise play one group's episodes under different simulator revisions. A
session must also resolve the scene its cohort episode pins and, where the cohort pins one, start from its digest: an
episode that starts elsewhere fails at its reset, its session closed. The horizon is the cohort entry's, which
`build_cohort.py` reads from the server's registry, and the server ends the episode there.

- A turn is one decision, written by the chat policy with each frame as a PNG `image_url` data URI. The view is
  Markovian: the engine reads the latest decision's prompt alone (`rewrites_history_in_view`), so rows are per turn.
- A turn runs as the closed-loop runner runs a decision: under the step controller the policy builds for it, or as
  the chunk the answer decodes to, its first `executed_steps` actions clipped (`execute_decision`). An answer that
  decodes to no action ends the episode as `invalid_action`. The next turn's context carries the action that ran last
  and the observation each earlier answer was decided on, as the runner's does.
- Task success is the grade's objective, weighted by the run's `environment` reward term. `shaping_weights` adds other
  `episode_reward` terms, each its own reward component. An episode the turn or token budget cuts ends `aborted`.
- Each environment instance keeps its live episodes' frames in a directory of its own under `image_store` (point it
  at node-local scratch). Releasing an episode deletes its frames, except those another live episode holds, since the
  engine and the trainer read each turn's frames from its messages; closing the environment removes the directory. An
  episode holds every simulator step's frames, at most horizon times cameras PNGs of about 50 KB for a 256x256 RoboCasa
  frame: 900 frames, about 45 MB, at the recipes' 300-step horizon and three cameras. A step's disk peak is that times
  the episodes live at once, which the simulators' session slots bound.

### RoboCasa turns

`RoboCasaChatEnvironment` (`robocasa_chat`) shows the system turn and the latest decision's user turn, written by the
chat policy's `decision_messages`. An answer decodes through the chat policy's codecs: action tokens from the text,
robot tool calls from the server's parsed calls or else the text. Robot tools expand under the gripper command in
force. `tests/common/goldens/robocasa_chat_turns.json` pins what it shows and runs under both action formats.

| `environment_kwargs` key | Default | Meaning |
|---|---|---|
| `simulator_endpoints` | required | the `halo-robocasa` servers |
| `image_store` | required | the directory each environment instance keeps its live episodes' frames under |
| `simulator_identity` | set by the script | `episode_cohort`'s frozen simulator, which every server must run; the script refuses one in the YAML |
| `action_format`, `tool_call_syntax` | `action_tokens`, `qwen_xml` | as in [Chat policies](chat-policies.md#action-formats) |
| `cameras`, `state_keys`, `actions_per_decision`, `history`, `bins` | RoboCasa's cameras and state, 8, 0, 256 | the `ChatPromptFormat` the SFT rows used; a cohort episode must render every camera, and a robot-tools session also asks for `robot0_base_to_eef_pos`, which the calls expand from |
| `prompt_version` | set by the script | how the decisions' texts are separated: the [version](chat-policies.md#prompt-format) `model_name_or_path` was fine-tuned on, which one set in the YAML must agree with |
| `executed_steps` | `null` | actions of each chunk run before the next decision; `null` runs the whole chunk |
| `shaping_weights` | `{}` | `valid_outputs`, `actions_in_bounds` or `action_smoothness` by weight; `task_success` is refused |
| `request_timeout_s`, `session_wait_s` | 300, 600 | a simulator request's deadline, and how long a reset waits out busy servers |

### LIBERO turns

`LiberoChatEnvironment` (`libero_chat_environment.py`, `libero_chat`) writes each turn in Neso-18K's transcript form
([LIBERO chat turns](chat-policies.md#libero-chat-turns)): the system turn, the task, the last robot tool call and that
call's result, the end effector's state as JSON followed by the main and wrist frames. A turn carries one earlier
answer, rebuilt from the sampled ids that wrote it. The engine runs no tool parser and the request sends no tools:
the environment reads each answer's span with the checkpoint's processor (`find_tool_command`, Neso's `mcp__robot.`
names included), and `ToolCommandExecution` runs its command closed loop until it completes or has run
`max_command_steps`. A turn the engine returned without its sampled ids raises. A span that writes no single LIBERO
tool call ending at its turn end, a cut one, or a `move_to` ends the episode as `invalid_action`: LIBERO records no robot base position to place a base-frame target, and the
state shown is world-frame. The checkpoint's chat template must render images in a tool result, as a Ministral 3
fine-tuned on Neso-18K ships; the environment refuses one that writes the result as text. Beside the shared metrics,
each episode logs `episode/decisions`, `episode/parsed_decision_frac` (spans that parsed to a LIBERO tool call,
`move_to` included), `episode/ran_decision_frac` and `episode/completed_command_frac` (commands that completed before
their step cap).

| `environment_kwargs` key | Default | Meaning |
|---|---|---|
| `simulator_endpoints` | required | the `halo-libero` servers |
| `image_store` | required | as on RoboCasa |
| `simulator_identity` | set by the script | as on RoboCasa |
| `processor_name_or_path`, `processor_revision` | set by the script | the trained checkpoint (`model_name_or_path`, `model_revision`), whose processor reads the spans and whose family names the tool-call syntax; the script refuses either in the YAML |
| `chunk_steps`, `max_command_steps` | 8, 64 | a `set_gripper` completes once the fingers held still over `chunk_steps` steps; a command stops at `max_command_steps`. `executed_steps` is refused: no command is cut |
| `shaping_weights`, `request_timeout_s`, `session_wait_s` | as on RoboCasa | as on RoboCasa |

Chat cohorts of LIBERO-Spatial and LIBERO-Object over init states 0 to 9 freeze with `--temperature 1.0` and no
`--executed-steps`, as each command runs to its own end. Spatial's top-drawer task starts elsewhere on a simulator
that already ran it, so its episodes need fresh servers ([State and
reproducibility](libero-simulator.md#state-and-reproducibility)).

### The trainer

`ImageEnvironmentalGRPOTrainer` (`halo/trainers/grpo/environmental/image_trainer.py`) derives from the environmental
trainer and carries each turn's frames beside its row:

- The turn's view is rendered and expanded by the checkpoint's processor, and the expanded ids must equal the engine's
  `prompt_token_ids`, as offline GRPO's VLM collator checks its stored ids. A turn that differs, or comes back without
  them, fails the step on every rank.
- The batch holds `pixel_values` and their grid (Qwen3.5) or sizes (Ministral 3) back to back, `num_images` per row and
  `mm_token_type_ids` padded with the prompts. TRL's shuffle and split carry them with their rows, and TRL's loss
  forward reads them. The policy recompute and the reference pass score with them too.
- An image batch scores through TRL's full-logits forward on every rank, one chunk at a time. A chunk whose rows show no
  image (padding and dummy rows) forwards none, since a vision tower fails on an empty `pixel_values`.
- The round's pixels stay on the device until it trains: about 1.5 MB per Qwen3.5 frame in fp32.
- The completions record shows `<image>` for each frame.
- An image episode that falls back to one re-rendered row leaves the baseline, as that row holds no frames. A step
  whose frames stack at two shapes (Pixtral keeps each frame whole) fails on every rank.

It refuses `train_on_sampled_tokens: false`, `packed_microbatch_tokens`, `score_centering_top_k`,
`isr_engine_reference`, `routing_replay` and `length_ordered_microbatches: true`, whose shared code builds text rows;
unset, the length deal stays off. It refuses `rollout_backend: sglang`, as Halo's vLLM image serves the image turns. It
refuses TP, ETP, EP, CP and PP: the TP leader's broadcast carries top-level tensors alone, CP would split a prompt's
placeholders from its pixels, and EP and PP never ran with image rows. The script applies the vision fields, so a
batch holding no image raises where its reduces could not pair with a peer's
([Shard groups](../parallelism/data-parallelism.md#shard-groups)).

### Serving

- `--limit-mm-per-prompt '{"image": 3}'` admits three cameras; raise it with `history`. A LIBERO turn shows two.
- Qwen3.5 takes 64 tokens for a 256x256 frame, 504 for a three-camera prompt. Ministral 3 resizes each frame to
  280x280: 110 tokens a frame, 631 a prompt.
- Serve Ministral 3 with its HF config and tokenizer at `--max-model-len 16384`, the most that config serves. A
  Hub release needs `--config-format hf --load-format safetensors --tokenizer-mode hf`: vLLM's default route for it
  is the native class, which no weight push lands in as sent
  ([Dense mistral3 towers](../infrastructure/rollout-servers.md#dense-mistral3-towers)).
- The trainer relies on vLLM returning the expanded image placeholders in `prompt_token_ids`; the id check fails the
  first step where it does not.
- RoboCasa's robot tools need the family's tool parser: `--enable-auto-tool-choice --tool-call-parser qwen3_xml` on Qwen3.5
  ([Running it](../infrastructure/rollout-servers.md#running-it)). vLLM 0.32.0's parser coerces each argument to the
  tool schema's type, so vectors and distances reach the codec as numbers. A call the engine cut at
  `rollout_max_tokens` decodes to nothing.
- The recipes sample at `rollout_top_p: 1.0`. Under `--logprobs-mode processed_logprobs` a top-p cut renormalizes every
  uncertain token, so the engine's log-probs sit above the trainer's: at 0.95 the trainer read 0.036 nats per token
  below them and half the tokens as certain, at 1.0 0.002 below.

### Validation

Qwen3.5-4B, from its base checkpoint with robot tools, has run the script against Halo's vLLM 0.32.0 image. Ministral
3 3B, from its base checkpoint with action tokens, has run its preflight and two steps against the same image: the
expanded image tokens matched the engine's on every turn, and the base model wrote no valid action-token block, so no
step carried a gradient. Its trainer and engine log-probs differ by 0.147 nats per token on average (Qwen3.5: 0.023).
One measured difference: vLLM resizes a 256-pixel Pixtral frame slightly differently from the trainer's processor,
while at 280 pixels the two agree. Whether it accounts for the gap is untested, and Ministral 3's ratios are not to be
trusted until the gap is explained.

On LIBERO-Spatial, recovery-75 has run the preflight and two steps of four episodes against the same image, on two
H200s. Every turn's expanded view matched the engine's prompt ids, the tool-result frames and the carried call among
them. The trainer's log-probs sat 0.015 nats per token from the engine's on the first step and the IS ratio averaged
0.999. An unchanged push left the served log-probs bit-identical, and the push after the first step moved them. The
release wrote a Neso-style call in 8 of its first 10 answers. Each that ran was a `move_by`, and two episodes reached
the 220-step horizon. No episode succeeded. After one update at a learning rate of 1e-5, the second step's answers
dropped their reasoning, which `find_tool_command` refuses.

`tests/gpu/trainers/other/test_entry_scripts.py --method grpo/robocasa-chat` runs the script end to end on the `vlm`
server pass ([Tests](../contributing/README.md#tests)), against the fake halo-robocasa server reporting RoboCasa's
state: two steps saving each, a resume to the third, and the export loaded and moved off the base.
