# RL on RoboCasa rollouts

RoboCasa rollouts carry what a policy-gradient step needs:

- groups of rollouts that share an initial state (`collect_rollouts.py --group-size`);
- each decision's exact input digest;
- the sampled output, with the log-likelihood the inference worker gave it.

`halo/robotics/rl/` turns those into rewards, trainer-side likelihoods and update rows. `ContinuousPolicyTrainer`
(`halo/trainers/continuous_policy/`) updates GEM-4-VLA on them with GRPO or PPO, one synchronous round at a time. Two
scripts check the pieces before a run: whether the trainer scores a rollout as the worker did, and whether one GRPO
update moves the policy toward its advantages. Chat policies have no update path yet.

## Rewards

`episode_reward` (`episode_rewards.py`) sums weighted terms read from the trajectory, the same for token and
continuous policies:

- `task_success`: the simulator's native success.
- `valid_outputs`: the share of decisions whose output decoded into actions, a format reward.
- `actions_in_bounds`: the share of sampled action elements inside the action space, before the rollout clipped them.
- `action_smoothness`: minus the mean absolute change between consecutive executed actions.

Feedback is not a term, so an episode earns the same with corrections shown or not.

## Recomputing recorded likelihoods

`recorded_likelihoods.py` rebuilds a decision's context from the trajectory, the action executed just before it
included, as the rollout built it. The rebuilt input must hash to the digest the rollout recorded, or the trainer
would score another input than the policy acted on. A chat policy must also render it to the prompt ids the decision
recorded: the digest covers the messages, frames and tools, not a processor or chat template changed under the same
model path.

`sampled_decisions` picks every decision whose [`trace_kind`](README.md#sampling-traces) is `categorical`,
`gaussian` or `flow_sde` and skips `deterministic` ones. A `flow_sde` decision's likelihood is the behavior
log-density of each denoising transition, a tensor in the trajectory store, so the call takes the store's
`TensorStore` and raises on a flow decision without it. A chat completion that decoded into no action counts: it
ended its episode as `invalid_action`, and the `valid_outputs` penalty has to reach its tokens.

- A chat decision is scored by teacher forcing the sampled token ids after the prompt the inference worker rendered,
  through the same `render_chat_inputs`. Logits are divided by the sampling temperature, the distribution the
  worker draws from with top-k off ([Inference workers](rollouts.md#inference-workers)). `top_p < 1` raises,
  because truncation reshapes the distribution token by token.
- A GEM-4 decision is scored by the Gaussian log-density of its recorded `policy_actions`, the chunk as sampled in
  the policy's normalized space. The denormalized chunk cannot be used: a dimension the demonstrations hold
  constant (q01 = q99, as PandaOmron's torso is in CloseFridge) maps every sample to one value. Scoring the
  denormalized chunk put the gap at up to 84 nats.

`scripts/robocasa/check_likelihood_parity.py` reports the gap between the worker's and the trainer's
log-likelihoods over a store's sampled decisions. Both check scripts take the `--action-format` a chat store was
collected with, since the format sets the system prompt and tools the digest covers.

## The policy update

`scripts/training/robocasa_gem4_rl.py` (`halo launch robocasa-gem4-rl`) trains the checkpoint the rollouts in
`rollout_store` were sampled from ([Gem4RLScriptArguments](../reference/configuration-reference.md#gem4rlscriptarguments),
[ContinuousPolicyConfig](../reference/configuration-reference.md#continuouspolicyconfig)). `gem4_update_rows`
(`gem4_update_rows.py`) makes one row per sampled decision and raises on any of these:

- the rebuilt input does not hash to the recorded digest, which also holds `model_name_or_path` to the path the
  rollouts named;
- another policy version sampled the decision, so a round trains only on its own rollouts;
- the decision recorded no sample, which a temperature of 0 never does.

A row holds the sample in the policy's normalized space, its recorded per-element log-densities, and which steps of
the chunk the environment executed. The ratio is taken over executed steps only, at `logprob_level`:

- `chunk` (the default): one ratio per decision, the log-densities summed over its steps and dimensions. RLinf's pi0
  recipes, its RoboCasa one included, and πRL treat the chunk as one action this way.
- `action`: one ratio per step, summed over the 12 dimensions, as CleanRL and Stable-Baselines3 sum a Gaussian.
- `element`: one ratio per element.

The loss is PPO's clipped surrogate, `max(-A r, -A clip(r, 1 - clip_epsilon_low, 1 + clip_epsilon_high))`, averaged
over the batch's ratios. The training forward passes `perturb_head_input=False`: in training mode GEM-4 adds noise to
its action head's input, and on the tiny policy that put recorded samples up to 69,691 nats off.

The ratio's old log-densities are the trainer's own, as verl and molt take theirs. Before the first step every rank
runs every row through the wrapped policy at training's batch size, in training mode and under its autocast. The
first step's ratio is then 1, whatever the inference worker computed. The worker's log-densities stay on each row as
`rollout_log_probs`, and `rollout_gap` logs how far they sit from the trainer's. They are a poor stand-in for the old
policy. From the SFT checkpoint on one A100, the worker scored one decision at a time and the trainer eight. A chunk
sums 96 log-densities at a standard deviation of 0.1, so bf16 rounding of the mean adds up. With the worker's
numbers as the old policy, a quarter of the chunks were clipped before any update.

`advantage_estimator` picks the advantage:

- `group`, GRPO. `group_rollouts` (`rollout_groups.py`) groups the rollouts by episode and refuses groups of unequal
  size, a member that recorded no start digest or simulator identity, and members that differ in start digest,
  episode spec (task and horizon included), first instruction, action spec, simulator identity, realized scene or
  the reward terms their steps record. The start digest hashes the physical state alone, so a scene that renders
  another style is caught by the scene comparison.
  Each rollout's `episode_reward` goes through Halo's `group_relative_advantages`, and every decision of the rollout
  takes its advantage. Under `drop_tied_groups`, groups whose rewards all tie are
  skipped, as RLinf's `filter_rewards` skips groups that all succeed or all fail; a store whose groups all tie raises.
- `value`, PPO. The script attaches a value head when the checkpoint has none: an MLP (512, 256, 128) over the action
  head's states pooled over the chunk, with its input detached, as RLinf's pi0 critic is. The last decision of a
  rollout earns its reward. Before the first step, with the weights the rollouts came from, the trainer runs every
  row through the policy for its value and computes GAE over each rollout's decisions (`discount`, `gae_lambda`). A
  rollout ends terminal, and the advantages are normalized over all rows. The value loss is a clipped Huber loss
  (`value_clip`, `value_huber_delta`) weighted by `value_loss_coef`.

The value head trains at the policy's learning rate. RLinf gives it its own, 20 times higher; Halo's optimizer builds
no per-group learning rate.

`action_std_bounds` holds the Gaussian's standard deviation inside `[low, high]`. The bounds are saved in the policy's
config, so the next round samples inside them too. A run whose rollouts were sampled outside the bounds raises,
because clamped densities would not be the ones the worker recorded.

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

Every run's first step had a ratio of exactly 1, and the worker's chunk log-densities sat 0.15 to 0.24 nats from the
trainer's.

## Flow-SDE decisions

A flow policy's decision is scored transition by transition: each of its K stochastic denoising steps is one
likelihood unit ([Densities and ratios](flow-sde.md#densities-and-ratios)). `ContinuousPolicyTrainer` calls none of
this yet: it still scores GEM-4's chunk density in its own forward.

`PolicyEvaluation` (`policy_evaluation.py`) is what scoring hands the objective, for any policy:

- `log_probs [N, U]`, fp32, under the policy being trained, carrying its gradient;
- `behavior_log_probs [N, U]`, fp32 and detached, as the behavior policy recorded them;
- `unit_mask [N, U]`, bool, the units the objective counts;
- `values [N]`, fp32, the critic's value of each decision's pre-action state, or None.

`log_ratios()` is `log_probs - behavior_log_probs` on counted units and exactly 0 on the others, so a masked NaN or
inf gives a ratio of 1 and a zero gradient at its log-prob. A padding decision has no counted unit, and
`unit_mask.any(dim=1)` masks its value.

`flow_update_rows` (`flow_update_rows.py`) makes one row per decision of a rollout. A row holds the prepared payload,
checked against the recorded digest as GEM-4's rows are. It also holds the recorded path (`flow_states`,
`flow_times`, `flow_diffusion`) and the behavior log-density of each transition (`rollout_log_probs`), all read back
through the `TensorStore`, which re-hashes every tensor. The schedule and policy fingerprints, `executed_steps` and
`decisions_to_end` complete it. It raises on a decision another policy version sampled, on one without a
stochastic flow path, and on a changed input.

`FlowUpdateCollator` stacks rows and builds the policy's observation tensors through the policy's own
`build_observations`. With `decisions_per_batch`, it pads a short batch with copies of its last row that
`decision_mask` marks False. `outer_targets.py` attaches the outer targets for the whole
decision: `attach_group_advantages` gives every row its rollout's group-relative advantage, and `attach_gae_inputs`
gives the `trajectory_index` and `rewards` GAE reads.

`evaluate_flow_rows(policy, batch, *, schedule, fingerprints, with_values=False)` (`flow_evaluation.py`) rescores
the recorded transitions with `rescore_flow_trace`, never on a resampled path. It returns `log_probs [N, K]` and the
rows' `rollout_log_probs` as the behavior log-densities. Every transition of a real decision counts, and every
padding decision is masked. The policy is the module a wrap such as FSDP2 shards in place. Each of its methods runs
as exactly one call of the module itself, `self(...)`, so the wrap's hooks unshard what it reads:

- `encode_observation(observations)` runs once per batch and returns the conditioning;
- `state_values(conditioning)`, under `with_values`, values the pre-action state from the conditioning alone,
  before any velocity call;
- `velocity(noisy_actions, timesteps, conditioning)` runs once per step, passes both inputs to that call by
  keyword and leaves the conditioning unchanged.

A forward pre-hook, which runs after FSDP2's input cast, checks every call. It raises before the forward runs when
`noisy_actions` or `timesteps` arrives in a dtype other than fp32, and the evaluator raises when a method runs no
forward or several or the velocity passes its inputs positionally. FSDP2's `cast_forward_inputs` rounds τ=0.7 to
0.6992 in bf16, and Halo's FSDP2 wrap sets it unless a layer class declares `FP32_INTERLAYER_RESIDUAL_ATTR`, so a
flow policy needs that cast off before it trains under FSDP2.

A row sampled under another schedule fingerprint or time grid also raises, and so does one sampled with another
checkpoint, processor or normalization fingerprint than `fingerprints`, which names the files the trained policy
loaded. The densities are fp32, computed outside the policy's forward.

`tests/common/target_reaching.py` is a toy with a known optimum. A point starts at the origin and takes 4 steps, in
chunks of 2, toward a target in [-0.75, 0.75]²; the reward is minus the final squared distance, and a constant
action reaches 0. A small flow policy implements the interface, and its rollouts are recorded in schema 1.3 with
each path in a `TensorStore`. `tests/cpu/robotics/test_flow_rl.py` runs a reference GRPO loop, which is not the
trainer: rows, Halo's `group_relative_advantages` and the evaluator's clipped per-transition surrogate. At a
`sqrt_tau` schedule of scale 0.4 over 4 steps, 25 rounds of 8 groups of 8 rollouts raise the expected reward on
held-out targets from -0.64 to -0.26. Negated advantages lower it.

## Synchronous rounds

`scripts/robocasa/rl_rounds.py` (`halo run robocasa/rl-rounds`) alternates the two halves. Round `r` runs these steps:

1. `collect_rollouts.py` samples `--group-size` rollouts per episode from the newest checkpoint, at
   `--policy-version r`, from seed `--seed + r * --episodes`, so each round sees new start states.
2. `robocasa_gem4_rl.py` updates that checkpoint on the round's store under torchrun.
3. The update's last checkpoint becomes the next round's policy. The worker reloads it from disk; no weights are
   pushed.

Only the last `--keep-policies` rounds keep their weights. `<out>/rounds.jsonl` records each round's checkpoint and
the collection summary. A round starts from fresh optimizer state.

## One GRPO update

`scripts/robocasa/rl_update_check.py` groups a store's rollouts by episode through `group_rollouts`, with the same
refusals. It scores the episodes with the `--reward` terms and takes group-relative
advantages with Halo's own `group_relative_advantages` (group-scaled). Then it applies one AdamW step, on the
parameters matching `--trainable`, to the clipped surrogate over sampled tokens or action elements, with the
recorded log-likelihoods as the old policy. It rescores the same decisions afterwards and fails unless the
advantage-weighted change of their log-likelihoods is positive.

This is a check run in one process, not a training path: it shares the objective's pieces with the trainer but none
of its batching, sharding or weight sync.
