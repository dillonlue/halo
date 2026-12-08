# RL on RoboCasa rollouts

RoboCasa rollouts carry what a policy-gradient step needs:

- groups of rollouts that share an initial state (`collect_rollouts.py --group-size`);
- each decision's exact input digest;
- the sampled output, with the log-likelihood the inference worker gave it.

`halo/robotics/rl/` turns those into rewards and trainer-side likelihoods. Two scripts check the pieces before a
run: whether the trainer scores a rollout as the worker did, and whether one GRPO update moves the policy toward its
advantages. Training through Halo's environmental GRPO trainer is not wired yet: it changes `halo/trainers/**`,
which needs approval first.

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

`sampled_decisions` picks every decision that recorded a likelihood. A chat completion that decoded into no action
counts: it ended its episode as `invalid_action`, and the `valid_outputs` penalty has to reach its tokens.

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

## One GRPO update

`scripts/robocasa/rl_update_check.py` groups a store's rollouts by episode and refuses a group whose members did not
share their recorded initial state. It scores the episodes with the `--reward` terms and takes group-relative
advantages with Halo's own `group_relative_advantages` (group-scaled). Then it applies one AdamW step, on the
parameters matching `--trainable`, to the clipped surrogate over sampled tokens or action elements, with the
recorded log-likelihoods as the old policy. It rescores the same decisions afterwards and fails unless the
advantage-weighted change of their log-likelihoods is positive.

This is a check run in one process, not a training path: it shares the objective's pieces with the trainer but none
of its batching, sharding or weight sync.
