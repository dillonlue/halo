"""Episode rewards for RL, the same for token and continuous policies: a weighted sum of named terms read from the
trajectory. Feedback is not a term: a correction never changes what an episode earns."""

from collections.abc import Callable, Mapping

import numpy as np

from halo.robotics.schema import RobotTrajectory


def _task_success(trajectory: RobotTrajectory) -> float:
    return float(trajectory.success)


def _valid_outputs(trajectory: RobotTrajectory) -> float:
    """The share of decisions whose output decoded into actions: a format reward for token policies."""
    return float(np.mean([d.output.valid for d in trajectory.decisions])) if trajectory.decisions else 0.0


def _actions_in_bounds(trajectory: RobotTrajectory) -> float:
    """The share of sampled action elements inside the action space, before the rollout clipped them."""
    spec = trajectory.action_spec
    sampled = [row for d in trajectory.decisions for row in d.output.action_chunk[: d.executed_steps]]
    if not sampled:
        return 0.0
    values = np.asarray(sampled)
    return float(np.mean((values >= np.asarray(spec.low)) & (values <= np.asarray(spec.high))))


def _action_smoothness(trajectory: RobotTrajectory) -> float:
    """Minus the mean absolute change between consecutive executed actions: a common auxiliary term that penalizes
    jerky control, and one that varies with a Gaussian policy's samples where task success does not yet."""
    executed = np.asarray([t.executed_action for t in trajectory.transitions])
    return -float(np.abs(np.diff(executed, axis=0)).mean()) if len(executed) > 1 else 0.0


EPISODE_REWARD_TERMS: Mapping[str, Callable[[RobotTrajectory], float]] = {
    "task_success": _task_success,
    "valid_outputs": _valid_outputs,
    "actions_in_bounds": _actions_in_bounds,
    "action_smoothness": _action_smoothness,
}


def episode_reward(trajectory: RobotTrajectory, weights: Mapping[str, float]) -> float:
    """``sum(weight * term(trajectory))`` over ``weights``; raises on a term name it does not know."""
    unknown = sorted(set(weights) - set(EPISODE_REWARD_TERMS))
    if unknown:
        raise ValueError(f"unknown reward terms {unknown}; known: {sorted(EPISODE_REWARD_TERMS)}")
    return float(sum(weight * EPISODE_REWARD_TERMS[name](trajectory) for name, weight in weights.items()))
