"""Steps for a training loop you write yourself.

    traj, runner = rollout(runner, params, anneal, n_steps=128)
    advantages, targets = gae(traj.trajectory, traj.bootstrap, 0.99, 0.95)
    for _ in range(4):
        batches = minibatches(traj.trajectory, advantages, targets, traj.initial_hidden, rng, n=8)
        for i in range(8):
            policy, metrics = ppo_update(policy, batch_at(batches, i))
"""

from experiment_engine.advantage import gae
from experiment_engine.batch import batch_at, batchify, minibatches, unbatchify
from experiment_engine.ppo import Policy, bind_ppo
from experiment_engine.rollout import Rollout, Runner, Trajectory, bind_rollout

__all__ = [
    "Policy",
    "Rollout",
    "Runner",
    "Trajectory",
    "batch_at",
    "batchify",
    "bind_ppo",
    "bind_rollout",
    "gae",
    "minibatches",
    "unbatchify",
]
