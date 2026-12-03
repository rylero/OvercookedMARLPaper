import jax
import jax.numpy as jnp

from experiment_engine.rollout import Trajectory


def gae(trajectory: Trajectory, bootstrap, gamma, gae_lambda):
    """Returns advantages and value targets. `bootstrap` is the value after the last step."""

    def step(carry, transition):
        advantage, next_value = carry
        done = transition.global_done.astype(jnp.float32)
        delta = transition.reward + gamma * next_value * (1.0 - done) - transition.value
        advantage = delta + gamma * gae_lambda * (1.0 - done) * advantage
        return (advantage, transition.value), advantage

    _, advantages = jax.lax.scan(
        step,
        (jnp.zeros_like(bootstrap), bootstrap),
        trajectory,
        reverse=True,
    )
    return advantages, advantages + trajectory.value
