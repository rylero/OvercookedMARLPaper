from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from experiment_engine.batch import batchify, unbatchify
from experiment_engine.discrete import log_prob, sample


class Trajectory(NamedTuple):
    obs: jax.Array
    action: jax.Array
    reward: jax.Array
    value: jax.Array
    log_prob: jax.Array
    done: jax.Array
    global_done: jax.Array


class Runner(NamedTuple):
    env_state: Any
    obs: Any
    done: jax.Array
    hstate: jax.Array
    rng: jax.Array


class Rollout(NamedTuple):
    trajectory: Trajectory
    initial_hidden: jax.Array
    bootstrap: jax.Array
    records: Any


def bind_rollout(env, apply_fn, agents, num_envs, reward_fn, record_fn, terminal_fn):
    """JIT a rollout that calls `apply_fn(params, hidden, obs, done) -> hidden, logits, value`.

    `reward_fn(reward, info, extras)` returns one reward per actor.
    `record_fn(info, reward)` returns a dict of per-step arrays to stack.
    `terminal_fn(dones)` returns the per-actor episode-end mask.
    """

    def rollout(runner, params, extras, n_steps):
        def env_step(carry, _):
            env_state, obs, done, hstate, rng = carry
            rng, action_key, step_key = jax.random.split(rng, 3)
            obs_batch = batchify(obs, agents)
            hstate, logits, value = apply_fn(params, hstate, obs_batch, done)
            action = sample(action_key, logits)
            env_action = unbatchify(action, agents, num_envs)
            step_keys = jax.random.split(step_key, num_envs)
            next_obs, env_state, reward, dones, info = jax.vmap(
                env.step, in_axes=(0, 0, 0)
            )(step_keys, env_state, env_action)
            train_reward = reward_fn(reward, info, extras)
            transition = Trajectory(
                obs=obs_batch,
                action=action,
                reward=train_reward,
                value=value,
                log_prob=log_prob(logits, action),
                done=done,
                global_done=terminal_fn(dones),
            )
            carry = (
                env_state,
                next_obs,
                batchify(dones, agents),
                hstate,
                rng,
            )
            return carry, (transition, record_fn(info, reward))

        initial_hidden = runner.hstate
        scanned, (trajectory, records) = jax.lax.scan(
            env_step,
            (runner.env_state, runner.obs, runner.done, runner.hstate, runner.rng),
            None,
            length=n_steps,
        )
        env_state, obs, done, hstate, rng = scanned
        last_obs = batchify(obs, agents)
        _, _, bootstrap = apply_fn(params, hstate, last_obs, done)
        collected = Rollout(trajectory, initial_hidden, bootstrap, records)
        return collected, Runner(env_state, obs, done, hstate, rng)

    return jax.jit(rollout, static_argnames=("n_steps",))
