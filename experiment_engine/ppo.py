from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import optax

from experiment_engine.discrete import entropy, log_prob


class Policy(NamedTuple):
    params: Any
    opt_state: Any


def bind_ppo(apply_fn, tx, clip, vf_coef, ent_coef):
    """JIT one clipped PPO update on a single minibatch dict from `minibatches`."""

    def ppo_update(policy: Policy, batch):
        def loss_fn(params):
            def rnn_step(hidden, inputs):
                obs, done = inputs
                hidden, logits, value = apply_fn(params, hidden, obs, done)
                return hidden, (logits, value)

            _, (logits, value) = jax.lax.scan(
                rnn_step, batch["h0"], (batch["obs"], batch["done"])
            )
            new_log_prob = log_prob(logits, batch["action"])
            ratio = jnp.exp(new_log_prob - batch["log_prob"])
            advantage = (batch["advantage"] - batch["advantage"].mean()) / (
                batch["advantage"].std() + 1e-8
            )
            clipped_ratio = jnp.clip(ratio, 1.0 - clip, 1.0 + clip)
            actor_loss = -jnp.minimum(ratio * advantage, clipped_ratio * advantage).mean()
            value_clipped = batch["value"] + jnp.clip(
                value - batch["value"], -clip, clip
            )
            value_loss = 0.5 * jnp.maximum(
                jnp.square(value - batch["target"]),
                jnp.square(value_clipped - batch["target"]),
            ).mean()
            action_entropy = entropy(logits).mean()
            loss = actor_loss + vf_coef * value_loss - ent_coef * action_entropy
            return loss, (actor_loss, value_loss, action_entropy)

        (loss, (actor_loss, value_loss, action_entropy)), grads = jax.value_and_grad(
            loss_fn, has_aux=True
        )(policy.params)
        updates, opt_state = tx.update(grads, policy.opt_state, policy.params)
        params = optax.apply_updates(policy.params, updates)
        metrics = {
            "loss": loss,
            "actor_loss": actor_loss,
            "value_loss": value_loss,
            "entropy": action_entropy,
        }
        return Policy(params, opt_state), metrics

    return jax.jit(ppo_update)
