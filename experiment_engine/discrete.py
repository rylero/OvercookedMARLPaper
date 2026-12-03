import jax
import jax.numpy as jnp


def sample(rng, logits):
    return jax.random.categorical(rng, logits)


def log_prob(logits, action):
    log_p = jax.nn.log_softmax(logits)
    return jnp.take_along_axis(log_p, action[..., None], axis=-1).squeeze(-1)


def entropy(logits):
    log_p = jax.nn.log_softmax(logits)
    return -jnp.sum(jnp.exp(log_p) * log_p, axis=-1)
