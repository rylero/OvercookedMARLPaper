import jax
import jax.numpy as jnp


def batchify(batch, agents):
    stacked = jnp.stack([batch[agent] for agent in agents])
    return stacked.reshape((-1,) + stacked.shape[2:])


def unbatchify(flat, agents, num_envs):
    split = flat.reshape((len(agents), num_envs))
    return {agent: split[i] for i, agent in enumerate(agents)}


def _split_actors(tree, permutation, axis, n_minibatches):
    tree = jnp.take(tree, permutation, axis=axis)
    tree = jnp.moveaxis(tree, axis, 0)
    actors = tree.shape[0]
    tree = tree.reshape((n_minibatches, actors // n_minibatches) + tree.shape[1:])
    if axis != 0:
        tree = jnp.moveaxis(tree, 2, 1)
    return tree


def minibatches(trajectory, advantages, targets, initial_hidden, rng, n):
    """Shuffle actors and stack `n` sequence-preserving minibatches on axis 0."""
    actors = initial_hidden.shape[0]
    permutation = jax.random.permutation(rng, actors)

    def split(tree, axis):
        return _split_actors(tree, permutation, axis, n)

    return {
        "h0": split(initial_hidden, 0),
        "obs": split(trajectory.obs, 1),
        "done": split(trajectory.done, 1),
        "action": split(trajectory.action, 1),
        "log_prob": split(trajectory.log_prob, 1),
        "value": split(trajectory.value, 1),
        "advantage": split(advantages, 1),
        "target": split(targets, 1),
    }


def batch_at(batches, index):
    return jax.tree.map(lambda value: value[index], batches)
