"""Roll out the official JaxMARL IPPO-RNN policy and write a GIF."""

import os
import sys

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.5")

import argparse

import jax
import jax.numpy as jnp
import jaxmarl
import numpy as np
from jaxmarl.viz.overcooked_v2_visualizer import OvercookedV2Visualizer
from jaxmarl.wrappers.baselines import OvercookedV2LogWrapper, load_params
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "baselines", "IPPO"))
from ippo_rnn_overcooked_v2 import ActorCriticRNN, ScannedRNN


def unbatch_actions(flat, agents):
    split = np.asarray(flat).reshape((len(agents), -1))
    return {agent: int(split[i, 0]) for i, agent in enumerate(agents)}


def rollout(params, steps: int, seed: int, layout: str, view: int, env_kwargs: dict):
    env = OvercookedV2LogWrapper(
        jaxmarl.make(
            "overcooked_v2",
            layout=layout,
            agent_view_size=view,
            **env_kwargs,
        )
    )
    config = {
        "ACTIVATION": "relu",
        "FC_DIM_SIZE": 128,
        "GRU_HIDDEN_DIM": 128,
    }
    network = ActorCriticRNN(env.num_actions, config=config)
    rng = jax.random.PRNGKey(seed)
    rng, reset_key = jax.random.split(rng)
    obs, state = env.reset(reset_key)
    hidden = ScannedRNN.initialize_carry(env.num_agents, 128)
    done = jnp.zeros((env.num_agents,), dtype=bool)
    states = []
    sparse = 0.0

    for _ in range(steps):
        states.append(state.env_state)
        rng, action_key, step_key = jax.random.split(rng, 3)
        obs_batch = jnp.stack([obs[agent] for agent in env.agents])
        ac_in = (obs_batch[None], done[None])
        hidden, pi, _value = network.apply(params, hidden, ac_in)
        action = pi.sample(seed=action_key)
        obs, state, reward, dones, _info = env.step(
            step_key, state, unbatch_actions(action, env.agents)
        )
        done = jnp.stack([dones[agent] for agent in env.agents])
        sparse += float(reward["agent_0"])

    stacked = jax.tree.map(lambda *leaves: jnp.stack(leaves), *states)
    return stacked, sparse


def render_frames(visualizer, states, view, chunk=20):
    count = jax.tree.leaves(states)[0].shape[0]
    pieces = []
    for start in range(0, count, chunk):
        window = jax.tree.map(lambda leaf: leaf[start : start + chunk], states)
        rendered = visualizer.render_sequence(window, agent_view_size=view)
        pieces.append(np.asarray(jax.device_get(rendered)))
    return np.concatenate(pieces, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--params",
        default="runs/ippo/demo_cook_simple_jaxmarl_seed0/params.safetensors",
    )
    parser.add_argument(
        "--out",
        default="runs/ippo/demo_cook_simple_jaxmarl_seed0/episode.gif",
    )
    parser.add_argument("--layout", default="demo_cook_simple")
    parser.add_argument("--view", type=int, default=2)
    parser.add_argument("--negative-rewards", action="store_true")
    parser.add_argument("--random-positions", action="store_true")
    parser.add_argument("--sample-recipe-on-delivery", action="store_true")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--tries", type=int, default=8)
    parser.add_argument("--fps", type=int, default=12)
    args = parser.parse_args()

    params = load_params(args.params)
    best_images = None
    best_sparse = -1e9
    visualizer = OvercookedV2Visualizer(tile_size=48)
    env_kwargs = {
        "negative_rewards": args.negative_rewards,
        "random_agent_positions": args.random_positions,
        "sample_recipe_on_delivery": args.sample_recipe_on_delivery,
    }
    for offset in range(args.tries):
        states, sparse = rollout(
            params,
            args.steps,
            args.seed + offset,
            args.layout,
            args.view,
            env_kwargs,
        )
        frames = render_frames(visualizer, states, args.view)
        images = [
            Image.fromarray(frame).resize(
                (frame.shape[1] * 2, frame.shape[0] * 2),
                Image.Resampling.NEAREST,
            )
            for frame in frames
        ]
        print(f"seed {args.seed + offset} sparse return {sparse:.0f}", flush=True)
        if sparse > best_sparse:
            best_sparse = sparse
            best_images = images
    images = best_images
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    images[0].save(
        args.out,
        save_all=True,
        append_images=images[1:],
        duration=int(1000 / args.fps),
        loop=0,
    )
    print(f"sparse return {best_sparse:.0f}")
    print(f"wrote {args.out} frames {len(images)}")


if __name__ == "__main__":
    main()
