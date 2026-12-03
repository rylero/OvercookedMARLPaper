"""IPPO on the paper's simple demo-cook kitchen, with partner freeze K.

Layout `demo_cook_simple` uses the OvercookedV2 demo-cook defaults:
view radius 2, random start positions, negative rewards for a wrong delivery,
and a new recipe after every delivery. One agent can see the recipe indicator.
The other reads the recipe from which ingredient its partner puts in the pot.

Each seed trains two policies.

- Agent A trains on rollouts where Agent B is held fixed.
- Agent B is that partner. A cycle is K rollouts long.
  K = 1 is update, update, update. Both policies learn every rollout.
  K = 2 is fixed, update, fixed, update.
  K > 1 uses the first K-1 rollouts as fixed (only A learns) and the last
  rollout as the update (only B learns).

A's training data gets more stationary as K grows, because B's weights move
less often. Self-play is A and B from the same seed. Zero-shot coordination
is A from one seed with B from another.
"""

import argparse
import json
import os
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.7")

import jax
import jax.numpy as jnp
import jaxmarl
import optax
from flax import linen as nn
from flax.linen.initializers import constant, orthogonal
from jaxmarl.wrappers.baselines import OvercookedV2LogWrapper, load_params, save_params

from experiment_engine import (
    Policy,
    Runner,
    Trajectory,
    batch_at,
    batchify,
    bind_ppo,
    bind_rollout,
    gae,
    minibatches,
)


class ActorCritic(nn.Module):
    action_dim: int
    hidden_dim: int

    @nn.compact
    def __call__(self, hidden, obs, done):
        x = obs.astype(jnp.float32)
        for features in (128, 128, 8):
            x = nn.Conv(
                features=features,
                kernel_size=(1, 1),
                padding="SAME",
                kernel_init=orthogonal(jnp.sqrt(2)),
                bias_init=constant(0.0),
            )(x)
            x = nn.relu(x)
        for features in (16, 32, 32):
            x = nn.Conv(
                features=features,
                kernel_size=(3, 3),
                padding="SAME",
                kernel_init=orthogonal(jnp.sqrt(2)),
                bias_init=constant(0.0),
            )(x)
            x = nn.relu(x)
        x = x.reshape((x.shape[0], -1))
        x = nn.Dense(
            self.hidden_dim,
            kernel_init=orthogonal(jnp.sqrt(2)),
            bias_init=constant(0.0),
        )(x)
        x = nn.relu(x)
        x = nn.LayerNorm()(x)

        hidden = jnp.where(done[:, None], jnp.zeros_like(hidden), hidden)
        hidden, embedding = nn.GRUCell(features=self.hidden_dim)(hidden, x)
        embedding = nn.Dense(
            self.hidden_dim, kernel_init=orthogonal(2), bias_init=constant(0.0)
        )(embedding)
        embedding = nn.relu(embedding)
        logits = nn.Dense(
            self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0)
        )(embedding)
        value = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(
            embedding
        )
        return hidden, logits, jnp.squeeze(value, axis=-1)


def make_env():
    env = jaxmarl.make(
        "overcooked_v2",
        layout="demo_cook_simple",
        agent_view_size=2,
        negative_rewards=True,
        random_agent_positions=True,
        sample_recipe_on_delivery=True,
    )
    return OvercookedV2LogWrapper(env)


def slice_actors(traj, index):
    return Trajectory(
        obs=traj.obs[:, index],
        action=traj.action[:, index],
        reward=traj.reward[:, index],
        value=traj.value[:, index],
        log_prob=traj.log_prob[:, index],
        done=traj.done[:, index],
        global_done=traj.global_done[:, index],
    )


def phase_name(index, k):
    if k <= 1 or (index % k) == (k - 1):
        return "update"
    return "fixed"


def bind_pair_rollout(env, network, num_envs):
    agents = tuple(env.agents)

    def reward_fn(reward, info, anneal):
        sparse = batchify(reward, agents)
        shaped = batchify(info["shaped_reward"], agents)
        return sparse + shaped * anneal

    def record_fn(info, reward):
        finished = info["returned_episode"].astype(jnp.float32)
        returns = info["returned_episode_returns"]
        return {
            "return_sum": jnp.sum(returns),
            "return_count": jnp.array(returns.size, dtype=jnp.float32),
            "finished_return": jnp.sum(returns * finished),
            "finished_count": jnp.sum(finished),
        }

    def terminal_fn(dones):
        return jnp.tile(dones["__all__"], env.num_agents)

    def apply_pair(params, hidden, obs, done):
        h0, logits0, value0 = network.apply(params[0], hidden[:num_envs], obs[:num_envs], done[:num_envs])
        h1, logits1, value1 = network.apply(params[1], hidden[num_envs:], obs[num_envs:], done[num_envs:])
        return (
            jnp.concatenate([h0, h1], axis=0),
            jnp.concatenate([logits0, logits1], axis=0),
            jnp.concatenate([value0, value1], axis=0),
        )

    return bind_rollout(
        env, apply_pair, agents, num_envs, reward_fn, record_fn, terminal_fn
    )


def fresh_runner(env, rng, num_envs, hidden_dim):
    rng, reset_key = jax.random.split(rng)
    obs, env_state = jax.vmap(env.reset)(jax.random.split(reset_key, num_envs))
    actors = env.num_agents * num_envs
    return Runner(
        env_state=env_state,
        obs=obs,
        done=jnp.zeros((actors,), dtype=bool),
        hstate=jnp.zeros((actors, hidden_dim)),
        rng=rng,
    )


def make_tx(lr, grad_steps, max_grad_norm):
    return optax.chain(
        optax.clip_by_global_norm(max_grad_norm),
        optax.adam(optax.linear_schedule(lr, 0.0, max(grad_steps, 1)), eps=1e-5),
    )


def ppo_epochs(policy, update_fn, traj, advantages, targets, h0, rng, epochs, n_mb):
    stored = []
    for _ in range(epochs):
        rng, key = jax.random.split(rng)
        batches = minibatches(traj, advantages, targets, h0, key, n_mb)
        for index in range(n_mb):
            policy, metrics = update_fn(policy, batch_at(batches, index))
            stored.append(metrics)
    mean = {key: jnp.mean(jnp.stack([item[key] for item in stored])) for key in stored[0]}
    return policy, mean, rng


def score_from(records, num_agents):
    finished = jnp.maximum(jnp.sum(records["finished_count"]), 1.0)
    return {
        "score": jnp.sum(records["return_sum"]) / jnp.sum(records["return_count"]),
        "completed_score": jnp.sum(records["finished_return"]) / finished,
        "episodes": jnp.sum(records["finished_count"]) / num_agents,
    }


def train_run(args, k, seed):
    if args.envs % args.minibatches != 0:
        raise SystemExit("envs must divide evenly across minibatches for one agent")
    env = make_env()
    network = ActorCritic(env.num_actions, args.hidden)
    obs_shape = env.observation_space().shape
    steps_per = args.envs * args.steps
    n_rollouts = max(args.timesteps // steps_per, 1)
    if k <= 1:
        updates_a = updates_b = n_rollouts
    else:
        updates_b = sum(phase_name(i, k) == "update" for i in range(n_rollouts))
        updates_a = n_rollouts - updates_b
    opt_steps = args.epochs * args.minibatches
    tx_a = make_tx(args.lr, updates_a * opt_steps, args.max_grad_norm)
    tx_b = make_tx(args.lr, updates_b * opt_steps, args.max_grad_norm)

    def apply_one(params, hidden, obs, done):
        return network.apply(params, hidden, obs, done)

    rollout = bind_pair_rollout(env, network, args.envs)
    update_a = bind_ppo(apply_one, tx_a, args.clip, args.vf_coef, args.ent_coef)
    update_b = bind_ppo(apply_one, tx_b, args.clip, args.vf_coef, args.ent_coef)
    advantages_of = jax.jit(lambda traj, bootstrap: gae(traj, bootstrap, args.gamma, args.gae_lambda))

    rng = jax.random.PRNGKey(seed)
    rng, key_a, key_b = jax.random.split(rng, 3)
    dummy_h = jnp.zeros((1, args.hidden))
    dummy_obs = jnp.zeros((1, *obs_shape))
    dummy_done = jnp.zeros((1,), dtype=bool)
    params_a = network.init(key_a, dummy_h, dummy_obs, dummy_done)
    params_b = network.init(key_b, dummy_h, dummy_obs, dummy_done)
    policy_a = Policy(params_a, tx_a.init(params_a))
    policy_b = Policy(params_b, tx_b.init(params_b))
    runner = fresh_runner(env, rng, args.envs, args.hidden)

    run_dir = os.path.join(args.out, f"k{k}", f"seed{seed}")
    os.makedirs(run_dir, exist_ok=True)
    log_path = os.path.join(run_dir, "log.jsonl")
    horizon = args.shaping_horizon or max(args.timesteps // 2, 1)
    meta = {
        "layout": "demo_cook_simple",
        "k": k,
        "seed": seed,
        "timesteps": n_rollouts * steps_per,
        "shaping_horizon": horizon,
        "envs": args.envs,
        "steps": args.steps,
        "epochs": args.epochs,
        "minibatches": args.minibatches,
        "lr": args.lr,
        "view": 2,
        "negative_rewards": True,
        "random_agent_positions": True,
        "sample_recipe_on_delivery": True,
        "indicate_successful_delivery": False,
    }
    with open(os.path.join(run_dir, "meta.json"), "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)
    print(
        f"protocol k={k} seed={seed}  rollouts {n_rollouts}  "
        f"A updates {updates_a}  B updates {updates_b}  "
        f"obs {obs_shape}",
        flush=True,
    )

    compute_started = time.perf_counter()
    trained = 0
    with open(log_path, "w", encoding="utf-8") as log:
        for index in range(n_rollouts):
            phase = phase_name(index, k)
            train_a = k <= 1 or phase == "fixed"
            train_b = k <= 1 or phase == "update"
            anneal = jnp.clip(1.0 - trained / horizon, 0.0, 1.0)
            collected, runner = rollout(
                runner, (policy_a.params, policy_b.params), anneal, args.steps
            )
            advantages, targets = advantages_of(collected.trajectory, collected.bootstrap)
            rng = runner.rng
            metrics_a = None
            metrics_b = None
            if train_a:
                policy_a, metrics_a, rng = ppo_epochs(
                    policy_a,
                    update_a,
                    slice_actors(collected.trajectory, slice(0, args.envs)),
                    advantages[:, : args.envs],
                    targets[:, : args.envs],
                    collected.initial_hidden[: args.envs],
                    rng,
                    args.epochs,
                    args.minibatches,
                )
            if train_b:
                policy_b, metrics_b, rng = ppo_epochs(
                    policy_b,
                    update_b,
                    slice_actors(collected.trajectory, slice(args.envs, None)),
                    advantages[:, args.envs :],
                    targets[:, args.envs :],
                    collected.initial_hidden[args.envs :],
                    rng,
                    args.epochs,
                    args.minibatches,
                )
            runner = runner._replace(rng=rng)
            trained += steps_per
            row_scores = score_from(collected.records, env.num_agents)
            entropy_parts = []
            loss_parts = []
            if metrics_a is not None:
                entropy_parts.append(metrics_a["entropy"])
                loss_parts.append(metrics_a["actor_loss"])
            if metrics_b is not None:
                entropy_parts.append(metrics_b["entropy"])
                loss_parts.append(metrics_b["actor_loss"])
            elapsed = time.perf_counter() - compute_started
            row = {
                "k": k,
                "seed": seed,
                "update": index,
                "phase": phase,
                "trained": "both" if train_a and train_b else ("a" if train_a else "b"),
                "timesteps": trained,
                "score": float(row_scores["score"]),
                "completed_score": float(row_scores["completed_score"]),
                "episodes": float(row_scores["episodes"]),
                "entropy": float(jnp.mean(jnp.stack(entropy_parts))),
                "actor_loss": float(jnp.mean(jnp.stack(loss_parts))),
                "anneal": float(anneal),
                "steps_per_s": trained / max(elapsed, 1e-6),
            }
            log.write(json.dumps(row) + "\n")
            log.flush()
            if index % args.log_every == 0 or index + 1 == n_rollouts:
                print(
                    f"k={k} seed={seed} {index + 1}/{n_rollouts} {phase:6} "
                    f"score {row['completed_score']:.1f}  entropy {row['entropy']:.3f}  "
                    f"{row['steps_per_s']:.0f} steps/s",
                    flush=True,
                )
            if (index + 1) % args.checkpoint_every == 0 or index + 1 == n_rollouts:
                save_params(policy_a.params, os.path.join(run_dir, "agent_a.safetensors"))
                save_params(policy_b.params, os.path.join(run_dir, "agent_b.safetensors"))
    print(f"saved {run_dir}", flush=True)


def evaluate(args):
    env = make_env()
    network = ActorCritic(env.num_actions, args.hidden)
    num_envs = args.eval_envs
    rollout = bind_pair_rollout(env, network, num_envs)
    horizon_steps = env.max_steps
    repeats = max(args.eval_episodes // num_envs, 1)

    def pair_score(params_a, params_b, rng):
        totals = []
        counts = []
        for _ in range(repeats):
            runner = fresh_runner(env, rng, num_envs, args.hidden)
            collected, runner = rollout(
                runner, (params_a, params_b), jnp.array(0.0), horizon_steps
            )
            rng = runner.rng
            totals.append(jnp.sum(collected.records["finished_return"]))
            counts.append(jnp.sum(collected.records["finished_count"]))
        finished = jnp.maximum(jnp.sum(jnp.stack(counts)), 1.0)
        return float(jnp.sum(jnp.stack(totals)) / finished), rng

    root = args.out
    ks = sorted(
        int(name[1:])
        for name in os.listdir(root)
        if name.startswith("k") and os.path.isdir(os.path.join(root, name))
    )
    summary = []
    for k in ks:
        k_dir = os.path.join(root, f"k{k}")
        seeds = sorted(
            int(name[4:])
            for name in os.listdir(k_dir)
            if name.startswith("seed") and os.path.isdir(os.path.join(k_dir, name))
        )
        pairs = {}
        for seed in seeds:
            run_dir = os.path.join(k_dir, f"seed{seed}")
            path_a = os.path.join(run_dir, "agent_a.safetensors")
            path_b = os.path.join(run_dir, "agent_b.safetensors")
            if not (os.path.exists(path_a) and os.path.exists(path_b)):
                continue
            pairs[seed] = (load_params(path_a), load_params(path_b))
        if len(pairs) < 1:
            continue
        rng = jax.random.PRNGKey(10_000 + k)
        sp = []
        zsc = []
        for seed, (params_a, params_b) in pairs.items():
            score, rng = pair_score(params_a, params_b, rng)
            sp.append({"seeds": [seed, seed], "score": score})
        for left in pairs:
            for right in pairs:
                if left == right:
                    continue
                score, rng = pair_score(pairs[left][0], pairs[right][1], rng)
                zsc.append({"seeds": [left, right], "score": score})
        sp_mean = sum(item["score"] for item in sp) / len(sp)
        zsc_mean = (
            sum(item["score"] for item in zsc) / len(zsc) if zsc else None
        )
        row = {"k": k, "self_play": sp, "zsc": zsc, "self_play_mean": sp_mean, "zsc_mean": zsc_mean}
        summary.append(row)
        zsc_text = "n/a" if zsc_mean is None else f"{zsc_mean:.1f}"
        print(f"k={k}  self-play {sp_mean:.1f}  zsc {zsc_text}", flush=True)
    with open(os.path.join(root, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(f"wrote {os.path.join(root, 'summary.json')}", flush=True)


def parse_ints(text):
    return [int(piece) for piece in text.split(",") if piece]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timesteps", type=int, default=8_000_000)
    parser.add_argument("--envs", type=int, default=128)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--minibatches", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=0.25)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--shaping-horizon", type=int, default=0)
    parser.add_argument("--out", default=os.path.join("runs", "demo_cook"))
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--checkpoint-every", type=int, default=20)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--ks", default="1,2,4")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--eval-envs", type=int, default=64)
    parser.add_argument("--eval-episodes", type=int, default=128)
    args = parser.parse_args()
    if args.eval:
        evaluate(args)
        return
    if args.sweep:
        for k in parse_ints(args.ks):
            for seed in parse_ints(args.seeds):
                train_run(args, k, seed)
        evaluate(args)
        return
    train_run(args, args.k, args.seed)


if __name__ == "__main__":
    main()
