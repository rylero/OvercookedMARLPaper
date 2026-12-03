"""Option A first matrix: M=2 pool {seed0, seed5}, then A vs B_live snapshots.

Phase 1 records B_live against the frozen pool (one full episode per PPO update).
Phase 2 trains subject A against those snapshots, either blocked every K episodes
or i.i.d. over the same snapshot grid S_K.

    python matrix.py --phase blive --pool 0,5 --out runs/matrix/m2
    python matrix.py --phase subject --schedule block --k 1 --blive runs/matrix/m2
    python matrix.py --phase subject --schedule iid --k 1 --blive runs/matrix/m2
    python matrix.py --phase subject --schedule block --k 32 --blive runs/matrix/m2
    python matrix.py --phase subject --schedule iid --k 32 --blive runs/matrix/m2

    python matrix.py --phase blive --wide   # timed 512/64 A/B; default is 256/32
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.6")

import jax
import jax.numpy as jnp
import jaxmarl
import optax
from flax.training.train_state import TrainState
from jaxmarl.wrappers.baselines import OvercookedV2LogWrapper, load_params, save_params
from tensorboardX import SummaryWriter

from train import PaperActorCritic, _entropy, _log_prob


class Transition(NamedTuple):
    done: jax.Array
    action: jax.Array
    value: jax.Array
    reward: jax.Array
    log_prob: jax.Array
    obs: jax.Array
    global_done: jax.Array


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


def pool_paths(seeds):
    return [
        os.path.join(
            "runs", "ippo", f"demo_cook_simple_fixed_seed{seed}", "params.safetensors"
        )
        for seed in seeds
    ]


def stack_params(param_list):
    return jax.tree.map(lambda *leaves: jnp.stack(leaves), *param_list)


def take_params(stacked, ids):
    return jax.tree.map(lambda leaf: leaf[ids], stacked)


def snapshot_dir(root):
    return os.path.join(root, "snapshots")


def snapshot_path(root, index):
    return os.path.join(snapshot_dir(root), f"{index:04d}.safetensors")


def list_snapshots(root):
    names = sorted(
        name
        for name in os.listdir(snapshot_dir(root))
        if name.endswith(".safetensors")
    )
    return [os.path.join(snapshot_dir(root), name) for name in names]


def snapshot_grid(n_snaps, k):
    return jnp.arange(0, n_snaps, max(k, 1))


def make_tx(lr, warmup, grad_steps, max_grad_norm):
    warmup_steps = int(grad_steps * warmup)
    decay_steps = max(grad_steps - warmup_steps, 1)
    decay = optax.cosine_decay_schedule(lr, decay_steps)
    if warmup_steps > 0:
        schedule = optax.join_schedules(
            [optax.linear_schedule(0.0, lr, warmup_steps), decay],
            [warmup_steps],
        )
    else:
        schedule = decay
    return optax.chain(
        optax.clip_by_global_norm(max_grad_norm),
        optax.adam(schedule, eps=1e-5),
    )


def make_update(env, network, config):
    num_envs = config["num_envs"]
    num_steps = config["num_steps"]
    num_minibatches = config["num_minibatches"]
    gamma = config["gamma"]
    gae_lambda = config["gae_lambda"]
    clip_eps = config["clip_eps"]
    vf_coef = config["vf_coef"]
    ent_coef = config["ent_coef"]
    update_epochs = config["update_epochs"]
    shaping_horizon = config["shaping_horizon"]
    timestep_offset = config["timestep_offset"]

    def apply_shared(params, hidden, obs, done):
        hidden, logits, value = network.apply(params, hidden, obs[None], done[None])
        return hidden, logits[0], value[0]

    frozen_shared = config["frozen_shared"]

    def apply_per_env(params_per_env, hidden, obs, done):
        def one(params, h, o, d):
            nh, logits, value = network.apply(
                params, h[None], o[None, None], jnp.reshape(d, (1, 1))
            )
            return nh[0], logits[0, 0], value[0]

        return jax.vmap(one)(params_per_env, hidden, obs, done)

    apply_frozen = apply_shared if frozen_shared else apply_per_env

    def gather_slots(obs, dones, slot):
        mask = slot[:, None, None, None]
        obs_train = jnp.where(mask, obs["agent_1"], obs["agent_0"])
        obs_frozen = jnp.where(mask, obs["agent_0"], obs["agent_1"])
        done_train = jnp.where(slot, dones["agent_1"], dones["agent_0"])
        done_frozen = jnp.where(slot, dones["agent_0"], dones["agent_1"])
        return obs_train, obs_frozen, done_train, done_frozen

    def scatter_actions(a_train, a_frozen, slot):
        a0 = jnp.where(slot, a_frozen, a_train)
        a1 = jnp.where(slot, a_train, a_frozen)
        return {"agent_0": a0, "agent_1": a1}

    n_groups = int(config.get("n_groups", 1))
    group_adv_norm = bool(config.get("group_adv_norm", False))

    def normalize_advantages(adv, group_ids):
        if not group_adv_norm or n_groups <= 1:
            return (adv - adv.mean()) / (adv.std() + 1e-8)
        groups = jax.nn.one_hot(group_ids.astype(jnp.int32), n_groups)
        counts = jnp.maximum(groups.sum(axis=0) * adv.shape[0], 1.0)
        means = (adv[..., None] * groups[None, :, :]).sum(axis=(0, 1)) / counts
        centered = adv[..., None] - means
        var = (centered * centered * groups[None, :, :]).sum(axis=(0, 1)) / counts
        std = jnp.sqrt(var + 1e-8)
        return (centered / std * groups[None, :, :]).sum(axis=-1)

    def ppo(train_state, traj, advantages, targets, h0, rng, group_ids):
        adv = normalize_advantages(advantages, group_ids)

        def epoch(carry, _):
            train_state, rng = carry
            rng, perm_key = jax.random.split(rng)
            permutation = jax.random.permutation(perm_key, num_envs)

            def split(tree, axis):
                tree = jnp.take(tree, permutation, axis=axis)
                tree = jnp.moveaxis(tree, axis, 0)
                actors = tree.shape[0]
                tree = tree.reshape(
                    (num_minibatches, actors // num_minibatches) + tree.shape[1:]
                )
                if axis != 0:
                    tree = tree.swapaxes(1, 2)
                return tree

            batches = (
                split(h0, 0),
                split(traj.obs, 1),
                split(traj.done, 1),
                split(traj.action, 1),
                split(traj.log_prob, 1),
                split(traj.value, 1),
                split(adv, 1),
                split(targets, 1),
            )

            def one_batch(train_state, batch):
                (
                    mb_h0,
                    mb_obs,
                    mb_done,
                    mb_action,
                    mb_log_prob,
                    mb_value,
                    mb_adv,
                    mb_target,
                ) = batch

                def loss_fn(params):
                    _, logits, value = network.apply(params, mb_h0, mb_obs, mb_done)
                    log_prob = _log_prob(logits, mb_action)
                    ratio = jnp.exp(log_prob - mb_log_prob)
                    clipped = jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
                    actor_loss = -jnp.minimum(ratio * mb_adv, clipped * mb_adv).mean()
                    value_clipped = mb_value + jnp.clip(
                        value - mb_value, -clip_eps, clip_eps
                    )
                    value_loss = 0.5 * jnp.maximum(
                        jnp.square(value - mb_target),
                        jnp.square(value_clipped - mb_target),
                    ).mean()
                    entropy = _entropy(logits).mean()
                    loss = actor_loss + vf_coef * value_loss - ent_coef * entropy
                    return loss, (actor_loss, value_loss, entropy)

                (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(
                    train_state.params
                )
                train_state = train_state.apply_gradients(grads=grads)
                return train_state, (loss, aux)

            train_state, batch_metrics = jax.lax.scan(one_batch, train_state, batches)
            return (train_state, rng), batch_metrics

        (train_state, rng), epoch_metrics = jax.lax.scan(
            epoch, (train_state, rng), None, length=update_epochs
        )
        loss, (actor_loss, value_loss, entropy) = epoch_metrics
        return train_state, rng, {
            "actor_loss": jnp.mean(actor_loss),
            "value_loss": jnp.mean(value_loss),
            "entropy": jnp.mean(entropy),
            "loss": jnp.mean(loss),
        }

    def update(train_state, frozen_params, group_ids, update_idx, rng):
        rng, reset_key, slot_key = jax.random.split(rng, 3)
        obs, env_state = jax.vmap(env.reset)(jax.random.split(reset_key, num_envs))
        slot = jax.random.bernoulli(slot_key, 0.5, (num_envs,))
        dones = {
            "agent_0": jnp.zeros((num_envs,), dtype=bool),
            "agent_1": jnp.zeros((num_envs,), dtype=bool),
            "__all__": jnp.zeros((num_envs,), dtype=bool),
        }
        h_train = jnp.zeros((num_envs, config["hidden_dim"]))
        h_frozen = jnp.zeros((num_envs, config["hidden_dim"]))
        h0 = h_train

        def env_step(carry, _):
            env_state, obs, dones, h_train, h_frozen, rng = carry
            rng, a_key, f_key, step_key = jax.random.split(rng, 4)
            obs_train, obs_frozen, d_train, d_frozen = gather_slots(obs, dones, slot)
            h_train, logits_t, value = apply_shared(
                train_state.params, h_train, obs_train, d_train
            )
            h_frozen, logits_f, _value_f = apply_frozen(
                frozen_params, h_frozen, obs_frozen, d_frozen
            )
            a_train = jax.random.categorical(a_key, logits_t)
            a_frozen = jax.random.categorical(f_key, logits_f)
            env_action = scatter_actions(a_train, a_frozen, slot)
            next_obs, env_state, reward, next_dones, info = jax.vmap(
                env.step, in_axes=(0, 0, 0)
            )(jax.random.split(step_key, num_envs), env_state, env_action)
            timestep = timestep_offset + update_idx * num_steps * num_envs
            if shaping_horizon <= 0:
                anneal = jnp.float32(0.0)
            else:
                anneal = jnp.clip(1.0 - timestep / shaping_horizon, 0.0, 1.0)
            sparse = jnp.where(slot, reward["agent_1"], reward["agent_0"])
            shaped = jnp.where(
                slot, info["shaped_reward"]["agent_1"], info["shaped_reward"]["agent_0"]
            )
            transition = Transition(
                done=d_train,
                action=a_train,
                value=value,
                reward=sparse + shaped * anneal,
                log_prob=_log_prob(logits_t, a_train),
                obs=obs_train,
                global_done=next_dones["__all__"],
            )
            finished = info["returned_episode"].astype(jnp.float32)
            returns = info["returned_episode_returns"]
            team = returns.reshape((num_envs, -1))[:, 0]
            slot_f = slot.astype(jnp.float32)
            fin = finished.reshape((num_envs, -1))[:, 0]
            groups = jax.nn.one_hot(group_ids.astype(jnp.int32), n_groups)
            stats = {
                "return_sum": jnp.sum(returns),
                "return_count": jnp.array(returns.size, dtype=jnp.float32),
                "finished_return": jnp.sum(returns * finished),
                "finished_count": jnp.sum(finished),
                "shaped_sum": jnp.sum(shaped),
                "anneal": anneal,
                "slot0_return": jnp.sum(team * (1.0 - slot_f)),
                "slot1_return": jnp.sum(team * slot_f),
                "slot0_count": jnp.sum(1.0 - slot_f),
                "slot1_count": jnp.sum(slot_f),
                "group_return": (team * fin)[:, None] * groups,
                "group_count": fin[:, None] * groups,
            }
            return (env_state, next_obs, next_dones, h_train, h_frozen, rng), (
                transition,
                stats,
            )

        scanned, (traj, stats) = jax.lax.scan(
            env_step,
            (env_state, obs, dones, h_train, h_frozen, rng),
            None,
            length=num_steps,
        )
        _env_state, last_obs, last_dones, last_h_train, _h_frozen, rng = scanned
        last_obs_train, _, last_done_train, _ = gather_slots(last_obs, last_dones, slot)
        _, _, last_value = apply_shared(
            train_state.params, last_h_train, last_obs_train, last_done_train
        )

        def gae_step(carry, transition):
            gae, next_value = carry
            done_f = transition.global_done.astype(jnp.float32)
            delta = (
                transition.reward
                + gamma * next_value * (1.0 - done_f)
                - transition.value
            )
            gae = delta + gamma * gae_lambda * (1.0 - done_f) * gae
            return (gae, transition.value), gae

        _, advantages = jax.lax.scan(
            gae_step,
            (jnp.zeros_like(last_value), last_value),
            traj,
            reverse=True,
        )
        targets = advantages + traj.value
        train_state, rng, losses = ppo(
            train_state, traj, advantages, targets, h0, rng, group_ids
        )
        finished = jnp.maximum(jnp.sum(stats["finished_count"]), 1.0)
        slot0 = jnp.maximum(jnp.sum(stats["slot0_count"]), 1.0)
        slot1 = jnp.maximum(jnp.sum(stats["slot1_count"]), 1.0)
        metrics = {
            "score": jnp.sum(stats["return_sum"]) / jnp.sum(stats["return_count"]),
            "completed_score": jnp.sum(stats["finished_return"]) / finished,
            "score_agent0": jnp.sum(stats["slot0_return"]) / slot0,
            "score_agent1": jnp.sum(stats["slot1_return"]) / slot1,
            "episodes": jnp.sum(stats["finished_count"]) / env.num_agents,
            "shaped": jnp.sum(stats["shaped_sum"]) / (num_steps * num_envs),
            "anneal": stats["anneal"][-1],
            **losses,
        }
        for group in range(n_groups):
            count = jnp.maximum(jnp.sum(stats["group_count"][..., group]), 1.0)
            metrics[f"wave_g{group}"] = jnp.sum(stats["group_return"][..., group]) / count
        return train_state, rng, metrics

    return jax.jit(update)


def init_train_state(env, network, config, rng):
    obs_shape = env.observation_space().shape
    rng, init_key = jax.random.split(rng)
    params = network.init(
        init_key,
        jnp.zeros((1, config["hidden_dim"])),
        jnp.zeros((1, 1, *obs_shape)),
        jnp.zeros((1, 1), dtype=bool),
    )
    opt_steps = (
        config["num_updates"] * config["update_epochs"] * config["num_minibatches"]
    )
    tx = make_tx(config["lr"], config["warmup"], opt_steps, config["max_grad_norm"])
    return TrainState.create(apply_fn=network.apply, params=params, tx=tx), rng


def write_meta(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def _save_params_host(params, path):
    save_params(params, path)


def run_loop(config, frozen_for_update, label, out_dir, snapshot_each=False):
    env = make_env()
    network = PaperActorCritic(env.num_actions, config["hidden_dim"])
    rng = jax.random.PRNGKey(config["seed"])
    train_state, rng = init_train_state(env, network, config, rng)
    update = make_update(env, network, config)
    os.makedirs(out_dir, exist_ok=True)
    if snapshot_each:
        os.makedirs(snapshot_dir(out_dir), exist_ok=True)
    log_path = os.path.join(out_dir, "log.jsonl")
    writer = SummaryWriter(log_dir=out_dir)
    steps_per = config["num_envs"] * config["num_steps"]
    trained = config["timestep_offset"]
    measured_steps = 0
    measured_time = 0.0
    log_every = max(int(config.get("log_every", 10)), 1)
    snapshot_every = max(int(config.get("snapshot_every", 1)), 1)
    snapshot_pool = ThreadPoolExecutor(max_workers=1) if snapshot_each else None
    print(
        f"{label}  jax {jax.default_backend()} {jax.devices()}  "
        f"updates {config['num_updates']}  steps/update {steps_per}  "
        f"frozen_shared={config['frozen_shared']}  log_every={log_every}  "
        f"snapshot_every={snapshot_every if snapshot_each else 0}",
        flush=True,
    )
    with open(log_path, "w", encoding="utf-8") as log_file:
        for update_idx in range(config["num_updates"]):
            rng, frozen_key = jax.random.split(rng)
            frozen, group_ids = frozen_for_update(update_idx, frozen_key)
            started = time.perf_counter()
            train_state, rng, metrics = update(
                train_state, frozen, group_ids, jnp.int32(update_idx), rng
            )
            jax.block_until_ready(metrics["score"])
            elapsed = time.perf_counter() - started
            trained += steps_per
            last = update_idx + 1 == config["num_updates"]
            if update_idx == 0:
                print(f"compile {elapsed:.1f}s", flush=True)
            else:
                measured_steps += steps_per
                measured_time += elapsed
            row = {key: float(value) for key, value in metrics.items()}
            row["update"] = update_idx + 1
            row["timesteps"] = trained
            row["steps_per_s"] = measured_steps / measured_time if measured_time else 0.0
            log_file.write(json.dumps(row) + "\n")
            flush_now = last or (update_idx + 1) % log_every == 0 or update_idx < 3
            if flush_now:
                log_file.flush()
                for key in (
                    "score",
                    "completed_score",
                    "score_agent0",
                    "score_agent1",
                    "entropy",
                    "loss",
                    "anneal",
                ):
                    writer.add_scalar(key, row[key], trained)
                for key, value in row.items():
                    if key.startswith("wave_g"):
                        writer.add_scalar(key, value, trained)
                writer.flush()
            if snapshot_each and (
                last or update_idx == 0 or update_idx % snapshot_every == 0
            ):
                host = jax.device_get(train_state.params)
                snapshot_pool.submit(
                    _save_params_host, host, snapshot_path(out_dir, update_idx)
                )
            show = (
                update_idx < 3
                or row["episodes"] > 0
                or (update_idx + 1) % 10 == 0
                or last
            )
            if show:
                groups = "".join(
                    f"  g{g} {row[f'wave_g{g}']:.1f}"
                    for g in range(int(config.get("n_groups", 1)))
                    if f"wave_g{g}" in row and int(config.get("n_groups", 1)) > 1
                )
                print(
                    f"{label}  {row['update']}/{config['num_updates']}  "
                    f"score {row['score']:.1f}  wave {row['completed_score']:.1f}  "
                    f"a0 {row['score_agent0']:.1f}  a1 {row['score_agent1']:.1f}"
                    f"{groups}  "
                    f"entropy {row['entropy']:.2f}  {row['steps_per_s']:.0f} steps/s",
                    flush=True,
                )
            if (update_idx + 1) % 20 == 0 or last:
                save_params(
                    train_state.params, os.path.join(out_dir, "params.safetensors")
                )
                print(f"checkpoint {out_dir}", flush=True)
    writer.close()
    if snapshot_pool is not None:
        snapshot_pool.shutdown(wait=True)
    save_params(train_state.params, os.path.join(out_dir, "params.safetensors"))
    print(f"saved {out_dir}", flush=True)


def matrix_meta(config, extra):
    payload = {
        "family": "matrix",
        "layout": "demo_cook_simple",
        "tag": config.get("tag", "matrix_m2"),
        "arch": "paper",
        "timesteps": config["num_updates"] * config["num_envs"] * config["num_steps"],
        "envs": config["num_envs"],
        "steps": config["num_steps"],
        "num_updates": config["num_updates"],
        "seed": config["seed"],
        "frozen_shared": config.get("frozen_shared", False),
        "log_every": config.get("log_every", 10),
        "snapshot_every": config.get("snapshot_every", 1),
        "wide": config.get("wide", False),
        "n_groups": config.get("n_groups", 1),
        "group_adv_norm": config.get("group_adv_norm", False),
    }
    payload.update(extra)
    return payload


def phase_blive(args, config):
    seeds = [int(piece) for piece in args.pool.split(",") if piece]
    paths = pool_paths(seeds)
    for path in paths:
        if not os.path.exists(path):
            raise SystemExit(f"missing pool checkpoint {path}")
    stacked = jax.device_put(stack_params([load_params(path) for path in paths]))
    m = len(seeds)
    out_dir = args.out
    n_envs = config["num_envs"]
    config["frozen_shared"] = m == 1
    config["n_groups"] = m
    config["group_adv_norm"] = m > 1
    if m > 1 and n_envs % m != 0:
        raise SystemExit(f"envs {n_envs} must divide pool size {m} for a stratified mix")
    write_meta(
        os.path.join(out_dir, "meta.json"),
        matrix_meta(
            config,
            {
                "phase": "blive",
                "pool": seeds,
                "schedule": "blive",
                "k": 0,
                "group_adv_norm": config["group_adv_norm"],
                "n_groups": m,
            },
        ),
    )

    if config["frozen_shared"]:
        shared = take_params(stacked, 0)
        zeros = jnp.zeros((n_envs,), dtype=jnp.int32)

        def frozen_for_update(_update_idx, _rng):
            return shared, zeros

    else:

        def frozen_for_update(_update_idx, rng):
            ids = jnp.tile(jnp.arange(m), n_envs // m)
            ids = jax.random.permutation(rng, ids)
            return take_params(stacked, ids), ids

    run_loop(
        config,
        frozen_for_update,
        f"blive m={m} pool={seeds}",
        out_dir,
        snapshot_each=True,
    )


def phase_subject(args, config):
    snaps = list_snapshots(args.blive)
    if not snaps:
        raise SystemExit(f"no snapshots under {args.blive}")
    stacked = jax.device_put(stack_params([load_params(path) for path in snaps]))
    n_snaps = len(snaps)
    k = max(args.k, 1)
    grid = snapshot_grid(n_snaps, k)
    schedule = args.schedule
    tag = f"{schedule}_k{k}"
    out_dir = os.path.join(args.out, tag)
    config["frozen_shared"] = schedule == "block"
    config["n_groups"] = 1
    config["group_adv_norm"] = False
    write_meta(
        os.path.join(out_dir, "meta.json"),
        matrix_meta(
            config,
            {
                "phase": "subject",
                "schedule": schedule,
                "k": k,
                "blive": args.blive,
                "pool": load_meta_pool(args.blive),
                "n_snapshots": n_snaps,
                "grid": [int(x) for x in grid.tolist()],
            },
        ),
    )

    zeros = jnp.zeros((config["num_envs"],), dtype=jnp.int32)

    def frozen_for_update(update_idx, rng):
        if schedule == "block":
            idx = min((update_idx // k) * k, n_snaps - 1)
            return take_params(stacked, idx), zeros
        ids = grid[jax.random.randint(rng, (config["num_envs"],), 0, grid.shape[0])]
        return take_params(stacked, ids), zeros

    run_loop(config, frozen_for_update, f"A {tag}", out_dir, snapshot_each=False)


def load_meta_pool(blive_dir):
    path = os.path.join(blive_dir, "meta.json")
    if not os.path.exists(path):
        return []
    return json.loads(open(path, encoding="utf-8").read()).get("pool", [])


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["blive", "subject"], required=True)
    parser.add_argument("--pool", default="0,5")
    parser.add_argument("--blive", default=os.path.join("runs", "matrix", "m2"))
    parser.add_argument("--out", default=os.path.join("runs", "matrix", "m2"))
    parser.add_argument("--schedule", choices=["block", "iid"], default="block")
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timesteps", type=int, default=29_900_800)
    parser.add_argument("--envs", type=int, default=256)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatches", type=int, default=32)
    parser.add_argument(
        "--wide",
        action="store_true",
        help="512 envs × 64 minibatches (same 8 traj/MB). Time as A/B; default stays 256/32.",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=10,
        help="flush jsonl + TensorBoard every N updates",
    )
    parser.add_argument(
        "--snapshot-every",
        type=int,
        default=1,
        help="B_live tape stride. Keep 1 if any A cell uses K=1. Writes are async.",
    )
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--warmup", type=float, default=0.05)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--grad-norm", type=float, default=0.25)
    parser.add_argument("--shaping-horizon", type=int, default=15_000_000)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--tag", default="matrix_m2")
    args = parser.parse_args()
    if args.wide:
        args.envs = 512
        args.minibatches = 64
        frac = float(os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.6"))
        if frac < 0.8:
            print(
                f"warning: --wide with XLA_PYTHON_CLIENT_MEM_FRACTION={frac}; "
                "set 0.8 before launch if the 512-env A/B OOMs",
                flush=True,
            )
    if args.envs % args.minibatches != 0:
        raise SystemExit("minibatches must divide envs")
    step_batch = args.envs * args.steps
    if args.timesteps % step_batch != 0:
        args.timesteps -= args.timesteps % step_batch
    config = {
        "num_envs": args.envs,
        "num_steps": args.steps,
        "num_updates": args.timesteps // step_batch,
        "update_epochs": args.epochs,
        "num_minibatches": args.minibatches,
        "lr": args.lr,
        "warmup": args.warmup,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_eps": 0.2,
        "vf_coef": 0.5,
        "ent_coef": args.ent_coef,
        "max_grad_norm": args.grad_norm,
        "hidden_dim": args.hidden,
        "seed": args.seed,
        "shaping_horizon": float(args.shaping_horizon),
        "timestep_offset": 0,
        "frozen_shared": False,
        "log_every": max(args.log_every, 1),
        "snapshot_every": max(args.snapshot_every, 1),
        "wide": bool(args.wide),
        "tag": args.tag,
        "n_groups": 1,
        "group_adv_norm": False,
    }
    return args, config


def main():
    args, config = parse_args()
    if args.phase == "blive":
        phase_blive(args, config)
        return
    phase_subject(args, config)


if __name__ == "__main__":
    main()
