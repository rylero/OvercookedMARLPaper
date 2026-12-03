"""Shared-parameter IPPO on OvercookedV2.

Both chefs use one CNN-GRU policy. The printed score is the sparse team
return: 20 points per correct soup. Shaped bonuses are added to the
learning reward and annealed to zero over the run.

Demo Cook Simple, the current target:

    python train.py --layout demo_cook_simple --view 2 --negative-rewards --random-positions --sample-recipe-on-delivery
"""

import argparse
import functools
import json
import os
import time
from typing import NamedTuple

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.7")

import jax
import jax.numpy as jnp
import jaxmarl
import optax
from flax import linen as nn
from flax.linen.initializers import constant, orthogonal
from flax.training.train_state import TrainState
from jaxmarl.wrappers.baselines import OvercookedV2LogWrapper, load_params, save_params
from tensorboardX import SummaryWriter


class Transition(NamedTuple):
    done: jax.Array
    action: jax.Array
    value: jax.Array
    reward: jax.Array
    log_prob: jax.Array
    obs: jax.Array
    global_done: jax.Array


class Runner(NamedTuple):
    train_state: TrainState
    env_state: object
    obs: dict
    done: jax.Array
    hstate: jax.Array
    rng: jax.Array


class ActorCritic(nn.Module):
    action_dim: int
    hidden_dim: int

    @nn.compact
    def __call__(self, hidden, obs, done):
        x = obs.astype(jnp.float32)
        x = nn.Conv(
            features=32,
            kernel_size=(3, 3),
            padding="SAME",
            kernel_init=orthogonal(jnp.sqrt(2)),
            bias_init=constant(0.0),
        )(x)
        x = nn.relu(x)
        x = nn.Conv(
            features=64,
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

        hidden = jnp.where(done[:, None], jnp.zeros_like(hidden), hidden)
        hidden, embedding = nn.GRUCell(features=self.hidden_dim)(hidden, x)

        logits = nn.Dense(
            self.hidden_dim, kernel_init=orthogonal(2), bias_init=constant(0.0)
        )(embedding)
        logits = nn.relu(logits)
        logits = nn.Dense(
            self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0)
        )(logits)

        value = nn.Dense(
            self.hidden_dim, kernel_init=orthogonal(2), bias_init=constant(0.0)
        )(embedding)
        value = nn.relu(value)
        value = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(
            value
        )
        return hidden, logits, jnp.squeeze(value, axis=-1)


class ScannedRNN(nn.Module):
    @functools.partial(
        nn.scan,
        variable_broadcast="params",
        in_axes=0,
        out_axes=0,
        split_rngs={"params": False},
    )
    @nn.compact
    def __call__(self, carry, x):
        ins, resets = x
        new_carry = self.initialize_carry(ins.shape[0], ins.shape[1])
        rnn_state = jnp.where(resets[:, None], new_carry, carry)
        return nn.GRUCell(features=ins.shape[1])(rnn_state, ins)

    @staticmethod
    def initialize_carry(batch_size, hidden_size):
        cell = nn.GRUCell(features=hidden_size)
        return cell.initialize_carry(jax.random.PRNGKey(0), (batch_size, hidden_size))


class PaperCNN(nn.Module):
    output_size: int

    @nn.compact
    def __call__(self, x):
        x = x.astype(jnp.float32)
        for features in (128, 128, 8):
            x = nn.Conv(
                features=features,
                kernel_size=(1, 1),
                kernel_init=orthogonal(jnp.sqrt(2)),
                bias_init=constant(0.0),
            )(x)
            x = nn.relu(x)
        for features in (16, 32, 32):
            x = nn.Conv(
                features=features,
                kernel_size=(3, 3),
                kernel_init=orthogonal(jnp.sqrt(2)),
                bias_init=constant(0.0),
            )(x)
            x = nn.relu(x)
        x = x.reshape((x.shape[0], -1))
        x = nn.Dense(
            self.output_size,
            kernel_init=orthogonal(jnp.sqrt(2)),
            bias_init=constant(0.0),
        )(x)
        return nn.relu(x)


class PaperActorCritic(nn.Module):
    """Official OvercookedV2 encoder: vmap CNN over time, scan only the GRU."""

    action_dim: int
    hidden_dim: int

    @nn.compact
    def __call__(self, hidden, obs, done):
        embedding = jax.vmap(PaperCNN(self.hidden_dim))(obs)
        embedding = nn.LayerNorm()(embedding)
        hidden, embedding = ScannedRNN()(hidden, (embedding, done))
        logits = nn.Dense(
            self.hidden_dim, kernel_init=orthogonal(2), bias_init=constant(0.0)
        )(embedding)
        logits = nn.relu(logits)
        logits = nn.Dense(
            self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0)
        )(logits)
        value = nn.Dense(
            self.hidden_dim, kernel_init=orthogonal(2), bias_init=constant(0.0)
        )(embedding)
        value = nn.relu(value)
        value = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(
            value
        )
        return hidden, logits, jnp.squeeze(value, axis=-1)


def _log_prob(logits, action):
    log_p = jax.nn.log_softmax(logits)
    return jnp.take_along_axis(log_p, action[..., None], axis=-1).squeeze(-1)


def _entropy(logits):
    log_p = jax.nn.log_softmax(logits)
    return -jnp.sum(jnp.exp(log_p) * log_p, axis=-1)


def _batchify(batch, agents):
    stacked = jnp.stack([batch[agent] for agent in agents])
    return stacked.reshape((-1,) + stacked.shape[2:])


def _unbatchify(flat, agents, num_envs):
    split = flat.reshape((len(agents), num_envs))
    return {agent: split[i] for i, agent in enumerate(agents)}


def make_update(env, network, config):
    agents = env.agents
    num_agents = env.num_agents
    num_envs = config["num_envs"]
    num_actors = num_agents * num_envs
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
    paper = config["arch"] == "paper"

    def apply_step(params, hidden, obs, done):
        if paper:
            hidden, logits, value = network.apply(
                params, hidden, obs[None], done[None]
            )
            return hidden, logits[0], value[0]
        return network.apply(params, hidden, obs, done)

    def update(runner, update_idx):
        def env_step(carry, _):
            train_state, env_state, obs, done, hstate, rng = carry
            rng, action_key, step_key = jax.random.split(rng, 3)
            obs_batch = _batchify(obs, agents)
            hstate, logits, value = apply_step(
                train_state.params, hstate, obs_batch, done
            )
            action = jax.random.categorical(action_key, logits)
            log_prob = _log_prob(logits, action)

            env_action = _unbatchify(action, agents, num_envs)
            step_keys = jax.random.split(step_key, num_envs)
            next_obs, env_state, reward, dones, info = jax.vmap(
                env.step, in_axes=(0, 0, 0)
            )(step_keys, env_state, env_action)

            timestep = timestep_offset + update_idx * num_steps * num_envs
            if shaping_horizon <= 0:
                anneal = jnp.float32(0.0)
            else:
                anneal = jnp.clip(1.0 - timestep / shaping_horizon, 0.0, 1.0)
            shaped = _batchify(info["shaped_reward"], agents)
            train_reward = _batchify(reward, agents) + shaped * anneal
            global_done = jnp.tile(dones["__all__"], num_agents)
            next_done = _batchify(dones, agents)

            transition = Transition(
                done=done,
                action=action,
                value=value,
                reward=train_reward,
                log_prob=log_prob,
                obs=obs_batch,
                global_done=global_done,
            )
            returns = info["returned_episode_returns"]
            finished = info["returned_episode"].astype(jnp.float32)
            stats = {
                "return_sum": jnp.sum(returns),
                "return_count": jnp.array(returns.size, dtype=jnp.float32),
                "finished_return": jnp.sum(returns * finished),
                "finished_count": jnp.sum(finished),
                "shaped_sum": jnp.sum(shaped),
                "anneal": anneal,
            }
            carry = (train_state, env_state, next_obs, next_done, hstate, rng)
            return carry, (transition, stats)

        start_hstate = runner.hstate
        scanned, (traj, stats) = jax.lax.scan(
            env_step,
            (
                runner.train_state,
                runner.env_state,
                runner.obs,
                runner.done,
                runner.hstate,
                runner.rng,
            ),
            None,
            length=num_steps,
        )
        train_state, env_state, obs, done, hstate, rng = scanned

        last_obs = _batchify(obs, agents)
        _, _, last_value = apply_step(train_state.params, hstate, last_obs, done)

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

        def epoch(carry, _):
            train_state, rng = carry
            rng, perm_key = jax.random.split(rng)
            permutation = jax.random.permutation(perm_key, num_actors)

            def split_actors(tree, axis):
                tree = jnp.take(tree, permutation, axis=axis)
                tree = jnp.moveaxis(tree, axis, 0)
                actors = tree.shape[0]
                tree = tree.reshape(
                    (num_minibatches, actors // num_minibatches) + tree.shape[1:]
                )
                if axis != 0:
                    tree = jnp.moveaxis(tree, 2, 1)
                return tree

            minibatches = (
                split_actors(start_hstate, 0),
                split_actors(traj.obs, 1),
                split_actors(traj.done, 1),
                split_actors(traj.action, 1),
                split_actors(traj.log_prob, 1),
                split_actors(traj.value, 1),
                split_actors(advantages, 1),
                split_actors(targets, 1),
            )

            def one_batch(train_state, batch):
                (
                    h0,
                    mb_obs,
                    mb_done,
                    mb_action,
                    mb_log_prob,
                    mb_value,
                    mb_adv,
                    mb_target,
                ) = batch

                def loss_fn(params):
                    if paper:
                        _, logits, value = network.apply(
                            params, h0, mb_obs, mb_done
                        )
                    else:
                        def rnn_step(hidden, inputs):
                            step_obs, step_done = inputs
                            hidden, logits, value = network.apply(
                                params, hidden, step_obs, step_done
                            )
                            return hidden, (logits, value)

                        _, (logits, value) = jax.lax.scan(
                            rnn_step, h0, (mb_obs, mb_done)
                        )
                    log_prob = _log_prob(logits, mb_action)
                    ratio = jnp.exp(log_prob - mb_log_prob)
                    adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                    clipped = jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
                    actor_loss = -jnp.minimum(ratio * adv, clipped * adv).mean()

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

            train_state, batch_metrics = jax.lax.scan(
                one_batch, train_state, minibatches
            )
            return (train_state, rng), batch_metrics

        (train_state, rng), epoch_metrics = jax.lax.scan(
            epoch, (train_state, rng), None, length=update_epochs
        )
        loss, (actor_loss, value_loss, entropy) = epoch_metrics
        finished = jnp.maximum(jnp.sum(stats["finished_count"]), 1.0)
        metrics = {
            "score": jnp.sum(stats["return_sum"]) / jnp.sum(stats["return_count"]),
            "completed_score": jnp.sum(stats["finished_return"]) / finished,
            "episodes": jnp.sum(stats["finished_count"]) / num_agents,
            "shaped": jnp.sum(stats["shaped_sum"]) / (num_steps * num_actors),
            "anneal": stats["anneal"][-1],
            "actor_loss": jnp.mean(actor_loss),
            "value_loss": jnp.mean(value_loss),
            "entropy": jnp.mean(entropy),
            "loss": jnp.mean(loss),
        }
        runner = Runner(train_state, env_state, obs, done, hstate, rng)
        return runner, metrics

    return jax.jit(update)


def train(config) -> None:
    env = jaxmarl.make(
        "overcooked_v2",
        layout=config["layout"],
        agent_view_size=config["view"],
        negative_rewards=config["negative_rewards"],
        random_agent_positions=config["random_agent_positions"],
        sample_recipe_on_delivery=config["sample_recipe_on_delivery"],
    )
    env = OvercookedV2LogWrapper(env)
    obs_shape = env.observation_space().shape
    network_cls = PaperActorCritic if config["arch"] == "paper" else ActorCritic
    network = network_cls(env.num_actions, config["hidden_dim"])

    rng = jax.random.PRNGKey(config["seed"])
    rng, init_key, reset_key = jax.random.split(rng, 3)
    num_actors = env.num_agents * config["num_envs"]
    if config["arch"] == "paper":
        params = network.init(
            init_key,
            jnp.zeros((1, config["hidden_dim"])),
            jnp.zeros((1, 1, *obs_shape)),
            jnp.zeros((1, 1), dtype=bool),
        )
    else:
        params = network.init(
            init_key,
            jnp.zeros((1, config["hidden_dim"])),
            jnp.zeros((1, *obs_shape)),
            jnp.zeros((1,), dtype=bool),
        )
    if config["resume"]:
        params = load_params(config["params_path"])
    grad_steps = (
        config["num_updates"] * config["update_epochs"] * config["num_minibatches"]
    )
    warmup_steps = int(grad_steps * config["warmup"])
    decay_steps = max(grad_steps - warmup_steps, 1)
    if config["lr_decay"] == "cosine":
        decay = optax.cosine_decay_schedule(config["lr"], decay_steps)
    else:
        decay = optax.linear_schedule(config["lr"], 0.0, decay_steps)
    if warmup_steps > 0:
        lr_schedule = optax.join_schedules(
            [optax.linear_schedule(0.0, config["lr"], warmup_steps), decay],
            [warmup_steps],
        )
    else:
        lr_schedule = decay
    tx = optax.chain(
        optax.clip_by_global_norm(config["max_grad_norm"]),
        optax.adam(lr_schedule, eps=1e-5),
    )
    train_state = TrainState.create(apply_fn=network.apply, params=params, tx=tx)

    reset_keys = jax.random.split(reset_key, config["num_envs"])
    obs, env_state = jax.vmap(env.reset)(reset_keys)
    runner = Runner(
        train_state=train_state,
        env_state=env_state,
        obs=obs,
        done=jnp.zeros((num_actors,), dtype=bool),
        hstate=jnp.zeros((num_actors, config["hidden_dim"])),
        rng=rng,
    )
    update = make_update(env, network, config)

    log_path = config["log_path"]
    run_dir = os.path.dirname(log_path)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "meta.json"), "w", encoding="utf-8") as meta_file:
        json.dump(
            {
                "layout": config["layout"],
                "tag": config["tag"],
                "arch": config["arch"],
                "lr_decay": config["lr_decay"],
                "shaping_horizon": config["shaping_horizon"],
                "seed": config["seed"],
                "timesteps": config["timestep_offset"] + config["timesteps"],
                "envs": config["num_envs"],
                "steps": config["num_steps"],
                "num_updates": config["update_offset"] + config["num_updates"],
            },
            meta_file,
            indent=2,
        )
    print(
        f"ippo shared  layout {config['layout']}  view {config['view']}  "
        f"envs {config['num_envs']}  rollout {config['num_steps']}",
        flush=True,
    )
    print(f"jax {jax.__version__}  {jax.default_backend()}  {jax.devices()}", flush=True)
    print(
        f"obs {obs_shape}  updates {config['num_updates']}  "
        f"from step {config['timestep_offset']}  "
        f"budget {config['timestep_offset'] + config['timesteps']}",
        flush=True,
    )
    print("score is sparse return, 20 per correct soup", flush=True)

    writer = SummaryWriter(log_dir=run_dir)
    steps_per_update = config["num_envs"] * config["num_steps"]
    trained_steps = config["timestep_offset"]
    measured_steps = 0
    measured_time = 0.0
    best_score = config["best_score"]
    best_step = trained_steps
    stop_reason = "budget"
    with open(log_path, "a" if config["resume"] else "w", encoding="utf-8") as log_file:
        for update_idx in range(config["num_updates"]):
            started = time.perf_counter()
            runner, metrics = update(runner, jnp.int32(update_idx))
            jax.block_until_ready(metrics["score"])
            elapsed = time.perf_counter() - started
            trained_steps += steps_per_update
            if update_idx == 0:
                print(f"compile {elapsed:.1f}s", flush=True)
            else:
                measured_steps += steps_per_update
                measured_time += elapsed
            row = {key: float(value) for key, value in metrics.items()}
            row["update"] = config["update_offset"] + update_idx + 1
            row["timesteps"] = trained_steps
            row["steps_per_s"] = (
                measured_steps / measured_time if measured_time else 0.0
            )
            log_file.write(json.dumps(row) + "\n")
            log_file.flush()
            writer.add_scalar("score", row["score"], trained_steps)
            writer.add_scalar("wave", row["completed_score"], trained_steps)
            writer.add_scalar("entropy", row["entropy"], trained_steps)
            writer.add_scalar("loss", row["loss"], trained_steps)
            writer.add_scalar("actor_loss", row["actor_loss"], trained_steps)
            writer.add_scalar("value_loss", row["value_loss"], trained_steps)
            writer.add_scalar("shaped", row["shaped"], trained_steps)
            writer.add_scalar("anneal", row["anneal"], trained_steps)
            writer.add_scalar("steps_per_s", row["steps_per_s"], trained_steps)
            writer.flush()
            show = (
                update_idx < 3
                or row["episodes"] > 0
                or (update_idx + 1) % 10 == 0
                or update_idx + 1 == config["num_updates"]
            )
            if show:
                print(
                    f"update {row['update']}/{config['num_updates']}  "
                    f"steps {trained_steps}  {row['steps_per_s']:.0f} steps/s  "
                    f"score {row['score']:.1f}  "
                    f"wave {row['completed_score']:.1f}  "
                    f"episodes {row['episodes']:.0f}  "
                    f"shaped {row['shaped']:.3f}  "
                    f"entropy {row['entropy']:.2f}",
                    flush=True,
                )
            if row["episodes"] > 0 and row["completed_score"] > best_score + config["min_improve"]:
                best_score = row["completed_score"]
                best_step = trained_steps
            if (
                config["patience_steps"] > 0
                and trained_steps - best_step >= config["patience_steps"]
                and trained_steps > config["timestep_offset"]
            ):
                save_params(runner.train_state.params, config["params_path"])
                print(
                    f"plateau at score {best_score:.1f}  "
                    f"no gain of {config['min_improve']:.0f} for "
                    f"{config['patience_steps']} steps",
                    flush=True,
                )
                stop_reason = "plateau"
                break
            if row["update"] % 20 == 0 or update_idx + 1 == config["num_updates"]:
                save_params(runner.train_state.params, config["params_path"])
                print(f"checkpoint {config['params_path']}", flush=True)

    writer.close()
    if stop_reason == "budget":
        save_params(runner.train_state.params, config["params_path"])
    print(f"stopped {stop_reason}  best score {best_score:.1f}", flush=True)
    print(f"log {log_path}", flush=True)
    print(f"params {config['params_path']}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layout", default="cramped_room_v2")
    parser.add_argument("--view", type=int, default=1)
    parser.add_argument("--negative-rewards", action="store_true")
    parser.add_argument("--random-positions", action="store_true")
    parser.add_argument("--sample-recipe-on-delivery", action="store_true")
    parser.add_argument("--timesteps", type=int, default=10_485_760)
    parser.add_argument("--envs", type=int, default=256)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatches", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--arch", choices=["small", "paper"], default="small")
    parser.add_argument("--shaping-horizon", type=int, default=-1)
    parser.add_argument("--grad-norm", type=float, default=0.5)
    parser.add_argument("--warmup", type=float, default=0.0)
    parser.add_argument("--lr-decay", choices=["linear", "cosine"], default="linear")
    parser.add_argument("--tag", default="")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-timesteps", type=int, default=30_000_000)
    parser.add_argument("--patience-steps", type=int, default=0)
    parser.add_argument("--min-improve", type=float, default=3.0)
    args = parser.parse_args()
    num_actors = 2 * args.envs
    if num_actors % args.minibatches != 0:
        raise SystemExit("minibatches must divide agents * envs")
    run_name = args.layout if not args.tag else f"{args.layout}_{args.tag}"
    run_dir = os.path.join("runs", "ippo", f"{run_name}_seed{args.seed}")
    log_path = os.path.join(run_dir, "log.jsonl")
    params_path = os.path.join(run_dir, "params.safetensors")
    step_batch = args.envs * args.steps
    offset = 0
    update_offset = 0
    best_score = -1e9
    if args.resume:
        with open(log_path, encoding="utf-8") as log_file:
            last = json.loads(log_file.readlines()[-1])
        offset = int(last["timesteps"])
        update_offset = int(last["update"])
        waves = []
        with open(log_path, encoding="utf-8") as log_file:
            for line in log_file:
                row = json.loads(line)
                if row["episodes"] > 0:
                    waves.append(row["completed_score"])
        if waves:
            best_score = waves[-1]
    budget = args.max_timesteps if args.resume else args.timesteps
    remaining = budget - offset
    if remaining <= 0:
        raise SystemExit("timestep budget is already used")
    remaining -= remaining % step_batch
    if not args.resume and args.timesteps % step_batch != 0:
        raise SystemExit("timesteps must divide into envs * rollout steps")
    return {
        "layout": args.layout,
        "tag": args.tag,
        "arch": args.arch,
        "warmup": args.warmup,
        "lr_decay": args.lr_decay,
        "view": args.view,
        "negative_rewards": args.negative_rewards,
        "random_agent_positions": args.random_positions,
        "sample_recipe_on_delivery": args.sample_recipe_on_delivery,
        "timesteps": remaining,
        "num_envs": args.envs,
        "num_steps": args.steps,
        "num_updates": remaining // step_batch,
        "update_epochs": args.epochs,
        "num_minibatches": args.minibatches,
        "lr": args.lr,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_eps": 0.2,
        "vf_coef": 0.5,
        "ent_coef": args.ent_coef,
        "max_grad_norm": args.grad_norm,
        "hidden_dim": args.hidden,
        "seed": args.seed,
        "shaping_horizon": float(
            args.shaping_horizon
            if args.shaping_horizon >= 0
            else (offset if args.resume else args.timesteps)
        ),
        "log_path": log_path,
        "params_path": params_path,
        "resume": args.resume,
        "timestep_offset": offset,
        "update_offset": update_offset,
        "patience_steps": args.patience_steps,
        "min_improve": args.min_improve,
        "best_score": best_score,
    }


if __name__ == "__main__":
    train(parse_args())
