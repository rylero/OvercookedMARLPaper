"""Evaluate role-split self-play (SP) and cross-play (XP) matrices for train.py checkpoints.

Example:
    python eval_xp.py --glob "runs/ippo/demo_cook_simple_fixed_seed*/params.safetensors"
"""

import argparse
import glob
import json
import math
import os
import re

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.5")

import jax
import jax.numpy as jnp
import jaxmarl
from jaxmarl.wrappers.baselines import OvercookedV2LogWrapper, load_params

from train import ActorCritic, PaperActorCritic


def _seed_sort_key(path: str):
    match = re.search(r"seed(\d+)", path)
    return (int(match.group(1)) if match else 10**9, path)


def _label_from(path: str) -> str:
    parent = os.path.basename(os.path.dirname(path))
    match = re.search(r"(seed\d+)", parent)
    return match.group(1) if match else parent


def make_env(args):
    env = jaxmarl.make(
        "overcooked_v2",
        layout=args.layout,
        agent_view_size=args.view,
        negative_rewards=args.negative_rewards,
        random_agent_positions=args.random_positions,
        sample_recipe_on_delivery=args.sample_recipe_on_delivery,
    )
    return OvercookedV2LogWrapper(env)


def make_pair_eval(env, network, arch: str, num_envs: int, hidden_dim: int):
    max_steps = env.max_steps

    def apply_one(params, hidden, obs, done):
        if arch == "paper":
            hidden, logits, _ = network.apply(params, hidden, obs[None], done[None])
            return hidden, logits[0]
        hidden, logits, _ = network.apply(params, hidden, obs, done)
        return hidden, logits

    @jax.jit
    def eval_batch(params_0, params_1, rng):
        rng, reset_key = jax.random.split(rng)
        obs, env_state = jax.vmap(env.reset)(jax.random.split(reset_key, num_envs))
        h0 = jnp.zeros((num_envs, hidden_dim))
        h1 = jnp.zeros((num_envs, hidden_dim))
        d0 = jnp.zeros((num_envs,), dtype=bool)
        d1 = jnp.zeros((num_envs,), dtype=bool)

        def step_fn(carry, _):
            env_state, obs, h0, h1, d0, d1, rng = carry
            rng, k0, k1, step_key = jax.random.split(rng, 4)
            h0, logits0 = apply_one(params_0, h0, obs["agent_0"], d0)
            h1, logits1 = apply_one(params_1, h1, obs["agent_1"], d1)
            a0 = jax.random.categorical(k0, logits0)
            a1 = jax.random.categorical(k1, logits1)
            actions = {"agent_0": a0, "agent_1": a1}
            next_obs, next_state, _rewards, dones, info = jax.vmap(env.step)(
                jax.random.split(step_key, num_envs), env_state, actions
            )
            finished = info["returned_episode"].astype(jnp.float32)
            returns = info["returned_episode_returns"]
            carry = (
                next_state,
                next_obs,
                h0,
                h1,
                dones["agent_0"],
                dones["agent_1"],
                rng,
            )
            return carry, (jnp.sum(returns * finished), jnp.sum(finished))

        (_, _, _, _, _, _, rng), (ret_sums, counts) = jax.lax.scan(
            step_fn,
            (env_state, obs, h0, h1, d0, d1, rng),
            None,
            length=max_steps,
        )
        total_ret = jnp.sum(ret_sums)
        total_cnt = jnp.maximum(jnp.sum(counts), 1.0)
        return total_ret / total_cnt, total_cnt / env.num_agents, rng

    return eval_batch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--glob",
        default="runs/ippo/demo_cook_simple_fixed_seed*/params.safetensors",
    )
    parser.add_argument("--paths", nargs="*", default=None)
    parser.add_argument("--layout", default="demo_cook_simple")
    parser.add_argument("--view", type=int, default=2)
    parser.add_argument("--negative-rewards", action="store_true", default=True)
    parser.add_argument("--random-positions", action="store_true", default=True)
    parser.add_argument("--sample-recipe-on-delivery", action="store_true", default=True)
    parser.add_argument("--arch", choices=["small", "paper"], default="paper")
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--envs", type=int, default=128)
    parser.add_argument("--episodes", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="runs/ippo/xp_matrix.json")
    args = parser.parse_args()

    paths = sorted(args.paths if args.paths else glob.glob(args.glob), key=_seed_sort_key)
    if not paths:
        raise SystemExit(f"no checkpoints matched {args.glob}")

    env = make_env(args)
    network_cls = PaperActorCritic if args.arch == "paper" else ActorCritic
    network = network_cls(env.num_actions, args.hidden)
    eval_batch = make_pair_eval(env, network, args.arch, args.envs, args.hidden)
    repeats = max((args.episodes + args.envs - 1) // args.envs, 1)

    labels = [_label_from(p) for p in paths]
    loaded = [load_params(p) for p in paths]
    metas = []
    for p in paths:
        meta_path = os.path.join(os.path.dirname(p), "meta.json")
        log_path = os.path.join(os.path.dirname(p), "log.jsonl")
        info = {"path": p, "label": _label_from(p)}
        if os.path.exists(meta_path):
            info["meta"] = json.loads(open(meta_path, encoding="utf-8").read())
        if os.path.exists(log_path):
            lines = [ln for ln in open(log_path, encoding="utf-8").read().splitlines() if ln.strip()]
            if lines:
                last = json.loads(lines[-1])
                info["last_update"] = last.get("update")
                info["last_timesteps"] = last.get("timesteps")
                info["last_score"] = last.get("score")
        metas.append(info)

    rng = jax.random.PRNGKey(args.seed)
    n = len(loaded)
    matrix = [[0.0 for _ in range(n)] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            scores = []
            for _ in range(repeats):
                score, _ep, rng = eval_batch(loaded[i], loaded[j], rng)
                scores.append(float(score))
            matrix[i][j] = sum(scores) / len(scores)

    sp = [matrix[i][i] for i in range(n)]
    xp_vals = [matrix[i][j] for i in range(n) for j in range(n) if i != j]
    norm_xp = []
    for i in range(n):
        for j in range(n):
            if i != j and sp[i] > 0 and sp[j] > 0:
                norm_xp.append(matrix[i][j] / math.sqrt(sp[i] * sp[j]))

    print(f"layout={args.layout}  episodes={repeats * args.envs}  rows=agent_0 (signaller), cols=agent_1 (receiver)")
    header = "          " + "".join(f"{lbl:>10}" for lbl in labels)
    print(header)
    for i, lbl in enumerate(labels):
        row_str = f"{lbl:<10}" + "".join(f"{matrix[i][j]:10.1f}" for j in range(n))
        print(row_str)

    sp_mean = sum(sp) / len(sp)
    xp_mean = sum(xp_vals) / len(xp_vals) if xp_vals else float("nan")
    norm_mean = sum(norm_xp) / len(norm_xp) if norm_xp else float("nan")
    print(f"\nSP mean: {sp_mean:.1f}  |  XP mean: {xp_mean:.1f}  |  norm XP (XP/sqrt(SP_i*SP_j)): {norm_mean:.3f}")

    for info in metas:
        upd = info.get("last_update")
        tot = info.get("meta", {}).get("num_updates")
        print(f"  {info['label']}: update {upd}/{tot}, train_score={info.get('last_score')}")

    summary = {
        "layout": args.layout,
        "episodes_per_pair": repeats * args.envs,
        "labels": labels,
        "checkpoints": metas,
        "matrix_row_agent0_col_agent1": matrix,
        "sp_mean": sp_mean,
        "xp_mean": xp_mean,
        "norm_xp_mean": norm_mean,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
