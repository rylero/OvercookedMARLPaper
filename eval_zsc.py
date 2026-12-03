"""Held-out ZSC and B_live snapshot retention for Option A subjects.

Rows are the four A cells. Columns are frozen partners. Each cell is mean
sparse return, both role assignments (A as agent_0 / A as agent_1) and pooled.

    uv run python -u eval_zsc.py
"""

from __future__ import annotations

import argparse
import json
import os
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.5")

import jax
import jax.numpy as jnp
import jaxmarl
from jaxmarl.wrappers.baselines import OvercookedV2LogWrapper, load_params

from train import PaperActorCritic

def default_subjects(root):
    return [
        ("iid K=1", os.path.join(root, "iid_k1", "params.safetensors")),
        ("block K=1", os.path.join(root, "block_k1", "params.safetensors")),
        ("iid K=32", os.path.join(root, "iid_k32", "params.safetensors")),
        ("block K=32", os.path.join(root, "block_k32", "params.safetensors")),
    ]


def default_partners(blive):
    return [
        ("seed0", "train", os.path.join("runs", "ippo", "demo_cook_simple_fixed_seed0", "params.safetensors")),
        ("seed5", "train", os.path.join("runs", "ippo", "demo_cook_simple_fixed_seed5", "params.safetensors")),
        ("seed1", "test", os.path.join("runs", "ippo", "demo_cook_simple_fixed_seed1", "params.safetensors")),
        ("seed11", "test", os.path.join("runs", "ippo", "demo_cook_simple_fixed_seed11", "params.safetensors")),
        ("seed7", "clone", os.path.join("runs", "ippo", "demo_cook_simple_fixed_seed7", "params.safetensors")),
        ("B_live", "blive", os.path.join(blive, "params.safetensors")),
    ]

RETENTION = [0, 32, 96, 160, 224, 291]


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


def make_pair_eval(env, network, num_envs: int, hidden_dim: int):
    max_steps = env.max_steps

    def apply_one(params, hidden, obs, done):
        hidden, logits, _ = network.apply(params, hidden, obs[None], done[None])
        return hidden, logits[0]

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


def load_named(pairs):
    loaded = []
    for item in pairs:
        label, path = item[0], item[-1]
        if not os.path.exists(path):
            raise SystemExit(f"missing checkpoint {path}")
        loaded.append(load_params(path))
        print(f"loaded {label}  {path}", flush=True)
    return loaded


def eval_rect(eval_batch, subjects, partners, subject_names, partner_names, rng, repeats):
    n_s, n_p = len(subjects), len(partners)
    a0 = [[0.0] * n_p for _ in range(n_s)]
    a1 = [[0.0] * n_p for _ in range(n_s)]
    for i, subject in enumerate(subjects):
        for j, partner in enumerate(partners):
            scores_a0 = []
            scores_a1 = []
            t0 = time.time()
            for _ in range(repeats):
                score, _, rng = eval_batch(subject, partner, rng)
                scores_a0.append(float(score))
                score, _, rng = eval_batch(partner, subject, rng)
                scores_a1.append(float(score))
            a0[i][j] = sum(scores_a0) / len(scores_a0)
            a1[i][j] = sum(scores_a1) / len(scores_a1)
            pooled = 0.5 * (a0[i][j] + a1[i][j])
            print(
                f"  {subject_names[i]:<12} vs {partner_names[j]:<10}  "
                f"a0 {a0[i][j]:6.1f}  a1 {a1[i][j]:6.1f}  "
                f"pool {pooled:6.1f}  {time.time() - t0:.1f}s",
                flush=True,
            )
    pooled = [
        [0.5 * (a0[i][j] + a1[i][j]) for j in range(n_p)] for i in range(n_s)
    ]
    return a0, a1, pooled, rng


def print_table(title, rows, cols, matrix):
    print(f"\n{title}", flush=True)
    header = "            " + "".join(f"{name:>10}" for name in cols)
    print(header, flush=True)
    for name, row in zip(rows, matrix):
        print(f"{name:<12}" + "".join(f"{value:10.1f}" for value in row), flush=True)


def mean_where(matrix, col_mask):
    out = []
    for row in matrix:
        picked = [value for value, keep in zip(row, col_mask) if keep]
        out.append(sum(picked) / len(picked) if picked else float("nan"))
    return out


def contrasts(subject_names, partner_kinds, pooled):
    kinds = list(partner_kinds)
    result = {}
    for k in (1, 32):
        try:
            iid = subject_names.index(f"iid K={k}")
            block = subject_names.index(f"block K={k}")
        except ValueError:
            continue
        row = {}
        for kind in ("test", "train", "clone", "blive"):
            mask = [item == kind for item in kinds]
            if not any(mask):
                continue
            iid_mean = mean_where([pooled[iid]], mask)[0]
            block_mean = mean_where([pooled[block]], mask)[0]
            row[kind] = {
                "iid": iid_mean,
                "block": block_mean,
                "block_minus_iid": block_mean - iid_mean,
            }
        result[f"K={k}"] = row
    return result


def snapshot_path(root, index):
    return os.path.join(root, "snapshots", f"{index:04d}.safetensors")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--layout", default="demo_cook_simple")
    parser.add_argument("--view", type=int, default=2)
    parser.add_argument("--negative-rewards", action="store_true", default=True)
    parser.add_argument("--random-positions", action="store_true", default=True)
    parser.add_argument("--sample-recipe-on-delivery", action="store_true", default=True)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--envs", type=int, default=128)
    parser.add_argument("--episodes", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--blive", default=os.path.join("runs", "matrix", "m2"))
    parser.add_argument("--out", default="")
    parser.add_argument("--skip-retention", action="store_true")
    args = parser.parse_args()
    if not args.out:
        args.out = os.path.join(args.blive, "zsc.json")

    repeats = max((args.episodes + args.envs - 1) // args.envs, 1)
    env = make_env(args)
    network = PaperActorCritic(env.num_actions, args.hidden)
    eval_batch = make_pair_eval(env, network, args.envs, args.hidden)

    subject_rows = default_subjects(args.blive)
    partner_rows = default_partners(args.blive)
    subject_names = [name for name, _ in subject_rows]
    partner_names = [name for name, _, _ in partner_rows]
    partner_kinds = [kind for _, kind, _ in partner_rows]
    print("=== subjects ===", flush=True)
    subjects = load_named(subject_rows)
    print("=== partners ===", flush=True)
    partners = load_named(partner_rows)

    rng = jax.random.PRNGKey(args.seed)
    print(
        f"=== ZSC  episodes={repeats * args.envs}  "
        f"pairs={len(subjects) * len(partners) * 2} ===",
        flush=True,
    )
    zsc_a0, zsc_a1, zsc_pooled, rng = eval_rect(
        eval_batch, subjects, partners, subject_names, partner_names, rng, repeats
    )
    print_table("ZSC pooled (both roles)", subject_names, partner_names, zsc_pooled)
    print_table("ZSC A=agent_0", subject_names, partner_names, zsc_a0)
    print_table("ZSC A=agent_1", subject_names, partner_names, zsc_a1)
    delta = contrasts(subject_names, partner_kinds, zsc_pooled)
    for k, row in delta.items():
        print(f"\nblock − iid  {k}", flush=True)
        for kind, stats in row.items():
            print(
                f"  {kind:<6}  iid {stats['iid']:6.1f}  "
                f"block {stats['block']:6.1f}  "
                f"Δ {stats['block_minus_iid']:+6.1f}",
                flush=True,
            )

    retention = None
    if not args.skip_retention:
        snap_labels = [f"B@{idx}" for idx in RETENTION]
        snap_paths = [(label, snapshot_path(args.blive, idx)) for label, idx in zip(snap_labels, RETENTION)]
        print("=== B_live snapshots ===", flush=True)
        snaps = load_named(snap_paths)
        print(
            f"=== retention  episodes={repeats * args.envs}  "
            f"pairs={len(subjects) * len(snaps) * 2} ===",
            flush=True,
        )
        ret_a0, ret_a1, ret_pooled, rng = eval_rect(
            eval_batch, subjects, snaps, subject_names, snap_labels, rng, repeats
        )
        print_table("retention pooled", subject_names, snap_labels, ret_pooled)
        retention = {
            "snapshots": RETENTION,
            "labels": snap_labels,
            "a0": ret_a0,
            "a1": ret_a1,
            "pooled": ret_pooled,
        }

    summary = {
        "layout": args.layout,
        "episodes_per_pair": repeats * args.envs,
        "subjects": subject_names,
        "partners": partner_names,
        "partner_kind": partner_kinds,
        "zsc_a0": zsc_a0,
        "zsc_a1": zsc_a1,
        "zsc_pooled": zsc_pooled,
        "block_minus_iid": delta,
        "retention": retention,
        "checkpoints": {
            "subjects": [{"label": name, "path": path} for name, path in subject_rows],
            "partners": [
                {"label": name, "kind": kind, "path": path}
                for name, kind, path in partner_rows
            ],
        },
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
