"""Pairwise action JSD/KL of train.py checkpoints on a shared occupancy probe.

Each seed rolls out self-play. Every other policy is then scanned over that
observation sequence (fresh GRU hidden) so we compare pi_i(a | o_0..o_t) to
pi_j(a | o_0..o_t) on the same states. Reported values are mean Jensen-Shannon
divergence in nats (0 = identical, ln 2 ~ 0.693 = disjoint).

Example:
    JAX_PLATFORMS=cpu python eval_jsd.py
"""

import argparse
import glob
import json
import os
import re

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.2")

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


def kl_div(p, q, eps=1e-8):
    p = jnp.clip(p, eps, 1.0)
    q = jnp.clip(q, eps, 1.0)
    p = p / p.sum(axis=-1, keepdims=True)
    q = q / q.sum(axis=-1, keepdims=True)
    return jnp.sum(p * (jnp.log(p) - jnp.log(q)), axis=-1)


def js_div(p, q):
    m = 0.5 * (p + q)
    return 0.5 * kl_div(p, m) + 0.5 * kl_div(q, m)


def bind_fns(env, network, arch: str, num_envs: int, hidden_dim: int, n_steps: int):
    def apply_one(params, hidden, obs, done):
        if arch == "paper":
            hidden, logits, _ = network.apply(params, hidden, obs[None], done[None])
            return hidden, logits[0]
        hidden, logits, _ = network.apply(params, hidden, obs, done)
        return hidden, logits

    @jax.jit
    def collect(params, rng):
        rng, reset_key = jax.random.split(rng)
        obs, env_state = jax.vmap(env.reset)(jax.random.split(reset_key, num_envs))
        h0 = jnp.zeros((num_envs, hidden_dim))
        h1 = jnp.zeros((num_envs, hidden_dim))
        d0 = jnp.zeros((num_envs,), dtype=bool)
        d1 = jnp.zeros((num_envs,), dtype=bool)

        def step_fn(carry, _):
            env_state, obs, h0, h1, d0, d1, rng = carry
            rng, k0, k1, step_key = jax.random.split(rng, 4)
            h0, logits0 = apply_one(params, h0, obs["agent_0"], d0)
            h1, logits1 = apply_one(params, h1, obs["agent_1"], d1)
            actions = {
                "agent_0": jax.random.categorical(k0, logits0),
                "agent_1": jax.random.categorical(k1, logits1),
            }
            next_obs, next_state, _rewards, dones, _info = jax.vmap(env.step)(
                jax.random.split(step_key, num_envs), env_state, actions
            )
            recorded = {
                "obs0": obs["agent_0"],
                "obs1": obs["agent_1"],
                "done0": d0,
                "done1": d1,
                "p0": jax.nn.softmax(logits0),
                "p1": jax.nn.softmax(logits1),
            }
            carry = (
                next_state,
                next_obs,
                h0,
                h1,
                dones["agent_0"],
                dones["agent_1"],
                rng,
            )
            return carry, recorded

        (_, _, _, _, _, _, rng), traj = jax.lax.scan(
            step_fn,
            (env_state, obs, h0, h1, d0, d1, rng),
            None,
            length=n_steps,
        )
        return traj, rng

    @jax.jit
    def logits_on(params, obs, done):
        def step(hidden, inputs):
            step_obs, step_done = inputs
            hidden, logits = apply_one(params, hidden, step_obs, step_done)
            return hidden, jax.nn.softmax(logits)

        hidden = jnp.zeros((obs.shape[1], hidden_dim))
        _, probs = jax.lax.scan(step, hidden, (obs, done))
        return probs

    return collect, logits_on


def mean_metrics(p, q):
    jsd = js_div(p, q)
    kl_pq = kl_div(p, q)
    kl_qp = kl_div(q, p)
    return {
        "jsd": float(jnp.mean(jsd)),
        "kl_pq": float(jnp.mean(kl_pq)),
        "kl_qp": float(jnp.mean(kl_qp)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--glob",
        default="runs/ippo/demo_cook_simple_fixed_seed*/params.safetensors",
    )
    parser.add_argument("--layout", default="demo_cook_simple")
    parser.add_argument("--view", type=int, default=2)
    parser.add_argument("--negative-rewards", action="store_true", default=True)
    parser.add_argument("--random-positions", action="store_true", default=True)
    parser.add_argument("--sample-recipe-on-delivery", action="store_true", default=True)
    parser.add_argument("--arch", choices=["small", "paper"], default="paper")
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--envs", type=int, default=32)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-seed", type=int, default=7)
    parser.add_argument("--out", default="runs/ippo/jsd_matrix.json")
    args = parser.parse_args()

    paths = sorted(glob.glob(args.glob), key=_seed_sort_key)
    kept = []
    for path in paths:
        match = re.search(r"seed(\d+)", path)
        if match and int(match.group(1)) > args.max_seed:
            continue
        kept.append(path)
    paths = kept
    if not paths:
        raise SystemExit("no checkpoints matched")

    env = make_env(args)
    network_cls = PaperActorCritic if args.arch == "paper" else ActorCritic
    network = network_cls(env.num_actions, args.hidden)
    collect, logits_on = bind_fns(
        env, network, args.arch, args.envs, args.hidden, args.steps
    )

    labels = [_label_from(p) for p in paths]
    loaded = [load_params(p) for p in paths]
    n = len(loaded)
    print(
        f"backend={jax.default_backend()}  seeds={labels}  "
        f"probe={args.envs} envs x {args.steps} steps",
        flush=True,
    )

    rng = jax.random.PRNGKey(args.seed)
    trajs = []
    for i, params in enumerate(loaded):
        traj, rng = collect(params, rng)
        traj = jax.tree.map(lambda x: jax.device_get(x), traj)
        trajs.append(traj)
        print(f"collected occupancy {labels[i]}", flush=True)

    probs = []
    for i, params in enumerate(loaded):
        row = []
        for occ in trajs:
            p0 = logits_on(params, occ["obs0"], occ["done0"])
            p1 = logits_on(params, occ["obs1"], occ["done1"])
            row.append(
                {
                    "p0": jax.device_get(p0),
                    "p1": jax.device_get(p1),
                }
            )
        probs.append(row)
        print(f"scored policy {labels[i]} on all occupancies", flush=True)

    jsd0 = [[0.0] * n for _ in range(n)]
    jsd1 = [[0.0] * n for _ in range(n)]
    jsd_mean = [[0.0] * n for _ in range(n)]
    kl_sym = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            # Compare on occupancy i (self-play of i) using stored pi_i and scanned pi_j.
            m0 = mean_metrics(trajs[i]["p0"], probs[j][i]["p0"])
            m1 = mean_metrics(trajs[i]["p1"], probs[j][i]["p1"])
            jsd0[i][j] = m0["jsd"]
            jsd1[i][j] = m1["jsd"]
            jsd_mean[i][j] = 0.5 * (m0["jsd"] + m1["jsd"])
            kl_sym[i][j] = 0.25 * (
                m0["kl_pq"] + m0["kl_qp"] + m1["kl_pq"] + m1["kl_qp"]
            )

    def print_mat(title, mat):
        print(f"\n{title}")
        print("          " + "".join(f"{lbl:>10}" for lbl in labels))
        for i, lbl in enumerate(labels):
            print(f"{lbl:<10}" + "".join(f"{mat[i][j]:10.3f}" for j in range(n)))

    print_mat("JSD signaller (agent_0 occupancy of row seed)", jsd0)
    print_mat("JSD receiver (agent_1 occupancy of row seed)", jsd1)
    print_mat("JSD mean (nats; 0=same, 0.693=disjoint)", jsd_mean)
    print_mat("symmetric KL mean (nats)", kl_sym)

    off = [jsd_mean[i][j] for i in range(n) for j in range(n) if i != j]
    print(f"\nmean off-diagonal JSD {sum(off) / len(off):.3f}")

    summary = {
        "layout": args.layout,
        "backend": jax.default_backend(),
        "labels": labels,
        "envs": args.envs,
        "steps": args.steps,
        "jsd_signaller": jsd0,
        "jsd_receiver": jsd1,
        "jsd_mean": jsd_mean,
        "kl_sym": kl_sym,
        "off_diagonal_jsd_mean": sum(off) / len(off),
        "note": "JSD in nats. ln(2)~0.693 is the max for two disjoint distributions.",
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
