"""Probe whether B_live collapsed onto one pool partner.

Cross-plays B snapshots vs seed0 and seed5 (the M=2 pool). If XP vs one
stays dead while the other climbs, the tape is one dialect, not M=2.

    uv run python -u eval_collapse.py
"""

from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.5")

import jax

from eval_zsc import (
    RETENTION,
    eval_rect,
    load_named,
    make_env,
    make_pair_eval,
    print_table,
    snapshot_path,
)
from train import PaperActorCritic

PROBES = [
    ("seed0", os.path.join("runs", "ippo", "demo_cook_simple_fixed_seed0", "params.safetensors")),
    ("seed5", os.path.join("runs", "ippo", "demo_cook_simple_fixed_seed5", "params.safetensors")),
]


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
    parser.add_argument("--out", default=os.path.join("runs", "matrix", "m2", "collapse.json"))
    args = parser.parse_args()

    repeats = max((args.episodes + args.envs - 1) // args.envs, 1)
    env = make_env(args)
    network = PaperActorCritic(env.num_actions, args.hidden)
    eval_batch = make_pair_eval(env, network, args.envs, args.hidden)

    snap_labels = [f"B@{idx}" for idx in RETENTION]
    snap_paths = [(label, snapshot_path(args.blive, idx)) for label, idx in zip(snap_labels, RETENTION)]
    print("=== B_live snapshots ===", flush=True)
    snaps = load_named(snap_paths)
    print("=== pool probes ===", flush=True)
    probes = load_named(PROBES)
    probe_names = [name for name, _ in PROBES]

    rng = jax.random.PRNGKey(args.seed)
    print(
        f"=== collapse  episodes={repeats * args.envs}  "
        f"pairs={len(snaps) * len(probes) * 2} ===",
        flush=True,
    )
    a0, a1, pooled, rng = eval_rect(
        eval_batch, snaps, probes, snap_labels, probe_names, rng, repeats
    )
    print_table("B_live vs pool (pooled roles)", snap_labels, probe_names, pooled)
    print_table("B as agent_0", snap_labels, probe_names, a0)
    print_table("B as agent_1", snap_labels, probe_names, a1)

    seed0 = [row[0] for row in pooled]
    seed5 = [row[1] for row in pooled]
    collapsed = seed5[-1] - seed0[-1] > 80 and seed0[-1] < 40
    print(
        f"\nlate B vs seed0 {seed0[-1]:.1f}  vs seed5 {seed5[-1]:.1f}  "
        f"{'COLLAPSE onto seed5' if collapsed else 'both partners still in play'}",
        flush=True,
    )

    summary = {
        "layout": args.layout,
        "blive": args.blive,
        "episodes_per_pair": repeats * args.envs,
        "snapshots": RETENTION,
        "probes": probe_names,
        "a0": a0,
        "a1": a1,
        "pooled": pooled,
        "late_vs_seed0": seed0[-1],
        "late_vs_seed5": seed5[-1],
        "collapsed_onto_seed5": collapsed,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
