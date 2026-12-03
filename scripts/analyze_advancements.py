"""Detect sparse-return jumps and plateau groups in fixed-seed partner runs."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path("runs/ippo")
SEEDS = range(7)
THRESHOLDS = [10, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200]


def load_waves(seed: int):
    path = ROOT / f"demo_cook_simple_fixed_seed{seed}" / "log.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    waves = [row for row in rows if row.get("episodes", 0) > 0]
    return rows, waves


def smooth(values, radius=5):
    out = []
    for i, _ in enumerate(values):
        lo = max(0, i - radius)
        hi = min(len(values), i + radius + 1)
        out.append(sum(values[lo:hi]) / (hi - lo))
    return out


def time_to_threshold(waves, threshold):
    scores = [row["completed_score"] for row in waves]
    for i in range(len(scores) - 2):
        mean = (scores[i] + scores[i + 1] + scores[i + 2]) / 3
        if mean >= threshold:
            return waves[i]["timesteps"] / 1e6
    return None


def detect_jumps(waves, min_rise=18, window=8):
    scores = [row["completed_score"] for row in waves]
    steps = [row["timesteps"] / 1e6 for row in waves]
    sm = smooth(scores, 5)
    jumps = []
    i = window
    while i < len(sm) - window:
        before = sum(sm[i - window : i]) / window
        after = sum(sm[i : i + window]) / window
        rise = after - before
        if rise >= min_rise:
            best_i, best_r = i, rise
            j = i + 1
            while j < len(sm) - window:
                nxt = sum(sm[j : j + window]) / window - sum(sm[j - window : j]) / window
                if nxt > best_r:
                    best_i, best_r = j, nxt
                    j += 1
                elif nxt < rise * 0.5:
                    break
                else:
                    j += 1
            row = waves[best_i]
            jumps.append(
                {
                    "t_m": steps[best_i],
                    "before": sum(sm[best_i - window : best_i]) / window,
                    "after": sum(sm[best_i : best_i + window]) / window,
                    "rise": best_r,
                    "entropy": row["entropy"],
                    "shaped": row["shaped"],
                    "anneal": row["anneal"],
                    "soups_before": (sum(sm[best_i - window : best_i]) / window) / 20,
                    "soups_after": (sum(sm[best_i : best_i + window]) / window) / 20,
                }
            )
            i = j + 4
        else:
            i += 1
    return jumps, sm


def downsample(xs, ys, n=80):
    if len(xs) <= n:
        return xs, ys
    step = (len(xs) - 1) / (n - 1)
    idx = sorted({round(i * step) for i in range(n)})
    if idx[-1] != len(xs) - 1:
        idx.append(len(xs) - 1)
    return [xs[i] for i in idx], [ys[i] for i in idx]


def main():
    payload = {"seeds": {}, "jumps": {}, "thresholds": THRESHOLDS}

    print("=== time to threshold (M steps) ===")
    header = f"{'seed':>4} " + " ".join(f"{t:>6}" for t in THRESHOLDS) + "  final  soups"
    print(header)
    for seed in SEEDS:
        rows, waves = load_waves(seed)
        scores = [row["completed_score"] for row in waves]
        ents = [row["entropy"] for row in waves]
        shaped = [row["shaped"] for row in waves]
        anneal = [row["anneal"] for row in waves]
        steps = [row["timesteps"] / 1e6 for row in waves]
        times = [time_to_threshold(waves, t) for t in THRESHOLDS]
        last = scores[-1]
        cells = [f"{h:6.1f}" if h is not None else "     -" for h in times]
        print(f"{seed:>4} " + " ".join(cells) + f"  {last:6.1f}  {last/20:5.2f}")

        jumps, sm = detect_jumps(waves)
        print(f"  jumps:")
        for jump in jumps:
            print(
                f"    t={jump['t_m']:5.1f}M  {jump['before']:6.1f} -> {jump['after']:6.1f}"
                f"  +{jump['rise']:5.1f}  soups {jump['soups_before']:.1f}->{jump['soups_after']:.1f}"
                f"  ent={jump['entropy']:.3f}  shaped={jump['shaped']:.3f}  anneal={jump['anneal']:.2f}"
            )
        if not jumps:
            print("    (none >= 18)")
        print(f"  final ent={ents[-1]:.3f}  shaped={shaped[-1]:.3f}")

        xs, ys = downsample(steps, scores, 90)
        _, sm_ds = downsample(steps, sm, 90)
        _, ent_ds = downsample(steps, ents, 90)
        _, sh_ds = downsample(steps, shaped, 90)
        payload["seeds"][str(seed)] = {
            "final": last,
            "soups": last / 20,
            "entropy": ents[-1],
            "shaped": shaped[-1],
            "updates": waves[-1]["update"],
            "xs": xs,
            "scores": ys,
            "smooth": sm_ds,
            "entropy_s": ent_ds,
            "shaped_s": sh_ds,
            "times": times,
        }
        payload["jumps"][str(seed)] = jumps

    out = Path("runs/ippo/advancement_curves.json")
    out.write_text(json.dumps(payload), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
