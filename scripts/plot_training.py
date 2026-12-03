"""Plot the interrupted IPPO run and keep a copy of its log."""

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt

RUN = Path("runs/ippo/cramped_room_v2_seed0")
SOURCE = RUN / "log.jsonl"
STOPPED = RUN / "log_stopped.jsonl"


def main() -> None:
    if not STOPPED.exists():
        shutil.copy(SOURCE, STOPPED)
    rows = [json.loads(line) for line in SOURCE.read_text(encoding="utf-8").splitlines() if line.strip()]
    waves = [row for row in rows if row["episodes"] > 0]
    steps = [row["timesteps"] / 1e6 for row in waves]
    score = [row["completed_score"] for row in waves]
    entropy = [row["entropy"] for row in waves]
    shaped = [row["shaped"] for row in waves]

    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    axes[0].plot(steps, score, color="#1f4b99", linewidth=1.8)
    axes[0].set_ylabel("Sparse return")
    axes[0].set_title("Episode return (20 points per correct soup)")
    axes[1].plot(steps, entropy, color="#9a3412", linewidth=1.8)
    axes[1].set_ylabel("Policy entropy")
    axes[1].set_title("Action entropy")
    axes[2].plot(steps, shaped, color="#3f6212", linewidth=1.8)
    axes[2].set_ylabel("Shaped reward per step")
    axes[2].set_title("Shaped reward")
    axes[2].set_xlabel("Environment steps (millions)")
    for axis in axes:
        axis.grid(True, linewidth=0.4, alpha=0.4)
    fig.tight_layout()
    figure_path = RUN / "training_curves.png"
    fig.savefig(figure_path, dpi=140)
    print(f"wrote {figure_path}")
    print(f"waves {len(waves)} last_score {score[-1]:.1f} last_steps {steps[-1]:.3f}")

    keep = 32
    picked = [round(i * (len(waves) - 1) / (keep - 1)) for i in range(keep)]
    compact = {
        "steps_m": [round(steps[i], 3) for i in picked],
        "score": [round(score[i], 1) for i in picked],
        "entropy": [round(entropy[i], 3) for i in picked],
        "shaped": [round(shaped[i], 4) for i in picked],
        "final_score": round(score[-1], 1),
        "final_steps": rows[-1]["timesteps"],
        "final_entropy": round(entropy[-1], 3),
        "final_shaped": round(shaped[-1], 4),
        "updates": rows[-1]["update"],
        "steps_per_s": round(rows[-1]["steps_per_s"], 0),
    }
    (RUN / "curves.json").write_text(json.dumps(compact), encoding="utf-8")
    print(json.dumps(compact))


if __name__ == "__main__":
    main()
