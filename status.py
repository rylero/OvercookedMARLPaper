"""Print the latest protocol training logs.

    python status.py
    python status.py --watch
"""

import argparse
import json
import os
import time


def find_logs(root):
    found = []
    for dirpath, _, filenames in os.walk(root):
        if "log.jsonl" in filenames:
            found.append(dirpath)
    found.sort(key=lambda path: os.path.getmtime(os.path.join(path, "log.jsonl")), reverse=True)
    return found


def read_last(path):
    last = ""
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                last = line
    return json.loads(last) if last else None


def format_duration(seconds):
    seconds = max(int(seconds), 0)
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes}m"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def load_meta(run_dir):
    path = os.path.join(run_dir, "meta.json")
    if not os.path.exists(path):
        return {}
    return json.loads(open(path, encoding="utf-8").read())


def describe(run_dir):
    log_path = os.path.join(run_dir, "log.jsonl")
    row = read_last(log_path)
    if row is None or "timesteps" not in row:
        return f"{run_dir}  log has no timestep row"
    meta = load_meta(run_dir)
    done = row["timesteps"]
    rate = row.get("steps_per_s") or 0.0
    age = time.time() - os.path.getmtime(log_path)
    fresh = "running" if age < 120 else f"last write {format_duration(age)} ago"
    score = row.get("score", row.get("completed_score", 0.0))
    wave = ""
    if row.get("episodes", 0) > 0 and "completed_score" in row:
        wave = f"  wave {row['completed_score']:.1f}"
    target = meta.get("timesteps")
    if meta.get("family") == "matrix" or meta.get("phase") in ("blive", "subject"):
        shown_update = row["update"]
        total_updates = meta.get("num_updates")
        if meta.get("phase") == "blive":
            pool = meta.get("pool") or []
            name = f"B_live M={len(pool)} seed={meta.get('seed')}"
        else:
            name = f"A {meta.get('schedule')} K={meta.get('k')} seed={meta.get('seed')}"
        phase = f"  {meta.get('phase')}"
    elif "k" in meta:
        shown_update = row["update"] + 1
        total_updates = max(target // (meta["envs"] * meta["steps"]), 1)
        name = f"k={meta['k']} seed={meta['seed']}"
        phase = f"  phase {row['phase']}"
    else:
        shown_update = row["update"]
        total_updates = meta.get("num_updates")
        name = meta.get("layout", os.path.basename(run_dir))
        if meta.get("tag"):
            name = f"{name} {meta['tag']}"
        if "seed" in meta:
            name = f"{name} seed={meta['seed']}"
        phase = ""
    update_text = f"{shown_update}/{total_updates}" if total_updates else str(shown_update)
    progress = f"  {100 * done / target:.0f}%" if target else ""
    eta = ""
    if target and rate:
        eta = f"  about {format_duration((target - done) / rate)} left"
    return (
        f"{name}  update {update_text}{progress}{phase}  "
        f"score {score:.1f}{wave}  entropy {row['entropy']:.3f}  "
        f"{rate:.0f} steps/s{eta}  {fresh}\n"
        f"  {log_path}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=os.path.join("runs", "ippo"))
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=float, default=10)
    args = parser.parse_args()
    while True:
        runs = find_logs(args.root)
        if not runs:
            print(f"no logs under {args.root}", flush=True)
        else:
            print("\n".join(describe(run) for run in runs), flush=True)
        if not args.watch:
            return
        time.sleep(args.interval)
        print(flush=True)


if __name__ == "__main__":
    main()
