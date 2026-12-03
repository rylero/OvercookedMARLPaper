"""Write a self-contained HTML dashboard from protocol training logs.

    python dashboard.py
    python dashboard.py --watch --open
"""

from __future__ import annotations

import argparse
import html
import json
import math
import os
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from status import find_logs, format_duration, load_meta

CHART_COLORS = ["#6ea8fe", "#3dd68c", "#e0b85a", "#c792ea", "#ff7b72", "#79c0ff"]
GRID = "#3a3832"
MUTED = "#9a968c"
RUNNING_AGE = 120
MAX_POINTS = 96
COMPETENCE = 200.0


def read_rows(path):
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def downsample(values, limit=MAX_POINTS):
    if len(values) <= limit:
        return values
    step = (len(values) - 1) / (limit - 1)
    picked = sorted({round(index * step) for index in range(limit)})
    if picked[-1] != len(values) - 1:
        picked.append(len(values) - 1)
    return [values[index] for index in picked]


def is_matrix(meta):
    return meta.get("family") == "matrix" or meta.get("phase") in ("blive", "subject")


def is_protocol_k(meta):
    return "k" in meta and not is_matrix(meta)


def run_name(meta, run_dir):
    if is_matrix(meta):
        if meta.get("phase") == "blive":
            pool = meta.get("pool") or []
            return f"B_live  M={len(pool)} {{{','.join(str(s) for s in pool)}}}"
        schedule = meta.get("schedule", "subject")
        return f"A  {schedule} K={meta.get('k', '?')}"
    if is_protocol_k(meta):
        return f"k={meta['k']} seed={meta['seed']}"
    name = meta.get("layout") or os.path.basename(run_dir)
    if meta.get("tag"):
        name = f"{name} {meta['tag']}"
    if "seed" in meta:
        name = f"{name} seed={meta['seed']}"
    return name


def load_run(run_dir):
    log_path = os.path.join(run_dir, "log.jsonl")
    rows = read_rows(log_path)
    if not rows:
        return None
    last = rows[-1]
    if "timesteps" not in last:
        return None
    meta = load_meta(run_dir)
    target = meta.get("timesteps")
    total_updates = meta.get("num_updates")
    if is_protocol_k(meta) and target:
        total_updates = max(target // (meta["envs"] * meta["steps"]), 1)
        shown_update = last["update"] + 1
    else:
        shown_update = last["update"]
    done = last["timesteps"]
    rate = last.get("steps_per_s") or 0.0
    age = time.time() - os.path.getmtime(log_path)
    finished = bool(target and done >= target) or bool(
        total_updates and shown_update >= total_updates
    )
    if age < RUNNING_AGE:
        status = "running"
    elif finished:
        status = "done"
    else:
        status = "stale"
    waves = [row for row in rows if row.get("episodes", 0) > 0]
    series = downsample(rows)
    wave_series = downsample(waves) if waves else []
    progress = (done / target) if target else 0.0
    eta = (target - done) / rate if target and rate and not finished else 0.0
    return {
        "id": os.path.basename(run_dir),
        "dir": run_dir.replace("\\", "/"),
        "name": run_name(meta, run_dir),
        "layout": meta.get("layout"),
        "tag": meta.get("tag"),
        "family": "matrix" if is_matrix(meta) else (meta.get("tag") or meta.get("family") or "ippo"),
        "phase": meta.get("phase"),
        "schedule": meta.get("schedule"),
        "k": meta.get("k"),
        "pool": meta.get("pool") or [],
        "score_agent0": last.get("score_agent0"),
        "score_agent1": last.get("score_agent1"),
        "status": status,
        "age": age,
        "score": last.get("score", last.get("completed_score", 0.0)),
        "wave": waves[-1]["completed_score"] if waves else last.get("completed_score", 0.0),
        "entropy": last.get("entropy", 0.0),
        "rate": rate,
        "update": shown_update,
        "total_updates": total_updates,
        "timesteps": done,
        "target": target,
        "progress": progress,
        "eta": eta,
        "xs": [row["timesteps"] / 1e6 for row in series],
        "scores": [row.get("score", 0.0) for row in series],
        "entropies": [row.get("entropy", 0.0) for row in series],
        "wave_xs": [row["timesteps"] / 1e6 for row in wave_series],
        "waves": [row["completed_score"] for row in wave_series],
    }


def find_named_json(root, filename):
    candidates = [
        os.path.join(root, filename),
        os.path.join(root, "ippo", filename),
        os.path.join(root, "matrix", "m2_bal", filename),
        os.path.join(root, "matrix", "m2", filename),
        os.path.join(root, "matrix", filename),
        os.path.join("runs", "ippo", filename),
        os.path.join("runs", "matrix", "m2_bal", filename),
        os.path.join("runs", "matrix", "m2", filename),
    ]
    seen = set()
    newest = None
    newest_mtime = -1.0
    for path in candidates:
        path = os.path.normpath(path)
        if path in seen or not os.path.exists(path):
            continue
        seen.add(path)
        mtime = os.path.getmtime(path)
        if mtime > newest_mtime:
            newest_mtime = mtime
            newest = path
    if newest is None:
        return None
    data = json.loads(open(newest, encoding="utf-8").read())
    data["age"] = time.time() - newest_mtime
    data["path"] = newest.replace("\\", "/")
    return data


def load_xp(root):
    return find_named_json(root, "xp_matrix.json")


def load_jsd(root):
    return find_named_json(root, "jsd_matrix.json")


def load_zsc(root):
    return find_named_json(root, "zsc.json")


def collect_runs(root, tag=None, layout=None, all_runs=False, family=None):
    runs = []
    for run_dir in find_logs(root):
        run = load_run(run_dir)
        if run:
            runs.append(run)
    hidden = 0
    if not all_runs and runs:
        source = next((run for run in runs if run["status"] == "running"), None)
        if source is None:
            source = min(runs, key=lambda run: run["age"])
        if family is None:
            family = source.get("family")
            if tag is None:
                tag = source.get("tag")
            if layout is None:
                layout = source.get("layout")
        matched = [
            run
            for run in runs
            if (family is None or run.get("family") == family)
            and (layout is None or run.get("layout") == layout)
            and (tag is None or run.get("tag") == tag)
        ]
        hidden = len(runs) - len(matched)
        runs = matched
    order = {"running": 0, "stale": 1, "done": 2}
    runs.sort(key=lambda run: (order[run["status"]], -run["timesteps"]))
    for index, run in enumerate(runs):
        run["color"] = CHART_COLORS[index % len(CHART_COLORS)]
    return runs, hidden, tag, layout, family


def polyline(xs, ys, x0, y0, width, height, xmin, xmax, ymin, ymax):
    span_x = max(xmax - xmin, 1e-6)
    span_y = max(ymax - ymin, 1e-6)

    def sx(value):
        return x0 + (value - xmin) / span_x * width

    def sy(value):
        return y0 + height - (value - ymin) / span_y * height

    return " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(xs, ys))


def nice_max(values, floor=0.0):
    peak = max(list(values) + [floor])
    padded = max(peak * 1.12, 0.1)
    if padded <= 2.5:
        return math.ceil(padded * 4) / 4
    if padded <= 10:
        return float(math.ceil(padded))
    if padded <= 100:
        return float(math.ceil(padded / 10) * 10)
    return float(math.ceil(padded / 20) * 20)


def line_chart(series, height, ylabel, y_ref=None, y_min=0.0):
    width = 680
    left, right, top, bottom = 42, 16, 14, 28
    plot_w = width - left - right
    plot_h = height - top - bottom
    xs = [x for run in series for x in run["xs"]]
    ys = [y for run in series for y in run["ys"]]
    if y_ref is not None:
        ys.append(y_ref)
    xmax = max(xs) * 1.02 if xs else 1.0
    ymax = nice_max(ys)
    ticks = 4
    grid = []
    labels = []
    for index in range(ticks + 1):
        frac = index / ticks
        y = top + plot_h * (1 - frac)
        value = y_min + (ymax - y_min) * frac
        grid.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{width - right}" y2="{y:.1f}" '
            f'stroke="{GRID}" stroke-width="1"/>'
        )
        labels.append(
            f'<text x="{left - 6}" y="{y + 3:.1f}" fill="{MUTED}" text-anchor="end">'
            f"{html.escape(fmt_tick(value))}</text>"
        )
    for index in range(5):
        frac = index / 4
        x = left + plot_w * frac
        value = xmax * frac
        grid.append(
            f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + plot_h}" '
            f'stroke="{GRID}" stroke-width="1"/>'
        )
        labels.append(
            f'<text x="{x:.1f}" y="{height - 8}" fill="{MUTED}" text-anchor="middle">'
            f"{value:.0f}M</text>"
        )
    paths = []
    if y_ref is not None:
        y = top + plot_h - (y_ref - y_min) / max(ymax - y_min, 1e-6) * plot_h
        paths.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{width - right}" y2="{y:.1f}" '
            f'stroke="{MUTED}" stroke-dasharray="4 4" stroke-width="1"/>'
        )
        paths.append(
            f'<text x="{width - right}" y="{y - 4:.1f}" fill="{MUTED}" '
            f'text-anchor="end">{y_ref:.0f}</text>'
        )
    for run in series:
        if len(run["xs"]) < 2:
            continue
        points = polyline(
            run["xs"], run["ys"], left, top, plot_w, plot_h, 0.0, xmax, y_min, ymax
        )
        paths.append(
            f'<polyline fill="none" stroke="{run["color"]}" stroke-width="2" '
            f'stroke-linejoin="round" stroke-linecap="round" points="{points}"/>'
        )
    legend = "".join(
        f'<span class="swatch"><i style="background:{run["color"]}"></i>'
        f'{html.escape(run["name"])}</span>'
        for run in series
    )
    return f"""
<div class="panel">
  <div class="panel-h">{html.escape(ylabel)}</div>
  <svg viewBox="0 0 {width} {height}" width="100%" height="{height}" role="img">
    {"".join(grid)}{"".join(paths)}{"".join(labels)}
  </svg>
  <div class="legend">{legend}</div>
</div>
"""


def fmt_tick(value):
    if abs(value) >= 100:
        return f"{value:.0f}"
    if abs(value) >= 10:
        return f"{value:.0f}"
    return f"{value:.1f}"


def sparkline(xs, ys, color):
    if len(xs) < 2:
        return ""
    ymin = min(ys)
    ymax = max(ys)
    if ymax - ymin < 1e-6:
        ymax = ymin + 1
    points = polyline(xs, ys, 1, 2, 118, 28, xs[0], xs[-1], ymin, ymax)
    return (
        f'<svg class="spark" viewBox="0 0 120 32" width="120" height="32">'
        f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{points}"/>'
        f"</svg>"
    )


def heat_table(labels, matrix, title, footnote, digits=1, zero_is_best=False):
    return rect_heat_table(labels, labels, matrix, title, footnote, digits, zero_is_best)


def rect_heat_table(
    row_labels, col_labels, matrix, title, footnote, digits=1, zero_is_best=False
):
    if not row_labels or not col_labels or not matrix:
        return ""
    cells = [value for row in matrix for value in row]
    lo, hi = min(cells), max(cells)
    span = max(hi - lo, 1e-6)
    head = "".join(f"<th>{html.escape(str(label))}</th>" for label in col_labels)
    body = []
    for row_label, row in zip(row_labels, matrix):
        tds = []
        for value in row:
            t = (value - lo) / span
            if zero_is_best:
                t = 1.0 - t
            bg = f"color-mix(in srgb, {CHART_COLORS[0]} {t * 70:.0f}%, var(--secondary))"
            shown = f"{value:.{digits}f}"
            tds.append(f'<td style="background:{bg}">{shown}</td>')
        body.append(f"<tr><th>{html.escape(str(row_label))}</th>{''.join(tds)}</tr>")
    return f"""
<div class="panel">
  <div class="panel-h">{html.escape(title)}</div>
  <div class="table-wrap">
    <table>
      <thead><tr><th></th>{head}</tr></thead>
      <tbody>{"".join(body)}</tbody>
    </table>
  </div>
  <div class="muted">{footnote}</div>
</div>
"""


def xp_table(xp):
    if not xp:
        return ""
    age = format_duration(xp["age"])
    footnote = (
        f"row agent_0 · col agent_1 · {age} ago · "
        f"SP {xp.get('sp_mean', 0):.1f} · XP {xp.get('xp_mean', 0):.1f} · "
        f"norm XP {xp.get('norm_xp_mean', 0):.3f}"
    )
    return heat_table(
        xp.get("labels") or [],
        xp.get("matrix_row_agent0_col_agent1") or [],
        "Role-split SP / XP",
        footnote,
        digits=1,
    )


def jsd_table(jsd):
    if not jsd:
        return ""
    age = format_duration(jsd["age"])
    off = jsd.get("off_diagonal_jsd_mean", 0.0)
    footnote = (
        f"nats · 0 = same policy · ln2≈0.693 disjoint · "
        f"off-diagonal mean {off:.3f} · {age} ago"
    )
    return heat_table(
        jsd.get("labels") or [],
        jsd.get("jsd_mean") or [],
        "Action JSD",
        footnote,
        digits=3,
        zero_is_best=True,
    )


def zsc_delta_line(zsc):
    delta = zsc.get("block_minus_iid") or {}
    bits = []
    for k, row in delta.items():
        test = (row or {}).get("test") or {}
        if "block_minus_iid" not in test:
            continue
        bits.append(
            f"{k} P_test Δ {test['block_minus_iid']:+.1f} "
            f"(iid {test['iid']:.1f} · block {test['block']:.1f})"
        )
    return " · ".join(bits)


def zsc_tables(zsc):
    if not zsc:
        return ""
    age = format_duration(zsc["age"])
    kinds = zsc.get("partner_kind") or []
    partners = zsc.get("partners") or []
    labeled = [
        f"{name}" + (f" [{kind}]" if kind and kind != name else "")
        for name, kind in zip(partners, kinds or [""] * len(partners))
    ]
    if len(labeled) != len(partners):
        labeled = partners
    delta = zsc_delta_line(zsc)
    footnote = (
        f"sparse return · both roles · {zsc.get('episodes_per_pair', 0)} eps · "
        f"{age} ago"
        + (f" · {delta}" if delta else "")
    )
    parts = [
        rect_heat_table(
            zsc.get("subjects") or [],
            labeled or partners,
            zsc.get("zsc_pooled") or [],
            "Held-out ZSC",
            footnote,
            digits=1,
        )
    ]
    retention = zsc.get("retention") or {}
    if retention.get("pooled"):
        parts.append(
            rect_heat_table(
                zsc.get("subjects") or [],
                retention.get("labels") or [],
                retention.get("pooled") or [],
                "A vs B_live snapshots",
                "retention · both roles · early snaps test forgetting",
                digits=1,
            )
        )
    return "".join(parts)


def cell_inner(run):
    if run is None:
        return '<div class="muted">queued</div>'
    pct = 100 * run["progress"]
    role = ""
    if run.get("score_agent0") is not None:
        role = (
            f'<div class="muted">a0 {run["score_agent0"]:.0f} · '
            f'a1 {run["score_agent1"]:.0f}</div>'
        )
    return (
        f'<div class="cell-score">{run["score"]:.1f}</div>'
        f'<div class="muted">{run["status"]} · {pct:.0f}%</div>'
        f"{role}"
    )


def cell_html(run):
    if run is None:
        return '<td class="empty">' + cell_inner(run) + "</td>"
    return f'<td class="{run["status"]}">{cell_inner(run)}</td>'


def matrix_table(runs):
    by_key = {}
    for run in runs:
        if run.get("phase") == "blive":
            by_key["blive"] = run
        elif run.get("schedule") in ("block", "iid") and run.get("k") is not None:
            by_key[(run["schedule"], int(run["k"]))] = run
    ks = sorted(
        {
            int(run["k"])
            for run in runs
            if run.get("phase") == "subject" and run.get("k") is not None
        }
        or {1, 32}
    )
    pool = next((run.get("pool") for run in runs if run.get("pool")), [0, 5])
    pool_txt = "{" + ",".join(str(s) for s in pool) + "}"
    head = "".join(f"<th>K={k}</th>" for k in ks)
    iid_row = "".join(cell_html(by_key.get(("iid", k))) for k in ks)
    block_row = "".join(cell_html(by_key.get(("block", k))) for k in ks)
    blive = by_key.get("blive")
    cls = blive["status"] if blive else "empty"
    return f"""
<div class="panel">
  <div class="panel-h">M=2 {html.escape(pool_txt)}  K-curve</div>
  <div class="table-wrap">
    <table class="grid">
      <thead><tr><th></th>{head}</tr></thead>
      <tbody>
        <tr><th>i.i.d. over S<sub>K</sub></th>{iid_row}</tr>
        <tr><th>block K</th>{block_row}</tr>
        <tr><th>B_live</th><td class="{cls}" colspan="{max(len(ks), 1)}">{cell_inner(blive)}</td></tr>
      </tbody>
    </table>
  </div>
  <div class="muted">Same snapshot set S<sub>K</sub> for each paired i.i.d. / block cell. Score is sparse team return.</div>
</div>
"""


def runs_table(runs):
    if not runs:
        return ""
    rows = []
    for run in runs:
        pct = 100 * run["progress"]
        update_text = (
            f"{run['update']}/{run['total_updates']}"
            if run["total_updates"]
            else str(run["update"])
        )
        eta = (
            f"~{format_duration(run['eta'])}"
            if run["status"] == "running" and run["eta"]
            else format_duration(run["age"])
        )
        spark = sparkline(run["xs"], run["scores"], run["color"])
        rows.append(
            f"""
<tr class="{run['status']}">
  <th>
    <span class="swatch"><i style="background:{run['color']}"></i>{html.escape(run['name'])}</span>
    <div class="muted">{html.escape(run['id'])}</div>
  </th>
  <td><span class="pill {run['status']}">{run['status']}</span></td>
  <td>{run['score']:.1f}</td>
  <td>{run['wave']:.1f}</td>
  <td>{run['entropy']:.2f}</td>
  <td>{pct:.0f}%</td>
  <td>{html.escape(str(update_text))}</td>
  <td>{run['rate'] / 1000:.1f}k/s</td>
  <td>{html.escape(eta)}</td>
  <td>{spark}</td>
</tr>
"""
        )
    return f"""
<div class="panel">
  <div class="panel-h">Runs</div>
  <div class="table-wrap">
    <table class="runs">
      <thead>
        <tr>
          <th>run</th><th>status</th><th>score</th><th>wave</th><th>H</th>
          <th>done</th><th>update</th><th>rate</th><th>eta</th><th></th>
        </tr>
      </thead>
      <tbody>{"".join(rows)}</tbody>
    </table>
  </div>
</div>
"""


def render_html(root, refresh=8, tag=None, layout=None, all_runs=False, family=None):
    runs, hidden, tag, layout, family = collect_runs(
        root, tag=tag, layout=layout, all_runs=all_runs, family=family
    )
    xp = load_xp(root)
    jsd = load_jsd(root)
    zsc = load_zsc(root)
    now = time.strftime("%H:%M:%S")
    refresh_secs = max(int(refresh), 1)
    running = sum(run["status"] == "running" for run in runs)
    focus = " · ".join(part for part in (family, layout, tag) if part)
    extra = f" · {hidden} older hidden" if hidden else ""
    shown = focus or "all"
    matrix_dir = os.path.join(root, "matrix") if os.path.basename(os.path.normpath(root)) != "matrix" else root
    show_matrix = (
        family == "matrix"
        or any(run.get("family") == "matrix" for run in runs)
        or os.path.isdir(matrix_dir)
    )
    cards = []
    for run in runs:
        pct = 100 * run["progress"]
        update_text = (
            f"{run['update']}/{run['total_updates']}"
            if run["total_updates"]
            else str(run["update"])
        )
        eta = (
            f"~{format_duration(run['eta'])} left"
            if run["status"] == "running" and run["eta"]
            else format_duration(run["age"]) + " ago"
            if run["status"] != "running"
            else "warming up"
        )
        cards.append(
            f"""
<div class="card {run['status']}">
  <div class="card-top">
    <div>
      <div class="name">{html.escape(run['name'])}</div>
      <div class="muted">{html.escape(run['id'])}</div>
    </div>
    <span class="pill {run['status']}">{run['status']}</span>
  </div>
  <div class="bar"><i style="width:{min(pct, 100):.1f}%;background:{run['color']}"></i></div>
  <div class="metrics">
    <span><b>{run['score']:.1f}</b> score</span>
    <span><b>{run['wave']:.1f}</b> wave</span>
    <span><b>{run['entropy']:.2f}</b> H</span>
    <span><b>{run['rate'] / 1000:.1f}k</b>/s</span>
  </div>
  <div class="card-foot">
    <span>{pct:.0f}% · update {html.escape(str(update_text))} · {html.escape(eta)}</span>
    {sparkline(run["xs"], run["scores"], run["color"])}
  </div>
</div>
"""
        )
    score_series = [
        {"name": run["name"], "color": run["color"], "xs": run["xs"], "ys": run["scores"]}
        for run in runs
    ]
    entropy_series = [
        {"name": run["name"], "color": run["color"], "xs": run["xs"], "ys": run["entropies"]}
        for run in runs
    ]
    empty = '<div class="panel"><div class="muted">No log.jsonl files under this root.</div></div>'
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta http-equiv="refresh" content="{refresh_secs}"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>IPPO runs</title>
  <style>
    :root {{
      color-scheme: dark;
      --bg: var(--background, #12110e);
      --fg: var(--foreground, #eceae6);
      --muted: var(--muted-foreground, #9a968c);
      --card: var(--card, #1c1b18);
      --border: var(--border, #3a3832);
      --secondary: var(--secondary, #2a2824);
      --success: var(--success, #7dca8c);
      --success-surface: var(--success-surface, #1c3a24);
      --warning: var(--warning, #e0b85a);
      --warning-surface: var(--warning-surface, #3a3018);
    }}
    html, body {{
      margin: 0;
      background: transparent;
      color: var(--fg);
    }}
    body {{
      font-family: var(--font-sans, ui-sans-serif, system-ui, sans-serif);
      font-size: 13px;
      line-height: 1.4;
      padding: 0;
    }}
    .dash {{ display: grid; gap: 12px; max-width: 1100px; margin: 0 auto; }}
    .status {{
      display: flex; justify-content: space-between; gap: 12px; align-items: baseline;
      color: var(--muted);
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 12px;
    }}
    .cards {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }}
    .table-wrap {{ overflow-x: auto; }}
    table.runs th:first-child, table.grid th:first-child {{ min-width: 110px; }}
    table.grid td {{ vertical-align: top; }}
    table.grid td.running, tr.running td {{ box-shadow: inset 3px 0 0 var(--success); }}
    table.grid td.stale, tr.stale td {{ box-shadow: inset 3px 0 0 var(--warning); }}
    .cell-score {{ font-weight: 600; font-variant-numeric: tabular-nums; }}
    .card, .panel {{
      background: var(--card);
      color: var(--fg);
      border: 1px solid var(--border);
      border-radius: var(--radius, 10px);
      padding: 16px;
    }}
    .card.running {{ border-color: var(--success); }}
    .card.stale {{ border-color: var(--warning); }}
    .card-top, .card-foot, .metrics {{ display: flex; justify-content: space-between; gap: 8px; align-items: center; }}
    .name {{ font-weight: 600; }}
    .muted {{ color: var(--muted); }}
    .pill {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      padding: 2px 8px;
      border-radius: 999px;
      background: var(--secondary);
    }}
    .pill.running {{ background: var(--success-surface); color: var(--success); }}
    .pill.done {{ background: var(--secondary); color: var(--muted); }}
    .pill.stale {{ background: var(--warning-surface); color: var(--warning); }}
    .bar {{ height: 6px; background: var(--secondary); border-radius: 999px; overflow: hidden; margin: 10px 0 8px; }}
    .bar i {{ display: block; height: 100%; }}
    .metrics span {{ color: var(--muted); }}
    .metrics b {{ color: var(--fg); font-variant-numeric: tabular-nums; }}
    .card-foot {{ margin-top: 8px; color: var(--muted); font-size: 12px; }}
    .panel-h {{ font-weight: 600; margin-bottom: 8px; }}
    svg text {{
      fill: {MUTED};
      font-size: 10px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }}
    .legend {{ display: flex; flex-wrap: wrap; gap: 8px 12px; margin-top: 6px; }}
    .swatch {{ display: inline-flex; align-items: center; gap: 6px; color: var(--muted); font-size: 12px; }}
    .swatch i {{ width: 10px; height: 10px; border-radius: 99px; display: inline-block; }}
    table {{ width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; font-size: 11px; }}
    th, td {{ padding: 4px 5px; text-align: right; border-bottom: 1px solid var(--border); white-space: nowrap; }}
    th:first-child, td:first-child {{ text-align: left; position: sticky; left: 0; background: var(--card); }}
    @media (max-width: 640px) {{ .cards {{ grid-template-columns: 1fr; }} }}
  </style>
</head>
<body>
  <div class="dash">
    <div class="status">
      <span>{running} running · {len(runs)} runs · {html.escape(shown)}{extra}</span>
      <span>{html.escape(now)}</span>
    </div>
    {matrix_table(runs) if show_matrix else ""}
    {zsc_tables(zsc)}
    {runs_table(runs) if runs else (empty if not show_matrix else "")}
    <div class="cards">{"".join(cards) if cards else ""}</div>
    {line_chart(score_series, 220, "Sparse return", y_ref=COMPETENCE) if runs else ""}
    {line_chart(entropy_series, 180, "Policy entropy") if runs else ""}
    {xp_table(xp)}
    {jsd_table(jsd)}
  </div>
</body>
</html>
"""


def write_dashboard(
    root, out_path, refresh=8, tag=None, layout=None, all_runs=False, family=None
):
    html_text = render_html(
        root,
        refresh=refresh,
        tag=tag,
        layout=layout,
        all_runs=all_runs,
        family=family,
    )
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write(html_text)
    return html_text


def serve(
    root,
    out_path,
    host,
    port,
    open_browser,
    refresh=8,
    tag=None,
    layout=None,
    all_runs=False,
    family=None,
):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            body = write_dashboard(
                root,
                out_path,
                refresh=refresh,
                tag=tag,
                layout=layout,
                all_runs=all_runs,
                family=family,
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    write_dashboard(
        root,
        out_path,
        refresh=refresh,
        tag=tag,
        layout=layout,
        all_runs=all_runs,
        family=family,
    )
    server = ThreadingHTTPServer((host, port), Handler)
    url = f"http://{host}:{port}/"
    print(f"dashboard {url}", flush=True)
    print(out_path, flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("stopped", flush=True)
    finally:
        server.server_close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="runs")
    parser.add_argument("--out", default=os.path.join("runs", "dashboard.html"))
    parser.add_argument("--family", help="matrix, fixed, or other tag family")
    parser.add_argument("--watch", action="store_true", help="rebuild and serve")
    parser.add_argument("--interval", type=float, default=8)
    parser.add_argument("--serve", action="store_true", help="alias for --watch")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--tag", help="only this tag; default is the running/latest family")
    parser.add_argument("--layout", help="only this layout; default is the running/latest family")
    parser.add_argument("--all", action="store_true", help="show every run under root")
    args = parser.parse_args()
    if args.watch or args.serve:
        serve(
            args.root,
            args.out,
            args.host,
            args.port,
            args.open,
            refresh=args.interval,
            tag=args.tag,
            layout=args.layout,
            all_runs=args.all,
            family=args.family,
        )
        return
    write_dashboard(
        args.root,
        args.out,
        refresh=args.interval,
        tag=args.tag,
        layout=args.layout,
        all_runs=args.all,
        family=args.family,
    )
    print(args.out, flush=True)
    if args.open:
        webbrowser.open(os.path.abspath(args.out))


if __name__ == "__main__":
    main()
