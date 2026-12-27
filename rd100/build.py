"""Build the result CSVs and evidence figures from rd100/raw.

Usage: uv run --no-project --with matplotlib python rd100/build.py
"""

import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
NODES = {"sfno-lg": 16, "stormer-lg": 32}
V1, V2 = "#D55E00", "#0072B2"
RUNS = {
    "v1": "2025-11-17",
    "v2": "2025-12-17",
}

stats = {d["run"]: d for d in map(json.loads, open(HERE / "raw/trace_stats.jsonl"))}
paper = {d["run"]: d for d in map(json.loads, open(HERE / "raw/paper_metrics.jsonl"))}
epochs = {}
for line in open(HERE / "raw/epochs.txt"):
    run, times = line.split(" ", 1)
    epochs[run.rstrip("/")] = [60 * int(m) + int(s) for m, s in re.findall(r"(\d+)m (\d+)s", times)]


def scope(d, name):
    return "worker" if name in d["worker"] else "rank"


def mean_s(d, name):
    n, us = d[scope(d, name)].get(name, [0, 0])
    return us / n / 1e6 if n else 0.0


def total(d, name):
    return sum(d[s].get(name, [0, 0])[0] for s in ("worker", "rank"))


def value(run, name):
    return round(paper[run][name][0], 3) if run in paper else ""


def workers_prefetch(run):
    version = run.split("/")[2]
    return {
        "v1": (8, 2),
        "v2": (8, 2),
        "v_max": (33, 2),
        "v_opt": (8, 2) if run.startswith("sfno") else (4, 4),
    }[version]


def write(name, rows):
    with open(HERE / name, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


rows = []
for run in sorted(epochs):
    d, app = stats[run], run.split("/")[0]
    workers, prefetch = workers_prefetch(run)
    job = d["rank"]["ai_root"]
    rows.append(
        {
            "workload": app,
            "version": run.split("/")[2],
            "run": run,
            "nodes": NODES[app],
            "gpus": NODES[app] * 4,
            "workers_per_gpu": workers,
            "prefetch": prefetch,
            **{f"epoch{i}_s": t for i, t in enumerate(epochs[run], 1)},
            "app_wall_s": round(job[1] / job[0] / 1e6, 1),
            "throughput_samples_per_s": value(run, "step_throughput"),
            "bandwidth_MB_per_s": value(run, "posix.bandwidth"),
            "startup_s": value(run, "startup_time"),
            "getitem_mean_s": round(mean_s(d, "item"), 3),
            "preprocess_mean_s": round(mean_s(d, "preprocess"), 3),
            "trace_files": d["files"],
            "trace_lines": d["lines"],
            "trace_gz_bytes": d["gz_bytes"],
        }
    )
write("runs.csv", rows)

sweep = []
for run, d in stats.items():
    if "num-workers" not in run:
        continue
    sweep.append(
        {
            "workload": "sfno-lg (DLIO proxy, 1/4 subset)",
            "workers_per_gpu": int(run.split("/")[4]),
            "run": run,
            "nodes": 16,
            "duration_s": value(run, "duration.union_time"),
            "throughput_samples_per_s": value(run, "step_throughput"),
            "bandwidth_MB_per_s": value(run, "posix.bandwidth"),
            "preprocess_mean_s": round(mean_s(d, "preprocess"), 3),
            "pread_mean_ms": round(1e3 * mean_s(d, "pread"), 2),
            "fetch_wait_mean_ms": round(1e3 * mean_s(d, "fetch.iter"), 1),
            "compute_mean_s": round(mean_s(d, "compute"), 3),
            "trace_lines": d["lines"],
            "trace_gz_bytes": d["gz_bytes"],
        }
    )
sweep.sort(key=lambda r: r["workers_per_gpu"])
write("sfno_lg_worker_sweep.csv", sweep)

pair = {
    (app, v): next(d for r, d in stats.items() if r.startswith(f"{app}/versions/{v}/{day}"))
    for app in NODES
    for v, day in RUNS.items()
}
APPS = list(NODES)

plt.rcParams.update(
    {
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 200,
        "figure.constrained_layout.use": True,
    }
)


def bars(ax, metric, title, fmt):
    for i, (v, color, label) in enumerate((("v1", V1, "original"), ("v2", V2, "code-optimized"))):
        ys = [metric(pair[app, v]) for app in APPS]
        x = [k + (i - 0.5) * 0.38 for k in range(len(APPS))]
        ax.bar(x, ys, 0.36, color=color, label=label)
        for a, b in zip(x, ys):
            ax.text(a, b, fmt.format(b), ha="center", va="bottom", fontsize=10)
    ax.set_xticks(range(len(APPS)), [a.upper() for a in APPS])
    ax.set_title(title, fontsize=11, loc="left")
    ax.margins(y=0.15)


def save(fig, name):
    fig.savefig(HERE / "figs" / name)
    plt.close(fig)


timeline = json.load(open(HERE / "raw/timeline.json"))

fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.2), width_ratios=[1.5, 1])
for y, (v, color) in enumerate((("v2", V2), ("v1", V1))):
    ev = timeline[v]["rank"]
    t0 = next(ts for name, ts, _ in ev if name == "ai_root")
    forks = [(ts - t0) / 60e6 for name, ts, _ in ev if name == "fork"]
    a.scatter(forks, [y] * len(forks), marker="|", s=500, color=color)
    a.text(0, y + 0.3, f"{len(forks)} worker starts", color=color)
a.set_yticks([0, 1], ["code-optimized", "original"])
a.set_ylim(-0.5, 1.6)
a.set_xlabel("minutes since the app started")
a.set_title("SFNO-LG, one GPU process: fork events", fontsize=11, loc="left")
bars(b, lambda d: d["rank"]["fork"][0], "Worker starts, whole job", "{:,.0f}")
b.legend(frameon=False, fontsize=9)
save(fig, "fix1_runtime_overhead.png")

fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.2))
bars(a, lambda d: d["rank"]["opendir"][0], "opendir calls, main processes", "{:.0f}")
a.legend(frameon=False, fontsize=9, loc="upper left")
bars(b, lambda d: d["pread"][0] / total(d, "item"), "pread calls under 4 KB, per sample", "{:.0f}")
save(fig, "fix2_small_io.png")

fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.2), width_ratios=[1.5, 1])
STEP = {"item": "#BBBBBB", "preprocess": "#009E73", "ai_root.collate": "#CC79A7"}
LABEL = {"item": "getitem (whole sample load)", "preprocess": "preprocess", "ai_root.collate": "collate"}
for y, v in enumerate(("v2", "v1")):
    ev = sorted(timeline[v]["worker"], key=lambda e: e[1])
    first = [e for e in ev if e[0] == "item"][0][1]
    for name, ts, dur in sorted(ev, key=lambda e: list(STEP).index(e[0])):
        start = (ts - first) / 1e6
        if 0 <= start < 12:
            a.barh(y, dur / 1e6, left=start, height=0.5, color=STEP[name], edgecolor="white")
a.set_xlim(0, 12)
a.set_yticks([0, 1], ["code-optimized", "original"])
a.set_xlabel("seconds since this worker's first sample")
a.set_title("SFNO-LG, one data loader worker", fontsize=11, loc="left")
a.legend(
    [plt.Rectangle((0, 0), 1, 1, color=c) for c in STEP.values()],
    LABEL.values(),
    ncols=3,
    frameon=False,
    fontsize=9,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.25),
)
bars(
    b,
    lambda d: mean_s(d, "preprocess") + mean_s(d, "ai_root.collate"),
    "Preprocess + collate, s per sample",
    "{:.2f}",
)
b.margins(y=0.45)
b.legend(frameon=False, fontsize=9, loc="upper left")
save(fig, "fix3_preprocessing.png")

fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.2))
bars(a, lambda d: mean_s(d, "item"), "getitem, s per sample", "{:.2f}")
bars(b, lambda d: mean_s(d, "transfer"), "transfer step, s (different code timed)", "{:.2f}")
a.margins(y=0.45)
a.legend(frameon=False, fontsize=9, loc="upper left")
save(fig, "fix4_data_movement.png")

fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
x = range(len(sweep))
for ax, key, title in (
    (axes[0], "throughput_samples_per_s", "Throughput, samples/s"),
    (axes[1], "preprocess_mean_s", "Preprocess, s per sample"),
    (axes[2], "fetch_wait_mean_ms", "Wait for next sample, ms (log)"),
):
    ys = [r[key] for r in sweep]
    ax.plot(x, ys, marker="o", color=V2)
    for a_, b_ in zip(x, ys):
        ax.annotate(
            f"{b_:.3g}" if b_ < 1000 else f"{b_:.0f}",
            (a_, b_),
            (0, 6),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )
    ax.set_xticks(x, [r["workers_per_gpu"] for r in sweep])
    ax.set_xlabel("workers per GPU")
    ax.set_title(title, fontsize=11, loc="left")
    ax.margins(y=0.15)
axes[2].set_yscale("log")
axes[0].set_ylim(0)
axes[1].set_ylim(0)
save(fig, "worker_contention.png")
