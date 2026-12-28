"""Compare the two Faster R-CNN runs (default vs square anchors).

Reads log.csv, config.json and ap.json from {runs}/default/ and {runs}/square/
(written by train.py) and saves curves.png, ap.png and results.md into {runs}/.

  python plot.py --runs runs
"""

import argparse
import csv
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")  # write files only, no window needed
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from data import VOC_CLASSES
from model import ASPECT_RATIOS

RUNS = ("default", "square")
COLORS = {"default": "#2a78d6", "square": "#eb6834"}  # blue, orange
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


def load_run(runs_dir, name):
    """Read one finished run: {"config", "ap" (class -> 0..1), "log" (rows)}."""
    folder = os.path.join(runs_dir, name)
    paths = {k: os.path.join(folder, k) for k in ("config.json", "ap.json", "log.csv")}
    missing = [p for p in paths.values() if not os.path.isfile(p)]
    if missing:
        sys.exit(f"Missing {', '.join(missing)}: run train.py --anchors {name} "
                 f"--out {runs_dir} to the end first.")

    with open(paths["config.json"]) as f:
        config = json.load(f)
    with open(paths["ap.json"]) as f:
        ap = json.load(f)
    with open(paths["log.csv"], newline="") as f:
        # Empty cells (map on epochs without evaluation) become None.
        log = [{k: float(v) if v else None for k, v in row.items()}
               for row in csv.DictReader(f)]

    # train.py writes ap.json only at the very end, so with an incomplete log
    # it would be left over from an earlier run.
    if len(log) != config["epochs"]:
        sys.exit(f"{folder}: log.csv has {len(log)} of {config['epochs']} epochs, "
                 "the run is not finished.")
    return {"config": config, "ap": ap, "log": log}


def warn_if_settings_differ(runs):
    """The comparison is only fair if the runs differ in nothing but anchors."""
    a, b = (runs[name]["config"] for name in RUNS)
    expected = {"anchors", "out", "workers", "num_parameters", "num_trainable_parameters"}
    for key in sorted((a.keys() | b.keys()) - expected):
        if a.get(key) != b.get(key):
            print(f"WARNING: runs differ in {key}: default={a.get(key)}, square={b.get(key)}",
                  file=sys.stderr)


def style(ax):
    """Light grid, no frame, muted ticks."""
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)


def plot_curves(runs, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5), dpi=150)

    # Left: total loss (solid, left axis), RPN box loss (dashed, right axis).
    rpn_axis = left.twinx()
    lines = []
    for name in RUNS:
        log = runs[name]["log"]
        epochs = [r["epoch"] for r in log]
        lines += left.plot(epochs, [r["loss"] for r in log], color=COLORS[name],
                           lw=2, marker="o", ms=4, label=f"{name}: total loss")
    for name in RUNS:
        log = runs[name]["log"]
        epochs = [r["epoch"] for r in log]
        lines += rpn_axis.plot(epochs, [r["loss_rpn_box_reg"] for r in log],
                               color=COLORS[name], lw=1.5, ls="--",
                               label=f"{name}: RPN box loss (right axis)")
    left.set_title("Training loss", color=INK)
    left.set_ylabel("Total loss (solid)", color=MUTED)
    rpn_axis.set_ylabel("loss_rpn_box_reg (dashed)", color=MUTED)
    left.set_ylim(bottom=0)
    rpn_axis.set_ylim(bottom=0)
    style(left)
    style(rpn_axis)
    left.grid(axis="y", color=GRID, lw=0.8)
    # Below the axes, where it cannot cover any of the four lines.
    left.legend(handles=lines, loc="upper center", bbox_to_anchor=(0.5, -0.13),
                ncol=2, frameon=False, fontsize=9)

    # Right: mAP at the evaluated epochs only.
    for name in RUNS:
        rows = [r for r in runs[name]["log"] if r["map"] is not None]
        right.plot([r["epoch"] for r in rows], [100 * r["map"] for r in rows],
                   color=COLORS[name], lw=2, marker="o", ms=7, label=name)
    right.set_title("Test mAP (VOC 2007, 11-point, IoU 0.5)", color=INK)
    right.set_ylabel("mAP (%)", color=MUTED)
    style(right)
    right.grid(axis="y", color=GRID, lw=0.8)
    right.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2,
                 frameon=False, fontsize=9, title="Anchors")

    for ax in (left, right):
        ax.set_xlabel("Epoch (counted from 0)", color=MUTED)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def class_differences(runs):
    """[(class, default AP, square AP, difference)] in %, largest difference first."""
    rows = []
    for name in VOC_CLASSES:
        d, s = (100 * runs[r]["ap"][name] for r in RUNS)
        rows.append((name, d, s, d - s))
    return sorted(rows, key=lambda r: r[3], reverse=True)


def plot_ap(rows, path):
    fig, ax = plt.subplots(figsize=(9, 10), dpi=150)
    y = np.arange(len(rows))
    height = 0.36
    # The y-axis is inverted below: first row on top, default above square.
    ax.barh(y - 0.2, [r[1] for r in rows], height, color=COLORS["default"], label="default")
    ax.barh(y + 0.2, [r[2] for r in rows], height, color=COLORS["square"], label="square")

    # The difference, right after the longer bar of each pair.
    longest = max(max(r[1], r[2]) for r in rows) or 1.0
    for i, (_, d, s, diff) in enumerate(rows):
        ax.text(max(d, s) + 0.012 * longest, i, f"{diff:+.1f}", va="center",
                color=INK, fontsize=9)

    ax.set_yticks(y, [r[0] for r in rows])
    ax.invert_yaxis()
    ax.margins(y=0.01)
    ax.set_xlim(0, 1.1 * longest)
    ax.set_xlabel("AP (%, 11-point, IoU 0.5)", color=MUTED)
    ax.set_title("Per-class AP on VOC 2007 test\n"
                 "sorted by difference; numbers = default − square, in points",
                 color=INK, fontsize=12, pad=30)
    style(ax)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def make_report(runs, rows):
    """Build the text of results.md."""
    lines = [
        "# Default vs square anchors", "",
        "| Anchors | Anchors/position | Params | mAP (11-pt) | mAP (area) "
        "| Final loss | RPN box loss | Time (min) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in RUNS:
        config, log = runs[name]["config"], runs[name]["log"]
        last = log[-1]  # train.py always evaluates after the last epoch
        minutes = sum(r["time_s"] for r in log) / 60
        lines.append(
            f"| {name} | {len(ASPECT_RATIOS[name][0])} | {config['num_parameters']:,} "
            f"| {100 * last['map']:.2f}% | {100 * last['map_area']:.2f}% "
            f"| {last['loss']:.4f} | {last['loss_rpn_box_reg']:.4f} | {minutes:.1f} |"
        )
    lines += ["", "Losses are averages over the last epoch. Time is training only, "
              "without evaluation.", ""]

    # Up to 5 classes per side; a class is only listed where that run really won.
    default_wins = [r for r in rows if r[3] > 0][:5]
    square_wins = [r for r in reversed(rows) if r[3] < 0][:5]
    lines += [
        "## Largest per-class differences", "",
        "AP in % (11-point); difference = default − square, in points.", "",
        "| Better anchors | Class | default AP | square AP | Difference |",
        "|---|---|---:|---:|---:|",
    ]
    for winner, group in (("default", default_wins), ("square", square_wins)):
        for name, d, s, diff in group:
            lines.append(f"| {winner} | {name} | {d:.1f} | {s:.1f} | {diff:+.1f} |")
        if len(group) < 5:
            lines.append(f"| {winner} | *(only {len(group)} classes)* | | | |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Plot default vs square anchors")
    parser.add_argument("--runs", default="runs", help="the --out folder of train.py")
    args = parser.parse_args()

    runs = {name: load_run(args.runs, name) for name in RUNS}
    warn_if_settings_differ(runs)
    rows = class_differences(runs)

    plot_curves(runs, os.path.join(args.runs, "curves.png"))
    plot_ap(rows, os.path.join(args.runs, "ap.png"))
    report = make_report(runs, rows)
    with open(os.path.join(args.runs, "results.md"), "w", encoding="utf-8") as f:
        f.write(report)

    print(report)
    print("Saved curves.png, ap.png, results.md")


if __name__ == "__main__":
    main()
