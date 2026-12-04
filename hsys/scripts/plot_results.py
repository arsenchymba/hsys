#!/usr/bin/env python3
"""Produce PNG graphs and a CSV from actual Google Benchmark JSON."""
import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SIZES = [8**k for k in range(1, 9)]
MICROSECONDS = {"ns": 1e-3, "us": 1.0, "ms": 1e3, "s": 1e6}
NAME = re.compile(r"^(CUDA_add|Eigen_add)/(\d+)(?:/|$)")


def extract(path):
    raw, aggregates = {}, {}
    with path.open(encoding="utf-8") as source:
        records = json.load(source)["benchmarks"]
    for row in records:
        match = NAME.match(row.get("run_name", row["name"]))
        if not match:
            continue
        if row.get("error_occurred"):
            raise ValueError(f'{row["name"]}: {row.get("error_message", "error")}')
        kind, n_text = match.groups()
        key = (kind, int(n_text))
        if row.get("run_type") == "aggregate":
            if row.get("aggregate_name") != "median":
                continue
            destination = aggregates
        else:
            destination = raw
        t = row["real_time"] * MICROSECONDS[row["time_unit"]]
        if not math.isfinite(t) or t <= 0:
            raise ValueError(f'{row["name"]}: invalid time {t!r}')
        destination.setdefault(key, []).append(t)

    times = {}
    for kind in ("CUDA_add", "Eigen_add"):
        for n in SIZES:
            key = (kind, n)
            values = raw.get(key) or aggregates.get(key)
            if not values:
                raise ValueError(f"Нет результата для {kind}/{n}")
            times[key] = statistics.median(values)
    return times


def plot(path, title, ylabel, curves, threshold=None):
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for label, times, color in curves:
        ax.loglog(SIZES, times, "o-", label=label, color=color, linewidth=1.8)
    if threshold is not None:
        ax.axhline(threshold, label="Равное время CPU и GPU", color="gray", ls="--")
    ax.set_xticks(SIZES, [f"$8^{{{k}}}$" for k in range(1, 9)])
    ax.set(title=title, xlabel="Размер вектора, n", ylabel=ylabel)
    ax.grid(True, which="major", alpha=0.3)
    ax.legend()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("json_file", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    try:
        times = extract(args.json_file)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    gpu = [times["CUDA_add", n] for n in SIZES]
    cpu = [times["Eigen_add", n] for n in SIZES]
    ratios = [c / g for c, g in zip(cpu, gpu)]
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "measurements.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["n", "cpu_us", "gpu_us", "speedup"])
        writer.writerows(zip(SIZES, cpu, gpu, ratios))

    plot(args.out / "complexity.png", "Время сложения векторов",
         "Время одной операции, мкс",
         [("Eigen (CPU)", cpu, "#3465a4"), ("CUDA (GPU)", gpu, "#b54726")])
    plot(args.out / "speedup.png", "Ускорение CUDA относительно Eigen",
         "$T_{CPU}/T_{GPU}$", [("Ускорение", ratios, "#3465a4")], threshold=1)
    print("Готово: complexity.png, speedup.png, measurements.csv")


if __name__ == "__main__":
    main()
