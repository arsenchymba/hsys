import argparse
import csv
import json
import math
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = ("Reduce_nobr", "Reduce_br")
SIZES = [8 << i for i in range(29)]
TO_US = {"ns": 0.001, "us": 1, "ms": 1000, "s": 1_000_000}


def read_results(path):
    aggregates, repeats, errors = {}, {}, {}
    for entry in json.loads(path.read_text(encoding="utf-8-sig"))["benchmarks"]:
        parts = (entry.get("run_name") or entry["name"]).split("/")
        if len(parts) < 2 or parts[0] not in NAMES:
            continue
        key = (parts[0], int(parts[1]))
        if entry.get("error_occurred") or entry.get("error_message"):
            errors[key] = entry.get("error_message") or "benchmark failed"
            continue
        aggregate = entry.get("aggregate_name")
        if aggregate and aggregate != "median":
            continue
        if "real_time" not in entry:
            continue
        t = float(entry["real_time"]) * TO_US[entry["time_unit"]]
        if not math.isfinite(t) or t <= 0:
            errors[key] = "invalid measured time"
            continue
        if aggregate == "median":
            aggregates[key] = t
        else:
            repeats.setdefault(key, []).append(t)
    values = {key: statistics.median(xs) for key, xs in repeats.items()}
    values.update(aggregates)
    return values, errors


def make_plot(out, filename, title, ylabel, curves, speedup=False):
    fig, ax = plt.subplots(figsize=(10, 5.3), layout="constrained")
    for label, series, color in curves:
        ax.plot(SIZES, series, marker="o", markersize=4, linewidth=1.8,
                label=label, color=color)
    ax.set_xscale("log", base=2)
    ax.set_xticks(SIZES[::4], [f"$2^{{{i + 3}}}$" for i in range(0, 29, 4)])
    if speedup:
        ax.axhline(1, color="gray", linestyle="--", label="Одинаковое время")
    else:
        ax.set_yscale("log")
    ax.set_title(title)
    ax.set_xlabel("Размер вектора n, элементов")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25, which="both")
    ax.legend(loc="best")
    fig.savefig(out / filename, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("json", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    values, errors = read_results(args.json)
    args.out.mkdir(parents=True, exist_ok=True)
    series = [[values.get((name, n), math.nan) for n in SIZES] for name in NAMES]
    ratios = [a / b for a, b in zip(*series)]
    with (args.out / "measurements.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["n", "nobr_us", "br_us", "speedup", "nobr_status", "br_status"])
        for n, a, b, s in zip(SIZES, *series, ratios):
            statuses = [errors.get((name, n), "not measured")
                        if (name, n) not in values
                        else errors.get((name, n), "ok") for name in NAMES]
            writer.writerow([n, *[f"{x:.10g}" if math.isfinite(x) else ""
                                  for x in (a, b, s)], *statuses])
    if not any(math.isfinite(r) for r in ratios):
        parser.error("No sizes have a valid time for both kernels. See measurements.csv.")
    colors = ("#09646a", "#872b76")
    labels = ("Разделяемая память (nobr)", "Warp shuffle (br)")
    curves = list(zip(labels, series, colors))
    for fname, curve in zip(("complexity_nobr.png", "complexity_br.png"), curves):
        make_plot(args.out, fname, f"Время редукции: {curve[0]}",
                  "Медианное время, мкс", [curve])
    make_plot(args.out, "complexity.png", "Время редукции вектора на CUDA",
              "Медианное время, мкс", curves)
    make_plot(args.out, "speedup.png", "Ускорение редукции с warp shuffle",
              "Ускорение, раз", [("nobr / br", ratios, colors[0])], speedup=True)
    for name, ys in zip(NAMES, series):
        missing = [str(n) for n, y in zip(SIZES, ys) if not math.isfinite(y)]
        if missing:
            print(f"{name}: missing measurements at n={', '.join(missing)}")
    print(f"CSV and four graphs saved in {args.out}")


if __name__ == "__main__":
    main()
