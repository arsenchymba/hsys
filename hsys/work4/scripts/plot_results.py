"""Build the comparison plots and CSV from a work4 Google Benchmark JSON file."""

import argparse
import csv
import json
import math
from pathlib import Path
import re
from statistics import median

SIZES = (16, 32, 64, 128, 256, 512, 1024)
UNIT_TO_US = {"ns": 0.001, "us": 1.0, "ms": 1000.0, "s": 1_000_000.0}
PATTERN = re.compile(r"^CUDA_(shmem|wmma)/(\d+)(?:/|$)")


def load_rows(source):
    grouped = {}
    document = json.loads(source.read_text(encoding="utf-8-sig"))
    for entry in document["benchmarks"]:
        name = entry.get("run_name", entry["name"])
        match = PATTERN.match(name)
        if not match:
            continue
        strategy, n = match[1], int(match[2])
        if entry.get("error_occurred") or entry.get("skipped"):
            raise ValueError(f"{name}: {entry.get('error_message', 'замер пропущен')}")
        if entry.get("run_type") == "aggregate":
            continue
        elapsed = float(entry["real_time"]) * UNIT_TO_US[entry["time_unit"]]
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError(f"{name}: недопустимое время {elapsed}")
        grouped.setdefault((strategy, n), []).append(elapsed)

    missing = [(strategy, n) for strategy in ("shmem", "wmma")
               for n in SIZES if (strategy, n) not in grouped]
    if missing:
        raise ValueError(f"Не хватает замеров: {missing}")

    rows = []
    for n in SIZES:
        shmem = median(grouped["shmem", n])
        wmma = median(grouped["wmma", n])
        rows.append((n, shmem, wmma, shmem / wmma))
    return rows


def plot(rows, directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n, shmem, wmma, speedup = zip(*rows)
    baseline = (shmem, "Блочное FP32 (работа № 3)", "#09636a")
    tiled = (wmma, "WMMA (работа № 4)", "#832e76")

    def save(filename, title, ylabel, curves, reference=False):
        fig, ax = plt.subplots(figsize=(8.6, 4.6), layout="constrained")
        ax.set(xscale="log", yscale="log", title=title,
               xlabel="Размер стороны матрицы n, элементов", ylabel=ylabel)
        ax.set_xticks(n, [str(x) for x in n])
        ax.grid(True, which="major", alpha=0.35)
        for values, label, color in curves:
            ax.plot(n, values, "o-", label=label, color=color, linewidth=2)
        if reference:
            ax.axhline(1, linestyle="--", color="gray", label="Одинаковое время")
        ax.legend()
        fig.savefig(directory / filename, dpi=180)
        plt.close(fig)

    ylabel = "Медианное время, мкс"
    save("complexity.png", "Время умножения квадратных матриц на CUDA",
         ylabel, [baseline, tiled])
    save("complexity_shmem.png", "Время умножения: блочное FP32",
         ylabel, [baseline])
    save("complexity_wmma.png", "Время умножения: WMMA",
         ylabel, [tiled])
    save("speedup.png", "Ускорение WMMA относительно блочного FP32",
         "Ускорение, раз", [(speedup, "Блочное FP32 / WMMA", "#09636a")], reference=True)


def main():
    parser = argparse.ArgumentParser(description="Таблица и графики из Google Benchmark JSON.")
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    try:
        rows = load_rows(args.input)
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / "measurements.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["n", "shmem_us", "wmma_us", "speedup"])
            writer.writerows((n, f"{shmem:.10g}", f"{wmma:.10g}", f"{ratio:.10g}")
                             for n, shmem, wmma, ratio in rows)
        plot(rows, args.out)
    except (OSError, KeyError, ValueError, ModuleNotFoundError) as error:
        parser.exit(1, f"Не удалось построить результаты: {error}\n")
    print(f"Таблица и четыре PNG сохранены: {args.out.resolve()}")


if __name__ == "__main__":
    main()
