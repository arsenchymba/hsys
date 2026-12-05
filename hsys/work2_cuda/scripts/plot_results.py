import argparse
import csv
import json
import math
from pathlib import Path
import re
from statistics import median

SIZES = (16, 32, 64, 128, 256, 512, 1024)
UNIT_TO_US = {"ns": 0.001, "us": 1.0, "ms": 1000.0, "s": 1_000_000.0}
PATTERN = re.compile(r"^(Eigen|CUDA)_matmul/(\d+)(?:/|$)")


def load_rows(source):
    grouped = {}
    document = json.loads(source.read_text(encoding="utf-8-sig"))
    for entry in document["benchmarks"]:
        name = entry.get("run_name", entry["name"])
        match = PATTERN.match(name)
        if not match:
            continue
        engine, n = match[1], int(match[2])
        if entry.get("error_occurred") or entry.get("skipped"):
            raise ValueError(f"{name}: {entry.get('error_message', 'замер пропущен')}")
        if entry.get("run_type") == "aggregate":
            continue
        elapsed = float(entry["real_time"]) * UNIT_TO_US[entry["time_unit"]]
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError(f"{name}: недопустимое время {elapsed}")
        grouped.setdefault((engine, n), []).append(elapsed)

    missing = [(engine, n) for engine in ("Eigen", "CUDA")
               for n in SIZES if (engine, n) not in grouped]
    if missing:
        raise ValueError(f"Не хватает замеров: {missing}")

    rows = []
    for n in SIZES:
        cpu = median(grouped["Eigen", n])
        gpu = median(grouped["CUDA", n])
        rows.append((n, cpu, gpu, cpu / gpu))
    return rows


def make_figures(rows):
    import plotly.graph_objects as go

    n, cpu, gpu, speedup = map(list, zip(*rows))

    def curve(values, label, color):
        return go.Scatter(x=n, y=values, mode="lines+markers", name=label,
                          line=dict(color=color, width=3), marker=dict(size=8))

    def layout(figure, title, ylabel):
        figure.update_layout(title=title, xaxis_title="Размер стороны n, элементов",
                             yaxis_title=ylabel, template="plotly_white",
                             legend=dict(orientation="h", y=1.06),
                             width=960, height=560, margin=dict(t=95))
        figure.update_xaxes(type="log", tickmode="array", tickvals=n,
                            ticktext=[str(x) for x in n])
        figure.update_yaxes(type="log")
        return figure

    chart_name = "Время умножения квадратных матриц"
    time_label = "Медианное время, мкс"
    combined = layout(go.Figure(data=[curve(cpu, "CPU · Eigen", "#09636a"),
                                      curve(gpu, "GPU · CUDA", "#832e76")]),
                      chart_name + ": CPU и GPU", time_label)
    separate_cpu = layout(go.Figure(data=[curve(cpu, "CPU · Eigen", "#09636a")]),
                          chart_name + ": CPU", time_label)
    separate_gpu = layout(go.Figure(data=[curve(gpu, "GPU · CUDA", "#832e76")]),
                          chart_name + ": GPU", time_label)
    acceleration = layout(go.Figure(data=[curve(speedup, "CPU / GPU", "#09636a")]),
                          "Ускорение CUDA относительно Eigen", "Ускорение, раз")
    acceleration.add_hline(y=1, line_color="#555555", line_dash="dash")
    return {"complexity": combined, "complexity_cpu": separate_cpu,
            "complexity_gpu": separate_gpu, "speedup": acceleration}


def main():
    parser = argparse.ArgumentParser(description="CSV и графики из Google Benchmark JSON.")
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--html-only", action="store_true", help="Не экспортировать PNG.")
    args = parser.parse_args()

    try:
        rows = load_rows(args.input)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"Не удалось обработать JSON: {error}\n")

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "measurements.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["n", "cpu_us", "gpu_us", "speedup"])
        for n, cpu, gpu, speedup in rows:
            writer.writerow([n, f"{cpu:.10g}", f"{gpu:.10g}", f"{speedup:.10g}"])

    figures = make_figures(rows)
    for name, figure in figures.items():
        figure.write_html(str(args.out / f"{name}.html"), include_plotlyjs="directory")
    print(f"CSV и HTML сохранены: {args.out.resolve()}")
    if not args.html_only:
        try:
            for name, figure in figures.items():
                figure.write_image(str(args.out / f"{name}.png"), scale=2)
        except Exception as error:
            parser.exit(1, "PNG не экспортирован. Проверьте установку Kaleido и Chrome. "
                        f"Графики HTML и CSV уже сохранены.\n{error}\n")
        print("Графики PNG сохранены.")


if __name__ == "__main__":
    main()
