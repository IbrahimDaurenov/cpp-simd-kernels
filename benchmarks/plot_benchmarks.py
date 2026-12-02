"""Render benchmark comparisons from the saved C++ measurements."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator


DIRECTORY = Path(__file__).resolve().parent
BACKGROUND = "#111b25"
PANEL = "#172430"
TEXT = "#edf4f7"
MUTED = "#aebfcc"
GRID = "#334856"
SERIES = {
    "scalar": ("Scalar", "#9fb1c4"),
    "tiled": ("Tiled", "#eab579"),
    "avx2": ("AVX2", "#73a9f4"),
    "avx2_omp": ("AVX2 + OpenMP", "#65dbc2"),
}


def read_results(filename):
    return json.loads((DIRECTORY / filename).read_text(encoding="utf-8"))


def plot_comparison(filename, title, description, rows, groups, algorithms, metrics, group_key):
    records = {(group_key(row), row["algo"]): row for row in rows}
    figure, axes = plt.subplots(1, len(metrics), figsize=(4.45 * len(metrics), 4.0))
    figure.patch.set_facecolor(BACKGROUND)
    figure.subplots_adjust(left=0.075, right=0.97, bottom=0.26, top=0.73, wspace=0.38)
    figure.text(0.075, 0.925, title, color=TEXT, fontsize=19, fontweight="bold")
    figure.text(0.075, 0.852, description, color=MUTED, fontsize=10)

    group_positions = range(len(groups))
    width = 0.78 / len(algorithms)
    for axis, (field, label) in zip(axes, metrics):
        axis.set_facecolor(PANEL)
        axis.set_title(label, loc="left", color=TEXT, fontsize=11, fontweight="bold", pad=10)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color=GRID, linewidth=0.65)
        axis.set_xticks(list(group_positions), [label for _, label in groups])
        axis.tick_params(axis="both", length=0, pad=8, labelsize=9, colors=MUTED)
        axis.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
        axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.4g}"))
        for spine in axis.spines.values():
            spine.set_visible(False)
        for index, algorithm in enumerate(algorithms):
            name, color = SERIES[algorithm]
            offset = (index - (len(algorithms) - 1) / 2) * width
            axis.bar(
                [x + offset for x in group_positions],
                [records[group, algorithm][field] for group, _ in groups],
                width=width * 0.91, color=color, label=name,
            )
        if field == "speedup":
            axis.axhline(1, color=MUTED, linestyle=(0, (3, 3)), linewidth=0.9)
        axis.set_ylim(bottom=0)

    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.064, 0.065),
                  ncol=len(algorithms), frameon=False, labelcolor=TEXT, fontsize=10)
    figure.savefig(DIRECTORY / filename, dpi=240)
    plt.close(figure)


def main():
    convolution = [row for row in read_results("results.json") if row["kernel"] == "gaussian_blur"]
    plot_comparison(
        "conv2d_speedup.png", "2D image convolution", "Gaussian blur · median of five runs",
        convolution, [((512, 512), "512 × 512"), ((1920, 1080), "1080p"), ((3840, 2160), "4K")],
        tuple(SERIES), [("ms", "Runtime (ms)"), ("mpixels_per_sec", "Throughput (MPixels/s)"),
                        ("speedup", "Speedup vs. scalar (×)")],
        lambda row: (row["width"], row["height"]),
    )
    plot_comparison(
        "cov_speedup.png", "Rolling covariance", "Double precision · median of five full sweeps",
        read_results("cov_results.json"), [(128, "128 assets"), (256, "256 assets"), (512, "512 assets")],
        ("scalar", "avx2", "avx2_omp"), [("gflops", "Throughput (GFLOPS)"),
                                         ("speedup", "Speedup vs. scalar (×)")],
        lambda row: row["assets"],
    )


if __name__ == "__main__":
    main()
