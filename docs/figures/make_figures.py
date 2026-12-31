"""Draw the README benchmarks from results.json. Use --pdf DIR for vector copies."""

import argparse
import json
from pathlib import Path
from statistics import geometric_mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
CONTEXTS = [8192, 16384, 32768, 65536, 131072, 262144]
LABELS = [f"{n // 1024}K" for n in CONTEXTS]
INK = "#152432"
PAPER = "#ffffff"
AXIS = "#707f90"
GRID = "#d6dfe5"
PACKAGE = "#004b9a"
PACKAGE_ROW = "#ecf4fd"
SELECTION_ONLY = "#a54400"
REFERENCE = "#607284"

# Fixed row positions and direct labels identify the methods even in grayscale.
METHODS = {
    "ours": "This package",
    "vllm_metal": "vllm-metal [7]",
    "ggml_metal": "llama.cpp (ggml) [10]",
    "mlx_vlm": "MLX-VLM [3]",
    "torch_mps": "PyTorch MPS [12]",
    "mlx_sdpa": "MLX attention [1]",
    "vllm_mlx": "vllm-mlx [11]",
}

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.labelpad": 6,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": PAPER,
        "axes.facecolor": PAPER,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.6,
        "axes.axisbelow": True,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 6,
        "ytick.major.pad": 6,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def model(records):
    """A within-context ratio avoids interpreting clock drift as context scaling."""
    cases = {r["context"]: r for r in records}
    x = range(len(CONTEXTS))
    times = [cases[n]["geometric_mean_ms"] for n in CONTEXTS]
    fig, ax = plt.subplots(figsize=(6.75, 2.85))
    fig.subplots_adjust(left=0.115, right=0.975, bottom=0.21, top=0.83)
    ax.set(xlim=(-0.32, 5.32), ylim=(0.87, 1.94))
    ax.set_xticks(x, LABELS)
    ticks = [1, 1.2, 1.4, 1.6, 1.8]
    ax.set_yticks(ticks, [f"{t:.1f}×" for t in ticks])
    ax.set_xlabel("Context length at the end of prefill (tokens)")
    ax.set_ylabel("Prefill speedup")
    ax.grid(axis="y", color=GRID, lw=0.55)
    ax.spines["left"].set_visible(False)
    for key, label, color, marker, style in [
        ("selection_and_attention", "Both kernels", PACKAGE, "o", "-"),
        ("selection", "Group selection only", SELECTION_ONLY, "s", "--"),
    ]:
        both = key == "selection_and_attention"
        ratios = [t["mlx_vlm"] / t[key] for t in times]
        ax.plot(
            x,
            ratios,
            label=label,
            color=color,
            marker=marker,
            linestyle=style,
            markersize=6.5 if both else 5,
            lw=2.1 if both else 1.6,
            markerfacecolor=color if both else PAPER,
            markeredgecolor=PAPER if both else color,
            markeredgewidth=0.7 if both else 1.4,
            zorder=3,
        )
        for i, value in enumerate(ratios):
            ax.annotate(
                f"{value:.2f}×",
                (i, value),
                xytext=(0, 9),
                textcoords="offset points",
                color=color,
                weight="bold" if both else "normal",
                ha="center",
                bbox={"facecolor": PAPER, "edgecolor": "none", "pad": 0.4},
            )
    ax.axhline(1, label=METHODS["mlx_vlm"], color=REFERENCE, linestyle=":", lw=1.4)
    fig.legend(loc="upper center", ncols=3, columnspacing=1.6, handlelength=1.9, handletextpad=0.55)
    return fig


def panels(records, title, methods, limit):
    """Six small multiples with one zero-based time scale for each operation."""
    fig, axes = plt.subplots(
        2, 3, figsize=(6.75, 0.47 * len(methods) + 1.24), sharex=True, sharey=True
    )
    fig.subplots_adjust(left=0.231, right=0.985, top=0.9, bottom=0.12, hspace=0.29, wspace=0.105)
    for ax, n, label in zip(axes.flat, CONTEXTS, LABELS):
        values = {r["layer"]: r["median_ms"] for r in records if r["context"] == n}
        if set(values) != {2, 5}:
            raise ValueError("Expected measurements for layers 2 and 5")
        ax.set_title(label + " tokens", fontsize=10, weight="bold", pad=5, loc="left")
        ax.set(xlim=(0, limit), ylim=(len(methods) - 0.45, -0.55), xticks=[])
        ax.spines["bottom"].set_visible(False)
        ax.set_yticks(range(len(methods)), [METHODS[k] for k in methods], fontsize=9.6)
        ax.axhspan(-0.45, 0.45, color=PACKAGE_ROW, lw=0, zorder=-1)
        for j, k in enumerate(methods):
            ratio = geometric_mean(t[k] / t["ours"] for t in values.values())
            ax.barh(j, ratio, height=0.46, color=PACKAGE if k == "ours" else REFERENCE)
            ax.annotate(
                f"{ratio:.2f}×",
                (ratio, j),
                xytext=(3, 0),
                textcoords="offset points",
                va="center",
                fontsize=9.2,
                color=PACKAGE if k == "ours" else INK,
                weight="bold" if k == "ours" else "normal",
            )
    for ax in axes[:, 0]:
        ax.get_yticklabels()[0].set_color(PACKAGE)
        ax.get_yticklabels()[0].set_weight("bold")
    fig.text(0.5, 0.038, title + " time relative to this package (lower is better)", ha="center")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, help="Also write vector figures to this directory")
    args = parser.parse_args()
    if args.pdf:
        args.pdf.mkdir(parents=True, exist_ok=True)
    data = json.loads((HERE / "results.json").read_text())
    select_methods = [key for key in METHODS if key not in ("mlx_sdpa", "vllm_mlx")]
    figures = {
        "model": model(data["model"]),
        "selection": panels(data["selection"], "Group selection", select_methods, 8.1),
        "attention": panels(data["attention"], "Sparse attention", METHODS, 23),
    }
    for name, fig in figures.items():
        fig.savefig(HERE / f"{name}.png", dpi=300)
        if args.pdf:
            fig.savefig(args.pdf / f"{name}.pdf", metadata={"CreationDate": None})
        plt.close(fig)


if __name__ == "__main__":
    main()
