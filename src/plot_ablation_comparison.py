from argparse import ArgumentParser
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter


# -----------------------------
# Ablation data from experiment
# -----------------------------
METHODS = [
    {
        "name": "BM25 + BGE-v2 + rerank@4",
        "short": "BM25\n+BGE-v2\n@4",
        "color": "#7C8794",
        "dense_recall": 0.8667,
        "dense_mrr": 0.5372,
        "sparse_recall": 0.6800,
        "sparse_mrr": 0.4405,
        "rrf_recall": 0.8933,
        "rrf_mrr": 0.6062,
        "final_recall": 0.8600,
        "final_mrr": 0.7050,
    },
    {
        "name": "BGE-M3 sparse + BGE-v2 + rerank@4",
        "short": "M3 sparse\n+BGE-v2\n@4",
        "color": "#4F7CAC",
        "dense_recall": 0.8667,
        "dense_mrr": 0.5372,
        "sparse_recall": 0.9600,
        "sparse_mrr": 0.5983,
        "rrf_recall": 0.9400,
        "rrf_mrr": 0.6293,
        "final_recall": 0.8667,
        "final_mrr": 0.7283,
    },
    {
        "name": "BGE-M3 sparse + BGE-M3 + rerank@4",
        "short": "M3 sparse\n+M3 dense\n@4",
        "color": "#59A14F",
        "dense_recall": 0.9333,
        "dense_mrr": 0.6351,
        "sparse_recall": 0.9600,
        "sparse_mrr": 0.5983,
        "rrf_recall": 0.9533,
        "rrf_mrr": 0.6534,
        "final_recall": 0.8867,
        "final_mrr": 0.7378,
    },
    {
        "name": "BGE-M3 sparse + BGE-M3 + rerank@5",
        "short": "M3 sparse\n+M3 dense\n@5",
        "color": "#C17C3A",
        "dense_recall": 0.9333,
        "dense_mrr": 0.6351,
        "sparse_recall": 0.9600,
        "sparse_mrr": 0.5983,
        "rrf_recall": 0.9533,
        "rrf_mrr": 0.6534,
        "final_recall": 0.9067,
        "final_mrr": 0.7418,
    },
]


def set_publication_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.titlesize": 8,
            "axes.labelsize": 7,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.2,
            "figure.titlesize": 9,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 2.8,
            "ytick.major.size": 2.8,
            "legend.frameon": False,
            "savefig.dpi": 600,
        }
    )


def pct_axis(x, _pos):
    return f"{x * 100:.0f}"


def add_panel_label(ax, label):
    ax.text(
        -0.16,
        1.08,
        label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        fontweight="bold",
    )


def draw_final_performance(ax):
    metrics = ["Recall", "MRR"]
    metric_keys = ["final_recall", "final_mrr"]
    x = np.arange(len(metrics))
    width = 0.18
    offsets = (np.arange(len(METHODS)) - (len(METHODS) - 1) / 2) * width

    for idx, method in enumerate(METHODS):
        values = [method[key] for key in metric_keys]
        bars = ax.bar(
            x + offsets[idx],
            values,
            width=width * 0.92,
            color=method["color"],
            edgecolor="white",
            linewidth=0.5,
            label=method["short"].replace("\n", " "),
        )
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.008,
                f"{value * 100:.1f}",
                ha="center",
                va="bottom",
                rotation=90,
                fontsize=5.6,
                color="#303030",
            )

    baseline = METHODS[0]
    best = METHODS[-1]
    recall_gain = (best["final_recall"] - baseline["final_recall"]) * 100
    mrr_gain = (best["final_mrr"] - baseline["final_mrr"]) * 100

    ax.set_title("Final hybrid rerank performance", loc="left", pad=5)
    ax.text(
        0.02,
        0.98,
        f"Best setting improves over baseline by +{recall_gain:.1f} pp Recall and +{mrr_gain:.1f} pp MRR",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.3,
        color="#444444",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0.58, 0.96)
    ax.yaxis.set_major_formatter(FuncFormatter(pct_axis))
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.5)
    ax.set_axisbelow(True)


def draw_stage_curve(ax, metric_name, keys, title, ylim, label_offsets):
    stages = ["Dense@20", "Sparse@50", "RRF@20", "Hybrid@K"]
    x = np.arange(len(stages))

    for idx, method in enumerate(METHODS):
        values = [method[key] for key in keys]
        ax.plot(
            x,
            values,
            color=method["color"],
            marker="o",
            markersize=3.4,
            linewidth=1.4,
            label=method["short"].replace("\n", " "),
        )
        ax.text(
            x[-1] + 0.04,
            values[-1] + label_offsets[idx],
            f"{values[-1] * 100:.1f}",
            va="center",
            ha="left",
            fontsize=5.8,
            color=method["color"],
        )

    ax.set_title(title, loc="left", pad=5)
    ax.set_xticks(x)
    ax.set_xticklabels(stages, rotation=18, ha="right")
    ax.set_ylabel(f"{metric_name} (%)")
    ax.set_xlim(-0.15, len(stages) - 0.55)
    ax.set_ylim(*ylim)
    ax.yaxis.set_major_formatter(FuncFormatter(pct_axis))
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.5)
    ax.set_axisbelow(True)


def parse_args():
    parser = ArgumentParser(description="Plot ablation results for the TCM QA retrieval experiment.")
    parser.add_argument(
        "--output-stem",
        type=Path,
        default=Path("results/figures/ablation_comparison"),
        help="Output path without file extension.",
    )
    parser.add_argument(
        "--with-tiff",
        action="store_true",
        help="Also export a high-resolution TIFF file for journal submission.",
    )
    return parser.parse_args()


def save_publication_figure(fig, output_stem: Path, include_tiff: bool = False) -> None:
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    if include_tiff:
        fig.savefig(output_stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight")


def main() -> None:
    args = parse_args()
    set_publication_style()

    fig = plt.figure(figsize=(7.2, 4.55), constrained_layout=False)
    gs = fig.add_gridspec(
        nrows=2,
        ncols=2,
        width_ratios=[1.05, 1.0],
        height_ratios=[1.0, 1.0],
        left=0.08,
        right=0.98,
        bottom=0.13,
        top=0.78,
        wspace=0.34,
        hspace=0.46,
    )

    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1])

    draw_final_performance(ax_a)
    draw_stage_curve(
        ax_b,
        metric_name="Recall",
        keys=["dense_recall", "sparse_recall", "rrf_recall", "final_recall"],
        title="Recall across retrieval stages",
        ylim=(0.64, 0.99),
        label_offsets=[-0.006, 0.002, 0.005, 0.008],
    )
    draw_stage_curve(
        ax_c,
        metric_name="MRR",
        keys=["dense_mrr", "sparse_mrr", "rrf_mrr", "final_mrr"],
        title="MRR across retrieval stages",
        ylim=(0.40, 0.78),
        label_offsets=[-0.006, 0.000, 0.006, 0.011],
    )

    add_panel_label(ax_a, "a")
    add_panel_label(ax_b, "b")
    add_panel_label(ax_c, "c")

    handles, labels = ax_b.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.54, 0.885),
        ncol=4,
        columnspacing=1.2,
        handlelength=1.8,
        handletextpad=0.45,
    )

    fig.suptitle(
        "Ablation of hybrid retrieval and reranking for TCM QA",
        x=0.08,
        y=0.985,
        ha="left",
        fontweight="bold",
    )
    fig.text(
        0.08,
        0.035,
        "Scores are copied from the ablation logs. Hybrid@K uses rerank@4 except for the final setting, which uses rerank@5.",
        ha="left",
        va="bottom",
        fontsize=6.0,
        color="#555555",
    )

    save_publication_figure(fig, args.output_stem, include_tiff=args.with_tiff)
    plt.close(fig)


if __name__ == "__main__":
    main()
