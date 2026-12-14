"""Generate an improved, IEEE-ready Fig. 2 (CNN vs. CNN+ViT Test Performance)."""

import json
import os
import matplotlib.pyplot as plt
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_PATH = os.path.join(PROJECT_DIR, "ham10000_models", "evaluation_results.json")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "paper_figures")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(RESULTS_PATH, encoding="utf-8") as f:
        results = json.load(f)

    metrics = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    x_labels = ["Accuracy", "Macro\nPrecision", "Macro\nRecall", "Macro\nF1-Score"]

    cnn_vals = [results["cnn"]["test"][m] * 100 for m in metrics]
    hyb_vals = [results["hybrid"]["test"][m] * 100 for m in metrics]

    # Set clean IEEE-friendly font styling
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
    })

    fig, ax = plt.subplots(figsize=(5.6, 3.8), dpi=600)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # Wider group spacing and explicit gap between paired bars
    x = np.arange(len(metrics)) * 1.25
    width = 0.42
    offset = 0.24  # leaves a 0.06 gap between paired bars

    bars_cnn = ax.bar(
        x - offset,
        cnn_vals,
        width,
        label="CNN (EfficientNet-B0)",
        color="#2563EB",
        edgecolor="#1E3A8A",
        linewidth=0.8,
        zorder=3,
    )
    bars_hyb = ax.bar(
        x + offset,
        hyb_vals,
        width,
        label="CNN+ViT (Hybrid)",
        color="#0D9488",
        edgecolor="#115E59",
        linewidth=0.8,
        zorder=3,
    )

    # Consistent 2-decimal labels matching Table I, spaced cleanly above bars
    for bar in bars_cnn:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 1.4,
            f"{h:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#1E3A8A",
        )

    for bar in bars_hyb:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 1.4,
            f"{h:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#0F766E",
        )

    ax.set_ylabel("Score (%)", fontsize=10.5, fontweight="bold", color="#0F172A")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=9.8, fontweight="bold", color="#0F172A")
    ax.set_ylim(0, 105)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.tick_params(axis="y", labelsize=9.5, colors="#334155")

    ax.yaxis.grid(True, linestyle="--", alpha=0.4, color="#94A3B8", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.13),
        ncol=2,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=9.2,
    )

    plt.tight_layout()

    png_path = os.path.join(OUTPUT_DIR, "fig2_cnn_vs_hybrid_improved.png")
    pdf_path = os.path.join(OUTPUT_DIR, "fig2_cnn_vs_hybrid_improved.pdf")
    plt.savefig(png_path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close()

    print(f"Saved PNG: {png_path}")
    print(f"Saved PDF: {pdf_path}")


if __name__ == "__main__":
    main()
