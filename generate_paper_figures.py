"""Generate figures for implementation paper from saved evaluation results."""

import json
import os

import matplotlib.pyplot as plt
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_PATH = os.path.join(PROJECT_DIR, "ham10000_models", "evaluation_results.json")
CNN_SUMMARY_PATH = os.path.join(PROJECT_DIR, "ham10000_models", "cnn", "training_summary.json")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "paper_figures")
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_NAMES = {
    "akiec": "Actinic Keratosis",
    "bcc": "Basal Cell Carcinoma",
    "bkl": "Benign Keratosis",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic Nevus",
    "vasc": "Vascular Lesion",
}


def load_results():
    with open(RESULTS_PATH, encoding="utf-8") as f:
        return json.load(f)


def plot_model_comparison(results):
    models = ["CNN", "ViT", "Hybrid"]
    keys = ["cnn", "vit", "hybrid"]
    metrics = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    labels = ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1"]

    data = []
    for key in keys:
        test = results[key]["test"]
        data.append([test[m] * 100 for m in metrics])

    x = np.arange(len(metrics))
    width = 0.24
    colors = ["#4C72B0", "#55A868", "#C44E52"]

    fig, ax = plt.subplots(figsize=(10, 6))
    for i, (model, values, color) in enumerate(zip(models, data, colors)):
        ax.bar(x + (i - 1) * width, values, width, label=model, color=color)

    ax.set_ylabel("Score (%)")
    ax.set_title("Model Performance Comparison on HAM10000 Test Set")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 100)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    for i, values in enumerate(data):
        for j, val in enumerate(values):
            ax.text(x[j] + (i - 1) * width, val + 1, f"{val:.1f}", ha="center", fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig1_model_comparison.png"), dpi=300)
    plt.close()


def plot_confusion_matrix(cm, title, filename):
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES, rotation=45, ha="right")
    ax.set_yticklabels(CLASSES)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title)

    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            color = "white" if cm[i][j] > np.max(cm) * 0.55 else "black"
            ax.text(j, i, cm[i][j], ha="center", va="center", color=color, fontsize=9)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=300)
    plt.close()


def plot_per_class_f1(results):
    report = results["hybrid"]["test"]["classification_report"]
    f1_scores = [report[c]["f1-score"] * 100 for c in CLASSES]
    display = [CLASS_NAMES[c] for c in CLASSES]

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#C44E52" if c == "mel" else "#4C72B0" for c in CLASSES]
    bars = ax.barh(display, f1_scores, color=colors)
    ax.set_xlabel("F1-Score (%)")
    ax.set_title("Per-Class F1-Score (Hybrid Model on Test Set)")
    ax.set_xlim(0, 100)
    ax.grid(axis="x", alpha=0.3)

    for bar, score in zip(bars, f1_scores):
        ax.text(score + 1, bar.get_y() + bar.get_height() / 2, f"{score:.1f}%", va="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig3_per_class_f1.png"), dpi=300)
    plt.close()


def plot_cnn_training_history():
    with open(CNN_SUMMARY_PATH, encoding="utf-8") as f:
        summary = json.load(f)

    history = summary["history"]
    epochs = [h["epoch"] for h in history]
    train_acc = [h["train_acc"] * 100 for h in history]
    val_acc = [h["val_acc"] * 100 for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(epochs, train_acc, marker="o", label="Train Accuracy", color="#4C72B0")
    axes[0].plot(epochs, val_acc, marker="s", label="Validation Accuracy", color="#C44E52")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_title("CNN (EfficientNet-B0) Training Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, train_loss, marker="o", label="Train Loss", color="#4C72B0")
    axes[1].plot(epochs, val_loss, marker="s", label="Validation Loss", color="#C44E52")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].set_title("CNN (EfficientNet-B0) Training Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig4_cnn_training_curves.png"), dpi=300)
    plt.close()


def plot_class_distribution(results):
    report = results["vit"]["test"]["classification_report"]
    supports = [report[c]["support"] for c in CLASSES]
    display = [CLASS_NAMES[c] for c in CLASSES]

    fig, ax = plt.subplots(figsize=(9, 6))
    colors = plt.cm.Set3(np.linspace(0, 1, len(CLASSES)))
    wedges, texts, autotexts = ax.pie(
        supports,
        labels=display,
        autopct="%1.1f%%",
        startangle=140,
        colors=colors,
        textprops={"fontsize": 9},
    )
    ax.set_title("Test Set Class Distribution (n = 1503)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "fig5_class_distribution.png"), dpi=300)
    plt.close()


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    results = load_results()

    plot_model_comparison(results)
    plot_confusion_matrix(
        results["hybrid"]["test"]["confusion_matrix"],
        "Hybrid Model Confusion Matrix (HAM10000 Test Set)",
        "fig2_hybrid_confusion_matrix.png",
    )
    plot_per_class_f1(results)
    plot_cnn_training_history()
    plot_class_distribution(results)

    print(f"Figures saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
