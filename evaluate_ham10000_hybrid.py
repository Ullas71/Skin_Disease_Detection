"""Evaluate saved HAM10000 CNN + ViT models and compute hybrid test metrics."""

import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torchvision import models, transforms

sys.path.insert(0, os.path.dirname(__file__))
from train_ham10000 import (
    HAM10000_CLASSES,
    DEFAULT_HAM_DIR,
    OUTPUT_DIR,
    load_ham10000_metadata,
    split_dataset,
    get_cnn_transforms,
    compute_metrics,
    save_confusion_matrix_png,
)


def load_cnn(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = torch.nn.Linear(in_features, len(HAM10000_CLASSES))
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval().to(device)
    return model


def main():
    device = torch.device("cpu")
    ham_dir = DEFAULT_HAM_DIR
    cnn_path = os.path.join(OUTPUT_DIR, "cnn", "best_model.pth")
    vit_dir = os.path.join(OUTPUT_DIR, "vit")

    if not os.path.exists(cnn_path):
        print("CNN model not found:", cnn_path)
        return 1
    if not os.path.exists(vit_dir):
        print("ViT model not found:", vit_dir)
        return 1

    from transformers import AutoImageProcessor, AutoModelForImageClassification

    df = load_ham10000_metadata(ham_dir)
    _, _, test_df = split_dataset(df)

    cnn = load_cnn(cnn_path, device)
    processor = AutoImageProcessor.from_pretrained(vit_dir)
    vit = AutoModelForImageClassification.from_pretrained(vit_dir)
    vit.eval()

    _, eval_tf = get_cnn_transforms()
    cnn_w, vit_w = 0.2, 0.8
    preds, labels = [], []

    for i in range(len(test_df)):
        row = test_df.iloc[i]
        image = Image.open(row["path"]).convert("RGB")
        with torch.no_grad():
            cnn_in = eval_tf(image).unsqueeze(0).to(device)
            cnn_p = F.softmax(cnn(cnn_in), dim=1)[0].numpy()
            vit_in = processor(images=image, return_tensors="pt")
            vit_p = F.softmax(vit(**vit_in).logits, dim=1)[0].numpy()
        combined = vit_w * vit_p + cnn_w * cnn_p
        preds.append(int(np.argmax(combined)))
        labels.append(int(row["label"]))
        if (i + 1) % 500 == 0:
            print(f"Hybrid eval: {i+1}/{len(test_df)}")

    hybrid_test = compute_metrics(np.array(labels), np.array(preds), "Hybrid Test Set")
    save_confusion_matrix_png(
        hybrid_test["confusion_matrix"],
        os.path.join(OUTPUT_DIR, "hybrid_confusion_matrix.png"),
        "Hybrid Test Confusion Matrix (HAM10000)",
    )

    cfg = {
        "cnn_weight": cnn_w,
        "vit_weight": vit_w,
        "test_accuracy": hybrid_test["accuracy"],
        "test_f1_macro": hybrid_test["f1_macro"],
        "mode": "hybrid",
        "dataset": "HAM10000",
    }
    with open(os.path.join(OUTPUT_DIR, "hybrid_config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    results_path = os.path.join(OUTPUT_DIR, "evaluation_results.json")
    results = {}
    if os.path.exists(results_path):
        with open(results_path) as f:
            results = json.load(f)
    results["hybrid"] = {"test": hybrid_test, "cnn_weight": cnn_w, "vit_weight": vit_w}
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\nHybrid Test Accuracy: {hybrid_test['accuracy']*100:.2f}%")
    print(f"Hybrid Test F1: {hybrid_test['f1_macro']*100:.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
