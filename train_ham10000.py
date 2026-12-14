"""
Train and evaluate CNN (EfficientNet-B0) and ViT on HAM10000 (7 classes).

Usage:
    python train_ham10000.py
    python train_ham10000.py --epochs 5 --cnn-only
    python train_ham10000.py --epochs 3 --vit-only
"""

import argparse
import json
import os
import random
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

# HAM10000 class labels (alphabetical order for consistent indexing)
HAM10000_CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
HAM10000_LABEL_NAMES = {
    "akiec": "Actinic Keratosis",
    "bcc": "Basal Cell Carcinoma",
    "bkl": "Benign Keratosis",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic Nevus",
    "vasc": "Vascular Lesion",
}

DEFAULT_HAM_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "ham10000",
)
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ham10000_models")


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def find_image_path(ham_dir, image_id):
    fname = f"{image_id}.jpg"
    for part in ("HAM10000_images_part_1", "HAM10000_images_part_2"):
        path = os.path.join(ham_dir, part, fname)
        if os.path.exists(path):
            return path
    return None


def load_ham10000_metadata(ham_dir):
    meta_path = os.path.join(ham_dir, "HAM10000_metadata.csv")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Metadata not found: {meta_path}")

    df = pd.read_csv(meta_path)
    df = df[df["dx"].isin(HAM10000_CLASSES)].copy()
    df["label"] = df["dx"].map({c: i for i, c in enumerate(HAM10000_CLASSES)})
    df["path"] = df["image_id"].apply(lambda x: find_image_path(ham_dir, x))
    df = df[df["path"].notna()].reset_index(drop=True)
    return df


def split_dataset(df, test_size=0.15, val_size=0.15, seed=42):
    train_df, test_df = train_test_split(
        df, test_size=test_size, stratify=df["label"], random_state=seed
    )
    val_ratio = val_size / (1 - test_size)
    train_df, val_df = train_test_split(
        train_df, test_size=val_ratio, stratify=train_df["label"], random_state=seed
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


class HAM10000Dataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.df = dataframe
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(row["path"]).convert("RGB")
        label = int(row["label"])
        if self.transform:
            image = self.transform(image)
        return image, label


def get_cnn_transforms():
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return train_tf, eval_tf


def train_cnn(train_df, val_df, device, epochs=5, batch_size=16, lr=1e-4):
    train_tf, eval_tf = get_cnn_transforms()
    train_loader = DataLoader(
        HAM10000Dataset(train_df, train_tf), batch_size=batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        HAM10000Dataset(val_df, eval_tf), batch_size=batch_size, shuffle=False, num_workers=0
    )

    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, len(HAM10000_CLASSES))
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = 0.0
    best_state = None
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / total
        train_acc = correct / total

        model.eval()
        val_correct = 0
        val_total = 0
        val_loss_sum = 0.0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss_sum += loss.item() * labels.size(0)
                val_correct += (outputs.argmax(1) == labels).sum().item()
                val_total += labels.size(0)

        val_acc = val_correct / val_total
        val_loss = val_loss_sum / val_total
        scheduler.step()

        print(f"[CNN] Epoch {epoch}/{epochs} | train_loss={train_loss:.4f} train_acc={train_acc:.4f} | val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

        history.append({
            "epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
            "val_loss": val_loss, "val_acc": val_acc,
        })

        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model, best_acc, history


def evaluate_cnn(model, df, device, batch_size=16):
    _, eval_tf = get_cnn_transforms()
    loader = DataLoader(HAM10000Dataset(df, eval_tf), batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            probs = F.softmax(outputs, dim=1)
            preds = outputs.argmax(1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.tolist())
            all_probs.extend(probs.cpu().numpy())
    return np.array(all_labels), np.array(all_preds), np.array(all_probs)


def train_vit(train_df, val_df, output_dir, epochs=3, batch_size=8, lr=2e-5):
    from transformers import (
        AutoImageProcessor,
        AutoModelForImageClassification,
        Trainer,
        TrainingArguments,
    )
    from transformers import DefaultDataCollator

    class ViTDataset(Dataset):
        def __init__(self, dataframe, processor, augment=False):
            self.df = dataframe
            self.processor = processor
            self.augment = augment

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            image = Image.open(row["path"]).convert("RGB")
            if self.augment and random.random() > 0.5:
                image = image.transpose(Image.FLIP_LEFT_RIGHT)
            enc = self.processor(images=image, return_tensors="pt")
            return {
                "pixel_values": enc["pixel_values"].squeeze(0),
                "labels": torch.tensor(int(row["label"]), dtype=torch.long),
            }

    processor = AutoImageProcessor.from_pretrained("google/vit-base-patch16-224")
    model = AutoModelForImageClassification.from_pretrained(
        "google/vit-base-patch16-224",
        num_labels=len(HAM10000_CLASSES),
        id2label={i: HAM10000_CLASSES[i] for i in range(len(HAM10000_CLASSES))},
        label2id={c: i for i, c in enumerate(HAM10000_CLASSES)},
        ignore_mismatched_sizes=True,
    )

    train_ds = ViTDataset(train_df, processor, augment=True)
    val_ds = ViTDataset(val_df, processor, augment=False)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=1)
        return {
            "accuracy": accuracy_score(labels, preds),
            "f1_macro": f1_score(labels, preds, average="macro", zero_division=0),
            "precision_macro": precision_score(labels, preds, average="macro", zero_division=0),
            "recall_macro": recall_score(labels, preds, average="macro", zero_division=0),
        }

    training_args = TrainingArguments(
        output_dir=os.path.join(output_dir, "vit_checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=lr,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        logging_steps=50,
        save_total_limit=2,
        remove_unused_columns=False,
        report_to="none",
        dataloader_num_workers=0,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DefaultDataCollator(),
        compute_metrics=compute_metrics,
    )

    trainer.train()
    best_acc = trainer.evaluate()["eval_accuracy"]
    vit_dir = os.path.join(output_dir, "vit")
    os.makedirs(vit_dir, exist_ok=True)
    trainer.save_model(vit_dir)
    processor.save_pretrained(vit_dir)
    return vit_dir, best_acc


def evaluate_vit(vit_dir, df, batch_size=8):
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    processor = AutoImageProcessor.from_pretrained(vit_dir)
    model = AutoModelForImageClassification.from_pretrained(vit_dir)
    model.eval()

    all_preds, all_labels, all_probs = [], [], []
    for i in range(len(df)):
        row = df.iloc[i]
        image = Image.open(row["path"]).convert("RGB")
        inputs = processor(images=image, return_tensors="pt")
        with torch.no_grad():
            outputs = model(**inputs)
            probs = F.softmax(outputs.logits, dim=1)[0].numpy()
        all_probs.append(probs)
        all_preds.append(int(np.argmax(probs)))
        all_labels.append(int(row["label"]))
        if (i + 1) % 500 == 0:
            print(f"  ViT eval progress: {i+1}/{len(df)}")

    return np.array(all_labels), np.array(all_preds), np.array(all_probs)


def compute_metrics(y_true, y_pred, split_name):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    report = classification_report(
        y_true, y_pred, target_names=HAM10000_CLASSES, zero_division=0, output_dict=True
    )
    cm = confusion_matrix(y_true, y_pred).tolist()
    print(f"\n=== {split_name} Metrics ===")
    print(f"Accuracy:  {acc*100:.2f}%")
    print(f"Precision: {prec*100:.2f}% (macro)")
    print(f"Recall:    {rec*100:.2f}% (macro)")
    print(f"F1-Score:  {f1*100:.2f}% (macro)")
    return {
        "split": split_name,
        "accuracy": acc,
        "precision_macro": prec,
        "recall_macro": rec,
        "f1_macro": f1,
        "classification_report": report,
        "confusion_matrix": cm,
        "classes": HAM10000_CLASSES,
    }


def save_confusion_matrix_png(cm, path, title):
    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(HAM10000_CLASSES)))
        ax.set_yticks(range(len(HAM10000_CLASSES)))
        ax.set_xticklabels(HAM10000_CLASSES, rotation=45, ha="right")
        ax.set_yticklabels(HAM10000_CLASSES)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(title)
        for i in range(len(HAM10000_CLASSES)):
            for j in range(len(HAM10000_CLASSES)):
                ax.text(j, i, cm[i][j], ha="center", va="center", color="black", fontsize=8)
        fig.colorbar(im)
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"Saved confusion matrix: {path}")
    except ImportError:
        print("matplotlib not available — skipping confusion matrix plot")


def main():
    parser = argparse.ArgumentParser(description="Train and test on HAM10000")
    parser.add_argument("--ham-dir", default=DEFAULT_HAM_DIR)
    parser.add_argument("--epochs", type=int, default=5, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--cnn-only", action="store_true")
    parser.add_argument("--vit-only", action="store_true")
    parser.add_argument("--vit-epochs", type=int, default=None, help="ViT epochs (default: min(3, --epochs))")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"HAM10000 dir: {args.ham_dir}")
    print(f"Output dir: {OUTPUT_DIR}")

    df = load_ham10000_metadata(args.ham_dir)
    print(f"Loaded {len(df)} images with valid paths")
    print(df["dx"].value_counts())

    train_df, val_df, test_df = split_dataset(df)
    print(f"Split: train={len(train_df)} val={len(val_df)} test={len(test_df)}")

    results = {
        "dataset": "HAM10000",
        "num_classes": 7,
        "classes": HAM10000_CLASSES,
        "train_size": len(train_df),
        "val_size": len(val_df),
        "test_size": len(test_df),
        "device": str(device),
        "timestamp": datetime.now().isoformat(),
    }

    cnn_model = None
    vit_dir = None
    vit_epochs = args.vit_epochs if args.vit_epochs is not None else min(3, args.epochs)

    # --- Train CNN ---
    if not args.vit_only:
        print("\n" + "=" * 60)
        print("TRAINING CNN (EfficientNet-B0)")
        print("=" * 60)
        t0 = time.time()
        cnn_model, cnn_val_acc, cnn_history = train_cnn(
            train_df, val_df, device, epochs=args.epochs, batch_size=args.batch_size
        )
        cnn_dir = os.path.join(OUTPUT_DIR, "cnn")
        os.makedirs(cnn_dir, exist_ok=True)
        cnn_path = os.path.join(cnn_dir, "best_model.pth")
        torch.save({
            "model_state_dict": cnn_model.state_dict(),
            "num_classes": len(HAM10000_CLASSES),
            "classes": HAM10000_CLASSES,
            "val_accuracy": cnn_val_acc,
            "architecture": "efficientnet_b0",
        }, cnn_path)

        y_true, y_pred, _ = evaluate_cnn(cnn_model, test_df, device, args.batch_size)
        cnn_test = compute_metrics(y_true, y_pred, "CNN Test Set")
        save_confusion_matrix_png(
            cnn_test["confusion_matrix"],
            os.path.join(OUTPUT_DIR, "cnn_confusion_matrix.png"),
            "CNN Test Confusion Matrix (HAM10000)",
        )

        with open(os.path.join(cnn_dir, "training_summary.json"), "w") as f:
            json.dump({
                "architecture": "efficientnet_b0",
                "dataset": "HAM10000",
                "num_classes": 7,
                "epochs": args.epochs,
                "best_val_accuracy": cnn_val_acc,
                "test_accuracy": cnn_test["accuracy"],
                "test_f1_macro": cnn_test["f1_macro"],
                "train_images": len(train_df),
                "val_images": len(val_df),
                "test_images": len(test_df),
                "history": cnn_history,
                "training_time_sec": time.time() - t0,
            }, f, indent=2)

        results["cnn"] = {"val_accuracy": cnn_val_acc, "test": cnn_test, "model_path": cnn_path}
        print(f"CNN training time: {(time.time()-t0)/60:.1f} min")

    # --- Train ViT ---
    if not args.cnn_only:
        print("\n" + "=" * 60)
        print(f"TRAINING ViT (google/vit-base-patch16-224) — {vit_epochs} epochs")
        print("=" * 60)
        t0 = time.time()
        vit_dir, vit_val_acc = train_vit(
            train_df, val_df, OUTPUT_DIR, epochs=vit_epochs, batch_size=max(4, args.batch_size // 2)
        )

        y_true, y_pred, _ = evaluate_vit(vit_dir, test_df)
        vit_test = compute_metrics(y_true, y_pred, "ViT Test Set")
        save_confusion_matrix_png(
            vit_test["confusion_matrix"],
            os.path.join(OUTPUT_DIR, "vit_confusion_matrix.png"),
            "ViT Test Confusion Matrix (HAM10000)",
        )

        with open(os.path.join(vit_dir, "training_summary.json"), "w") as f:
            json.dump({
                "architecture": "vit-base-patch16-224",
                "dataset": "HAM10000",
                "num_classes": 7,
                "epochs": vit_epochs,
                "best_val_accuracy": vit_val_acc,
                "test_accuracy": vit_test["accuracy"],
                "test_f1_macro": vit_test["f1_macro"],
                "train_images": len(train_df),
                "val_images": len(val_df),
                "test_images": len(test_df),
                "training_time_sec": time.time() - t0,
            }, f, indent=2)

        results["vit"] = {"val_accuracy": vit_val_acc, "test": vit_test, "model_path": vit_dir}
        print(f"ViT training time: {(time.time()-t0)/60:.1f} min")

    # --- Hybrid evaluation on test set ---
    if cnn_model is not None and vit_dir is not None:
        print("\n" + "=" * 60)
        print("HYBRID EVALUATION (Test Set)")
        print("=" * 60)
        _, eval_tf = get_cnn_transforms()
        from transformers import AutoImageProcessor, AutoModelForImageClassification
        processor = AutoImageProcessor.from_pretrained(vit_dir)
        vit_model = AutoModelForImageClassification.from_pretrained(vit_dir)
        vit_model.eval()
        cnn_model.eval()

        cnn_w, vit_w = 0.2, 0.8
        hybrid_preds, hybrid_labels = [], []
        for i in range(len(test_df)):
            row = test_df.iloc[i]
            image = Image.open(row["path"]).convert("RGB")
            with torch.no_grad():
                cnn_in = eval_tf(image).unsqueeze(0).to(device)
                cnn_p = F.softmax(cnn_model(cnn_in), dim=1)[0].cpu().numpy()
                vit_in = processor(images=image, return_tensors="pt")
                vit_out = vit_model(**vit_in)
                vit_p = F.softmax(vit_out.logits, dim=1)[0].numpy()
            combined = vit_w * vit_p + cnn_w * cnn_p
            hybrid_preds.append(int(np.argmax(combined)))
            hybrid_labels.append(int(row["label"]))

        hybrid_test = compute_metrics(np.array(hybrid_labels), np.array(hybrid_preds), "Hybrid Test Set")
        save_confusion_matrix_png(
            hybrid_test["confusion_matrix"],
            os.path.join(OUTPUT_DIR, "hybrid_confusion_matrix.png"),
            "Hybrid Test Confusion Matrix (HAM10000)",
        )

        with open(os.path.join(OUTPUT_DIR, "hybrid_config.json"), "w") as f:
            json.dump({
                "cnn_weight": cnn_w,
                "vit_weight": vit_w,
                "test_accuracy": hybrid_test["accuracy"],
                "test_f1_macro": hybrid_test["f1_macro"],
                "mode": "hybrid",
                "dataset": "HAM10000",
            }, f, indent=2)

        results["hybrid"] = {"test": hybrid_test, "cnn_weight": cnn_w, "vit_weight": vit_w}

    # Save full results
    report_path = os.path.join(OUTPUT_DIR, "evaluation_results.json")
    with open(report_path, "w") as f:
        json.dump(results, f, indent=2, default=str)

    print("\n" + "=" * 60)
    print("TRAINING & TESTING COMPLETE")
    print("=" * 60)
    print(f"Results saved to: {report_path}")
    if "cnn" in results:
        print(f"CNN Test Accuracy: {results['cnn']['test']['accuracy']*100:.2f}% | F1: {results['cnn']['test']['f1_macro']*100:.2f}%")
    if "vit" in results:
        print(f"ViT Test Accuracy: {results['vit']['test']['accuracy']*100:.2f}% | F1: {results['vit']['test']['f1_macro']*100:.2f}%")
    if "hybrid" in results:
        print(f"Hybrid Test Accuracy: {results['hybrid']['test']['accuracy']*100:.2f}% | F1: {results['hybrid']['test']['f1_macro']*100:.2f}%")


if __name__ == "__main__":
    main()
