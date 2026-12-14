"""
Advanced HAM10000 training targeting higher accuracy.

Improvements over train_ham10000.py:
- Class-weighted loss + WeightedRandomSampler
- Stronger augmentation (RandomResizedCrop)
- EfficientNet-B3 backbone
- Label smoothing
- ViT with weighted loss, more epochs
- TTA (test-time augmentation) at evaluation
- Hybrid weight tuning on validation set
- Early stopping

Usage:
    python train_ham10000_advanced.py
    python train_ham10000_advanced.py --epochs 10 --vit-epochs 6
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
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms

from train_ham10000 import (
    DEFAULT_HAM_DIR,
    HAM10000_CLASSES,
    HAM10000Dataset,
    compute_metrics,
    find_image_path,
    load_ham10000_metadata,
    save_confusion_matrix_png,
    split_dataset,
)

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ham10000_models_v2")


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_advanced_cnn_transforms():
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.2),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    tta_tf = [
        eval_tf,
        transforms.Compose([
            transforms.Resize(256), transforms.CenterCrop(224),
            transforms.RandomHorizontalFlip(p=1.0),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]),
        transforms.Compose([
            transforms.Resize(288), transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]),
    ]
    return train_tf, eval_tf, tta_tf


def make_sampler(train_df):
    counts = train_df["label"].value_counts().sort_index()
    class_weights = 1.0 / counts.values
    sample_weights = train_df["label"].map(lambda x: class_weights[x]).values
    return WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)


def get_class_weights_tensor(train_df, device):
    labels = train_df["label"].values
    weights = compute_class_weight("balanced", classes=np.arange(len(HAM10000_CLASSES)), y=labels)
    return torch.tensor(weights, dtype=torch.float32).to(device)


class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, weight=None, smoothing=0.1):
        super().__init__()
        self.weight = weight
        self.smoothing = smoothing
        self.n_classes = len(HAM10000_CLASSES)

    def forward(self, pred, target):
        confidence = 1.0 - self.smoothing
        smooth = self.smoothing / self.n_classes
        log_probs = F.log_softmax(pred, dim=-1)
        nll = -log_probs.gather(dim=-1, index=target.unsqueeze(1)).squeeze(1)
        smooth_loss = -log_probs.mean(dim=-1)
        loss = confidence * nll + self.smoothing * smooth_loss
        if self.weight is not None:
            loss = loss * self.weight[target]
        return loss.mean()


def build_cnn(architecture="efficientnet_b3"):
    builders = {
        "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1),
        "efficientnet_b3": (models.efficientnet_b3, models.EfficientNet_B3_Weights.IMAGENET1K_V1),
    }
    fn, weights = builders.get(architecture, builders["efficientnet_b3"])
    model = fn(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, len(HAM10000_CLASSES))
    return model


def train_cnn_advanced(train_df, val_df, device, epochs=10, batch_size=32, lr=3e-4, architecture="efficientnet_b3"):
    train_tf, eval_tf, _ = get_advanced_cnn_transforms()
    sampler = make_sampler(train_df)
    train_loader = DataLoader(
        HAM10000Dataset(train_df, train_tf), batch_size=batch_size, sampler=sampler, num_workers=0
    )
    val_loader = DataLoader(
        HAM10000Dataset(val_df, eval_tf), batch_size=batch_size, shuffle=False, num_workers=0
    )

    model = build_cnn(architecture).to(device)
    class_weights = get_class_weights_tensor(train_df, device)
    criterion = LabelSmoothingCrossEntropy(weight=class_weights, smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=max(2, epochs // 2))

    best_acc = 0.0
    best_state = None
    patience = 0
    max_patience = 4
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = correct = total = 0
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
        scheduler.step()

        model.eval()
        val_correct = val_total = 0
        val_loss_sum = 0.0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                val_loss_sum += criterion(outputs, labels).item() * labels.size(0)
                val_correct += (outputs.argmax(1) == labels).sum().item()
                val_total += labels.size(0)

        train_acc = correct / total
        val_acc = val_correct / val_total
        print(f"[CNN-{architecture}] Epoch {epoch}/{epochs} | train_acc={train_acc:.4f} val_acc={val_acc:.4f}")

        history.append({"epoch": epoch, "train_acc": train_acc, "val_acc": val_acc})

        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= max_patience:
                print(f"Early stopping at epoch {epoch}")
                break

    model.load_state_dict(best_state)
    return model, best_acc, history, eval_tf


def evaluate_cnn_tta(model, df, device, tta_transforms, batch_size=32):
    model.eval()
    all_probs, all_labels = [], []
    for idx in range(len(df)):
        row = df.iloc[idx]
        image = Image.open(row["path"]).convert("RGB")
        probs_sum = None
        for tf in tta_transforms:
            tensor = tf(image).unsqueeze(0).to(device)
            with torch.no_grad():
                p = F.softmax(model(tensor), dim=1)[0].cpu().numpy()
            probs_sum = p if probs_sum is None else probs_sum + p
        probs_avg = probs_sum / len(tta_transforms)
        all_probs.append(probs_avg)
        all_labels.append(int(row["label"]))
    all_probs = np.array(all_probs)
    all_preds = all_probs.argmax(axis=1)
    return np.array(all_labels), all_preds, all_probs


def train_vit_advanced(train_df, val_df, output_dir, device, epochs=6, batch_size=16, lr=2e-5):
    from transformers import AutoImageProcessor, AutoModelForImageClassification, Trainer, TrainingArguments
    from transformers import DefaultDataCollator
    import torch.nn as nn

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
            if self.augment:
                if random.random() > 0.5:
                    image = image.transpose(Image.FLIP_LEFT_RIGHT)
                if random.random() > 0.3:
                    image = transforms.ColorJitter(0.2, 0.2, 0.2)(image)
            enc = self.processor(images=image, return_tensors="pt")
            return {
                "pixel_values": enc["pixel_values"].squeeze(0),
                "labels": torch.tensor(int(row["label"]), dtype=torch.long),
            }

    class WeightedTrainer(Trainer):
        def __init__(self, class_weights, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.class_weights = class_weights

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            loss_fn = nn.CrossEntropyLoss(weight=self.class_weights)
            loss = loss_fn(outputs.logits, labels)
            return (loss, outputs) if return_outputs else loss

    processor = AutoImageProcessor.from_pretrained("google/vit-base-patch16-224")
    model = AutoModelForImageClassification.from_pretrained(
        "google/vit-base-patch16-224",
        num_labels=len(HAM10000_CLASSES),
        id2label={i: HAM10000_CLASSES[i] for i in range(len(HAM10000_CLASSES))},
        label2id={c: i for i, c in enumerate(HAM10000_CLASSES)},
        ignore_mismatched_sizes=True,
    )

    cw = get_class_weights_tensor(train_df, device)
    train_ds = ViTDataset(train_df, processor, augment=True)
    val_ds = ViTDataset(val_df, processor, augment=False)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=1)
        return {
            "accuracy": accuracy_score(labels, preds),
            "f1_macro": f1_score(labels, preds, average="macro", zero_division=0),
        }

    training_args = TrainingArguments(
        output_dir=os.path.join(output_dir, "vit_checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=lr,
        warmup_ratio=0.1,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        logging_steps=50,
        save_total_limit=2,
        remove_unused_columns=False,
        report_to="none",
        dataloader_num_workers=0,
        fp16=torch.cuda.is_available(),
    )

    trainer = WeightedTrainer(
        class_weights=cw,
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DefaultDataCollator(),
        compute_metrics=compute_metrics,
    )
    trainer.train()
    best = trainer.evaluate()
    vit_dir = os.path.join(output_dir, "vit")
    os.makedirs(vit_dir, exist_ok=True)
    trainer.save_model(vit_dir)
    processor.save_pretrained(vit_dir)
    return vit_dir, best["eval_accuracy"]


def evaluate_vit_tta(vit_dir, df, device):
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    processor = AutoImageProcessor.from_pretrained(vit_dir)
    model = AutoModelForImageClassification.from_pretrained(vit_dir).to(device)
    model.eval()

    all_probs, all_labels = [], []
    for i in range(len(df)):
        row = df.iloc[i]
        image = Image.open(row["path"]).convert("RGB")
        views = [image, image.transpose(Image.FLIP_LEFT_RIGHT)]
        probs_sum = None
        for v in views:
            inputs = {k: v2.to(device) for k, v2 in processor(images=v, return_tensors="pt").items()}
            with torch.no_grad():
                p = F.softmax(model(**inputs).logits, dim=1)[0].cpu().numpy()
            probs_sum = p if probs_sum is None else probs_sum + p
        probs_avg = probs_sum / len(views)
        all_probs.append(probs_avg)
        all_labels.append(int(row["label"]))
        if (i + 1) % 500 == 0:
            print(f"  ViT TTA progress: {i+1}/{len(df)}")

    all_probs = np.array(all_probs)
    return np.array(all_labels), all_probs.argmax(axis=1), all_probs


def tune_hybrid_weights(cnn_model, vit_dir, val_df, device, eval_tf):
    from transformers import AutoImageProcessor, AutoModelForImageClassification
    processor = AutoImageProcessor.from_pretrained(vit_dir)
    vit_model = AutoModelForImageClassification.from_pretrained(vit_dir).to(device)
    vit_model.eval()
    cnn_model.eval()

    cnn_probs_list, vit_probs_list, labels = [], [], []
    for i in range(len(val_df)):
        row = val_df.iloc[i]
        image = Image.open(row["path"]).convert("RGB")
        with torch.no_grad():
            cnn_in = eval_tf(image).unsqueeze(0).to(device)
            cnn_p = F.softmax(cnn_model(cnn_in), dim=1)[0].cpu().numpy()
            vit_in = {k: v.to(device) for k, v in processor(images=image, return_tensors="pt").items()}
            vit_p = F.softmax(vit_model(**vit_in).logits, dim=1)[0].cpu().numpy()
        cnn_probs_list.append(cnn_p)
        vit_probs_list.append(vit_p)
        labels.append(int(row["label"]))

    cnn_probs = np.array(cnn_probs_list)
    vit_probs = np.array(vit_probs_list)
    labels = np.array(labels)

    best_acc, best_cw, best_vw = 0, 0.2, 0.8
    for cw in np.arange(0.0, 0.55, 0.05):
        vw = 1.0 - cw
        combined = vw * vit_probs + cw * cnn_probs
        acc = accuracy_score(labels, combined.argmax(axis=1))
        if acc > best_acc:
            best_acc, best_cw, best_vw = acc, float(cw), float(vw)
    print(f"Best hybrid weights on val: CNN={best_cw:.2f} ViT={best_vw:.2f} acc={best_acc*100:.2f}%")
    return best_cw, best_vw


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ham-dir", default=DEFAULT_HAM_DIR)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--vit-epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--architecture", default="efficientnet_b3", choices=["efficientnet_b0", "efficientnet_b3"])
    args = parser.parse_args()

    set_seed(42)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} (GPU required for fast training; RTX 4050 detected but CUDA PyTorch not installed)")
    print(f"Output: {OUTPUT_DIR}")

    df = load_ham10000_metadata(args.ham_dir)
    train_df, val_df, test_df = split_dataset(df)
    print(f"Split: train={len(train_df)} val={len(val_df)} test={len(test_df)}")

    results = {"dataset": "HAM10000", "device": str(device), "timestamp": datetime.now().isoformat()}

    # CNN
    print("\n=== ADVANCED CNN TRAINING ===")
    t0 = time.time()
    cnn_model, cnn_val, cnn_hist, eval_tf = train_cnn_advanced(
        train_df, val_df, device, epochs=args.epochs, batch_size=args.batch_size, architecture=args.architecture
    )
    _, _, tta_tf = get_advanced_cnn_transforms()
    y_true, y_pred, _ = evaluate_cnn_tta(cnn_model, test_df, device, tta_tf, args.batch_size)
    cnn_test = compute_metrics(y_true, y_pred, "CNN+TTA Test")
    save_confusion_matrix_png(cnn_test["confusion_matrix"], os.path.join(OUTPUT_DIR, "cnn_confusion_matrix.png"), "CNN+TTA Test")

    cnn_dir = os.path.join(OUTPUT_DIR, "cnn")
    os.makedirs(cnn_dir, exist_ok=True)
    torch.save({"model_state_dict": cnn_model.state_dict(), "architecture": args.architecture,
                "num_classes": 7, "classes": HAM10000_CLASSES, "val_accuracy": cnn_val}, os.path.join(cnn_dir, "best_model.pth"))
    results["cnn"] = {"val_accuracy": cnn_val, "test": cnn_test, "training_min": (time.time()-t0)/60}

    # ViT
    print("\n=== ADVANCED ViT TRAINING ===")
    t0 = time.time()
    vit_dir, vit_val = train_vit_advanced(train_df, val_df, OUTPUT_DIR, device, epochs=args.vit_epochs, batch_size=16)
    y_true, y_pred, _ = evaluate_vit_tta(vit_dir, test_df, device)
    vit_test = compute_metrics(y_true, y_pred, "ViT+TTA Test")
    save_confusion_matrix_png(vit_test["confusion_matrix"], os.path.join(OUTPUT_DIR, "vit_confusion_matrix.png"), "ViT+TTA Test")
    results["vit"] = {"val_accuracy": vit_val, "test": vit_test, "training_min": (time.time()-t0)/60}

    # Hybrid with tuned weights + TTA
    print("\n=== HYBRID (TUNED WEIGHTS + TTA) ===")
    cnn_w, vit_w = tune_hybrid_weights(cnn_model, vit_dir, val_df, device, eval_tf)
    from transformers import AutoImageProcessor, AutoModelForImageClassification
    processor = AutoImageProcessor.from_pretrained(vit_dir)
    vit_model = AutoModelForImageClassification.from_pretrained(vit_dir).to(device)
    vit_model.eval()
    cnn_model.eval()

    hybrid_preds, hybrid_labels = [], []
    for i in range(len(test_df)):
        row = test_df.iloc[i]
        image = Image.open(row["path"]).convert("RGB")
        views = [image, image.transpose(Image.FLIP_LEFT_RIGHT)]
        cnn_sum = vit_sum = None
        for v in views:
            with torch.no_grad():
                cnn_in = eval_tf(v).unsqueeze(0).to(device)
                cnn_p = F.softmax(cnn_model(cnn_in), dim=1)[0].cpu().numpy()
                vit_in = {k: x.to(device) for k, x in processor(images=v, return_tensors="pt").items()}
                vit_p = F.softmax(vit_model(**vit_in).logits, dim=1)[0].cpu().numpy()
            cnn_sum = cnn_p if cnn_sum is None else cnn_sum + cnn_p
            vit_sum = vit_p if vit_sum is None else vit_sum + vit_p
        combined = vit_w * (vit_sum / 2) + cnn_w * (cnn_sum / 2)
        hybrid_preds.append(int(np.argmax(combined)))
        hybrid_labels.append(int(row["label"]))

    hybrid_test = compute_metrics(np.array(hybrid_labels), np.array(hybrid_preds), "Hybrid+TTA Test")
    save_confusion_matrix_png(hybrid_test["confusion_matrix"], os.path.join(OUTPUT_DIR, "hybrid_confusion_matrix.png"), "Hybrid+TTA Test")
    results["hybrid"] = {"test": hybrid_test, "cnn_weight": cnn_w, "vit_weight": vit_w}

    with open(os.path.join(OUTPUT_DIR, "evaluation_results.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)

    print("\n" + "=" * 60)
    print("ADVANCED TRAINING COMPLETE")
    print(f"CNN+TTA:    {cnn_test['accuracy']*100:.2f}%")
    print(f"ViT+TTA:    {vit_test['accuracy']*100:.2f}%")
    print(f"Hybrid+TTA: {hybrid_test['accuracy']*100:.2f}%")
    target = 0.95
    if hybrid_test["accuracy"] >= target:
        print(f"TARGET 95% REACHED!")
    else:
        print(f"Target 95% NOT reached. Best: {hybrid_test['accuracy']*100:.2f}%")


if __name__ == "__main__":
    main()
