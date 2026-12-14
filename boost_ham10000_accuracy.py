"""Quick accuracy boost: TTA + hybrid weight tuning on existing HAM10000 models."""
import json
import os
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score
from torchvision import models, transforms

from train_ham10000 import (
    DEFAULT_HAM_DIR, HAM10000_CLASSES, compute_metrics,
    load_ham10000_metadata, save_confusion_matrix_png, split_dataset,
)

MODELS_DIR = os.path.join(os.path.dirname(__file__), "ham10000_models")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

eval_tf = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
hflip_tf = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.RandomHorizontalFlip(p=1.0),
    transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

df = load_ham10000_metadata(DEFAULT_HAM_DIR)
_, val_df, test_df = split_dataset(df)

# Load CNN
ckpt = torch.load(os.path.join(MODELS_DIR, "cnn", "best_model.pth"), map_location=device, weights_only=False)
cnn = models.efficientnet_b0(weights=None)
cnn.classifier[1] = torch.nn.Linear(cnn.classifier[1].in_features, 7)
cnn.load_state_dict(ckpt["model_state_dict"])
cnn.to(device).eval()

from transformers import AutoImageProcessor, AutoModelForImageClassification
vit_dir = os.path.join(MODELS_DIR, "vit")
processor = AutoImageProcessor.from_pretrained(vit_dir)
vit = AutoModelForImageClassification.from_pretrained(vit_dir).to(device).eval()

def get_probs(image):
    cnn_sum = vit_sum = None
    for tf, img in [(eval_tf, image), (hflip_tf, image)]:
        with torch.no_grad():
            cp = F.softmax(cnn(tf(img).unsqueeze(0).to(device)), 1)[0].cpu().numpy()
            vp = F.softmax(vit(**{k: v.to(device) for k, v in processor(images=img, return_tensors="pt").items()}).logits, 1)[0].cpu().numpy()
        cnn_sum = cp if cnn_sum is None else cnn_sum + cp
        vit_sum = vp if vit_sum is None else vit_sum + vp
    return cnn_sum / 2, vit_sum / 2

# Tune weights on val
best_acc, best_cw, best_vw = 0, 0.2, 0.8
for cw in np.arange(0, 0.55, 0.05):
    vw = 1 - cw
    preds, labels = [], []
    for i in range(len(val_df)):
        row = val_df.iloc[i]
        img = Image.open(row["path"]).convert("RGB")
        cp, vp = get_probs(img)
        preds.append(int(np.argmax(vw * vp + cw * cp)))
        labels.append(int(row["label"]))
    acc = accuracy_score(labels, preds)
    if acc > best_acc:
        best_acc, best_cw, best_vw = acc, cw, vw

print(f"Best val weights: CNN={best_cw:.2f} ViT={best_vw:.2f} val_acc={best_acc*100:.2f}%")

# Test with TTA + tuned weights
preds, labels = [], []
for i in range(len(test_df)):
    row = test_df.iloc[i]
    img = Image.open(row["path"]).convert("RGB")
    cp, vp = get_probs(img)
    preds.append(int(np.argmax(best_vw * vp + best_cw * cp)))
    labels.append(int(row["label"]))

test_metrics = compute_metrics(np.array(labels), np.array(preds), "Boosted Hybrid+TTA Test")
save_confusion_matrix_png(test_metrics["confusion_matrix"], os.path.join(MODELS_DIR, "boosted_confusion_matrix.png"), "Boosted Hybrid+TTA")

out = {"cnn_weight": best_cw, "vit_weight": best_vw, "test_accuracy": test_metrics["accuracy"],
       "test_f1_macro": test_metrics["f1_macro"], "method": "TTA + weight tuning (no retrain)"}
with open(os.path.join(MODELS_DIR, "boosted_results.json"), "w") as f:
    json.dump(out, f, indent=2)
print(f"\nBoosted Test Accuracy: {test_metrics['accuracy']*100:.2f}% (was 87.23%)")
print(f"F1: {test_metrics['f1_macro']*100:.2f}%")
