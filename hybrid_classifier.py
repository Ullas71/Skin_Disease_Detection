"""
CNN (EfficientNet-B0) + ViT late-fusion hybrid classifier.
Falls back to ViT-only if CNN weights are not yet available.
"""

import json
import os
from typing import List, Optional

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

HYBRID_CONFIG_NAME = "hybrid_config.json"
DEFAULT_CNN_WEIGHT = 0.45
DEFAULT_VIT_WEIGHT = 0.55


def _get_label(id2label, idx: int) -> str:
    return id2label.get(idx) or id2label.get(str(idx))


def resolve_models_root(project_dir: str, models_root: Optional[str] = None) -> Optional[str]:
    """Pick model bundle directory: explicit path/env, HAM10000 bundle, or legacy layout."""
    if models_root:
        path = models_root if os.path.isabs(models_root) else os.path.join(project_dir, models_root)
        if os.path.isdir(path) and os.path.exists(os.path.join(path, "vit", "config.json")):
            return path
        raise FileNotFoundError(f"Model bundle not found at {path}")

    env_root = os.getenv("MODELS_ROOT", "").strip()
    if env_root.lower() == "legacy":
        return None
    if env_root:
        path = env_root if os.path.isabs(env_root) else os.path.join(project_dir, env_root)
        if os.path.isdir(path) and os.path.exists(os.path.join(path, "vit", "config.json")):
            return path

    ham10000_path = os.path.join(project_dir, "ham10000_models")
    if os.path.isdir(ham10000_path) and os.path.exists(os.path.join(ham10000_path, "vit", "config.json")):
        return ham10000_path

    return None


class HybridSkinClassifier:
    def __init__(
        self,
        project_dir: Optional[str] = None,
        models_root: Optional[str] = None,
        cnn_weight: Optional[float] = None,
        vit_weight: Optional[float] = None,
    ):
        if project_dir is None:
            project_dir = os.path.dirname(__file__)
        self.project_dir = project_dir
        self.models_root = resolve_models_root(project_dir, models_root)

        if self.models_root:
            self.vit_dir = os.path.join(self.models_root, "vit")
            self.cnn_dir = os.path.join(self.models_root, "cnn")
            self.hybrid_config_path = os.path.join(self.models_root, HYBRID_CONFIG_NAME)
        else:
            self.vit_dir = os.path.join(project_dir, "model")
            self.cnn_dir = os.path.join(project_dir, "cnn_model")
            self.hybrid_config_path = os.path.join(project_dir, HYBRID_CONFIG_NAME)

        self.cnn_weight = cnn_weight
        self.vit_weight = vit_weight
        self.mode = "vit_only"
        self.dataset = "legacy"

        self.vit_model = None
        self.vit_processor = None
        self.cnn_model = None
        self.id2label = {}
        self.num_classes = 0

        self.cnn_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        self._load_hybrid_config()
        self._load_vit()
        self._load_cnn()

    def _load_hybrid_config(self):
        config_path = self.hybrid_config_path
        if os.path.exists(config_path):
            with open(config_path, encoding="utf-8") as f:
                cfg = json.load(f)
            self.dataset = cfg.get("dataset", self.dataset)
            if self.cnn_weight is None:
                self.cnn_weight = cfg.get("cnn_weight", DEFAULT_CNN_WEIGHT)
            if self.vit_weight is None:
                self.vit_weight = cfg.get("vit_weight", DEFAULT_VIT_WEIGHT)
        if self.cnn_weight is None:
            self.cnn_weight = DEFAULT_CNN_WEIGHT
        if self.vit_weight is None:
            self.vit_weight = DEFAULT_VIT_WEIGHT

    def _load_vit(self):
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        if not os.path.exists(os.path.join(self.vit_dir, "config.json")):
            raise FileNotFoundError(f"ViT model not found at {self.vit_dir}")

        self.vit_processor = AutoImageProcessor.from_pretrained(self.vit_dir)
        self.vit_model = AutoModelForImageClassification.from_pretrained(self.vit_dir)
        self.vit_model.eval()
        self.id2label = dict(self.vit_model.config.id2label)
        self.num_classes = len(self.id2label)
        bundle = self.models_root or self.project_dir
        print(f"[Hybrid] ViT loaded from {bundle} ({self.num_classes} classes, dataset={self.dataset})")

    def _load_cnn(self):
        cnn_path = os.path.join(self.cnn_dir, "best_model.pth")
        if not os.path.exists(cnn_path):
            print("[Hybrid] CNN not found — running ViT-only until CNN is trained")
            return

        checkpoint = torch.load(cnn_path, map_location="cpu", weights_only=False)
        num_classes = checkpoint.get("num_classes", self.num_classes)
        arch = checkpoint.get("architecture", "efficientnet_b0")
        if arch == "efficientnet_b0":
            model = models.efficientnet_b0(weights=None)
        else:
            raise ValueError(f"Unsupported CNN architecture: {arch}")
        in_features = model.classifier[1].in_features
        model.classifier[1] = torch.nn.Linear(in_features, num_classes)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        self.cnn_model = model
        self.mode = "hybrid"
        print(
            f"[Hybrid] CNN loaded (val_acc={checkpoint.get('val_accuracy', 'n/a')}) | "
            f"weights: CNN={self.cnn_weight:.2f}, ViT={self.vit_weight:.2f}"
        )

    @torch.no_grad()
    def _vit_probs(self, image: Image.Image) -> torch.Tensor:
        inputs = self.vit_processor(images=image, return_tensors="pt")
        outputs = self.vit_model(**inputs)
        return F.softmax(outputs.logits, dim=-1)[0]

    @torch.no_grad()
    def _cnn_probs(self, image: Image.Image) -> torch.Tensor:
        tensor = self.cnn_transform(image).unsqueeze(0)
        outputs = self.cnn_model(tensor)
        return F.softmax(outputs, dim=-1)[0]

    def predict(self, image: Image.Image, top_k: int = 5) -> List[dict]:
        """Return list of {label, score} like HuggingFace pipeline."""
        if image.mode != "RGB":
            image = image.convert("RGB")

        vit_probs = self._vit_probs(image)

        if self.cnn_model is not None:
            cnn_probs = self._cnn_probs(image)
            combined = self.vit_weight * vit_probs + self.cnn_weight * cnn_probs
        else:
            combined = vit_probs

        top_k = min(top_k, self.num_classes)
        scores, indices = torch.topk(combined, top_k)
        results = []
        for score, idx in zip(scores.tolist(), indices.tolist()):
            label = _get_label(self.id2label, idx)
            results.append({"label": label, "score": float(score)})
        return results

    def predict_all_probs(self, image: Image.Image) -> torch.Tensor:
        if image.mode != "RGB":
            image = image.convert("RGB")
        vit_probs = self._vit_probs(image)
        if self.cnn_model is not None:
            cnn_probs = self._cnn_probs(image)
            return self.vit_weight * vit_probs + self.cnn_weight * cnn_probs
        return vit_probs
