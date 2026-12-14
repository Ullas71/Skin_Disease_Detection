"""
Agent 2: Skin Image Analysis Agent
Integrates the hybrid deep learning classifier (Vision Transformer + EfficientNet-B0 CNN).
Provides ranked candidate differential classes, raw confidence distribution, entropy-based uncertainty,
and model provenance metadata.
"""

import math
from typing import List, Dict, Any, Optional
from PIL import Image
import torch


class SkinImageAnalysisAgent:
    """Invokes the HybridSkinClassifier with uncertainty metrics and diagnostic calibration."""

    def __init__(self, classifier_instance=None):
        self.name = "Skin Image Analysis Agent"
        self.version = "2.1.0"
        self.classifier = classifier_instance

    def _ensure_classifier(self):
        """Lazy load classifier if not passed during init."""
        if self.classifier is None:
            try:
                from hybrid_classifier import HybridSkinClassifier, resolve_models_root
                import os
                project_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
                models_root = resolve_models_root(project_dir)
                self.classifier = HybridSkinClassifier(project_dir, models_root=models_root)
            except Exception as e:
                print(f"[{self.name}] Error loading classifier: {e}")
                self.classifier = None

    def calculate_uncertainty(self, probabilities: List[float]) -> Dict[str, float]:
        """
        Calculate Shannon entropy and top-margin to quantify model uncertainty.
        High entropy indicates high confusion across candidate classes.
        """
        if not probabilities:
            return {"entropy": 0.0, "normalized_entropy": 0.0, "top_margin": 0.0}

        # Filter out 0 to avoid log(0)
        probs = [max(1e-7, p) for p in probabilities]
        total = sum(probs)
        probs = [p / total for p in probs]

        entropy = -sum(p * math.log2(p) for p in probs)
        max_entropy = math.log2(len(probs)) if len(probs) > 1 else 1.0
        normalized_entropy = entropy / max(1e-7, max_entropy)

        # Margin between rank 1 and rank 2
        sorted_p = sorted(probs, reverse=True)
        margin = sorted_p[0] - (sorted_p[1] if len(sorted_p) > 1 else 0.0)

        return {
            "entropy": round(entropy, 3),
            "normalized_entropy": round(normalized_entropy, 3),
            "top_margin": round(margin, 4)
        }

    def analyze(self, image: Image.Image, top_k: int = 5) -> Dict[str, Any]:
        """Run inference through hybrid model and construct structured diagnostic output."""
        self._ensure_classifier()

        if self.classifier is None:
            return {
                "agent": self.name,
                "status": "unavailable",
                "is_model_available": False,
                "error": "Hybrid classifier could not be initialized or model weights are missing.",
                "predictions": [],
                "top_prediction": None,
                "uncertainty": None,
                "model_metadata": {}
            }

        try:
            # Ensure RGB
            if image.mode != "RGB":
                image = image.convert("RGB")

            # Run prediction through existing classifier
            raw_results = self.classifier.predict(image, top_k=top_k)

            if not raw_results:
                return {
                    "agent": self.name,
                    "status": "error",
                    "is_model_available": True,
                    "error": "Model produced empty inference result.",
                    "predictions": [],
                    "top_prediction": None,
                }

            sorted_results = sorted(raw_results, key=lambda x: x.get("score", 0.0), reverse=True)
            top_pred = sorted_results[0]

            # Collect scores for entropy calculation
            all_scores = [p.get("score", 0.0) for p in sorted_results]
            uncertainty = self.calculate_uncertainty(all_scores)

            # Metadata about the actual architecture used
            model_metadata = {
                "dataset": getattr(self.classifier, "dataset", "Unknown"),
                "mode": getattr(self.classifier, "mode", "hybrid"),
                "num_classes": getattr(self.classifier, "num_classes", len(raw_results)),
                "vit_weight": getattr(self.classifier, "vit_weight", 0.8),
                "cnn_weight": getattr(self.classifier, "cnn_weight", 0.2),
                "vit_backbone": "Vision Transformer (google/vit-base-patch16-224)",
                "cnn_backbone": "EfficientNet-B0 (torchvision)",
                "fusion": "Late fusion weighted softmax ensemble"
            }

            # Map raw labels to friendly clinical names
            from web_server import get_disease_info
            enriched_candidates = []
            for item in sorted_results:
                label_code = item.get("label", "")
                score = item.get("score", 0.0)
                info = get_disease_info(label_code)
                enriched_candidates.append({
                    "label_code": label_code,
                    "display_title": info.get("title", label_code),
                    "model_score": round(score, 4),
                    "confidence_percentage": round(score * 100.0, 1),
                    "description": info.get("description", ""),
                    "typical_symptoms": info.get("symptoms", ""),
                    "general_recommendation": info.get("recommendation", "")
                })

            primary_info = get_disease_info(top_pred.get("label", ""))

            return {
                "agent": self.name,
                "version": self.version,
                "status": "success",
                "is_model_available": True,
                "top_prediction": {
                    "label_code": top_pred.get("label", ""),
                    "display_title": primary_info.get("title", top_pred.get("label", "")),
                    "model_score": round(top_pred.get("score", 0.0), 4),
                    "confidence_percentage": round(top_pred.get("score", 0.0) * 100.0, 1),
                    "description": primary_info.get("description", ""),
                    "typical_symptoms": primary_info.get("symptoms", ""),
                    "general_recommendation": primary_info.get("recommendation", "")
                },
                "candidates": enriched_candidates,
                "uncertainty": uncertainty,
                "model_metadata": model_metadata
            }

        except Exception as e:
            return {
                "agent": self.name,
                "status": "error",
                "is_model_available": True,
                "error": f"Model inference exception: {str(e)}",
                "predictions": [],
                "top_prediction": None,
                "uncertainty": None,
                "model_metadata": {}
            }
