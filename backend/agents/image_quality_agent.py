"""
Agent 1: Image Quality Assessment Agent
Evaluates skin lesion image suitability prior to deep learning classification.
Deterministic checks: blur, exposure, contrast, dimension, aspect ratio, and solid-color detection.
"""

import os
import io
import base64
from typing import Tuple, Dict, Any, Union
from PIL import Image, ImageStat
import numpy as np
import cv2


class ImageQualityAssessmentAgent:
    """Evaluates image validity, clarity, illumination, and suitability for lesion classification."""

    # Thresholds based on clinical dermatoscopy image standards
    MIN_DIMENSION = 100
    MAX_DIMENSION = 8000
    MIN_ASPECT_RATIO = 0.2
    MAX_ASPECT_RATIO = 5.0

    # Blur detection via Laplacian variance
    BLUR_SEVERE_THRESHOLD = 65.0      # Unusable blur
    BLUR_WARNING_THRESHOLD = 110.0    # Borderline focus

    # Illumination (0-255 grayscale mean)
    TOO_DARK_THRESHOLD = 42.0         # Severe underexposure
    DARK_WARNING_THRESHOLD = 60.0     # Low lighting
    LIGHT_WARNING_THRESHOLD = 215.0   # High glare
    TOO_BRIGHT_THRESHOLD = 238.0      # Extreme overexposure

    # Contrast (standard deviation of luminance)
    MIN_CONTRAST_THRESHOLD = 18.0     # Washed out / flat

    def __init__(self):
        self.name = "Image Quality Assessment Agent"
        self.version = "1.2.0"

    def decode_image(self, image_input: Union[str, bytes, Image.Image]) -> Image.Image:
        """Safely decode image from base64 string, bytes, or PIL Image."""
        if isinstance(image_input, Image.Image):
            return image_input.convert("RGB")

        if isinstance(image_input, bytes):
            return Image.open(io.BytesIO(image_input)).convert("RGB")

        if isinstance(image_input, str):
            if os.path.exists(image_input) and os.path.isfile(image_input):
                return Image.open(image_input).convert("RGB")
            # Check for data URL scheme
            if "," in image_input:
                _, encoded = image_input.split(",", 1)
            else:
                encoded = image_input
            image_bytes = base64.b64decode(encoded)
            return Image.open(io.BytesIO(image_bytes)).convert("RGB")

        raise ValueError("Unsupported image input type. Expected PIL Image, bytes, or base64 string.")

    def assess(self, image_input: Union[str, bytes, Image.Image]) -> Dict[str, Any]:
        """Perform comprehensive deterministic image quality assessment."""
        issues = []
        warnings = []
        guidance = []

        try:
            img = self.decode_image(image_input)
        except Exception as e:
            return {
                "agent": self.name,
                "is_valid": False,
                "allow_analysis": False,
                "quality_score": 0,
                "issues": [f"Image decoding failure: {str(e)}"],
                "warnings": [],
                "metrics": {},
                "guidance": "Please provide a valid image file in JPEG, PNG, or WEBP format."
            }

        width, height = img.size

        # 1. Dimension and aspect ratio validation
        if width < self.MIN_DIMENSION or height < self.MIN_DIMENSION:
            issues.append(f"Image resolution too small ({width}x{height}px). Minimum required is {self.MIN_DIMENSION}x{self.MIN_DIMENSION}px.")
            guidance.append("Take a higher-resolution photograph closer to the lesion.")

        if width > self.MAX_DIMENSION or height > self.MAX_DIMENSION:
            issues.append(f"Image dimensions exceed maximum allowed ({width}x{height}px).")

        aspect_ratio = width / max(1, height)
        if aspect_ratio < self.MIN_ASPECT_RATIO or aspect_ratio > self.MAX_ASPECT_RATIO:
            issues.append(f"Extreme aspect ratio ({aspect_ratio:.2f}:1). Image appears excessively cropped or distorted.")
            guidance.append("Provide a standard proportion photo centered on the skin area.")

        # Convert to numpy array for CV2 analysis
        np_img = np.array(img)

        # 2. Solid color or uniform image check
        if np.std(np_img) < 4.0:
            issues.append("Image lacks visual detail or appears to be a blank/solid-color image.")
            guidance.append("Ensure the camera is focused on the skin lesion, not a blank surface.")

        # Convert to Grayscale
        gray = cv2.cvtColor(np_img, cv2.COLOR_RGB2GRAY)

        # 3. Blur detection via Laplacian Variance
        laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        if laplacian_var < self.BLUR_SEVERE_THRESHOLD:
            issues.append(f"Severe blur detected (focus score: {laplacian_var:.1f}). Fine dermatological details cannot be resolved.")
            guidance.append("Hold the camera steady, tap to focus on the lesion, and ensure good lighting.")
        elif laplacian_var < self.BLUR_WARNING_THRESHOLD:
            warnings.append(f"Mild blur detected (focus score: {laplacian_var:.1f}). Classification accuracy may be reduced.")
            guidance.append("For best accuracy, hold the camera steady and refocus.")

        # 4. Illumination / Brightness check
        mean_brightness = float(np.mean(gray))

        if mean_brightness < self.TOO_DARK_THRESHOLD:
            issues.append(f"Image is severely underexposed (brightness: {mean_brightness:.1f}/255).")
            guidance.append("Turn on additional room lighting or use a flashlight/diffused flash.")
        elif mean_brightness < self.DARK_WARNING_THRESHOLD:
            warnings.append(f"Image lighting is dim (brightness: {mean_brightness:.1f}/255).")
            guidance.append("Improve lighting around the skin area if possible.")
        elif mean_brightness > self.TOO_BRIGHT_THRESHOLD:
            issues.append(f"Image is severely overexposed or has excessive glare (brightness: {mean_brightness:.1f}/255).")
            guidance.append("Avoid direct flash glare that washes out lesion pigmentation.")
        elif mean_brightness > self.LIGHT_WARNING_THRESHOLD:
            warnings.append(f"Image contains strong glare or high exposure (brightness: {mean_brightness:.1f}/255).")
            guidance.append("Tilt camera slightly to avoid direct light reflection on skin oil.")

        # 5. Contrast check
        contrast_std = float(np.std(gray))
        if contrast_std < self.MIN_CONTRAST_THRESHOLD and not issues:
            warnings.append(f"Low contrast detected (std: {contrast_std:.1f}). Lesion borders may be indistinct.")
            guidance.append("Position light to clearly delineate lesion margins against surrounding skin.")

        # Compute composite quality score (0 - 100)
        # Blur factor: 0 - 50 points
        blur_factor = min(50.0, (laplacian_var / 200.0) * 50.0)
        # Lighting factor: 0 - 30 points (optimal ~ 128)
        light_dist = abs(mean_brightness - 128.0)
        light_factor = max(0.0, 30.0 - (light_dist / 128.0) * 30.0)
        # Contrast factor: 0 - 20 points
        contrast_factor = min(20.0, (contrast_std / 50.0) * 20.0)

        quality_score = int(round(blur_factor + light_factor + contrast_factor))
        if issues:
            quality_score = min(quality_score, 40)

        allow_analysis = len(issues) == 0

        # Build user-friendly summary guidance
        if not guidance:
            guidance_msg = "Image quality is optimal for dermatological lesion analysis."
        else:
            guidance_msg = " ".join(guidance)

        return {
            "agent": self.name,
            "version": self.version,
            "is_valid": True,
            "allow_analysis": allow_analysis,
            "quality_score": quality_score,
            "metrics": {
                "width": width,
                "height": height,
                "aspect_ratio": round(aspect_ratio, 2),
                "blur_score": round(laplacian_var, 1),
                "brightness_mean": round(mean_brightness, 1),
                "contrast_std": round(contrast_std, 1),
            },
            "issues": issues,
            "warnings": warnings,
            "guidance": guidance_msg,
        }
