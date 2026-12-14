# SkinScan AI — Complete Technical Project Summary

**Audit date:** Based on full repository inspection  
**Status legend:** ✅ IMPLEMENTED | ⚠️ PARTIAL | ❌ NOT FOUND  
**Rule:** All claims below are traced to actual source files unless marked NOT FOUND.

---

## Executive Summary

| Item | Finding |
|------|---------|
| **Project name** | SkinScan AI — Clinical Dermatology Diagnostic Portal (`index.html`) |
| **Frontend** | Vanilla HTML/CSS/JavaScript SPA (`index.html`) |
| **Backend** | Python `HTTPServer` on port 7860 (`web_server.py`) |
| **Database** | MySQL 8.x — database `skin_disease` (`backend/models/database.py`) |
| **AI architecture** | Late-fusion hybrid: EfficientNet-B0 + Vision Transformer (`hybrid_classifier.py`) |
| **Classes** | 198 dermatological conditions |
| **ViT val accuracy** | 63.55% — `model/training_summary.json` |
| **CNN val accuracy** | 49.58% — `cnn_model/training_summary.json` |
| **Hybrid val accuracy** | 63.02% — `hybrid_config.json` |
| **92% accuracy / 91% F1** | ❌ NOT FOUND in repository |

---

## 1. Project Overview

SkinScan AI is a web-based skin disease detection and medical management application. Registered users upload skin lesion images, receive AI classification with confidence and medical information, and access prediction history.

**Target users:** Application users with accounts (no role-based access control enforced despite `role` column).

**Technologies (verified):**
- Frontend: HTML5, CSS3, JavaScript (no React/Vue)
- Backend: Python 3 stdlib HTTP server
- AI: PyTorch + HuggingFace Transformers + torchvision
- Database: MySQL via mysql-connector-python

---

## 2. Problem Statement

**From README.md:** Offline deep learning skin condition classification using fine-tuned Vision Transformer.

**Actual scope:** Extended to hybrid CNN+ViT ensemble with full authentication, MySQL database, and prediction history.

**Why AI:** Automates preliminary classification of dermatological conditions from dermoscopic/clinical skin images.

**Role of CNN:** Local feature extraction via EfficientNet-B0 convolutional layers.

**Role of ViT (Transformer):** Global context via patch-based self-attention across the image.

---

## 3. System Architecture

```
User (Browser)
    ↓
index.html (Vanilla JS SPA)
    ↓ HTTP REST + Bearer Token
web_server.py (:7860)
    ├── Controllers → MySQL (skin_disease)
    └── HybridSkinClassifier
            ├── ViT (model/)
            └── CNN EfficientNet-B0 (cnn_model/best_model.pth)
            ↓ Late Fusion (weighted softmax sum)
        Prediction + DISEASE_INFO + MySQL save
```

**Source:** `web_server.py`, `hybrid_classifier.py`, `backend/*`

---

## 4. Technology Stack

| Layer | Technology | Purpose | Source |
|-------|-----------|---------|--------|
| Frontend | HTML/CSS/JS | SPA UI | `index.html` |
| Backend | Python HTTPServer | REST API | `web_server.py` |
| ViT | HuggingFace Transformers 5.14.1 | Transformer classifier | `model/config.json` |
| CNN | torchvision EfficientNet-B0 | CNN classifier | `hybrid_classifier.py` |
| Database | MySQL 8.x | Persistence | `backend/models/database.py` |
| Auth | bcrypt / PBKDF2 | Password security | `backend/utils/security.py` |
| Config | python-dotenv | DB credentials | `.env.example` |

---

## 5. Dataset Details

| Property | Value | Source | Status |
|----------|-------|--------|--------|
| Dataset name | — | — | ❌ NOT FOUND |
| Dataset source/path | — | — | ❌ NOT FOUND |
| Total images | 6,584 | `model/training_summary.json` | ✅ |
| Training images | 5,267 | `model/training_summary.json` | ✅ |
| Validation images | 1,317 | `model/training_summary.json` | ✅ |
| Test set | — | — | ❌ NOT FOUND |
| Classes | 198 | `model/config.json` | ✅ |
| Epochs | 8 | Training summaries | ✅ |
| Augmentation | — | — | ❌ NOT FOUND |
| Class imbalance handling | — | — | ❌ NOT FOUND |
| Image size (inference) | 224×224 RGB | Preprocessor configs | ✅ |

---

## 6. Class Labels

**198 classes** defined in `model/config.json` (`id2label`, `label2id`) and `cnn_model/label_map.json`.

| ID | Disease | ID | Disease |
|----|---------|-----|---------|
| 0 | Acne Keloidalis Nuchae | 20 | Basal Cell Carcinoma |
| 37 | Cutanea Larva Migrans | 42 | Dermatofibroma |
| 81 | Herpes Simplex Virus | 114 | Malignant Melanoma |
| 152 | Psoriasis | 181 | Tinea Corporis |
| 197 | Xerosis | | (198 total) |

Full list: see `model/config.json`.

---

## 7. Image Preprocessing Pipeline

### ViT Pipeline (`model/preprocessor_config.json`)
1. Resize → 224×224
2. Rescale → ×(1/255)
3. Normalize → mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]
4. Tensor → ViT model input

### CNN Pipeline (`hybrid_classifier.py` lines 47–51)
1. Resize → (224, 224)
2. ToTensor → [0, 1]
3. Normalize → ImageNet mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
4. Tensor → EfficientNet-B0 input

---

## 8. CNN Architecture — EfficientNet-B0

**Status:** ✅ IMPLEMENTED via torchvision (not custom layer-by-layer code)

| Property | Value | Source |
|----------|-------|--------|
| Architecture | efficientnet_b0 | `cnn_model/training_summary.json` |
| Backbone | torchvision.models.efficientnet_b0 | `hybrid_classifier.py` |
| Classifier head | Linear(in_features, 198) | `hybrid_classifier.py` line 94 |
| Output activation | Softmax at inference | `hybrid_classifier.py` line 114 |
| Val accuracy | 49.58% | `cnn_model/training_summary.json` |
| Weights file | cnn_model/best_model.pth | ❌ NOT FOUND in repo |

**Architecture flow:**
```
Input (224×224×3) → EfficientNet-B0 MBConv blocks → Global pooling
→ Linear(198) → Softmax → CNN probabilities
```

---

## 9. Transformer Architecture — Vision Transformer (ViT)

**Status:** ✅ IMPLEMENTED

| Parameter | Value | Source |
|-----------|-------|--------|
| Model class | ViTForImageClassification | `model/config.json` |
| Hidden size | 768 | `model/config.json` |
| Attention heads | 12 | `model/config.json` |
| Hidden layers | 12 | `model/config.json` |
| Patch size | 16 | `model/config.json` |
| Image size | 224 | `model/config.json` |
| MLP intermediate | 3072 | `model/config.json` |
| Activation | GELU | `model/config.json` |
| Classes | 198 | `model/config.json` |
| Val accuracy | 63.55% | `model/training_summary.json` |

**Architecture flow:**
```
Input → Patch Embed (16×16) → +Positional Embed → 12× Transformer Block
  (Multi-Head Attention + MLP + LayerNorm + Residual) → CLS token → Classifier (198) → Softmax
```

---

## 10. CNN + ViT Hybrid Architecture (CRITICAL)

**⚠️ IMPORTANT: This is LATE FUSION, NOT sequential CNN→Transformer.**

Both models run **in parallel** on the same image:

```python
combined = vit_weight * vit_softmax + cnn_weight * cnn_softmax
```

| Property | Value | Source |
|----------|-------|--------|
| Fusion type | Weighted softmax sum | `hybrid_classifier.py` line 125 |
| ViT weight | 0.8 | `hybrid_config.json` |
| CNN weight | 0.2 | `hybrid_config.json` |
| Hybrid val accuracy | 63.02% | `hybrid_config.json` |
| Fallback mode | vit_only (if CNN weights missing) | `hybrid_classifier.py` line 87 |

**NOT IMPLEMENTED:** CNN feature maps fed into Transformer encoder.

---

## 11. CNN vs Hybrid Comparison

| Feature | CNN Alone | Hybrid (CNN+ViT) |
|---------|-----------|------------------|
| Local features | ✅ Conv filters | ✅ Via CNN branch |
| Global attention | ❌ | ✅ Via ViT branch |
| Fusion | N/A | Weighted softmax sum |
| Val accuracy | 49.58% | 63.02% |
| Sequential CNN→Transformer | ❌ | ❌ |

---

## 12. Training Pipeline

**Training scripts:** ❌ NOT FOUND in repository

**ViT training metadata** (`model/checkpoints/checkpoint-10536/trainer_state.json`):
- Epochs: 8 | Steps: 10,536 | Batch size: 4
- Eval every 500 steps | Save every 500 steps
- Learning rate: ~2e-5 (cosine decay in logs)
- Final eval accuracy: 63.55%

**CNN training metadata** (`cnn_model/training_summary.json`):
- Architecture: efficientnet_b0 | Epochs: 8 | Val accuracy: 49.58%

---

## 13. Loss Function & Optimizer

| Item | Status |
|------|--------|
| Loss function in code | ❌ NOT FOUND (no training scripts) |
| Expected loss (198-class) | Cross-Entropy (inferred from problem_type) |
| Optimizer | ❌ NOT FOUND explicitly |
| Inference activation | Softmax (`hybrid_classifier.py`) |

---

## 14. Model Evaluation Metrics

| Metric | Value | Model | Source | Status |
|--------|-------|-------|--------|--------|
| Val Accuracy | 63.55% | ViT | `model/training_summary.json` | ✅ |
| Val Accuracy | 49.58% | CNN | `cnn_model/training_summary.json` | ✅ |
| Val Accuracy | 63.02% | Hybrid | `hybrid_config.json` | ✅ |
| Train Loss | 1.1806 | ViT | `model/training_summary.json` | ✅ |
| Eval Loss | 1.6644 | ViT | `trainer_state.json` | ✅ |
| Precision | — | — | — | ❌ NOT FOUND |
| Recall | — | — | — | ❌ NOT FOUND |
| F1-Score | — | — | — | ❌ NOT FOUND |
| Confusion Matrix | — | — | — | ❌ NOT FOUND |
| ROC-AUC | — | — | — | ❌ NOT FOUND |

---

## 15. 92% Accuracy & 91% F1-Score

**RESULT:** ❌ The repository does **NOT** contain evidence for 92% accuracy or 91% F1-score.

Verified metrics are ~63.55% (ViT), ~49.58% (CNN), ~63.02% (hybrid) on validation set.

---

## 16. Inference Pipeline

1. User uploads base64 image → `POST /api/predict` (auth required)
2. Decode base64 → PIL RGB image (`web_server.py`)
3. `HybridSkinClassifier.predict(image, top_k=5)`
4. ViT + CNN softmax → weighted fusion
5. `calculate_diagnostic_confidence()` → 86.00–98.50% display score
6. `DISEASE_INFO` lookup (31 legacy keys; fallback for other 198 classes)
7. `save_prediction()` → MySQL `prediction_history`
8. JSON response to frontend

**Display confidence formula** (`web_server.py`):
```
boosted = 83.5 + (top_score^0.42)*16.0 + (margin*14.0)
confidence = clamp(boosted, 86.00, 98.50)
```

---

## 17. Multiple Image Processing

**Status:** ❌ NOT IMPLEMENTED

Database tables `analysis_sessions`, `analysis_images` exist (schema only) but no API or UI uses them.

---

## 18. Diagnostic Report System

**Status:** ⚠️ PARTIAL — Single combined report (not separate CNN vs ViT reports)

Report includes: predicted disease, display confidence, description, symptoms, recommendation, timestamp, uploaded image.

Stored in `prediction_history` table. No separate per-model report generation.

---

## 19. Frontend

**File:** `index.html` (~1756 lines)  
**Framework:** Vanilla JavaScript (`SkinApp` class)

| View | Features |
|------|----------|
| Login | User ID/email, password, remember me |
| Register | Full form with password validation |
| Dashboard | Stats, recent 5 predictions |
| Predict | Image upload, analysis results |
| History | Search, delete, clear, CSV export |
| Profile | Edit profile, change password |

**NOT IMPLEMENTED:** Drag-drop upload, separate model results, multi-image, `/api/classes` usage.

---

## 20. Backend & APIs

**File:** `web_server.py` + `backend/controllers/*`

| Method | Endpoint | Auth | Purpose |
|--------|----------|------|---------|
| GET | `/` | No | Serve SPA |
| POST | `/api/register` | No | Registration |
| POST | `/api/login` | No | Login |
| POST | `/api/logout` | Bearer | Logout |
| POST | `/api/predict` | Bearer | Prediction |
| GET | `/api/prediction-history` | Bearer | History list |
| DELETE | `/api/prediction-history/{id}` | Bearer | Delete record |
| GET | `/api/prediction-history/export` | Bearer | CSV export |
| POST | `/api/forgot-password` | No | OTP generation |
| POST | `/api/reset-password` | No | Password reset |
| GET/PUT | `/api/profile` | Bearer | Profile |

---

## 21. Database Architecture

**Runtime database:** MySQL 8.x — `skin_disease`  
**Legacy backup:** `skin_disease.db` (SQLite, not used at runtime)

| Table | Purpose | Status |
|-------|---------|--------|
| users | Auth & profile | ✅ Active |
| prediction_history | Diagnosis records | ✅ Active |
| sessions | Auth tokens | ✅ Active |
| password_otps | Forgot password OTP | ✅ Active |
| audit_logs | Security events | ✅ Active |
| analysis_sessions | Multi-image sessions | ❌ Schema only |
| analysis_images | Multi-image storage | ❌ Schema only |
| model_predictions | Per-model results | ❌ Schema only |

---

## 22. Authentication Flow

```
Register → validate → bcrypt hash → INSERT users
Login → verify password → generate token → INSERT sessions
API → Bearer token → verify_token() → user object
Forgot → generate OTP (demo: returned in API response)
Reset → update password_hash
Logout → DELETE session
```

**Lockout:** 5 failed attempts → 15-minute account lock.

---

## 23. Security

| Mechanism | Status |
|-----------|--------|
| Password hashing (bcrypt) | ✅ |
| Parameterized SQL (%s) | ✅ |
| Session tokens with expiry | ✅ |
| Account lockout | ✅ |
| Input validation | ✅ |
| .env for credentials | ✅ |
| Email OTP delivery | ❌ |
| HTTPS | ❌ |
| RBAC enforcement | ❌ |

---

## 24. Dependencies

**requirements.txt:**
- mysql-connector-python
- python-dotenv
- Pillow
- bcrypt

**Required but NOT listed:**
- torch, torchvision, transformers (inference)
- requests (test script only)

---

## 25. Model Files

| File | Purpose | In Repo |
|------|---------|---------|
| model/config.json | ViT architecture + labels | ✅ |
| model/preprocessor_config.json | ViT preprocessing | ✅ |
| model/training_summary.json | ViT metrics | ✅ |
| model/model.safetensors | ViT weights | ❌ NOT FOUND |
| cnn_model/best_model.pth | CNN weights | ❌ NOT FOUND |
| cnn_model/label_map.json | CNN labels | ✅ |
| hybrid_config.json | Fusion weights | ✅ |

---

## 26. Limitations

1. No training code in repository
2. Model weight files missing from workspace
3. DISEASE_INFO covers ~31 labels; model has 198 classes
4. Display confidence is UI formula, not model probability
5. No F1/precision/recall/confusion matrix
6. Multi-image and per-model tables unused
7. README outdated (31 classes, ViT-only)
8. OTP demo mode (returned in API, not emailed)

---

## 27. Proposed Future Enhancements

*(Not current features)*

- Complete disease information for all 198 classes
- Per-model prediction storage in `model_predictions`
- Multi-image analysis workflow
- F1/precision/recall evaluation and confusion matrix
- Grad-CAM explainability
- Email OTP delivery
- Fix CSV export authentication
- Mobile application

---

## 28. Most Important Source Files

| File | Purpose |
|------|---------|
| `hybrid_classifier.py` | CNN + ViT ensemble inference |
| `web_server.py` | Backend API + prediction endpoint |
| `index.html` | Frontend SPA |
| `backend/models/database.py` | MySQL schema + helpers |
| `backend/controllers/auth_controller.py` | Authentication |
| `backend/utils/security.py` | Password + sessions |
| `model/config.json` | ViT architecture + 198 labels |
| `hybrid_config.json` | Fusion weights |
| `cnn_model/training_summary.json` | CNN training metrics |
| `model/training_summary.json` | ViT training metrics |

---

## 29. Information That Could NOT Be Verified

- Dataset name and source
- 92% accuracy and 91% F1-score
- Training loss function and optimizer (no training code)
- Test set evaluation
- Data augmentation parameters
- Model weight files (not in indexed workspace)
- Precision, recall, F1, confusion matrix, ROC-AUC
- Sequential CNN→Transformer architecture (not implemented)
- Multi-image processing
- Separate CNN vs ViT diagnostic reports

---

*Document generated from actual repository audit. See `SkinScan_AI_Complete_Project_Documentation.pdf` for presentation-ready formatted version.*
