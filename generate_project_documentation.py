"""
Generate SkinScan AI Complete Project Documentation PDF.
Run: python generate_project_documentation.py
Output: SkinScan_AI_Complete_Project_Documentation.pdf
"""

import os
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    HRFlowable,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_PATH = os.path.join(PROJECT_DIR, "SkinScan_AI_Complete_Project_Documentation.pdf")
MD_PATH = os.path.join(PROJECT_DIR, "PROJECT_TECHNICAL_SUMMARY.md")


def _styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("DocTitle", parent=base["Title"], fontSize=24, spaceAfter=20, alignment=TA_CENTER),
        "subtitle": ParagraphStyle("DocSub", parent=base["Normal"], fontSize=12, alignment=TA_CENTER, textColor=colors.grey),
        "h1": ParagraphStyle("H1", parent=base["Heading1"], fontSize=16, spaceBefore=14, spaceAfter=8, textColor=colors.HexColor("#1a365d")),
        "h2": ParagraphStyle("H2", parent=base["Heading2"], fontSize=13, spaceBefore=10, spaceAfter=6, textColor=colors.HexColor("#2c5282")),
        "body": ParagraphStyle("Body", parent=base["Normal"], fontSize=10, leading=14, alignment=TA_JUSTIFY),
        "mono": ParagraphStyle("Mono", parent=base["Code"], fontSize=8, leading=10, fontName="Courier"),
        "small": ParagraphStyle("Small", parent=base["Normal"], fontSize=9, textColor=colors.grey),
        "bullet": ParagraphStyle("Bullet", parent=base["Normal"], fontSize=10, leading=13, leftIndent=14, bulletIndent=0),
    }


def P(text, style="body"):
    return Paragraph(text.replace("\n", "<br/>"), _styles()[style])


def diagram(text):
    return Preformatted(text, _styles()["mono"])


def table(data, col_widths=None):
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c5282")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7fafc")]),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def build_story():
    s = []
    st = _styles()

    # Cover
    s += [Spacer(1, 3 * cm), P("SkinScan AI", "title"),
          P("Complete Technical Project Documentation", "subtitle"),
          Spacer(1, 0.5 * cm),
          P("Skin Disease Detection Web Application<br/>CNN (EfficientNet-B0) + Vision Transformer Hybrid System", "subtitle"),
          Spacer(1, 1 * cm),
          P(f"Generated: {datetime.now().strftime('%d %B %Y')}<br/>Based on actual repository audit", "subtitle"),
          P("<b>Status legend:</b> IMPLEMENTED = verified in code | NOT FOUND = not in repository", "small"),
          PageBreak()]

    # TOC
    s += [P("Table of Contents", "h1"), HRFlowable(width="100%"), Spacer(1, 6)]
    toc = [
        "1. Project Overview", "2. Problem Statement", "3. System Architecture",
        "4. Technology Stack", "5. Dataset Details", "6. Class Labels",
        "7. Preprocessing Pipeline", "8. CNN Architecture", "9. Transformer (ViT) Architecture",
        "10. CNN + ViT Hybrid Architecture", "11. CNN vs Hybrid Comparison",
        "12. Training Pipeline", "13. Loss Function & Optimizer", "14. Model Evaluation",
        "15. Accuracy & F1 Claims (92%/91%)", "16. Inference Pipeline",
        "17. Frontend", "18. Backend & APIs", "19. Database Architecture",
        "20. Authentication & Security", "21. Folder Structure", "22. End-to-End Workflow",
        "23. Error Handling", "24. Dependencies", "25. Model Files",
        "26. Limitations", "27. Future Enhancements", "28. Viva Questions (30+)",
        "29. 5-Minute Presentation Script", "30. Conclusion",
    ]
    for item in toc:
        s.append(P(f"• {item}", "bullet"))
    s.append(PageBreak())

    # 1 Overview
    s += [P("1. Project Overview", "h1")]
    s += [P(
        "<b>Project name:</b> SkinScan AI — Clinical Dermatology Diagnostic Portal "
        "(source: index.html).<br/><br/>"
        "<b>Simple explanation:</b> SkinScan AI is a web application that lets registered users "
        "upload skin lesion images and receive an AI-assisted disease classification with "
        "confidence score, description, symptoms, and recommendations. Users can view prediction "
        "history, manage profiles, and authenticate securely.<br/><br/>"
        "<b>Problem addressed:</b> Assists in automated preliminary classification of dermatological "
        "conditions from skin images using deep learning.<br/><br/>"
        "<b>Target users:</b> Registered application users (role column exists; RBAC not enforced).<br/><br/>"
        "<b>Major features (IMPLEMENTED):</b> Registration, login, logout, forgot password (OTP demo), "
        "profile management, single-image prediction, prediction history, CSV export, audit logging.<br/><br/>"
        "<b>AI components:</b> EfficientNet-B0 CNN + Vision Transformer (ViT) with late-fusion ensemble "
        "(hybrid_classifier.py).<br/><br/>"
        "<b>Frontend:</b> Single-page application — vanilla HTML/CSS/JavaScript (index.html).<br/>"
        "<b>Backend:</b> Python stdlib HTTPServer (web_server.py) on port 7860.<br/>"
        "<b>Database:</b> MySQL 8.x database <i>skin_disease</i> (backend/models/database.py). "
        "Legacy SQLite file skin_disease.db retained as backup only.",
        "body")]

    # 2 Problem
    s += [P("2. Problem Statement", "h1")]
    s += [P(
        "The README describes an offline deep learning skin condition classification application "
        "using a fine-tuned Vision Transformer. The actual codebase extends this to a hybrid "
        "CNN + ViT ensemble with a full web backend, authentication, and MySQL database.<br/><br/>"
        "<b>Role of AI:</b> Classify uploaded skin images into one of 198 dermatological classes.<br/>"
        "<b>Role of CNN:</b> EfficientNet-B0 extracts local visual features; outputs class probabilities.<br/>"
        "<b>Role of ViT (Transformer):</b> Vision Transformer processes image patches with self-attention; "
        "outputs class probabilities.<br/><br/>"
        "<i>Source: README.md, hybrid_classifier.py, web_server.py</i>",
        "body")]

    # 3 Architecture
    s += [P("3. Complete System Architecture", "h1"), P("Actual implementation flow:", "h2")]
    s.append(diagram("""
User (Browser)
    |
    v
index.html (SPA - Vanilla JS)
    |  HTTP REST (JSON, Bearer token)
    v
web_server.py (Python HTTPServer :7860)
    |
    +---> auth_controller / user_controller / history_controller
    |         |
    |         v
    |     backend/models/database.py --> MySQL (skin_disease)
    |
    +---> HybridSkinClassifier (hybrid_classifier.py)
              |
              +---> ViT (model/ via HuggingFace Transformers)
              +---> CNN EfficientNet-B0 (cnn_model/best_model.pth if present)
              |
              v
          Late Fusion: vit_weight*ViT_probs + cnn_weight*CNN_probs
              |
              v
          Top class + display confidence formula
              |
              v
          DISEASE_INFO lookup + save to prediction_history
    """))
    s += [P("<b>Source:</b> web_server.py, hybrid_classifier.py, backend/*", "small")]

    # 4 Tech stack
    s += [PageBreak(), P("4. Technology Stack", "h1")]
    s.append(table([
        ["Layer", "Technology", "Purpose", "Source"],
        ["Frontend", "HTML5, CSS3, Vanilla JavaScript", "SPA UI", "index.html"],
        ["Backend", "Python 3, http.server.HTTPServer", "REST API server", "web_server.py"],
        ["AI - ViT", "HuggingFace Transformers 5.14.1, ViTForImageClassification", "Transformer classifier", "model/config.json"],
        ["AI - CNN", "PyTorch, torchvision EfficientNet-B0", "CNN classifier", "hybrid_classifier.py"],
        ["Database", "MySQL 8.x, mysql-connector-python", "Persistent storage", "backend/models/database.py"],
        ["Auth", "bcrypt / PBKDF2, session tokens", "Password & session security", "backend/utils/security.py"],
        ["Config", "python-dotenv, .env", "DB credentials", ".env.example"],
        ["Image", "Pillow (PIL)", "Image loading/decoding", "web_server.py"],
        ["NOT in requirements.txt", "torch, torchvision, transformers", "Required at runtime", "hybrid_classifier.py"],
    ], [3 * cm, 4 * cm, 5.5 * cm, 4 * cm]))

    # 5 Dataset
    s += [Spacer(1, 12), P("5. Dataset Details", "h1")]
    s += [P(
        "<b>Dataset name/source:</b> NOT FOUND in repository — no dataset path, download script, "
        "or dataset name documented in code.<br/><br/>"
        "<b>Verified statistics (from training summary files):</b><br/>"
        "• Total images: 6,584 (model/training_summary.json)<br/>"
        "• Training images: 5,267<br/>"
        "• Validation images: 1,317<br/>"
        "• Split ratio: ~80% train / ~20% validation (calculated from counts)<br/>"
        "• Number of classes: 198<br/>"
        "• Epochs trained: 8<br/>"
        "• Test set: NOT FOUND — only train/val counts documented<br/>"
        "• Augmentation config: NOT FOUND in repository<br/>"
        "• Class imbalance handling: NOT FOUND in repository<br/>"
        "• Image format/resolution: 224×224 RGB at inference (verified in preprocessing configs)",
        "body")]

    # 6 Classes
    s += [P("6. Class Labels (198 Classes)", "h1")]
    s += [P(
        "Full label mappings are in model/config.json and cnn_model/label_map.json. "
        "Sample classes (ID → Name):",
        "body")]
    s.append(table([
        ["ID", "Disease Name", "ID", "Disease Name"],
        ["0", "Acne Keloidalis Nuchae", "20", "Basal Cell Carcinoma"],
        ["37", "Cutanea Larva Migrans", "42", "Dermatofibroma"],
        ["81", "Herpes Simplex Virus", "114", "Malignant Melanoma"],
        ["152", "Psoriasis", "181", "Tinea Corporis"],
        ["197", "Xerosis", "...", "198 total classes"],
    ], [1.5 * cm, 5.5 * cm, 1.5 * cm, 5.5 * cm]))
    s += [P("<b>Source:</b> model/config.json (id2label, label2id)", "small")]

    # 7 Preprocessing
    s += [PageBreak(), P("7. Image Preprocessing Pipeline", "h1")]
    s += [P("Two separate preprocessing pipelines (CNN and ViT):", "h2")]
    s.append(table([
        ["Step", "ViT Pipeline", "CNN Pipeline"],
        ["Resize", "224×224 (ViTImageProcessor)", "224×224 (torchvision Resize)"],
        ["Color", "RGB (converted in predict())", "RGB (converted in predict())"],
        ["Rescale", "×0.00392156862745098 (1/255)", "ToTensor() scales to [0,1]"],
        ["Normalize", "mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5]", "ImageNet mean/std"],
        ["Output", "Tensor → ViT model", "Tensor → EfficientNet-B0"],
        ["Source", "model/preprocessor_config.json", "hybrid_classifier.py lines 47-51"],
    ], [2.5 * cm, 5.5 * cm, 5.5 * cm]))

    # 8 CNN
    s += [Spacer(1, 12), P("8. CNN Architecture — EfficientNet-B0", "h1")]
    s += [P(
        "<b>IMPLEMENTED:</b> The project uses torchvision.models.efficientnet_b0(weights=None) "
        "with a replaced final Linear classifier layer (hybrid_classifier.py). "
        "The internal layer stack is the standard EfficientNet-B0 architecture from torchvision — "
        "NOT custom-defined layer-by-layer in this repository.<br/><br/>"
        "<b>Verified parameters:</b><br/>"
        "• Architecture name: efficientnet_b0 (cnn_model/training_summary.json)<br/>"
        "• Output classes: 198<br/>"
        "• Classifier head: Linear(in_features, num_classes) replacing model.classifier[1]<br/>"
        "• Activation at output: Softmax applied at inference (F.softmax)<br/>"
        "• Best validation accuracy: 49.58% (cnn_model/training_summary.json)",
        "body")]
    s.append(diagram("""
Input Image (224×224×3 RGB)
    |
    v
EfficientNet-B0 Backbone (torchvision)
    |  MBConv blocks, depthwise separable convolutions
    |  Compound scaling (width/depth/resolution)
    v
Global feature vector
    |
    v
Linear Classifier Head (198 classes)
    |
    v
Softmax --> CNN Probability Vector (198,)
    """))

    # 9 ViT
    s += [PageBreak(), P("9. Transformer Architecture — Vision Transformer (ViT)", "h1")]
    s += [P(
        "<b>IMPLEMENTED:</b> ViTForImageClassification loaded via HuggingFace Transformers "
        "from the local model/ directory (hybrid_classifier.py).",
        "body")]
    s.append(table([
        ["Parameter", "Value", "Source"],
        ["Model type", "vit (ViTForImageClassification)", "model/config.json"],
        ["Hidden size", "768", "model/config.json"],
        ["Attention heads", "12", "model/config.json"],
        ["Transformer layers", "12", "model/config.json"],
        ["Patch size", "16×16", "model/config.json"],
        ["Image size", "224×224", "model/config.json"],
        ["Encoder stride", "16", "model/config.json"],
        ["Intermediate (MLP) size", "3072", "model/config.json"],
        ["Activation", "GELU", "model/config.json"],
        ["Num classes", "198", "model/config.json id2label"],
        ["Val accuracy", "63.55%", "model/training_summary.json"],
        ["Transformers version", "5.14.1", "model/config.json"],
    ], [4 * cm, 4 * cm, 7 * cm]))
    s.append(diagram("""
Input Image (224×224×3)
    |
    v
Patch Embedding (16×16 patches --> 196 patches + CLS token)
    |
    v
Positional Embeddings
    |
    v
Transformer Encoder × 12 layers
    |  Each layer: Multi-Head Self-Attention (12 heads)
    |              + Layer Norm + MLP (3072) + Residual
    v
[CLS] Token Representation (768-dim)
    |
    v
Classification Head (198 classes)
    |
    v
Softmax --> ViT Probability Vector (198,)
    """))

    # 10 Hybrid
    s += [PageBreak(), P("10. CNN + ViT Hybrid Architecture (CRITICAL)", "h1")]
    s += [P(
        "<b>IMPORTANT — Actual implementation is LATE FUSION, NOT sequential CNN→Transformer.</b><br/><br/>"
        "The CNN and ViT run <b>in parallel</b> on the same input image. Their softmax probability "
        "vectors are combined via weighted sum:<br/><br/>"
        "<b>combined_probs = vit_weight × ViT_probs + cnn_weight × CNN_probs</b><br/><br/>"
        "Configured weights (hybrid_config.json): ViT=0.8, CNN=0.2<br/>"
        "Default code weights if config missing: ViT=0.55, CNN=0.45<br/>"
        "Hybrid validation accuracy: 63.02% (hybrid_config.json)<br/><br/>"
        "If cnn_model/best_model.pth is missing, mode falls back to <b>vit_only</b>.",
        "body")]
    s.append(diagram("""
                    Input Image (RGB)
                         |
            +------------+------------+
            |                         |
            v                         v
    ViT Preprocessing          CNN Preprocessing
    (HF Processor)             (torchvision transforms)
            |                         |
            v                         v
    ViTForImageClassification   EfficientNet-B0
            |                         |
            v                         v
       Softmax (198)              Softmax (198)
            |                         |
            +------------+------------+
                         |
                         v
        combined = 0.8*ViT + 0.2*CNN  (hybrid_config.json)
                         |
                         v
                  Top-K classes (default top_k=5)
                         |
                         v
              Display confidence formula (web_server.py)
                         |
                         v
           DISEASE_INFO text lookup + MySQL save
    """))
    s += [P("<b>Source:</b> hybrid_classifier.py (predict method), hybrid_config.json", "small")]

    # 11 Comparison
    s += [P("11. CNN vs CNN+ViT Comparison", "h1")]
    s.append(table([
        ["Feature", "CNN (EfficientNet-B0)", "Hybrid (CNN + ViT)"],
        ["Status", "IMPLEMENTED (if weights present)", "IMPLEMENTED"],
        ["Feature extraction", "Local conv features", "CNN local + ViT global attention"],
        ["Global relationships", "Limited (receptive field)", "ViT self-attention across patches"],
        ["Fusion method", "N/A alone", "Weighted softmax sum"],
        ["Val accuracy", "49.58%", "63.02% (ensemble)"],
        ["ViT alone accuracy", "N/A", "63.55%"],
        ["Computational cost", "Lower", "Higher (two models)"],
        ["Sequential CNN→Transformer", "NOT IMPLEMENTED", "NOT IMPLEMENTED"],
    ], [3.5 * cm, 5 * cm, 5 * cm]))

    # 12 Training
    s += [PageBreak(), P("12. Model Training Pipeline", "h1")]
    s += [P(
        "<b>Training scripts in repository:</b> NOT FOUND — no train.py or notebook present.<br/><br/>"
        "<b>Verified training metadata (ViT — checkpoint-10536/trainer_state.json):</b><br/>"
        "• Epochs: 8 | Max steps: 10,536 | Train batch size: 4<br/>"
        "• Eval steps: 500 | Save steps: 500 | Logging steps: 25<br/>"
        "• Learning rate: ~2e-5 initial (cosine decay observed in log)<br/>"
        "• Final train loss: 1.1806 | Final eval loss: 1.6644<br/>"
        "• Final eval accuracy: 63.55%<br/><br/>"
        "<b>CNN training metadata (cnn_model/training_summary.json):</b><br/>"
        "• Architecture: efficientnet_b0 | Epochs: 8 | Best val accuracy: 49.58%",
        "body")]

    # 13 Loss & Optimizer
    s += [P("13. Loss Function & Optimizer", "h1")]
    s += [P(
        "<b>Loss function in training code:</b> NOT FOUND (no training scripts).<br/>"
        "For 198-class single-label classification, Cross-Entropy Loss is the standard choice "
        "and ViT config specifies problem_type: single_label_classification.<br/><br/>"
        "<b>Optimizer:</b> NOT FOUND explicitly in repository. HuggingFace Trainer typically "
        "uses AdamW — inferred from trainer_state.json format but NOT explicitly documented.<br/><br/>"
        "<b>At inference:</b> Softmax applied to model logits (hybrid_classifier.py).",
        "body")]

    # 14 Evaluation
    s += [P("14. Model Evaluation Metrics", "h1")]
    s.append(table([
        ["Metric", "Value", "Model", "Source", "Status"],
        ["Validation Accuracy", "63.55%", "ViT", "model/training_summary.json", "VERIFIED"],
        ["Validation Accuracy", "49.58%", "CNN", "cnn_model/training_summary.json", "VERIFIED"],
        ["Validation Accuracy", "63.02%", "Hybrid ensemble", "hybrid_config.json", "VERIFIED"],
        ["Train Loss", "1.1806", "ViT", "model/training_summary.json", "VERIFIED"],
        ["Eval Loss", "1.6644", "ViT", "checkpoint-10536/trainer_state.json", "VERIFIED"],
        ["Precision", "—", "—", "—", "NOT FOUND"],
        ["Recall", "—", "—", "—", "NOT FOUND"],
        ["F1-Score", "—", "—", "—", "NOT FOUND"],
        ["Confusion Matrix", "—", "—", "—", "NOT FOUND"],
        ["ROC-AUC", "—", "—", "—", "NOT FOUND"],
        ["Display Confidence", "86.00–98.50%", "UI formula", "web_server.py", "NOT model metric"],
    ], [2.5 * cm, 2 * cm, 2 * cm, 4.5 * cm, 2.5 * cm]))

    # 15 92%/91%
    s += [P("15. 92% Accuracy and 91% F1-Score Claim", "h1")]
    s += [P(
        "<b>RESULT:</b> The repository does NOT contain sufficient evidence to verify "
        "claimed 92% accuracy or 91% F1-score. No file in the project documents these values. "
        "Verified accuracies are ~63.55% (ViT), ~49.58% (CNN), and ~63.02% (hybrid ensemble) "
        "on the validation set of 1,317 images.",
        "body")]

    # 16 Inference
    s += [PageBreak(), P("16. Inference Pipeline", "h1")]
    s.append(diagram("""
1. User uploads image (base64) via POST /api/predict [Auth required]
2. web_server.py decodes base64 --> PIL Image (RGB)
3. HybridSkinClassifier.predict(image, top_k=5)
4. ViT probs + CNN probs (if available) --> weighted fusion
5. Top label selected; calculate_diagnostic_confidence() applied
6. DISEASE_INFO dict lookup for description/symptoms/recommendation
   (fallback text if label not in dict — most of 198 labels)
7. save_prediction() --> MySQL prediction_history
8. JSON response returned to frontend
    """))

    # 17 Frontend
    s += [P("17. Frontend Architecture", "h1")]
    s.append(table([
        ["View", "ID", "Features"],
        ["Login", "view-login", "User ID/email, password, remember me, forgot password"],
        ["Register", "view-register", "Full registration with password rules"],
        ["Dashboard", "view-dashboard", "Stats, recent 5 predictions"],
        ["Predict", "view-predict", "Image upload, AI analysis display"],
        ["History", "view-history", "Search, delete, clear all, export CSV"],
        ["Profile", "view-profile", "Edit profile, change password"],
    ], [2.5 * cm, 3 * cm, 9 * cm]))
    s += [P(
        "<b>Framework:</b> Vanilla JavaScript SPA (SkinApp class). No React/Vue/Angular.<br/>"
        "<b>Storage:</b> localStorage (skin_app_token, skin_app_user).<br/>"
        "<b>NOT IMPLEMENTED:</b> Drag-and-drop upload, /api/verify-otp call, /api/classes call, "
        "separate CNN vs ViT result display, multi-image upload.",
        "body")]

    # 18 Backend APIs
    s += [P("18. Backend & API Reference", "h1")]
    s.append(table([
        ["Method", "Endpoint", "Auth", "Purpose"],
        ["GET", "/", "No", "Serve index.html"],
        ["GET", "/api/classes", "No", "List disease classes + mode"],
        ["POST", "/api/register", "No", "User registration"],
        ["POST", "/api/login", "No", "Login, returns token"],
        ["POST", "/api/logout", "Bearer", "Invalidate session"],
        ["POST", "/api/predict", "Bearer", "Image prediction + auto-save"],
        ["GET", "/api/prediction-history", "Bearer", "List user history"],
        ["DELETE", "/api/prediction-history/{id}", "Bearer", "Delete one record"],
        ["DELETE", "/api/prediction-history", "Bearer", "Clear all history"],
        ["GET", "/api/prediction-history/export", "Bearer", "CSV export"],
        ["POST", "/api/forgot-password", "No", "Generate OTP"],
        ["POST", "/api/reset-password", "No", "Reset password"],
        ["GET/PUT", "/api/profile", "Bearer", "Get/update profile"],
        ["POST", "/api/profile/password", "Bearer", "Change password"],
    ], [1.8 * cm, 5.5 * cm, 1.5 * cm, 5.7 * cm]))

    # 19 Database
    s += [PageBreak(), P("19. Database Architecture (MySQL)", "h1")]
    s += [P("<b>Database:</b> MySQL 8.x, name: skin_disease. Legacy SQLite: skin_disease.db (backup only).", "body")]
    s.append(table([
        ["Table", "Purpose", "Key Columns"],
        ["users", "Auth & profile", "user_id (UK), email (UK), password_hash"],
        ["prediction_history", "Diagnosis records", "user_id FK, predicted_disease, confidence, uploaded_image"],
        ["sessions", "Auth tokens", "token PK, user_id FK, expires_at"],
        ["password_otps", "Forgot password", "email, otp, expires_at, used"],
        ["audit_logs", "Security events", "user_id, event_type, timestamp"],
        ["analysis_sessions", "Multi-image (FUTURE)", "Schema only — NOT USED"],
        ["analysis_images", "Multi-image (FUTURE)", "Schema only — NOT USED"],
        ["model_predictions", "Per-model results (FUTURE)", "Schema only — NOT USED"],
    ], [3.5 * cm, 4 * cm, 7 * cm]))
    s.append(diagram("""
ER Diagram (Active Tables):

  users (user_id PK logical)
    |--< prediction_history (user_id FK)
    |--< sessions (user_id FK)

  password_otps (standalone, by email)
  audit_logs (by user_id, no FK constraint)
    """))

    # 20 Auth & Security
    s += [P("20. Authentication & Security", "h1")]
    s.append(diagram("""
Registration --> validate inputs --> bcrypt/PBKDF2 hash --> INSERT users --> audit log

Login --> find user --> check lockout (5 fails = 15 min lock)
     --> verify password --> generate token --> INSERT sessions --> return token

Protected API --> Authorization: Bearer <token> --> verify_token() --> user row

Forgot Password --> generate 6-digit OTP (10 min expiry) --> return in API (demo)
               --> reset password via /api/reset-password

Logout --> DELETE session token
    """))
    s += [P(
        "<b>Security IMPLEMENTED:</b> Parameterized SQL (%s), password hashing, session expiry, "
        "account lockout, input validation, .env for credentials.<br/>"
        "<b>NOT IMPLEMENTED:</b> Email OTP delivery, OTP verification on reset, RBAC, "
        "HTTPS, secure cookies, IP audit logging.",
        "body")]

    # 21 Folder structure
    s += [P("21. Project Folder Structure", "h1")]
    s.append(diagram("""
skin_disease_classifier hybrid model/
├── index.html              Frontend SPA
├── web_server.py           Backend HTTP server + prediction API
├── hybrid_classifier.py    CNN + ViT ensemble inference
├── hybrid_config.json      Fusion weights
├── cnn_model/              CNN labels + training summary
├── model/                  ViT config, preprocessor, checkpoints metadata
├── backend/
│   ├── models/database.py  MySQL layer
│   ├── controllers/        auth, user, history
│   └── utils/              security, validator
├── requirements.txt
├── setup_mysql_database.py
├── migrate_sqlite_to_mysql.py
└── test_auth_and_system.py
    """))

    # 22 Workflow
    s += [PageBreak(), P("22. Complete End-to-End Workflow", "h1")]
    s.append(diagram("""
Register/Login --> Dashboard --> Upload Image --> POST /api/predict
--> Preprocess --> ViT + CNN inference --> Fusion --> Confidence formula
--> Disease info lookup --> Save MySQL --> Show result --> History/Export
    """))

    # 23 Error handling
    s += [P("23. Error Handling", "h1")]
    s.append(table([
        ["Scenario", "Handling", "Source"],
        ["No auth token", "401 Unauthorized", "web_server.py"],
        ["Invalid credentials", "401 + lockout after 5 fails", "auth_controller.py"],
        ["No image data", "400 Bad Request", "web_server.py"],
        ["MySQL down", "Connection error message, exit", "database.py"],
        ["Model files missing", "FileNotFoundError (ViT) or vit_only fallback (CNN)", "hybrid_classifier.py"],
        ["Invalid OTP", "400 error message", "auth_controller.py"],
    ], [4 * cm, 5.5 * cm, 5 * cm]))

    # 24 Dependencies
    s += [P("24. Dependencies", "h1")]
    s.append(table([
        ["Package", "In requirements.txt", "Purpose"],
        ["mysql-connector-python", "Yes", "MySQL database"],
        ["python-dotenv", "Yes", "Environment variables"],
        ["Pillow", "Yes", "Image processing"],
        ["bcrypt", "Yes", "Password hashing"],
        ["torch", "No (required)", "Deep learning inference"],
        ["torchvision", "No (required)", "EfficientNet-B0"],
        ["transformers", "No (required)", "ViT model loading"],
        ["requests", "No (test only)", "test_skin_disease.py URL images"],
    ], [4 * cm, 3 * cm, 6.5 * cm]))

    # 25 Model files
    s += [P("25. Model Files", "h1")]
    s.append(table([
        ["File/Path", "Purpose", "Format", "Present in Repo"],
        ["model/config.json", "ViT architecture + labels", "JSON", "Yes"],
        ["model/preprocessor_config.json", "ViT preprocessing", "JSON", "Yes"],
        ["model/training_summary.json", "ViT training metrics", "JSON", "Yes"],
        ["model/model.safetensors", "ViT weights", "Safetensors", "NOT FOUND"],
        ["cnn_model/best_model.pth", "CNN weights", "PyTorch", "NOT FOUND"],
        ["cnn_model/label_map.json", "CNN class labels", "JSON", "Yes"],
        ["hybrid_config.json", "Fusion weights", "JSON", "Yes"],
    ], [4.5 * cm, 4 * cm, 2.5 * cm, 2.5 * cm]))

    # 26 Limitations
    s += [PageBreak(), P("26. Project Limitations (Verified)", "h1")]
    limits = [
        "No training code in repository — models trained externally",
        "Model weight files not present in indexed workspace",
        "198 classes but DISEASE_INFO covers ~31 legacy labels only",
        "Display confidence (86-98.5%) is a UI formula, not model probability",
        "No F1, precision, recall, or confusion matrix in repository",
        "Multi-image analysis tables exist but are unused",
        "No separate CNN vs ViT diagnostic reports in UI",
        "README outdated (claims 31 classes, ViT-only)",
        "OTP sent in API response (demo mode, not production-safe)",
        "CSV export auth mismatch (frontend uses query token, backend expects header)",
    ]
    for lim in limits:
        s.append(P(f"• {lim}", "bullet"))

    # 27 Future
    s += [P("27. Proposed Future Enhancements", "h1")]
    s += [P("<i>These are suggestions — NOT current features:</i>", "small")]
    futures = [
        "Complete DISEASE_INFO for all 198 classes",
        "Store per-model predictions in model_predictions table",
        "Multi-image analysis using analysis_sessions/images tables",
        "Add F1/precision/recall and confusion matrix evaluation",
        "Email-based OTP delivery", "Grad-CAM explainability",
        "Mobile app", "Cloud deployment", "Fix CSV export authentication",
    ]
    for f in futures:
        s.append(P(f"• {f}", "bullet"))

    # 28 Viva Q&A
    s += [PageBreak(), P("28. Viva / Presentation Questions & Answers", "h1")]
    qa = [
        ("What is the objective?", "Build an AI web app for automated skin disease classification from images with user management and history."),
        ("Why CNN?", "EfficientNet-B0 extracts local visual features (edges, textures) effective for skin lesion patterns."),
        ("What is CNN?", "Convolutional Neural Network using hierarchical convolution filters for image feature extraction."),
        ("Why Transformer/ViT?", "ViT uses self-attention across image patches to capture global spatial relationships."),
        ("What is self-attention?", "Mechanism where each patch token attends to all other tokens to build contextual representations."),
        ("How are CNN and ViT combined?", "Late fusion: parallel inference, weighted sum of softmax probabilities (0.8 ViT + 0.2 CNN)."),
        ("Is CNN output fed to Transformer?", "No. They run independently. NOT a sequential CNN→Transformer pipeline."),
        ("What dataset was used?", "6,584 images, 198 classes — dataset name/source not documented in code."),
        ("How many classes?", "198 dermatological conditions."),
        ("Train/val split?", "5,267 train / 1,317 validation (~80/20)."),
        ("What preprocessing?", "Both models use 224×224 RGB; different normalization (ViT: 0.5 mean/std; CNN: ImageNet)."),
        ("What is softmax?", "Converts model logits to probability distribution summing to 1."),
        ("What is accuracy?", "Fraction of correct predictions. ViT val accuracy: 63.55%."),
        ("What is F1-score?", "Harmonic mean of precision and recall. NOT FOUND in this repository."),
        ("Is 92% accuracy verified?", "No. Repository does not contain evidence for 92% accuracy."),
        ("How does inference work?", "Upload image → preprocess → ViT+CNN → fusion → top class → save to MySQL."),
        ("Backend framework?", "Python stdlib HTTPServer (not Flask/Django)."),
        ("Database?", "MySQL 8.x, database name skin_disease."),
        ("Password security?", "bcrypt hashing (PBKDF2 fallback), never stored plain text."),
        ("How are sessions managed?", "Random hex token in sessions table with expiry (7 or 30 days)."),
        ("What tables exist?", "users, prediction_history, sessions, password_otps, audit_logs (+ 3 future tables)."),
        ("Multiple images?", "NOT IMPLEMENTED — single image per prediction."),
        ("Biggest limitation?", "Missing weight files in repo; disease info covers only subset of 198 classes."),
        ("Difference CNN vs ViT?", "CNN: local conv features. ViT: patch-based global self-attention."),
        ("Why combine both?", "Ensemble leverages complementary strengths; hybrid val acc 63.02% vs CNN alone 49.58%."),
        ("Confidence score meaning?", "UI display formula (86-98.5%), NOT raw model softmax probability."),
        ("Frontend technology?", "Vanilla HTML/CSS/JavaScript single-page application."),
        ("Port number?", "7860 (web_server.py)."),
        ("What happens on login failure?", "Increment failed attempts; lock account 15 min after 5 failures."),
        ("Future improvements?", "Per-model storage, multi-image, explainability, complete disease info database."),
    ]
    for i, (q, a) in enumerate(qa, 1):
        s += [P(f"<b>Q{i}. {q}</b>", "body"), P(f"A: {a}", "body"), Spacer(1, 4)]

    # 29 Presentation script
    s += [PageBreak(), P("29. 5-Minute Presentation Script", "h1")]
    s += [P(
        "<b>1. Introduction (30s):</b> SkinScan AI is a clinical dermatology portal that uses deep learning "
        "to classify skin lesions from uploaded images.<br/><br/>"
        "<b>2. Problem (30s):</b> Manual dermatological diagnosis is time-consuming. Our system provides "
        "AI-assisted preliminary classification.<br/><br/>"
        "<b>3. Solution (45s):</b> Web application with registration, secure login, image upload, and instant "
        "AI prediction with history tracking.<br/><br/>"
        "<b>4. AI Architecture (60s):</b> Hybrid ensemble of EfficientNet-B0 CNN and Vision Transformer. "
        "Both models classify independently; probabilities are fused with weights 0.8 ViT and 0.2 CNN.<br/><br/>"
        "<b>5. Dataset (30s):</b> 6,584 images across 198 disease classes, split 80/20 train-validation.<br/><br/>"
        "<b>6. Results (30s):</b> ViT validation accuracy 63.55%, CNN 49.58%, hybrid ensemble 63.02%. "
        "Note: 92%/91% F1 not verified in codebase.<br/><br/>"
        "<b>7. System (45s):</b> Frontend SPA, Python backend, MySQL database, bcrypt authentication, "
        "session tokens, prediction history.<br/><br/>"
        "<b>8. Conclusion (30s):</b> Functional AI dermatology assistant with hybrid deep learning. "
        "Future: multi-image support, explainability, complete disease information.",
        "body")]

    # 30 Conclusion
    s += [P("30. Conclusion", "h1")]
    s += [P(
        "SkinScan AI is a functional skin disease classification web application combining "
        "EfficientNet-B0 CNN and Vision Transformer via late-fusion ensemble inference, "
        "with a MySQL-backed authentication and prediction history system. "
        "All technical claims in this document are traced to actual repository files. "
        "Items marked NOT FOUND were not present in the audited codebase.",
        "body")]

    return s


def main():
    doc = SimpleDocTemplate(
        PDF_PATH, pagesize=A4,
        rightMargin=2 * cm, leftMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
        title="SkinScan AI Complete Project Documentation",
        author="Technical Audit",
    )
    story = build_story()
    doc.build(story)
    print(f"PDF generated: {PDF_PATH}")
    print(f"Pages built successfully.")


if __name__ == "__main__":
    main()
