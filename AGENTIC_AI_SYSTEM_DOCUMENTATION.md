# Agentic AI Skin Health Assessment & Clinical Decision-Support System
## Final-Year Engineering Project Technical Documentation & Architecture Specification

**Project Title:** Agentic AI-Based Skin Health Assessment and Clinical Decision-Support System  
**Base Architecture:** Hybrid Vision Transformer (ViT-B/16) + EfficientNet-B0 CNN late-fusion ensemble  
**Deployment Environment:** Python 3.12, PyTorch (CPU/CUDA), MySQL 8.x, Vanilla JS SPA, ReportLab  
**Date:** October 2026  

---

## 1. Executive Summary & Architecture Evolution

### 1.1 Previous System (Baseline)
The initial repository provided a pure image classification utility:
- **Client:** Static single-page application submitting a raw base64 image via `POST /api/predict`.
- **Model:** HAM10000 7-class late-fusion hybrid model (ViT + EfficientNet-B0), producing top-1 confidence scores.
- **Limitations:**
  - Zero image quality validation (blurry, dark, out-of-scope images were blindly classified).
  - No patient symptom context or alarm feature screening.
  - No clinical triage logic: serious malignancies (Melanoma) with dangerous symptoms were treated identically to benign keratoses.
  - Hallucination / over-confidence risks: Softmax confidence was displayed as if it were a diagnostic certainty.
  - Absence of evidence-based medical literature grounding.

### 1.2 Upgraded System (Agentic AI Upgrade)
The system has been transformed into a **10-step bounded agentic decision-support ecosystem** coordinated by a central deterministic state-machine orchestrator. It combines deterministic computer vision, deep learning, clinical safety rules engines, evidence-based medical knowledge retrieval (RAG), and dynamic PDF report generation.

```mermaid
graph TD
    User([User / Patient]) -->|Photo + Symptoms| Gateway[API Gateway / Web Server]
    Gateway --> Orchestrator[Agentic Orchestration Layer]

    subgraph "Phase 1: Pre-Flight Safety"
        Orchestrator -->|Step 2| PreScreen[Emergency Symptom Pre-Screen]
        PreScreen -->|Anaphylaxis / SJS Red Flags| EmergencyHalt[Emergency Triage Alert & Immediate Redirection]
        Orchestrator -->|Step 3| Agent1[Agent 1: Image Quality Assessment Agent]
        Agent1 -->|Blur/Dark/Contrast Fail| RetakeHalt[Image Rejection & Retake Guidance]
    end

    subgraph "Phase 2: Multimodal Analysis"
        Agent1 -->|Pass Quality| Agent2[Agent 2: Skin Image Analysis Agent]
        Agent2 -->|ViT + CNN Ensemble| Classification[7-Class Softmax + Shannon Entropy & Margin Uncertainty]
        Orchestrator -->|Step 6| Agent3[Agent 3: Symptom Intake & Concordance Agent]
        Agent3 --> ConcordanceScore[Symptom Concordance Analysis]
    end

    subgraph "Phase 3: Clinical Triage & Knowledge Grounding"
        Classification & ConcordanceScore --> Agent4[Agent 4: Medical Warning-Sign & Triage Agent]
        Agent4 -->|Safety Priority Rules| TriageLevel{Triage Level Determination}
        TriageLevel -->|Emergency / Red Flags| TriageEmerg[1. Emergency Medical Assessment]
        TriageLevel -->|Concerning / ABCDE| TriagePrompt[2. Prompt Dermatological Evaluation]
        TriageLevel -->|Persistent / Lesion| TriageRoutine[3. Routine Medical Consultation]
        TriageLevel -->|Low Risk / Minor| TriageGeneral[4. General Educational Guidance]

        Classification --> Agent5[Agent 5: Medical Knowledge Retrieval Agent - RAG]
        Agent5 --> TrustedKB[(Peer-Reviewed KB: DermNet NZ, BAD, WHO, ICMR)]
    end

    subgraph "Phase 4: Synthesis & Reporting"
        TriageLevel & TrustedKB --> Agent6[Agent 6: Explanation & Care Guidance Agent]
        Agent6 --> MultiAgentEvidence[Reconciliation & Care Synthesis]
        MultiAgentEvidence --> Agent7[Agent 7: Report Generation Agent]
        Agent7 --> PDFEngine[ReportLab Publication-Grade PDF Engine]
        Agent7 --> MySQLDB[(MySQL Database: agentic_assessments)]
    end

    PDFEngine --> Download[Downloadable Clinical Summary PDF]
    MySQLDB --> Dashboard[Patient / Clinician Assessment Dashboard]
```

---

## 2. Agentic Workflow Specification (10 Bounded Steps)

1. **Step 1: Ingestion & Schema Validation**  
   Validates base64 data URLs, extracts MIME types, ensures payload integrity.
2. **Step 2: Emergency Symptom Pre-Screen**  
   Deterministic safety guard checking for immediate life threats (anaphylaxis, airway compromise, severe mucosal blistering / Stevens-Johnson Syndrome). Halts routine execution immediately if triggered.
3. **Step 3: Image Quality Assessment (Agent 1)**  
   Deterministic computer vision evaluation:
   - Blur detection via variance of Laplacian ($\sigma^2 < 12.0$).
   - Illumination check via mean pixel luminance ($18 < \mu < 240$).
   - Contrast check via standard deviation ($\sigma > 12.0$).
   - Resolution ($W, H \ge 100\text{px}$) and aspect ratio constraints ($0.25 \le AR \le 4.0$).
   Rejects poor images and provides actionable retake guidance.
4. **Step 4: Quality Gate Decision**  
   If image quality fails, halts pipeline with `QUALITY_REJECTED`. No disease classification is run on invalid photos.
5. **Step 5: Multimodal Image Analysis (Agent 2)**  
   Invokes the hybrid ViT-B/16 + EfficientNet-B0 classifier. Computes raw probabilities, top candidate rankings, Shannon entropy ($H = -\sum p_i \ln p_i$), and top-2 margin confidence. Flags epistemic uncertainty when entropy $> 1.40$ or margin $< 0.15$.
6. **Step 6: Symptom Analysis & Concordance (Agent 3)**  
   Evaluates user symptoms (duration, evolution, itch, pain, bleeding, ulceration) against candidate disease profiles. Identifies clinical alarm features (e.g., ulceration, rapid evolution).
7. **Step 7: Medical Warning-Sign & Triage (Agent 4)**  
   **Safety-first deterministic rules engine.** Assesses ABCDE signs, bleeding, rapid growth, systemic symptoms. **Deterministic rule:** A benign or low-risk model prediction is strictly forbidden from overriding clinical warning signs.
8. **Step 8: Grounded Medical Knowledge Retrieval (Agent 5 - RAG)**  
   Queries a curated knowledge corpus with ICD-11 codes, clinical descriptions, evidence-based therapies, and peer-reviewed citations (British Association of Dermatologists, DermNet NZ, WHO, ICMR).
9. **Step 9: Evidence Reconciliation & Explanation (Agent 6)**  
   Synthesizes image findings, symptom concordance, triage category, and medical references into patient-accessible language and questions for doctors. Formulates explicit uncertainty statements if discordance exists.
10. **Step 10: Report Generation & Secure Archiving (Agent 7)**  
    Compiles structured assessment payload, generates high-resolution clinical PDF via ReportLab, and writes record to MySQL `agentic_assessments` table linked to authenticated user.

---

## 3. Supported Model Classes & Evaluation

The active classifier is trained on the standard international **HAM10000** dermatology benchmark dataset (10,015 dermatoscopic images across 7 diagnostic categories):

| Disease Code | Diagnostic Category | Medical Significance | ICD-11 Code | Preprocessing Requirements |
|---|---|---|---|---|
| **akiec** | Actinic Keratosis / Bowen's Disease | Precancerous / Intraepithelial Carcinoma | 2F20 | $224 \times 224$ RGB, ImageNet Normalize |
| **bcc** | Basal Cell Carcinoma | Malignant Non-Melanoma Skin Cancer | 2C32 | $224 \times 224$ RGB, ImageNet Normalize |
| **bkl** | Benign Keratosis (Solar Lentigo / Seborrheic) | Benign Keratinocyte Proliferation | 2F22 | $224 \times 224$ RGB, ImageNet Normalize |
| **df** | Dermatofibroma | Benign Histiocytoma | 2F30 | $224 \times 224$ RGB, ImageNet Normalize |
| **mel** | Melanoma | High-Grade Malignant Melanocytic Neoplasm | 2C30 | $224 \times 224$ RGB, ImageNet Normalize |
| **nv** | Melanocytic Nevi (Common Mole) | Benign Melanocytic Lesion | 2F21 | $224 \times 224$ RGB, ImageNet Normalize |
| **vasc** | Vascular Lesion (Hemangioma / Angiokeratoma) | Benign Vascular Malformation | 2F31 | $224 \times 224$ RGB, ImageNet Normalize |

### Documented Model Performance (Held-out Test Set)
- **Architecture:** Hybrid Late-Fusion (80% ViT-B/16 + 20% EfficientNet-B0)
- **Overall Test Accuracy:** **87.23%**
- **Macro F1 Score:** **79.02%**
- **Test Loss:** 0.3842

---

## 4. Database Schema Upgrades

New table added to MySQL (`skin_disease` database) via `backend/models/database.py`:

```sql
CREATE TABLE IF NOT EXISTS agentic_assessments (
    id INT AUTO_INCREMENT PRIMARY KEY,
    assessment_id VARCHAR(50) UNIQUE NOT NULL,
    user_id VARCHAR(255) NOT NULL,
    triage_level VARCHAR(50) NOT NULL,
    predicted_disease VARCHAR(255) NOT NULL,
    confidence DOUBLE NOT NULL,
    quality_score INT DEFAULT 0,
    symptoms_json TEXT,
    execution_trace_json LONGTEXT,
    report_json LONGTEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_agentic_assessments_user_id (user_id),
    INDEX idx_agentic_assessments_aid (assessment_id),
    CONSTRAINT fk_agentic_assessments_user
        FOREIGN KEY (user_id) REFERENCES users (user_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
```

---

## 5. API Reference

### 5.1 POST `/api/assessment/quality-check`
Pre-flight deterministic image quality check before running heavyweight model inferences.
- **Request:** `{"image": "data:image/jpeg;base64,..."}`
- **Response:**
  ```json
  {
    "agent": "Image Quality Assessment Agent",
    "is_valid": true,
    "allow_analysis": true,
    "quality_score": 92,
    "metrics": {"blur_score": 142.5, "brightness_mean": 138.2, "contrast_std": 48.6, "width": 600, "height": 450},
    "issues": [],
    "guidance": "Image quality is optimal for dermatological analysis."
  }
  ```

### 5.2 POST `/api/assessment/run`
Coordinates complete 10-step agentic assessment. Requires user authentication (`Authorization: Bearer <token>`).
- **Request:**
  ```json
  {
    "image": "data:image/jpeg;base64,...",
    "symptoms": {
      "primary_concern": "Dark asymmetrical mole on upper back",
      "duration": "months",
      "evolution": "rapidly_growing",
      "itching": "mild",
      "pain": "none",
      "bleeding": "yes",
      "alarm_symptoms": ["bleeding_lesion"]
    }
  }
  ```
- **Response:** Contains `assessment_id`, `workflow_state`, `triage`, `guidance`, `report`, and `execution_trace`.

### 5.3 GET `/api/assessment/{assessment_id}/pdf`
Streams a formatted clinical PDF report. Supports authorization header or `?token=<jwt_token>` for in-browser download links.

### 5.4 GET `/api/medical-knowledge`
Searches or lists peer-reviewed knowledge entries. Optional query string `?q=melanoma`.

### 5.5 GET `/api/public-health/india`
Returns verified Indian dermatological epidemiological datasets (ICMR, IADVL, GBD Study) with full literature citations.

---

## 6. Automated Test Suite Results (14 Scenarios)

The automated test suite in `test_agentic_workflow.py` verifies all 14 mandatory test scenarios:

| # | Test Scenario | Verified Expected Behavior | Status |
|---|---|---|---|
| 1 | Valid image with supported output | Complete 10-step trace, HAM10000 candidate prediction | **PASS** |
| 2 | Blurry or extremely dark image | Caught by Agent 1, analysis halted, retake instructions returned | **PASS** |
| 3 | Invalid file / non-image data | Caught by safe decoder, rejection status returned | **PASS** |
| 4 | Aspect ratio / dimension out of bounds | Flagged as extreme dimension anomaly | **PASS** |
| 5 | Missing symptom information | Handled adaptively without negative assumptions | **PASS** |
| 6 | Conflicting image & symptoms | Symptom discordance detected; flags diagnostic uncertainty | **PASS** |
| 7 | Emergency warning signs (Anaphylaxis/SJS) | Immediate emergency triage override; model bypassed | **PASS** |
| 8 | Concerning non-emergency symptoms | Prompt Evaluation (1–2 weeks) triage assigned | **PASS** |
| 9 | No specific medical reference found | Safe fallback to general dermatological guidelines | **PASS** |
| 10 | Offline / LLM unavailable | Deterministic rule engines run with zero disruption | **PASS** |
| 11 | Classification model error fallback | Graceful degradation with clear technical notification | **PASS** |
| 12 | Database failure tolerance | Returns assessment cleanly to client even if DB down | **PASS** |
| 13 | Cross-user privacy isolation | User cannot access another patient's assessment | **PASS** |
| 14 | Data deletion & right-to-be-forgotten | Cascade deletion removes all private health records | **PASS** |

**Execution Result:** `Ran 14 tests in 7.907s ... OK (100% Passed)`

---

## 7. Why This Qualifies as Agentic AI (Defense for Evaluators)

A common mistake in student projects is using the term "Agentic AI" to describe a simple LLM wrapper or conversational chatbot. This system implements genuine agentic architecture:

1. **Role Specialization & Modular Tools:** Rather than an all-in-one prompt, distinct autonomous modules perform bounded roles: Computer Vision Quality Inspector, Deep Learning Classifier, Clinical Rules Evaluator, RAG Retriever, and Report Compiler.
2. **Deterministic Bounded State Machine:** In healthcare software, uncontrolled autonomous loops are dangerous. This architecture employs a deterministic orchestrator with explicit transition guards (e.g., quality check halt, emergency triage short-circuit).
3. **Safety Priority Overrides:** Low-risk machine learning outputs are strictly prohibited from overriding clinical red flags. The triage agent has deterministic veto power.
4. **Epistemic Uncertainty Awareness:** Calculates Shannon entropy and top-margin confidence to abstain or flag high uncertainty when model predictions are ambiguous.
5. **Traceability & Auditability:** Every execution step logs agent names, actions, duration, and rationale into an audit trail (`execution_trace`), ensuring complete clinical transparency.
