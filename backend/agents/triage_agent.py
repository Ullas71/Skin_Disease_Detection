"""
Agent 4: Medical Warning-Sign and Triage Agent
Clinical safety rules engine implementing conservative triage categorization.
Enforces deterministic priority over machine learning predictions to guarantee patient safety.
"""

from typing import Dict, Any, List, Optional


class TriageLevel:
    EMERGENCY = "Emergency Care"
    PROMPT = "Prompt Medical Evaluation"
    ROUTINE = "Routine Medical Consultation"
    EDUCATIONAL = "General Educational Guidance"


class MedicalTriageAgent:
    """Evaluates symptoms, lesion characteristics, and clinical flags against dermatological safety protocols."""

    def __init__(self):
        self.name = "Medical Warning-Sign and Triage Agent"
        self.version = "2.2.0"

    def evaluate_triage(
        self,
        reported_symptoms: Optional[Dict[str, Any]],
        candidate_disease_code: Optional[str] = None,
        model_confidence: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Evaluate patient risk level based on verified clinical red flags.
        Deterministic priority guarantees safety regardless of model prediction.
        """
        symptoms = reported_symptoms or {}
        disease_code = (candidate_disease_code or "").lower()

        emergency_reasons = []
        prompt_reasons = []
        routine_reasons = []

        # =========================================================================
        # 1. EMERGENCY CARE PROTOCOL (IMMEDIATE ER / URGENT CARE)
        # =========================================================================

        # A. Airway / Anaphylaxis Risk
        if symptoms.get("breathing_difficulty") == "yes":
            emergency_reasons.append("Reported difficulty breathing or throat/facial swelling (potential anaphylaxis or angioedema).")

        # B. Mucosal Involvement (Stevens-Johnson Syndrome / Toxic Epidermal Necrolysis warning)
        if symptoms.get("mucosal_involvement") == "yes":
            emergency_reasons.append("Lesion involvement of mucous membranes (eyes, mouth, lips, or genitals) with skin eruption.")

        # C. Spreading Rash with High Fever (Sepsis / Meningococcemia / Staph scalded skin)
        if symptoms.get("fever") in ["yes", "high"] and symptoms.get("evolution") in ["rapidly_growing", "spreading_fast"]:
            emergency_reasons.append("Rapidly spreading skin rash accompanied by active fever or chills (risk of severe systemic or bacterial infection).")

        # D. Excruciating / Out-of-proportion Pain (Necrotizing soft tissue infection risk)
        if symptoms.get("pain") == "severe" and symptoms.get("evolution") in ["rapidly_growing", "spreading_fast"]:
            emergency_reasons.append("Severe acute skin pain paired with rapid lesion progression.")

        if emergency_reasons:
            return {
                "agent": self.name,
                "triage_level": TriageLevel.EMERGENCY,
                "urgency_badge": "danger",
                "timeframe": "Immediate (Emergency Department or Urgent Care facility today)",
                "rationale": emergency_reasons,
                "recommended_action": (
                    "Seek immediate emergency medical care or call local emergency services (e.g., 112 / 911 / 999). "
                    "Do not wait for a scheduled dermatology appointment. Automated image analysis must not delay emergency assessment."
                ),
                "is_emergency": True,
                "override_model": True,
                "disclaimer": (
                    "CRITICAL MEDICAL NOTICE: Automated triage has flagged potential life-threatening or severe systemic warning signs. "
                    "This educational tool does not provide diagnosis. Proceed to an emergency facility immediately."
                )
            }

        # =========================================================================
        # 2. PROMPT MEDICAL EVALUATION PROTOCOL (SEEK CARE WITHIN 1-2 WEEKS)
        # =========================================================================

        # A. Suspected Melanoma (Highest mortality skin cancer)
        if disease_code == "mel":
            prompt_reasons.append(
                "Image classification identified Melanoma as the primary differential. Melanoma requires urgent dermatoscopic examination and formal biopsy."
            )

        # B. ABCDE Lesion Evolution
        if symptoms.get("abcde_changes") in ["yes_multiple", "yes_single"]:
            prompt_reasons.append("Reported recent changes in mole size, border, shape, or pigmentation (ABCDE criteria).")

        # C. Spontaneous Bleeding or Non-Healing Ulceration
        if symptoms.get("bleeding") in ["yes", "spontaneous", "frequent"]:
            prompt_reasons.append("Spontaneous or persistent lesion bleeding, crusting, or oozing without clear mechanical trauma.")

        # D. Rapid Growth without Systemic Infection
        if symptoms.get("evolution") in ["rapidly_growing", "spreading_fast"]:
            prompt_reasons.append("Lesion is rapidly expanding or altering in physical dimensions.")

        # E. Suspected Basal Cell Carcinoma or Actinic Keratosis with chronic duration
        if disease_code in ["bcc", "akiec"] and symptoms.get("duration") in ["months", "years"]:
            prompt_reasons.append(f"Candidate lesion ({disease_code.upper()}) is a recognized premalignant or malignant neoplasm requiring timely in-person dermatologist evaluation.")

        # F. Prior personal or strong family history of melanoma
        if symptoms.get("prior_skin_cancer") == "yes" or symptoms.get("family_history_melanoma") == "yes":
            prompt_reasons.append("Elevated personal or familial risk factor for malignant cutaneous neoplasms.")

        if prompt_reasons:
            return {
                "agent": self.name,
                "triage_level": TriageLevel.PROMPT,
                "urgency_badge": "warning",
                "timeframe": "Prompt evaluation (Schedule appointment with a dermatologist within 1 to 2 weeks)",
                "rationale": prompt_reasons,
                "recommended_action": (
                    "Arrange a prompt in-person dermatological examination with dermoscopy. "
                    "Avoid scratching, squeezing, or applying unprescribed home remedies to the lesion."
                ),
                "is_emergency": False,
                "override_model": False,
                "disclaimer": (
                    "CLINICAL DECISION SUPPORT NOTICE: The detected features or reported symptoms represent significant clinical risk markers. "
                    "Photographic evaluation cannot rule out cutaneous malignancy. Professional clinical assessment is strongly advised."
                )
            }

        # =========================================================================
        # 3. ROUTINE MEDICAL CONSULTATION PROTOCOL
        # =========================================================================
        if disease_code in ["bkl", "df", "nv", "vasc"]:
            if symptoms.get("itching") in ["mild", "moderate"] or symptoms.get("duration") in ["months", "years"]:
                routine_reasons.append("Lesion exhibits persistent or mildly irritating symptoms warranting routine clinical confirmation.")
            else:
                routine_reasons.append("Routine confirmation by a medical professional or primary care physician is recommended for any persistent new skin growth.")
        else:
            routine_reasons.append("Evaluation of persistent cutaneous conditions should be discussed with a certified clinician during a routine visit.")

        if routine_reasons and (symptoms.get("itching") != "none" or symptoms.get("duration") != "unknown"):
            return {
                "agent": self.name,
                "triage_level": TriageLevel.ROUTINE,
                "urgency_badge": "info",
                "timeframe": "Routine consultation (Non-urgent consultation during regular medical hours)",
                "rationale": routine_reasons,
                "recommended_action": (
                    "Schedule an appointment with your primary healthcare provider or dermatologist at your convenience. "
                    "Monitor the lesion monthly for any changes in color, border, size, or new sensations."
                ),
                "is_emergency": False,
                "override_model": False,
                "disclaimer": (
                    "EDUCATIONAL DECISION SUPPORT: While immediate alarm signs were not detected, visual AI classifiers have inherent error margins. "
                    "Have any concerning spot examined during your next doctor visit."
                )
            }

        # =========================================================================
        # 4. GENERAL EDUCATIONAL GUIDANCE PROTOCOL
        # =========================================================================
        return {
            "agent": self.name,
            "triage_level": TriageLevel.EDUCATIONAL,
            "urgency_badge": "success",
            "timeframe": "Self-monitoring & routine preventative skin checks",
            "rationale": [
                "No urgent warning signs or alarm symptoms were reported.",
                f"Candidate visual category '{disease_code.upper() if disease_code else 'Lesion'}' commonly represents a benign or stable entity when asymptomatic."
            ],
            "recommended_action": (
                "Perform routine monthly skin self-examinations using the ABCDE method. "
                "Practice regular sun safety (broad-spectrum SPF 30+ sunscreen, protective clothing). "
                "Seek medical attention if the spot begins to itch, bleed, darken, or expand."
            ),
            "is_emergency": False,
            "override_model": False,
            "disclaimer": (
                "IMPORTANT: A benign model prediction is NOT a medical guarantee that the lesion is harmless. "
                "Always consult a licensed medical provider if you notice changes or have persistent concern."
            )
        }
