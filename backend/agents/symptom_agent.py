"""
Agent 3: Symptom Collection and Analysis Agent
Collects, structures, and analyzes clinical symptoms to contextualize image classification.
Calculates disease-symptom concordance and formulates targeted adaptive follow-up questions.
"""

from typing import Dict, Any, List, Optional


class SymptomAnalysisAgent:
    """Processes patient-reported clinical symptoms and assesses concordance with diagnostic hypotheses."""

    # Symptom concordance profiles for key conditions
    DISEASE_SYMPTOM_PROFILES = {
        "mel": {
            "name": "Melanoma",
            "concordant_factors": ["rapid_evolution", "bleeding", "asymmetry", "color_change", "diameter_growth"],
            "alarm_factors": ["spontaneous_bleeding", "rapid_growth", "itching_in_mole"],
            "typical_duration": "weeks_to_months"
        },
        "bcc": {
            "name": "Basal Cell Carcinoma",
            "concordant_factors": ["slow_growing", "pearly_bump", "bleeding_and_healing", "sun_exposure"],
            "alarm_factors": ["non_healing_sore", "bleeding"],
            "typical_duration": "months_to_years"
        },
        "akiec": {
            "name": "Actinic Keratosis",
            "concordant_factors": ["rough_scaly", "sun_exposure", "persistent_patch", "mild_tenderness"],
            "alarm_factors": ["rapid_thickening", "ulceration"],
            "typical_duration": "months_to_years"
        },
        "bkl": {
            "name": "Benign Keratosis",
            "concordant_factors": ["stuck_on_appearance", "slow_growing", "waxy_surface", "stable"],
            "alarm_factors": [],
            "typical_duration": "months_to_years"
        },
        "df": {
            "name": "Dermatofibroma",
            "concordant_factors": ["firm_nodule", "lower_legs", "dimple_sign", "prior_insect_bite"],
            "alarm_factors": [],
            "typical_duration": "months_to_years"
        },
        "nv": {
            "name": "Melanocytic Nevus",
            "concordant_factors": ["stable", "longstanding", "uniform_color", "asymptomatic"],
            "alarm_factors": ["sudden_change"],
            "typical_duration": "years"
        },
        "vasc": {
            "name": "Vascular Lesion",
            "concordant_factors": ["red_purple", "blanches_on_pressure", "stable_or_slow_nodule"],
            "alarm_factors": ["rapid_enlargement", "profuse_bleeding"],
            "typical_duration": "months_to_years"
        }
    }

    def __init__(self):
        self.name = "Symptom Collection and Analysis Agent"
        self.version = "2.0.0"

    def analyze_symptoms(
        self,
        symptoms_input: Optional[Dict[str, Any]],
        candidate_disease_code: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Analyze user-reported symptoms, identify alarm features, and evaluate
        concordance against the candidate dermatological diagnosis.
        """
        if not symptoms_input or not isinstance(symptoms_input, dict):
            return {
                "agent": self.name,
                "has_symptoms": False,
                "reported_symptoms": {},
                "alarm_features_present": [],
                "systemic_symptoms_present": [],
                "concordance_score": None,
                "concordance_summary": "No symptom questionnaire was submitted with this scan.",
                "adaptive_follow_up_questions": self.get_adaptive_questions(candidate_disease_code, {})
            }

        reported = {}
        alarm_features = []
        systemic_symptoms = []

        # 1. Chief Complaint & Duration
        duration = symptoms_input.get("duration", "unknown")
        reported["duration"] = duration

        evolution = symptoms_input.get("evolution", "stable")
        reported["evolution"] = evolution
        if evolution in ["rapidly_growing", "spreading_fast"]:
            alarm_features.append("Rapidly growing or spreading lesion")

        # 2. Local Sensations
        itching = symptoms_input.get("itching", "none")
        reported["itching"] = itching

        pain = symptoms_input.get("pain", "none")
        reported["pain"] = pain
        if pain in ["severe", "burning_intense"]:
            alarm_features.append(f"Severe localized skin pain ({pain})")

        bleeding = symptoms_input.get("bleeding", "no")
        reported["bleeding"] = bleeding
        if bleeding in ["yes", "spontaneous", "frequent"]:
            alarm_features.append("Spontaneous or persistent bleeding")

        # 3. Systemic Indicators
        fever = symptoms_input.get("fever", "no")
        reported["fever"] = fever
        if fever in ["yes", "high"]:
            systemic_symptoms.append("Active fever or chills")

        mucosal_involvement = symptoms_input.get("mucosal_involvement", "no")
        reported["mucosal_involvement"] = mucosal_involvement
        if mucosal_involvement == "yes":
            alarm_features.append("Involvement of eyes, mouth, lips, or genital mucous membranes")

        breathing_difficulty = symptoms_input.get("breathing_difficulty", "no")
        reported["breathing_difficulty"] = breathing_difficulty
        if breathing_difficulty == "yes":
            alarm_features.append("Difficulty breathing, facial swelling, or throat constriction")

        prior_skin_cancer = symptoms_input.get("prior_skin_cancer", "no")
        reported["prior_skin_cancer"] = prior_skin_cancer

        family_history = symptoms_input.get("family_history_melanoma", "no")
        reported["family_history_melanoma"] = family_history

        # 4. Calculate Concordance against candidate condition
        concordance_score = 0.5  # Neutral default
        concordance_summary = "Symptom information is non-specific."

        code = (candidate_disease_code or "").lower()
        profile = self.DISEASE_SYMPTOM_PROFILES.get(code)

        if profile:
            matches = 0
            possible_checks = 0

            # Duration concordance check
            if duration != "unknown":
                possible_checks += 1
                if profile["typical_duration"] == "months_to_years" and duration in ["months", "years"]:
                    matches += 1
                elif profile["typical_duration"] == "weeks_to_months" and duration in ["weeks", "months"]:
                    matches += 1
                elif profile["typical_duration"] == "years" and duration == "years":
                    matches += 1

            # Evolution concordance check
            if evolution != "unknown":
                possible_checks += 1
                if code == "mel" and evolution in ["rapidly_growing", "slowly_changing"]:
                    matches += 1
                elif code in ["nv", "bkl"] and evolution == "stable":
                    matches += 1
                elif code == "bcc" and evolution in ["slowly_changing", "stable"]:
                    matches += 1

            # Bleeding concordance
            if bleeding != "unknown":
                possible_checks += 1
                if code in ["bcc", "mel"] and bleeding in ["yes", "spontaneous"]:
                    matches += 1
                elif code in ["nv", "bkl", "df"] and bleeding == "no":
                    matches += 1

            if possible_checks > 0:
                concordance_score = round(matches / possible_checks, 2)
                if concordance_score >= 0.7:
                    concordance_summary = f"Reported symptoms strongly align with typical presentations of {profile['name']}."
                elif concordance_score >= 0.4:
                    concordance_summary = f"Reported symptoms are partially consistent with {profile['name']}."
                else:
                    concordance_summary = f"Reported symptoms (e.g. evolution/bleeding) differ from classic {profile['name']} presentation. Clinical correlation advised."

        # Adaptive follow-up questions
        follow_ups = self.get_adaptive_questions(candidate_disease_code, reported)

        return {
            "agent": self.name,
            "has_symptoms": True,
            "reported_symptoms": reported,
            "alarm_features_present": alarm_features,
            "systemic_symptoms_present": systemic_symptoms,
            "concordance_score": concordance_score,
            "concordance_summary": concordance_summary,
            "adaptive_follow_up_questions": follow_ups
        }

    def get_adaptive_questions(
        self,
        candidate_code: Optional[str],
        current_answers: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Dynamically generate tailored questions based on candidate disease and missing facts."""
        questions = []
        code = (candidate_code or "").lower()

        # If Melanoma or unknown pigmented lesion and ABCDE not completed
        if code in ["mel", "nv", "akiec"] and "abcde_changes" not in current_answers:
            questions.append({
                "id": "abcde_changes",
                "question": "Has the mole or spot shown changes in the ABCDE signs (Asymmetry, Border irregularity, multiple Colors, Diameter >6mm, or Evolving)?",
                "type": "select",
                "options": [
                    {"value": "yes_multiple", "label": "Yes, multiple changes (shape, color, and size)"},
                    {"value": "yes_single", "label": "Yes, noticed one recent change"},
                    {"value": "no", "label": "No, it has looked the same for years"},
                    {"value": "unsure", "label": "Unsure / Have not monitored closely"}
                ]
            })

        # If sun exposure history missing
        if "sun_exposure" not in current_answers:
            questions.append({
                "id": "sun_exposure",
                "question": "Does this skin area receive frequent sun exposure or have a history of blistering sunburns?",
                "type": "select",
                "options": [
                    {"value": "frequent", "label": "High sun exposure / outdoor work or hobbies"},
                    {"value": "occasional", "label": "Moderate / everyday exposure"},
                    {"value": "rare", "label": "Minimal / usually covered area"},
                    {"value": "unsure", "label": "Not sure"}
                ]
            })

        # If duration missing
        if current_answers.get("duration", "unknown") == "unknown":
            questions.append({
                "id": "duration",
                "question": "Approximately how long have you noticed this skin spot or condition?",
                "type": "select",
                "options": [
                    {"value": "days", "label": "A few days (< 1 week)"},
                    {"value": "weeks", "label": "A few weeks (1-4 weeks)"},
                    {"value": "months", "label": "A few months (1-12 months)"},
                    {"value": "years", "label": "Over a year or longstanding"}
                ]
            })

        return questions
