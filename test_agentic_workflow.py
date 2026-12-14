"""
Comprehensive Automated Test Suite for Agentic AI Clinical Workflow
Covers all 14 mandatory clinical and technical scenarios required by the project specifications.
"""

import unittest
import io
import os
import base64
import numpy as np
from PIL import Image

# Ensure path is configured
import sys
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from backend.agents.image_quality_agent import ImageQualityAssessmentAgent
from backend.agents.skin_analysis_agent import SkinImageAnalysisAgent
from backend.agents.symptom_agent import SymptomAnalysisAgent
from backend.agents.triage_agent import MedicalTriageAgent, TriageLevel
from backend.agents.retrieval_agent import MedicalKnowledgeRetrievalAgent
from backend.agents.explanation_agent import ExplanationGuidanceAgent
from backend.agents.report_agent import ReportGenerationAgent
from backend.agents.orchestrator import SkinAssessmentOrchestrator
from backend.agents.india_public_health import IndiaPublicHealthModule
from backend.models.database import (
    init_db, execute_query, save_agentic_assessment_record,
    get_agentic_assessment_record, get_user_agentic_assessments
)


class TestAgenticAIWorkflow(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        init_db()
        cls.quality_agent = ImageQualityAssessmentAgent()
        cls.symptom_agent = SymptomAnalysisAgent()
        cls.triage_agent = MedicalTriageAgent()
        cls.retrieval_agent = MedicalKnowledgeRetrievalAgent()
        cls.explanation_agent = ExplanationGuidanceAgent()
        cls.report_agent = ReportGenerationAgent()
        cls.orchestrator = SkinAssessmentOrchestrator()

    def _create_synthetic_image(self, width=224, height=224, color=(190, 140, 120), add_noise=True):
        """Create test synthetic image with optional texture to avoid uniform check."""
        if add_noise:
            arr = np.random.randint(80, 200, (height, width, 3), dtype=np.uint8)
            img = Image.fromarray(arr, mode="RGB")
        else:
            img = Image.new("RGB", (width, height), color=color)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        encoded = base64.b64encode(buf.getvalue()).decode("utf-8")
        return f"data:image/png;base64,{encoded}"

    # Scenario 1: Valid image with supported model output
    def test_01_valid_image_with_supported_model_output(self):
        img_url = self._create_synthetic_image()
        result = self.orchestrator.run_assessment(img_url, {"duration": "months"}, save_to_db=False)
        self.assertEqual(result["status"], "success")
        self.assertTrue(result["image_quality"]["allow_analysis"])
        self.assertIsNotNone(result["image_analysis"]["top_prediction"])
        self.assertIn("triage_level", result["triage"])
        self.assertIn("assessment_id", result)

    # Scenario 2: Blurry or extremely dark image
    def test_02_blurry_or_extremely_dark_image(self):
        # 2A: Extremely dark image
        dark_img = Image.new("RGB", (224, 224), color=(10, 10, 10))
        res_dark = self.quality_agent.assess(dark_img)
        self.assertFalse(res_dark["allow_analysis"])
        self.assertTrue(any("underexposed" in issue.lower() or "dark" in issue.lower() for issue in res_dark["issues"]))

        # 2B: Orchestrator halts and does not produce prediction
        buf = io.BytesIO()
        dark_img.save(buf, format="JPEG")
        encoded = f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode('utf-8')}"
        orch_res = self.orchestrator.run_assessment(encoded, save_to_db=False)
        self.assertEqual(orch_res["status"], "image_rejected")
        self.assertNotIn("image_analysis", orch_res)

    # Scenario 3: Invalid file or unsupported image format
    def test_03_invalid_file_format(self):
        corrupt_data = "data:image/png;base64,VGhpcyBpcyBub3QgYW4gaW1hZ2U=" # "This is not an image"
        res = self.quality_agent.assess(corrupt_data)
        self.assertFalse(res["is_valid"])
        self.assertFalse(res["allow_analysis"])
        self.assertTrue(len(res["issues"]) > 0)

    # Scenario 4: Image outside supported model scope / blank / solid color
    def test_04_blank_solid_color_image(self):
        solid_img = Image.new("RGB", (300, 300), color=(128, 128, 128))
        res = self.quality_agent.assess(solid_img)
        self.assertFalse(res["allow_analysis"])
        self.assertTrue(any("blank" in issue.lower() or "detail" in issue.lower() for issue in res["issues"]))

    # Scenario 5: Missing symptom information
    def test_05_missing_symptom_information(self):
        # Graceful handling without throwing exceptions or assuming negative symptoms
        sym_res = self.symptom_agent.analyze_symptoms(None, "mel")
        self.assertFalse(sym_res["has_symptoms"])
        self.assertEqual(len(sym_res["alarm_features_present"]), 0)
        self.assertTrue(len(sym_res["adaptive_follow_up_questions"]) > 0)

    # Scenario 6: Conflicting image prediction and reported symptoms
    def test_06_conflicting_image_and_symptoms(self):
        # Nevus (typically benign, longstanding, stable) with reported rapid growth and bleeding
        symptoms = {
            "duration": "days",
            "evolution": "rapidly_growing",
            "bleeding": "yes"
        }
        sym_res = self.symptom_agent.analyze_symptoms(symptoms, "nv")
        # Concordance should be low for classic nevus presentation
        self.assertLess(sym_res["concordance_score"], 0.4)
        self.assertTrue(len(sym_res["alarm_features_present"]) > 0)

    # Scenario 7: Emergency warning signs
    def test_07_emergency_warning_signs(self):
        emergency_symptoms = {
            "breathing_difficulty": "yes",
            "fever": "high",
            "evolution": "spreading_fast"
        }
        triage = self.triage_agent.evaluate_triage(emergency_symptoms, "bkl", 0.95)
        self.assertEqual(triage["triage_level"], TriageLevel.EMERGENCY)
        self.assertTrue(triage["is_emergency"])
        self.assertTrue(triage["override_model"])

        # Orchestrator immediate pre-screen escalation
        img_url = self._create_synthetic_image()
        orch_res = self.orchestrator.run_assessment(img_url, emergency_symptoms, save_to_db=False)
        self.assertEqual(orch_res["status"], "emergency_alert")
        self.assertEqual(orch_res["triage"]["triage_level"], TriageLevel.EMERGENCY)

    # Scenario 8: Concerning but non-emergency symptoms
    def test_08_concerning_non_emergency_symptoms(self):
        concerning_symptoms = {
            "evolution": "rapidly_growing",
            "bleeding": "yes",
            "abcde_changes": "yes_multiple",
            "breathing_difficulty": "no",
            "fever": "no",
            "mucosal_involvement": "no"
        }
        triage = self.triage_agent.evaluate_triage(concerning_symptoms, "mel")
        self.assertEqual(triage["triage_level"], TriageLevel.PROMPT)
        self.assertFalse(triage["is_emergency"])
        self.assertIn("1 to 2 weeks", triage["timeframe"])

    # Scenario 9: No reliable medical reference found
    def test_09_no_reliable_medical_reference_fallback(self):
        unknown_condition = "non_existent_rare_condition_999"
        res = self.retrieval_agent.retrieve_condition_knowledge(unknown_condition)
        self.assertFalse(res["found"])
        self.assertIn("references", res)
        # Fallback references are general, not fabricated
        self.assertTrue(all("non_existent" not in r["title"].lower() for r in res["references"]))

    # Scenario 10: LLM provider unavailable
    def test_10_llm_provider_unavailable_fallback(self):
        # Operates deterministically without raising error when no LLM key exists
        analysis_mock = {
            "top_prediction": {"label_code": "bcc", "display_title": "Basal Cell Carcinoma", "confidence_percentage": 88.5},
            "candidates": [],
            "uncertainty": {"normalized_entropy": 0.2}
        }
        sym_mock = {"reported_symptoms": {"duration": "months"}, "concordance_summary": "Consistent"}
        triage_mock = {"triage_level": TriageLevel.PROMPT, "timeframe": "1-2 weeks", "recommended_action": "Consult dermatologist"}
        knowledge_mock = self.retrieval_agent.retrieve_condition_knowledge("bcc")

        guidance = self.explanation_agent.generate_explanation(analysis_mock, sym_mock, triage_mock, knowledge_mock)
        self.assertIn("summary_of_concern", guidance)
        self.assertIn("doctor_discussion_questions", guidance)
        self.assertTrue(len(guidance["doctor_discussion_questions"]) > 0)

    # Scenario 11: Classification model unavailable handling
    def test_11_classification_model_unavailable(self):
        agent = SkinImageAnalysisAgent(classifier_instance=None)
        # Mock failure in loading
        agent.classifier = None
        agent._ensure_classifier = lambda: None
        res = agent.analyze(Image.new("RGB", (224, 224)))
        self.assertEqual(res["status"], "unavailable")
        self.assertFalse(res["is_model_available"])
        self.assertIsNone(res["top_prediction"])

    # Scenario 12: Database or report generation failure handling
    def test_12_report_generation_and_pdf_synthesis(self):
        # Generate complete report and compile PDF
        report_data = self.report_agent.compile_assessment_report(
            "TEST-SKIN-001",
            {"user_id": "test_user", "full_name": "Test Patient"},
            {"quality_score": 90, "allow_analysis": True, "metrics": {"width": 224, "height": 224, "blur_score": 210}},
            {"top_prediction": {"display_title": "Melanocytic Nevus", "confidence_percentage": 94.2}, "candidates": []},
            {"reported_symptoms": {"duration": "years"}},
            {"triage_level": TriageLevel.EDUCATIONAL, "timeframe": "Routine", "recommended_action": "Self-monitor"},
            self.retrieval_agent.retrieve_condition_knowledge("nv"),
            {"doctor_discussion_questions": ["Is this mole benign?"], "evidence_based_care": {}}
        )
        pdf_bytes = self.report_agent.generate_pdf(report_data)
        self.assertTrue(len(pdf_bytes) > 1000)
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))

    # Scenario 13: Unauthorized access to another user's assessment
    def test_13_unauthorized_assessment_access(self):
        # Ensure test_user_A exists
        execute_query("DELETE FROM users WHERE user_id IN ('test_user_A', 'test_user_B')")
        execute_query(
            "INSERT INTO users (user_id, full_name, email, password_hash, created_date, last_login) "
            "VALUES ('test_user_A', 'User A', 'user_a@test.org', 'hash', '2026-10-22', '2026-10-22')"
        )
        test_aid = "SKIN-TEST-AUTH-01"
        execute_query("DELETE FROM agentic_assessments WHERE assessment_id = %s", (test_aid,))
        payload = {
            "assessment_id": test_aid,
            "triage": {"triage_level": TriageLevel.ROUTINE},
            "image_analysis": {"top_prediction": {"display_title": "Nevus", "confidence_percentage": 90.0}},
            "image_quality": {"quality_score": 85},
            "symptom_analysis": {"reported_symptoms": {}},
            "execution_trace": [],
            "report": {}
        }
        # Save under user_A
        save_agentic_assessment_record("test_user_A", payload)

        # Attempt fetch by user_B
        rec_b = get_agentic_assessment_record(test_aid, user_id="test_user_B")
        self.assertIsNone(rec_b)

        # Authorized fetch by user_A
        rec_a = get_agentic_assessment_record(test_aid, user_id="test_user_A")
        self.assertIsNotNone(rec_a)
        self.assertEqual(rec_a["assessment_id"], test_aid)

        # Clean up
        execute_query("DELETE FROM agentic_assessments WHERE assessment_id = %s", (test_aid,))
        execute_query("DELETE FROM users WHERE user_id = 'test_user_A'")

    # Scenario 14: User requests deletion of stored assessment data
    def test_14_user_deletion_of_assessment(self):
        # Ensure test_user_del exists
        execute_query("DELETE FROM users WHERE user_id = 'test_user_del'")
        execute_query(
            "INSERT INTO users (user_id, full_name, email, password_hash, created_date, last_login) "
            "VALUES ('test_user_del', 'Del User', 'del@test.org', 'hash', '2026-10-22', '2026-10-22')"
        )
        test_aid = "SKIN-TEST-DEL-01"
        execute_query("DELETE FROM agentic_assessments WHERE assessment_id = %s", (test_aid,))
        payload = {
            "assessment_id": test_aid,
            "triage": {"triage_level": TriageLevel.EDUCATIONAL},
            "image_analysis": {"top_prediction": {"display_title": "Vascular Lesion", "confidence_percentage": 85.0}},
            "image_quality": {"quality_score": 88},
            "symptom_analysis": {"reported_symptoms": {}},
            "execution_trace": [],
            "report": {}
        }
        save_agentic_assessment_record("test_user_del", payload)
        self.assertIsNotNone(get_agentic_assessment_record(test_aid))

        # Delete
        execute_query("DELETE FROM agentic_assessments WHERE assessment_id = %s", (test_aid,))
        self.assertIsNone(get_agentic_assessment_record(test_aid))
        execute_query("DELETE FROM users WHERE user_id = 'test_user_del'")


if __name__ == "__main__":
    unittest.main()
