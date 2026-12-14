"""
Central Orchestration Service: SkinAssessmentOrchestrator
Coordinates multi-agent clinical decision-support pipeline through a bounded, deterministic state machine.
Enforces safety rules: halts on poor image quality, overrides model predictions when emergency signs appear,
and reconciles multi-modal clinical evidence.
"""

import time
import uuid
import datetime
from typing import Dict, Any, Optional
from PIL import Image

from backend.agents.image_quality_agent import ImageQualityAssessmentAgent
from backend.agents.skin_analysis_agent import SkinImageAnalysisAgent
from backend.agents.symptom_agent import SymptomAnalysisAgent
from backend.agents.triage_agent import MedicalTriageAgent, TriageLevel
from backend.agents.retrieval_agent import MedicalKnowledgeRetrievalAgent
from backend.agents.explanation_agent import ExplanationGuidanceAgent
from backend.agents.report_agent import ReportGenerationAgent


class WorkflowStatus:
    START = "START"
    VALIDATING_IMAGE = "VALIDATING_IMAGE"
    IMAGE_REJECTED = "IMAGE_REJECTED"
    CHECKING_EMERGENCY = "CHECKING_EMERGENCY"
    EMERGENCY_ESCALATION = "EMERGENCY_ESCALATION"
    ANALYZING_LESION = "ANALYZING_LESION"
    EVALUATING_SYMPTOMS = "EVALUATING_SYMPTOMS"
    RUNNING_TRIAGE = "RUNNING_TRIAGE"
    RETRIEVING_EVIDENCE = "RETRIEVING_EVIDENCE"
    RECONCILING_EVIDENCE = "RECONCILING_EVIDENCE"
    GENERATING_EXPLANATION = "GENERATING_EXPLANATION"
    COMPILING_REPORT = "COMPILING_REPORT"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class SkinAssessmentOrchestrator:
    """Bounded, state-machine orchestrator coordinating specialized healthcare AI agents."""

    MAX_WORKFLOW_STEPS = 12

    def __init__(self, classifier_instance=None):
        self.quality_agent = ImageQualityAssessmentAgent()
        self.analysis_agent = SkinImageAnalysisAgent(classifier_instance)
        self.symptom_agent = SymptomAnalysisAgent()
        self.triage_agent = MedicalTriageAgent()
        self.retrieval_agent = MedicalKnowledgeRetrievalAgent()
        self.explanation_agent = ExplanationGuidanceAgent()
        self.report_agent = ReportGenerationAgent()

    def run_assessment(
        self,
        image_input: Any,
        symptoms_input: Optional[Dict[str, Any]] = None,
        user_info: Optional[Dict[str, Any]] = None,
        save_to_db: bool = True
    ) -> Dict[str, Any]:
        """
        Execute bounded clinical decision-support workflow.
        Returns complete assessment payload with structured trace.
        """
        start_time = time.time()
        assessment_id = f"SKIN-{uuid.uuid4().hex[:10].upper()}"
        user = user_info or {"user_id": "anonymous", "full_name": "Clinical Patient"}
        symptoms = symptoms_input or {}

        # Execution trace recording decisions and timestamps
        execution_trace = []
        step_counter = 0

        def log_step(agent_name: str, action: str, decision: str, data: Any = None):
            nonlocal step_counter
            step_counter += 1
            execution_trace.append({
                "step": step_counter,
                "agent": agent_name,
                "action": action,
                "decision": decision,
                "elapsed_ms": round((time.time() - start_time) * 1000, 1),
                "data_summary": data
            })

        log_step("Orchestrator", "Initialize Workflow", f"Started assessment {assessment_id}")

        # =====================================================================
        # STEP 1: Emergency Pre-Check (Immediate Red Flags from Intake)
        # =====================================================================
        log_step("Orchestrator", "Evaluate Intake Symptoms", "Screening for emergency red flags")
        pre_triage = self.triage_agent.evaluate_triage(symptoms, None, None)

        if pre_triage.get("is_emergency"):
            log_step("Triage Agent", "Emergency Pre-Check Triggered", "Immediate ER referral required", pre_triage["rationale"])
            # Immediately build emergency care guidance without delay
            retrieved_emerg = self.retrieval_agent.retrieve_condition_knowledge("")
            dummy_analysis = {
                "top_prediction": {"label_code": "emergency_flag", "display_title": "Severe Acute Condition", "confidence_percentage": 0.0},
                "candidates": [],
                "uncertainty": {"normalized_entropy": 1.0}
            }
            guidance = self.explanation_agent.generate_explanation(
                dummy_analysis,
                {"reported_symptoms": symptoms, "concordance_summary": "Emergency symptoms override standard analysis."},
                pre_triage,
                retrieved_emerg
            )
            report = self.report_agent.compile_assessment_report(
                assessment_id, user,
                {"is_valid": False, "quality_score": 0, "issues": ["Skipped due to medical emergency."]},
                dummy_analysis,
                {"has_symptoms": True, "reported_symptoms": symptoms},
                pre_triage,
                retrieved_emerg,
                guidance
            )
            return {
                "status": "emergency_alert",
                "workflow_state": WorkflowStatus.EMERGENCY_ESCALATION,
                "assessment_id": assessment_id,
                "triage": pre_triage,
                "guidance": guidance,
                "report": report,
                "execution_trace": execution_trace,
                "total_duration_sec": round(time.time() - start_time, 2)
            }

        # =====================================================================
        # STEP 2: Image Quality Assessment
        # =====================================================================
        log_step("Image Quality Agent", "Analyze Image Quality", "Validating format, blur, lighting, dimensions")
        quality_res = self.quality_agent.assess(image_input)

        if not quality_res.get("allow_analysis"):
            log_step("Image Quality Agent", "Reject Image", "Image unsuitable for reliable lesion analysis", quality_res["issues"])
            # Stop analysis: do not hallucinate disease prediction on invalid image!
            return {
                "status": "image_rejected",
                "workflow_state": WorkflowStatus.IMAGE_REJECTED,
                "assessment_id": assessment_id,
                "image_quality": quality_res,
                "message": "Image quality is insufficient for dermatological analysis.",
                "guidance": quality_res.get("guidance", "Please upload a sharper, better-lit photograph."),
                "issues": quality_res.get("issues", []),
                "execution_trace": execution_trace,
                "total_duration_sec": round(time.time() - start_time, 2)
            }

        log_step("Image Quality Agent", "Accept Image", f"Quality score: {quality_res.get('quality_score')}/100")

        # =====================================================================
        # STEP 3: Hybrid Deep Learning Classification (ViT + CNN)
        # =====================================================================
        log_step("Skin Analysis Agent", "Execute Hybrid Inference", "Running Vision Transformer + EfficientNet-B0 ensemble")
        try:
            pil_img = self.quality_agent.decode_image(image_input)
            analysis_res = self.analysis_agent.analyze(pil_img, top_k=5)
        except Exception as e:
            log_step("Skin Analysis Agent", "Inference Failure", str(e))
            analysis_res = {
                "status": "error",
                "top_prediction": None,
                "candidates": [],
                "error": str(e)
            }

        if analysis_res.get("status") != "success" or not analysis_res.get("top_prediction"):
            log_step("Orchestrator", "Classification Inconclusive", "Model could not produce valid prediction")
            return {
                "status": "model_error",
                "workflow_state": WorkflowStatus.FAILED,
                "assessment_id": assessment_id,
                "image_quality": quality_res,
                "error": analysis_res.get("error", "Lesion classification could not be completed."),
                "execution_trace": execution_trace,
                "total_duration_sec": round(time.time() - start_time, 2)
            }

        top_pred = analysis_res["top_prediction"]
        candidate_code = top_pred.get("label_code", "")
        log_step("Skin Analysis Agent", "Prediction Success", f"Top candidate: {top_pred.get('display_title')} ({top_pred.get('confidence_percentage')}%)")

        # =====================================================================
        # STEP 4: Symptom Analysis & Concordance
        # =====================================================================
        log_step("Symptom Agent", "Analyze Reported Symptoms", "Assessing concordance against candidate condition")
        symptom_res = self.symptom_agent.analyze_symptoms(symptoms, candidate_code)
        log_step("Symptom Agent", "Concordance Evaluation", f"Concordance score: {symptom_res.get('concordance_score')}")

        # =====================================================================
        # STEP 5: Clinical Warning-Sign & Triage Rules Engine
        # =====================================================================
        log_step("Triage Agent", "Run Safety Rules", "Evaluating red flags, ABCDE signs, and malignancy risks")
        triage_res = self.triage_agent.evaluate_triage(
            symptom_res.get("reported_symptoms", {}),
            candidate_code,
            top_pred.get("model_score", 0.0)
        )
        log_step("Triage Agent", "Triage Decision", f"Assigned Level: {triage_res.get('triage_level')}")

        # =====================================================================
        # STEP 6: Medical Knowledge Retrieval (RAG)
        # =====================================================================
        log_step("Retrieval Agent", "Retrieve Clinical Evidence", f"Querying peer-reviewed knowledge base for '{candidate_code}'")
        retrieved_knowledge = self.retrieval_agent.retrieve_condition_knowledge(candidate_code)
        log_step("Retrieval Agent", "Knowledge Retrieved", f"Found {len(retrieved_knowledge.get('references', []))} verified citations")

        # =====================================================================
        # STEP 7: Reconcile Evidence & Check Uncertainty
        # =====================================================================
        log_step("Orchestrator", "Reconcile Multi-Modal Evidence", "Checking alignment between image score, symptoms, and triage tier")
        uncertainty = analysis_res.get("uncertainty", {})
        norm_entropy = uncertainty.get("normalized_entropy", 0.0)
        has_conflict = False

        if norm_entropy > 0.85:
            has_conflict = True
            log_step("Orchestrator", "High Model Uncertainty Detected", f"Normalized entropy {norm_entropy:.2f} exceeds threshold")

        if symptom_res.get("concordance_score") is not None and symptom_res.get("concordance_score") < 0.25:
            has_conflict = True
            log_step("Orchestrator", "Clinical Discordance Detected", "Reported symptoms strongly conflict with visual model candidate")

        # =====================================================================
        # STEP 8: Explanation & Care Guidance Generation
        # =====================================================================
        log_step("Explanation Agent", "Synthesize Care Guidance", "Constructing plain-language patient report and doctor questions")
        guidance = self.explanation_agent.generate_explanation(
            analysis_res,
            symptom_res,
            triage_res,
            retrieved_knowledge
        )

        # =====================================================================
        # STEP 9: Report Compilation & PDF Readying
        # =====================================================================
        log_step("Report Agent", "Compile Final Report", "Assembling structured clinical decision-support document")
        final_report = self.report_agent.compile_assessment_report(
            assessment_id=assessment_id,
            user_info=user,
            image_quality=quality_res,
            image_analysis=analysis_res,
            symptom_analysis=symptom_res,
            triage_result=triage_res,
            retrieved_knowledge=retrieved_knowledge,
            care_guidance=guidance,
            image_data_url=image_input if isinstance(image_input, str) and image_input.startswith("data:image") else None
        )

        # =====================================================================
        # STEP 10: Persistent Storage (Consent & Auth Bound)
        # =====================================================================
        if save_to_db and user.get("user_id") and user.get("user_id") != "anonymous":
            try:
                from backend.controllers.history_controller import save_prediction
                prediction_payload = {
                    "label": top_pred.get("display_title", "Condition"),
                    "raw_label": candidate_code,
                    "confidence": top_pred.get("confidence_percentage", 0.0),
                    "description": retrieved_knowledge.get("clinical_overview", ""),
                    "symptoms": symptom_res.get("concordance_summary", ""),
                    "recommendation": triage_res.get("recommended_action", "")
                }
                save_prediction(
                    user["user_id"],
                    prediction_payload,
                    image_input if isinstance(image_input, str) and image_input.startswith("data:image") else ""
                )
                log_step("Orchestrator", "Save Assessment", f"Archived to MySQL history for user {user['user_id']}")
            except Exception as e:
                log_step("Orchestrator", "Database Save Warning", str(e))

        total_duration = round(time.time() - start_time, 2)
        log_step("Orchestrator", "Complete Workflow", f"Completed successfully in {total_duration}s")

        return {
            "status": "success",
            "workflow_state": WorkflowStatus.COMPLETED,
            "assessment_id": assessment_id,
            "has_conflict": has_conflict,
            "image_quality": quality_res,
            "image_analysis": analysis_res,
            "symptom_analysis": symptom_res,
            "triage": triage_res,
            "knowledge": retrieved_knowledge,
            "guidance": guidance,
            "report": final_report,
            "execution_trace": execution_trace,
            "total_duration_sec": total_duration
        }
