"""
app/evaluation/feedback.py
─────────────────────────────────────────────────────────────────────────────
Submits automated evaluator scores to LangSmith as Feedback on a run.

How it works:
  - After graph.ainvoke() completes, call submit_claim_feedback(run_id, result)
  - Each evaluator score is posted as a named feedback key to LangSmith
  - These appear in: LangSmith → Runs → [any run] → "Feedback" tab
  - They also power the Insights/Analytics dashboard charts

LangSmith Feedback schema:
  key   = name shown in dashboard (e.g. "extraction_success")
  score = float 0.0–1.0
  comment = human-readable explanation
─────────────────────────────────────────────────────────────────────────────
"""

import logging
from langsmith import Client
from app.evaluation.evaluators import (
    evaluate_json_validity,
    evaluate_field_completeness,
    evaluate_bill_items,
    evaluate_extraction_success,
    evaluate_classification_coverage,
)

logger = logging.getLogger(__name__)

# Expected fields per section (used by field completeness evaluator)
IDENTITY_FIELDS  = ["patient_name", "date_of_birth", "id_number", "policy_number", "address"]
DISCHARGE_FIELDS = ["hospital_name", "admission_date", "discharge_date", "diagnosis",
                    "treatment_given", "physician_name"]
BILL_FIELDS      = ["items", "total_amount"]


def submit_claim_feedback(run_id: str, result: dict) -> None:
    """
    Runs all evaluators on the claim result and submits scores to LangSmith.

    Args:
        run_id: The LangSmith run ID from the top-level graph trace.
        result: The dict returned by graph.ainvoke() (the final ClaimState).
    """
    if not run_id:
        logger.warning("[Feedback] No run_id provided — skipping feedback submission.")
        return

    try:
        client = Client()

        final_output     = result.get("final_output") or {}
        identity_info    = final_output.get("identity_info") or {}
        discharge_summary = final_output.get("discharge_summary") or {}
        itemized_bill    = final_output.get("itemized_bill") or {}
        classified_pages = result.get("classified_pages") or {}
        total_pages      = len(result.get("pages") or [])

        # ── Run all evaluators ────────────────────────────────────────────────
        scores = {
            # Overall success
            "extraction_success": evaluate_extraction_success(final_output),

            # Per-section JSON validity
            "identity_json_valid":   evaluate_json_validity(identity_info),
            "discharge_json_valid":  evaluate_json_validity(discharge_summary),
            "bill_json_valid":       evaluate_json_validity(itemized_bill),

            # Per-section field completeness
            "identity_completeness":  evaluate_field_completeness(identity_info,  IDENTITY_FIELDS),
            "discharge_completeness": evaluate_field_completeness(discharge_summary, DISCHARGE_FIELDS),
            "bill_completeness":      evaluate_field_completeness(itemized_bill,   BILL_FIELDS),

            # Bill-specific
            "bill_items_quality": evaluate_bill_items(itemized_bill),

            # Classification quality
            "classification_coverage": evaluate_classification_coverage(
                classified_pages, total_pages
            ),
        }

        # ── Submit to LangSmith ──────────────────────────────────────────────
        for feedback_key, result_dict in scores.items():
            client.create_feedback(
                run_id=run_id,
                key=feedback_key,
                score=result_dict["score"],
                comment=result_dict["reason"],
            )
            logger.info(
                f"[Feedback] {feedback_key}: {result_dict['score']} — {result_dict['reason']}"
            )

        logger.info(f"[Feedback] All {len(scores)} feedback scores submitted for run {run_id}")

    except Exception:
        logger.exception("[Feedback] Failed to submit feedback to LangSmith.")
