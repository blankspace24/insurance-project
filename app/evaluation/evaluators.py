"""
app/evaluation/evaluators.py
─────────────────────────────────────────────────────────────────────────────
Automated evaluators for the claim processing pipeline.

Each evaluator is a plain function that accepts an extraction result dict
and returns a dict with:
    { "score": float (0.0–1.0), "reason": str }

These are called in main.py after graph.ainvoke() and the scores are
submitted to LangSmith as feedback on the top-level run.

LangSmith Dashboard → Runs → click any run → "Feedback" tab to see scores.
─────────────────────────────────────────────────────────────────────────────
"""

import json
import logging

logger = logging.getLogger(__name__)


# ── 1. JSON Validity ─────────────────────────────────────────────────────────
def evaluate_json_validity(data: dict) -> dict:
    """
    Score: 1.0 if data is a non-empty dict, 0.0 if empty or None.
    Catches cases where the LLM returned nothing parseable.
    """
    if data and isinstance(data, dict):
        return {"score": 1.0, "reason": "Output is a valid non-empty dict."}
    return {"score": 0.0, "reason": "Output is empty or not a dict."}


# ── 2. Field Completeness ────────────────────────────────────────────────────
def evaluate_field_completeness(data: dict, expected_fields: list) -> dict:
    """
    Score: fraction of expected fields that are non-null.
    e.g. 4/5 fields filled → 0.8
    """
    if not data or not expected_fields:
        return {"score": 0.0, "reason": "No data or no expected fields defined."}

    filled = sum(
        1 for f in expected_fields
        if data.get(f) not in (None, "", [], {})
    )
    score = round(filled / len(expected_fields), 2)
    reason = f"{filled}/{len(expected_fields)} fields populated: {expected_fields}"
    return {"score": score, "reason": reason}


# ── 3. Bill Items Completeness ───────────────────────────────────────────────
def evaluate_bill_items(bill_data: dict) -> dict:
    """
    Score: 1.0 if at least one bill item was extracted with a total_amount,
           0.5 if items exist but total_amount is missing,
           0.0 if no items at all.
    """
    if not bill_data:
        return {"score": 0.0, "reason": "Bill data is empty."}

    items = bill_data.get("items", [])
    total = bill_data.get("total_amount")

    if items and total:
        return {
            "score": 1.0,
            "reason": f"{len(items)} item(s) extracted, total_amount present."
        }
    if items and not total:
        return {
            "score": 0.5,
            "reason": f"{len(items)} item(s) extracted but total_amount is missing."
        }
    return {"score": 0.0, "reason": "No bill items extracted."}


# ── 4. Overall Extraction Success ────────────────────────────────────────────
def evaluate_extraction_success(final_output: dict) -> dict:
    """
    Score: fraction of the three key sections (identity, discharge, bill)
    that returned non-empty data.
    """
    sections = {
        "identity_info":     final_output.get("identity_info") or {},
        "discharge_summary": final_output.get("discharge_summary") or {},
        "itemized_bill":     final_output.get("itemized_bill") or {},
    }

    populated = [k for k, v in sections.items() if v]
    score = round(len(populated) / len(sections), 2)
    reason = (
        f"Populated sections: {populated}. "
        f"Empty sections: {[k for k in sections if k not in populated]}."
    )
    return {"score": score, "reason": reason}


# ── 5. Classification Coverage ───────────────────────────────────────────────
def evaluate_classification_coverage(classified_pages: dict, total_pages: int) -> dict:
    """
    Score: fraction of pages assigned to a meaningful category
    (anything other than 'other').
    """
    if not classified_pages or total_pages == 0:
        return {"score": 0.0, "reason": "No pages classified."}

    meaningful_pages = sum(
        len(v) for k, v in classified_pages.items() if k != "other"
    )
    score = round(meaningful_pages / total_pages, 2)
    reason = (
        f"{meaningful_pages}/{total_pages} pages classified into "
        f"meaningful categories (excluding 'other')."
    )
    return {"score": score, "reason": reason}
