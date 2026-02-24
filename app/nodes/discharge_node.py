import logging
import time
from langsmith import traceable, get_current_run_tree
from app.utils.helpers import extract_pages_text
from app.agents.discharge_agent import extract_discharge_info

logger = logging.getLogger(__name__)


@traceable(name="discharge_node", run_type="chain")
def discharge_node(state):
    """
    Extract discharge summary details.
    LangSmith metadata: claim_id, page_numbers used, extracted field count, duration.
    """

    claim_id = state.get("claim_id", "unknown")
    start_time = time.time()

    logger.info(f"[DischargeNode] Started | claim_id={claim_id}")

    run_tree = get_current_run_tree()
    if run_tree:
        run_tree.add_metadata({"claim_id": claim_id, "node": "discharge_node"})

    try:
        classified_pages = state.get("classified_pages") or {}
        page_numbers = classified_pages.get("discharge_summary") or []

        if not page_numbers:
            logger.warning(f"[DischargeNode] No discharge_summary pages found | claim_id={claim_id}")
            if run_tree:
                run_tree.add_metadata({"status": "skipped", "reason": "no discharge_summary pages"})
            state["discharge_data"] = {}
            return state

        logger.info(f"[DischargeNode] Pages identified {page_numbers} | claim_id={claim_id}")

        pages = state.get("pages") or []
        text = extract_pages_text(pages, page_numbers)

        if not text or not text.strip():
            logger.warning(f"[DischargeNode] Extracted text is empty | claim_id={claim_id}")
            state["discharge_data"] = {}
            return state

        discharge_data = extract_discharge_info(text)

        if not discharge_data:
            logger.warning(f"[DischargeNode] LLM returned empty response | claim_id={claim_id}")
            discharge_data = {}

        state["discharge_data"] = discharge_data

        duration = round(time.time() - start_time, 2)

        if run_tree:
            run_tree.add_metadata({
                "page_numbers":      page_numbers,
                "text_length":       len(text),
                "fields_extracted":  list(discharge_data.keys()),
                "duration_seconds":  duration,
                "status":            "success",
            })

        logger.info(f"[DischargeNode] Completed in {duration}s | claim_id={claim_id}")

    except Exception:
        logger.exception(f"[DischargeNode] Failed | claim_id={claim_id}")
        state["discharge_data"] = {}

    return state
