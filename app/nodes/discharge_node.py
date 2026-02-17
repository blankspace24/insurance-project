import logging
import time
from app.utils.helpers import extract_pages_text
from app.agents.discharge_agent import extract_discharge_info

logger = logging.getLogger(__name__)

def discharge_node(state):
    """
    Extract discharge summary details.
    """

    claim_id = state.get("claim_id", "unknown")
    start_time = time.time()

    logger.info(f"[DischargeNode] Started | claim_id={claim_id}")

    try:
        classified_pages = state.get("classified_pages") or {}
        page_numbers = classified_pages.get("discharge_summary") or []

        if not page_numbers:
            logger.warning(
                f"[DischargeNode] No discharge_summary pages found | claim_id={claim_id}"
            )
            state["discharge_data"] = {}
            return state

        logger.info(
            f"[DischargeNode] Pages identified {page_numbers} | claim_id={claim_id}"
        )

        pages = state.get("pages") or []
        text = extract_pages_text(pages, page_numbers)

        if not text or not text.strip():
            logger.warning(
                f"[DischargeNode] Extracted text is empty | claim_id={claim_id}"
            )
            state["discharge_data"] = {}
            return state

        logger.debug(
            f"[DischargeNode] Extracted text length={len(text)} | claim_id={claim_id}"
        )

        discharge_data = extract_discharge_info(text)

        if not discharge_data:
            logger.warning(
                f"[DischargeNode] LLM returned empty response | claim_id={claim_id}"
            )
            discharge_data = {}

        state["discharge_data"] = discharge_data

        duration = round(time.time() - start_time, 2)
        logger.info(
            f"[DischargeNode] Completed successfully in {duration}s | claim_id={claim_id}"
        )

    except Exception:
        logger.exception(f"[DischargeNode] Failed | claim_id={claim_id}")
        state["discharge_data"] = {}

    return state
