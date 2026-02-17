import logging
import time
from app.utils.helpers import extract_pages_text
from app.agents.id_agent import extract_identity_info

logger = logging.getLogger(__name__)

def id_node(state):
    """
    Extract identity information from classified pages.
    """

    claim_id = state.get("claim_id", "unknown")
    start_time = time.time()

    logger.info(f"[IDNode] Started | claim_id={claim_id}")

    try:
        classified_pages = state.get("classified_pages") or {}
        page_numbers = classified_pages.get("identity_document") or []

        if not page_numbers:
            logger.warning(
                f"[IDNode] No identity_document pages found | claim_id={claim_id}"
            )
            state["id_data"] = {}
            return state

        logger.info(
            f"[IDNode] Pages identified {page_numbers} | claim_id={claim_id}"
        )

        pages = state.get("pages") or []
        text = extract_pages_text(pages, page_numbers)

        if not text or not text.strip():
            logger.warning(
                f"[IDNode] Extracted text is empty | claim_id={claim_id}"
            )
            state["id_data"] = {}
            return state

        logger.debug(
            f"[IDNode] Extracted text length={len(text)} | claim_id={claim_id}"
        )

        identity_data = extract_identity_info(text)

        if not identity_data:
            logger.warning(
                f"[IDNode] LLM returned empty response | claim_id={claim_id}"
            )
            identity_data = {}

        state["id_data"] = identity_data

        duration = round(time.time() - start_time, 2)
        logger.info(
            f"[IDNode] Completed successfully in {duration}s | claim_id={claim_id}"
        )

    except Exception:
        logger.exception(f"[IDNode] Failed | claim_id={claim_id}")
        state["id_data"] = {}

    return state
