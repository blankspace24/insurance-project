import logging
import time
from langsmith import traceable, get_current_run_tree
from app.utils.helpers import extract_pages_text
from app.agents.id_agent import extract_identity_info

logger = logging.getLogger(__name__)


@traceable(name="id_node", run_type="chain")
def id_node(state):
    """
    Extract identity information from classified pages.
    LangSmith metadata: claim_id, page_numbers used, extracted field count, duration.
    """

    claim_id = state.get("claim_id", "unknown")
    start_time = time.time()

    logger.info(f"[IDNode] Started | claim_id={claim_id}")

    run_tree = get_current_run_tree()
    if run_tree:
        run_tree.add_metadata({"claim_id": claim_id, "node": "id_node"})

    try:
        classified_pages = state.get("classified_pages") or {}
        page_numbers = classified_pages.get("identity_document") or []

        if not page_numbers:
            logger.warning(f"[IDNode] No identity_document pages found | claim_id={claim_id}")
            if run_tree:
                run_tree.add_metadata({"status": "skipped", "reason": "no identity_document pages"})
            state["id_data"] = {}
            return state

        logger.info(f"[IDNode] Pages identified {page_numbers} | claim_id={claim_id}")

        pages = state.get("pages") or []
        text = extract_pages_text(pages, page_numbers)

        if not text or not text.strip():
            logger.warning(f"[IDNode] Extracted text is empty | claim_id={claim_id}")
            state["id_data"] = {}
            return state

        identity_data = extract_identity_info(text)

        if not identity_data:
            logger.warning(f"[IDNode] LLM returned empty response | claim_id={claim_id}")
            identity_data = {}

        state["id_data"] = identity_data

        duration = round(time.time() - start_time, 2)

        if run_tree:
            run_tree.add_metadata({
                "page_numbers":      page_numbers,
                "text_length":       len(text),
                "fields_extracted":  list(identity_data.keys()),
                "duration_seconds":  duration,
                "status":            "success",
            })

        logger.info(f"[IDNode] Completed in {duration}s | claim_id={claim_id}")

    except Exception:
        logger.exception(f"[IDNode] Failed | claim_id={claim_id}")
        state["id_data"] = {}

    return state
