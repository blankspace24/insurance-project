import logging
import time
from langsmith import traceable, get_current_run_tree
from app.utils.helpers import extract_pages_text
from app.agents.bill_agent import extract_bill_info

logger = logging.getLogger(__name__)


@traceable(name="bill_node", run_type="chain")
def bill_node(state):
    """
    Extract itemized billing details.
    LangSmith metadata: claim_id, page_numbers, item count, total amount, duration.
    """

    claim_id = state.get("claim_id", "unknown")
    start_time = time.time()

    logger.info(f"[BillNode] Starting bill extraction | claim_id={claim_id}")

    run_tree = get_current_run_tree()
    if run_tree:
        run_tree.add_metadata({"claim_id": claim_id, "node": "bill_node"})

    try:
        classified_pages = state.get("classified_pages", {})
        page_numbers = classified_pages.get("itemized_bill", [])

        if not page_numbers:
            logger.warning(f"[BillNode] No itemized_bill pages found | claim_id={claim_id}")
            if run_tree:
                run_tree.add_metadata({"status": "skipped", "reason": "no itemized_bill pages"})
            state["bill_data"] = {}
            return state

        logger.info(f"[BillNode] Pages identified {page_numbers} | claim_id={claim_id}")

        text = extract_pages_text(state.get("pages", []), page_numbers)

        bill_data = extract_bill_info(text)

        if not bill_data:
            logger.warning(f"[BillNode] Bill extraction returned empty data | claim_id={claim_id}")

        state["bill_data"] = bill_data

        duration = round(time.time() - start_time, 2)

        if run_tree:
            items = bill_data.get("items", []) if bill_data else []
            run_tree.add_metadata({
                "page_numbers":      page_numbers,
                "text_length":       len(text),
                "item_count":        len(items),
                "total_amount":      bill_data.get("total_amount") if bill_data else None,
                "duration_seconds":  duration,
                "status":            "success",
            })

        logger.info(f"[BillNode] Completed in {duration}s | claim_id={claim_id}")

    except Exception:
        logger.exception(f"[BillNode] Failed | claim_id={claim_id}")
        state["bill_data"] = {}

    return state
