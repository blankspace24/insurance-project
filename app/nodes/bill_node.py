import logging
from app.utils.helpers import extract_pages_text
from app.agents.bill_agent import extract_bill_info

# Logger Configuration
logger = logging.getLogger(__name__)

def bill_node(state):
    """
    Extract itemized billing details.
    """

    claim_id = state.get("claim_id", "unknown")
    logger.info(f"Starting bill extraction for claim_id: {claim_id}")

    try:
        classified_pages = state.get("classified_pages", {})
        page_numbers = classified_pages.get("itemized_bill", [])

        if not page_numbers:
            logger.warning(f"No itemized_bill pages found for claim_id: {claim_id}")
            state["bill_data"] = {}
            return state

        logger.info(f"Bill pages identified for claim_id {claim_id}: {page_numbers}")

        # Extract text from relevant pages
        text = extract_pages_text(state.get("pages", []), page_numbers)
        logger.debug(f"Extracted bill text length for claim_id {claim_id}: {len(text)}")

        # Call LLM extraction
        bill_data = extract_bill_info(text)

        if not bill_data:
            logger.warning(f"Bill extraction returned empty data for claim_id: {claim_id}")

        state["bill_data"] = bill_data

        logger.info(f"Bill extraction completed for claim_id: {claim_id}")

    except Exception:
        logger.exception(f"Bill node failed for claim_id: {claim_id}")
        state["bill_data"] = {}

    return state
