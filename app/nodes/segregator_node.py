import logging
import time
from app.agents.segregator import segregate_pages
from app.utils.storage import save_json

logger = logging.getLogger(__name__)

async def segregator_node(state):
    """
    Classify all pages and store structured classification.
    """

    claim_id = state.get("claim_id", "unknown")
    start_time = time.time()

    logger.info(f"[SegregatorNode] Started | claim_id={claim_id}")

    try:
        pages = state.get("pages") or []
        folder_path = state.get("folder_path")

        if not pages:
            logger.warning(
                f"[SegregatorNode] No pages provided | claim_id={claim_id}"
            )
            state["classified_pages"] = {}
            return state

        if not folder_path:
            logger.error(
                f"[SegregatorNode] folder_path missing | claim_id={claim_id}"
            )
            state["classified_pages"] = {}
            return state

        logger.info(
            f"[SegregatorNode] Classifying {len(pages)} pages | claim_id={claim_id}"
        )

        classified = await segregate_pages(pages)

        if not classified:
            logger.warning(
                f"[SegregatorNode] Classification returned empty result | claim_id={claim_id}"
            )
            classified = {}

        state["classified_pages"] = classified

        # Save classification JSON
        logger.info(
            f"[SegregatorNode] Saving classified_pages.json | claim_id={claim_id}"
        )
        save_json(folder_path, "classified_pages.json", classified)

        duration = round(time.time() - start_time, 2)
        logger.info(
            f"[SegregatorNode] Completed in {duration}s | claim_id={claim_id}"
        )

    except Exception:
        logger.exception(f"[SegregatorNode] Failed | claim_id={claim_id}")
        state["classified_pages"] = {}

    return state
