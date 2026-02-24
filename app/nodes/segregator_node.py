import logging
import time
from langsmith import traceable, get_current_run_tree
from app.agents.segregator import segregate_pages
from app.utils.storage import save_json

logger = logging.getLogger(__name__)


@traceable(name="segregator_node", run_type="chain")
async def segregator_node(state):
    """
    Classify all pages and store structured classification.
    LangSmith metadata: claim_id, total pages, per-category counts, duration.
    """

    claim_id = state.get("claim_id", "unknown")
    start_time = time.time()

    logger.info(f"[SegregatorNode] Started | claim_id={claim_id}")

    # Log entry metadata immediately
    run_tree = get_current_run_tree()
    if run_tree:
        run_tree.add_metadata({"claim_id": claim_id, "node": "segregator_node"})

    try:
        pages = state.get("pages") or []
        folder_path = state.get("folder_path")

        if not pages:
            logger.warning(f"[SegregatorNode] No pages provided | claim_id={claim_id}")
            state["classified_pages"] = {}
            return state

        if not folder_path:
            logger.error(f"[SegregatorNode] folder_path missing | claim_id={claim_id}")
            state["classified_pages"] = {}
            return state

        logger.info(f"[SegregatorNode] Classifying {len(pages)} pages | claim_id={claim_id}")

        classified = await segregate_pages(pages)

        if not classified:
            logger.warning(f"[SegregatorNode] Classification returned empty result | claim_id={claim_id}")
            classified = {}

        state["classified_pages"] = classified
        save_json(folder_path, "classified_pages.json", classified)

        duration = round(time.time() - start_time, 2)

        # Log rich completion metadata
        if run_tree:
            category_counts = {k: len(v) for k, v in classified.items()}
            run_tree.add_metadata({
                "total_pages":       len(pages),
                "category_counts":   category_counts,
                "duration_seconds":  duration,
                "folder_path":       folder_path,
            })

        logger.info(f"[SegregatorNode] Completed in {duration}s | claim_id={claim_id}")

    except Exception:
        logger.exception(f"[SegregatorNode] Failed | claim_id={claim_id}")
        state["classified_pages"] = {}

    return state
