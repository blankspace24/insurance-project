import logging
import time
from langsmith import traceable, get_current_run_tree
from app.utils.storage import save_json

logger = logging.getLogger(__name__)


@traceable(name="aggregator_node", run_type="chain")
def aggregator_node(state):
    """
    Aggregates all extracted claim information and saves final structured JSON output.
    LangSmith metadata: claim_id, which sections were populated, duration.
    """

    claim_id = state.get("claim_id", "unknown")
    folder_path = state.get("folder_path")
    start_time = time.time()

    logger.info(f"[AggregatorNode] Starting aggregation | claim_id={claim_id}")

    run_tree = get_current_run_tree()
    if run_tree:
        run_tree.add_metadata({"claim_id": claim_id, "node": "aggregator_node"})

    try:
        if not folder_path:
            logger.error(f"[AggregatorNode] Folder path missing | claim_id={claim_id}")
            return state

        id_data       = state.get("id_data") or {}
        discharge_data = state.get("discharge_data") or {}
        bill_data     = state.get("bill_data") or {}

        state["final_output"] = {
            "claim_id":         claim_id,
            "identity_info":    id_data,
            "discharge_summary": discharge_data,
            "itemized_bill":    bill_data,
        }

        save_json(folder_path, "final_output.json", state["final_output"])

        duration = round(time.time() - start_time, 2)

        if run_tree:
            run_tree.add_metadata({
                "sections_populated": {
                    "identity_info":     bool(id_data),
                    "discharge_summary": bool(discharge_data),
                    "itemized_bill":     bool(bill_data),
                },
                "output_keys":      list(state["final_output"].keys()),
                "duration_seconds": duration,
                "status":           "success",
            })

        logger.info(f"[AggregatorNode] Completed in {duration}s | claim_id={claim_id}")

    except Exception:
        logger.exception(f"[AggregatorNode] Failed | claim_id={claim_id}")

    return state
