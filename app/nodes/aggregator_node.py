import logging
from app.utils.storage import save_json

# Logger Configuration
logger = logging.getLogger(__name__)

def aggregator_node(state):
    """
    Aggregates all extracted claim information
    and saves final structured JSON output.
    """

    claim_id = state.get("claim_id", "unknown")
    folder_path = state.get("folder_path")

    logger.info(f"Starting aggregation for claim_id: {claim_id}")

    try:
        if not folder_path:
            logger.error(f"Folder path missing for claim_id: {claim_id}")
            return state
        # Build final structured output
        state["final_output"] = {
            "claim_id": claim_id,
            "identity_info": state.get("id_data", {}),
            "discharge_summary": state.get("discharge_data", {}),
            "itemized_bill": state.get("bill_data", {})
        }

        logger.debug(f"Final aggregated output for claim_id {claim_id}: {state['final_output']}")

        # Save final JSON
        logger.info(f"Saving final_output.json for claim_id: {claim_id}")
        save_json(folder_path, "final_output.json", state["final_output"])

        logger.info(f"Aggregation completed successfully for claim_id: {claim_id}")

    except Exception:
        logger.exception(f"Aggregation failed for claim_id: {claim_id}")

    return state
