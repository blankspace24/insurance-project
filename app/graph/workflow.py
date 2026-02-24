import logging
from langsmith import traceable
from langgraph.graph import StateGraph, END

from app.graph.state import ClaimState

from app.nodes.segregator_node import segregator_node
from app.nodes.id_node import id_node
from app.nodes.discharge_node import discharge_node
from app.nodes.bill_node import bill_node
from app.nodes.aggregator_node import aggregator_node

# Logger Configuration
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


@traceable(name="build_graph", run_type="chain")
def build_graph():
    """
    Build and compile the LangGraph workflow for claim processing.

    LangSmith tracing is automatic for LangGraph when LANGCHAIN_TRACING_V2=true.
    Each node execution (segregator → id_agent → discharge_agent → bill_agent → aggregator)
    will appear as a child span inside the top-level graph run in the dashboard.
    The @traceable on build_graph traces the graph construction itself (one-time at startup).
    """

    logger.info("Initializing LangGraph for claim processing.")

    try:
        builder = StateGraph(ClaimState)
        logger.debug("StateGraph initialized with ClaimState.")

        # Add Nodes
        logger.info("Adding nodes to graph.")

        builder.add_node("segregator", segregator_node)
        logger.debug("Added node: segregator")

        builder.add_node("id_agent", id_node)
        logger.debug("Added node: id_agent")

        builder.add_node("discharge_agent", discharge_node)
        logger.debug("Added node: discharge_agent")

        builder.add_node("bill_agent", bill_node)
        logger.debug("Added node: bill_agent")

        builder.add_node("aggregator", aggregator_node)
        logger.debug("Added node: aggregator")

        # Define Flow
        logger.info("Setting entry point and edges.")

        builder.set_entry_point("segregator")

        builder.add_edge("segregator", "id_agent")
        builder.add_edge("id_agent", "discharge_agent")
        builder.add_edge("discharge_agent", "bill_agent")
        builder.add_edge("bill_agent", "aggregator")
        builder.add_edge("aggregator", END)

        logger.info("Graph edges configured successfully.")

        compiled_graph = builder.compile()

        logger.info("LangGraph compiled successfully.")

        return compiled_graph

    except Exception:
        logger.exception("Failed to build LangGraph workflow.")
        raise
