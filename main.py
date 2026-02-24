import asyncio
import logging
import os
from fastapi import FastAPI, UploadFile, Form, File
from langsmith import Client as LangSmithClient

from app.config.settings import LANGCHAIN_PROJECT, LANGCHAIN_TRACING_V2
from app.utils.pdf_parser import parse_pdf_to_pages
from app.utils.storage import create_claim_folder, save_json
from app.graph.workflow import build_graph
from app.evaluation.feedback import submit_claim_feedback

# ─── Configure logging ───────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("claim-processor")

# ─── LangSmith startup confirmation ─────────────────────────────────────────
TRACING_ENABLED = LANGCHAIN_TRACING_V2 and LANGCHAIN_TRACING_V2.lower() == "true"

if TRACING_ENABLED:
    logger.info(
        f"[LangSmith] Tracing ENABLED | Project: '{LANGCHAIN_PROJECT}' | "
        f"Dashboard: https://smith.langchain.com"
    )
else:
    logger.warning(
        "[LangSmith] Tracing DISABLED — set LANGCHAIN_TRACING_V2=true in .env to enable."
    )

app = FastAPI(title="Claim Document Processor")

# Build the LangGraph once at startup
logger.info("Initializing LangGraph workflow...")
graph = build_graph()
logger.info("LangGraph workflow initialized successfully")


@app.post("/api/process")
async def process_claim(
    claim_id: str = Form(...),
    file: UploadFile = File(...)
):
    logger.info(
        f"Received new claim processing request | claim_id={claim_id} | filename={file.filename}"
    )

    try:
        # 1. Parse PDF
        pages = parse_pdf_to_pages(file)
        logger.info(f"PDF parsed | {len(pages)} pages | claim_id={claim_id}")

        # 2. Create folder & save raw pages
        folder_path = create_claim_folder(claim_id)
        save_json(folder_path, "raw_pages.json", pages)

        # 3. Build initial state
        initial_state = {
            "claim_id":        claim_id,
            "folder_path":     folder_path,
            "pages":           pages,
            "classified_pages": {},
            "id_data":         {},
            "discharge_data":  {},
            "bill_data":       {},
            "final_output":    {}
        }

        # ── LangSmith config ──────────────────────────────────────────────────
        #
        # THREADS:
        #   thread_id groups all traces for the same claim together in one
        #   "thread" in LangSmith → useful when a claim is reprocessed.
        #
        # AUTOMATION TAGS:
        #   Tags appear in the filter sidebar and can trigger automations.
        #   Create a rule in LangSmith: Settings → Automations → e.g.
        #   "If tag=claim-processor AND error → send Slack alert"
        #
        # INSIGHTS / ANALYTICS:
        #   Consistent metadata keys (claim_id, page_count, filename) let you
        #   group/filter in the Insights dashboard for trend charts.
        # ──────────────────────────────────────────────────────────────────────
        run_config = {
            "run_name": f"claim-{claim_id}",          # shown as trace title
            "tags": [                                  # AUTOMATIONS filter by tags
                "claim-processor",
                "production",
                f"pages-{len(pages)}",                # e.g. pages-5
            ],
            "metadata": {                              # INSIGHTS key-value filters
                "claim_id":   claim_id,
                "page_count": len(pages),
                "filename":   file.filename,
                "project":    LANGCHAIN_PROJECT,
            },
            "configurable": {
                "thread_id": claim_id,                 # THREADS: group by claim
            },
        }

        # 4. Run LangGraph (all nodes + agents auto-traced)
        logger.info(f"Starting LangGraph workflow | claim_id={claim_id}")
        result = await graph.ainvoke(initial_state, config=run_config)
        logger.info(f"LangGraph workflow completed | claim_id={claim_id}")

        # ── Evaluators → post scores to LangSmith Feedback ───────────────────
        # Query by run_name (set above as "claim-{claim_id}") to find the
        # top-level run_id and attach automated evaluator feedback to it.
        if TRACING_ENABLED:
            try:
                # Brief pause so LangSmith ingests the trace before querying
                await asyncio.sleep(2)

                ls_client = LangSmithClient()
                # Filter by run name — the LangSmith filter DSL uses eq(name, "...")
                runs = list(ls_client.list_runs(
                    project_name=LANGCHAIN_PROJECT,
                    filter=f'eq(name, "claim-{claim_id}")',
                    limit=1,
                    is_root=True,
                ))
                if runs:
                    run_id = str(runs[0].id)
                    logger.info(f"[LangSmith] Submitting evaluator feedback | run_id={run_id}")
                    submit_claim_feedback(run_id=run_id, result=result)
                else:
                    logger.warning("[LangSmith] Could not find run to attach feedback to.")
            except Exception:
                logger.exception("[LangSmith] Feedback submission error (non-fatal).")

        # ─────────────────────────────────────────────────────────────────────

        final_output = result.get("final_output", {})
        logger.info(
            f"Processing finished | claim_id={claim_id} | "
            f"output_keys={list(final_output.keys())}"
        )

        return {
            "status":       "success",
            "claim_id":     claim_id,
            "final_output": final_output
        }

    except Exception as e:
        logger.exception(
            f"Error processing claim {claim_id} | filename={file.filename}",
            extra={"error": str(e)}
        )
        return {
            "status":   "error",
            "claim_id": claim_id,
            "message":  "Processing failed. Please check server logs.",
            "detail":   str(e) if logging.getLogger().isEnabledFor(logging.DEBUG) else None
        }


if __name__ == "__main__":
    import uvicorn
    logger.info("Starting FastAPI server on http://0.0.0.0:8001")
    uvicorn.run("main:app", host="0.0.0.0", port=8001, reload=False, log_level="info")