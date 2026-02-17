import logging
from fastapi import FastAPI, UploadFile, Form, File
from app.utils.pdf_parser import parse_pdf_to_pages
from app.utils.storage import create_claim_folder, save_json
from app.graph.workflow import build_graph

# ─── Configure logging ───────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

logger = logging.getLogger("claim-processor")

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
    logger.info(f"Received new claim processing request | claim_id={claim_id} | filename={file.filename}")

    try:
        # 1. Parse PDF
        logger.info(f"Starting PDF parsing for claim {claim_id}")
        pages = parse_pdf_to_pages(file)
        logger.info(f"PDF parsed successfully | {len(pages)} pages extracted")

        # 2. Create folder
        logger.debug(f"Creating storage folder for claim {claim_id}")
        folder_path = create_claim_folder(claim_id)
        logger.info(f"Storage folder created: {folder_path}")

        # 3. Save raw pages
        logger.debug(f"Saving raw pages JSON for claim {claim_id}")
        save_json(folder_path, "raw_pages.json", pages)
        logger.info("Raw pages saved to disk")

        # 4. Build initial state
        initial_state = {
            "claim_id": claim_id,
            "folder_path": folder_path,
            "pages": pages,
            "classified_pages": {},
            "id_data": {},
            "discharge_data": {},
            "bill_data": {},
            "final_output": {}
        }
        logger.debug("Initial state prepared")

        # 5. Run LangGraph
        logger.info(f"Starting LangGraph workflow for claim {claim_id}")
        result = await graph.ainvoke(initial_state)
        logger.info(f"LangGraph workflow completed successfully for claim {claim_id}")

        final_output = result.get("final_output", {})
        
        logger.info(
            f"Processing finished | claim_id={claim_id} | "
            f"output_keys={list(final_output.keys())}"
        )

        return {
            "status": "success",
            "claim_id": claim_id,
            "final_output": final_output
        }

    except Exception as e:
        logger.exception(
            f"Error processing claim {claim_id} | filename={file.filename}",
            extra={"error": str(e)}
        )
        return {
            "status": "error",
            "claim_id": claim_id,
            "message": "Processing failed. Please check server logs.",
            "detail": str(e) if logging.getLogger().isEnabledFor(logging.DEBUG) else None
        }


if __name__ == "__main__":
    import uvicorn
    
    logger.info("Starting FastAPI server on http://0.0.0.0:8001")
    uvicorn.run("main:app",host="0.0.0.0",port=8001,reload=False,log_level="info",)