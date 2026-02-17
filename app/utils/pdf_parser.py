import pdfplumber
import tempfile
import os
import logging
import time
from typing import List, Dict, Any
from fastapi import UploadFile

logger = logging.getLogger(__name__)

def clean_text(text: str) -> str:
    """Basic text cleaning."""
    if not text:
        return ""
    return " ".join(text.split())

def extract_tables(page) -> List[List[List[str]]]:
    """
    Extract tables safely.
    Returns list of tables (rows x columns).
    """
    try:
        tables = page.extract_tables()
        return tables if tables else []
    except Exception:
        logger.exception("[PDFParser] Table extraction failed for a page")
        return []

def parse_pdf_to_pages(file: UploadFile) -> List[Dict[str, Any]]:
    """
    Production-ready PDF parser.
    Converts PDF to structured page-level JSON.
    """

    start_time = time.time()
    pages_data = []

    logger.info(f"[PDFParser] Started parsing file: {file.filename}")

    # Save uploaded file temporarily
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(file.file.read())
            tmp_path = tmp.name

        logger.debug(f"[PDFParser] Temporary file created at {tmp_path}")

    except Exception:
        logger.exception("[PDFParser] Failed to create temporary file")
        return []

    try:
        with pdfplumber.open(tmp_path) as pdf:

            total_pages = len(pdf.pages)
            logger.info(f"[PDFParser] Total pages detected: {total_pages}")

            for i, page in enumerate(pdf.pages):
                try:
                    raw_text = page.extract_text()
                    text = clean_text(raw_text)
                    tables = extract_tables(page)

                    page_data = {
                        "page_no": i + 1,
                        "text": text,
                        "tables": tables,
                        "metadata": {
                            "char_count": len(text),
                            "has_tables": len(tables) > 0
                        },
                        "predicted_type": None
                    }

                    pages_data.append(page_data)

                    logger.debug(
                        f"[PDFParser] Page {i+1} processed | "
                        f"chars={len(text)} | tables={len(tables)}"
                    )

                except Exception:
                    logger.exception(f"[PDFParser] Failed processing page {i+1}")

    except Exception:
        logger.exception("[PDFParser] Failed opening or reading PDF")
        return []

    finally:
        try:
            os.remove(tmp_path)
            logger.debug("[PDFParser] Temporary file removed")
        except Exception:
            logger.warning("[PDFParser] Failed to remove temporary file")

    duration = round(time.time() - start_time, 2)
    logger.info(f"[PDFParser] Completed in {duration}s")

    return pages_data
