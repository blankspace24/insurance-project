import asyncio
import logging
from typing import List, Dict
from langsmith import traceable
from app.utils.llm import call_mistral

# Logger Configuration
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# Configuration
SEMAPHORE_LIMIT = 5
semaphore = asyncio.Semaphore(SEMAPHORE_LIMIT)

VALID_CATEGORIES = {
    "claim_forms",
    "cheque_or_bank_details",
    "identity_document",
    "itemized_bill",
    "discharge_summary",
    "prescription",
    "investigation_report",
    "cash_receipt",
    "other"
}


# Helper: Normalize Label
def normalize_label(label: str) -> str:
    logger.debug(f"Raw LLM label: {label}")

    label = label.strip().lower()
    label = label.replace(" ", "_").replace("-", "_")

    if label in VALID_CATEGORIES:
        logger.debug(f"Normalized label matched directly: {label}")
        return label

    for category in VALID_CATEGORIES:
        if category in label:
            logger.debug(f"Normalized label matched partially: {category}")
            return category

    logger.warning(f"Label not recognized, defaulting to 'other': {label}")
    return "other"


# LLM Classification (Single Page) — traced as a chain in LangSmith
@traceable(name="classify_page_llm", run_type="chain")
def classify_page_llm(page: dict) -> str:
    """
    Classify a single page using LLM.
    Traced by LangSmith as a chain — captures page input and predicted category.
    """

    page_no = page.get("page_no", "unknown")
    logger.info(f"Classifying page {page_no}")

    prompt = f"""
You are an expert insurance claim document classifier.

Classify this page into ONE category:

- claim_forms
- cheque_or_bank_details
- identity_document
- itemized_bill
- discharge_summary
- prescription
- investigation_report
- cash_receipt
- other

Return ONLY the category name.

TEXT:
{page.get('text', '')[:3000]}

TABLES:
{page.get('tables', [])}
"""

    try:
        logger.debug(f"Calling LLM for page {page_no}")
        response = call_mistral(prompt, caller="segregator")

        logger.debug(f"LLM raw response for page {page_no}: {response}")

        label = normalize_label(response)
        logger.info(f"Page {page_no} classified as: {label}")

        return label

    except Exception:
        logger.exception(f"LLM classification failed for page {page_no}")
        return "other"


# Async Wrapper (Parallel Safe)
async def classify_page_async(page: Dict) -> Dict:
    """
    Async classification with semaphore + timeout protection.
    """

    page_no = page.get("page_no", "unknown")
    logger.debug(f"Acquiring semaphore for page {page_no}")

    async with semaphore:
        loop = asyncio.get_running_loop()

        try:
            label = await asyncio.wait_for(
                loop.run_in_executor(None, classify_page_llm, page),
                timeout=15
            )

        except asyncio.TimeoutError:
            logger.error(f"Timeout during classification for page {page_no}")
            label = "other"

        except Exception:
            logger.exception(f"Unexpected async error for page {page_no}")
            label = "other"

        if label not in VALID_CATEGORIES:
            logger.warning(f"Invalid label detected for page {page_no}: {label}")
            label = "other"

        page["predicted_type"] = label
        logger.debug(f"Final label set for page {page_no}: {label}")

        return page


# Main Parallel Segregator
async def segregate_pages(pages: List[Dict]) -> Dict[str, List[int]]:
    """
    Classify all pages in parallel.
    Returns structured classification dictionary.
    """

    logger.info(f"Starting segregation for {len(pages)} pages")

    classification = {
        "claim_forms": [],
        "cheque_or_bank_details": [],
        "identity_document": [],
        "itemized_bill": [],
        "discharge_summary": [],
        "prescription": [],
        "investigation_report": [],
        "cash_receipt": [],
        "other": []
    }

    if not pages:
        logger.warning("No pages provided for classification.")
        return classification

    tasks = [classify_page_async(page) for page in pages]

    results = await asyncio.gather(*tasks, return_exceptions=True)

    for result in results:
        if isinstance(result, Exception):
            logger.error(f"Task failed with exception: {result}")
            continue

        label = result.get("predicted_type", "other")
        page_no = result.get("page_no")

        if label not in classification:
            logger.warning(f"Unknown label encountered: {label}")
            label = "other"

        classification[label].append(page_no)

    logger.info("Segregation completed successfully.")
    logger.debug(f"Final classification result: {classification}")

    return classification
