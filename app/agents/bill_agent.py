import json
import re
import logging
from langsmith import traceable
from app.utils.llm import call_mistral

# Configure logger
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def safe_json_parse(response: str) -> dict:
    try:
        parsed = json.loads(response)
        logger.info("JSON parsed successfully without cleanup.")
        return parsed

    except json.JSONDecodeError as e:
        logger.warning("Direct JSON parsing failed. Attempting regex extraction.")
        logger.debug(f"Original response: {response}")
        logger.debug(f"JSONDecodeError: {str(e)}")

        match = re.search(r"\{.*\}", response, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group())
                logger.info("JSON parsed successfully after regex cleanup.")
                return parsed
            except json.JSONDecodeError as inner_e:
                logger.error("Regex JSON parsing failed.")
                logger.debug(f"Extracted JSON string: {match.group()}")
                logger.debug(f"Inner JSONDecodeError: {str(inner_e)}")
                return {}

        logger.error("No JSON object found in LLM response.")
        return {}


@traceable(name="extract_bill_info", run_type="chain")
def extract_bill_info(text: str) -> dict:
    """
    Extract itemized billing information.
    Traced by LangSmith as a chain run — captures input text and extracted JSON output.
    """

    logger.info("Starting bill information extraction.")
    logger.debug(f"Input text length: {len(text)}")

    prompt = f"""
Extract itemized billing details.

Return STRICT JSON only.

Format:
{{
  "items": [
    {{
      "item_name": "",
      "quantity": "",
      "unit_price": "",
      "total_price": ""
    }}
  ],
  "total_amount": ""
}}

If total_amount is not explicitly mentioned, calculate it from item totals.

If any field is missing, return null.

Document:
{text}
"""

    try:
        logger.info("Calling Mistral LLM for bill extraction.")
        response = call_mistral(prompt, caller="bill_agent")

        logger.debug(f"Raw LLM response: {response}")

        parsed_response = safe_json_parse(response)

        if not parsed_response:
            logger.warning("Parsed response is empty.")

        logger.info("Bill extraction completed successfully.")
        return parsed_response

    except Exception as e:
        logger.exception("Unexpected error during bill extraction.")
        return {}
