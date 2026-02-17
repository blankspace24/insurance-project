import logging
import time
import random
from mistralai import Mistral
from app.config.settings import MISTRAL_API_KEY, MISTRAL_MODEL

logger = logging.getLogger(__name__)

client = Mistral(api_key=MISTRAL_API_KEY)

# Retry Configuration
MAX_RETRIES = 3
BASE_DELAY = 1  # seconds
MAX_DELAY = 10  # cap backoff


def call_mistral(prompt: str) -> str:
    """
    Calls Mistral with retry + exponential backoff.
    """

    attempt = 0

    while attempt < MAX_RETRIES:
        start_time = time.time()

        try:
            logger.info(f"[Mistral] Attempt {attempt + 1} started")

            response = client.chat.complete(
                model=MISTRAL_MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a precise document processing assistant."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.7
            )

            if not response or not response.choices:
                raise ValueError("Empty response from Mistral")

            content = response.choices[0].message.content

            if not content:
                raise ValueError("Empty content from Mistral")

            duration = round(time.time() - start_time, 2)
            logger.info(f"[Mistral] Success in {duration}s on attempt {attempt + 1}")

            return content.strip()

        except Exception as e:
            attempt += 1

            if attempt >= MAX_RETRIES:
                logger.exception(
                    f"[Mistral] Failed after {MAX_RETRIES} attempts"
                )
                return ""

            # Exponential backoff with jitter
            delay = min(BASE_DELAY * (2 ** (attempt - 1)), MAX_DELAY)
            jitter = random.uniform(0, 0.5)
            sleep_time = delay + jitter

            logger.warning(
                f"[Mistral] Attempt {attempt} failed: {str(e)}. "
                f"Retrying in {round(sleep_time, 2)}s..."
            )

            time.sleep(sleep_time)
