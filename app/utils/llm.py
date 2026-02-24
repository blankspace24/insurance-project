import logging
import time
import random
from langsmith import traceable
from langsmith import get_current_run_tree
from mistralai import Mistral
from app.config.settings import MISTRAL_API_KEY, MISTRAL_MODEL

logger = logging.getLogger(__name__)

client = Mistral(api_key=MISTRAL_API_KEY)

# Retry Configuration
MAX_RETRIES = 3
BASE_DELAY = 1   # seconds
MAX_DELAY = 10   # cap backoff

# Approximate cost per 1K tokens (USD) — update to match your Mistral plan
COST_PER_1K_INPUT_TOKENS = 0.002
COST_PER_1K_OUTPUT_TOKENS = 0.006


@traceable(name="call_mistral", run_type="llm")
def call_mistral(prompt: str, caller: str = "") -> str:
    """
    Calls Mistral with retry + exponential backoff.

    LangSmith captures:
      - Input prompt & system message
      - Output content
      - Latency per attempt
      - Token usage (prompt / completion / total)
      - Estimated cost
      - Retry count & caller metadata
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

            # ── Log token usage & cost to LangSmith ──────────────────────────
            usage = getattr(response, "usage", None)
            if usage:
                prompt_tokens     = getattr(usage, "prompt_tokens", 0) or 0
                completion_tokens = getattr(usage, "completion_tokens", 0) or 0
                total_tokens      = getattr(usage, "total_tokens", 0) or 0

                estimated_cost = round(
                    (prompt_tokens / 1000) * COST_PER_1K_INPUT_TOKENS
                    + (completion_tokens / 1000) * COST_PER_1K_OUTPUT_TOKENS,
                    6
                )

                logger.info(
                    f"[Mistral] Tokens — prompt={prompt_tokens} "
                    f"completion={completion_tokens} total={total_tokens} "
                    f"cost≈${estimated_cost}"
                )

                # Push usage metadata into the active LangSmith run
                run_tree = get_current_run_tree()
                if run_tree:
                    run_tree.add_metadata({
                        "prompt_tokens":     prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens":      total_tokens,
                        "estimated_cost_usd": estimated_cost,
                        "model":             MISTRAL_MODEL,
                        "attempt":           attempt + 1,
                        "latency_seconds":   duration,
                        "caller":            caller or "unknown",
                    })
            # ─────────────────────────────────────────────────────────────────

            return content.strip()

        except Exception as e:
            attempt += 1

            if attempt >= MAX_RETRIES:
                logger.exception(f"[Mistral] Failed after {MAX_RETRIES} attempts")

                # Log failure metadata to LangSmith
                run_tree = get_current_run_tree()
                if run_tree:
                    run_tree.add_metadata({
                        "failed_after_attempts": MAX_RETRIES,
                        "error": str(e),
                        "caller": caller or "unknown",
                    })

                return ""

            delay = min(BASE_DELAY * (2 ** (attempt - 1)), MAX_DELAY)
            jitter = random.uniform(0, 0.5)
            sleep_time = delay + jitter

            logger.warning(
                f"[Mistral] Attempt {attempt} failed: {str(e)}. "
                f"Retrying in {round(sleep_time, 2)}s..."
            )

            time.sleep(sleep_time)
