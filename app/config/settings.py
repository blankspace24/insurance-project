import os
from dotenv import load_dotenv

load_dotenv()

# ── Mistral ──────────────────────────────────────────────────────────────────
MISTRAL_API_KEY: str = os.getenv("MISTRAL_API_KEY")
MISTRAL_MODEL: str = os.getenv("MISTRAL_MODEL")

# ── LangSmith ────────────────────────────────────────────────────────────────
# These environment variables are read automatically by the langsmith SDK.
# Setting them here ensures they are loaded from .env before any other import.
LANGCHAIN_TRACING_V2: str = os.getenv("LANGCHAIN_TRACING_V2")
LANGCHAIN_API_KEY: str = os.getenv("LANGCHAIN_API_KEY")
LANGCHAIN_PROJECT: str = os.getenv("LANGCHAIN_PROJECT")

# Propagate to os.environ so downstream SDKs (langsmith, langgraph) pick them up
os.environ.setdefault("LANGCHAIN_TRACING_V2", LANGCHAIN_TRACING_V2)
os.environ.setdefault("LANGCHAIN_API_KEY", LANGCHAIN_API_KEY)
os.environ.setdefault("LANGCHAIN_PROJECT", LANGCHAIN_PROJECT)
