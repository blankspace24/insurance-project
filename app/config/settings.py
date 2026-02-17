import os
from dotenv import load_dotenv

load_dotenv()


MISTRAL_API_KEY: str = os.getenv("MISTRAL_API_KEY")
MISTRAL_MODEL: str = os.getenv("MISTRAL_MODEL", "mistral-large-latest")


