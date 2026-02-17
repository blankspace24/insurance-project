import os
import json
import logging
import time
import tempfile

logger = logging.getLogger(__name__)

BASE_DATA_PATH = "data"

def create_claim_folder(claim_id: str) -> str:
    """
    Create claim-specific folder.
    """

    start_time = time.time()

    if not claim_id:
        logger.error("[Storage] claim_id is required")
        raise ValueError("claim_id cannot be empty")

    try:
        folder_path = os.path.join(BASE_DATA_PATH, f"claim_{claim_id}")
        os.makedirs(folder_path, exist_ok=True)

        duration = round(time.time() - start_time, 2)
        logger.info(
            f"[Storage] Claim folder ready: {folder_path} "
            f"| claim_id={claim_id} | {duration}s"
        )

        return folder_path

    except Exception:
        logger.exception(f"[Storage] Failed to create folder | claim_id={claim_id}")
        raise

def save_json(folder_path: str, filename: str, data):
    """
    Save JSON file inside claim folder using atomic write.
    Prevents file corruption.
    """

    start_time = time.time()

    if not folder_path or not filename:
        logger.error("[Storage] folder_path and filename are required")
        raise ValueError("Invalid folder_path or filename")

    try:
        os.makedirs(folder_path, exist_ok=True)

        file_path = os.path.join(folder_path, filename)

        # Atomic write using temp file
        with tempfile.NamedTemporaryFile(
            mode="w",
            delete=False,
            dir=folder_path,
            encoding="utf-8"
        ) as tmp_file:
            json.dump(data, tmp_file, indent=4)
            temp_path = tmp_file.name

        os.replace(temp_path, file_path)

        duration = round(time.time() - start_time, 2)
        logger.info(
            f"[Storage] JSON saved: {filename} "
            f"| path={folder_path} | {duration}s"
        )

    except Exception:
        logger.exception(
            f"[Storage] Failed saving JSON: {filename} | path={folder_path}"
        )
        raise
