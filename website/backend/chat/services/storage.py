# website/backend/chat/services/storage.py
from __future__ import annotations
from pathlib import Path
from fastapi import UploadFile

from core.paths import ensure_session_tree  # authoritative path builder

# Policy
ALLOWED_EXTS = {"pdf", "docx", "pptx"}
MAX_UPLOAD_MB = 25

def ensure_dirs(user_id: str, session_id: str) -> Path:
    """
    Ensure and return the session base directory:
      data/users/<user_id>/sessions/<session_id>
    Also guarantees source/work/audio exist.
    """
    base, _ = ensure_session_tree(user_id, session_id)
    return base

def get_ext(filename: str) -> str:
    return filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

async def save_upload(file: UploadFile, dest: Path) -> int:
    """
    Stream-save the UploadFile to 'dest'. Returns number of bytes written.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    size = 0
    with dest.open("wb") as f:
        while True:
            chunk = await file.read(1024 * 1024)  # 1MB chunks
            if not chunk:
                break
            f.write(chunk)
            size += len(chunk)
    await file.close()
    return size
