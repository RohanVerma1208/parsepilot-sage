# website/backend/utils/jsonl_store.py
import json
import os
from pathlib import Path
from datetime import datetime
from uuid import uuid4
from filelock import FileLock

# Adjust REPO_ROOT detection if your structure differs
BASE_DIR = Path(__file__).resolve().parent             # website/backend/utils
REPO_ROOT = BASE_DIR.parent.parent.parent.resolve()    # repo root: Parsepilot1
DATA_ROOT = (REPO_ROOT / "data").resolve()

def session_folder(user_id: str, session_id: str) -> Path:
    p = DATA_ROOT / "users" / user_id / "sessions" / session_id
    p.mkdir(parents=True, exist_ok=True)
    return p

def chat_path(user_id: str, session_id: str) -> Path:
    return session_folder(user_id, session_id) / "chat.jsonl"

def archive_path(user_id: str, session_id: str) -> Path:
    return session_folder(user_id, session_id) / "archive.jsonl"

def meta_path(user_id: str, session_id: str) -> Path:
    return session_folder(user_id, session_id) / "meta.json"

def lock_path(user_id: str, session_id: str) -> str:
    return str(session_folder(user_id, session_id) / ".chat.lock")

def _now_iso():
    return datetime.utcnow().isoformat() + "Z"

def _rotate_oldest(chat_file: Path, archive_file: Path, n: int):
    """
    Move first n lines from chat_file to archive_file.
    (Safe for small chat.jsonl; chat.jsonl intended to be small (e.g. 20 lines))
    """
    if not chat_file.exists():
        return
    with open(chat_file, "r", encoding="utf-8") as f:
        lines = f.readlines()
    if n <= 0 or n >= len(lines):
        return
    oldest = lines[:n]
    remaining = lines[n:]
    with open(archive_file, "a", encoding="utf-8") as af:
        af.writelines(oldest)
    with open(chat_file, "w", encoding="utf-8") as f:
        f.writelines(remaining)

def append_message(user_id: str, session_id: str, msg_obj: dict,
                   enforce_max: int = 20, rotate: bool = True) -> dict:
    """
    Append a JSON-serializable message object to chat.jsonl.
    Returns the saved message (with id, created_at).
    If rotate is True and count > enforce_max, moves oldest messages to archive.jsonl.
    """
    chat_file = chat_path(user_id, session_id)
    archive_file = archive_path(user_id, session_id)
    lpath = lock_path(user_id, session_id)
    lock = FileLock(lpath)

    # ensure id & created_at
    if "id" not in msg_obj:
        msg_obj["id"] = str(uuid4())
    if "created_at" not in msg_obj:
        msg_obj["created_at"] = _now_iso()

    with lock:
        # append line
        with open(chat_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(msg_obj, ensure_ascii=False) + "\n")

        # update meta.json
        mp = meta_path(user_id, session_id)
        try:
            meta = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
        except Exception:
            meta = {}
        meta["last_updated"] = _now_iso()
        meta["count"] = meta.get("count", 0) + 1
        mp.write_text(json.dumps(meta), encoding="utf-8")

        # rotate if needed
        if rotate and meta["count"] > enforce_max:
            to_move = meta["count"] - enforce_max
            _rotate_oldest(chat_file, archive_file, to_move)
            meta["count"] = enforce_max
            mp.write_text(json.dumps(meta), encoding="utf-8")

    return msg_obj

def tail_jsonl(file_path: Path, n: int = 20):
    """
    Return last n JSON objects from JSONL file as list (oldest -> newest).
    """
    if not file_path.exists():
        return []
    avg_line = 2000  # approximate, adjust if your lines are much longer/shorter
    size = file_path.stat().st_size
    to_read = max(n * avg_line, 4096)
    with open(file_path, "rb") as f:
        if size > to_read:
            f.seek(-to_read, os.SEEK_END)
        data = f.read().decode("utf-8", errors="ignore")
    lines = [l for l in data.splitlines() if l.strip()]
    # keep last n lines
    if len(lines) > n:
        lines = lines[-n:]
    objs = []
    for ln in lines:
        try:
            objs.append(json.loads(ln))
        except Exception:
            # skip malformed
            continue
    # sort ascending by created_at to display in natural order
    objs.sort(key=lambda m: m.get("created_at", ""))
    return objs
