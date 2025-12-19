# website/backend/chat/services/register.py
from datetime import datetime, timezone
from bson import ObjectId
from fastapi import HTTPException
from db import db

MAX_CHAT_SESSIONS = 10

def _oid(val: str) -> ObjectId:
    try:
        return ObjectId(val)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid ObjectId")

async def register_chat_session(user_id: str, session_id: str, title: str, overview_path: str):
    """
    Upsert a finalized session into chat_sessions (sidebar source).
    - Enforces a hard cap of 10 per user.
    - Stores userId/sessionId as ObjectId (consistent with queries).
    - Uses timezone-aware UTC timestamps.
    """
    user_oid = _oid(user_id)
    sess_oid = _oid(session_id)

    # Enforce cap
    count = await db.chat_sessions.count_documents({"userId": user_oid})
    if count >= MAX_CHAT_SESSIONS:
        # Don’t auto-delete; let UI prompt the user
        raise HTTPException(status_code=409, detail="SESSION_LIMIT")

    now = datetime.now(timezone.utc)  # ✅ timezone-aware UTC

    # Upsert the chat_sessions doc
    await db.chat_sessions.update_one(
        {"userId": user_oid, "sessionId": sess_oid},
        {
            "$set": {
                "title": title or "Untitled",
                "overview_path": overview_path,
                "updatedAt": now,
            },
            "$setOnInsert": {"createdAt": now},
        },
        upsert=True,
    )

    # Optional: mark the noisy sessions doc for debugging/visibility
    await db.sessions.update_one(
        {"_id": sess_oid, "user_id": user_oid},
        {"$set": {"registered": True, "updated_at": now}},
    )
