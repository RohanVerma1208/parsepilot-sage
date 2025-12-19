# website/backend/chat/models.py
from datetime import datetime ,timezone
from bson import ObjectId
from db import db

sessions = db["sessions"]

def oid(id_str: str) -> ObjectId:
    return ObjectId(id_str)

async def create_session(user_id: str, title: str):
    now = datetime.now(timezone.utc)
    doc = {
        "user_id": user_id,
        "title": title,
        "status": "processing",         # we auto-start pipeline
        "progress": 5,
        "source_path": None,
        "overview_path": None,
        "work_dir": None,
        "error_msg": None,
        "meta": {},
        "created_at": now,
        "updated_at": now,
    }
    res = await sessions.insert_one(doc)
    return str(res.inserted_id)

async def update_session(session_id: str, user_id: str, **fields):
    fields["updated_at"] = datetime.now(timezone.utc)
    await sessions.update_one(
        {"_id": oid(session_id), "user_id": user_id},
        {"$set": fields}
    )

async def get_session(session_id: str, user_id: str):
    return await sessions.find_one({"_id": oid(session_id), "user_id": user_id})

async def list_user_sessions(user_id: str, limit: int = 20):
    cur = sessions.find({"user_id": user_id}).sort("created_at", -1).limit(limit)
    return [ {**d, "_id": str(d["_id"])} async for d in cur ]


session_audio = db["session_audio"]

async def create_audio_session(user_id: str, session_id: str, meta=None):
    now = datetime.now(timezone.utc)
    doc = {
        "user_id": user_id,
        "session_id": session_id,
        "status": "pending",   # pending -> running -> done/error
        "progress": 0,
        "script_path": None,
        "audio_path": None,
        "audio_url": None,
        "error_msg": None,
        "meta": meta or {},
        "created_at": now,
        "updated_at": now,
    }
    res = await session_audio.insert_one(doc)
    return str(res.inserted_id)

async def update_audio_session(audio_id: str, user_id: str, **fields):
    fields["updated_at"] = datetime.now(timezone.utc)
    await session_audio.update_one(
        {"_id": oid(audio_id), "user_id": user_id},
        {"$set": fields}
    )

async def get_audio_session_by_session(session_id: str, user_id: str):
    doc = await session_audio.find_one({"session_id": session_id, "user_id": user_id})
    if not doc:
        return None
    doc["_id"] = str(doc["_id"])
    return doc