# website/backend/chat/routes.py
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import List
import json
from core.paths import work_dir
from bson import ObjectId
from db import db
import shutil, os
from chat.services.summarizer import run_summarizer
from fastapi import BackgroundTasks
from chat.services.qa_runner import run_qa_and_read_output
from auth.deps import get_user_id
from chat.models import create_audio_session, get_audio_session_by_session
from chat.services.tts_runner import run_audio_pipeline
import re


from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    HTTPException,
    UploadFile,
    status,
    Query,
)
from pydantic import BaseModel

from auth.deps import get_user_id
from chat.schemas import UploadResponse, StatusResponse, SessionListItem
from chat.models import create_session, update_session, get_session, list_user_sessions
from chat.services.storage import (
    ensure_dirs,
    get_ext,
    save_upload,
    ALLOWED_EXTS,
    MAX_UPLOAD_MB,
)
# (Optional) handy for one-line path sanity checks during dev:
# from core.paths import debug_paths
from utils.jsonl_store import append_message, tail_jsonl, chat_path

router = APIRouter(prefix="/api/chat", tags=["chat"])


# --- (Legacy) Chat message schemas (keep for now; you can refactor later) ---

class MessageOut(BaseModel):
    id: str
    role: str  # "user" | "assistant"
    text: str
    createdAt: datetime


class SendIn(BaseModel):
    sessionId: str
    text: str


class SendOut(BaseModel):
    message: MessageOut


class RenameIn(BaseModel):
    title: str
    

class QAIn(BaseModel):
    question: str
    model: str | None = "gemini-2.5-flash"
    

@router.post("/sessions/{session_id}/qa")
async def qa(session_id: str, payload: QAIn, user_id: str = Depends(get_user_id)):
    """
    Run QA against the session's work dir using parsepilot/qa.py.
    Returns the JSON produced by qa.py, typically:
    {
      "final_markdown": "... [1,2] ...",
      "citations_index": { "1": {"preview": "..."} ... },
      "meta": {...}
    }
    """
    try:
        wdir = str(work_dir(user_id, session_id).resolve())
        result = run_qa_and_read_output(
            user_id=user_id,
            session_id=session_id,
            work_dir=wdir,
            question=payload.question,
            model=payload.model or "gemini-2.5-flash",
        )
        print(f"[QA DEBUG] entered QA route for session={session_id}")

        # --- Persist user question + assistant answer to chat.jsonl ---
        try:
            from utils.jsonl_store import append_message, chat_path
            print(f"[QA DEBUG] about to append to chat.jsonl")

            # 1️⃣ Save the user's question
            append_message(
                user_id,
                session_id,
                {
                    "role": "user",
                    "type": "message",
                    "content": payload.question.strip(),
                },
                enforce_max=20,
                rotate=True,
            )

            # 2️⃣ Save the assistant's answer
            append_message(
                user_id,
                session_id,
                {
                    "role": "assistant",
                    "type": "qa",
                    "content": result,  # ✅ use 'result' (not 'data')
                },
                enforce_max=20,
                rotate=True,
            )
            print(f"[QA DEBUG] successfully wrote messages for {session_id}")
        except Exception as e:
            print(f"[qa persistence] warning: failed to append QA: {e}")
        # --- End persistence ---

        return {"ok": True, "qa": result}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"QA failed: {e}")
    
    
@router.get("/sessions/{session_id}/qa")
async def get_qa(session_id: str, user_id: str = Depends(get_user_id)):
    """
    Return qa.json (same as before) and also append the full QA object into chat.jsonl
    (idempotently) so the chat persists and the frontend can later read it.
    """
    w = work_dir(user_id, session_id)
    p = (w / "qa.json").resolve()

    if not p.exists():
        raise HTTPException(status_code=404, detail="qa.json not found")

    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
        qa_obj = obj.get("qa") if isinstance(obj, dict) and "qa" in obj else obj

        # --- NEW: Persist QA into chat.jsonl (best effort, idempotent) ---
        try:
            from utils.jsonl_store import append_message, tail_jsonl, chat_path  # adjust path if needed

            # Ensure qa_obj is a dict
            if not isinstance(qa_obj, dict):
                qa_obj = {"final_markdown": str(qa_obj)}

            # Extract answer text to detect duplicates
            candidate_text = (qa_obj.get("final_markdown") or qa_obj.get("answer") or "").strip()
            if candidate_text:
                fp = chat_path(user_id, session_id)
                last = tail_jsonl(fp, n=6)

                dup = False
                for m in reversed(last):
                    if m.get("role") != "assistant":
                        continue
                    m_type = m.get("type") or ""
                    m_content = m.get("content") or m.get("text") or ""
                    if isinstance(m_content, dict):
                        m_text = (m_content.get("final_markdown") or m_content.get("answer") or "").strip()
                    else:
                        m_text = str(m_content or "").strip()

                    if m_type == "qa" and m_text == candidate_text:
                        dup = True
                        break

                if not dup:
                    append_message(
                        user_id,
                        session_id,
                        {
                            "role": "assistant",
                            "type": "qa",
                            "content": qa_obj,  # full object (includes final_markdown + citations_index)
                            "meta": {"source": "qa"},
                        },
                        enforce_max=20,
                        rotate=True,
                    )
        except Exception as e:
            print(f"[qa persistence] warning: {e}")
        # --- END NEW CODE ---

        return {"ok": True, "qa": qa_obj}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read qa.json: {e}")


# --------------------------
# Sessions: list / status / upload
# --------------------------

@router.get("/sessions/{session_id}/overview")
async def get_overview(session_id: str, user_id: str = Depends(get_user_id)):
    w = work_dir(user_id, session_id)
    p = (w / "overview.json").resolve()
    if not p.exists():
        raise HTTPException(status_code=404, detail="overview.json not found")
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read overview.json: {e}")
  
def _to_naive(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    return dt.replace(tzinfo=None) if dt.tzinfo else dt

@router.get("/sessions", response_model=List[SessionListItem])
async def list_sessions(user_id: str = Depends(get_user_id)):
    """
    Sidebar source: finalized sessions from chat_sessions (max 10), newest first.
    """
    user_oid = ObjectId(user_id)
    cursor = db.chat_sessions.find({"userId": user_oid}).sort("updatedAt", -1)
    docs = await cursor.to_list(length=10)

    out: list[SessionListItem] = []
    for d in docs:
        out.append(SessionListItem(
            id=str(d.get("_id")),                         # alias -> _id
            session_id=str(d.get("sessionId")),           # alias -> sessionId
            title=d.get("title") or "Untitled",
            status="done",                                 # finalized entries
            progress=100,                                  # finalized = 100
            created_at=_to_naive(d.get("createdAt")),
            updated_at=_to_naive(d.get("updatedAt")),
        ))
    return out


@router.get("/sessions/{session_id}/status", response_model=StatusResponse)
async def session_status(session_id: str, user_id: str = Depends(get_user_id)):
    """Lightweight polling endpoint for progress/status."""
    doc = await get_session(session_id, user_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Session not found")
    return StatusResponse(
        session_id=session_id,
        status=doc.get("status", "uploaded"),
        progress=doc.get("progress", 0),
        error_msg=doc.get("error_msg"),
    )


@router.post("/docs/upload", response_model=UploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_document(
    background: BackgroundTasks,
    file: UploadFile = File(...),
    user_id: str = Depends(get_user_id),
):
    """
    Create a session, save file, and kick off background pipeline.

    File is saved to:
      data/users/<user_id>/sessions/<session_id>/source/original.<ext>
    """
    if not file or not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")

    ext = get_ext(file.filename)
    if ext not in ALLOWED_EXTS:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}")

    # 1) Create session (status=processing)
    session_id = await create_session(user_id, title=file.filename)

    # 2) Ensure directories and save upload
    base = ensure_dirs(user_id, session_id)  # .../users/<uid>/sessions/<sid>
    source_path = (base / "source" / f"original.{ext}")
    bytes_written = await save_upload(file, source_path)

    # 3) Size limit check (after write because UploadFile streams)
    if bytes_written > MAX_UPLOAD_MB * 1024 * 1024:
        try:
            source_path.unlink(missing_ok=True)
        finally:
            pass
        raise HTTPException(status_code=400, detail="File too large")

    # Debug: print exactly where we wrote the file (helps verify DATA_DIR wiring)
    print(f"[upload] saved -> {source_path.resolve()}  ({bytes_written} bytes)")

    # (Optional) one-liner path snapshot while debugging
    # print("[paths]", debug_paths(user_id, session_id))

    # 4) Update DB with paths/meta
    await update_session(
        session_id,
        user_id,
        source_path=str(source_path.resolve()),
        work_dir=str((base / "work").resolve()),
        meta={"filesize": bytes_written, "ext": ext, "original_name": file.filename},
    )

    # 5) Kick off pipeline in the background
    from chat.services.pipeline_runner import run_pipeline  # local import avoids circulars at import time
    background.add_task(
        run_pipeline,
        user_id,
        session_id,
        str(source_path.resolve()),
        str((base / "work").resolve()),
    )

    return UploadResponse(
        session_id=session_id,
        title=file.filename,
        status="processing",
        created_at=datetime.now(timezone.utc),
    )


# --------------------------
# Legacy chat/message stubs (safe to keep; no route conflicts)
# --------------------------

@router.get("/{session_id}/messages", response_model=List[MessageOut])
async def get_messages(session_id: str, user_id: str = Depends(get_user_id)):
    # TODO: fetch from Mongo
    return []


@router.post("/send", response_model=SendOut)
async def send(payload: SendIn, user_id: str = Depends(get_user_id)):
    # TODO: save user msg, call LLM, save assistant msg
    now = datetime.now(timezone.utc)
    assistant = {
        "id": str(int(now.timestamp() * 1000)),
        "role": "assistant",
        "text": "Hello from ParsePilot!",
        "createdAt": now,
    }
    return {"message": assistant}

@router.patch("/{session_id}/rename")
async def rename(session_id: str, body: RenameIn, user_id: str = Depends(get_user_id)):
    """
    Rename a finalized chat session.
      - Updates title in chat_sessions (sidebar source)
      - Updates title in sessions (pipeline record)
    """
    # 1) Validate title
    title = (body.title or "").strip()
    if not title:
        raise HTTPException(status_code=400, detail="Title required")
    if len(title) > 200:
        title = title[:200]

    # 2) Validate IDs
    try:
        user_oid = ObjectId(user_id)
        sess_oid = ObjectId(session_id)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid id(s)")

    # 3) Ensure it exists in chat_sessions (auth + existence)
    chat_doc = await db.chat_sessions.find_one({"userId": user_oid, "sessionId": sess_oid})
    if not chat_doc:
        raise HTTPException(status_code=404, detail="Session not found")

    # 4) Update both collections
    now = datetime.now(timezone.utc)
    await db.chat_sessions.update_one(
        {"userId": user_oid, "sessionId": sess_oid},
        {"$set": {"title": title, "updatedAt": now}},
    )
    await db.sessions.update_one(
        {"_id": sess_oid, "user_id": user_oid},
        {"$set": {"title": title, "updated_at": now}},
    )

    return {"ok": True, "title": title}


@router.delete("/{session_id}/delete")
async def delete(session_id: str, user_id: str = Depends(get_user_id)):
    """
    Delete a finalized session:
      - messages (by sessionId + userId)
      - chat_sessions entry (sidebar)
      - sessions job record
      - filesystem directory: data/users/<uid>/sessions/<sid>/
    """
    try:
        user_oid = ObjectId(user_id)
        sess_oid = ObjectId(session_id)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid id(s)")

    # Ensure the session exists in chat_sessions (auth + existence)
    chat_doc = await db.chat_sessions.find_one({"userId": user_oid, "sessionId": sess_oid})
    if not chat_doc:
        raise HTTPException(status_code=404, detail="Session not found")

    # 1) delete messages
    await db.messages.delete_many({"userId": user_oid, "sessionId": sess_oid})

    # 2) delete chat_sessions entry
    await db.chat_sessions.delete_one({"userId": user_oid, "sessionId": sess_oid})

    # 3) delete sessions (noisy pipeline doc)
    await db.sessions.delete_one({"_id": sess_oid, "user_id": user_oid})

    # 4) delete filesystem
    # Derive the session root from your canonical work_dir:
    # work_dir(user_id, session_id) -> .../users/<uid>/sessions/<sid>/work
    try:
        wdir = work_dir(user_id, session_id)       # Path
        session_root = wdir.parent                 # .../sessions/<sid>
        if session_root.exists():
            shutil.rmtree(session_root, ignore_errors=True)
    except Exception as e:
        # non-fatal; we still consider delete successful
        print(f"[delete] filesystem cleanup warn: {e}")

    return {"ok": True}


import json
from pathlib import Path
from datetime import datetime, timezone
from bson import ObjectId
from fastapi import BackgroundTasks, Depends, HTTPException

# assume router is defined elsewhere in this module
# from fastapi import APIRouter
# router = APIRouter()

# helpers you already have in your project:
# work_dir(user_id, session_id)
# run_summarizer (background task)
# db (motor client)
# get_user_id dependency

@router.post("/sessions/{session_id}/summarize")
async def start_summarize(
    session_id: str,
    background: BackgroundTasks,
    user_id: str = Depends(get_user_id),
):
    """
    Trigger summarizer for a finalized session.

    Behavior:
    - If summary.json already exists: mark session ready (idempotent) and return ready.
      (Final append is performed by run_summarizer, so POST does not append the final summary.)
    - If not: mark processing, append a "Summarization started" system message, and schedule run_summarizer.
    """
    try:
        user_oid = ObjectId(user_id)
        sess_oid = ObjectId(session_id)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid id(s)")

    # try to find the session in expected collections (tolerant)
    chat_doc = await db.sessions.find_one({"_id": sess_oid, "userId": user_oid})
    if not chat_doc:
        # fallback to older collection naming if present
        chat_doc = await db.chat_sessions.find_one({"userId": user_oid, "sessionId": sess_oid})
    if not chat_doc:
        # final fallback: try matching sessionId as string fields
        chat_doc = await db.chat_sessions.find_one({"userId": user_oid, "sessionId": session_id})

    if not chat_doc:
        raise HTTPException(status_code=404, detail="Session not found")

    # Resolve working directory
    w = work_dir(user_id, session_id)
    if not w.exists():
        raise HTTPException(status_code=500, detail="work dir missing")

    # Path to summary.json
    summary_path = w / "summary.json"

    # If summary already exists -> mark ready (idempotent) and return
    if summary_path.exists():
        try:
            # sanity-check parse (optional)
            try:
                _ = json.loads(summary_path.read_text(encoding="utf-8"))
            except Exception as e:
                print(f"[summarize] warn: summary.json exists but parse failed: {e}")

            # update session status in likely collections (defensive)
            try:
                await db.sessions.update_one(
                    {"_id": sess_oid, "userId": user_oid},
                    {
                        "$set": {
                            "status": "summary_ready",
                            "summary_path": str(summary_path.resolve()),
                            "updated_at": datetime.now(timezone.utc),
                        }
                    },
                )
            except Exception as e:
                print(f"[summarize] warn: sessions.update_one failed: {e}")

            try:
                await db.chat_sessions.update_one(
                    {"userId": user_oid, "sessionId": sess_oid},
                    {
                        "$set": {
                            "status": "summary_ready",
                            "summary_path": str(summary_path.resolve()),
                            "updated_at": datetime.now(timezone.utc),
                        }
                    },
                )
            except Exception:
                # ignore if collection doesn't exist
                pass

            return {"ok": True, "status": "ready"}
        except Exception as e:
            print(f"[summarize] error while handling existing summary.json: {e}")
            raise HTTPException(status_code=500, detail=f"Failed to read summary.json: {e}")

    # If summary does not exist: mark as processing and enqueue background task
    try:
        # mark session as processing (defensive update to likely collections)
        try:
            await db.sessions.update_one(
                {"_id": sess_oid, "userId": user_oid},
                {
                    "$set": {
                        "summary_status": "processing",
                        "summary_progress": 10,
                        "status": "summarizing",
                        "updated_at": datetime.now(timezone.utc),
                    }
                },
            )
        except Exception as e:
            print(f"[summarize] warn: sessions.update_one failed when marking processing: {e}")

        try:
            await db.chat_sessions.update_one(
                {"userId": user_oid, "sessionId": sess_oid},
                {
                    "$set": {
                        "summary_status": "processing",
                        "summary_progress": 10,
                        "status": "summarizing",
                        "updated_at": datetime.now(timezone.utc),
                    }
                },
                upsert=False,
            )
        except Exception:
            # ignore if collection doesn't exist
            pass
    except Exception as e:
        print(f"[summarize] warning: failed to mark processing: {e}")

    # Append "Summarization started" message to chat.jsonl (best-effort)
    try:
        from utils.jsonl_store import append_message  # local import to avoid top-level dependency

        append_message(
            str(user_id),
            str(session_id),
            {
                "role": "user",
                "type": "message",
                "content": "Summary of the document",
            },
            enforce_max=20,
            rotate=True,
        )
    except Exception as e:
        print(f"[summary start] warning: failed to append start message: {e}")

    # Launch background summarizer task (it will append final summary and update DB)
    try:
        background.add_task(run_summarizer, user_id, session_id, str(w.resolve()))
    except Exception as e:
        print(f"[summarize] warning: failed to schedule run_summarizer: {e}")
        # still return processing, but you may want to surface error to client

    return {"ok": True, "status": "processing"}


@router.get("/sessions/{session_id}/summary")
async def get_summary(session_id: str, user_id: str = Depends(get_user_id)):
    """
    Return the generated summary.json content when available.
    404 until the file exists.
    """
    w = work_dir(user_id, session_id)
    p = (w / "summary.json").resolve()
    if not p.exists():
        raise HTTPException(status_code=404, detail="summary.json not found")
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read summary.json: {e}")



# @router.post("/sessions/{session_id}/qa")
# async def qa(session_id: str, payload: QAIn, user_id: str = Depends(get_user_id)):
#     """
#     Synchronously runs the QA script and returns JSON:
#       { final_markdown, citations_index, meta... }
#     """
#     if not payload.question or not payload.question.strip():
#         raise HTTPException(status_code=400, detail="Question is required")

#     try:
#         from chat.services.qa_runner import run_qa
#         data = run_qa(user_id, session_id, payload.question.strip())
#         # Optional: shape-normalize a bit for the UI
#         return {"ok": True, "qa": data}
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"QA failed: {e}")
    



@router.post("/sessions/{session_id}/audio/start")
async def start_audio(
    session_id: str,
    background: BackgroundTasks,
    payload: dict | None = None,
    user_id: str = Depends(get_user_id),
):
    """
    Start audio generation, same validation style as rename/summarize:
    - validate ObjectIds
    - ensure session exists in chat_sessions for this user
    """
    # Validate ids like other endpoints
    try:
        user_oid = ObjectId(user_id)
        sess_oid = ObjectId(session_id)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid id(s)")

    # Ensure user owns this session (mirrors summarize/rename)
    chat_doc = await db.chat_sessions.find_one({"userId": user_oid, "sessionId": sess_oid})
    if not chat_doc:
        raise HTTPException(status_code=404, detail="Session not found")

    # Params (optional)
    payload = payload or {}
    temperature = float(payload.get("temperature", 0.6))
    speed = float(payload.get("speed", 1.12))
    voice_profile = payload.get("voice_profile", "dual")

    # Create audio job record
    audio_id = await create_audio_session(
        user_id=user_id,
        session_id=session_id,
        meta={"temperature": temperature, "speed": speed, "voice_profile": voice_profile},
    )

    # Kick background pipeline (ParsePilot summarizer -> Coqui TTS)
    background.add_task(
        run_audio_pipeline,
        user_id,
        session_id,
        audio_id,
        voice_profile=voice_profile,
        temperature=temperature,
        speed=speed,
    )

    return {"started": True, "audio_id": audio_id}


@router.get("/sessions/{session_id}/audio/status")
async def audio_status(
    session_id: str,
    user_id: str = Depends(get_user_id),
):
    """
    Return current audio job status for this session.
    Same id validation style as other endpoints.
    """
    try:
        _ = ObjectId(session_id)  # just to validate format
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid id(s)")

    rec = await get_audio_session_by_session(session_id, user_id)
    if not rec:
        raise HTTPException(status_code=404, detail="No audio job found")
    return rec


# --------------------------
# Chat persistence (JSONL)
# --------------------------

class MessagePayload(BaseModel):
    role: str
    content: str
    type: str = "message"
    meta: dict = {}

@router.get("/sessions/{session_id}/messages")
async def get_messages(
    session_id: str,
    user_id: str = Depends(get_user_id),
):
    """
    Return the full chat.jsonl for this session (ascending order).
    WARNING: returns entire file — can be large. Use only if acceptable.
    """
    try:
        fp = chat_path(user_id, session_id)

        # read full file (safe for small-medium files)
        msgs = []
        with open(fp, "r", encoding="utf-8") as fh:
            for line in fh:
                try:
                    obj = json.loads(line)
                    msgs.append(obj)
                except Exception:
                    # skip malformed lines but don't fail the whole request
                    continue

        return {"messages": msgs}
    except FileNotFoundError:
        # no file yet => empty list
        return {"messages": []}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read messages: {e}")

@router.post("/sessions/{session_id}/message")
async def post_message(
    session_id: str,
    payload: MessagePayload,
    user_id: str = Depends(get_user_id)
):
    """Persist a final message into chat.jsonl and return it."""
    if payload.role not in ("assistant", "user", "system", "summary", "qa"):
        raise HTTPException(status_code=400, detail="Invalid role")

    try:
        saved = append_message(
            user_id,
            session_id,
            {
                "role": payload.role,
                "type": payload.type,
                "content": payload.content,
                "meta": payload.meta or {},
            },
            enforce_max=20,
            rotate=True,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to append message: {e}")

    try:
        await db.sessions.update_one(
            {"_id": session_id},
            {"$set": {"user_id": user_id, "last_updated": saved["created_at"]}},
            upsert=True,
        )
    except Exception as e:
        print(f"[warn] failed to update sessions: {e}")

    return {"message": saved}