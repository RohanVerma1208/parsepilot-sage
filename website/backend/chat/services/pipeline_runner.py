# website/backend/chat/services/pipeline_runner.py
from __future__ import annotations
import os
import subprocess
from pathlib import Path
from typing import Iterable
import json
from bson import ObjectId

from chat.models import update_session
from .register import register_chat_session
from db import db

#  hardcode or auto-detect your ParsePilot environment’s Python path
# ------------------------------------------------------------------
DEFAULT_PIPELINE_PYTHON = r"C:\Users\vroha\OneDrive\Desktop\Parsepilot1\parsepilot\venv312\Scripts\python.exe"

# force-set the env var so other imports use it too
os.environ["PIPELINE_PYTHON"] = DEFAULT_PIPELINE_PYTHON


def _repo_root() -> Path:
    """Return repo root: /website/backend/... → go up 4 levels."""
    return Path(__file__).resolve().parents[4]


def _run_step(python_bin: str, script_rel_path: str, args: Iterable[str],
              cwd: Path, log_file: Path):
    """Run a single pipeline step via subprocess + log output."""
    script_path = _repo_root() / script_rel_path
    log_file.parent.mkdir(parents=True, exist_ok=True)

    with log_file.open("a", encoding="utf-8") as lf:
        lf.write(f"\n\n=== RUN {script_rel_path} {' '.join(args)} ===\n")
        lf.flush()

        result = subprocess.run(
            [python_bin, str(script_path), *args],
            cwd=str(cwd),
            stdout=lf,
            stderr=lf,
            check=True,
        )

        lf.write(f"\n--- EXIT CODE: {result.returncode} ---\n")
        lf.flush()


# ==================================================================
#                            MAIN PIPELINE
# ==================================================================

async def run_pipeline(user_id: str, session_id: str,
                       source_path: str, work_dir: str):
    """
    Full pipeline:
       - extractor.py
       - chunking.py
       - embedding.py
       - overview.py
    After generating overview.json → also write overview into chat.jsonl.
    """
    try:
        # Start pipeline
        await update_session(session_id, user_id,
                             status="processing", progress=5)

        python_bin = os.getenv("PIPELINE_PYTHON") or DEFAULT_PIPELINE_PYTHON
        if not Path(python_bin).exists():
            raise RuntimeError(f"Pipeline Python not found: {python_bin}")

        work = Path(work_dir)
        logs = work / "log.txt"

        # ------------------------------------------------------------
        # 1) Extract
        # ------------------------------------------------------------
        await update_session(session_id, user_id, progress=25)
        _run_step(
            python_bin,
            "parsepilot/extractor.py",
            ["--user_id", user_id, "--session_id", session_id],
            cwd=_repo_root(),
            log_file=logs,
        )

        # ------------------------------------------------------------
        # 2) Chunk
        # ------------------------------------------------------------
        await update_session(session_id, user_id, progress=50)
        _run_step(
            python_bin,
            "parsepilot/chunking.py",
            ["--user_id", user_id, "--session_id", session_id],
            cwd=_repo_root(),
            log_file=logs,
        )

        # ------------------------------------------------------------
        # 3) Embedding
        # ------------------------------------------------------------
        await update_session(session_id, user_id, progress=75)
        _run_step(
            python_bin,
            "parsepilot/embedding.py",
            ["--user_id", user_id, "--session_id", session_id],
            cwd=_repo_root(),
            log_file=logs,
        )

        # ------------------------------------------------------------
        # 4) Overview
        # ------------------------------------------------------------
        await update_session(session_id, user_id, progress=90)
        _run_step(
            python_bin,
            "parsepilot/overview.py",
            ["--user_id", user_id, "--session_id", session_id],
            cwd=_repo_root(),
            log_file=logs,
        )

        # ------------------------------------------------------------
        # Read overview.json
        # ------------------------------------------------------------
        overview_path = str((Path(work_dir) / "overview.json").resolve())
        if not Path(overview_path).exists():
            # fallback for pipelines writing /overview/overview.json
            alt = Path(work_dir).parent / "overview" / "overview.json"
            if alt.exists():
                overview_path = str(alt.resolve())
            else:
                raise RuntimeError(f"overview.json not found at {overview_path}")

        # ------------------------------------------------------------
        # NEW: Write overview into chat.jsonl (persistent chat)
        # ------------------------------------------------------------
        try:
            from utils.jsonl_store import append_message

            overview_raw = json.loads(
                Path(overview_path).read_text(encoding="utf-8")
            )

            append_message(
                user_id,
                session_id,
                {
                    "role": "system",
                    "type": "overview",
                    "content": overview_raw,
                    "meta": {"source": "pipeline"},
                },
                enforce_max=20,
                rotate=True,
            )
            print(f"[pipeline] overview persisted into chat.jsonl")
        except Exception as e:
            print(f"[pipeline] WARNING: failed to persist overview: {e}")

        # ------------------------------------------------------------
        # Update DB: final "done"
        # ------------------------------------------------------------
        await update_session(
            session_id,
            user_id,
            status="done",
            progress=100,
            overview_path=overview_path,
        )

        # ------------------------------------------------------------
        # Register for sidebar chat_sessions (max 10)
        # ------------------------------------------------------------
        from chat.models import get_session
        sess_doc = await get_session(session_id, user_id)
        title = (sess_doc or {}).get("title") or "Untitled"

        await register_chat_session(
            user_id=user_id,
            session_id=session_id,
            title=title,
            overview_path=overview_path,
        )
        print(f"[register] chat_sessions upserted for session={session_id}")

    except subprocess.CalledProcessError as e:
        await update_session(
            session_id, user_id,
            status="error",
            error_msg=f"Pipeline failed: {e}"
        )
        print("[pipeline] CalledProcessError:", repr(e))

    except Exception as e:
        await update_session(
            session_id, user_id,
            status="error",
            error_msg=str(e)
        )
        print("[pipeline] Exception:", repr(e))


# ==================================================================
#                    OPTIONAL: Finalization Helper
# ==================================================================

async def finalize_pipeline(session_doc: dict):
    """Ensures session is marked ready + registered in chat_sessions."""
    if not session_doc.get("overview_path"):
        return

    await db.sessions.update_one(
        {"_id": ObjectId(session_doc["_id"])},
        {"$set": {"status": "done", "progress": 100}},
    )

    try:
        await register_chat_session(
            user_id=str(session_doc["user_id"]),
            session_id=str(session_doc["_id"]),
            title=session_doc.get("title") or "Untitled",
            overview_path=session_doc["overview_path"],
        )
    except Exception as e:
        print(f"[register_chat_session] skipped: {e}")
