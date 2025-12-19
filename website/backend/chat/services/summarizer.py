# website/backend/chat/services/summarizer.py
from __future__ import annotations
import os
import json
from pathlib import Path
import subprocess
from datetime import datetime, timezone

from chat.models import update_session
from .pipeline_runner import _repo_root, _run_step, DEFAULT_PIPELINE_PYTHON

# add these imports (adjust path if your utils location differs)
from utils.jsonl_store import append_message, tail_jsonl, chat_path


async def run_summarizer(user_id: str, session_id: str, work_dir: str):
    """
    Launch summarizer as a background subprocess after overview is ready.
    Writes summary.json / summary.md into <work_dir>, appends to <work_dir>/log.txt,
    appends the final summary to chat.jsonl (idempotent), and updates session status fields.
    """
    try:
        # Mark as summarizing (timezone-aware time)
        await update_session(
            session_id,
            user_id,
            status="summarizing",
            progress=95,
            updated_at=datetime.now(timezone.utc),
        )

        python_bin = os.getenv("PIPELINE_PYTHON") or DEFAULT_PIPELINE_PYTHON
        if not Path(python_bin).exists():
            raise RuntimeError(f"Summarizer Python not found: {python_bin}")

        work = Path(work_dir)
        logs = work / "log.txt"

        # Execute your script exactly once, logging to the same log.txt
        _run_step(
            python_bin,
            "parsepilot/summarizer.py",
            [
                "--user_id", user_id,
                "--session_id", session_id,
                "--work_dir", work_dir,
            ],
            cwd=_repo_root(),
            log_file=logs,
        )

        summary_path = work / "summary.json"
        if not summary_path.exists():
            raise RuntimeError(f"summary.json not found in {work_dir}")

        # --- NEW: attempt to append final summary into chat.jsonl (idempotent) ---
        try:
            # read summary.json
            summary_obj = json.loads(summary_path.read_text(encoding="utf-8"))

            candidate_text = ""
            if isinstance(summary_obj, dict):
                candidate_text = (
                    summary_obj.get("final_markdown")
                    or summary_obj.get("summary")
                    or json.dumps(summary_obj, ensure_ascii=False)[:10000]
                ).strip()

            uid = str(user_id)
            sid = str(session_id)
            fp = chat_path(uid, sid)

            last = []
            try:
                last = tail_jsonl(fp, n=6) or []
            except Exception as e:
                print(f"[summarizer] warning: tail_jsonl failed for {fp}: {e}")

            dup = any(
                m.get("role") == "assistant"
                and (m.get("type") or "") == "summary"
                and (
                    (
                        (m.get("content", {}) or {}).get("final_markdown")
                        or (m.get("content", {}) or {}).get("summary")
                        or str(m.get("content"))
                    ).strip()
                    == candidate_text
                )
                for m in last
            )

            if not dup and candidate_text:
                try:
                    append_message(
                        uid,
                        sid,
                        {
                            "role": "assistant",
                            "type": "summary",
                            "content": summary_obj,
                            "meta": {"source": "summarizer"},
                        },
                        enforce_max=20,
                        rotate=True,
                    )
                    print(f"[summarizer] appended summary to chat.jsonl for session={session_id}")
                except Exception as e:
                    print(f"[summarizer] append_message failed for {session_id}: {e}")
            else:
                print(f"[summarizer] skipped append (dup={dup}, len_candidate={len(candidate_text)})")
        except Exception as e:
            print(f"[summarizer] warning: failed to append summary to chat.jsonl: {e}")

        # Success — mark ready and store absolute path
        await update_session(
            session_id,
            user_id,
            status="summary_ready",
            progress=100,
            summary_path=str(summary_path.resolve()),
            updated_at=datetime.now(timezone.utc),
        )

        print(f"[summarizer] Summary completed → {summary_path}")

    except subprocess.CalledProcessError as e:
        await update_session(
            session_id,
            user_id,
            status="error",
            error_msg=f"Summarizer failed: {e}",
            updated_at=datetime.now(timezone.utc),
        )
        print("[summarizer] CalledProcessError:", repr(e))

    except Exception as e:
        await update_session(
            session_id,
            user_id,
            status="error",
            error_msg=str(e),
            updated_at=datetime.now(timezone.utc),
        )
        print("[summarizer] Exception:", repr(e))
