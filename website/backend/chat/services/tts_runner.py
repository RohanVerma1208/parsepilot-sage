# website/backend/chat/services/tts_runner.py
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from datetime import datetime, timezone
from bson import ObjectId

from db import db
from core.paths import work_dir, audio_dir
# optional: if you want to touch the main sessions doc at the end
# from chat.models import update_session

# ------------ Python envs (adjust if your paths differ) ------------
# ParsePilot env (same one used in pipeline_runner.py)
DEFAULT_PIPELINE_PYTHON = r"C:\Users\vroha\OneDrive\Desktop\Parsepilot1\parsepilot\venv312\Scripts\python.exe"
# Coqui env
DEFAULT_COQUI_PYTHON    = r"C:\Users\vroha\OneDrive\Desktop\Parsepilot1\coqui_tts\.venv\Scripts\python.exe"

# Allow override via env
PIPELINE_PYTHON = os.getenv("PIPELINE_PYTHON", DEFAULT_PIPELINE_PYTHON)
COQUI_PYTHON    = os.getenv("COQUI_PYTHON", DEFAULT_COQUI_PYTHON)

# ------------ DB collection ------------
AUDIO_COL = db["session_audio"]


def _repo_root() -> Path:
    # backend/chat/services/tts_runner.py -> .../website/backend/chat/services
    # repo root is 4 levels up
    return Path(__file__).resolve().parents[4]


def _run(cmd: list[str], cwd: Path, log_file: Path):
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("a", encoding="utf-8") as lf:
        lf.write("\n\n=== RUN ==========================================\n")
        lf.write(f" CWD: {cwd}\n")
        lf.write(f" CMD: {' '.join(cmd)}\n")
        lf.flush()
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        lf.write(proc.stdout or "")
        lf.write(f"\n--- EXIT CODE: {proc.returncode} ---\n")
        lf.flush()
        if proc.returncode != 0:
            raise RuntimeError(f"Command failed with code {proc.returncode}")


async def run_audio_pipeline(
    user_id: str,
    session_id: str,
    audio_id: str,
    *,
    voice_profile: str = "dual",
    temperature: float = 0.6,
    speed: float = 1.0,
):
    """
    Stage A: Run ParsePilot script to generate a TTS-ready .txt
    Stage B: Run Coqui TTS to synthesize a single podcast.wav
    Writes progress/status to session_audio doc and logs to .../audio/log.txt
    """
    # Paths
    repo = _repo_root()
    wdir = work_dir(user_id, session_id)                # .../data/users/<uid>/sessions/<sid>/work
    adir = audio_dir(user_id, session_id)               # .../data/users/<uid>/sessions/<sid>/audio
    adir.mkdir(parents=True, exist_ok=True)
    log_file = adir / "log.txt"

    # ParsePilot scripts (prefer the ParsePilot-aligned name; fallback to original)
    pp_script_pref = repo / "parsepilot" / "script.py"
    pp_script_fallback = repo / "parsepilot" / "script.py"
    pp_script = pp_script_pref if pp_script_pref.exists() else pp_script_fallback

    # The summarizer writes into work/podcast/ by default (ParsePilot-aligned version)
    podcast_dir = wdir / "podcast"
    podcast_txt = podcast_dir / "gemini_dual_podcast_outline.txt"
    # If the classic script writes elsewhere, we’ll also check work/out/ as a fallback:
    classic_txt = wdir / "out" / "gemini_dual_podcast_outline.txt"

    # Coqui script location (the one you posted with dual voices)
    coqui_script = repo / "coqui_tts" / "script_f.py"
    out_wav = adir / "podcast.wav"

    # Media URL the frontend can fetch
    audio_url = f"/media/users/{user_id}/sessions/{session_id}/audio/podcast.wav"

    # --- DB: mark running
    await AUDIO_COL.update_one(
        {"_id": ObjectId(audio_id)},
        {
            "$set": {
                "status": "running",
                "progress": 5,
                "updated_at": datetime.now(timezone.utc),
                "script_path": None,
                "audio_path": None,
                "audio_url": None,
                "error_msg": None,
            }
        },
    )

    try:
        # -----------------------
        # Stage A: ParsePilot
        # -----------------------
        if not Path(PIPELINE_PYTHON).exists():
            raise RuntimeError(f"ParsePilot python not found: {PIPELINE_PYTHON}")
        if not pp_script.exists():
            raise RuntimeError(f"ParsePilot script not found: {pp_script}")

        await AUDIO_COL.update_one(
            {"_id": ObjectId(audio_id)},
            {"$set": {"progress": 15, "updated_at": datetime.now(timezone.utc)}},
        )

        # If we already have a podcast .txt from a previous run, reuse it (idempotent)
        script_txt_path = None
        if podcast_txt.exists():
            script_txt_path = podcast_txt
        elif classic_txt.exists():
            script_txt_path = classic_txt
        else:
            # Need to run the script to produce the .txt
            # Prefer the ParsePilot-aligned CLI: --user-id --session-id (it writes to work/podcast/*.txt)
            if pp_script.samefile(pp_script_pref):
                cmd = [
                    PIPELINE_PYTHON,
                    str(pp_script),
                    "--user_id", user_id,
                    "--session_id", session_id,
                    # You can tweak model/top-k/summary here if you like:
                    # "--max-nodes", "8", "--top-k", "4"
                ]
            else:
                # Fallback: classic script interface requires explicit paths
                chunks_json = wdir / "chunks_e5_compatible.json"
                embeddings_npy = wdir / "embeddings.npy"
                podcast_dir.mkdir(parents=True, exist_ok=True)
                out_json = podcast_dir / "gemini_dual_podcast_outline.json"
                cmd = [
                    PIPELINE_PYTHON,
                    str(pp_script),
                    "--chunks", str(chunks_json),
                    "--embeddings", str(embeddings_npy),
                    "--out", str(out_json),
                ]

            _run(cmd, cwd=repo, log_file=log_file)

            # After run, prefer the ParsePilot-aligned .txt location
            if podcast_txt.exists():
                script_txt_path = podcast_txt
            elif classic_txt.exists():
                script_txt_path = classic_txt

        if not script_txt_path or not script_txt_path.exists():
            raise RuntimeError("Podcast script .txt not found after ParsePilot run")

        await AUDIO_COL.update_one(
            {"_id": ObjectId(audio_id)},
            {
                "$set": {
                    "progress": 55,
                    "updated_at": datetime.now(timezone.utc),
                    "script_path": str(script_txt_path.resolve()),
                }
            },
        )

        # -----------------------
        # Stage B: Coqui TTS
        # -----------------------
        if not Path(COQUI_PYTHON).exists():
            raise RuntimeError(f"Coqui python not found: {COQUI_PYTHON}")
        if not coqui_script.exists():
            raise RuntimeError(f"Coqui TTS script not found: {coqui_script}")

        await AUDIO_COL.update_one(
            {"_id": ObjectId(audio_id)},
            {"$set": {"progress": 70, "updated_at": datetime.now(timezone.utc)}},
        )

        # Clean previous wav if present
        try:
            out_wav.unlink(missing_ok=True)
        except Exception:
            pass

        cmd = [
            COQUI_PYTHON,
            str(coqui_script),
            "--input", str(script_txt_path),
            "--output", str(out_wav),
        ]
        # You can pass speed/temperature via env or extend coqui script to accept them
        # For now, the coqui script pulls voice refs from coqui_tts/voices/

        _run(cmd, cwd=repo / "coqui_tts", log_file=log_file)

        if not out_wav.exists():
            raise RuntimeError("TTS output not found after Coqui run")

        await AUDIO_COL.update_one(
            {"_id": ObjectId(audio_id)},
            {
                "$set": {
                    "status": "done",
                    "progress": 100,
                    "updated_at": datetime.now(timezone.utc),
                    "audio_path": str(out_wav.resolve()),
                    "audio_url": audio_url,
                }
            },
        )

        # Optionally update the main sessions doc with audio info:
        # await update_session(session_id, user_id, audio_path=str(out_wav.resolve()))

    except Exception as e:
        await AUDIO_COL.update_one(
            {"_id": ObjectId(audio_id)},
            {
                "$set": {
                    "status": "error",
                    "error_msg": str(e),
                    "updated_at": datetime.now(timezone.utc),
                }
            },
        )
        # keep the error in log as well
        try:
            with (adir / "log.txt").open("a", encoding="utf-8") as lf:
                lf.write(f"\n[ERROR] {e}\n")
        except Exception:
            pass
