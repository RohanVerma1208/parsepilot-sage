# website/backend/chat/services/qa_runner.py
from __future__ import annotations
import os
import json
import subprocess
from pathlib import Path
from typing import Optional

# Reuse the same PIPELINE_PYTHON you already set for the main pipeline
DEFAULT_PIPELINE_PYTHON = os.getenv("PIPELINE_PYTHON") or r"C:\Users\vroha\OneDrive\Desktop\Parsepilot1\parsepilot\venv312\Scripts\python.exe"

def _repo_root() -> Path:
    return Path(__file__).resolve().parents[4]

def _parsepilot_script(rel: str) -> Path:
    return _repo_root() / rel

def _run_qa_subprocess(
    python_bin: str,
    user_id: str,
    session_id: str,
    work_dir: str,
    question: str,
    model: str,
    log_file: Path
):
    script_path = _parsepilot_script("parsepilot/qa.py")

    # IMPORTANT: qa.py wants --qa and --query (not --question / not --out)
    args = [
        python_bin, str(script_path),
        "--user_id", user_id,
        "--session_id", session_id,
        "--qa",
        "--query", question,
        "--model", model,
        "--work_dir", work_dir,   # let qa.py use the same work dir
    ]

    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("a", encoding="utf-8", errors="ignore") as lf:
        lf.write(
            f"\n\n=== RUN parsepilot/qa.py "
            f"--user_id {user_id} --session_id {session_id} "
            f"--query {question} --model {model} "
            f"--work_dir {work_dir} ===\n"
        )
        lf.flush()
        res = subprocess.run(
            args,
            cwd=str(_repo_root()),
            stdout=lf,
            stderr=lf,
            check=False,   # capture non-zero and throw a controlled error
        )
        lf.write(f"\n--- EXIT CODE: {res.returncode} ---\n")
        if res.returncode != 0:
            raise RuntimeError(f"QA subprocess failed with code {res.returncode}")

def run_qa_and_read_output(
    user_id: str,
    session_id: str,
    work_dir: str,
    question: str,
    model: str = "gemini-2.5-flash",
) -> dict:
    """
    Runs parsepilot/qa.py and returns the parsed QA result.
    Expects qa.py to write a JSON to {work_dir}/qa.json (your qa.py behavior).
    """
    python_bin = DEFAULT_PIPELINE_PYTHON
    if not Path(python_bin).exists():
        raise RuntimeError(f"Python not found: {python_bin}")

    work = Path(work_dir)
    logs = work / "log.txt"

    # 1) Run qa.py correctly
    _run_qa_subprocess(
        python_bin=python_bin,
        user_id=user_id,
        session_id=session_id,
        work_dir=str(work.resolve()),
        question=question,
        model=model,
        log_file=logs,
    )

    # 2) Read qa.json (primary location)
    qa_json = work / "qa.json"
    if qa_json.exists():
        try:
            return json.loads(qa_json.read_text(encoding="utf-8"))
        except Exception as e:
            raise RuntimeError(f"Failed to parse qa.json: {e}")

    # 3) Fallbacks (just in case your script writes somewhere else)
    alt = work.parent / "qa" / "qa.json"
    if alt.exists():
        try:
            return json.loads(alt.read_text(encoding="utf-8"))
        except Exception as e:
            raise RuntimeError(f"Failed to parse fallback qa.json: {e}")

    raise FileNotFoundError(f"qa.json not found in {work} (and fallback not found)")
