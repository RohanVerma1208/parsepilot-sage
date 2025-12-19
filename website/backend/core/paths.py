# website/backend/core/paths.py
from __future__ import annotations
from pathlib import Path
import os
import subprocess

"""
Centralized, OS-safe path resolver for ParsePilot.

Outcome:
  DATA_ROOT/
    users/<user_id>/
      sessions/<session_id>/
        source/
        work/
        audio/

Behavior:
- Uses DATA_DIR from .env if set (prefer forward slashes on Windows).
- Otherwise anchors to <repo_root>/data, where repo_root is auto-detected.
- Exposes helpers to build and ensure the session directory tree.
"""

PARSEPILOT_PYTHON = os.getenv("PARSEPILOT_PYTHON")  # fallback to PIPELINE_PYTHON if None
COQUI_PYTHON = os.getenv("COQUI_PYTHON")  
# ---------------------------
# Repo root detection
# ---------------------------

def _git_root() -> Path | None:
    """Return repo root via git if available, else None."""
    try:
        out = subprocess.check_output(["git", "rev-parse", "--show-toplevel"])
        return Path(out.decode().strip())
    except Exception:
        return None


def _detect_repo_root(start: Path) -> Path:
    """
    Walk upwards until it looks like the ParsePilot repo.
    Heuristics: has 'website' and ('coqui_tts' or 'scripts') OR a .git folder.
    """
    for parent in [start, *start.parents]:
        if (parent / "website").exists() and (
            (parent / "coqui_tts").exists() or (parent / "scripts").exists()
        ):
            return parent
        if (parent / ".git").exists():
            return parent
    return start


_here = Path(__file__).resolve()
REPO_ROOT = _git_root() or _detect_repo_root(_here)

# ---------------------------
# DATA_ROOT selection
# ---------------------------

# Single env var override. Example in .env:
#   DATA_DIR=C:/Users/you/ParsePilot/data
_data_override = os.getenv("DATA_DIR")

# Normalize accidental quotes in .env values: "C:/path" or 'C:/path'
if _data_override and (
    (_data_override.startswith('"') and _data_override.endswith('"')) or
    (_data_override.startswith("'") and _data_override.endswith("'"))
):
    _data_override = _data_override[1:-1]

DATA_ROOT = (
    Path(_data_override).expanduser().resolve()
    if _data_override else
    (REPO_ROOT / "data").resolve()
)

# ---------------------------
# Authoritative builders
# ---------------------------

def user_dir(user_id: str) -> Path:
    """.../data/users/<user_id>"""
    assert user_id and str(user_id).strip(), "user_id must not be empty"
    return DATA_ROOT / "users" / str(user_id)


def session_dir(user_id: str, session_id: str) -> Path:
    """.../data/users/<user_id>/sessions/<session_id>"""
    assert session_id and str(session_id).strip(), "session_id must not be empty"
    return user_dir(user_id) / "sessions" / str(session_id)


def source_dir(user_id: str, session_id: str) -> Path:
    """.../data/users/<user_id>/sessions/<session_id>/source"""
    return session_dir(user_id, session_id) / "source"


def work_dir(user_id: str, session_id: str) -> Path:
    """.../data/users/<user_id>/sessions/<session_id>/work"""
    return session_dir(user_id, session_id) / "work"


def audio_dir(user_id: str, session_id: str) -> Path:
    """.../data/users/<user_id>/sessions/<session_id>/audio"""
    return session_dir(user_id, session_id) / "audio"


def ensure_session_tree(user_id: str, session_id: str) -> tuple[Path, Path]:
    """
    Ensure the full session tree exists and return (base, source).
      base   = .../data/users/<uid>/sessions/<sid>
      source = base / 'source'
    Also creates 'work' and 'audio'.
    """
    base = session_dir(user_id, session_id)
    src = base / "source"
    (base / "work").mkdir(parents=True, exist_ok=True)
    (base / "audio").mkdir(parents=True, exist_ok=True)
    src.mkdir(parents=True, exist_ok=True)
    return base, src

# ---------------------------
# Debug helper
# ---------------------------

def debug_paths(user_id: str, session_id: str) -> dict:
    """Return a quick snapshot of the resolved paths (useful for logging)."""
    base = session_dir(user_id, session_id)
    return {
        "REPO_ROOT": str(REPO_ROOT),
        "DATA_ROOT": str(DATA_ROOT),
        "base": str(base),
        "source": str(base / "source"),
        "work": str(base / "work"),
        "audio": str(base / "audio"),
    }
