# website/backend/main.py
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager
from pathlib import Path
import os

from auth.routes import router as auth_router
from chat.routes import router as chat_router
from tts.routes import router as tts_router
from db import db  # ✅ IMPORTANT: Motor DB handle

FRONTEND_ORIGINS = [
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "http://127.0.0.1:3000",
    "http://localhost:3000",
]

@asynccontextmanager
async def lifespan(app: FastAPI):
    # ---- STARTUP ----
    # Idempotent index creation (safe on reloads)
    await db.chat_sessions.create_index([("userId", 1), ("sessionId", 1)], unique=True)
    await db.chat_sessions.create_index([("userId", 1), ("updatedAt", -1)])
    print("✅ chat_sessions indexes ensured")
    yield
    # ---- SHUTDOWN ----
    # nothing to tear down (Motor client is process-wide)

app = FastAPI(title="ParsePilot Backend", lifespan=lifespan)

# --- CORS ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=FRONTEND_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

# --- Static dirs ---
BASE_DIR = Path(__file__).resolve().parent                # website/backend
REPO_ROOT = BASE_DIR.parent.parent.resolve()              # repo root (Parsepilot1)
STATIC_DIR = BASE_DIR / "static"
AUDIO_DIR = STATIC_DIR / "audio"
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

# Use repo-level data folder (where your worker writes files)
DATA_DIR = (REPO_ROOT / "data").resolve()
DATA_DIR.mkdir(parents=True, exist_ok=True)

# helpful debug output on startup
print(f"[INFO] BASE_DIR: {BASE_DIR}")
print(f"[INFO] REPO_ROOT: {REPO_ROOT}")
print(f"[INFO] DATA_DIR: {DATA_DIR}")

# Mounts
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/media", StaticFiles(directory=str(DATA_DIR)), name="media")

# --- Routers ---
app.include_router(auth_router)
app.include_router(chat_router)
app.include_router(tts_router)

@app.get("/health")
def health():
    return {"ok": True}
