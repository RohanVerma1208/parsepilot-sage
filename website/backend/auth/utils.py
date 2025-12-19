# website/backend/auth/utils.py
from passlib.context import CryptContext
from datetime import datetime, timedelta, timezone
from jose import jwt, JWTError
from dotenv import load_dotenv
from pathlib import Path
import os

# --- Load .env from backend folder explicitly ---
BACKEND_DIR = Path(__file__).resolve().parents[1]  # .../website/backend
ENV_PATH = BACKEND_DIR / ".env"
print("[AUTH] Loading .env from:", ENV_PATH, "exists:", ENV_PATH.exists())
load_dotenv(ENV_PATH)

# --- Config ---
pwd_ctx = CryptContext(schemes=["argon2"], deprecated="auto")

JWT_SECRET = os.getenv("JWT_SECRET", "")
if not JWT_SECRET:
    raise RuntimeError(f"JWT_SECRET missing. Ensure .env exists at: {ENV_PATH}")

ALGORITHM     = "HS256"
ACCESS_MIN    = int(os.getenv("ACCESS_TOKEN_EXPIRES_MIN", "60"))
REFRESH_DAYS  = int(os.getenv("REFRESH_TOKEN_EXPIRES_DAYS", "14"))

# --- Password helpers ---
def hash_password(password: str) -> str:
    return pwd_ctx.hash(password)

def verify_password(plain: str, hashed: str) -> bool:
    try:
        return pwd_ctx.verify(plain, hashed)
    except Exception:
        return False

# --- JWT helpers (timezone-aware) ---
def create_access_token(sub: str) -> str:
    now = datetime.now(timezone.utc)
    exp = now + timedelta(minutes=ACCESS_MIN)
    payload = {
        "sub": str(sub),
        "type": "access",
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=ALGORITHM)

def create_refresh_token(sub: str) -> str:
    now = datetime.now(timezone.utc)
    exp = now + timedelta(days=REFRESH_DAYS)
    payload = {
        "sub": str(sub),
        "type": "refresh",
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=ALGORITHM)

def decode_token(token: str):
    try:
        return jwt.decode(
            token,
            JWT_SECRET,
            algorithms=[ALGORITHM],
            options={"verify_aud": False},  # we don't set 'aud'
        )
    except JWTError as e:
        print("[AUTH] JWT decode error:", repr(e))
        return None
