from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from pathlib import Path
from auth.deps import get_user_id

router = APIRouter(prefix="/api/tts", tags=["tts"])

class TTSIn(BaseModel):
    messageId: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    voice: str  # "rohan" | "raman"

class TTSOut(BaseModel):
    audioUrl: str
    durationMs: int
    voice: str

@router.post("/generate", response_model=TTSOut)
async def generate_tts(payload: TTSIn, user_id: str = Depends(get_user_id)):
    if payload.voice not in {"rohan", "raman"}:
        raise HTTPException(status_code=400, detail="Unsupported voice")

    out_dir = Path("static/audio"); out_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{payload.messageId}.mp3"
    out_path = out_dir / filename

    # TODO: call Coqui XTTS and write real bytes to out_path
    if not out_path.exists():
        out_path.write_bytes(b"FAKE_MP3_DATA")  # placeholder

    return {
        "audioUrl": f"/static/audio/{filename}",
        "durationMs": 1234,
        "voice": payload.voice,
    }
