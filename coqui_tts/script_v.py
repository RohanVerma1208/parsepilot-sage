#!/usr/bin/env python3
"""
dual_tone_tts_simple.py (ParsePilot-ready, fixed voice refs)

Modes:
1) Classic (unchanged):
   --input <script.txt> --output <out.wav>

2) Session mode (new):
   --user_id <uid> --session_id <sid> [--data_root data]
   Reads:  <data_root>/users/<uid>/sessions/<sid>/audio/podcast_outline.txt
   Writes: <data_root>/users/<uid>/sessions/<sid>/audio/output.wav

Voice refs:
 - Uses the SAME hardcoded paths as before:
   ROHAN_REFS = ["voices/rohan1.wav", "voices/rohan2.wav", ...]
   RAMAN_REFS = ["voices/raman1.wav", ...]
 - No voices_dir override; relative to your current working directory.

Requirements:
 - pip install TTS==0.22.0 soundfile numpy torch
"""

import argparse
import os
import re
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from TTS.api import TTS

SAMPLE_RATE = 22050
MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"

# -------- session path helpers --------
def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for p in [here, *here.parents]:
        if (p / "website").exists() or (p / ".git").exists():
            return p
    return here.parent

def _resolve_data_root(data_root_arg: str | None) -> Path:
    if data_root_arg:
        return Path(data_root_arg).expanduser().resolve()
    env = os.getenv("DATA_DIR") or os.getenv("DATA_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    return (_repo_root() / "data").resolve()

def _session_audio_paths(user_id: str, session_id: str, data_root: Path) -> tuple[Path, Path, Path]:
    base = data_root / "users" / user_id / "sessions" / session_id / "audio"
    base.mkdir(parents=True, exist_ok=True)
    txt_in = base / "podcast_outline.txt"
    wav_out = base / "output.wav"
    return base, txt_in, wav_out

# --- reference files (UNCHANGED: same place as before) ---
ROHAN_REFS = [
    "voices/rohan1.wav",
    "voices/rohan2.wav",
    "voices/rohan3.wav",
    "voices/rohan_voice_ref.wav",
    "voices/rohan4.wav",
    "voices/rohan5.wav",
]
RAMAN_REFS = [
    "voices/raman1.wav",
    "voices/raman2.wav",
    "voices/raman3.wav",
]

# -------- helpers --------
def try_move_model_to_cuda(tts, device):
    moved = False
    try:
        if hasattr(tts, "to"):
            tts.to(device)
            moved = True
    except Exception:
        pass
    try:
        synth = getattr(tts, "synthesizer", None)
        if synth is not None:
            if hasattr(synth, "tts_model") and synth.tts_model is not None:
                try:
                    synth.tts_model.to(device)
                    moved = True
                except Exception:
                    pass
            if hasattr(synth, "vocoder") and synth.vocoder is not None:
                try:
                    synth.vocoder.to(device)
                    moved = True
                except Exception:
                    pass
    except Exception:
        pass
    try:
        for name in ("model", "tts_model", "vocoder", "model_vocoder"):
            obj = getattr(tts, name, None)
            if obj is not None:
                try:
                    obj.to(device)
                    moved = True
                except Exception:
                    pass
    except Exception:
        pass
    return moved

def soft_normalize(wav, peak=0.98):
    wav = wav.astype(np.float32)
    maxv = np.max(np.abs(wav)) if wav.size else 0.0
    if maxv > 0 and maxv > peak:
        wav = wav / maxv * peak
    wav = np.tanh(wav * 1.05) / 1.05
    return wav.astype(np.float32)

def sanitize_text(s):
    s = s.strip()
    s = re.sub(r'https?://\S+', ' ', s)
    s = re.sub(r'\S+@\S+\.\S+', ' ', s)
    s = re.sub(r'[#@]\w+', ' ', s)
    s = s.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    s = s.replace("—", "-").replace("–", "-").replace("…", "...")
    s = re.sub(r'[^\x20-\x7E\n]', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s

def clean_internal_periods(text: str) -> str:
    text = text.strip()
    if "." not in text:
        return text
    ends_with_period = text.endswith(".")
    text_core = text[:-1] if ends_with_period else text
    text_core = re.sub(r"(?<!\d)\.(?!\d)", "", text_core)
    if ends_with_period:
        text_core = text_core.strip() + "."
    return re.sub(r"\s+", " ", text_core).strip()

def split_into_sentences(text, max_len=300):
    sents = re.split(r'(?<=[\.\?\!])\s+', text)
    out = []
    for s in sents:
        s = s.strip()
        if not s:
            continue
        if len(s) <= max_len:
            out.append(s)
            continue
        parts = re.split(r'[,;]\s*', s)
        acc = ""
        for p in parts:
            if len(acc) + len(p) + 1 <= max_len:
                acc = (acc + " " + p).strip()
            else:
                if acc:
                    out.append(acc)
                if len(p) <= max_len:
                    acc = p
                else:
                    for i in range(0, len(p), max_len):
                        out.append(p[i:i+max_len])
                    acc = ""
        if acc:
            out.append(acc)
    return out

def pick_reference(ref_list):
    """Return the first existing file path from ref_list (relative paths allowed)."""
    for p in ref_list:
        if Path(p).exists():
            return str(Path(p))
    return None

def synth_safe(tts, kwargs):
    try:
        wav = tts.tts(**kwargs)
    except TypeError:
        minimal = {k: kwargs[k] for k in ("text", "speaker_wav", "language", "speed", "temperature") if k in kwargs}
        try:
            wav = tts.tts(**minimal)
        except Exception as e2:
            print(" synth_safe TypeError fallback failed:", e2)
            return None
    except Exception as e:
        print(" synth_safe initial error:", e)
        fb = {
            "text": kwargs.get("text"),
            "speaker_wav": kwargs.get("speaker_wav"),
            "language": "en",
            "temperature": 0.55,
            "speed": min(1.0, kwargs.get("speed", 1.0)),
        }
        try:
            wav = tts.tts(**fb)
        except Exception as e2:
            print(" synth_safe deterministic fallback failed:", e2)
            return None

    arr = np.array(wav, dtype=np.float32)
    if arr.size == 0:
        print("synth_safe: empty output")
        return None
    if np.isnan(arr).any() or np.isinf(arr).any():
        print(" synth_safe: NaN/Inf in output, retrying gentler params")
        try:
            fb2 = {
                "text": kwargs.get("text"),
                "speaker_wav": kwargs.get("speaker_wav"),
                "language": "en",
                "temperature": 0.50,
                "speed": 0.95,
            }
            wav = tts.tts(**fb2)
            arr = np.array(wav, dtype=np.float32)
            if np.isnan(arr).any() or np.isinf(arr).any():
                return None
        except Exception as e3:
            print(" synth_safe fb2 failed:", e3)
            return None
    return arr

# -------- main --------
def main():
    parser = argparse.ArgumentParser()
    # Classic mode
    parser.add_argument("--input", help="Path to .txt podcast script")
    parser.add_argument("--output", help="Path to output .wav")
    # Session mode (ParsePilot)
    parser.add_argument("--user_id", help="ParsePilot user id (session mode)")
    parser.add_argument("--session_id", help="ParsePilot session id (session mode)")
    parser.add_argument("--data_root", help="Root data dir (defaults to env DATA_DIR/DATA_ROOT or <repo>/data)")
    # Model
    parser.add_argument("--model", default=MODEL_NAME)
    args = parser.parse_args()

    # Resolve IO according to mode
    if (args.user_id and args.session_id) and (not args.input or not args.output):
        data_root = _resolve_data_root(args.data_root)
        _, txt_in, wav_out = _session_audio_paths(args.user_id, args.session_id, data_root)
        in_path = txt_in
        out_path = wav_out
    else:
        if not args.input or not args.output:
            raise SystemExit("Provide --input and --output, or use session mode with --user_id and --session_id.")
        in_path = Path(args.input)
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)

    print("torch:", torch.__version__, "cuda_available:", torch.cuda.is_available())
    use_gpu = torch.cuda.is_available()
    device = torch.device("cuda:0" if use_gpu else "cpu")
    if use_gpu:
        try:
            print("Using GPU:", torch.cuda.get_device_name(0))
        except Exception:
            print("Using GPU: cuda:0")
    else:
        print("No GPU detected. Using CPU.")

    if not in_path.exists():
        raise FileNotFoundError(f"Script file not found: {in_path}")
    lines = in_path.read_text(encoding="utf-8").splitlines()

    # accept optional bracketed descriptor between name and colon, e.g. "Rohan [calm]: Hello"
    pattern = re.compile(r'^(Rohan|Raman)(?:\s*\[.*?\])?\s*:\s*(.*)$', re.IGNORECASE)

    script = []
    for l in lines:
        l = l.strip()
        if not l or l.upper().startswith("-- MUSIC"):
            continue
        m = pattern.match(l)
        if m:
            speaker = m.group(1).capitalize()
            script.append((speaker, m.group(2)))

    if not script:
        print("No valid lines found in script.")
        return

    # EXACT SAME voice refs as before
    r_ref = pick_reference(ROHAN_REFS)
    s_ref = pick_reference(RAMAN_REFS)
    if r_ref is None:
        print(" No Rohan reference file found in:", ROHAN_REFS)
    if s_ref is None:
        print(" No Raman reference file found in:", RAMAN_REFS)
    if r_ref is None or s_ref is None:
        raise SystemExit(" Missing reference files. Ensure voices/ contains your reference wavs as before.")

    print(" Loading TTS model:", args.model)
    tts = TTS(model_name=args.model, progress_bar=True, gpu=False)

    if use_gpu:
        print("Attempting to move internals to GPU...")
        moved = try_move_model_to_cuda(tts, device)
        if moved:
            print(" Moved model internals to GPU where possible.")
        else:
            print(" Could not move all internals; model may still use CPU.")

    profiles = {
        "Rohan": {
            "speaker_wav": r_ref,
            "temperature": 0.58,
            "speed": 1.12,
            "repetition_penalty": 2.4,
            "top_k": 40,
            "top_p": 0.92,
            "silence_padding": 0.30,
            "split_sentences": True,
        },
        "Raman": {
            "speaker_wav": s_ref,
            "temperature": 0.62,
            "speed": 1.10,
            "repetition_penalty": 2.4,
            "top_k": 40,
            "top_p": 0.92,
            "silence_padding": 0.30,
            "split_sentences": True,
        }
    }

    segments = []
    for idx, (speaker, raw_text) in enumerate(script, 1):
        text = sanitize_text(raw_text)
        text = clean_internal_periods(text)
        if text != raw_text:
            print(f"[i:{idx}] Sanitized+cleaned: '{text[:120]}...'")
        cfg = profiles.get(speaker)
        if cfg is None:
            print(f"Unknown speaker '{speaker}' at line {idx}, skipping.")
            continue

        ref = cfg.get("speaker_wav")

        print(f"[{idx:02d}] {speaker}: {text[:120]}...")
        parts = split_into_sentences(text, max_len=300)
        for part in parts:
            kwargs = {
                "text": part,
                "speaker_wav": ref,
                "language": "en",
                "split_sentences": cfg.get("split_sentences", True),
                "speed": cfg.get("speed", 1.0),
                "temperature": cfg.get("temperature", 0.7),
            }
            arr = synth_safe(tts, kwargs)
            if arr is None:
                print(f"Failed to synthesize: speaker={speaker}, idx={idx}")
                continue
            if arr.ndim == 2:
                arr = arr.mean(axis=1)
            peak = float(np.max(np.abs(arr))) if arr.size else 0.0
            print(f"    -> part len={arr.size}, peak={peak:.4f}, nan={np.isnan(arr).any()}")
            arr = soft_normalize(arr, peak=0.98)
            segments.append(arr)
            segments.append(np.zeros(int(cfg.get("silence_padding", 0.25) * SAMPLE_RATE), dtype=np.float32))

    if not segments:
        print("No audio generated.")
        return

    out = np.concatenate(segments)
    out = soft_normalize(out, peak=0.985)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_path, out, SAMPLE_RATE)
    print("✅ Saved:", out_path)

if __name__ == "__main__":
    main()
