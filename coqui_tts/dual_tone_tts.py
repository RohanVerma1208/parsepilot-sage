#!/usr/bin/env python3
"""
dual_tone_tts_simple.py

Minimal, stable dual-speaker TTS script using 3 explicit reference files per speaker:
  voices/rohan1.wav, voices/rohan2.wav, voices/rohan3.wav
  voices/raman1.wav, voices/raman2.wav, voices/raman3.wav

Features:
 - Attempts to move model internals to GPU.
 - Sanitizes text, splits long sentences, per-part synthesis.
 - Safe synth fallback that strips unsupported kwargs.
 - Soft normalization and short inter-line pauses.
"""
import argparse
import re
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from TTS.api import TTS

SAMPLE_RATE = 22050
MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"

# --- reference files (explicit, simple) ---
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
    # gentle soft clip
    wav = np.tanh(wav * 1.05) / 1.05
    return wav.astype(np.float32)

def sanitize_text(s):
    s = s.strip()
    # remove URLs/emails/handles and non-printable
    s = re.sub(r'https?://\S+', ' ', s)
    s = re.sub(r'\S+@\S+\.\S+', ' ', s)
    s = re.sub(r'[#@]\w+', ' ', s)
    s = re.sub(r'[^\x20-\x7E\n]', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s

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
        # split further on commas if too long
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
def clean_internal_periods(text: str) -> str:
    """
    Removes periods inside a sentence but keeps the final one (if any).
    Useful for XTTS to avoid mumbling between short fragments.
    """
    text = text.strip()

    # If there's no period, just return
    if "." not in text:
        return text

    # If text ends with a period, temporarily remove it, clean, then reattach
    ends_with_period = text.endswith(".")
    if ends_with_period:
        text_core = text[:-1]
    else:
        text_core = text

    # Replace periods that occur in the middle (not part of numbers or abbreviations)
    text_core = re.sub(r"(?<!\d)\.(?!\d)", "", text_core)

    # Restore the final period if it existed
    if ends_with_period:
        text_core = text_core.strip() + "."

    return re.sub(r"\s+", " ", text_core).strip()

def synth_safe(tts, kwargs):
    """
    Synthesize and fall back to a deterministic minimal set if needed.
    This fallback strips advanced unsupported keys to avoid repeated errors.
    """
    try:
        wav = tts.tts(**kwargs)
    except TypeError as e:
        # try minimal args
        minimal = {k: kwargs[k] for k in ("text", "speaker_wav", "language", "speed", "temperature") if k in kwargs}
        try:
            wav = tts.tts(**minimal)
        except Exception as e2:
            print("[!] synth_safe TypeError fallback failed:", e2)
            return None
    except Exception as e:
        print("[!] synth_safe initial error:", e)
        # cleaned deterministic fallback (strip unsupported kwargs)
        fb = {
            "text": kwargs.get("text"),
            "speaker_wav": kwargs.get("speaker_wav"),
            "language": kwargs.get("language", "en"),
            "temperature": 0.55,
            "speed": min(1.0, kwargs.get("speed", 1.0)),
        }
        try:
            wav = tts.tts(**fb)
        except Exception as e2:
            print("[!] synth_safe deterministic fallback failed:", e2)
            return None

    # sanity check output
    arr = np.array(wav, dtype=np.float32)
    if arr.size == 0:
        print("[!] synth_safe: empty output")
        return None
    if np.isnan(arr).any() or np.isinf(arr).any():
        print("[!] synth_safe: NaN/Inf in output, retrying gentler params")
        try:
            fb2 = {
                "text": kwargs.get("text"),
                "speaker_wav": kwargs.get("speaker_wav"),
                "language": kwargs.get("language", "en"),
                "temperature": 0.50,
                "speed": 0.95,
            }
            wav = tts.tts(**fb2)
            arr = np.array(wav, dtype=np.float32)
            if np.isnan(arr).any() or np.isinf(arr).any():
                return None
        except Exception as e3:
            print("[!] synth_safe fb2 failed:", e3)
            return None
    return arr

# -------- main --------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to .txt podcast script")
    parser.add_argument("--output", default="out/podcast.wav")
    parser.add_argument("--model", default=MODEL_NAME)
    args = parser.parse_args()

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

    # simple script parse (Rohan: text / Raman: text)
    lines = Path(args.input).read_text(encoding="utf-8").splitlines()
    pattern = re.compile(r"^(Rohan|Raman)\s*:\s*(.*)$")
    script = []
    for l in lines:
        l = l.strip()
        if not l or l.startswith("-- MUSIC"):
            continue
        m = pattern.match(l)
        if m:
            script.append((m.group(1), m.group(2)))

    if not script:
        print("No valid lines found in script.")
        return

    # verify ref files exist (simple)
    missing = False
    for p in ROHAN_REFS + RAMAN_REFS:
        if not Path(p).exists():
            print(f"[!] Missing ref file: {p}")
            missing = True
    if missing:
        print("[!] One or more reference files missing. Place them under voices/ and re-run.")
        return

    print("[*] Loading TTS model:", args.model)
    tts = TTS(model_name=args.model, progress_bar=True, gpu=False)

    if use_gpu:
        print("[*] Attempting to move internals to GPU...")
        moved = try_move_model_to_cuda(tts, device)
        if moved:
            print("[✓] Moved model internals to GPU where possible.")
        else:
            print("[!] Could not move all internals; model may still use CPU.")

    # simple per-speaker profiles (explicit lists)
    profiles = {
        "Rohan": {
            "speaker_wav": ROHAN_REFS,
            "temperature": 0.58,
            "speed": 1.1,
            "repetition_penalty": 2.4,
            "top_k": 40,
            "top_p": 0.92,
            "silence_padding": 0.30,
            "split_sentences": True,
        },
        "Raman": {
            "speaker_wav": RAMAN_REFS,
            "temperature": 0.62,
            "speed": 1.1,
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
        if text != raw_text:
            print(f"[i:{idx}] Sanitized: '{text[:120]}...'")
        cfg = profiles.get(speaker)
        ref = cfg["speaker_wav"]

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
                "repetition_penalty": cfg.get("repetition_penalty", 2.0),
                "top_k": cfg.get("top_k", 50),
                "top_p": cfg.get("top_p", 0.95),
            }
            arr = synth_safe(tts, kwargs)
            if arr is None:
                print(f"[!] Failed to synthesize: speaker={speaker}, idx={idx}")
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
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.output, out, SAMPLE_RATE)
    print("✅ Saved:", args.output)

if __name__ == "__main__":
    main()
