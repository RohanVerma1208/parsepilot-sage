#!/usr/bin/env python3
"""
overview.py — ParsePilot-compatible

- Session mode: --user_id --session_id
  Reads:
    work/lancedb_store/chunks.parquet  (fallback: work/chunks.parquet)
    work/lancedb_store/embeddings.npy  (fallback: work/embeddings.npy; optional)
  Writes:
    work/overview.json

- Classic mode: keeps your original flags:
  --parquet, --emb, --out, --max-output-tokens, --temp, etc.

Requires:
  GEMINI_API_KEY or GOOGLE_API_KEY
  GEN_MODEL (optional, defaults to gemini-2.5-flash)
"""
import os
import re
import json
import argparse
from pathlib import Path
from textwrap import fill
from typing import Optional, Dict, List, Any

import pandas as pd
import requests

# ---------------- Config ----------------
DEFAULT_PARQUET = Path("out/chunks.parquet")
DEFAULT_EMB = Path("out/embeddings.npy")
DEFAULT_OUT = Path("out")
MAX_CHARS_FOR_PROMPT = 30000
DEFAULT_MAX_OUTPUT_TOKENS = 3000
DEFAULT_TEMP = 0.0
MAX_ALLOWED_OUTPUT_TOKENS = 60000
# ----------------------------------------

# ---------------- Helpers ----------------
def normalize_model_env(m: Optional[str]) -> str:
    if not m:
        m = "gemini-2.5-flash"
    m = m.strip().replace("models/", "").lstrip("/")
    return m

def _try_extract_text_from_response(obj: Any) -> Optional[str]:
    try:
        if isinstance(obj, dict) and "candidates" in obj and obj["candidates"]:
            cand = obj["candidates"][0]
            if isinstance(cand, dict):
                content = cand.get("content")
                if isinstance(content, dict):
                    parts = content.get("parts") or []
                    for p in parts:
                        t = p.get("text")
                        if isinstance(t, str) and t.strip():
                            return t.strip()
                if isinstance(content, list):
                    for el in content:
                        if isinstance(el, dict) and isinstance(el.get("text"), str) and el["text"].strip():
                            return el["text"].strip()
                for key in ("output", "text"):
                    v = cand.get(key)
                    if isinstance(v, str) and v.strip():
                        return v.strip()
                    if isinstance(v, list):
                        for el in v:
                            if isinstance(el, dict) and isinstance(el.get("text"), str):
                                return el["text"].strip()
    except Exception:
        pass

    try:
        if isinstance(obj, dict) and "output" in obj and isinstance(obj["output"], list) and obj["output"]:
            out0 = obj["output"][0]
            if isinstance(out0, dict):
                content = out0.get("content")
                if isinstance(content, list):
                    for c in content:
                        if isinstance(c, dict) and isinstance(c.get("text"), str) and c["text"].strip():
                            return c["text"].strip()
                        if isinstance(c, dict) and isinstance(c.get("parts"), list):
                            for p in c["parts"]:
                                if isinstance(p, dict) and isinstance(p.get("text"), str) and p["text"].strip():
                                    return p["text"].strip()
                if isinstance(out0.get("text"), str) and out0.get("text").strip():
                    return out0.get("text").strip()
    except Exception:
        pass

    try:
        if isinstance(obj, dict):
            for k in ("text", "response", "result", "output_text"):
                v = obj.get(k)
                if isinstance(v, str) and v.strip():
                    return v.strip()
    except Exception:
        pass

    return None

def call_gemini_generate_content(prompt: str,
                                 api_key: Optional[str] = None,
                                 model_env: Optional[str] = None,
                                 max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
                                 temperature: float = DEFAULT_TEMP,
                                 verbose: bool = True) -> Dict[str, Any]:
    api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY / GOOGLE_API_KEY")
    model_short = normalize_model_env(model_env or os.environ.get("GEN_MODEL", "gemini-2.5-flash"))
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_short}:generateContent?key={api_key}"

    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": float(temperature), "maxOutputTokens": int(max_output_tokens)}
    }

    if verbose:
        print(f"[Gemini] POST {url} (max_output_tokens={max_output_tokens})")

    try:
        resp = requests.post(url, json=payload, timeout=120, headers={"Content-Type": "application/json"})
    except Exception as e:
        if verbose:
            print("[Gemini] network error:", e)
        return {"status": "network_error", "text": str(e)}

    if resp.status_code != 200:
        if verbose:
            print(f"[Gemini] HTTP {resp.status_code}: {resp.text[:1000]}")
        return {"status": resp.status_code, "text": resp.text}

    try:
        j = resp.json()
    except Exception:
        if verbose:
            print("[Gemini] 200 but non-JSON body; returning raw text.")
        return {"status": 200, "text": resp.text}

    return {"status": 200, "json": j}

def extract_candidate_text_from_outer(outer_json: Dict) -> Optional[str]:
    try:
        if not isinstance(outer_json, dict):
            return None
        cands = outer_json.get("candidates") or []
        if cands and isinstance(cands[0], dict):
            cand = cands[0]
            content = cand.get("content")
            if isinstance(content, dict):
                parts = content.get("parts") or []
                if parts and isinstance(parts[0], dict) and isinstance(parts[0].get("text"), str):
                    return parts[0]["text"]
            if isinstance(content, list):
                for el in content:
                    if isinstance(el, dict) and isinstance(el.get("text"), str):
                        return el["text"]
            for key in ("text", "output"):
                v = cand.get(key)
                if isinstance(v, str):
                    return v
                if isinstance(v, list):
                    for el in v:
                        if isinstance(el, dict) and isinstance(el.get("text"), str):
                            return el["text"]
        out = outer_json.get("output")
        if isinstance(out, list) and out:
            out0 = out[0]
            if isinstance(out0, dict):
                content = out0.get("content")
                if isinstance(content, list):
                    for c in content:
                        if isinstance(c, dict) and isinstance(c.get("text"), str):
                            return c["text"]
                        if isinstance(c, dict) and isinstance(c.get("parts"), list):
                            parts = c.get("parts")
                            if parts and isinstance(parts[0], dict) and isinstance(parts[0].get("text"), str):
                                return parts[0]["text"]
                if isinstance(out0.get("text"), str):
                    return out0.get("text")
    except Exception:
        pass
    return None

def extract_inner_json_from_candidate_text(raw_or_outer_json_str: Any) -> Optional[Dict]:
    outer = None
    try:
        if isinstance(raw_or_outer_json_str, dict):
            outer = raw_or_outer_json_str
        else:
            outer = json.loads(raw_or_outer_json_str)
    except Exception:
        outer = None

    candidate_text = None
    if outer:
        candidate_text = extract_candidate_text_from_outer(outer)
    if not candidate_text and isinstance(raw_or_outer_json_str, str):
        candidate_text = raw_or_outer_json_str
    if not candidate_text:
        return None

    candidate_text = re.sub(r"^```[\w-]*\n", "", candidate_text)
    candidate_text = re.sub(r"\n```$", "", candidate_text)

    m = re.search(r"\{.*\}", candidate_text, flags=re.S)
    if not m:
        return None
    inner = m.group(0)

    try:
        return json.loads(inner)
    except Exception:
        s = inner
        depth = 0
        last_good = None
        for i, ch in enumerate(s):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    last_good = i
                    break
        if last_good is not None:
            candidate = s[:last_good+1]
            try:
                return json.loads(candidate)
            except Exception:
                return None
    return None

def choose_representatives_from_df(df: pd.DataFrame, max_reps: int = 8) -> List[Dict]:
    reps = []
    if "token_count" in df.columns:
        df_sorted = df.sort_values("token_count", ascending=False)
        chosen = df_sorted.head(max_reps).index.tolist()
    else:
        chosen = list(range(min(len(df), max_reps)))
    for idx in chosen[:max_reps]:
        row = df.iloc[int(idx)]
        text = str(row.get("text", "")).strip().replace("\n", " ")
        snippet = text if len(text) <= 800 else text[:800].rsplit(" ", 1)[0] + " ..."
        reps.append({
            "row_idx": int(idx),
            "page_no": int(row["page_no"]) if "page_no" in row and pd.notna(row["page_no"]) else None,
            "snippet": snippet
        })
    return reps

def detect_meta_from_first_chunks(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    title = None
    authors = None
    year = None
    if len(df) > 0:
        first = str(df["text"].iloc[0])
        m = re.search(r"\b(19|20)\d{2}\b", first)
        if m:
            year = m.group(0)
        em = re.search(r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,4}(?:,\s*[A-Z][a-z]+)*)\s+Department", first[:500])
        if em:
            authors = em.group(1)
        else:
            em2 = re.search(r"^([A-Z][A-Za-z'`-]+(?:\s+[A-Z][A-Za-z'`-]+){0,4})(?:\s*[,;]|\s+)\s*[A-Za-z].*@", first[:500], flags=re.M)
            if em2:
                authors = em2.group(1)
            else:
                flines = [ln.strip() for ln in first.splitlines() if ln.strip()]
                if len(flines) > 1:
                    possible = flines[1]
                    if 2 <= len(possible.split()) <= 6 and any(ch.isupper() for ch in possible[:3]):
                        authors = possible
        flines = [ln.strip() for ln in first.splitlines() if ln.strip()]
        if flines:
            cand = flines[0]
            if len(cand.split()) > 3 and len(cand) < 240:
                title = cand
    return {"title": title, "authors": authors, "year": year}

def validate_overview_shape(d: Any) -> bool:
    if not isinstance(d, dict):
        return False
    ov = d.get("overview")
    topics = d.get("topics")
    if not isinstance(ov, str) or not ov.strip():
        return False
    if not isinstance(topics, list):
        return False
    for t in topics:
        if not isinstance(t, str):
            return False
    return True

def parse_or_retry(raw_result: Dict, prompt: str, call_fn, max_output_tokens: int, temperature: float, verbose: bool) -> Optional[Dict]:
    if raw_result.get("status") != 200:
        raw_text = raw_result.get("text", "")
    else:
        if "json" in raw_result:
            extracted = _try_extract_text_from_response(raw_result["json"])
            raw_text = extracted if isinstance(extracted, str) and extracted.strip() else json.dumps(raw_result["json"])
        else:
            raw_text = raw_result.get("text", "")

    inner = extract_inner_json_from_candidate_text(raw_text)
    if inner and validate_overview_shape(inner):
        return inner

    try:
        cand = json.loads(raw_text)
        if validate_overview_shape(cand):
            return cand
    except Exception:
        m = re.search(r"\{.*\}", raw_text, flags=re.S)
        if m:
            try:
                cand2 = json.loads(m.group(0))
                if validate_overview_shape(cand2):
                    return cand2
            except Exception:
                pass

    finish = None
    if raw_result.get("status") == 200 and isinstance(raw_result.get("json"), dict):
        try:
            finish = raw_result["json"].get("candidates", [None])[0].get("finishReason")
        except Exception:
            finish = None

    retry_tokens = min(int(max_output_tokens * 2), MAX_ALLOWED_OUTPUT_TOKENS)
    if retry_tokens > max_output_tokens:
        if verbose:
            print(f"[INFO] Retrying with max_output_tokens={retry_tokens}")
        raw2 = call_fn(prompt, max_output_tokens=retry_tokens, temperature=temperature, verbose=verbose)
        if raw2.get("status") != 200:
            raw_text2 = raw2.get("text", "")
        else:
            extracted2 = _try_extract_text_from_response(raw2.get("json"))
            raw_text2 = extracted2 if extracted2 else json.dumps(raw2.get("json"))
        inner2 = extract_inner_json_from_candidate_text(raw_text2)
        if inner2 and validate_overview_shape(inner2):
            return inner2
        try:
            cand = json.loads(raw_text2)
            if validate_overview_shape(cand):
                return cand
        except Exception:
            m2 = re.search(r"\{.*\}", raw_text2, flags=re.S)
            if m2:
                try:
                    cand2 = json.loads(m2.group(0))
                    if validate_overview_shape(cand2):
                        return cand2
                except Exception:
                    pass
    return None

def generate_overview(parquet: str, emb: Optional[str], out_dir: str,
                      max_reps: int = 8, max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
                      temperature: float = DEFAULT_TEMP, verbose: bool = True) -> Dict:
    parquet_p = Path(parquet)
    out_dir_p = Path(out_dir)
    out_dir_p.mkdir(parents=True, exist_ok=True)
    out_json = out_dir_p / "overview.json"

    if not parquet_p.exists():
        raise FileNotFoundError(f"Parquet file not found: {parquet_p}")
    df = pd.read_parquet(parquet_p)

    reps = choose_representatives_from_df(df, max_reps=max_reps)
    detected_meta = detect_meta_from_first_chunks(df)

    PROMPT_USER = (
        "You will be given SOURCE_SNIPPETS (JSON list).\n\n"
        "Task:\n"
        "1) Produce a JSON object with exactly two keys:\n"
        '   - \"overview\": a single-paragraph summary (2-4 sentences).\n'
        '   - \"topics\": a JSON array of 3-6 short topic strings.\n\n'
        "Optional keys you MAY include if present in the document: \"title\", \"authors\", \"year\".\n\n"
        "IMPORTANT INSTRUCTIONS (must follow exactly):\n"
        "- Return only valid JSON (no surrounding text, no explanation, no backticks).\n"
        "- If you cannot identify topics, return an empty array for \"topics\".\n"
        "- Do not add any additional keys beyond overview/topics and the optional title/authors/year.\n\n"
        "Example output:\n"
        "{{\n"
        '  "overview": "Short 2-4 sentence paragraph describing the document.",\n'
        '  "topics": ["Topic A", "Topic B", "Topic C"],\n'
        '  "title": "Optional Title",\n'
        '  "authors": "Optional Author Names",\n'
        '  "year": "Optional Year"\n'
        "}}\n\n"
        "SOURCE_SNIPPETS = {snips}\n"
    )

    user_prompt = PROMPT_USER.format(snips=json.dumps(reps, ensure_ascii=False))
    full_prompt = user_prompt[:MAX_CHARS_FOR_PROMPT]

    raw = call_gemini_generate_content(full_prompt, max_output_tokens=max_output_tokens, temperature=temperature, verbose=verbose)

    overview_data = parse_or_retry(
        raw, full_prompt,
        call_fn=lambda p, max_output_tokens, temperature, verbose: call_gemini_generate_content(
            p, max_output_tokens=max_output_tokens, temperature=temperature, verbose=verbose
        ),
        max_output_tokens=max_output_tokens,
        temperature=temperature,
        verbose=verbose
    )

    if overview_data is None:
        if verbose:
            print("[WARN] Gemini did not return a valid JSON. Falling back.")
        joined = " ".join([r["snippet"] for r in reps[:6]])
        fallback = {
            "overview": joined[:1500] + (" ..." if len(joined) > 1500 else ""),
            "topics": [],
            "representatives": reps
        }
        for k in ("title", "authors", "year"):
            if detected_meta.get(k):
                fallback[k] = detected_meta.get(k)
        out_json.write_text(json.dumps(fallback, ensure_ascii=False, indent=2), encoding="utf-8")
        if verbose:
            print("Wrote fallback overview to:", out_json)
        return fallback

    if "representatives" not in overview_data:
        overview_data["representatives"] = reps
    for k in ("title", "authors", "year"):
        if (k not in overview_data or not overview_data.get(k)) and detected_meta.get(k):
            overview_data[k] = detected_meta.get(k)

    out_json.write_text(json.dumps(overview_data, ensure_ascii=False, indent=2), encoding="utf-8")
    if verbose:
        print("Wrote overview to:", out_json)
    return overview_data

# ---------------- Session wrapper ----------------
def session_io(user_id: str, session_id: str) -> Dict[str, Path]:
    base = Path("data") / "users" / user_id / "sessions" / session_id / "work"
    # Prefer the LanceDB parquet produced by embedding.py; fallback to direct work/chunks.parquet
    parquet = base / "lancedb_store" / "chunks.parquet"
    if not parquet.exists():
        parquet = base / "chunks.parquet"
    emb = base / "lancedb_store" / "embeddings.npy"
    if not emb.exists():
        emb = base / "embeddings.npy"
    return {"parquet": parquet, "emb": emb if emb.exists() else None, "out": base}

# ---------------- CLI ----------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Return Gemini overview JSON (validated), with injected metadata.")
    # Session mode
    parser.add_argument("--user_id", type=str, help="User ID (ParsePilot session mode)")
    parser.add_argument("--session_id", type=str, help="Session ID (ParsePilot session mode)")
    # Classic mode (kept)
    parser.add_argument("--parquet", type=str, default=str(DEFAULT_PARQUET), help="Path to chunks.parquet")
    parser.add_argument("--emb", type=str, default=str(DEFAULT_EMB), help="Path to embeddings.npy (optional)")
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUT), help="Output directory")
    parser.add_argument("--max-reps", type=int, default=8, help="Max representative snippets")
    parser.add_argument("--max-output-tokens", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS, help="Max tokens for Gemini output")
    parser.add_argument("--temp", type=float, default=DEFAULT_TEMP, help="Temperature for Gemini (default 0.0)")
    parser.add_argument("--no-verbose", dest="verbose", action="store_false", help="Disable verbose debug prints")
    args = parser.parse_args()

    # Session mode takes precedence if both provided
    if args.user_id and args.session_id:
        paths = session_io(args.user_id, args.session_id)
        res = generate_overview(
            parquet=str(paths["parquet"]),
            emb=str(paths["emb"]) if paths["emb"] else None,
            out_dir=str(paths["out"]),
            max_reps=args.max_reps,
            max_output_tokens=args.max_output_tokens,
            temperature=args.temp,
            verbose=args.verbose
        )
        out_path = paths["out"] / "overview.json"
    else:
        res = generate_overview(
            parquet=args.parquet,
            emb=args.emb,
            out_dir=args.out,
            max_reps=args.max_reps,
            max_output_tokens=args.max_output_tokens,
            temperature=args.temp,
            verbose=args.verbose
        )
        out_path = Path(args.out) / "overview.json"

    overview_text = res.get("overview") or ""
    topics = res.get("topics") or []

    print("\n" + "="*80)
    print("  DOCUMENT OVERVIEW (Gemini; validated + injected metadata)")
    print("="*80 + "\n")
    if overview_text:
        print(" Overview:\n")
        print(fill(overview_text, width=100))
    else:
        print(" Overview: (no overview text available)\n")
    if topics:
        print("\n Key Topics:")
        for t in topics:
            print(f"  • {t}")
    meta_printed = False
    for k in ("title", "authors", "year"):
        if res.get(k):
            if not meta_printed:
                print("\n Detected metadata:")
                meta_printed = True
            print(f"  {k.capitalize()}: {res.get(k)}")
    print("\n Overview saved to:", out_path)
    print("="*80)
