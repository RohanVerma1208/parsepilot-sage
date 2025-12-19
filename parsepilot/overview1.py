#!/usr/bin/env python3
"""
overview.py

Return the Gemini output (inner JSON when present) for a document's chunks,
and automatically inject detected metadata (title/authors/year) when missing.

Behavior:
 - Loads chunks.parquet (and optional embeddings).
 - Chooses representative snippets.
 - Calls Gemini using the working v1beta generateContent payload (contents + generationConfig).
 - Validates the model's JSON (overview: str, topics: list[str]).
 - Retries once with larger token budget when needed or truncated.
 - Detects title/authors/year from the top chunks and injects them into the saved JSON
   when the model didn't return them.
 - Writes the LLM-derived dict (or fallback text) to out/overview.json and prints the overview + topics.

Usage:
  $env:GEMINI_API_KEY="ya29...."
  $env:GEN_MODEL="gemini-2.5-flash"

  python overview.py --parquet out/chunks.parquet --emb out/embeddings.npy --out out --max-output-tokens 3000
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
DEFAULT_MAX_OUTPUT_TOKENS = 3000   # increased default
DEFAULT_TEMP = 0.0                 # force deterministic
MAX_ALLOWED_OUTPUT_TOKENS = 60000
# ----------------------------------------

# ---------------- Helpers ----------------
def normalize_model_env(m: Optional[str]) -> str:
    """Return short model name (e.g. 'gemini-2.5-flash') to avoid double 'models/'."""
    if not m:
        m = "gemini-2.5-flash"
    m = m.strip().replace("models/", "").lstrip("/")
    return m

def _try_extract_text_from_response(obj: Any) -> Optional[str]:
    """Extract candidate text from common Gemini response shapes."""
    try:
        if isinstance(obj, dict) and "candidates" in obj and obj["candidates"]:
            cand = obj["candidates"][0]
            if isinstance(cand, dict):
                content = cand.get("content")
                # content as dict with parts
                if isinstance(content, dict):
                    parts = content.get("parts") or []
                    for p in parts:
                        t = p.get("text")
                        if isinstance(t, str) and t.strip():
                            return t.strip()
                # content as list
                if isinstance(content, list):
                    for el in content:
                        if isinstance(el, dict) and isinstance(el.get("text"), str) and el["text"].strip():
                            return el["text"].strip()
                # fallback keys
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

# --------------- Single endpoint caller (v1beta generateContent) ---------------
def call_gemini_generate_content(prompt: str,
                                 api_key: Optional[str] = None,
                                 model_env: Optional[str] = None,
                                 max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
                                 temperature: float = DEFAULT_TEMP,
                                 verbose: bool = True) -> Dict[str, Any]:
    """
    Call the v1beta `generateContent` endpoint variant.
    Returns the response (either dict parsed from JSON response or a dict with 'raw_text' on non-200).
    """
    api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY / GOOGLE_API_KEY environment variable.")

    model_short = normalize_model_env(model_env or os.environ.get("GEN_MODEL", "gemini-2.5-flash"))
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_short}:generateContent?key={api_key}"

    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": float(temperature), "maxOutputTokens": int(max_output_tokens)}
    }

    if verbose:
        print(f"[Gemini] POST {url} (payload keys: {list(payload.keys())}, max_output_tokens={max_output_tokens})")
        print(f"[DEBUG] model_short: {model_short}")

    try:
        resp = requests.post(url, json=payload, timeout=120, headers={"Content-Type": "application/json"})
    except Exception as e:
        if verbose:
            print("[Gemini] network error:", e)
        return {"status": "network_error", "text": str(e)}

    if resp.status_code != 200:
        if verbose:
            print(f"[Gemini] HTTP {resp.status_code}: {resp.text[:1000]}")
        # return raw body for later parsing
        return {"status": resp.status_code, "text": resp.text}

    try:
        j = resp.json()
    except Exception:
        if verbose:
            print("[Gemini] 200 but non-JSON response; returning raw text.")
        return {"status": 200, "text": resp.text}

    # success parse
    return {"status": 200, "json": j}

# ---------------- Extract inner JSON from candidate text ----------------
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
    """
    Extract and parse inner JSON that the model may have returned as text inside candidate parts.
    Returns parsed dict or None.
    """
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

    # strip backticks and language markers
    candidate_text = re.sub(r"^```[\w-]*\n", "", candidate_text)
    candidate_text = re.sub(r"\n```$", "", candidate_text)

    m = re.search(r"\{.*\}", candidate_text, flags=re.S)
    if not m:
        return None
    inner = m.group(0)

    try:
        return json.loads(inner)
    except Exception:
        # attempt to extract balanced JSON substring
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

# ---------------- Representative selection ----------------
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

# ---------------- Metadata detection (title/authors/year) ----------------
def detect_meta_from_first_chunks(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    """
    Heuristics to detect title, authors and year from the first chunk text.
    This is intentionally conservative and general; it will return None for fields
    it cannot confidently detect.
    """
    title = None
    authors = None
    year = None
    if len(df) > 0:
        first = str(df["text"].iloc[0])
        # year detection: first 4-digit year in the opening
        m = re.search(r"\b(19|20)\d{2}\b", first)
        if m:
            year = m.group(0)
        # authors detection: look for common header patterns (emails, 'Department', commas)
        em = re.search(r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,4}(?:,\s*[A-Z][a-z]+)*)\s+Department", first[:500])
        if em:
            authors = em.group(1)
        else:
            em2 = re.search(r"^([A-Z][A-Za-z'`-]+(?:\s+[A-Z][A-Za-z'`-]+){0,4})(?:\s*[,;]|\s+)\s*[A-Za-z].*@", first[:500], flags=re.M)
            if em2:
                authors = em2.group(1)
            else:
                # fallback: author-like line near top (2-4 capitalized words)
                flines = [ln.strip() for ln in first.splitlines() if ln.strip()]
                if len(flines) > 1:
                    possible = flines[1]
                    if 2 <= len(possible.split()) <= 6 and any(ch.isupper() for ch in possible[:3]):
                        authors = possible
        # title: first non-empty line with enough words
        flines = [ln.strip() for ln in first.splitlines() if ln.strip()]
        if flines:
            cand = flines[0]
            if len(cand.split()) > 3 and len(cand) < 240:
                title = cand
    return {"title": title, "authors": authors, "year": year}

# ---------------- Validation + parse-or-retry ----------------
def validate_overview_shape(d: Any) -> bool:
    """Return True if d is a dict with 'overview' (string) and 'topics' (list[str])."""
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
    """
    raw_result: dict returned from call_gemini_generate_content
    call_fn: function to call Gemini again when retrying
    """
    # If we got non-200 with raw text, try extracting JSON substring
    if raw_result.get("status") != 200:
        raw_text = raw_result.get("text", "")
    else:
        # prefer 'json' if present, else 'text'
        if "json" in raw_result:
            # try to extract candidate text from outer JSON
            extracted = _try_extract_text_from_response(raw_result["json"])
            if isinstance(extracted, str) and extracted.strip():
                raw_text = extracted
            else:
                # if no candidate text, use the whole outer JSON string
                raw_text = json.dumps(raw_result["json"])
        else:
            raw_text = raw_result.get("text", "")

    # 1) try to parse inner JSON directly
    inner = extract_inner_json_from_candidate_text(raw_text)
    if inner and validate_overview_shape(inner):
        return inner

    # 2) try parse raw_text as JSON or extract JSON substring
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

    # 3) detect if outer indicated truncation (finishReason == MAX_TOKENS)
    finish = None
    if raw_result.get("status") == 200 and isinstance(raw_result.get("json"), dict):
        try:
            finish = raw_result["json"].get("candidates", [None])[0].get("finishReason")
        except Exception:
            finish = None

    # Retry strategy: if parsing failed OR finishReason == MAX_TOKENS, retry once with larger tokens
    if finish == "MAX_TOKENS" or True:
        # We'll still only retry when it's plausible to improve: attempt one retry with larger budget
        retry_tokens = min(int(max_output_tokens * 2), MAX_ALLOWED_OUTPUT_TOKENS)
        if retry_tokens > max_output_tokens:
            if verbose:
                print(f"[INFO] Attempting retry with max_output_tokens={retry_tokens}")
            raw2 = call_fn(prompt, max_output_tokens=retry_tokens, temperature=temperature, verbose=verbose)
            # Re-run parsing on raw2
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
    # Nothing valid obtained
    return None

# ---------------- Main flow ----------------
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

    # Strict JSON-only prompt (no extra text). Example included.
    # NOTE: braces in the example JSON are escaped as {{ and }} so .format(snips=...) works.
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
        '  "title": "Optional Title",  \n'
        '  "authors": "Optional Author Names",  \n'
        '  "year": "Optional Year"\n'
        "}}\n\n"
        "SOURCE_SNIPPETS = {snips}\n"
    )

    user_prompt = PROMPT_USER.format(snips=json.dumps(reps, ensure_ascii=False))
    full_prompt = user_prompt
    if len(full_prompt) > MAX_CHARS_FOR_PROMPT:
        full_prompt = full_prompt[:MAX_CHARS_FOR_PROMPT]

    # Call Gemini (single endpoint)
    raw = call_gemini_generate_content(full_prompt, max_output_tokens=max_output_tokens, temperature=temperature, verbose=verbose)

    # Try parse-and-validate, with retry logic
    overview_data = parse_or_retry(raw, full_prompt,
                                  call_fn=lambda p, max_output_tokens, temperature, verbose: call_gemini_generate_content(p, max_output_tokens=max_output_tokens, temperature=temperature, verbose=verbose),
                                  max_output_tokens=max_output_tokens,
                                  temperature=temperature,
                                  verbose=verbose)

    # If parse_or_retry returned None => fallbacks
    if overview_data is None:
        if verbose:
            print("[WARN] Gemini did not return a valid JSON with required keys. Falling back to deterministic snippet-based overview.")
        joined = " ".join([r["snippet"] for r in reps[:6]])
        fallback = {
            "overview": joined[:1500] + (" ..." if len(joined) > 1500 else ""),
            "topics": [],
            "representatives": reps
        }
        # inject detected metadata if present
        for k in ("title", "authors", "year"):
            if detected_meta.get(k):
                fallback[k] = detected_meta.get(k)
        out_json.write_text(json.dumps(fallback, ensure_ascii=False, indent=2), encoding="utf-8")
        if verbose:
            print("Wrote fallback overview to:", out_json)
        return fallback

    # If we got valid structure, attach representatives for traceability
    if "representatives" not in overview_data:
        overview_data["representatives"] = reps

    # If the model did not include title/authors/year, inject detected metadata (if available)
    for k in ("title", "authors", "year"):
        if (k not in overview_data or not overview_data.get(k)) and detected_meta.get(k):
            overview_data[k] = detected_meta.get(k)

    out_json.write_text(json.dumps(overview_data, ensure_ascii=False, indent=2), encoding="utf-8")
    if verbose:
        print("Wrote overview to:", out_json)
    return overview_data

# ---------------- CLI ----------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Return Gemini's raw overview JSON (validated) or fallback, with injected metadata.")
    parser.add_argument("--parquet", type=str, default=str(DEFAULT_PARQUET), help="Path to chunks.parquet")
    parser.add_argument("--emb", type=str, default=str(DEFAULT_EMB), help="Path to embeddings.npy (optional)")
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUT), help="Output directory")
    parser.add_argument("--max-reps", type=int, default=8, help="Max representative snippets")
    parser.add_argument("--max-output-tokens", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS, help="Max tokens for Gemini output")
    parser.add_argument("--temp", type=float, default=DEFAULT_TEMP, help="Temperature for Gemini (default 0.0)")
    parser.add_argument("--no-verbose", dest="verbose", action="store_false", help="Disable verbose debug prints")
    args = parser.parse_args()

    res = generate_overview(parquet=args.parquet, emb=args.emb, out_dir=args.out,
                            max_reps=args.max_reps, max_output_tokens=args.max_output_tokens,
                            temperature=args.temp, verbose=args.verbose)

    overview_text = res.get("overview") or ""
    topics = res.get("topics") or []

    print("\n" + "="*80)
    print("📄  DOCUMENT OVERVIEW (raw from Gemini / validated + injected metadata)")
    print("="*80 + "\n")
    if overview_text:
        print("🪶 Overview:\n")
        print(fill(overview_text, width=100))
    else:
        print("🪶 Overview: (no overview text available)\n")
    if topics:
        print("\n🔑 Key Topics:")
        for t in topics:
            print(f"  • {t}")
    # print injected metadata if present
    meta_printed = False
    for k in ("title", "authors", "year"):
        if res.get(k):
            if not meta_printed:
                print("\n📚 Detected metadata:")
                meta_printed = True
            print(f"  {k.capitalize()}: {res.get(k)}")
    print("\n✅ Overview saved to:", Path(args.out) / "overview.json")
    print("="*80)
