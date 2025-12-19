#!/usr/bin/env python3
"""
summarizer_gemini_dualpodcast_outline.py

Outline-first dual-host podcast generator:
- Step 1: (optional) summarize chunks to short sentences
- Step 2: generate a document outline (6-12 nodes) from chunk summaries
- Step 3: for each outline node, retrieve top-K chunks and ask Gemini to
          generate a short dual-host segment (Rohan = calm, Raman = curious)
Outputs:
 - out/gemini_dual_podcast_outline.json
 - out/gemini_dual_podcast_outline.txt
 - out/gemini_dual_podcast_outline.md

Usage:
  export GEMINI_API_KEY="..."
  python summarizer_gemini_dualpodcast_outline.py --chunks chunks_e5_compatible.json --embeddings out/embeddings.npy --out out/gemini_dual_podcast_outline.json --sample 3 --max-nodes 6 --top-k 4 --summarize-chunks
"""
import os
import re
import json
import time
import argparse
from typing import List, Dict, Tuple
from collections import defaultdict

import numpy as np
from tqdm import tqdm

# Gemini / embeddings / faiss
try:
    import google.generativeai as genai
except Exception:
    genai = None

from sentence_transformers import SentenceTransformer
import faiss

# -----------------------------
# IO & helpers
# -----------------------------
def load_chunks(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        j = json.load(f)
    chunks = j.get("chunks", [])
    print(f"[+] Loaded {len(chunks)} chunks from {path}")
    return chunks

def load_embeddings(path: str) -> np.ndarray:
    emb = np.load(path)
    print(f"[+] Loaded embeddings shape: {emb.shape} from {path}")
    return emb

def build_or_load_faiss(emb: np.ndarray, index_path: str):
    os.makedirs(os.path.dirname(index_path) or ".", exist_ok=True)
    if os.path.exists(index_path):
        print(f"[+] Loading FAISS index from {index_path}")
        return faiss.read_index(index_path)
    print("[*] Building FAISS index...")
    emb_copy = emb.copy()
    faiss.normalize_L2(emb_copy)
    dim = emb_copy.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(emb_copy)
    faiss.write_index(index, index_path)
    print(f"[✓] Saved FAISS index -> {index_path}")
    return index

# -----------------------------
# Gemini client wrappers
# -----------------------------
def init_gemini(api_key: str):
    if genai is None:
        raise RuntimeError("google.generativeai library not installed. pip install google-generativeai")
    genai.configure(api_key=api_key)
    print("[✓] Gemini configured")

def call_gemini(prompt: str, model: str="gemini-2.5-flash", max_output_tokens: int = 1024, temperature: float = 0.0) -> str:
    try:
        model_obj = genai.GenerativeModel(model)
        resp = model_obj.generate_content(prompt)
        if hasattr(resp, "text") and resp.text:
            return resp.text
        return str(resp)
    except Exception:
        out = genai.generate(model=model, input=prompt, max_output_tokens=max_output_tokens, temperature=temperature)
        if isinstance(out, dict):
            cand = out.get("candidates") or out.get("output") or []
            if isinstance(cand, list) and cand:
                first = cand[0]
                if isinstance(first, dict) and "content" in first:
                    return first["content"]
                return str(first)
        return str(out)

# -----------------------------
# Prompts
# -----------------------------
OUTLINE_PROMPT = """
You are a document analysis assistant. I will provide short chunk summaries (one per line).
Produce a JSON object with key "outline" whose value is an ordered list (6-12 nodes).
Each node must be {{ "title":"<6 words max>", "summary":"1-2 concise sentences with key facts/numbers (if present)" }}.
Return ONLY valid JSON.
CHUNK_SUMMARIES:
\"\"\"{chunk_summaries}\"\"\"
"""


CHUNK_SUMMARY_PROMPT = """
You are a concise summarizer. Produce a 1-2 sentence summary (plain text) of the input CHUNK_TEXT.
Focus on the main point and any numbers or concrete facts. Return only the short summary.
CHUNK_TEXT:
\"\"\"{chunk_text}\"\"\"
"""

SEGMENT_PROMPT_TEMPLATE = """
You are a podcast scriptwriter for a two-host show:
- Rohan [calm] (analytical)
- Raman [curious] (reactive)

Input:
OUTLINE_NODE_TITLE:
\"\"\"{title}\"\"\"

OUTLINE_NODE_SUMMARY:
\"\"\"{summary}\"\"\"

CHUNK_TEXTS (grounding material):
\"\"\"{chunk_texts}\"\"\"

CONTEXT (previous segment snippets; optional):
\"\"\"{context}\"\"\"

Task:
Produce a short, natural-sounding podcast segment that:
- Starts with a title line: === Segment: {title} ===
- Uses alternating lines "Rohan [calm]: ..." and "Raman [curious]: ..."
- Each turn: 1-3 sentences. Total segment length ~80-220 words.
- Open with a quick hook, explain the key points from OUTLINE_NODE_SUMMARY using CHUNK_TEXTS to ground factual details, and end with a one-line transition to the next segment.
- Avoid inline citations; paraphrase facts.
- Return ONLY the script text (no JSON).
"""

# -----------------------------
# Utilities: text handling / parsing
# -----------------------------
def short_heading_from_text(text: str, max_words=6) -> str:
    if not text: return "Section"
    s = re.split(r'[\.\n]', text.strip())[0]
    words = re.sub(r'\s+', ' ', s).strip().split()
    return " ".join(words[:max_words]).strip().title()

def sanitize_script_block(text: str) -> List[Tuple[str, str]]:
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if not lines: return []
    parsed = []
    # allow optional title as first line
    idx = 0
    if re.match(r'^===\s*Segment\s*:', lines[0], re.I):
        parsed.append(("__title__", lines[0]))
        idx = 1
    for l in lines[idx:]:
        m = re.match(r'^(Rohan|Raman)\s*(\[[^\]]+\])?\s*:\s*(.*)$', l)
        if m:
            speaker = m.group(1)
            tone = m.group(2) or ""
            text = m.group(3).strip()
            parsed.append((speaker + ((" " + tone) if tone else ""), text))
        else:
            # continuation of previous speaker or Raman fallback
            if parsed and parsed[-1][0] != "__title__":
                prev = parsed[-1][0]
                parsed[-1] = (prev, parsed[-1][1] + " " + l)
            else:
                parsed.append(("Raman [curious]", l))
    return parsed

# -----------------------------
# Outline-first pipeline functions
# -----------------------------
def summarize_chunks_with_gemini(chunks: List[dict], model: str, api_key: str, max_chars=600) -> List[str]:
    summaries = []
    print("[*] Summarizing each chunk with Gemini (this may take time/cost)...")
    for c in tqdm(chunks):
        txt = c.get("text", "").strip()
        if not txt:
            summaries.append("")
            continue
        prompt = CHUNK_SUMMARY_PROMPT.format(chunk_text=(txt[:max_chars] + ("..." if len(txt) > max_chars else "")))
        try:
            out = call_gemini(prompt, model=model, max_output_tokens=140, temperature=0.0)
            # sanitize single-line
            out_line = " ".join(out.splitlines())[:400].strip()
            summaries.append(out_line)
        except Exception as e:
            print("[!] Chunk summary failed:", e)
            summaries.append(txt[:320])
    return summaries

def create_document_outline(chunk_summaries: List[str], model: str, api_key: str, max_nodes:int=10) -> List[Dict]:
    joined = "\n".join([s for s in chunk_summaries if s])
    prompt = OUTLINE_PROMPT.format(chunk_summaries=joined)
    out = call_gemini(prompt, model=model, max_output_tokens=600, temperature=0.0)
    # try parse JSON robustly
    try:
        j = json.loads(out)
        if isinstance(j, dict) and "outline" in j and isinstance(j["outline"], list):
            outline = j["outline"]
            return outline[:max_nodes]
        if isinstance(j, list):
            return j[:max_nodes]
    except Exception:
        # extract first JSON array substring
        m = re.search(r'(\[.*\])', out, re.S)
        if m:
            try:
                arr = json.loads(m.group(1))
                return arr[:max_nodes]
            except Exception:
                pass
    # fallback: create simple nodes from summaries
    nodes = []
    for i, s in enumerate(chunk_summaries[:max_nodes]):
        title = short_heading_from_text(s)
        nodes.append({"title": title, "summary": s[:240]})
    return nodes

def retrieve_topk_chunks_for_query(query: str, embedder: SentenceTransformer, faiss_index, chunk_texts: List[str], top_k:int=4) -> List[Tuple[int,str]]:
    q_emb = embedder.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(q_emb)
    D, I = faiss_index.search(q_emb, top_k)
    results = []
    for idx in I[0]:
        if idx < len(chunk_texts):
            results.append((int(idx), chunk_texts[int(idx)]))
    return results

def generate_segments_from_outline(chunks: List[dict], embeddings: np.ndarray, model: str, api_key: str,
                                   outline: List[Dict], embedder: SentenceTransformer, faiss_index,
                                   top_k:int=4, context_lines:int=6) -> Tuple[List[Dict], List[str]]:
    chunk_texts = [c.get("text","") for c in chunks]
    segments = []
    episode_lines = []
    prev_context = ""  # keep small context from previous segment texts

    # episode intro
    episode_lines.append("-- MUSIC: intro 3s --")
    episode_lines.append("Rohan [calm]: Hello — welcome to our short exploration. Today we'll walk through the paper in a friendly, conversational way.")
    episode_lines.append("Raman [curious]: Hi! I’m excited to learn — let’s get started.")

    for node in outline:
        title = node.get("title", "Untitled")
        summary = node.get("summary", "")
        # retrieve top-k grounding chunks
        top_chunks = retrieve_topk_chunks_for_query(summary, embedder, faiss_index, chunk_texts, top_k=top_k)
        chunk_concat = "\n\n".join([t[1] for t in top_chunks])
        # build prompt
        prompt = SEGMENT_PROMPT_TEMPLATE.format(title=title, summary=summary, chunk_texts=chunk_concat, context=prev_context)
        try:
            raw = call_gemini(prompt, model=model, max_output_tokens=800, temperature=0.1)
        except Exception as e:
            print(f"[!] Gemini generation failed for node '{title}': {e}")
            raw = f"=== Segment: {title} ===\nRohan [calm]: Brief summary unavailable.\nRaman [curious]: Sorry — couldn't fetch details."

        parsed = sanitize_script_block(raw)
        if not parsed or parsed[0][0] != "__title__":
            parsed.insert(0, ("__title__", f"=== Segment: {title} ==="))

        # build lines and collect provenance indices
        lines_struct = []
        provenance = []
        for speaker_label, text in parsed:
            if speaker_label == "__title__":
                continue
            # speaker_label may include tone
            m = re.match(r'^(Rohan|Raman)(?:\s*(\[[^\]]+\]))?', speaker_label)
            speaker = m.group(1) if m else "Raman"
            tone = (m.group(2).strip("[]") if m and m.group(2) else None)
            lines_struct.append({"speaker": speaker, "tone": tone, "text": text})
            episode_lines.append(f"{speaker} [{tone if tone else ''}]: {text}")
        # provenance: extract chunk indices used
        provenance = [idx for idx, _ in top_chunks]
        segments.append({
            "segment_title": parsed[0][1] if parsed and parsed[0][0]=="__title__" else f"=== Segment: {title} ===",
            "title": title,
            "summary": summary,
            "lines": lines_struct,
            "source_chunks": provenance
        })
        # update context: last few lines text joined
        last_texts = " ".join([ln["text"] for ln in lines_struct[-context_lines:]])
        prev_context = (prev_context + "\n\n" + last_texts)[-2000:]  # keep it bounded

    # episode outro
    episode_lines.append("Rohan [calm]: That wraps up our exploration. Thanks for listening.")
    episode_lines.append("Raman [curious]: See you in the next episode — bring another paper!")
    episode_lines.append("-- MUSIC: outro 4s --")
    return segments, episode_lines

# -----------------------------
# Main
# -----------------------------
def run_pipeline(chunks_path: str, embeddings_path: str, out_path: str, model: str, api_key: str,
                 sample:int=None, max_nodes:int=8, top_k:int=4, summarize_chunks:bool=False):
    t0 = time.time()
    chunks = load_chunks(chunks_path)
    embeddings = load_embeddings(embeddings_path)
    chunk_texts = [c.get("text","") for c in chunks]
    faiss_index = build_or_load_faiss(embeddings, index_path="out/faiss_outline.index")

    if sample:
        chunks = chunks[:sample]
        chunk_texts = chunk_texts[:sample]
        print(f"[!] SAMPLE mode: using first {sample} chunks")

    # init gemini
    if not api_key:
        raise RuntimeError("Please set GEMINI_API_KEY or GOOGLE_API_KEY environment variable")
    init_gemini(api_key)

    embedder = SentenceTransformer("intfloat/e5-large-v2")

    # 1) optional: summarize chunks
    if summarize_chunks:
        chunk_summaries = summarize_chunks_with_gemini(chunks, model, api_key)
    else:
        # fallback: use first 300 chars of each chunk as a "summary"
        chunk_summaries = [ (c.get("text","").replace("\n"," ").strip()[:300]).rsplit(' ',1)[0] for c in chunks ]

    # 2) create outline
    print("[*] Creating document outline...")
    outline = create_document_outline(chunk_summaries=chunk_summaries, model=model, api_key=api_key, max_nodes=max_nodes)

    # 3) generate segments guided by outline
    print("[*] Generating podcast segments from outline...")
    segments, episode_lines = generate_segments_from_outline(chunks=chunks, embeddings=embeddings, model=model, api_key=api_key,
                                                             outline=outline, embedder=embedder, faiss_index=faiss_index, top_k=top_k)

    # build result & write outputs
    result = {
        "title": "Dual-host podcast (outline-first)",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": model,
        "outline": outline,
        "segments": segments,
        "episode_lines_for_tts": episode_lines,
        "meta": {"num_segments": len(segments), "num_chunks": len(chunks), "duration_seconds": time.time() - t0}
    }

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    txt_out = os.path.splitext(out_path)[0] + ".txt"
    md_out = os.path.splitext(out_path)[0] + ".md"

    # write TTS-ready text: remove visual title markers (we'll instead speak a spoken short title)
    with open(txt_out, "w", encoding="utf-8") as f:
        for l in episode_lines:
            # if it's a visual marker like "-- MUSIC..." keep it
            if l.startswith("-- MUSIC"):
                f.write(l + "\n")
                continue
            # optionally shorten speaker tone bracket for TTS
            f.write(l + "\n")

    # write markdown
    with open(md_out, "w", encoding="utf-8") as f:
        f.write("# Auto-generated dual-host podcast (outline-first)\n\n")
        f.write("## Outline\n\n")
        for i,node in enumerate(outline, start=1):
            f.write(f"{i}. **{node.get('title')}** — {node.get('summary')}\n\n")
        f.write("---\n\n")
        for seg in segments:
            f.write(f"{seg['segment_title']}\n\n")
            for ln in seg['lines']:
                tone = f" [{ln['tone']}]" if ln.get("tone") else ""
                f.write(f"{ln['speaker']}{tone}: {ln['text']}\n")
            f.write("\n---\n\n")

    print("Saved:")
    print(" - JSON ->", out_path)
    print(" - TXT  ->", txt_out)
    print(" - MD   ->", md_out)
    return result

# -----------------------------
# CLI
# -----------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="summarizer_gemini_dualpodcast_outline.py")
    parser.add_argument("--chunks", required=True)
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--out", default="out/gemini_dual_podcast_outline.json")
    parser.add_argument("--model", default="gemini-2.5-flash")
    parser.add_argument("--sample", type=int, default=None)
    parser.add_argument("--max-nodes", type=int, default=8, help="Max outline nodes / podcast segments")
    parser.add_argument("--top-k", type=int, default=4, help="Top-K chunks to pass to segment prompt")
    parser.add_argument("--summarize-chunks", action="store_true", help="Let Gemini pre-summarize each chunk (higher quality, more cost)")
    args = parser.parse_args()

    API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    try:
        run_pipeline(chunks_path=args.chunks, embeddings_path=args.embeddings, out_path=args.out,
                     model=args.model, api_key=API_KEY, sample=args.sample, max_nodes=args.max_nodes,
                     top_k=args.top_k, summarize_chunks=args.summarize_chunks)
    except Exception as e:
        print("ERROR:", e)
        raise
