#!/usr/bin/env python3
"""
summarizer_gemini_inlinecit.py

- Uses Gemini 2.5 Flash to produce hierarchical summaries.
- Groups chunks by 'hybrid_index' (sections).
- Heuristically extracts section headings from first chunk text.
- Produces section summaries and final summary with INLINE citation numbers: [1], [2,3]
- Exports a `citations_index` mapping number -> {chunk_idx, preview, section_id}
- Uses LanceDB if available; otherwise FAISS fallback based on embeddings.npy

Usage:
    export GOOGLE_API_KEY="..."
    python summarizer_gemini_inlinecit.py --chunks chunks_e5_compatible.json --embeddings out/embeddings.npy --out out/gemini_inline_summary.json
"""

import os
import json
import argparse
import time
import re
from collections import defaultdict, OrderedDict
from typing import List

import numpy as np
from tqdm import tqdm

# retrieval libs
import faiss
import lancedb

# embeddings for citation mapping
from sentence_transformers import SentenceTransformer

# Gemini client
try:
    import google.generativeai as genai
except Exception:
    genai = None

# -----------------------------
# Helpers: load data / index
# -----------------------------
def load_chunks(path: str):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    chunks = data.get("chunks", [])
    print(f"[+] Loaded {len(chunks)} chunks from {path}")
    return chunks

def load_embeddings(path: str):
    emb = np.load(path)
    print(f"[+] Loaded embeddings shape: {emb.shape} from {path}")
    return emb

def try_lancedb(db_path="embeddings/lance_store"):
    if os.path.exists(db_path):
        try:
            db = lancedb.connect(db_path)
            table = db.open_table("embeddings")
            print(f"[✓] Connected to LanceDB at {db_path}")
            return table
        except Exception as e:
            print(f"[!] LanceDB connection failed: {e}")
    return None

def build_faiss_index(embeddings: np.ndarray, index_path="out/faiss_index.index"):
    os.makedirs(os.path.dirname(index_path), exist_ok=True)
    if os.path.exists(index_path):
        print(f"[+] Loading existing FAISS index from {index_path}")
        return faiss.read_index(index_path)
    print("[*] Building FAISS index fallback...")
    dim = embeddings.shape[1]
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    faiss.write_index(index, index_path)
    print(f"[✓] Saved FAISS index -> {index_path}")
    return index

# -----------------------------
# Group chunks into sections
# -----------------------------
def group_chunks_by_section(chunks: List[dict]):
    groups = defaultdict(list)
    for idx, c in enumerate(chunks):
        sec = c.get("hybrid_index")
        if sec is None:
            sec = 0
        groups[int(sec)].append(idx)
    sections = [(sec, groups[sec]) for sec in sorted(groups.keys())]
    print(f"[+] Found {len(sections)} sections (hybrid_index groups).")
    return sections

# -----------------------------
# Heading extraction heuristics
# -----------------------------
def extract_heading_from_chunk(text: str):
    # Try: first 3 lines; look for UPPERCASE headings or lines like "1. INTRODUCTION" or "Introduction"
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    candidates = lines[:6]
    for line in candidates:
        # 1) UPPERCASE short phrase
        if re.match(r'^[A-Z0-9\-\s]{4,100}$', line) and len(line) < 80:
            return line.title()
        # 2) starts with digits + dot + word (e.g., "1. INTRODUCTION" or "3.1 Method")
        m = re.match(r'^\d+(\.\d+)?\s*[\.\-\:]*\s*(.+)', line)
        if m:
            return m.group(2).strip().title()
        # 3) line contains common section keywords
        if re.search(r'\b(introduction|methodology|method|results|discussion|conclusion|future scope|challenges|case study|abstract)\b', line, re.I):
            return line.strip().title()
    # fallback: first sentence (short)
    sent = re.split(r'(?<=[\.\:\n])\s+', text.strip(), maxsplit=1)[0]
    heading = sent.strip()
    if len(heading) > 60:
        heading = heading[:60].rsplit(' ',1)[0] + "..."
    return heading.title()

# -----------------------------
# Gemini helpers & prompt
# -----------------------------
def init_gemini(api_key: str):
    if genai is None:
        raise RuntimeError("google.generativeai library not installed. pip install google-generativeai")
    genai.configure(api_key=api_key)
    print("[✓] Gemini client configured")

def call_gemini(model: str, prompt: str, max_output_tokens: int = 512, temperature: float = 0.0):
    try:
        model_obj = genai.GenerativeModel(model)
        resp = model_obj.generate_content(prompt)
        if hasattr(resp, "text") and resp.text:
            return resp.text
        # fallback: stringify
        return str(resp)
    except Exception:
        try:
            out = genai.generate(model=model, input=prompt, max_output_tokens=max_output_tokens, temperature=temperature)
            # Common SDK shapes
            if isinstance(out, dict):
                cand = out.get("candidates") or out.get("output") or []
                if isinstance(cand, list) and len(cand) > 0:
                    first = cand[0]
                    if isinstance(first, dict) and "content" in first:
                        # older SDK style
                        return first["content"]
                    return str(first)
            return str(out)
        except Exception as e:
            raise RuntimeError(f"Gemini API call failed: {e}")

# -----------------------------
# Prompts
# -----------------------------
SECTION_PROMPT = (
    "You are a concise, factual scientific summarizer.\n"
    "Given the SECTION TEXT, produce JSON with keys:\n"
    "  - section_summary: 2-4 sentence concise summary (focus on claims and methods)\n"
    "  - key_bullets: array of up to 4 short bullets (phrases)\n"
    "Return ONLY valid JSON.\n\n"
    "SECTION TEXT:\n\"\"\"\n{section_text}\n\"\"\"\n"
)

FINAL_PROMPT = (
    "You are an expert summarizer. Given the SECTION SUMMARIES below, produce a JSON with:\n"
    " - title: a one-line title\n"
    " - final_summary: 3-6 sentences integrating all sections\n"
    " - highlights: array of 4-6 short highlight sentences\n"
    " - key_findings: array of up to 5 numbered findings\n    - recommendations: array of up to 4 actionable recommendations\nReturn ONLY valid JSON.\n\n"
    "SECTION SUMMARIES:\n{sections_text}\n"
)

# -----------------------------
# Citation mapping
# -----------------------------
def map_sentences_to_chunks(sentences: List[str], embedder: SentenceTransformer, faiss_index, chunks_texts, lancedb_table=None, top_k=2, embeddings=None):
    results = []
    for s in sentences:
        q_emb = embedder.encode([s], convert_to_numpy=True)
        if lancedb_table:
            try:
                hits = lancedb_table.search(q_emb[0]).limit(top_k).to_list()
                mapped = []
                for h in hits:
                    # try to find a numeric chunk index in record
                    idx = h.get("chunk_idx") if isinstance(h, dict) else None
                    mapped.append({"idx": idx, "preview": h.get("text", "")[:220] if isinstance(h, dict) else str(h)[:220]})
            except Exception:
                mapped = []
        else:
            faiss.normalize_L2(q_emb)
            D, I = faiss_index.search(q_emb, top_k)
            mapped = []
            for idx in I[0]:
                if idx < len(chunks_texts):
                    mapped.append({"idx": int(idx), "preview": chunks_texts[int(idx)][:220]})
        results.append(mapped)
    return results

# -----------------------------
# Insert inline citation numbers
# -----------------------------
def insert_inline_numbers_for_sentences(sentences: List[str], mapped_lists: List[List[dict]], global_index: OrderedDict):
    """
    mapped_lists: list (per sentence) of mapped dicts with 'idx' and 'preview'.
    global_index: OrderedDict mapping chunk_idx -> citation_number (will be filled if missing)
    Returns:
      - list of sentences with appended inline citation numbers (e.g., "Sentence text [1,2]")
      - updated global_index (chunk_idx -> number)
    """
    output_sentences = []
    for i, s in enumerate(sentences):
        mapped = mapped_lists[i]
        nums = []
        for m in mapped:
            if m.get("idx") is None:
                # we can't number this (lance hit without idx); skip numbering but still include preview in metadata
                continue
            chunk_idx = int(m["idx"])
            if chunk_idx not in global_index:
                global_index[chunk_idx] = len(global_index) + 1  # assign next number
            nums.append(global_index[chunk_idx])
        if nums:
            nums_sorted = sorted(set(nums))
            s_out = f"{s} [{'{}'.format(','.join(str(n) for n in nums_sorted))}]"
        else:
            s_out = s
        output_sentences.append(s_out)
    return output_sentences, global_index

# -----------------------------
# Main pipeline
# -----------------------------
def run_pipeline(chunks_path: str, embeddings_path: str, out_path: str, gemini_model: str, api_key: str = None):
    t0 = time.time()

    chunks = load_chunks(chunks_path)
    embeddings = load_embeddings(embeddings_path)
    chunk_texts = [c["text"] for c in chunks]

    # retrieval backend
    ltable = try_lancedb("embeddings/lance_store")
    faiss_index = None
    if ltable is None:
        faiss_index = build_faiss_index(embeddings)

    # group sections
    sections = group_chunks_by_section(chunks)

    # init gemini
    if api_key is None:
        raise RuntimeError("Please set GOOGLE_API_KEY env var")
    init_gemini(api_key)

    # embedder for mapping
    embedder = SentenceTransformer("intfloat/e5-large-v2")

    # produce section-level summaries
    section_results = []
    print("\n[*] Summarizing sections with Gemini 2.5 Flash...\n")
    for sec_id, idxs in tqdm(sections):
        first_chunk_text = chunk_texts[idxs[0]]
        heading = extract_heading_from_chunk(first_chunk_text)
        section_text = "\n\n".join([chunk_texts[i] for i in idxs])
        # truncate extremely long sections (Gemini handles large but keep prompt reasonable)
        max_chars = 120000
        if len(section_text) > max_chars:
            section_text = section_text[:max_chars] + "\n\n...(truncated)"
        prompt = SECTION_PROMPT.format(section_text=section_text)
        raw = call_gemini(gemini_model, prompt, max_output_tokens=1024)
        # try parse JSON
        try:
            parsed = json.loads(raw)
            summary = parsed.get("section_summary", "").strip()
            bullets = parsed.get("key_bullets", []) or []
        except Exception:
            summary = raw.strip().replace("\n", " ")
            bullets = []
        # Map citations for section summary sentences
        s_sentences = [s.strip() for s in re.split(r'(?<=[\.\?\!])\s+', summary) if s.strip()]
        mapped = map_sentences_to_chunks(s_sentences, embedder, faiss_index, chunk_texts, ltable, top_k=2, embeddings=embeddings)
        section_results.append({
            "section_id": int(sec_id),
            "heading": heading,
            "chunk_indices": idxs,
            "summary_sentences": s_sentences,
            "summary_mapped": mapped,
            "bullets": bullets
        })

    # Build sections_text for final prompt (use section headings + summary)
    sections_text_for_final = "\n\n".join([f"Section {s['section_id']} ({s['heading']}): { ' '.join(s['summary_sentences']) }" for s in section_results])
    final_prompt = FINAL_PROMPT.format(sections_text=sections_text_for_final)
    final_raw = call_gemini(gemini_model, final_prompt, max_output_tokens=1024)
    try:
        final_parsed = json.loads(final_raw)
        title = final_parsed.get("title", "")
        final_summary = final_parsed.get("final_summary", "").strip() or final_parsed.get("summary", "").strip()
        highlights = final_parsed.get("highlights", []) or []
        key_findings = final_parsed.get("key_findings", []) or []
        recommendations = final_parsed.get("recommendations", []) or []
    except Exception:
        # fallback: treat whole raw as final_summary
        title = ""
        final_summary = final_raw.strip().replace("\n", " ")
        highlights = []
        key_findings = []
        recommendations = []

    # Map final summary sentences to chunks
    final_sentences = [s.strip() for s in re.split(r'(?<=[\.\?\!])\s+', final_summary) if s.strip()]
    final_mapped = map_sentences_to_chunks(final_sentences, embedder, faiss_index, chunk_texts, ltable, top_k=2, embeddings=embeddings)

    # Now assign global inline numbers and produce inline text for sections and final
    global_index = OrderedDict()  # chunk_idx -> number

    # Process section-level inline citations (update global_index)
    for sec in section_results:
        s_sents = sec["summary_sentences"]
        mapped = sec["summary_mapped"]
        s_with_nums, global_index = insert_inline_numbers_for_sentences(s_sents, mapped, global_index)
        sec["summary_with_inline_citations"] = s_with_nums

        # bullets: map bullet sentences if any (optional)
        if sec.get("bullets"):
            b_mapped = map_sentences_to_chunks(sec["bullets"], embedder, faiss_index, chunk_texts, ltable, top_k=2, embeddings=embeddings)
            b_with_nums, global_index = insert_inline_numbers_for_sentences(sec["bullets"], b_mapped, global_index)
            sec["bullets_with_inline_citations"] = b_with_nums

    # Process final summary inline citations
    final_with_nums, global_index = insert_inline_numbers_for_sentences(final_sentences, final_mapped, global_index)
    final_summary_with_inline = " ".join(final_with_nums)

    # Build citations index: number -> metadata
    citations_index = {}
    for chunk_idx, num in global_index.items():
        citations_index[num] = {
            "chunk_idx": int(chunk_idx),
            "preview": chunk_texts[int(chunk_idx)][:400],
            # find section id for that chunk
            "section_id": next((sec_id for sec_id, idxs in sections if int(chunk_idx) in idxs), None)
        }

    # Final result
    result = {
        "title": title,
        "final_summary": final_summary_with_inline,
        "highlights": highlights,
        "key_findings": key_findings,
        "recommendations": recommendations,
        "sections": [
            {
                "section_id": s["section_id"],
                "heading": s["heading"],
                "chunk_indices": s["chunk_indices"],
                "summary_with_inline_citations": s["summary_with_inline_citations"],
                "bullets_with_inline_citations": s.get("bullets_with_inline_citations", [])
            } for s in section_results
        ],
        "citations_index": citations_index,
        "meta": {
            "chunks": len(chunks),
            "sections": len(section_results),
            "embedding_dim": embeddings.shape[1],
            "duration_seconds": time.time() - t0
        }
    }

    # Save
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    # CLI print (concise)
    print("\n" + "="*80)
    print("🧠 FINAL SUMMARY (with inline citation numbers)")
    print("="*80)
    print(result["final_summary"])
    print("\n" + "="*80)
    print("📄 SECTIONS")
    print("="*80)
    for s in result["sections"]:
        print(f"\n-- {s['heading']} (Section {s['section_id']}) --")
        for sent in s["summary_with_inline_citations"]:
            print("  " + sent)
        if s["bullets_with_inline_citations"]:
            print("  • " + "\n  • ".join(s["bullets_with_inline_citations"]))
    print("\n" + "="*80)
    print("🔗 CITATIONS INDEX (number -> chunk preview)")
    print("="*80)
    for num in sorted(result["citations_index"].keys()):
        c = result["citations_index"][num]
        print(f"[{num}] chunk {c['chunk_idx']} (section {c['section_id']}): {c['preview'][:180]}...")
    print("\nSaved JSON to:", out_path)
    print("="*80)
    return result

# -----------------------------
# CLI
# -----------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", required=True, help="Path to chunks JSON (chunks_e5_compatible.json)")
    parser.add_argument("--embeddings", required=True, help="Path to embeddings .npy")
    parser.add_argument("--out", default="out/gemini_inline_summary.json", help="Path to output JSON")
    parser.add_argument("--model", default="gemini-2.5-flash", help="Gemini model name")
    args = parser.parse_args()

    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")

    try:
        run_pipeline(args.chunks, args.embeddings, args.out, args.model, api_key=api_key)
    except Exception as e:
        print("ERROR:", e)
        raise
