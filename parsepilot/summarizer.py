#!/usr/bin/env python3
"""
ParsePilot Summarizer (Gemini Inline Citations)

Reads inputs from:
  data/users/<user_id>/sessions/<session_id>/work/
    - chunks_e5_compatible.json   (or fallbacks)
    - embeddings.npy              (or fallbacks)
    - overview.json (optional)
  and writes:
    - summary.json
    - summary.md
    - appends to log.txt
"""

import os
import sys
import json
import argparse
import time
import re
from pathlib import Path
from collections import defaultdict, OrderedDict
from typing import List

import numpy as np
from tqdm import tqdm

import faiss
import lancedb
from sentence_transformers import SentenceTransformer

try:
    import google.generativeai as genai
except Exception:
    genai = None

# --- Make console output safe on Windows (avoid Unicode errors) ---
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


# -------------------------------------------------------------------
#  Helpers: path resolution with sane fallbacks
# -------------------------------------------------------------------
def find_file_with_fallbacks(work: Path, primary: str, fallback_patterns: list[str]) -> Path:
    """
    Look for a file in work/ using a primary filename and fallback glob patterns.
    Returns an absolute Path or raises FileNotFoundError with details.
    """
    primary_path = work / primary
    if primary_path.exists():
        return primary_path.resolve()

    # try fallbacks
    for pat in fallback_patterns:
        for p in work.glob(pat):
            if p.is_file():
                return p.resolve()

    raise FileNotFoundError(
        f"Required file not found. Looked for '{primary}' and fallbacks {fallback_patterns} under {work}"
    )


# -------------------------------------------------------------------
#  Helpers: load data / index
# -------------------------------------------------------------------
def load_chunks(path: str):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    chunks = data.get("chunks", [])
    print(f"[INFO] Loaded {len(chunks)} chunks from {path}")
    return chunks


def load_embeddings(path: str):
    emb = np.load(path)
    print(f"[INFO] Loaded embeddings shape: {emb.shape} from {path}")
    return emb


def try_lancedb(db_path="embeddings/lance_store"):
    if os.path.exists(db_path):
        try:
            db = lancedb.connect(db_path)
            table = db.open_table("embeddings")
            print(f"[INFO] Connected to LanceDB at {db_path}")
            return table
        except Exception as e:
            print(f"[WARN] LanceDB connection failed: {e}")
    return None


def build_faiss_index(embeddings: np.ndarray, index_path="out/faiss_index.index"):
    os.makedirs(os.path.dirname(index_path), exist_ok=True)
    if os.path.exists(index_path):
        print(f"[INFO] Loading existing FAISS index from {index_path}")
        return faiss.read_index(index_path)
    print("[INFO] Building FAISS index fallback...")
    dim = embeddings.shape[1]
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    faiss.write_index(index, index_path)
    print(f"[INFO] Saved FAISS index -> {index_path}")
    return index


# -------------------------------------------------------------------
#  Section grouping + heading extraction
# -------------------------------------------------------------------
def group_chunks_by_section(chunks: List[dict]):
    groups = defaultdict(list)
    for idx, c in enumerate(chunks):
        sec = c.get("hybrid_index") or 0
        groups[int(sec)].append(idx)
    sections = [(sec, groups[sec]) for sec in sorted(groups.keys())]
    print(f"[INFO] Found {len(sections)} sections (hybrid_index groups).")
    return sections


def extract_heading_from_chunk(text: str):
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    candidates = lines[:6]
    for line in candidates:
        if re.match(r"^[A-Z0-9\-\s]{4,100}$", line) and len(line) < 80:
            return line.title()
        m = re.match(r"^\d+(\.\d+)?\s*[\.\-\:]*\s*(.+)", line)
        if m:
            return m.group(2).strip().title()
        if re.search(
            r"\b(introduction|methodology|method|results|discussion|conclusion|future scope|challenges|case study|abstract)\b",
            line,
            re.I,
        ):
            return line.strip().title()
    sent = re.split(r"(?<=[\.\:\n])\s+", text.strip(), maxsplit=1)[0]
    heading = sent.strip()
    if len(heading) > 60:
        heading = heading[:60].rsplit(" ", 1)[0] + "..."
    return heading.title()


# -------------------------------------------------------------------
#  Gemini setup and call
# -------------------------------------------------------------------
def init_gemini(api_key: str):
    if genai is None:
        raise RuntimeError("google.generativeai not installed. pip install google-generativeai")
    genai.configure(api_key=api_key)
    print("[INFO] Gemini client configured")


def call_gemini(model: str, prompt: str, max_output_tokens: int = 1024, temperature: float = 0.0):
    try:
        model_obj = genai.GenerativeModel(model)
        resp = model_obj.generate_content(prompt)
        if hasattr(resp, "text") and resp.text:
            return resp.text
        return str(resp)
    except Exception as e:
        raise RuntimeError(f"Gemini API call failed: {e}")


# -------------------------------------------------------------------
#  Prompts
# -------------------------------------------------------------------
SECTION_PROMPT = """You are an expert technical summarizer for scientific papers.

Task: Given the SECTION TEXT, produce a detailed section writeup in Markdown. Requirements:
- Start with a short heading line using `### ` (6 words max).
- Provide a 2–4 sentence paragraph summarizing the section.
- Use **bold** for key terms.
- Include numbered lists where appropriate.
- Return ONLY valid Markdown (no commentary).

SECTION TEXT:
\"\"\"{section_text}\"\"\""""

FINAL_PROMPT = """You are an expert summarizer. Combine all section summaries below into a cohesive Markdown report with:
- Opening paragraph stating the paper’s purpose.
- Each section titled `### Title` followed by concise paragraphs.
- Case study (if any), Challenges, and Future Scope sections.
- Use **bold** for key ideas and keep factual tone.

SECTION SUMMARIES:
\"\"\"{sections_text}\"\"\""""


# -------------------------------------------------------------------
#  Citation helpers (same as original)
# -------------------------------------------------------------------
def map_sentences_to_chunks(sentences, embedder, faiss_index, chunks_texts, lancedb_table=None, top_k=2, embeddings=None):
    results = []
    for s in sentences:
        q_emb = embedder.encode([s], convert_to_numpy=True)
        if lancedb_table:
            try:
                hits = lancedb_table.search(q_emb[0]).limit(top_k).to_list()
                mapped = [{"idx": h.get("chunk_idx"), "preview": h.get("text", "")[:220]} for h in hits]
            except Exception:
                mapped = []
        else:
            faiss.normalize_L2(q_emb)
            D, I = faiss_index.search(q_emb, top_k)
            mapped = [{"idx": int(idx), "preview": chunks_texts[int(idx)][:220]} for idx in I[0] if idx < len(chunks_texts)]
        results.append(mapped)
    return results


def split_markdown_into_blocks(md_text: str):
    lines = md_text.splitlines()
    blocks, buf, btype = [], [], None

    def flush():
        nonlocal buf, btype
        if buf:
            blocks.append((btype or "other", "\n".join(buf)))
            buf.clear()

    for line in lines:
        if re.match(r"^\s*#{1,6}\s+", line):
            flush()
            blocks.append(("header", line))
            btype = None
        elif re.match(r"^\s*[-\*\+]\s+", line):
            if btype != "ulist":
                flush()
                btype = "ulist"
            buf.append(line)
        elif re.match(r"^\s*\d+\.\s+", line):
            if btype != "olist":
                flush()
                btype = "olist"
            buf.append(line)
        elif line.strip() == "":
            flush()
            btype = None
        else:
            if btype != "paragraph":
                flush()
                btype = "paragraph"
            buf.append(line)
    flush()
    return blocks


def insert_inline_numbers_for_sentences(sentences, mapped_lists, global_index):
    output_sentences = []
    for i, s in enumerate(sentences):
        mapped = mapped_lists[i]
        nums = []
        for m in mapped:
            if m.get("idx") is None:
                continue
            chunk_idx = int(m["idx"])
            if chunk_idx not in global_index:
                global_index[chunk_idx] = len(global_index) + 1
            nums.append(global_index[chunk_idx])
        if nums:
            nums_sorted = sorted(set(nums))
            s_out = f"{s} [{','.join(map(str, nums_sorted))}]"
        else:
            s_out = s
        output_sentences.append(s_out)
    return output_sentences, global_index


def insert_citations_into_markdown(md_text, embedder, faiss_index, chunks_texts, lancedb_table=None, embeddings=None):
    blocks = split_markdown_into_blocks(md_text)
    global_index = OrderedDict()
    out_blocks = []

    for btype, content in blocks:
        if btype == "header":
            out_blocks.append(content)
            continue
        if btype == "paragraph":
            sentences = [s.strip() for s in re.split(r"(?<=[\.\?\!])\s+", content) if s.strip()]
            mapped = map_sentences_to_chunks(sentences, embedder, faiss_index, chunks_texts, lancedb_table)
            sentences_with_nums, global_index = insert_inline_numbers_for_sentences(sentences, mapped, global_index)
            out_blocks.append(" ".join(sentences_with_nums))
        else:
            out_blocks.append(content)

    return "\n\n".join(out_blocks), global_index


# -------------------------------------------------------------------
#  Main pipeline
# -------------------------------------------------------------------
def run_pipeline(chunks_path: str, embeddings_path: str, out_path: str, gemini_model: str, api_key: str = None):
    t0 = time.time()

    chunks = load_chunks(chunks_path)
    embeddings = load_embeddings(embeddings_path)
    chunk_texts = [c["text"] for c in chunks]

    ltable = try_lancedb("embeddings/lance_store")
    faiss_index = None
    if ltable is None:
        faiss_index = build_faiss_index(embeddings)

    sections = group_chunks_by_section(chunks)

    if api_key is None:
        raise RuntimeError("Please set GOOGLE_API_KEY or GEMINI_API_KEY")
    init_gemini(api_key)

    embedder = SentenceTransformer("intfloat/e5-large-v2")

    section_markdowns = []
    print("\n[INFO] Summarizing sections with Gemini 2.5 Flash...\n")
    for sec_id, idxs in tqdm(sections):
        first_chunk_text = chunk_texts[idxs[0]]
        heading = extract_heading_from_chunk(first_chunk_text)
        section_text = "\n\n".join([chunk_texts[i] for i in idxs])[:120000]
        prompt = SECTION_PROMPT.format(section_text=section_text)
        raw_md = call_gemini(gemini_model, prompt, max_output_tokens=1024)
        if not re.search(r"^\s*#{1,6}\s+", raw_md, re.MULTILINE):
            raw_md = f"### {heading}\n\n" + raw_md
        section_markdowns.append((sec_id, idxs, heading, raw_md))

    # Combine all section summaries
    sections_text_for_final = "\n\n".join(
        [re.sub(r"^\s*#{1,6}\s+.*\n+", "", md, flags=re.MULTILINE).strip() for (_, _, _, md) in section_markdowns]
    )
    final_prompt = FINAL_PROMPT.format(sections_text=sections_text_for_final)
    final_md = call_gemini(gemini_model, final_prompt, max_output_tokens=2048)

    # Add inline citations
    processed_sections = []
    global_index = OrderedDict()
    for sec_id, idxs, heading, sec_md in section_markdowns:
        sec_md_with_cits, global_index = insert_citations_into_markdown(
            sec_md, embedder, faiss_index, chunk_texts, ltable, embeddings=embeddings
        )
        processed_sections.append({"section_id": int(sec_id), "heading": heading, "markdown": sec_md_with_cits})

    final_md_with_cits, global_index = insert_citations_into_markdown(
        final_md, embedder, faiss_index, chunk_texts, ltable, embeddings=embeddings
    )

    citations_index = {
        num: {
            "chunk_idx": int(chunk_idx),
            "preview": chunk_texts[int(chunk_idx)][:400],
        }
        for chunk_idx, num in global_index.items()
    }

    result = {
        "final_markdown": final_md_with_cits,
        "sections": processed_sections,
        "citations_index": citations_index,
        "meta": {
            "chunks": len(chunks),
            "sections": len(processed_sections),
            "duration_seconds": time.time() - t0,
        },
    }

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    with open(os.path.splitext(out_path)[0] + ".md", "w", encoding="utf-8") as f:
        f.write(final_md_with_cits)

    print(f"[OK] Summary written to {out_path}")
    return result


# -------------------------------------------------------------------
#  CLI Entry (ParsePilot integrated)
# -------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--user_id", required=True)
    parser.add_argument("--session_id", required=True)
    parser.add_argument("--work_dir", required=False)
    parser.add_argument("--model", default="gemini-2.5-flash-lite")
    args = parser.parse_args()

    # Resolve work dir
    if args.work_dir:
        work = Path(args.work_dir).resolve()
    else:
        repo_root = Path(__file__).resolve().parents[1]
        work = (repo_root / "data" / "users" / args.user_id / "sessions" / args.session_id / "work").resolve()

    work.mkdir(parents=True, exist_ok=True)

    # Locate inputs with fallbacks
    try:
        chunks_path = find_file_with_fallbacks(
            work,
            "chunks_e5_compatible.json",
            [
                "chunks.json",
                "chunk*/**/chunks_e5_compatible.json",
                "chunk*/**/chunks.json",
                "**/chunks_e5_compatible.json",
                "**/chunks.json",
            ],
        )
        embeddings_path = find_file_with_fallbacks(
            work,
            "embeddings.npy",
            [
                "embed*/**/embeddings.npy",
                "**/embeddings.npy",
            ],
        )
    except FileNotFoundError as e:
        print("[ERROR]", e)
        raise

    out_path = (work / "summary.json").resolve()

    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("[ERROR] Missing GOOGLE_API_KEY or GEMINI_API_KEY in environment")
        raise RuntimeError("Missing GOOGLE_API_KEY or GEMINI_API_KEY")

    # Log header in log.txt (best-effort)
    try:
        with (work / "log.txt").open("a", encoding="utf-8", errors="replace") as lf:
            lf.write(f"\n\n=== SUMMARIZER START {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
    except Exception:
        pass

    print("=" * 80)
    print(f"[ParsePilot Summarizer] user={args.user_id} session={args.session_id}")
    print(f"Work dir: {work}")
    print(f"Using chunks: {chunks_path}")
    print(f"Using embeddings: {embeddings_path}")
    print("=" * 80)

    try:
        run_pipeline(str(chunks_path), str(embeddings_path), str(out_path), args.model, api_key=api_key)
    except Exception as e:
        # Use ASCII-safe output only
        print("[FAIL] Summarization failed:", str(e))
        raise
