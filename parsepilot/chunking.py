#!/usr/bin/env python3
"""
chunking.py — ParsePilot-compatible hybrid chunker.

Adapts your original Docling + E5 chunker to ParsePilot’s
data layout and backend pipeline.

Input:
  data/users/{user_id}/sessions/{session_id}/work/extracted.json
Output:
  data/users/{user_id}/sessions/{session_id}/work/chunks.json
"""

import os
import json
import re
import argparse
from pathlib import Path
from typing import List, Dict

# ---------------- DOC / TOKENIZER IMPORTS ----------------
try:
    from docling_core.types.doc.document import DoclingDocument
    from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
    from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
    DOCLING_NS = "docling_core"
except Exception:
    from docling.document_converter import DocumentConverter
    from docling.chunking import HybridChunker
    from docling.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
    DOCLING_NS = "docling"

from transformers import AutoTokenizer

# ---------------- CONFIG DEFAULTS ----------------
EMBED_MODEL_ID = os.environ.get("EMBED_MODEL_ID", "intfloat/e5-large-v2")
POLICY_CHUNK_TOKENS = int(os.environ.get("POLICY_CHUNK_TOKENS", 400))
POLICY_OVERLAP_TOKENS = int(os.environ.get("POLICY_OVERLAP_TOKENS", 150))
MODEL_MAX_TOKENS = int(os.environ.get("MODEL_MAX_TOKENS", 512))
MODEL_SPLIT_OVERLAP = int(os.environ.get("MODEL_SPLIT_OVERLAP", 50))
HYBRID_MAX_TOKENS = int(os.environ.get("HYBRID_MAX_TOKENS", 8191))
MIN_TOKENS_INDEX = int(os.environ.get("MIN_TOKENS_INDEX", 30))
CITATION_RE = re.compile(r"\[[0-9,\s\-–]+\]")
PAREN_CITE_RE = re.compile(r"\([A-Za-z][A-Za-z\-\s]+ et al\.,?\s*\d{4}\)")
FIG_TABLE_RE = re.compile(r"\b(Fig(?:ure)?\.?|Table)\s*\d+", re.IGNORECASE)
IMAGE_PLACEHOLDER_RE = re.compile(r"<!--\s*image\s*-->", re.IGNORECASE)


# ---------------- HELPERS ----------------
def load_doc(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Missing input JSON: {path}")
    if path.suffix.lower() == ".json":
        return DoclingDocument.load_from_json(str(path))
    raise ValueError(f"Unsupported input format: {path.suffix}")


def build_hf_tokenizer(model_id: str):
    return AutoTokenizer.from_pretrained(model_id, use_fast=True)


def hf_count_tokens(hf_tok, text: str) -> int:
    return len(hf_tok.encode(text, add_special_tokens=False))


def hf_encode_ids(hf_tok, text: str) -> List[int]:
    return hf_tok.encode(text, add_special_tokens=False)


def hf_decode_ids(hf_tok, ids: List[int]) -> str:
    return hf_tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=True)


def token_window_split_using_hf(text: str, hf_tok, chunk_limit: int, overlap: int) -> List[Dict]:
    ids = hf_encode_ids(hf_tok, text)
    n = len(ids)
    if n == 0:
        return []
    if chunk_limit <= overlap:
        raise ValueError("chunk_limit must be greater than overlap")
    step = chunk_limit - overlap
    chunks = []
    start = 0
    idx = 0
    while start < n:
        end = min(start + chunk_limit, n)
        window = ids[start:end]
        decoded = hf_decode_ids(hf_tok, window)
        chunks.append({
            "index": idx,
            "start_token": start,
            "end_token": end,
            "token_count": len(window),
            "text": decoded
        })
        idx += 1
        if end == n:
            break
        start += step
    return chunks


def clean_text_for_index(text: str) -> str:
    t = text or ""
    t = CITATION_RE.sub("", t)
    t = PAREN_CITE_RE.sub("", t)
    t = IMAGE_PLACEHOLDER_RE.sub("", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def chunk_is_noisy_for_index(text: str, hf_tok) -> bool:
    if not text:
        return True
    token_count = hf_count_tokens(hf_tok, text)
    if token_count < MIN_TOKENS_INDEX:
        return True
    if FIG_TABLE_RE.search(text) and token_count < (MIN_TOKENS_INDEX + 30):
        return True
    if re.fullmatch(r"[\d\-\–\s\.,:;()]{1,50}", text):
        return True
    return False


# ---------------- CORE LOGIC ----------------
def chunk_doc(input_json: Path, output_json: Path):
    print(f" Loading document: {input_json}")
    doc = load_doc(input_json)

    hf_tokenizer = build_hf_tokenizer(EMBED_MODEL_ID)
    docling_hf_tokenizer = HuggingFaceTokenizer(tokenizer=hf_tokenizer)

    print(f" Building HybridChunker (model={EMBED_MODEL_ID})")
    hybrid = HybridChunker(
        tokenizer=docling_hf_tokenizer,
        max_tokens=HYBRID_MAX_TOKENS,
        merge_peers=True,
    )

    hybrid_iter = list(hybrid.chunk(dl_doc=doc))
    print(f"Hybrid produced {len(hybrid_iter)} raw chunks")

    # Policy-based and cleaning
    tuned_chunks = []
    for h_idx, h_chunk in enumerate(hybrid_iter):
        text = getattr(h_chunk, "text", "") or (h_chunk.get("text") if isinstance(h_chunk, dict) else "")
        text = (text or "").strip()
        if not text:
            continue
        token_count = hf_count_tokens(hf_tokenizer, text)
        if token_count <= POLICY_CHUNK_TOKENS:
            tuned_chunks.append({"hybrid_index": h_idx, "text": text, "token_count": token_count})
        else:
            subs = token_window_split_using_hf(text, hf_tokenizer, POLICY_CHUNK_TOKENS, POLICY_OVERLAP_TOKENS)
            for s in subs:
                tuned_chunks.append({
                    "hybrid_index": h_idx,
                    "sub_index": s["index"],
                    "text": s["text"],
                    "token_count": s["token_count"],
                })

    print(f"Tuned chunk count: {len(tuned_chunks)}")

    # Enforce hard limit
    final_chunks = []
    for ch in tuned_chunks:
        if ch["token_count"] > MODEL_MAX_TOKENS:
            subs = token_window_split_using_hf(ch["text"], hf_tokenizer, MODEL_MAX_TOKENS, MODEL_SPLIT_OVERLAP)
            for s in subs:
                final_chunks.append({
                    "hybrid_index": ch.get("hybrid_index"),
                    "sub_index": s["index"],
                    "text": s["text"],
                    "token_count": s["token_count"],
                })
        else:
            final_chunks.append(ch)

    # Cleaning
    cleaned_chunks = []
    for ch in final_chunks:
        text = clean_text_for_index(ch["text"])
        if not text or chunk_is_noisy_for_index(text, hf_tokenizer):
            continue
        ch["text"] = text
        ch["token_count"] = hf_count_tokens(hf_tokenizer, text)
        cleaned_chunks.append(ch)

    print(f" Cleaned final chunks: {len(cleaned_chunks)}")

    output_json.parent.mkdir(parents=True, exist_ok=True)
    out_data = {
        "policy": {
            "policy_chunk_tokens": POLICY_CHUNK_TOKENS,
            "policy_overlap_tokens": POLICY_OVERLAP_TOKENS,
            "model_max_tokens": MODEL_MAX_TOKENS,
            "model_split_overlap": MODEL_SPLIT_OVERLAP,
            "hybrid_max_tokens": HYBRID_MAX_TOKENS,
            "embed_model": EMBED_MODEL_ID
        },
        "final_chunk_count": len(cleaned_chunks),
        "chunks": cleaned_chunks,
    }

    output_json.write_text(json.dumps(out_data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f" Wrote final chunks to {output_json}")


# ---------------- SESSION WRAPPER ----------------
def main(user_id: str, session_id: str):
    base_dir = Path("data") / "users" / user_id / "sessions" / session_id / "work"
    input_json = base_dir / "extracted.json"
    output_json = base_dir / "chunks.json"
    chunk_doc(input_json, output_json)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hybrid chunking for ParsePilot pipeline.")
    parser.add_argument("--user_id", required=True, help="User ID")
    parser.add_argument("--session_id", required=True, help="Session ID")
    args = parser.parse_args()
    main(args.user_id, args.session_id)
