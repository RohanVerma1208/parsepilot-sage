#!/usr/bin/env python3
"""
ParsePilot QA (Summarizer-Style with Inline Citations)

Resolves inputs from:
  data/users/<user_id>/sessions/<session_id>/work/
    Preferred inputs (like overview.py & summarizer):
      - lancedb_store/chunks.parquet  (fallback: work/chunks.parquet, or JSON chunks)
      - lancedb_store/embeddings.npy  (fallback: work/embeddings.npy)
      - If no embeddings.npy:
          * use parquet "embedding" column if available, else
          * compute embeddings from chunks JSON/parquet text.

Writes outputs to same work dir:
    - qa.json
    - qa.md

Requires:
  - GOOGLE_API_KEY or GEMINI_API_KEY in environment
  - pip installs: google-genai (new SDK), sentence-transformers, lancedb, faiss-cpu (or faiss), numpy, pandas, torch, tqdm
"""

import argparse
import json
import math
import os
import re
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from sentence_transformers import CrossEncoder, SentenceTransformer

import lancedb
try:
    import faiss
    FAISS_AVAILABLE = True
except Exception:
    FAISS_AVAILABLE = False

# New Google SDK
try:
    from google import genai
except Exception:
    genai = None

# ----------- Console unicode safety on Windows -----------
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# ----------- App Defaults -----------
RERANKER_MODEL_DEFAULT = "cross-encoder/ms-marco-MiniLM-L-6-v2"
EMBED_DEFAULT = "intfloat/e5-large-v2"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NORMALIZE_EMBED = True
CANDIDATE_K = 50
FINAL_K = 5
MIN_TOKENS_RETRIEVAL = 20  # lower to 8 if your chunks are small

# ----------- Prompt (Summarizer-style QA) -----------
QA_PROMPT = """You are an expert technical explainer and factual summarizer.

Your task is to answer the user’s question **strictly based on the provided context extracted from the document**.
Do NOT fabricate, assume, or introduce any information not supported by the context.

Follow these rules carefully:
- Never hallucinate or use outside knowledge.
- Use only information that explicitly appears in the provided context or in **closely related surrounding sections**.
- If the context does not contain enough information to fully answer the question:
  1. State clearly that **the document does not contain a direct answer**.
  2. Then, if the nearby or related parts of the context discuss something relevant,
     summarize those **as related insights**, explicitly indicating that they are not the exact answer.
     Example phrasing:  
     “The document does not directly describe X, but it provides related information about Y, which helps understand the topic because…”
- If no related information is available at all, respond with:  
  “The provided document context does not include information related to this question.”

Formatting requirements:
- Write the answer in well-structured Markdown.
- Begin with an **opening paragraph** that directly answers the question (only if supported by context).
- Then include several sections, each titled with `### Title`, that cover:
  - Key points or findings (**bold** important terms).
  - Step-by-step reasoning or explanations as numbered lists when relevant.
  - Trade-offs, limitations, or case details *only if they appear in the document*.
- Maintain a factual, concise, and neutral tone throughout.
- At the end, include a short note:  
  “_This explanation is based solely on the information found in the provided document context._”

Question:
\"\"\"{question}\"\"\"


Context (source text for reference; do NOT copy verbatim or quote unnecessarily):
\"\"\"{context}\"\"\"
"""

# ----------- Quick cleaning helpers -----------
CITATION_RE = re.compile(r"\[[0-9,\s\-–]+\]")
PAREN_CITE_RE = re.compile(r"\([A-Za-z][A-Za-z\-\s]+ et al\.,?\s*\d{4}\)")
FIG_TABLE_RE = re.compile(r"\b(Fig(?:ure)?\.?|Table)\s*\d+", re.IGNORECASE)
IMAGE_PLACEHOLDER_RE = re.compile(r"<!--\s*image\s*-->", re.IGNORECASE)

# =====================================================================================
# Path + file helpers (aligned with overview.py & summarizer)
# =====================================================================================
def session_paths(work: Path) -> dict:
    """Return preferred paths, mirroring overview.py behavior."""
    p = {}
    p["parquet"] = (work / "lancedb_store" / "chunks.parquet")
    if not p["parquet"].exists():
        p["parquet"] = (work / "chunks.parquet")
    p["embeddings"] = (work / "lancedb_store" / "embeddings.npy")
    if not p["embeddings"].exists():
        p["embeddings"] = (work / "embeddings.npy")
    # JSON chunks fallbacks
    p["chunks_json_candidates"] = [
        work / "chunks_e5_compatible.json",
        work / "chunks.json",
    ]
    return p

def find_existing(path_list: List[Path]) -> Optional[Path]:
    for p in path_list:
        if p and p.exists():
            return p.resolve()
    return None

def load_chunks_json(path: Path) -> List[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    chunks = data.get("chunks", [])
    print(f"[+] Loaded {len(chunks)} chunks from {path}")
    return chunks

def load_embeddings_npy(path: Path) -> np.ndarray:
    arr = np.load(str(path))
    print(f"[+] Loaded embeddings numpy shape: {arr.shape} from {path}")
    return arr

def _coerce_index(v):
    try:
        if v is None:
            return -1
        if isinstance(v, float) and math.isnan(v):
            return -1
        return int(v)
    except Exception:
        return -1

def prepare_df_from_chunks_and_embeddings(chunks: List[dict], embeddings: np.ndarray) -> pd.DataFrame:
    if len(embeddings) != len(chunks):
        raise RuntimeError(f"Embeddings length ({len(embeddings)}) != chunks length ({len(chunks)})")
    texts = [c.get("text", "") for c in chunks]
    df = pd.DataFrame({
        "text": texts,
        "hybrid_index": [_coerce_index(c.get("hybrid_index")) for c in chunks],
        "sub_index": [_coerce_index(c.get("sub_index")) for c in chunks],
        "token_count": [c.get("token_count") for c in chunks],
        "doc_items_refs": [c.get("doc_items_refs", []) for c in chunks],
        "embedding": [emb.tolist() for emb in embeddings]
    })
    return df

def prepare_df_from_parquet(df_in: pd.DataFrame) -> pd.DataFrame:
    if "text" not in df_in.columns:
        raise RuntimeError("Parquet must contain a 'text' column.")
    df = df_in.copy()
    # try to surface embedding if present
    if "embedding" in df.columns:
        df["embedding"] = df["embedding"].apply(lambda x: np.array(x, dtype=float).tolist() if not isinstance(x, list) else x)
        print(f"[+] Parquet has embedding column (dim≈{len(df['embedding'].iloc[0]) if len(df)>0 else 'n/a'})")
    else:
        print("[!] Parquet has no 'embedding' column; will rely on embeddings.npy or compute.")
    # normalize indices
    for col in ("hybrid_index", "sub_index"):
        if col in df.columns:
            df[col] = df[col].apply(_coerce_index)
        else:
            df[col] = -1
    return df

def normalize_df_embeddings(df: pd.DataFrame) -> pd.DataFrame:
    if "embedding" not in df.columns or df["embedding"].isna().all():
        return df
    emb_arr = np.vstack(df["embedding"].values).astype(float)
    norms = np.linalg.norm(emb_arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    emb_arr = emb_arr / norms
    df["embedding"] = [emb_arr[i].tolist() for i in range(len(emb_arr))]
    return df

# =====================================================================================
# LanceDB / FAISS
# =====================================================================================
def try_open_lancedb(db_path: Path, table_name_candidates=("embeddings", "chunks")):
    if not db_path.exists():
        return None, None
    try:
        db = lancedb.connect(str(db_path))
        for tname in table_name_candidates:
            if tname is None:
                continue
            try:
                tbl = db.open_table(tname)
                print(f"[✓] Opened LanceDB at {db_path}, table '{tname}'")
                return tbl, tname
            except Exception:
                continue
        print(f"[!] LanceDB present at {db_path}, but no expected table found {table_name_candidates}")
        return None, None
    except Exception as e:
        print(f"[!] LanceDB open failed at {db_path}: {e}")
        return None, None

def safe_create_lancedb_index(tbl, vector_col="embedding", metric="cosine"):
    import inspect as _inspect
    import math as _math
    import numpy as _np

    df_all = None
    try:
        df_all = tbl.to_pandas()
    except Exception:
        try:
            df_all = tbl.to_pandas()
        except Exception:
            df_all = None

    n = len(df_all) if df_all is not None else None
    if n is None:
        index_type = "IVF_PQ"; num_partitions = 4; num_sub_vectors = 8
    elif n < 50:
        index_type = "IVF_FLAT"; num_partitions = max(1, int(_math.sqrt(n))); num_sub_vectors = None
    else:
        index_type = "IVF_PQ"; num_partitions = max(8, int(_math.sqrt(n))); num_sub_vectors = min(16, max(4, int(n // 100)))

    if n is not None and num_partitions >= n:
        num_partitions = max(1, n - 1)

    try:
        sig = _inspect.signature(tbl.create_index)
        allowed = set(sig.parameters.keys())
    except Exception:
        allowed = None

    kwargs = {
        "metric": metric,
        "vector_column_name": vector_col,
        "index_type": index_type,
        "num_partitions": num_partitions,
        "replace": True,
        "name": "embedding_idx",
        "train": True
    }
    if num_sub_vectors:
        kwargs["num_sub_vectors"] = num_sub_vectors

    call_kwargs = kwargs if allowed is None else {k: v for k, v in kwargs.items() if k in allowed}

    print("[*] Trying LanceDB create_index with:", call_kwargs)
    try:
        tbl.create_index(**call_kwargs)
        print("[✓] LanceDB index created.")
        return True, df_all, None
    except Exception as e:
        print("[!] create_index failed:", repr(e))

    conservative = {k: v for k, v in {"metric": metric, "vector_column_name": vector_col, "replace": True}.items()
                    if (allowed is None or k in allowed)}
    try:
        print("[*] Trying conservative create_index:", conservative)
        tbl.create_index(**conservative)
        print("[✓] LanceDB index created (conservative).")
        return True, df_all, None
    except Exception as e:
        print("[!] Conservative create_index failed:", repr(e))

    # FAISS fallback
    try:
        if FAISS_AVAILABLE and df_all is not None and "embedding" in df_all.columns:
            emb = _np.vstack(df_all["embedding"].values).astype("float32")
            try:
                faiss.normalize_L2(emb)
            except Exception:
                norms = _np.linalg.norm(emb, axis=1, keepdims=True)
                norms[norms == 0] = 1.0
                emb = emb / norms
            D = emb.shape[1]
            index = faiss.IndexFlatIP(D)
            index.add(emb)
            print(f"[✓] Built FAISS fallback index (N={len(emb)}, D={D}).")
            return False, df_all, index
    except Exception as e:
        print("[!] Failed to build FAISS fallback:", repr(e))

    if not FAISS_AVAILABLE:
        print("[!] FAISS not available; no vector index.")
    print("[✗] No vector index available.")
    return False, None, None

def faiss_search(faiss_index, df_all: pd.DataFrame, q_emb: np.ndarray, top_k: int = 5):
    if faiss_index is None:
        return []
    q = q_emb.astype("float32")
    faiss.normalize_L2(q)
    D, I = faiss_index.search(q, top_k)
    results = []
    for score, idx in zip(D[0], I[0]):
        if int(idx) < 0:
            continue
        row = df_all.iloc[int(idx)].to_dict()
        row["_score"] = float(score)
        results.append(row)
    return results

# =====================================================================================
# Retrieval + reranking
# =====================================================================================
def clean_text_quick(text: str) -> str:
    t = text or ""
    t = IMAGE_PLACEHOLDER_RE.sub("", t)
    t = CITATION_RE.sub("", t)
    t = PAREN_CITE_RE.sub("", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

def candidate_is_noisy(candidate: dict) -> bool:
    txt = (candidate.get("text") or candidate.get("text_preview") or "").strip()
    if not txt:
        return True
    txt_clean = clean_text_quick(txt)
    token_count = len(txt_clean.split())
    if token_count < MIN_TOKENS_RETRIEVAL:
        return True
    if FIG_TABLE_RE.search(txt_clean) and token_count < (MIN_TOKENS_RETRIEVAL + 30):
        return True
    if re.fullmatch(r"\s*\[?[0-9,\s\-–]+\]?\s*$", txt_clean):
        return True
    return False

def post_filter_candidates(candidates):
    out = []
    for c in candidates:
        txt = c.get("text") or c.get("text_preview") or ""
        txt_clean = clean_text_quick(txt)
        if candidate_is_noisy({"text": txt_clean}):
            continue
        c2 = dict(c)
        c2["text"] = txt_clean
        c2["token_count"] = len(txt_clean.split())
        out.append(c2)
    return out

def unique_candidates_by_id(candidates: List[dict]) -> List[dict]:
    seen = set()
    uniq = []
    for c in candidates:
        key = (c.get("hybrid_index"), c.get("sub_index"))
        if key in seen:
            continue
        seen.add(key)
        uniq.append(c)
    return uniq

def truncate_for_reranker(text: str, max_words: int = 200) -> str:
    if not text:
        return ""
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words]) + " ..."

# Singleton embedder for queries
_EMBEDDER_SINGLETON = None
def get_query_embedding(text: str) -> Optional[np.ndarray]:
    """Return (1, D) normalized embedding for the query text."""
    global _EMBEDDER_SINGLETON
    if _EMBEDDER_SINGLETON is None:
        _EMBEDDER_SINGLETON = SentenceTransformer(EMBED_DEFAULT, device=DEVICE)
    q = _EMBEDDER_SINGLETON.encode([text], device=DEVICE, convert_to_numpy=True, show_progress_bar=False)
    if NORMALIZE_EMBED:
        q = q / np.linalg.norm(q, axis=1, keepdims=True)
    return q

def _lance_vector_rows(qobj, limit: int) -> List[dict]:
    # Prefer to_pandas → dict
    try:
        df = qobj.limit(limit).to_pandas()
        return df.to_dict(orient="records")
    except AttributeError:
        pass
    except Exception as e:
        print("[!] LanceDB .to_pandas() failed:", e)
    # to_list
    try:
        return qobj.limit(limit).to_list()
    except AttributeError:
        pass
    except Exception as e:
        print("[!] LanceDB .to_list() failed:", e)
    # to_df (older)
    try:
        df = qobj.limit(limit).to_df()
        return df.to_dict(orient="records")
    except AttributeError:
        pass
    except Exception as e:
        print("[!] LanceDB .to_df() failed:", e)
    # to_py (very old)
    try:
        return qobj.limit(limit).to_py()
    except AttributeError:
        pass
    except Exception as e:
        print("[!] LanceDB .to_py() failed:", e)
    return []

def retrieve_top_chunks_for_query(
    query,
    table,
    reranker,
    faiss_index=None,
    df_all_for_faiss=None,
    candidate_k=CANDIDATE_K,
    final_k=FINAL_K,
    mmr_lambda=0.7,
    query_emb=None
):
    candidates = []

    # embed the query
    if query_emb is None:
        try:
            query_emb = get_query_embedding(query)
        except Exception as e:
            print("[!] Failed to embed query:", e)
            query_emb = None

    # LanceDB vector search
    if query_emb is not None:
        try:
            q = table.search(query_emb[0])
            rows = _lance_vector_rows(q, candidate_k)
            candidates = rows or []
            for r in candidates:
                if "_score" not in r:
                    r["_score"] = r.get("score") or r.get("similarity") or None
        except Exception as e:
            print("[!] LanceDB vector search failed:", e)
            candidates = []

    # FAISS fallback
    if not candidates and (faiss_index is not None and df_all_for_faiss is not None and query_emb is not None):
        print("[*] Using FAISS fallback for search.")
        candidates = faiss_search(faiss_index, df_all_for_faiss, query_emb, top_k=candidate_k)

    # Brute-force reranker fallback (ensures 'never empty')
    if not candidates:
        try:
            print("[*] No candidates from vector indices; brute-force reranker over all rows.")
            df_all_local = table.to_pandas()
            rows = df_all_local.to_dict(orient="records")
            pairs = [(query, (r.get("text") or "")) for r in rows]
            scores = []
            batch = 256
            for i in range(0, len(pairs), batch):
                scores.extend(reranker.predict(pairs[i:i+batch], show_progress_bar=False))
            for r, s in zip(rows, scores):
                r["_score"] = float(s)
            candidates = sorted(rows, key=lambda x: x["_score"], reverse=True)[:candidate_k]
        except Exception as e:
            print("[!] Brute-force reranker path failed:", e)
            candidates = []

    print(f"[+] Retrieved {len(candidates)} raw candidates.")

    filtered = post_filter_candidates(candidates)
    print(f"[+] {len(filtered)} remain after post-filtering (dropped {len(candidates)-len(filtered)}).")
    if not filtered:
        filtered = candidates
    filtered = unique_candidates_by_id(filtered)

    # Add reranker scores
    for c in filtered:
        c["_reranker_text"] = truncate_for_reranker(c.get("text", ""), max_words=200)
    pairs = [(query, c["_reranker_text"]) for c in filtered]
    rerank_scores = reranker.predict(pairs, show_progress_bar=False) if pairs else []
    for c, s in zip(filtered, rerank_scores):
        c["_rerank_score_raw"] = float(s)

    final = sorted(filtered, key=lambda x: x.get("_rerank_score_raw", 0.0), reverse=True)[:final_k]
    if not final and filtered:
        final = filtered[:final_k]
    return final

# =====================================================================================
# Inline citation helpers (Markdown -> add [1,2] and build citation index)
# =====================================================================================
def _split_md_blocks(md_text: str):
    lines = md_text.splitlines()
    blocks, buf, btype = [], [], None

    def flush():
        nonlocal buf, btype
        if buf:
            blocks.append((btype or "other", "\n".join(buf)))
            buf.clear()

    for line in lines:
        if re.match(r"^\s*#{1,6}\s+", line):
            flush(); blocks.append(("header", line)); btype = None
        elif re.match(r"^\s*[-\*\+]\s+", line):
            if btype != "ulist": flush(); btype = "ulist"
            buf.append(line)
        elif re.match(r"^\s*\d+\.\s+", line):
            if btype != "olist": flush(); btype = "olist"
            buf.append(line)
        elif line.strip() == "":
            flush(); btype = None
        else:
            if btype != "paragraph": flush(); btype = "paragraph"
            buf.append(line)
    flush()
    return blocks

def _as_int_or_neg1(x):
    try:
        if x is None:
            return -1
        if isinstance(x, float) and math.isnan(x):
            return -1
        return int(x)
    except Exception:
        return -1

def _map_sentence_to_chunks(sentence: str, table, reranker, faiss_index=None, df_all_for_faiss=None, top_k=2):
    hits = retrieve_top_chunks_for_query(
        sentence, table, reranker,
        faiss_index=faiss_index, df_all_for_faiss=df_all_for_faiss,
        candidate_k=10, final_k=top_k, mmr_lambda=0.7, query_emb=None
    )
    out = []
    for h in hits:
        out.append({
            "hybrid_index": h.get("hybrid_index"),
            "sub_index": h.get("sub_index"),
            "text": (h.get("text") or h.get("text_preview") or "")[:400]
        })
    return out

def insert_inline_citations(md_text: str, table, reranker, faiss_index=None, df_all_for_faiss=None):
    blocks = _split_md_blocks(md_text)
    global_order = OrderedDict()  # (hybrid_index, sub_index) -> num

    def id2num(hybrid_index, sub_index):
        hi = _as_int_or_neg1(hybrid_index)
        si = _as_int_or_neg1(sub_index)
        key = (hi, si)
        if key not in global_order:
            global_order[key] = len(global_order) + 1
        return global_order[key]

    new_blocks = []
    for btype, content in blocks:
        if btype != "paragraph":
            new_blocks.append(content); continue
        sentences = [s.strip() for s in re.split(r"(?<=[\.\?\!])\s+", content) if s.strip()]
        out_sentences = []
        for s in sentences:
            hits = _map_sentence_to_chunks(
                s, table, reranker, faiss_index=faiss_index, df_all_for_faiss=df_all_for_faiss, top_k=2
            )
            nums = []
            for h in hits:
                hi, si = h.get("hybrid_index"), h.get("sub_index")
                hi_i, si_i = _as_int_or_neg1(hi), _as_int_or_neg1(si)
                if hi_i == -1 and si_i == -1:
                    continue
                nums.append(id2num(hi_i, si_i))
            if nums:
                s = f"{s} [{','.join(map(str, sorted(set(nums))))}]"
            out_sentences.append(s)
        new_blocks.append(" ".join(out_sentences))

    # Build citations index
    citations_index = {}
    try:
        df_all = table.to_pandas()
    except Exception:
        df_all = None

    for (hi, si), num in global_order.items():
        preview = ""
        hi_i, si_i = _as_int_or_neg1(hi), _as_int_or_neg1(si)
        if df_all is not None:
            try:
                row = df_all[(df_all["hybrid_index"] == hi_i) & (df_all["sub_index"] == si_i)]
                if row is not None and len(row) > 0:
                    preview = str(row.iloc[0].get("text") or "")[:400]
            except Exception:
                pass
        citations_index[num] = {"hybrid_index": hi_i, "sub_index": si_i, "preview": preview}

    return "\n\n".join(new_blocks), citations_index

# =====================================================================================
# Gemini call (new SDK)
# =====================================================================================
def call_gemini_markdown(model_name: str, prompt: str) -> str:
    if genai is None:
        raise RuntimeError("google-genai not installed. pip install google-genai")
    api_key = os.environ.get("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GOOGLE_API_KEY (or GEMINI_API_KEY) in environment")
    client = genai.Client(api_key=api_key)
    resp = client.models.generate_content(model=model_name, contents=prompt)
    return resp.text if hasattr(resp, "text") and resp.text else str(resp)

# =====================================================================================
# Summarizer-style QA (Markdown -> inline cite -> JSON+MD)
# =====================================================================================
def ask_gemini_summarizer_style_qa(question: str,
                                   table,
                                   reranker,
                                   faiss_index=None,
                                   df_all_for_faiss=None,
                                   model_name="gemini-2.5-flash",
                                   save_dir: Optional[Path] = None):
    # 1) Context for grounding (lightweight)
    top_chunks = retrieve_top_chunks_for_query(
        question, table, reranker,
        faiss_index=faiss_index, df_all_for_faiss=df_all_for_faiss,
        candidate_k=CANDIDATE_K, final_k=FINAL_K, mmr_lambda=0.7, query_emb=None
    )
    ctx_parts = []
    for c in top_chunks:
        txt = (c.get("text") or c.get("text_preview") or "").strip()
        ctx_parts.append(txt[:900])
    stitched_context = "\n\n".join(ctx_parts)

    # 2) Gemini long-form Markdown
    prompt = QA_PROMPT.format(question=question, context=stitched_context or "(no context)")
    t0 = time.time()
    raw_md = call_gemini_markdown(model_name, prompt)
    t1 = time.time()
    print(f"[+] Gemini (Summarizer-style QA) latency: {(t1 - t0):.2f}s")

    # 3) Inline numeric citations
    md_with_cits, citations_index = insert_inline_citations(
        raw_md, table, reranker, faiss_index=faiss_index, df_all_for_faiss=df_all_for_faiss
    )

    # 4) Build JSON payload
    result = {
        "question": question,
        "final_markdown": md_with_cits,
        "citations_index": citations_index,
        "chunks_used": [
            {
                "hybrid_index": _as_int_or_neg1(c.get("hybrid_index")),
                "sub_index": _as_int_or_neg1(c.get("sub_index")),
                "preview": (c.get("text") or c.get("text_preview") or "")[:400],
                "vector_score": c.get("_score"),
                "rerank_score": c.get("_rerank_score_raw"),
            }
            for c in top_chunks
        ],
        "meta": {
            "model": model_name,
            "latency_seconds": round(t1 - t0, 2),
            "used_context_chunks": len(top_chunks),
        },
    }

    # 5) Persist outputs if requested
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)
        (save_dir / "qa.md").write_text(md_with_cits, encoding="utf-8")
        (save_dir / "qa.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[✓] Wrote {save_dir/'qa.md'} and {save_dir/'qa.json'}")

    return result

# =====================================================================================
# Dataframe creation from the preferred files (overview/summarizer-compatible)
# =====================================================================================
def build_df_from_session(work: Path,
                          embed_model_name: str = EMBED_DEFAULT) -> Tuple[pd.DataFrame, bool]:
    """
    Return (df, has_embeddings) where df contains text, indices, and (optional) embedding column.
    Priority:
      1) lancedb_store/chunks.parquet (use its embeddings if present)
      2) chunks.parquet
      3) chunks_e5_compatible.json / chunks.json (+ embeddings.npy if available)
    """
    paths = session_paths(work)
    parquet_path = paths["parquet"]
    emb_npy = paths["embeddings"]
    chunk_json = find_existing(paths["chunks_json_candidates"])

    # Case A: Parquet exists
    if parquet_path.exists():
        print(f"[+] Using parquet: {parquet_path}")
        df_parq = pd.read_parquet(parquet_path)
        df = prepare_df_from_parquet(df_parq)
        has_emb = "embedding" in df.columns and not df["embedding"].isna().all()
        # If no embeddings in parquet but embeddings.npy exists, load those
        if (not has_emb) and emb_npy.exists():
            print(f"[+] Loading external embeddings.npy: {emb_npy}")
            emb = load_embeddings_npy(emb_npy)
            if len(emb) != len(df):
                raise RuntimeError(f"embeddings.npy length ({len(emb)}) != parquet rows ({len(df)})")
            df["embedding"] = [e.tolist() for e in emb]
            has_emb = True
        # If still no embeddings anywhere, compute them from text
        if not has_emb:
            print("[*] No embeddings present; computing from parquet text...")
            embedder = SentenceTransformer(embed_model_name, device=DEVICE)
            texts = [str(t) for t in df["text"].tolist()]
            emb = embedder.encode(texts, device=DEVICE, batch_size=64, convert_to_numpy=True, show_progress_bar=True)
            if NORMALIZE_EMBED:
                emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
            df["embedding"] = [e.tolist() for e in emb]
            has_emb = True
        return df, has_emb

    # Case B: JSON chunks path + embeddings.npy
    if chunk_json:
        chunks = load_chunks_json(chunk_json)
        # If explicit embeddings.npy exists, use it; else compute
        if emb_npy.exists():
            emb = load_embeddings_npy(emb_npy)
            df = prepare_df_from_chunks_and_embeddings(chunks, emb)
            return df, True
        else:
            print("[*] No embeddings.npy; computing embeddings from JSON chunks...")
            embedder = SentenceTransformer(embed_model_name, device=DEVICE)
            texts = [c.get("text","") or "" for c in chunks]
            emb = embedder.encode(texts, device=DEVICE, batch_size=64, convert_to_numpy=True, show_progress_bar=True)
            if NORMALIZE_EMBED:
                emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
            df = prepare_df_from_chunks_and_embeddings(chunks, emb)
            return df, True

    # If we got here, we have nothing
    raise RuntimeError("No chunks found. Expected parquet (lancedb_store/chunks.parquet or chunks.parquet) "
                       "or JSON (chunks_e5_compatible.json / chunks.json).")

# =====================================================================================
# CLI / Main — ParsePilot-friendly I/O
# =====================================================================================
def main():
    p = argparse.ArgumentParser()
    # ParsePilot session resolution
    p.add_argument("--user_id", required=True)
    p.add_argument("--session_id", required=True)
    p.add_argument("--work_dir", required=False, help="Override: absolute/relative path to work/")

    # Optional explicit inputs (rarely needed now)
    p.add_argument("--use-existing-table", action="store_true", help="Use LanceDB at work/embeddings/lance_store or work/lancedb_store")
    p.add_argument("--db-table", type=str, default=None, help="LanceDB table name override (defaults to 'embeddings' or 'chunks')")
    p.add_argument("--emb-file", type=str, default=None, help="Embeddings file (.npy/.npz/.parquet/.json)")
    p.add_argument("--chunks-json", type=str, default=None, help="Chunks JSON path for pairing with embeddings")
    p.add_argument("--compute-embeddings", action="store_true", help="Compute embeddings from chunks JSON")
    p.add_argument("--embed-model", type=str, default=EMBED_DEFAULT, help="Embedding model when computing embeddings")

    # Mode
    p.add_argument("--qa", action="store_true", help="Run long-form QA (summarizer-style) with inline citations")
    p.add_argument("--query", "-q", type=str, default=None, help="Question for QA mode")

    # Model + outputs
    p.add_argument("--model", default="gemini-2.5-flash", help="Gemini model name")
    args = p.parse_args()

    # Resolve work dir to ParsePilot convention
    if args.work_dir:
        work = Path(args.work_dir).resolve()
    else:
        repo_root = Path(__file__).resolve().parents[1]
        work = (repo_root / "data" / "users" / args.user_id / "sessions" / args.session_id / "work").resolve()

    work.mkdir(parents=True, exist_ok=True)
    print("=" * 88)
    print(f"[ParsePilot QA] user={args.user_id} session={args.session_id}")
    print(f"Work dir: {work}")
    print("=" * 88)

    # Attempt to open an existing LanceDB under either embeddings/lance_store or lancedb_store
    table = None
    df_all = None
    faiss_index = None

    if args.use_existing_table:
        # Try both locations users commonly have
        lancedb_dirs = [work / "embeddings" / "lance_store", work / "lancedb_store"]
        opened = False
        for ldir in lancedb_dirs:
            table, chosen = try_open_lancedb(ldir, table_name_candidates=(
                args.db_table, "embeddings", "chunks") if args.db_table else ("embeddings", "chunks"))
            if table is not None:
                opened = True
                break
        if not opened:
            print("[!] Could not open LanceDB at embeddings/lance_store or lancedb_store; will build a temp table from files.")

    # If not using existing or failed, build LanceDB table from session files (overview/summarizer style)
    if table is None:
        # Build df with embeddings (compute if necessary)
        df, _has_emb = build_df_from_session(work, embed_model_name=args.embed_model)
        if NORMALIZE_EMBED and "embedding" in df.columns and not df["embedding"].isna().all():
            df = normalize_df_embeddings(df)

        # Create a temp LanceDB table under work/lancedb_store (do not overwrite any production store)
        temp_db_dir = work / "lancedb_store"
        db = lancedb.connect(str(temp_db_dir))
        tbl_name = "chunks"
        table = db.create_table(tbl_name, df, mode="overwrite")
        print(f"[+] Created LanceDB table '{tbl_name}' with {len(df)} rows at {temp_db_dir}")
        success, df_all, faiss_idx = safe_create_lancedb_index(table, vector_col="embedding", metric="cosine")
        faiss_index = faiss_idx
        if df_all is None:
            try:
                df_all = table.to_pandas()
            except Exception:
                df_all = None
    else:
        # If we did open an existing LanceDB, try to materialize df_all and FAISS fallback
        try:
            df_all = table.to_pandas()
        except Exception:
            df_all = None
        faiss_index = None
        if df_all is not None and "embedding" in df_all.columns and FAISS_AVAILABLE:
            try:
                emb = np.vstack(df_all["embedding"].values).astype("float32")
                try:
                    faiss.normalize_L2(emb)
                except Exception:
                    norms = np.linalg.norm(emb, axis=1, keepdims=True); norms[norms == 0] = 1.0; emb = emb / norms
                D = emb.shape[1]
                idx = faiss.IndexFlatIP(D)
                idx.add(emb)
                faiss_index = idx
                print(f"[✓] Built FAISS on-the-fly for existing LanceDB (N={len(emb)}, D={D}).")
            except Exception as e:
                print("[!] Failed to build FAISS fallback for existing LanceDB:", e)

    # Reranker
    reranker_model = RERANKER_MODEL_DEFAULT
    t0 = time.time()
    try:
        print(f"[*] Loading reranker '{reranker_model}' on {DEVICE} ...")
        reranker = CrossEncoder(reranker_model, device=DEVICE)
        t1 = time.time()
        print(f"[✓] Reranker loaded in {(t1 - t0):.2f}s")
    except Exception as e:
        t1 = time.time()
        print(f"[!] Failed to load reranker ({e}) after {(t1 - t0):.2f}s")
        class TinyRerankerFallback:
            def predict(self, pairs, show_progress_bar=False):
                return [0.5 for _ in pairs]
        reranker = TinyRerankerFallback()

    # Mode: QA
    if args.qa or args.query:
        if not args.query:
            raise RuntimeError("--qa requires --query (or pass -q)")
        out_dir = work
        result = ask_gemini_summarizer_style_qa(
            question=args.query,
            table=table,
            reranker=reranker,
            faiss_index=faiss_index,
            df_all_for_faiss=df_all,
            model_name=args.model,
            save_dir=out_dir
        )
        print("[OK] QA completed.")
        print(f" - JSON: {out_dir/'qa.json'}")
        print(f" - MD  : {out_dir/'qa.md'}")
        return

    print("Nothing to do. Pass --qa --query '...' to run long-form QA.")

if __name__ == "__main__":
    main()
