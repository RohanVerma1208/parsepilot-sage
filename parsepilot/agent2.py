#!/usr/bin/env python3
"""
agent3.py / retrieve_and_ask_gemini_flexible.py

Supports:
 - Use existing LanceDB table (--use-existing-table)
 - Load parquet/json file with 'embedding' column (--emb-file table.parquet)
 - Load .npy/.npz embeddings paired with chunks JSON (--emb-file embeddings.npy --chunks-json chunks.json)
 - Compute embeddings from chunks JSON if requested (--compute-embeddings --embed-model ...)

Added:
 - --reranker-model to select different CrossEncoder models
 - --save-context <dir> to save retrieved chunks + gemini response for debugging / evaluation
 - automatic conversion of numpy types to JSON-serializable Python types when saving context
 - NotebookLM-style QA prompting for Gemini responses (short/long/supporting quotes/sources/follow-ups)
"""
import argparse
import json
import math
import re
import inspect
import time
from pathlib import Path
from typing import List, Optional, Tuple, OrderedDict
import numpy as np
import pandas as pd
import torch
import os
from copy import deepcopy

from sentence_transformers import CrossEncoder, SentenceTransformer

import lancedb
try:
    import faiss
    FAISS_AVAILABLE = True
except Exception:
    FAISS_AVAILABLE = False

from google import genai

# ---------------- Config ----------------
RERANKER_MODEL_DEFAULT = "cross-encoder/ms-marco-MiniLM-L-6-v2"
EMBED_DEFAULT = "intfloat/e5-large-v2"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NORMALIZE_EMBED = True
CANDIDATE_K = 50
FINAL_K = 5
MIN_TOKENS_RETRIEVAL = 20

# noise regexes
CITATION_RE = re.compile(r"\[[0-9,\s\-–]+\]")
PAREN_CITE_RE = re.compile(r"\([A-Za-z][A-Za-z\-\s]+ et al\.,?\s*\d{4}\)")
FIG_TABLE_RE = re.compile(r"\b(Fig(?:ure)?\.?|Table)\s*\d+", re.IGNORECASE)
IMAGE_PLACEHOLDER_RE = re.compile(r"<!--\s*image\s*-->", re.IGNORECASE)

# ---------------- Loading helpers (unified) ----------------
def load_chunks_json(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    chunks = data.get("chunks", [])
    print(f"[+] Loaded {len(chunks)} chunks from {path}")
    return chunks

def load_embeddings_npy(path: Path) -> np.ndarray:
    arr = np.load(str(path))
    print(f"[+] Loaded embeddings numpy shape: {arr.shape} from {path}")
    return arr

def prepare_df_from_chunks_and_embeddings(chunks: List[dict], embeddings: np.ndarray) -> pd.DataFrame:
    if len(embeddings) != len(chunks):
        raise RuntimeError(f"Embeddings length ({len(embeddings)}) != chunks length ({len(chunks)})")
    texts = [c.get("text", "") for c in chunks]
    df = pd.DataFrame({
        "text": texts,
        "hybrid_index": [c.get("hybrid_index") for c in chunks],
        "sub_index": [c.get("sub_index") for c in chunks],
        "token_count": [c.get("token_count") for c in chunks],
        "doc_items_refs": [c.get("doc_items_refs", []) for c in chunks],
        "embedding": [emb.tolist() for emb in embeddings]
    })
    return df

def prepare_df_from_parquet(df_in: pd.DataFrame) -> pd.DataFrame:
    if "embedding" not in df_in.columns:
        raise RuntimeError("Parquet must contain an 'embedding' column (list/ndarray per row).")
    df = df_in.copy()
    df["embedding"] = df["embedding"].apply(lambda x: np.array(x, dtype=float).tolist() if not isinstance(x, list) else x)
    print(f"[+] Loaded parquet with {len(df)} rows and embedding dim {len(df['embedding'].iloc[0])}")
    return df

def load_embeddings_file(path: Path, chunks: Optional[List[dict]] = None) -> pd.DataFrame:
    """
    Accepts:
      - .npy / .npz (requires chunks JSON to pair)
      - .parquet (must include embedding column)
      - .json (either {"chunks":[...with embedding...]} or {"embeddings":[...]} plus chunks JSON)
    Returns DataFrame with 'embedding' column as list per row.
    """
    s = path.suffix.lower()
    if s == ".npy":
        if chunks is None:
            raise RuntimeError(".npy requires chunks JSON passed with --chunks-json")
        emb = load_embeddings_npy(path)
        return prepare_df_from_chunks_and_embeddings(chunks, emb)
    if s == ".npz":
        if chunks is None:
            raise RuntimeError(".npz requires chunks JSON passed with --chunks-json")
        npz = np.load(str(path))
        keys = [k for k in npz.files]
        if not keys:
            raise RuntimeError(".npz contains no arrays")
        emb = npz[keys[0]]
        return prepare_df_from_chunks_and_embeddings(chunks, emb)
    if s in (".parquet", ".parq"):
        df = pd.read_parquet(str(path))
        return prepare_df_from_parquet(df)
    if s == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "chunks" in data and any("embedding" in c for c in data["chunks"]):
            chunks_local = data["chunks"]
            texts = [c.get("text", "") for c in chunks_local]
            df = pd.DataFrame({
                "text": texts,
                "hybrid_index": [c.get("hybrid_index") for c in chunks_local],
                "sub_index": [c.get("sub_index") for c in chunks_local],
                "token_count": [c.get("token_count") for c in chunks_local],
                "doc_items_refs": [c.get("doc_items_refs", []) for c in chunks_local],
                "embedding": [np.array(c.get("embedding"), dtype=float).tolist() for c in chunks_local]
            })
            return df
        if isinstance(data, dict) and "embeddings" in data:
            if chunks is None:
                raise RuntimeError("JSON with 'embeddings' requires --chunks-json to pair with texts")
            emb = np.array(data["embeddings"], dtype=float)
            return prepare_df_from_chunks_and_embeddings(chunks, emb)
        raise RuntimeError("Unsupported JSON: provide 'chunks' with 'embedding' or 'embeddings' plus chunks JSON")
    raise RuntimeError(f"Unsupported embeddings file extension: {s}")

def normalize_df_embeddings(df: pd.DataFrame) -> pd.DataFrame:
    emb_arr = np.vstack(df["embedding"].values).astype(float)
    norms = np.linalg.norm(emb_arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    emb_arr = emb_arr / norms
    df["embedding"] = [emb_arr[i].tolist() for i in range(len(emb_arr))]
    return df

# ---------------- LanceDB / FAISS helpers ----------------
def try_lancedb(db_path: str, table_name: str = "chunks"):
    if not Path(db_path).exists():
        return None
    try:
        db = lancedb.connect(db_path)
        tbl = db.open_table(table_name)
        print(f"[✓] Opened LanceDB at {db_path}, table {table_name}")
        return tbl
    except Exception as e:
        print(f"[!] LanceDB open failed: {e}")
        return None

def safe_create_lancedb_index(tbl, vector_col="embedding", metric="cosine"):
    """
    Try to create a sensible index on the Lance table. Returns (success, df_all, faiss_index).
    - success True  -> LanceDB index created (no faiss needed)
    - success False -> LanceDB index not created; returns df_all and (optional) faiss Index fallback
    """
    import inspect as _inspect
    import math as _math
    import numpy as _np

    df_all = None
    try:
        df_all = tbl.to_pandas()
    except Exception:
        try:
            # second attempt (some LanceDBs are flaky on first call)
            df_all = tbl.to_pandas()
        except Exception:
            df_all = None

    n = len(df_all) if df_all is not None else None

    # heuristics for index parameters
    if n is None:
        num_partitions, index_type, num_sub_vectors = 4, "IVF_PQ", 8
    elif n < 50:
        index_type = "IVF_FLAT"
        num_partitions = max(1, int(_math.sqrt(n)))
        num_sub_vectors = None
    else:
        index_type = "IVF_PQ"
        num_partitions = max(8, int(_math.sqrt(n)))
        num_sub_vectors = min(16, max(4, int(n // 100)))

    # ensure num_partitions < n
    if n is not None and num_partitions >= n:
        num_partitions = max(1, n - 1)

    # respect create_index signature (some LanceDB versions differ)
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

    print("[*] Trying to create LanceDB index with:", call_kwargs)
    try:
        tbl.create_index(**call_kwargs)
        print("[✓] LanceDB index created successfully.")
        return True, df_all, None
    except Exception as e:
        print("[!] LanceDB create_index failed:", repr(e))

    # Try a conservative minimal create_index call
    conservative = {k: v for k, v in {"metric": metric, "vector_column_name": vector_col, "replace": True}.items() if (allowed is None or k in allowed)}
    try:
        print("[*] Trying conservative LanceDB create_index:", conservative)
        tbl.create_index(**conservative)
        print("[✓] LanceDB index created with conservative kwargs.")
        return True, df_all, None
    except Exception as e:
        print("[!] Conservative LanceDB create_index also failed:", repr(e))

    # Lance indexing failed -> try FAISS fallback (if available and embeddings are present)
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

    # nothing worked
    if not FAISS_AVAILABLE:
        print("[!] FAISS not available in this environment; skipping FAISS fallback.")
    print("[✗] No vector index available (LanceDB and FAISS failed).")
    return False, df_all, None

def build_faiss_index_from_df(df: pd.DataFrame, index_path: str = "out/faiss_index.index"):
    os_parent = Path(index_path).parent
    os_parent.mkdir(parents=True, exist_ok=True)
    if Path(index_path).exists():
        print(f"[+] Loading existing FAISS index from {index_path}")
        return faiss.read_index(index_path)
    emb = np.vstack(df["embedding"].values).astype("float32")
    faiss.normalize_L2(emb)
    D = emb.shape[1]
    index = faiss.IndexFlatIP(D)
    index.add(emb)
    faiss.write_index(index, index_path)
    print(f"[✓] Built FAISS index (N={emb.shape[0]}, D={D}) -> {index_path}")
    return index

# ------------ Retrieval & rerank helpers (same behavior) ------------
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

def run_search_and_ensure_scores_with_fallback(table, q_emb, top_k=5, faiss_index=None, df_all_for_faiss=None):
    try:
        q = table.search(q_emb[0])
    except Exception as e:
        q = None

    if q is not None:
        try:
            rows = q.limit(top_k).to_py()
            if isinstance(rows, list):
                for r in rows:
                    if "_score" not in r:
                        r["_score"] = r.get("score") or r.get("similarity") or None
                if any(r.get("_score") is not None for r in rows):
                    return rows
        except Exception:
            pass
        try:
            df = q.limit(top_k).to_pandas()
            rows = df.to_dict(orient="records")
            for r in rows:
                if "_score" not in r:
                    r["_score"] = r.get("score") or r.get("similarity") or None
            if any(r.get("_score") is not None for r in rows):
                return rows
        except Exception:
            pass

    if faiss_index is not None and df_all_for_faiss is not None:
        print("[*] Using FAISS fallback for search.")
        rows = faiss_search(faiss_index, df_all_for_faiss, q_emb, top_k=top_k)
        if rows:
            return rows

    print("[*] No numeric scores from LanceDB; doing brute-force dot-product scoring.")
    df_all = table.to_pandas()
    if "embedding" not in df_all.columns:
        raise RuntimeError("No 'embedding' column found in table for brute-force scoring.")
    vecs = np.vstack(df_all["embedding"].values)
    if NORMALIZE_EMBED:
        norms = np.linalg.norm(vecs, axis=1, keepdims=True); norms[norms == 0] = 1.0; vecs = vecs / norms
    scores = (vecs @ q_emb[0]).astype(float)
    top_idx = np.argsort(scores)[::-1][:top_k]
    out = []
    for idx in top_idx:
        row = df_all.iloc[int(idx)].to_dict()
        row["_score"] = float(scores[int(idx)])
        out.append(row)
    return out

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

def mmr_select(candidate_embeddings: np.ndarray, query_embedding: np.ndarray,
               top_k: int = 10, lambda_param: float = 0.7) -> List[int]:
    if candidate_embeddings.size == 0:
        return []
    q = query_embedding[0] if query_embedding.ndim == 2 else query_embedding
    sims_to_query = candidate_embeddings @ q
    sims = candidate_embeddings @ candidate_embeddings.T
    N = candidate_embeddings.shape[0]
    selected = []
    candidates = set(range(N))
    first = int(np.argmax(sims_to_query))
    selected.append(first)
    candidates.remove(first)
    while len(selected) < min(top_k, N) and candidates:
        mmr_scores = []
        for idx in candidates:
            relevance = sims_to_query[idx]
            max_sim_to_selected = max(sims[idx, s] for s in selected)
            score = lambda_param * relevance - (1.0 - lambda_param) * max_sim_to_selected
            mmr_scores.append((score, idx))
        chosen = max(mmr_scores)[1]
        selected.append(chosen)
        candidates.remove(chosen)
    return selected

def normalize_scores(scores: List[float]) -> List[float]:
    if not scores:
        return []
    arr = np.array(scores, dtype=float)
    mn, mx = float(arr.min()), float(arr.max())
    if math.isclose(mx, mn):
        return [0.5 for _ in arr]
    return ((arr - mn) / (mx - mn)).tolist()

def pretty_print_results(results):
    for rank, r in enumerate(results, start=1):
        vscore = r.get("_score")
        rscore = r.get("_rerank_score")
        vscore_str = f"{vscore:.4f}" if vscore is not None else "None"
        rscore_str = f"{rscore:.4f}" if rscore is not None else "None"
        print("="*88)
        print(f"Rank {rank} | vector_score={vscore_str} | rerank_score={rscore_str}")
        meta = {k: r.get(k) for k in ("hybrid_index","sub_index","token_count") if r.get(k) is not None}
        print("meta:", meta)
        text = r.get("text") or r.get("text_preview") or ""
        print(text.strip()[:1000])
        print()

# ---------------- Core: retrieval -> Gemini (unchanged) ----------------
def retrieve_top_chunks_for_query(query, table, reranker, faiss_index=None, df_all_for_faiss=None, candidate_k=CANDIDATE_K, final_k=FINAL_K, mmr_lambda=0.7, query_emb=None):
    candidates=[]
    if query_emb is not None:
        candidates = run_search_and_ensure_scores_with_fallback(table, query_emb, top_k=candidate_k, faiss_index=faiss_index, df_all_for_faiss=df_all_for_faiss)
    else:
        try:
            q = table.search(query)
            rows = q.limit(candidate_k).to_py()
            candidates = rows
            for r in candidates:
                if "_score" not in r:
                    r["_score"] = r.get("score") or r.get("similarity") or None
        except Exception:
            candidates = []

        if not candidates:
            print("[*] Falling back to reranker-only scoring across all rows (expensive).")
            df_all_local = table.to_pandas()
            rows = df_all_local.to_dict(orient="records")
            pairs = [(query, (r.get("text") or "")) for r in rows]
            scores = []
            batch = 256
            for i in range(0, len(pairs), batch):
                batch_scores = reranker.predict(pairs[i:i+batch], show_progress_bar=False)
                scores.extend(batch_scores)
            for r, s in zip(rows, scores):
                r["_score"] = float(s)
            rows_sorted = sorted(rows, key=lambda x: x["_score"], reverse=True)[:candidate_k]
            candidates = rows_sorted

    print(f"[+] Retrieved {len(candidates)} raw candidates.")
    filtered = post_filter_candidates(candidates)
    print(f"[+] {len(filtered)} remain after post-filtering (dropped {len(candidates)-len(filtered)}).")
    if not filtered:
        filtered = candidates
    filtered = unique_candidates_by_id(filtered)

    # collect embeddings for filtered candidates
    candidate_embs = []
    valid_filtered = []
    for c in filtered:
        emb = c.get("embedding", None)
        if emb is None and df_all_for_faiss is not None:
            try:
                row = df_all_for_faiss[(df_all_for_faiss["hybrid_index"] == c.get("hybrid_index")) & (df_all_for_faiss["sub_index"] == c.get("sub_index"))].iloc[0]
                emb = np.array(row["embedding"], dtype=float)
            except Exception:
                emb = None
        if emb is None:
            continue
        candidate_embs.append(emb)
        valid_filtered.append(c)
    filtered = valid_filtered
    candidate_embs = np.vstack(candidate_embs) if candidate_embs else np.zeros((0,1))

    MMR_K = min(len(filtered), max(final_k * 4, 20))
    if candidate_embs.shape[0] > 0:
        q_vec_for_mmr = query_emb if (query_emb is not None) else np.mean(candidate_embs, axis=0, keepdims=True)
        mmr_idx = mmr_select(candidate_embeddings=candidate_embs, query_embedding=q_vec_for_mmr, top_k=MMR_K, lambda_param=mmr_lambda)
        mmr_candidates = [filtered[i] for i in mmr_idx]
    else:
        mmr_candidates = filtered

    for c in mmr_candidates:
        c["_reranker_text"] = truncate_for_reranker(c.get("text", ""), max_words=200)
    pairs = [(query, c["_reranker_text"]) for c in mmr_candidates]
    rerank_scores = reranker.predict(pairs, show_progress_bar=False) if pairs else []
    for c, s in zip(mmr_candidates, rerank_scores):
        c["_rerank_score_raw"] = float(s)
    normalized = normalize_scores(list(rerank_scores))
    for c, ns in zip(mmr_candidates, normalized):
        c["_rerank_score"] = float(ns)

    final = sorted(mmr_candidates, key=lambda x: x.get("_rerank_score_raw", 0.0), reverse=True)[:final_k]
    if not final and filtered:
        final = sorted(filtered, key=lambda x: x.get("_score", 0.0), reverse=True)[:final_k]

    return final

# ---------------- JSON-safety helper ----------------
def make_json_safe(obj):
    """
    Recursively convert numpy arrays and numpy scalar types into python native types
    so json.dumps won't fail.
    """
    # numpy array -> list
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    # numpy scalar -> python scalar
    if isinstance(obj, (np.generic,)):
        return obj.item()
    # pandas types to python native
    if isinstance(obj, (pd.Timestamp, )):
        return str(obj)
    # dict -> sanitized dict
    if isinstance(obj, dict):
        return {k: make_json_safe(v) for k, v in obj.items()}
    # list/tuple -> list of sanitized items
    if isinstance(obj, (list, tuple)):
        return [make_json_safe(v) for v in obj]
    # other simple types are fine
    return obj

# ---------------- NotebookLM-style Gemini QA ----------------
def ask_gemini_notebooklm_style(question, table, reranker, faiss_index=None, df_all_for_faiss=None,
                                model_name="gemini-2.5-flash", query_emb=None, save_context_dir: Optional[Path]=None):
    """You are an expert technical explainer and factual summarizer.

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
    top_chunks = retrieve_top_chunks_for_query(question, table, reranker,
                                               faiss_index=faiss_index, df_all_for_faiss=df_all_for_faiss,
                                               query_emb=query_emb)

    # Build context block
    context_parts = []
    for i, c in enumerate(top_chunks, start=1):
        chunk_id = f"Chunk-{i}"
        hybrid = c.get("hybrid_index")
        sub = c.get("sub_index")
        page = c.get("page") or c.get("page_num") or c.get("page_number") or c.get("doc_page") or None
        meta = f"(hybrid={hybrid}|sub={sub}" + (f"|page={page}" if page is not None else "") + ")"
        text = (c.get("text") or c.get("text_preview") or "").strip()
        excerpt = text if len(text) <= 1200 else text[:1200].rsplit(" ", 1)[0] + " ..."
        context_parts.append(f"### {chunk_id} {meta}\n{excerpt}\n")

    context_str = "\n\n".join(context_parts).strip() or "No useful context found."

    system_prompt = (
        "You are a careful research assistant using NotebookLM-style output. "
        "ONLY use the provided context chunks to answer the user's question. "
        "If the information needed to answer is not fully present, reply EXACTLY: "
        "\"I could not find that in the provided text.\" Do NOT hallucinate.\n\n"
        "Produce output in MARKDOWN with sections labeled exactly as follows:\n\n"
        "1) **Short answer:** one or two concise sentences (or the 'I could not find...' sentence).\n\n"
        "2) **Long answer:** a detailed, structured explanation. Reference specific chunks with citations like (Chunk 1) or (Chunk 2, page 5). "
        "Only assert facts verifiable in the cited chunks.\n\n"
        "3) **Supporting quotes:** bullet list of short verbatim excerpts (<=200 chars) taken from the chunks, with chunk id and page metadata, e.g. \"(Chunk 2, page 5): '...quote...'\".\n\n"
        "4) **Sources:** compact list of chunk ids and pages used.\n\n"
        "5) **Suggested follow-up questions:** up to 3 brief suggested questions.\n\n"
        "Strict rules:\n"
        "- Do not use outside knowledge. Use ONLY the context chunks below.\n"
        "- Cite chunk ids for any factual claims.\n"
        "- If chunks contradict, note the contradiction and include both supporting quotes with citations.\n"
    )

    full_prompt = f"""
System: {system_prompt}

Context chunks (do not assume anything beyond these chunks):
{context_str}

User question: {question}

Answer (MARKDOWN with sections exactly as requested above):
"""

    # Save context if requested
    if save_context_dir:
        save_context_dir.mkdir(parents=True, exist_ok=True)
        safe_chunks = [make_json_safe(c) for c in top_chunks]
        ctx_json = {"query": question, "chunks": safe_chunks}
        (save_context_dir / "retrieved_context.json").write_text(json.dumps(ctx_json, indent=2, ensure_ascii=False), encoding="utf-8")

    # Call Gemini
    client = genai.Client()
    t0 = time.time()
    resp = client.models.generate_content(model=model_name, contents=full_prompt)
    t1 = time.time()
    print(f"[+] Gemini (NotebookLM-style) call time: {(t1 - t0):.2f}s\n")
    out_text = resp.text if hasattr(resp, "text") else str(resp)
    print(out_text)

    # Save response artifacts safely
    if save_context_dir:
        try:
            (save_context_dir / "notebooklm_style_response.md").write_text(out_text, encoding="utf-8")
            resp_dict = {"text": out_text}
            for k, v in getattr(resp, "__dict__", {}).items():
                resp_dict.setdefault(k, make_json_safe(v))
            (save_context_dir / "notebooklm_style_response.json").write_text(json.dumps(resp_dict, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception as e:
            print("[!] Failed to save NotebookLM-style response:", e)

    print("\n=== CONTEXT CHUNKS (used) ===\n")
    pretty_print_results(top_chunks)
    return resp

# ---------------- CLI / main ----------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--use-existing-table", action="store_true", help="Open existing LanceDB table instead of creating from file")
    p.add_argument("--emb-file", type=str, default=None, help="Parquet/json/.npy/.npz file OR a JSON with embeddings")
    p.add_argument("--chunks-json", type=str, default=None, help="Chunks JSON for pairing with .npy/.npz or JSON-with-embeddings")
    p.add_argument("--compute-embeddings", action="store_true", help="Compute embeddings from chunks JSON using --embed-model")
    p.add_argument("--embed-model", type=str, default=EMBED_DEFAULT, help="Model to compute embeddings when needed")
    p.add_argument("--db-dir", type=str, default="./lancedb_store")
    p.add_argument("--table", type=str, default="chunks")
    p.add_argument("--query", "-q", required=True)
    p.add_argument("--model", default="gemini-2.5-flash")
    p.add_argument("--reranker-model", default=RERANKER_MODEL_DEFAULT, help="CrossEncoder reranker model to use (CLI override)")
    p.add_argument("--save-context", type=str, default=None, help="Directory to save retrieved context and Gemini outputs (optional)")
    args = p.parse_args()

    db = lancedb.connect(args.db_dir)

    df = None
    df_all = None
    faiss_index = None
    table = None

    # 1) open existing table if requested
    if args.use_existing_table:
        table = try_lancedb(args.db_dir, args.table)
        if table is None:
            raise RuntimeError("Failed to open existing LanceDB table. Check --db-dir and --table.")
        print("[+] Using existing LanceDB table for retrieval.")
    else:
        # load chunks if provided
        chunks = None
        if args.chunks_json:
            chunks = load_chunks_json(Path(args.chunks_json))

        # handle emb-file loads (npy/npz/parquet/json)
        if args.emb_file:
            emb_path = Path(args.emb_file)
            df = load_embeddings_file(emb_path, chunks=chunks)
        elif args.compute_embeddings:
            if not chunks:
                raise RuntimeError("--compute-embeddings requires --chunks-json")
            print(f"[+] Computing embeddings with model {args.embed_model} on device {DEVICE}")
            embedder = SentenceTransformer(args.embed_model, device=DEVICE)
            texts = [c.get("text","") or "" for c in chunks]
            emb = embedder.encode(texts, device=DEVICE, batch_size=64, convert_to_numpy=True, show_progress_bar=True)
            if NORMALIZE_EMBED:
                emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
            df = prepare_df_from_chunks_and_embeddings(chunks, emb)
        else:
            raise RuntimeError("No input data: supply --use-existing-table or --emb-file or --compute-embeddings with --chunks-json")

        # normalize embeddings if needed
        if NORMALIZE_EMBED:
            df = normalize_df_embeddings(df)

        # create/overwrite LanceDB table
        table = db.create_table(args.table, df, mode="overwrite")
        print(f"[+] Created LanceDB table '{args.table}' with {len(df)} rows.")
        # attempt to create index and/or build faiss fallback
        success, df_all, faiss_idx = safe_create_lancedb_index(table, vector_col="embedding", metric="cosine")
        faiss_index = faiss_idx
        print("[+] LanceDB index created?" , success)
        if df_all is None:
            try:
                df_all = table.to_pandas()
            except Exception:
                df_all = None

    # load reranker (with timing and safe handling)
    reranker_model = args.reranker_model or RERANKER_MODEL_DEFAULT
    reranker = None
    t0 = time.time()
    try:
        print(f"[*] Loading reranker model '{reranker_model}' on device {DEVICE} ...")
        reranker = CrossEncoder(reranker_model, device=DEVICE)
        t1 = time.time()
        print(f"[✓] Reranker loaded in {(t1-t0):.2f}s")
    except Exception as e:
        t1 = time.time()
        print(f"[!] Failed to load reranker '{reranker_model}' ({e}) after {(t1-t0):.2f}s")
        print("[!] Falling back to light local scoring (no reranker). Some ranking features will be disabled.")
        # define tiny fallback that approximates a score using simple dot product on small candidate set
        class TinyRerankerFallback:
            def predict(self, pairs, show_progress_bar=False):
                # pairs is list of (q, text)
                # naive fallback: 0.5 score for all
                return [0.5 for _ in pairs]
        reranker = TinyRerankerFallback()

    # try to load query_emb.npy in same directory as emb-file (optional)
    query_emb = None
    if args.emb_file:
        qpath = Path(args.emb_file).parent / "query_emb.npy"
        if qpath.exists():
            query_emb = np.load(str(qpath))
            if query_emb.ndim == 1:
                query_emb = query_emb.reshape(1, -1)
            if NORMALIZE_EMBED:
                query_emb = query_emb / np.linalg.norm(query_emb, axis=1, keepdims=True)
            print(f"[+] Loaded precomputed query embedding: {qpath}")

    save_context_dir = Path(args.save_context) if args.save_context else None

    # call Gemini with NotebookLM-style prompt
    ask_gemini_notebooklm_style(args.query, table, reranker, faiss_index=faiss_index, df_all_for_faiss=df_all, model_name=args.model, query_emb=query_emb, save_context_dir=save_context_dir)

if __name__ == "__main__":
    main()
