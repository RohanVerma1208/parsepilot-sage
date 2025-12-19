#!/usr/bin/env python3
"""
agent1_em_lance_resolve.py (Plan B)

- Ingests chunks JSON, generates embeddings, writes to LanceDB (robust index attempts).
- Query-time pipeline:
    * get top CANDIDATE_K candidates from LanceDB,
    * post-filter noisy caption/citation fragments,
    * deduplicate + MMR diversify,
    * truncate and re-rank with a Cross-Encoder,
    * return FINAL_K results with both _score (vector) and _rerank_score (cross-encoder).
"""

import json
import inspect
from pathlib import Path
import re
import math
import numpy as np
import pandas as pd
import torch
from typing import List
from sentence_transformers import SentenceTransformer, CrossEncoder
import lancedb

# --------------- Config ---------------
CHUNKS_JSON = Path("chunks_e5_compatible.json")
DB_DIR = "lancedb_store"
TABLE_NAME = "chunks"
EMBED_MODEL = "intfloat/e5-large-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"  # Plan B: cross-encoder
BATCH_SIZE = 64
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NORMALIZE_EMBED = True

# Retrieval tuning
CANDIDATE_K = 50   # how many candidates to fetch from LanceDB for reranking
FINAL_K = 5        # how many to return after reranking
MIN_TOKENS_RETRIEVAL = 20  # drop very short candidates
# --------------------------------------

# simple noise regexes reused for post-filtering
CITATION_RE = re.compile(r"\[[0-9,\s\-–]+\]")
PAREN_CITE_RE = re.compile(r"\([A-Za-z][A-Za-z\-\s]+ et al\.,?\s*\d{4}\)")
FIG_TABLE_RE = re.compile(r"\b(Fig(?:ure)?\.?|Table)\s*\d+", re.IGNORECASE)
IMAGE_PLACEHOLDER_RE = re.compile(r"<!--\s*image\s*-->", re.IGNORECASE)

def load_chunks(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("chunks", [])

def compute_embeddings(model, texts, batch_size=64):
    return model.encode(texts, device=DEVICE, batch_size=batch_size, convert_to_numpy=True, show_progress_bar=True)

def prepare_dataframe(chunks, embeddings):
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

def robust_create_index(table, col_name="embedding", preferred_metric="cosine"):
    attempts = []
    try:
        sig = inspect.signature(table.create_index)
        params = list(sig.parameters.keys())
    except Exception:
        sig = None
        params = []

    patterns = [
        ("col_only", lambda: table.create_index(col_name)),
        ("col_metric_kw", lambda: table.create_index(col_name, metric=preferred_metric)),
        ("metric_col_pos", lambda: table.create_index(preferred_metric, col_name)),
        ("metric_col_kw", lambda: table.create_index(metric=preferred_metric, column=col_name)),
        ("col_metric_named", lambda: table.create_index(column=col_name, metric=preferred_metric)),
        ("method_metric", lambda: table.create_index(col_name, method="HNSW", metric=preferred_metric)),
    ]

    for name, fn in patterns:
        try:
            fn()
            print(f"create_index succeeded with pattern: {name}")
            return True
        except Exception as e:
            attempts.append((name, repr(e)))

    print("Index creation attempts failed. Details:")
    for name, err in attempts:
        print(f"  - {name} => {err}")
    return False

def run_search_and_ensure_scores(table, q_emb, top_k=5):
    """
    Run a vector search, accept different LanceDB result shapes,
    and ensure each returned dict has '_score' numeric field.
    Returns list[dict].
    """
    q = None
    try:
        q = table.search(q_emb[0])
    except Exception as e:
        print("table.search(...) raised:", e)
        q = None

    rows = None
    if q is not None:
        # Try to_py()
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

        # Try to_pandas() preferred over to_df()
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

        # Try to_df() as older fallback
        try:
            df = q.limit(top_k).to_df()
            rows = df.to_dict(orient="records")
            for r in rows:
                if "_score" not in r:
                    r["_score"] = r.get("score") or r.get("similarity") or None
            if any(r.get("_score") is not None for r in rows):
                return rows
        except Exception:
            pass

    # Final fallback: brute-force scoring using stored embeddings
    print("No numeric scores returned by LanceDB; computing scores by dot-product from stored embeddings.")
    try:
        df_all = table.to_pandas() if hasattr(table, "to_pandas") else table.to_df()
    except Exception as e:
        try:
            df_all = table.to_df()
        except Exception as ee:
            raise RuntimeError("Unable to fetch table rows for fallback scoring: " + repr(ee)) from ee

    if "embedding" not in df_all.columns:
        raise RuntimeError("No 'embedding' column found in table for fallback scoring.")

    vecs = np.vstack(df_all["embedding"].values)  # shape (N, D)
    # compute dot product (assumes L2-normalized embeddings)
    scores = (vecs @ q_emb[0]).astype(float)
    top_idx = np.argsort(scores)[::-1][:top_k]
    out = []
    for idx in top_idx:
        row = df_all.iloc[int(idx)].to_dict()
        row["_score"] = float(scores[int(idx)])
        out.append(row)
    return out

# ----------------- Plan B: post-filter + cross-encoder reranker -----------------
def clean_text_quick(text: str) -> str:
    """Small normalization used for post-filtering (keeps text for reranker)."""
    t = text or ""
    t = IMAGE_PLACEHOLDER_RE.sub("", t)
    t = CITATION_RE.sub("", t)
    t = PAREN_CITE_RE.sub("", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

def candidate_is_noisy(candidate: dict) -> bool:
    """Return True if a candidate chunk is likely noisy and should be dropped."""
    txt = (candidate.get("text") or candidate.get("text_preview") or "").strip()
    if not txt:
        return True
    txt_clean = clean_text_quick(txt)
    token_count = len(txt_clean.split())
    if token_count < MIN_TOKENS_RETRIEVAL:
        return True
    if FIG_TABLE_RE.search(txt_clean) and token_count < (MIN_TOKENS_RETRIEVAL + 30):
        return True
    # bracket-only citation lines
    if re.fullmatch(r"\s*\[?[0-9,\s\-–]+\]?\s*$", txt_clean):
        return True
    return False

def post_filter_candidates(candidates):
    """Clean and remove obviously noisy candidates, return list of cleaned candidate dicts."""
    out = []
    for c in candidates:
        txt = c.get("text") or c.get("text_preview") or ""
        txt_clean = clean_text_quick(txt)
        if candidate_is_noisy({"text": txt_clean}):
            continue
        c2 = dict(c)  # shallow copy
        c2["text"] = txt_clean
        c2["token_count"] = len(txt_clean.split())
        out.append(c2)
    return out

def rerank_with_cross_encoder(query: str, candidates: list, reranker: CrossEncoder, top_k=FINAL_K):
    """Rerank candidates with cross-encoder; returns top_k list with _rerank_score attached."""
    if not candidates:
        return []
    pairs = [(query, c["text"]) for c in candidates]
    scores = reranker.predict(pairs, show_progress_bar=False)  # higher is better
    for c, s in zip(candidates, scores):
        c["_rerank_score"] = float(s)
    candidates_sorted = sorted(candidates, key=lambda x: x["_rerank_score"], reverse=True)
    return candidates_sorted[:top_k]

# =========================
# Dedup / MMR / truncation utilities
# =========================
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
    """
    candidate_embeddings: (N, D)
    query_embedding: (D,) or (1, D)
    Return list of selected indices
    """
    if candidate_embeddings.size == 0:
        return []
    if query_embedding.ndim == 2:
        q = query_embedding[0]
    else:
        q = query_embedding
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

# ----------------------------------------------------------------------------- 
def main():
    print("Loading chunks from:", CHUNKS_JSON)
    chunks = load_chunks(CHUNKS_JSON)
    if not chunks:
        raise RuntimeError("No chunks in JSON - run chunker first.")

    texts = [c.get("text","") or "" for c in chunks]

    print("Loading embedding model:", EMBED_MODEL, "device:", DEVICE)
    model = SentenceTransformer(EMBED_MODEL, device=DEVICE)

    print("Computing embeddings ...")
    embeddings = compute_embeddings(model, texts, batch_size=BATCH_SIZE)

    if NORMALIZE_EMBED:
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms==0] = 1.0
        embeddings = embeddings / norms

    print("Preparing DataFrame ...")
    df = prepare_dataframe(chunks, embeddings)

    print("Connecting to LanceDB at:", DB_DIR)
    db = lancedb.connect(DB_DIR)

    print(f"Creating table '{TABLE_NAME}' (mode=overwrite) ...")
    table = db.create_table(TABLE_NAME, df, mode="overwrite")
    print("Table created, rows:", len(df))

    created = robust_create_index(table, col_name="embedding", preferred_metric="cosine")
    print("Index creation success:", created)

    # Load reranker (cross-encoder)
    print("Loading reranker:", RERANKER_MODEL)
    reranker = CrossEncoder(RERANKER_MODEL, device=DEVICE)

    # Example query
    query = "what is the oil spill technique?"
    print("\nExample query:", query)
    q_emb = model.encode([query], device=DEVICE, convert_to_numpy=True)
    if NORMALIZE_EMBED:
        q_emb = q_emb / np.linalg.norm(q_emb, axis=1, keepdims=True)

    # Step 1: get candidate set from LanceDB (CANDIDATE_K)
    print(f"Fetching top {CANDIDATE_K} candidates from LanceDB...")
    candidates = run_search_and_ensure_scores(table, q_emb, top_k=CANDIDATE_K)
    print(f"Retrieved {len(candidates)} raw candidates.")

    # Step 2: post-filter noisy fragments
    filtered = post_filter_candidates(candidates)
    print(f"{len(filtered)} candidates remain after post-filtering (dropped {len(candidates)-len(filtered)}).")

    # If nothing left after strict filtering, fall back to unfiltered top-CANDIDATE_K
    if not filtered:
        print("Post-filtering removed all candidates — falling back to raw candidates for rerank.")
        filtered = candidates

    # ===== Improved selection + rerank flow =====
    # 1) de-duplicate exact hybrid/sub pairs
    filtered = unique_candidates_by_id(filtered)

    # 2) obtain candidate embeddings (try candidate dict first, then df lookup)
    candidate_embs = []
    valid_filtered = []
    for c in filtered:
        emb = c.get("embedding", None)
        if emb is None:
            try:
                row = df[(df["hybrid_index"] == c.get("hybrid_index")) & (df["sub_index"] == c.get("sub_index"))].iloc[0]
                emb = np.array(row["embedding"], dtype=float)
            except Exception:
                emb = None
        if emb is None:
            # skip if no embedding available
            continue
        candidate_embs.append(emb)
        valid_filtered.append(c)
    filtered = valid_filtered
    candidate_embs = np.vstack(candidate_embs) if candidate_embs else np.zeros((0, 1))

    # 3) run MMR to pick a diverse shortlist for reranking
    MMR_K = min(len(filtered), max(FINAL_K * 4, 20))
    if candidate_embs.shape[0] > 0 and MMR_K > 0:
        mmr_idx = mmr_select(candidate_embeddings=candidate_embs, query_embedding=q_emb, top_k=MMR_K, lambda_param=0.7)
        mmr_candidates = [filtered[i] for i in mmr_idx]
    else:
        mmr_candidates = filtered

    # 4) truncate for reranker and call it
    for c in mmr_candidates:
        c["_reranker_text"] = truncate_for_reranker(c.get("text", ""), max_words=200)

    pairs = [(query, c["_reranker_text"]) for c in mmr_candidates]
    if pairs:
        rerank_scores = reranker.predict(pairs, show_progress_bar=False)
    else:
        rerank_scores = []

    for c, s in zip(mmr_candidates, rerank_scores):
        c["_rerank_score_raw"] = float(s)
    normalized = normalize_scores(list(rerank_scores))
    for c, ns in zip(mmr_candidates, normalized):
        c["_rerank_score"] = float(ns)

    # 5) pick final by raw rerank score (preserves ordering)
    final = sorted(mmr_candidates, key=lambda x: x.get("_rerank_score_raw", 0.0), reverse=True)[:FINAL_K]
    # If reranker didn't run, fall back to vector score ordering
    if not final and filtered:
        final = sorted(filtered, key=lambda x: x.get("_score", 0.0), reverse=True)[:FINAL_K]

    print(f"Returning top {len(final)} after reranking.\n")
    # ===== end improved flow =====

    # Print results with both vector score and rerank score
    pretty_print_results(final)

if __name__ == "__main__":
    main()
