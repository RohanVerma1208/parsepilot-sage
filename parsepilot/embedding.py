#!/usr/bin/env python3
"""
embedding.py — ParsePilot-compatible embedding + exports.

Reads:
  data/users/{user_id}/sessions/{session_id}/work/chunks.json
Writes (under work/):
  embeddings.npy
  chunks.parquet
  embeddings.jsonl
  embedding_summary.json
  lancedb_store/   (LanceDB table + index)

Also supports the original CLI style:
  --chunks <path> --out-dir <dir> --model <name> --batch-size N
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
from pathlib import Path
from typing import Optional, Tuple, List, Dict

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
import tempfile

# Optional Faiss (fallback index)
try:
    import faiss  # type: ignore
    FAISS_AVAILABLE = True
except Exception:
    FAISS_AVAILABLE = False

# LanceDB (required for lance store)
import lancedb

# ---------------- Defaults / Tunables ----------------
DEFAULT_CHUNKS = "chunks_e5_compatible.json"
DEFAULT_DB_DIR = "lancedb_store"
EMBED_MODEL = "intfloat/e5-large-v2"
BATCH_SIZE = 64
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NORMALIZE_EMBED = True


# ---------------- Utilities ----------------
def atomic_write(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=str(path.parent), delete=False) as tf:
        tf.write(data)
        tmp = Path(tf.name)
    tmp.replace(path)


def load_chunks(path: Path) -> List[Dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    chunks = data.get("chunks", [])
    if not isinstance(chunks, list) or len(chunks) == 0:
        raise RuntimeError(f"No chunks found in {path}")
    return chunks


def compute_embeddings(model: SentenceTransformer, texts: List[str], batch_size: int = 64) -> np.ndarray:
    # E5 best practice: prefix documents with "passage: "
    texts = [f"passage: {t}" for t in texts]
    emb = model.encode(
        texts,
        device=DEVICE,
        batch_size=batch_size,
        convert_to_numpy=True,
        show_progress_bar=True
    )
    if NORMALIZE_EMBED:
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        emb = emb / norms
    return emb.astype("float32")


def prepare_dataframe(chunks: List[Dict], embeddings: np.ndarray) -> pd.DataFrame:
    texts = [c.get("text", "") for c in chunks]
    df = pd.DataFrame({
        "text": texts,
        "hybrid_index": [c.get("hybrid_index") for c in chunks],
        "sub_index": [c.get("sub_index") for c in chunks],
        "token_count": [c.get("token_count") for c in chunks],
        "doc_items_refs": [c.get("doc_items_refs", []) for c in chunks],
        "embedding": [e.tolist() for e in embeddings],
    })
    return df


# ------------ Safe LanceDB index creation -------------
def safe_create_lancedb_index(tbl, vector_col="embedding", metric="cosine") -> Tuple[bool, Optional[pd.DataFrame], Optional[object]]:
    # Read back for heuristics
    try:
        df_all = tbl.to_pandas()
    except Exception:
        df_all = None

    n = len(df_all) if df_all is not None else None

    # Heuristics
    if n is None:
        num_partitions = 4
        index_type = "IVF_PQ"
        num_sub_vectors = 8
    elif n < 50:
        index_type = "IVF_FLAT"
        num_partitions = max(1, int(math.sqrt(n)))
        num_sub_vectors = None
    else:
        index_type = "IVF_PQ"
        num_partitions = max(8, int(math.sqrt(n)))
        num_sub_vectors = min(16, max(4, int(n // 100)))

    if n is not None and num_partitions >= n:
        num_partitions = max(1, n - 1)

    try:
        sig = inspect.signature(tbl.create_index)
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

    print("Trying LanceDB.create_index with:", call_kwargs)
    try:
        tbl.create_index(**call_kwargs)
        print("LanceDB index created successfully.")
        return True, df_all, None
    except Exception as e:
        print("LanceDB index creation failed:", repr(e))

    fallback_kwargs = {k: v for k, v in {"metric": metric, "vector_column_name": vector_col, "replace": True}.items() if (allowed is None or k in allowed)}
    try:
        print("Trying conservative create_index:", fallback_kwargs)
        tbl.create_index(**fallback_kwargs)
        print("LanceDB index created with conservative kwargs.")
        return True, df_all, None
    except Exception as e:
        print("Conservative index creation also failed:", repr(e))

    if FAISS_AVAILABLE and df_all is not None and "embedding" in df_all.columns:
        try:
            emb = np.vstack(df_all["embedding"].values).astype("float32")
            faiss.normalize_L2(emb)
            D = emb.shape[1]
            index = faiss.IndexFlatIP(D)
            index.add(emb)
            print(f"Built Faiss fallback index (N={len(emb)}, D={D}).")
            return False, df_all, index
        except Exception as e:
            print("Failed to build Faiss fallback:", repr(e))
            return False, df_all, None
    else:
        if not FAISS_AVAILABLE:
            print("Faiss not available; skipping Faiss fallback.")
        return False, df_all, None


# ----------------- Main embedding + exports -----------------
def run_pipeline(
    chunks_path: Path,
    out_dir: Path,
    model_name: str = EMBED_MODEL,
    batch_size: int = BATCH_SIZE,
    save_npy: bool = True,
    save_parquet: bool = True,
    save_jsonl: bool = True,   # <- default ON per your ask
):
    print("Loading chunks from:", chunks_path)
    chunks = load_chunks(chunks_path)
    texts = [c.get("text", "") or "" for c in chunks]
    if len(texts) == 0:
        raise RuntimeError("All chunks are empty.")

    print("Loading embedding model:", model_name, "device:", DEVICE)
    model = SentenceTransformer(model_name, device=DEVICE)

    print(f"Computing embeddings ... (N={len(texts)})")
    embeddings = compute_embeddings(model, texts, batch_size=batch_size)

    print("Preparing DataFrame ...")
    df = prepare_dataframe(chunks, embeddings)

    print("Connecting to LanceDB at:", out_dir)
    db = lancedb.connect(str(out_dir))

    print("Creating table 'chunks' (mode=overwrite) ...")
    table = db.create_table("chunks", df, mode="overwrite")
    print("Table created, rows:", len(df))

    success, df_all, faiss_index = safe_create_lancedb_index(table, vector_col="embedding", metric="cosine")
    print("Index creation success (LanceDB):", success)

    summary = {
        "rows": int(len(df)),
        "lance_index_created": bool(success),
        "faiss_fallback_built": bool(faiss_index is not None),
        "embedding_dim": int(embeddings.shape[1]) if embeddings.size else None,
        "model": model_name,
        "device": DEVICE,
        "batch_size": int(batch_size),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "embedding_summary.json"
    atomic_write(summary_path, json.dumps(summary, indent=2).encode("utf-8"))
    print("Wrote:", summary_path)

    if save_npy:
        emb_path = out_dir / "embeddings.npy"
        np.save(str(emb_path), embeddings.astype("float32"))
        print("Wrote:", emb_path)

    if save_parquet:
        parquet_path = out_dir / "chunks.parquet"
        df.to_parquet(parquet_path, index=False)
        print("Wrote:", parquet_path)

    if save_jsonl:
        jsonl_path = out_dir / "embeddings.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as fh:
            for _, row in df.iterrows():
                obj = {
                    "hybrid_index": row.get("hybrid_index"),
                    "sub_index": row.get("sub_index"),
                    "text": row.get("text"),
                    "token_count": int(row.get("token_count")) if pd.notna(row.get("token_count")) else None,
                    "embedding": row.get("embedding"),
                }
                fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
        print("Wrote:", jsonl_path)

    print("Embedding export pipeline completed.")
    return {
        "summary_path": str(summary_path),
        "embeddings_npy": str(out_dir / "embeddings.npy") if save_npy else None,
        "parquet": str(out_dir / "chunks.parquet") if save_parquet else None,
        "jsonl": str(out_dir / "embeddings.jsonl") if save_jsonl else None,
    }


# ----------------- Session wrapper -----------------
def session_paths(user_id: str, session_id: str) -> Dict[str, Path]:
    base = Path("data") / "users" / user_id / "sessions" / session_id / "work"
    return {
        "chunks": base / "chunks.json",
        "out_dir": base / "lancedb_store",
    }


def run_for_session(user_id: str, session_id: str):
    paths = session_paths(user_id, session_id)
    out = run_pipeline(
        chunks_path=paths["chunks"],
        out_dir=paths["out_dir"],
        model_name=EMBED_MODEL,
        batch_size=BATCH_SIZE,
        save_npy=True,
        save_parquet=True,
        save_jsonl=True,
    )
    # Also mirror core exports at work/ root for convenience (npy/parquet/jsonl/summary)
    # by copying from lancedb_store to work/ if you prefer to have them directly under work/.
    # Here we just leave them inside lancedb_store to keep it tidy.


# ----------------- CLI -----------------
def parse_args():
    p = argparse.ArgumentParser(description="Produce and export embeddings to LanceDB + files")
    # Session-aware args
    p.add_argument("--user_id", type=str, help="User ID (ParsePilot session mode)")
    p.add_argument("--session_id", type=str, help="Session ID (ParsePilot session mode)")
    # Classic args (still supported)
    p.add_argument("--chunks", type=str, default=DEFAULT_CHUNKS, help="path to chunks json")
    p.add_argument("--out-dir", type=str, default=DEFAULT_DB_DIR, help="output directory / LanceDB store")
    p.add_argument("--model", type=str, default=EMBED_MODEL, help="embedding model name")
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--no-npy", dest="save_npy", action="store_false", help="do not save embeddings.npy (default: save)")
    p.add_argument("--no-parquet", dest="save_parquet", action="store_false", help="do not save parquet (default: save)")
    p.add_argument("--save-jsonl", action="store_true", help="save embeddings as JSON Lines (default off in classic mode)")
    return p.parse_args()


def main():
    args = parse_args()

    # Session mode (preferred for backend)
    if args.user_id and args.session_id:
        run_for_session(args.user_id, args.session_id)
        return

    # Classic mode (backwards compatibility)
    out = run_pipeline(
        chunks_path=Path(args.chunks),
        out_dir=Path(args.out_dir),
        model_name=args.model,
        batch_size=args.batch_size,
        save_npy=args.save_npy,
        save_parquet=args.save_parquet,
        save_jsonl=args.save_jsonl,
    )
    print("Done. Paths:")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
