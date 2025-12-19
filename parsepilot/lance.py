# inspect_lancedb.py
import os
import numpy as np
import pandas as pd
import lancedb
from pathlib import Path

DB_DIR = "lancedb_store"
TABLE_NAME = "chunks"

def main():
    print("Connecting to LanceDB at:", DB_DIR)
    db = lancedb.connect(DB_DIR)

    # 1. list tables robustly (works across versions)
    try:
        tables = db.list_tables()
    except AttributeError:
        # alternate method name in some releases
        try:
            tables = db.table_names()
        except Exception:
            # last resort: look at files on disk
            p = Path(DB_DIR)
            tables = [f.stem for f in p.glob("*.lance")] if p.exists() else []
    print("Tables:", tables)

    if TABLE_NAME not in tables:
        print(f"Table '{TABLE_NAME}' not found. Available: {tables}")
        return

    # 2. open table (try a couple of APIs)
    try:
        table = db.open_table(TABLE_NAME)
    except AttributeError:
        try:
            table = db.table(TABLE_NAME)
        except Exception as e:
            raise RuntimeError("Cannot open table: " + repr(e))

    # 3. get pandas dataframe (preferred)
    try:
        df = table.to_pandas()
    except Exception:
        try:
            df = table.to_df()
        except Exception:
            raise RuntimeError("Table cannot be converted to pandas DataFrame on this LanceDB version.")

    print(f"Table rows: {len(df)}")
    print("Columns:", list(df.columns))

    # 4. preview top rows
    pd.set_option("display.max_colwidth", 400)
    print("\n=== HEAD (first 5 rows) ===")
    print(df.head(5).to_string(index=False))

    # 5. inspect embedding shape (if present)
    if "embedding" in df.columns and len(df) > 0:
        first_emb = df["embedding"].iloc[0]
        emb_arr = np.array(first_emb, dtype=float)
        print("\nEmbedding vector shape example:", emb_arr.shape)
        # sample distribution
        print("Embedding dtype:", emb_arr.dtype, "min/max:", float(emb_arr.min()), float(emb_arr.max()))

    # 6. export preview to CSV for manual viewing
    out_csv = "lancedb_chunks_preview.csv"
    df.head(200).to_csv(out_csv, index=False)
    print(f"\nWrote preview CSV: {out_csv}")

if __name__ == "__main__":
    main()
