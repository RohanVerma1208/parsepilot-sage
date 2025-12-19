import pandas as pd
df = pd.read_parquet("out/chunks.parquet")
print("Unique pdf_id values:", df['pdf_id'].unique().tolist())