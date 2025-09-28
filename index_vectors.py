"""
index_vectors.py
Builds a TF-IDF vectorizer from data/floats.parquet and saves metadata + vectorizer.
Produces data/meta.pkl with: {'docs': docs, 'df': df, 'vectorizer': vectorizer, 'doc_matrix': doc_matrix}
"""
import pathlib, pickle
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

DATA = pathlib.Path("data")
p = DATA / "floats.parquet"
if not p.exists():
    raise SystemExit("Run ingest_argo.py first to create data/floats.parquet")

import pandas as pd
df = pd.read_parquet(p)

# Create simple text snippets for each float
docs = []
for _, r in df.iterrows():
    docs.append(f"float {int(r['float_id'])} at {r['lat']:.3f},{r['lon']:.3f}; levels {r['n_levels']}; depth {r['min_depth']:.1f}-{r['max_depth']:.1f}")

# Build TF-IDF
vectorizer = TfidfVectorizer()
doc_matrix = vectorizer.fit_transform(docs)  # shape (n_docs, n_features)

# Save meta
meta = {"docs": docs, "df": df.reset_index(drop=True), "vectorizer": vectorizer, "doc_matrix": doc_matrix}
with open(DATA / "meta.pkl", "wb") as f:
    # Cannot pickle sparse matrix along with vectorizer directly in some environments,
    # so we will pickle vectorizer + docs + df, and separately save doc_matrix as npz
    pickle.dump({"docs": docs, "df": df.reset_index(drop=True), "vectorizer": vectorizer}, f)

import scipy.sparse
scipy.sparse.save_npz(DATA / "doc_matrix.npz", doc_matrix)

print("Indexed", len(docs), "documents -> data/meta.pkl and data/doc_matrix.npz")
