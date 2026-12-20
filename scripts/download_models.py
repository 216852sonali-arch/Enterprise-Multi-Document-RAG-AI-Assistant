"""Pre-download the free local models once (internet needed only for this step).

    python scripts/download_models.py            # MiniLM embeddings + MS-MARCO cross-encoder
    python scripts/download_models.py --bge-m3   # also BAAI/bge-m3 (~2 GB) for EMBEDDING_BACKEND=bge_m3
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from enterprise_rag.config import Settings  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--bge-m3", action="store_true")
args = ap.parse_args()

s = Settings.from_env()
from sentence_transformers import CrossEncoder, SentenceTransformer  # noqa: E402

for name in [s.embedding_model] + (["BAAI/bge-m3"] if args.bge_m3 else []):
    print("Downloading", name)
    SentenceTransformer(name)
print("Downloading", s.reranker_model)
CrossEncoder(s.reranker_model)
print("Done. Local models now work offline (Gemini features still need the API).")
