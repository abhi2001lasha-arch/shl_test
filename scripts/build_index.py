"""Rebuild the committed Chroma index (SHL contract, retrieval option A: committed index).

Usage: OPENAI_API_KEY=... OPENAI_BASE_URL=... python scripts/build_index.py
Embeds data/shl_product_catalog.json with text-embedding-3-small into index/chroma/.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chromadb  # noqa: E402
from chromadb.config import Settings  # noqa: E402

from app.catalog import load_catalog  # noqa: E402
from app.llm import LLM  # noqa: E402
from app.retrieval import COLLECTION, EMBED_DIM, EMBED_MODEL, INDEX_DIR, embedding_text  # noqa: E402


def main() -> None:
    llm = LLM()
    if not llm.configured:
        sys.exit("Set OPENAI_API_KEY and OPENAI_BASE_URL")
    catalog = load_catalog()
    docs = [embedding_text(it) for it in catalog.items]
    vecs = llm.embed(docs)
    assert len(vecs) == len(docs) and all(len(v) == EMBED_DIM for v in vecs), "unexpected embedding shape"
    if INDEX_DIR.exists():
        shutil.rmtree(INDEX_DIR)
    client = chromadb.PersistentClient(path=str(INDEX_DIR), settings=Settings(anonymized_telemetry=False))
    col = client.create_collection(
        COLLECTION,
        metadata={"embedding_model": EMBED_MODEL, "embedding_dimensions": EMBED_DIM, "hnsw:space": "cosine"},
    )
    col.add(ids=[str(it.idx) for it in catalog.items], embeddings=vecs, documents=docs)
    print(f"indexed {col.count()} items into {INDEX_DIR}")


if __name__ == "__main__":
    main()
