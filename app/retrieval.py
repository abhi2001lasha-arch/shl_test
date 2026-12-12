"""Hybrid retrieval over the catalog: BM25 (always available) + Chroma vectors (when available).

Results from the two retrievers are merged with reciprocal rank fusion, which needs no
score calibration between them. If the embedding endpoint is down, or no index exists,
retrieval degrades to BM25 alone instead of failing the request.
"""
from __future__ import annotations

import logging
import math
import threading
from collections import Counter
from pathlib import Path

from .catalog import Catalog, Item, tokenize
from .llm import defuse

log = logging.getLogger(__name__)

INDEX_DIR = Path(__file__).resolve().parent.parent / "index" / "chroma"
COLLECTION = "shl_catalog"
EMBED_MODEL = "text-embedding-3-small"
EMBED_DIM = 1536
RRF_K = 60


def embedding_text(it: Item) -> str:
    """Exact text embedded for an item (also stored as the Chroma document).

    Defused up front so the stored document is byte-identical to what the gateway embedded.
    """
    return defuse(
        f"{it.name}\nTest type: {', '.join(it.keys)}\n"
        f"Job levels: {', '.join(it.job_levels)}\n{it.description.strip()}"
    )


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.4, b: float = 0.7):
        self.k1, self.b = k1, b
        self.tfs = [Counter(d) for d in docs]
        self.lens = [len(d) for d in docs]
        self.avg = sum(self.lens) / max(len(docs), 1)
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> list[float]:
        out = []
        for tf, ln in zip(self.tfs, self.lens):
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * ln / self.avg)
            for t in query:
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + norm)
            out.append(s)
        return out


class VectorIndex:
    """Thin wrapper over an embedded Chroma collection. All failures are swallowed and logged."""

    def __init__(self, catalog: Catalog, llm):
        self.catalog, self.llm = catalog, llm
        self.collection = None
        self._lock = threading.Lock()

    @staticmethod
    def _client(path: Path | None):
        import chromadb
        from chromadb.config import Settings

        settings = Settings(anonymized_telemetry=False)
        if path is not None:
            return chromadb.PersistentClient(path=str(path), settings=settings)
        return chromadb.EphemeralClient(settings=settings)

    def load_or_build(self) -> None:
        """Use the committed index if present and complete, else embed the catalog in memory."""
        try:
            if (INDEX_DIR / "chroma.sqlite3").exists():
                col = self._client(INDEX_DIR).get_collection(COLLECTION)
                if col.count() == len(self.catalog):
                    self.collection = col
                    log.info("vector index loaded from %s", INDEX_DIR)
                    return
                log.warning("committed index has %d records, catalog has %d; rebuilding in memory",
                            col.count(), len(self.catalog))
            col = self._client(None).get_or_create_collection(
                COLLECTION, metadata={"embedding_model": EMBED_MODEL, "embedding_dimensions": EMBED_DIM, "hnsw:space": "cosine"}
            )
            docs = [embedding_text(it) for it in self.catalog.items]
            vecs = self.llm.embed(docs)
            col.add(ids=[str(it.idx) for it in self.catalog.items], embeddings=vecs, documents=docs)
            self.collection = col
            log.info("vector index built in memory (%d items)", len(docs))
        except Exception as e:  # noqa: BLE001 - retrieval must never take the service down
            log.warning("vector index unavailable, using BM25 only: %s", e)

    def search(self, queries: list[str], k: int) -> list[list[int]]:
        if self.collection is None or not queries:
            return []
        try:
            # Short timeout: a slow embedding call must not eat the 30 s turn budget; BM25 still answers.
            vecs = self.llm.embed(queries, timeout=4.0)
            res = self.collection.query(query_embeddings=vecs, n_results=k)
            return [[int(i) for i in ids] for ids in res["ids"]]
        except Exception as e:  # noqa: BLE001
            log.warning("vector search failed, BM25 only for this call: %s", e)
            return []


class Retriever:
    def __init__(self, catalog: Catalog, vectors: VectorIndex | None = None):
        self.catalog = catalog
        self.vectors = vectors
        docs = []
        for it in catalog.items:
            # Name is repeated so that title matches dominate long descriptions.
            text = " ".join([it.name] * 3 + list(it.keys) + list(it.job_levels) + [it.description])
            docs.append(tokenize(text))
        self.bm25 = BM25(docs)

    def bm25_rank(self, query: str, k: int) -> list[int]:
        q = tokenize(query)
        if not q:
            return []
        s = self.bm25.scores(q)
        order = sorted(range(len(s)), key=lambda i: -s[i])
        return [i for i in order[:k] if s[i] > 0]

    def search(self, queries: list[str], k: int = 30, per_query: int = 15) -> list[Item]:
        """Fuse BM25 and vector rankings for several queries into one candidate list."""
        queries = [q for q in dict.fromkeys(q.strip() for q in queries) if q]
        if not queries:
            return []
        rankings = [self.bm25_rank(q, per_query) for q in queries]
        if self.vectors is not None:
            rankings += self.vectors.search(queries, per_query)
        fused: dict[int, float] = {}
        for ranking in rankings:
            for rank, idx in enumerate(ranking):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (RRF_K + rank + 1)
        order = sorted(fused, key=lambda i: -fused[i])[:k]
        return [self.catalog.items[i] for i in order]
