"""v2: pretrained multilingual embeddings in a vector database, still local and free.

- Embeddings: fastembed (ONNX, CPU) with a pretrained multilingual model
  downloaded once from Hugging Face. No API key, no per-query cost.
- Vector DB: Qdrant in local mode (in-process, same API as a Qdrant server).
- RBAC: the role is a payload filter inside the vector query, so documents the
  role may not see are never scored, the same guarantee as the v1 index.
- Same interface as v1: search(query, role, k) -> [(doc, score)], plus `idf`.

Optional dependencies: pip install "qdrant-client[fastembed]"
"""

from __future__ import annotations

import math
from functools import lru_cache

from .corpus import DOCS
from .retrieval import TfidfIndex
from .semantic import _expand_text as _expand_query_text

MODELS = {
    # name: (fastembed id, query prefix, passage prefix)
    "minilm": ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "", ""),
    "e5-large": ("intfloat/multilingual-e5-large", "query: ", "passage: "),
}


@lru_cache(maxsize=None)
def _embedder(model_id: str):
    from fastembed import TextEmbedding

    return TextEmbedding(model_id)


class VectorIndex:
    def __init__(self, model: str = "minilm", docs=DOCS, expand: bool = False, path: str = ":memory:"):
        from qdrant_client import QdrantClient, models

        self.models = models
        self.docs = {d.id: d for d in docs}
        self.model_id, self.q_prefix, p_prefix = MODELS[model]
        self.expand = expand
        self.idf = TfidfIndex(docs).idf  # Copilot reads idf for its coverage diagnostic
        self._cache: dict[str, list[float]] = {}
        vecs = list(_embedder(self.model_id).embed([p_prefix + d.title + ". " + d.body for d in docs]))
        self.client = QdrantClient(path) if path != ":memory:" else QdrantClient(":memory:")
        self.client.create_collection(
            "docs", vectors_config=models.VectorParams(size=len(vecs[0]), distance=models.Distance.COSINE))
        self.client.upsert("docs", points=[
            models.PointStruct(id=i, vector=list(map(float, v)), payload={"doc_id": d.id, "roles": list(d.roles)})
            for i, (d, v) in enumerate(zip(docs, vecs))])

    def _qvec(self, query: str) -> list[float]:
        text = _expand_query_text(query) if self.expand else query
        if text not in self._cache:
            self._cache[text] = list(map(float, next(iter(_embedder(self.model_id).embed([self.q_prefix + text])))))
        return self._cache[text]

    def search(self, query: str, role: str, k: int = 3):
        m = self.models
        res = self.client.query_points(
            "docs", query=self._qvec(query), limit=k, with_payload=True,
            query_filter=m.Filter(must=[m.FieldCondition(key="roles", match=m.MatchValue(value=role))]))
        return [(self.docs[p.payload["doc_id"]], round(p.score, 4)) for p in res.points]


class RrfIndex:
    """Hybrid: reciprocal rank fusion of a sparse and a dense index.

    Ranking uses RRF (1 / (60 + rank)); the confidence returned is the dense
    index's cosine for that doc, so the escalation threshold keeps one meaning.
    """

    def __init__(self, sparse, dense, k_rrf: int = 60, depth: int = 10):
        self.sparse, self.dense, self.k_rrf, self.depth = sparse, dense, k_rrf, depth
        self.idf = dense.idf

    def search(self, query: str, role: str, k: int = 3):
        fused: dict[str, float] = {}
        dense_score: dict[str, float] = {}
        docs = {}
        for idx in (self.sparse, self.dense):
            for rank, (d, s) in enumerate(idx.search(query, role, k=self.depth), start=1):
                fused[d.id] = fused.get(d.id, 0.0) + 1.0 / (self.k_rrf + rank)
                docs[d.id] = d
                if idx is self.dense:
                    dense_score[d.id] = s
        order = sorted(fused, key=lambda i: -fused[i])[:k]
        return [(docs[i], dense_score.get(i, 0.0)) for i in order]
