"""
Local NumPy embedding generation and vector store management.

Uses deterministic word + character n-gram feature hashing with NumPy cosine
similarity so it runs 100% locally with zero API keys and no PyTorch/FAISS
native DLL dependencies. Supports GeminiEmbeddings when LLM_PROVIDER=gemini
and GEMINI_API_KEY is configured.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import time

import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.core.config import get_settings
from app.core.logging_config import get_logger
from app.services.chunker import Chunk

logger = get_logger(__name__)
settings = get_settings()

_embeddings = None
_TOKEN_RE = re.compile(r"[a-z0-9]+")


class LocalHashingEmbeddings(Embeddings):
    """Lightweight deterministic local embeddings using word + char n-gram hashing."""

    def __init__(self, dim: int = 768):
        self.dim = dim

    def _embed_one(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            return vec.tolist()

        for tok in tokens:
            idx = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16) % self.dim
            vec[idx] += 1.0
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    gram = tok[i : i + 3]
                    g_idx = int(hashlib.md5(gram.encode("utf-8")).hexdigest()[:8], 16) % self.dim
                    vec[g_idx] += 0.35

        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


class GeminiEmbeddings(Embeddings):

    def __init__(self):
        from google import genai

        if not settings.GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY is missing.")

        self.client = genai.Client(api_key=settings.GEMINI_API_KEY)
        self.model = "gemini-embedding-001"

    def _embed(self, text: str, task_type: str) -> list[float]:
        from google.genai import types

        response = self.client.models.embed_content(
            model=self.model,
            contents=text,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=768,
            ),
        )

        values = response.embeddings[0].values
        norm = math.sqrt(sum(value * value for value in values))
        if norm == 0:
            return values
        return [value / norm for value in values]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        from google.genai import types

        results = []
        batch_size = 10

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            response = self.client.models.embed_content(
                model=self.model,
                contents=batch,
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_DOCUMENT",
                    output_dimensionality=768,
                ),
            )
            for embedding in response.embeddings:
                values = embedding.values
                norm = math.sqrt(sum(v * v for v in values))
                results.append(values if norm == 0 else [v / norm for v in values])
            if i + batch_size < len(texts):
                time.sleep(8)

        return results

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text, "RETRIEVAL_QUERY")


def get_embeddings() -> Embeddings:
    global _embeddings

    if _embeddings is None:
        if settings.LLM_PROVIDER == "gemini" and settings.GEMINI_API_KEY:
            logger.info("Initializing Gemini Embeddings")
            _embeddings = GeminiEmbeddings()
        else:
            logger.info("Initializing LocalHashingEmbeddings (free, CPU-only)")
            _embeddings = LocalHashingEmbeddings()

    return _embeddings


class NumpyVectorStore:
    """Minimal disk-backed cosine similarity store replacing FAISS."""

    def __init__(self, vectors: np.ndarray, docs: list[Document]):
        self.vectors = vectors.astype(np.float32)
        self.docs = docs

    def save_local(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        np.savez_compressed(os.path.join(path, "vectors.npz"), vectors=self.vectors)
        serialized = [{"page_content": d.page_content, "metadata": d.metadata} for d in self.docs]
        with open(os.path.join(path, "docs.json"), "w", encoding="utf-8") as f:
            json.dump(serialized, f, ensure_ascii=False)

    @classmethod
    def load_local(cls, path: str) -> NumpyVectorStore | None:
        vec_file = os.path.join(path, "vectors.npz")
        docs_file = os.path.join(path, "docs.json")
        if not (os.path.isfile(vec_file) and os.path.isfile(docs_file)):
            return None
        vectors = np.load(vec_file)["vectors"]
        with open(docs_file, "r", encoding="utf-8") as f:
            raw_docs = json.load(f)
        docs = [Document(page_content=d["page_content"], metadata=d["metadata"]) for d in raw_docs]
        return cls(vectors=vectors, docs=docs)

    def _bm25_scores(self, query: str) -> np.ndarray:
        """Compute BM25 lexical relevance scores across all chunks in this paper."""
        q_tokens = _TOKEN_RE.findall(query.lower())
        n_docs = len(self.docs)
        if not q_tokens or n_docs == 0:
            return np.zeros(n_docs, dtype=np.float32)

        doc_tokens = [_TOKEN_RE.findall(d.page_content.lower()) for d in self.docs]
        doc_lens = np.array([len(t) for t in doc_tokens], dtype=np.float32)
        avg_dl = float(np.mean(doc_lens)) if n_docs > 0 else 1.0
        avg_dl = max(avg_dl, 1.0)

        k1, b = 1.5, 0.75
        scores = np.zeros(n_docs, dtype=np.float32)
        unique_q = set(q_tokens)

        for term in unique_q:
            tf = np.array([t.count(term) for t in doc_tokens], dtype=np.float32)
            df = float(np.count_nonzero(tf))
            if df == 0:
                continue
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            denom = tf + k1 * (1.0 - b + b * (doc_lens / avg_dl))
            scores += idf * (tf * (k1 + 1.0)) / np.maximum(denom, 1e-6)

        max_s = float(np.max(scores))
        if max_s > 0:
            scores /= max_s
        return scores

    def similarity_search_with_score(
        self, query: str, k: int, mode: str = "hybrid"
    ) -> list[tuple[Document, float]]:
        if len(self.docs) == 0:
            return []

        q_vec = np.array(get_embeddings().embed_query(query), dtype=np.float32)
        dense_scores = np.clip(self.vectors @ q_vec, 0.0, 1.0)

        if mode == "dense":
            final_scores = dense_scores
        else:
            bm25_scores = self._bm25_scores(query)
            # Reciprocal Rank Fusion (RRF) + weighted score + exact-phrase boost
            dense_ranks = np.argsort(np.argsort(-dense_scores))
            bm25_ranks = np.argsort(np.argsort(-bm25_scores))
            rrf = (1.0 / (60.0 + dense_ranks)) + (1.0 / (60.0 + bm25_ranks))
            rrf_norm = rrf / float(np.max(rrf)) if np.max(rrf) > 0 else rrf

            q_lower = query.lower().strip()
            phrase_boost = np.array(
                [0.08 if len(q_lower) >= 6 and q_lower in d.page_content.lower() else 0.0 for d in self.docs],
                dtype=np.float32,
            )
            final_scores = 0.45 * dense_scores + 0.35 * bm25_scores + 0.20 * rrf_norm + phrase_boost

        top_indices = np.argsort(final_scores)[::-1][:k]
        return [(self.docs[int(idx)], float(final_scores[int(idx)])) for idx in top_indices]


def _index_path(paper_id: str) -> str:
    return os.path.join(settings.VECTOR_STORE_DIR, paper_id)


def build_index(paper_id: str, chunks: list[Chunk]) -> None:
    if not chunks:
        raise ValueError("Cannot build an index with zero chunks.")

    docs = [
        Document(
            page_content=c.text,
            metadata={**c.metadata, "chunk_id": c.chunk_id},
        )
        for c in chunks
    ]

    logger.info("Embedding %d chunks for paper %s", len(docs), paper_id)
    vectors = np.array(get_embeddings().embed_documents([d.page_content for d in docs]), dtype=np.float32)
    store = NumpyVectorStore(vectors=vectors, docs=docs)

    path = _index_path(paper_id)
    store.save_local(path)
    logger.info("Saved vector index for paper %s at %s", paper_id, path)


def load_index(paper_id: str) -> NumpyVectorStore | None:
    path = _index_path(paper_id)
    if not os.path.isdir(path):
        return None
    return NumpyVectorStore.load_local(path)


def delete_index(paper_id: str) -> None:
    path = _index_path(paper_id)
    if os.path.isdir(path):
        shutil.rmtree(path)
        logger.info("Deleted vector index for paper %s", paper_id)


def similarity_search(
    paper_ids: list[str],
    query: str,
    top_k: int,
    mode: str = "hybrid",
) -> list[tuple[Document, float]]:
    results: list[tuple[Document, float]] = []

    for paper_id in paper_ids:
        store = load_index(paper_id)
        if store is None:
            logger.warning("No index found for paper_id=%s, skipping", paper_id)
            continue

        hits = store.similarity_search_with_score(query, k=top_k, mode=mode)
        for doc, similarity in hits:
            results.append((doc, max(0.0, similarity)))

    results.sort(key=lambda pair: pair[1], reverse=True)
    return results[:top_k]
