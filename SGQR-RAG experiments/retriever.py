"""Embedding and vector retrieval module."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

import numpy as np

from data_loader import DocumentItem


@dataclass
class RetrievalResult:
    doc_id: int
    score: float


def _is_local_model_path(model_name: str) -> bool:
    if not model_name:
        return False
    p = Path(model_name)
    if p.exists():
        return True
    if model_name.startswith(("./", "../", ".\\", "..\\")):
        return True
    if re.match(r"^[a-zA-Z]:[\\/]", model_name):
        return True
    return False


def _configure_hf_mirror_for_remote_model(model_name: str) -> None:
    """Use a CN-friendly Hugging Face endpoint for remote model download."""
    if _is_local_model_path(model_name):
        return

    explicit_endpoint = (os.environ.get("RETRIEVER_HF_ENDPOINT") or "").strip()
    env_endpoint = (os.environ.get("HF_ENDPOINT") or "").strip()
    # Priority: explicit override > existing HF_ENDPOINT > default mirror.
    endpoint = explicit_endpoint or env_endpoint or "https://hf-mirror.com"

    # If user explicitly sets RETRIEVER_HF_ENDPOINT, always override runtime endpoint.
    if explicit_endpoint:
        os.environ["HF_ENDPOINT"] = explicit_endpoint
    elif not env_endpoint or "huggingface.co" in env_endpoint.lower():
        # Replace default upstream endpoint in mainland-friendly mode.
        os.environ["HF_ENDPOINT"] = endpoint

    # Keep both keys aligned for compatibility across versions/tools.
    os.environ["HUGGINGFACE_HUB_BASE_URL"] = os.environ["HF_ENDPOINT"]
    print(f"[Retriever] Using HF endpoint: {os.environ['HF_ENDPOINT']}")

    # If huggingface_hub was already imported, patch the in-memory constants as well.
    if "huggingface_hub.constants" in sys.modules:
        try:
            import huggingface_hub.constants as hf_constants

            hf_constants.ENDPOINT = os.environ["HF_ENDPOINT"]
            hf_constants.HUGGINGFACE_HUB_CACHE = os.environ.get(
                "HF_HUB_CACHE", hf_constants.HUGGINGFACE_HUB_CACHE
            )
        except Exception:
            # Keep retrieval usable even if constant patching fails.
            pass


class BM25Scorer:
    """Minimal BM25 scorer for local corpora."""

    def __init__(self, tokenized_corpus: List[List[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = float(k1)
        self.b = float(b)
        self.corpus_size = len(tokenized_corpus)
        self.doc_lens = np.array([len(doc) for doc in tokenized_corpus], dtype=np.float32)
        self.avgdl = float(self.doc_lens.mean()) if self.corpus_size > 0 else 0.0
        self.term_freqs: List[Counter[str]] = [Counter(doc) for doc in tokenized_corpus]
        df: Dict[str, int] = defaultdict(int)
        for doc in tokenized_corpus:
            for term in set(doc):
                df[term] += 1
        self.idf: Dict[str, float] = {}
        for term, freq in df.items():
            # Standard BM25 idf with +1 smoothing in log to keep positive values.
            self.idf[term] = math.log(1.0 + (self.corpus_size - freq + 0.5) / (freq + 0.5))

    def get_scores(self, query_tokens: List[str]) -> np.ndarray:
        if self.corpus_size == 0:
            return np.zeros((0,), dtype=np.float32)
        scores = np.zeros((self.corpus_size,), dtype=np.float32)
        if not query_tokens:
            return scores

        unique_terms = set(query_tokens)
        for idx, tf in enumerate(self.term_freqs):
            dl = float(self.doc_lens[idx])
            denom_base = self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl if self.avgdl > 0 else 0.0))
            s = 0.0
            for t in unique_terms:
                f = float(tf.get(t, 0.0))
                if f <= 0:
                    continue
                idf = self.idf.get(t, 0.0)
                s += idf * ((f * (self.k1 + 1.0)) / (f + denom_base))
            scores[idx] = float(s)
        return scores


class DenseRetriever:
    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        max_seq_length: int = 512,
        doc_max_chars: int = 4000,
    ):
        self.model_name = model_name
        _configure_hf_mirror_for_remote_model(model_name)
        try:
            # Lazy import to ensure endpoint env vars are ready before hub constants are evaluated.
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(model_name)
        except Exception as exc:
            raise RuntimeError(
                "Failed to load embedding model. For mainland network, set RETRIEVER_HF_ENDPOINT "
                "(or HF_ENDPOINT), or pass a local model directory as --embedding-model. "
                f"model={model_name!r}, error={exc}"
            ) from exc
        if max_seq_length > 0:
            self.model.max_seq_length = int(max_seq_length)
        self.doc_max_chars = max(256, int(doc_max_chars))
        self._doc_ids: List[int] = []
        self._doc_embeddings: np.ndarray | None = None
        self._chunk_embeddings: np.ndarray | None = None
        self._chunk_doc_indices: np.ndarray | None = None
        self._title_bm25: BM25Scorer | None = None
        self._context_bm25: BM25Scorer | None = None
        self._title_texts: List[str] = []
        self._context_texts: List[str] = []
        self._query_embedding_cache: Dict[str, np.ndarray] = {}

    def build_index(
        self,
        documents: Sequence[DocumentItem],
        batch_size: int = 4,
        cache_path: str | None = None,
        force_rebuild: bool = False,
    ) -> None:
        print(
            f"[Retriever] Preparing document embeddings (count={len(documents)}, "
            f"batch_size={batch_size}, max_seq_len={self.model.max_seq_length}, "
            f"doc_max_chars={self.doc_max_chars})"
        )
        self._doc_ids = [d.doc_id for d in documents]
        self._title_texts = [self._prepare_doc_text(getattr(d, "title", "") or "") for d in documents]
        self._context_texts = [self._prepare_doc_text(getattr(d, "context", "") or d.text or "") for d in documents]

        title_tokens = [self._tokenize(t) for t in self._title_texts]
        context_tokens = [self._tokenize(c) for c in self._context_texts]
        self._title_bm25 = BM25Scorer(title_tokens)
        self._context_bm25 = BM25Scorer(context_tokens)

        chunk_texts: List[str] = []
        chunk_doc_indices: List[int] = []
        for i, (title, ctx) in enumerate(zip(self._title_texts, self._context_texts)):
            chunks = self._chunk_context_text(title=title, context=ctx, max_tokens=300)
            for ch in chunks:
                chunk_texts.append(ch)
                chunk_doc_indices.append(i)

        if not chunk_texts:
            # Keep fallback to avoid empty matrix errors.
            chunk_texts = [" "] * len(self._doc_ids)
            chunk_doc_indices = list(range(len(self._doc_ids)))

        if cache_path and not force_rebuild:
            print(f"[Retriever] Checking embedding cache: {cache_path}")
            loaded = self._try_load_cache(
                cache_path=cache_path,
                titles=self._title_texts,
                contexts=self._context_texts,
                chunk_texts=chunk_texts,
            )
            if loaded:
                print("[Retriever] Using cached embeddings.")
                return

        if cache_path and force_rebuild:
            print("[Retriever] Force rebuild enabled, ignoring existing cache.")
        print("[Retriever] Computing document embeddings from scratch...")
        emb = self.model.encode(
            chunk_texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        self._chunk_embeddings = emb.astype(np.float32)
        self._chunk_doc_indices = np.array(chunk_doc_indices, dtype=np.int32)

        # Keep a doc-level dense proxy embedding for compatibility/debugging.
        dense_scores = np.full((len(self._doc_ids), self._chunk_embeddings.shape[1]), 0.0, dtype=np.float32)
        counts = np.zeros((len(self._doc_ids),), dtype=np.int32)
        for cidx, didx in enumerate(self._chunk_doc_indices.tolist()):
            dense_scores[didx] += self._chunk_embeddings[cidx]
            counts[didx] += 1
        counts[counts == 0] = 1
        dense_scores = dense_scores / counts[:, None]
        norms = np.linalg.norm(dense_scores, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self._doc_embeddings = (dense_scores / norms).astype(np.float32)
        print(
            f"[Retriever] Embedding computation done. Chunk shape={self._chunk_embeddings.shape}"
        )

        if cache_path:
            self._save_cache(
                cache_path=cache_path,
                titles=self._title_texts,
                contexts=self._context_texts,
                chunk_texts=chunk_texts,
            )

    def _prepare_doc_text(self, text: str) -> str:
        # Limit very long document strings to keep CPU memory stable during tokenization.
        t = text or ""
        if len(t) <= self.doc_max_chars:
            return t
        return t[: self.doc_max_chars]

    def embed_query(self, query: str) -> np.ndarray:
        cached = self._query_embedding_cache.get(query)
        if cached is not None:
            return cached

        q = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )[0]
        q = q.astype(np.float32)
        self._query_embedding_cache[query] = q
        return q

    def retrieve(self, query: str, top_k: int = 5) -> List[RetrievalResult]:
        if self._doc_embeddings is None or not self._doc_ids:
            raise RuntimeError("Index is empty. Call build_index first.")

        return self.retrieve_hybrid(query, top_k=top_k)

    def get_doc_ids(self) -> List[int]:
        return list(self._doc_ids)

    def retrieve_dense(self, query: str, top_k: int = 5) -> List[RetrievalResult]:
        if self._chunk_embeddings is None or self._chunk_doc_indices is None or not self._doc_ids:
            raise RuntimeError("Index is empty. Call build_index first.")

        dense_scores = self._dense_context_scores(query)
        return self._topk_from_scores(dense_scores, top_k)

    def retrieve_hybrid(self, query: str, top_k: int = 5) -> List[RetrievalResult]:
        scores = self.score_hybrid(query)
        return self._topk_from_scores(scores, top_k)

    def score_hybrid(self, query: str) -> np.ndarray:
        if self._title_bm25 is None or self._context_bm25 is None:
            raise RuntimeError("BM25 scorers are not initialized. Call build_index first.")

        q_tokens = self._tokenize(query)
        title_scores = self._title_bm25.get_scores(q_tokens)
        context_bm25_scores = self._context_bm25.get_scores(q_tokens)
        dense_scores = self._dense_context_scores(query)

        title_n = self._minmax_norm(title_scores)
        context_bm25_n = self._minmax_norm(context_bm25_scores)
        dense_n = self._minmax_norm(dense_scores)

        final_scores = 0.10 * title_n + 0.50 * context_bm25_n + 0.40 * dense_n
        return final_scores

    def retrieve_with_external_bias(
        self,
        query: str,
        doc_bias: np.ndarray,
        top_k: int = 5,
        bias_strength: float = 0.25,
    ) -> List[RetrievalResult]:
        base_scores = self.score_hybrid(query)
        if doc_bias.shape[0] != base_scores.shape[0]:
            raise ValueError("doc_bias size mismatch")

        base_n = self._minmax_norm(base_scores)
        bias_n = self._minmax_norm(doc_bias.astype(np.float32))
        w = max(0.0, min(1.0, float(bias_strength)))
        fused = (1.0 - w) * base_n + w * bias_n
        return self._topk_from_scores(fused.astype(np.float32), top_k)

    def get_embedding_shift(self, original_query: str, rewritten_query: str) -> float:
        """Return cosine distance between original and rewritten query embeddings."""
        q1 = self.embed_query(original_query)
        q2 = self.embed_query(rewritten_query)
        cosine_similarity = float(np.dot(q1, q2))
        return 1.0 - cosine_similarity

    def _build_signature(self, texts: Sequence[str]) -> str:
        payload = {
            "model_name": self.model_name,
            "max_seq_length": int(getattr(self.model, "max_seq_length", 0) or 0),
            "doc_max_chars": int(self.doc_max_chars),
            "doc_count": len(texts),
            # Hash full prepared texts to guarantee cache consistency.
            "texts_sha1": hashlib.sha1("\n\n".join(texts).encode("utf-8")).hexdigest(),
        }
        return hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def _build_hybrid_signature(
        self,
        titles: Sequence[str],
        contexts: Sequence[str],
        chunk_texts: Sequence[str],
    ) -> str:
        payload = {
            "model_name": self.model_name,
            "max_seq_length": int(getattr(self.model, "max_seq_length", 0) or 0),
            "doc_max_chars": int(self.doc_max_chars),
            "doc_count": len(contexts),
            "titles_sha1": hashlib.sha1("\n\n".join(titles).encode("utf-8")).hexdigest(),
            "contexts_sha1": hashlib.sha1("\n\n".join(contexts).encode("utf-8")).hexdigest(),
            "chunks_sha1": hashlib.sha1("\n\n".join(chunk_texts).encode("utf-8")).hexdigest(),
            "chunk_threshold_tokens": 300,
        }
        return hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def _try_load_cache(
        self,
        cache_path: str,
        titles: Sequence[str],
        contexts: Sequence[str],
        chunk_texts: Sequence[str],
    ) -> bool:
        p = Path(cache_path)
        if not p.exists():
            print("[CACHE] Cache file not found.")
            return False

        try:
            obj = np.load(p, allow_pickle=True)
            required = {"signature", "doc_ids", "chunk_embeddings", "chunk_doc_indices"}
            if not required.issubset(set(obj.files)):
                print("[CACHE] Cache format mismatch (missing keys).")
                return False
            cache_signature = str(obj["signature"].item())
            current_signature = self._build_hybrid_signature(titles, contexts, chunk_texts)
            if cache_signature != current_signature:
                print("[CACHE] Signature mismatch; recomputing embeddings.")
                return False

            doc_ids = obj["doc_ids"].tolist()
            chunk_emb = obj["chunk_embeddings"]
            chunk_doc_indices = obj["chunk_doc_indices"]
            if len(doc_ids) != len(self._doc_ids):
                print("[CACHE] Size mismatch between cache and current documents.")
                return False

            self._doc_ids = [int(i) for i in doc_ids]
            self._chunk_embeddings = chunk_emb.astype(np.float32)
            self._chunk_doc_indices = chunk_doc_indices.astype(np.int32)

            dense_scores = np.full((len(self._doc_ids), self._chunk_embeddings.shape[1]), 0.0, dtype=np.float32)
            counts = np.zeros((len(self._doc_ids),), dtype=np.int32)
            for cidx, didx in enumerate(self._chunk_doc_indices.tolist()):
                dense_scores[didx] += self._chunk_embeddings[cidx]
                counts[didx] += 1
            counts[counts == 0] = 1
            dense_scores = dense_scores / counts[:, None]
            norms = np.linalg.norm(dense_scores, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            self._doc_embeddings = (dense_scores / norms).astype(np.float32)
            print(f"[CACHE] Loaded document embeddings from: {p}")
            return True
        except Exception as exc:
            print(f"[CACHE] Failed to load cache ({exc}); recomputing embeddings.")
            return False

    def _save_cache(
        self,
        cache_path: str,
        titles: Sequence[str],
        contexts: Sequence[str],
        chunk_texts: Sequence[str],
    ) -> None:
        p = Path(cache_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        signature = self._build_hybrid_signature(titles, contexts, chunk_texts)
        np.savez_compressed(
            p,
            chunk_embeddings=self._chunk_embeddings,
            chunk_doc_indices=self._chunk_doc_indices,
            doc_ids=np.array(self._doc_ids, dtype=np.int64),
            signature=np.array(signature, dtype=object),
        )
        print(f"[CACHE] Saved document embeddings to: {p}")

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"[a-z0-9]+", (text or "").lower())

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        raw = " ".join((text or "").replace("\r", " ").replace("\n", " ").split())
        if not raw:
            return []
        parts = re.split(r"(?<=[.!?])\s+", raw)
        return [p.strip() for p in parts if p.strip()]

    def _chunk_context_text(self, title: str, context: str, max_tokens: int = 300) -> List[str]:
        """Build chunks that always keep title and only include complete context sentences."""
        title_clean = " ".join((title or "").split())
        sents = self._split_sentences(context)

        # Ensure each chunk keeps title and some context when possible.
        title_tokens = title_clean.split()
        title_budget = len(title_tokens)
        body_budget = max(1, int(max_tokens) - title_budget)

        if not sents:
            body = " ".join((context or "").split())
            if body:
                return [f"{title_clean}\n{body}".strip()]
            return [title_clean]

        chunks: List[str] = []
        cur: List[str] = []
        cur_tokens = 0

        for sent in sents:
            sent_tokens = len(sent.split())

            # If one sentence itself exceeds budget, keep it whole in one chunk.
            if sent_tokens > body_budget:
                if cur:
                    chunks.append(f"{title_clean}\n{' '.join(cur)}".strip())
                    cur = []
                    cur_tokens = 0
                chunks.append(f"{title_clean}\n{sent}".strip())
                continue

            if cur_tokens + sent_tokens <= body_budget:
                cur.append(sent)
                cur_tokens += sent_tokens
            else:
                chunks.append(f"{title_clean}\n{' '.join(cur)}".strip())
                cur = [sent]
                cur_tokens = sent_tokens

        if cur:
            chunks.append(f"{title_clean}\n{' '.join(cur)}".strip())

        return chunks or [title_clean]

    def _dense_context_scores(self, query: str) -> np.ndarray:
        if self._chunk_embeddings is None or self._chunk_doc_indices is None:
            raise RuntimeError("Dense chunk index is empty. Call build_index first.")
        q = self.embed_query(query)
        sims = np.dot(self._chunk_embeddings, q)
        dense_scores = np.full((len(self._doc_ids),), -1e9, dtype=np.float32)
        np.maximum.at(dense_scores, self._chunk_doc_indices, sims.astype(np.float32))
        dense_scores[dense_scores < -1e8] = 0.0
        return dense_scores

    @staticmethod
    def _minmax_norm(scores: np.ndarray) -> np.ndarray:
        if scores.size == 0:
            return scores
        smin = float(scores.min())
        smax = float(scores.max())
        if abs(smax - smin) < 1e-12:
            return np.zeros_like(scores, dtype=np.float32)
        return ((scores - smin) / (smax - smin)).astype(np.float32)

    def _topk_from_scores(self, scores: np.ndarray, top_k: int) -> List[RetrievalResult]:
        k = min(max(1, int(top_k)), len(self._doc_ids))
        top_idx = np.argpartition(-scores, kth=k - 1)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        return [
            RetrievalResult(doc_id=self._doc_ids[i], score=float(scores[i]))
            for i in top_idx
        ]
