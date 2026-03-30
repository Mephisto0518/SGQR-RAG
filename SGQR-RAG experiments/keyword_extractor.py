"""Keyword extraction module for RAQR.

Supports three strategies:
- simple: light-weight rule-based extraction (default, no extra dependency)
- tfidf: corpus-level TF-IDF top terms (requires fitting once)
- keybert: KeyBERT extraction (optional dependency)
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, List, Optional

from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass
class KeywordExtractorConfig:
    method: str = "simple"  # simple | tfidf | keybert
    max_keywords: int = 5
    ngram_range: tuple[int, int] = (1, 2)


class KeywordExtractor:
    def __init__(self, config: Optional[KeywordExtractorConfig] = None):
        self.config = config or KeywordExtractorConfig()
        self._tfidf_vectorizer: Optional[TfidfVectorizer] = None
        self._keybert_model = None

        method = self.config.method.lower()
        if method not in {"simple", "tfidf", "keybert"}:
            raise ValueError("method must be one of: simple, tfidf, keybert")

        if method == "keybert":
            try:
                from keybert import KeyBERT

                self._keybert_model = KeyBERT()
            except Exception as exc:
                raise ImportError(
                    "KeyBERT is not installed. Please install `keybert` and its model deps."
                ) from exc

    def fit(self, corpus: Iterable[str]) -> None:
        """Fit optional corpus-based extractors (currently TF-IDF)."""
        if self.config.method.lower() != "tfidf":
            return

        self._tfidf_vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=self.config.ngram_range,
            token_pattern=r"(?u)\\b[a-zA-Z][a-zA-Z0-9\\-]{1,}\\b",
        )
        self._tfidf_vectorizer.fit(list(corpus))

    def extract(self, query: str) -> List[str]:
        method = self.config.method.lower()
        if method == "simple":
            return self._extract_simple(query)
        if method == "tfidf":
            return self._extract_tfidf(query)
        if method == "keybert":
            return self._extract_keybert(query)
        return []

    def _normalize_keyword(self, text: str) -> str:
        return " ".join(re.findall(r"[a-zA-Z0-9\-]+", (text or "").lower()))

    def _term_stopwords(self) -> set[str]:
        return {
            "what",
            "which",
            "who",
            "where",
            "when",
            "why",
            "how",
            "is",
            "are",
            "was",
            "were",
            "do",
            "does",
            "did",
            "be",
            "being",
            "been",
            "have",
            "has",
            "had",
            "a",
            "an",
            "the",
            "to",
            "of",
            "for",
            "in",
            "on",
            "with",
            "and",
            "or",
            "that",
            "this",
            "it",
            "its",
            "these",
            "those",
            "you",
            "we",
            "they",
            "i",
            "about",
            "allow",
            "allows",
            "can",
            "could",
            "would",
            "should",
            "if",
            "while",
            "during",
            "within",
            "regarding",
            "one",
            "two",
            "all",
        }

    def _is_valid_term_token(self, token: str) -> bool:
        t = (token or "").strip().lower()
        if not t:
            return False
        if t in self._term_stopwords():
            return False
        if len(t) <= 2 and not t.isupper():
            return False
        return True

    def _keyword_tokens(self, text: str) -> List[str]:
        return [t for t in self._normalize_keyword(text).split() if t]

    def _is_redundant_with_selected(self, candidate: str, selected: List[str]) -> bool:
        cand_tokens = set(self._keyword_tokens(candidate))
        if not cand_tokens:
            return True
        for s in selected:
            sel_tokens = set(self._keyword_tokens(s))
            if not sel_tokens:
                continue
            if cand_tokens.issubset(sel_tokens):
                return True
        return False

    def _select_diverse_keywords(self, scored_keywords: List[tuple[str, float]]) -> List[str]:
        # Keep strongest phrase-level terms, then add only non-overlapping terms.
        norm_best: dict[str, tuple[str, float]] = {}
        for kw, score in scored_keywords:
            norm = self._normalize_keyword(kw)
            if not norm:
                continue
            prev = norm_best.get(norm)
            if prev is None or float(score) > float(prev[1]):
                norm_best[norm] = (kw.strip(), float(score))

        ranked = sorted(
            norm_best.values(),
            key=lambda x: (x[1], len(self._keyword_tokens(x[0])), len(x[0])),
            reverse=True,
        )

        selected: List[str] = []
        for kw, _ in ranked:
            tokens = self._keyword_tokens(kw)
            if not tokens:
                continue
            if len(tokens) == 1 and len(tokens[0]) <= 3:
                continue
            if self._is_redundant_with_selected(kw, selected):
                continue
            selected.append(kw)
            if len(selected) >= self.config.max_keywords:
                break

        return selected

    def _select_unique_terms(self, scored_keywords: List[tuple[str, float]]) -> List[str]:
        # Convert phrase candidates to unique term tokens and rank by aggregated evidence.
        term_scores: dict[str, float] = {}
        for kw, score in scored_keywords:
            tokens = self._keyword_tokens(kw)
            if not tokens:
                continue
            per_token = float(score) / max(1, len(tokens))
            for t in tokens:
                if not self._is_valid_term_token(t):
                    continue
                term_scores[t] = term_scores.get(t, 0.0) + per_token

        ranked = sorted(term_scores.items(), key=lambda x: (x[1], len(x[0])), reverse=True)
        return [t for t, _ in ranked[: self.config.max_keywords]]

    def _extract_simple(self, query: str) -> List[str]:
        text = query.lower().strip()
        tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9\-]+", text)

        filtered = [t for t in tokens if self._is_valid_term_token(t)]
        if not filtered:
            fallback_terms = [t for t in tokens if self._is_valid_term_token(t)]
            return list(dict.fromkeys(fallback_terms))[: self.config.max_keywords]

        bi_grams = [f"{filtered[i]} {filtered[i + 1]}" for i in range(len(filtered) - 1)]
        scores = Counter(bi_grams + filtered)
        scored = [(kw, float(cnt)) for kw, cnt in scores.items()]
        return self._select_unique_terms(scored)

    def _extract_tfidf(self, query: str) -> List[str]:
        if self._tfidf_vectorizer is None:
            raise RuntimeError("TF-IDF extractor is not fitted. Call fit(corpus) first.")

        vec = self._tfidf_vectorizer.transform([query])
        if vec.nnz == 0:
            return self._extract_simple(query)

        feature_names = self._tfidf_vectorizer.get_feature_names_out()
        pairs = list(zip(vec.indices, vec.data))
        pairs.sort(key=lambda x: x[1], reverse=True)

        scored = [(feature_names[idx], float(val)) for idx, val in pairs]
        return self._select_unique_terms(scored)

    def _extract_keybert(self, query: str) -> List[str]:
        assert self._keybert_model is not None
        kws = self._keybert_model.extract_keywords(
            query,
            keyphrase_ngram_range=self.config.ngram_range,
            stop_words="english",
            use_mmr=True,
            diversity=0.7,
            top_n=max(self.config.max_keywords * 3, 10),
        )
        scored = [(kw, float(score)) for kw, score in kws]
        return self._select_unique_terms(scored)
