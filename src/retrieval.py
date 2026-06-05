"""Hybrid Store B candidate retrieval."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

from src.blocking import StoreBIndex, build_store_b_index, get_candidate_ids
from src.config import (
    DEFAULT_MATCH_TOP_K,
    MATCH_STOPWORDS,
    RETRIEVAL_BLOCKING_WEIGHT,
    RETRIEVAL_KEYWORD_WEIGHT_BASE,
    RETRIEVAL_SEARCH_MULTIPLIER,
    RETRIEVAL_SEMANTIC_WEIGHT_BASE,
)
from src.models import ProductRecord
from src.profiles import ProductMatchProfile, build_product_profile, build_profiles

_TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass
class RetrievalCandidate:
    """One candidate returned by hybrid retrieval."""

    item_id: str
    semantic_score: float = 0.0
    keyword_score: float = 0.0
    blocking_score: float = 0.0
    sources: set[str] = field(default_factory=set)


@dataclass
class TfidfIndex:
    """Tiny TF-IDF cosine index for local vector-style retrieval."""

    vectors: dict[str, dict[str, float]]
    idf: dict[str, float]
    norms: dict[str, float]

    @classmethod
    def build(cls, documents: dict[str, str]) -> "TfidfIndex":
        doc_tokens = {doc_id: _tokens(text) for doc_id, text in documents.items()}
        df: Counter[str] = Counter()
        for toks in doc_tokens.values():
            df.update(set(toks))
        total_docs = max(len(doc_tokens), 1)
        idf = {
            tok: math.log((1 + total_docs) / (1 + freq)) + 1.0 for tok, freq in df.items()
        }
        vectors: dict[str, dict[str, float]] = {}
        norms: dict[str, float] = {}
        for doc_id, toks in doc_tokens.items():
            tf = Counter(toks)
            vec = {tok: count * idf.get(tok, 0.0) for tok, count in tf.items()}
            norm = math.sqrt(sum(v * v for v in vec.values()))
            vectors[doc_id] = vec
            norms[doc_id] = norm
        return cls(vectors=vectors, idf=idf, norms=norms)

    def query(self, text: str, *, top_k: int) -> list[tuple[str, float]]:
        toks = _tokens(text)
        if not toks:
            return []
        tf = Counter(toks)
        q_vec = {tok: count * self.idf.get(tok, 0.0) for tok, count in tf.items()}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values()))
        if q_norm <= 0:
            return []

        scores: list[tuple[str, float]] = []
        q_terms = set(q_vec)
        for doc_id, vec in self.vectors.items():
            overlap = q_terms & set(vec)
            if not overlap:
                continue
            dot = sum(q_vec[t] * vec[t] for t in overlap)
            denom = q_norm * self.norms.get(doc_id, 0.0)
            if denom <= 0:
                continue
            score = dot / denom
            if score > 0:
                scores.append((doc_id, score))
        scores.sort(key=lambda x: (-x[1], x[0]))
        return scores[:top_k]


@dataclass
class HybridRetriever:
    """Candidate retriever combining vector, keyword, and blocking signals."""

    store_b_index: StoreBIndex
    profiles_b: dict[str, ProductMatchProfile]
    semantic_index: TfidfIndex
    keyword_index: TfidfIndex

    @classmethod
    def build(cls, store_b: list[ProductRecord]) -> "HybridRetriever":
        profiles = build_profiles(store_b)
        semantic_docs = {pid: p.semantic_text for pid, p in profiles.items()}
        keyword_docs = {pid: p.keyword_text for pid, p in profiles.items()}
        return cls(
            store_b_index=build_store_b_index(store_b),
            profiles_b=profiles,
            semantic_index=TfidfIndex.build(semantic_docs),
            keyword_index=TfidfIndex.build(keyword_docs),
        )

    def retrieve(
        self,
        item_a: ProductRecord,
        *,
        top_k: int = DEFAULT_MATCH_TOP_K,
    ) -> list[RetrievalCandidate]:
        profile_a = build_product_profile(item_a)
        merged: dict[str, RetrievalCandidate] = {}

        def ensure(item_id: str) -> RetrievalCandidate:
            if item_id not in merged:
                merged[item_id] = RetrievalCandidate(item_id=item_id)
            return merged[item_id]

        search_k = max(top_k * RETRIEVAL_SEARCH_MULTIPLIER, top_k)
        for item_id, score in self.semantic_index.query(profile_a.semantic_text, top_k=search_k):
            cand = ensure(item_id)
            cand.semantic_score = max(cand.semantic_score, score)
            cand.sources.add("semantic")

        for item_id, score in self.keyword_index.query(profile_a.keyword_text, top_k=search_k):
            cand = ensure(item_id)
            cand.keyword_score = max(cand.keyword_score, score)
            cand.sources.add("keyword")

        blocking_ids = get_candidate_ids(
            item_a,
            self.store_b_index,
            max_candidates=max(search_k, top_k),
        )
        for rank, item_id in enumerate(blocking_ids):
            cand = ensure(item_id)
            cand.blocking_score = max(cand.blocking_score, 1.0 - (rank / max(len(blocking_ids), 1)))
            cand.sources.add("blocking")

        return sorted(
            merged.values(),
            key=lambda c: (
                -(
                    RETRIEVAL_SEMANTIC_WEIGHT_BASE * c.semantic_score
                    + RETRIEVAL_KEYWORD_WEIGHT_BASE * c.keyword_score
                    + RETRIEVAL_BLOCKING_WEIGHT * c.blocking_score
                ),
                c.item_id,
            ),
        )[:top_k]

    def product_b(self, item_id: str) -> ProductRecord:
        return self.store_b_index.products[item_id]

    def profile_b(self, item_id: str) -> ProductMatchProfile:
        return self.profiles_b[item_id]


def _tokens(text: str) -> list[str]:
    out: list[str] = []
    for token in _TOKEN_RE.findall(text.lower()):
        if len(token) > 2 and token not in MATCH_STOPWORDS:
            out.append(token)
    return out
