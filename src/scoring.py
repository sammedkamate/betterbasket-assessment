"""Candidate feature scoring for hybrid product matching."""

from __future__ import annotations

from dataclasses import dataclass, field

from rapidfuzz import fuzz

from src.config import (
    BRAND_BOTH_MISSING_SCORE,
    BRAND_DIFFERENT_NATIONAL_SCORE,
    BRAND_EXACT_SCORE,
    BRAND_ONE_MISSING_SCORE,
    BRAND_PRIVATE_LABEL_EQUIVALENT_SCORE,
    BRAND_PRIVATE_TO_NATIONAL_SCORE,
    CATEGORY_BUCKET_MATCH_SCORE,
    CATEGORY_BUCKET_MISMATCH_SCORE,
    CATEGORY_MISSING_SCORE,
    CATEGORY_NAME_FUZZY_OVERRIDE_THRESHOLD,
    CLOSE_RACE_SCORE_DELTA,
    CLOSE_RACE_MAX_TOP_SCORE,
    CLOSE_RACE_MIN_SECOND_SCORE,
    DEFAULT_LLM_BORDERLINE_HIGH,
    DEFAULT_LLM_BORDERLINE_LOW,
    HARD_CATEGORY_MAX_SCORE,
    HARD_INCOMPATIBLE_MAX_SCORE,
    HARD_STORAGE_MAX_SCORE,
    NATIONAL_BRAND_KEYWORD_WEIGHT_SHIFT,
    NATIONAL_BRAND_NAME_FUZZY_OVERRIDE_THRESHOLD,
    ORGANIC_MISMATCH_SCORE,
    PRIVATE_LABEL_SEMANTIC_WEIGHT_SHIFT,
    SCORE_BLOCKING_WEIGHT,
    SCORE_BRAND_WEIGHT,
    SCORE_CATEGORY_WEIGHT,
    SCORE_DESCRIPTION_WEIGHT,
    SCORE_KEYWORD_WEIGHT_BASE,
    SCORE_NAME_FUZZY_WEIGHT,
    SCORE_PACKAGING_WEIGHT,
    SCORE_SEMANTIC_WEIGHT_BASE,
    SCORE_SIZE_WEIGHT,
    SCORE_STORAGE_WEIGHT,
    STORAGE_NAME_FUZZY_OVERRIDE_THRESHOLD,
    TERM_MATCH_SCORE,
    TERM_MISMATCH_SCORE,
    TERM_MISSING_SCORE,
)
from src.models import ProductRecord
from src.normalize import sizes_match
from src.profiles import ProductMatchProfile, build_product_profile
from src.retrieval import RetrievalCandidate


@dataclass(frozen=True)
class CandidateScore:
    """Scored Store B candidate for one Store A item."""

    item_id_b: str
    score: float
    features: dict[str, float] = field(default_factory=dict)
    sources: tuple[str, ...] = ()
    hard_incompatible: bool = False
    needs_llm: bool = False


def score_candidates(
    item_a: ProductRecord,
    candidates: list[RetrievalCandidate],
    products_b: dict[str, ProductRecord],
    profiles_b: dict[str, ProductMatchProfile],
    *,
    borderline_low: float = DEFAULT_LLM_BORDERLINE_LOW,
    borderline_high: float = DEFAULT_LLM_BORDERLINE_HIGH,
) -> list[CandidateScore]:
    """Score retrieved candidates and return best-first list."""
    profile_a = build_product_profile(item_a)
    scored: list[CandidateScore] = []
    for cand in candidates:
        item_b = products_b.get(cand.item_id)
        profile_b = profiles_b.get(cand.item_id)
        if item_b is None or profile_b is None:
            continue
        features = score_features(item_a, item_b, profile_a, profile_b, cand)
        hard_bad = is_hard_incompatible(item_a, item_b, features)
        final = weighted_score(features, item_a)
        if hard_bad:
            final = min(final, HARD_INCOMPATIBLE_MAX_SCORE)
        needs_llm = _needs_llm(item_a, final, features, borderline_low, borderline_high)
        scored.append(
            CandidateScore(
                item_id_b=item_b.item_id,
                score=round(final, 4),
                features={k: round(v, 4) for k, v in features.items()},
                sources=tuple(sorted(cand.sources)),
                hard_incompatible=hard_bad,
                needs_llm=needs_llm,
            )
        )
    scored.sort(key=lambda s: (-s.score, s.item_id_b))
    return _mark_close_races(scored)


def score_features(
    item_a: ProductRecord,
    item_b: ProductRecord,
    profile_a: ProductMatchProfile,
    profile_b: ProductMatchProfile,
    candidate: RetrievalCandidate,
) -> dict[str, float]:
    """Compute normalized feature scores in [0, 1]."""
    name_score = fuzz.token_set_ratio(
        item_a.name_normalized or item_a.name,
        item_b.name_normalized or item_b.name,
    ) / 100.0
    desc_score = _jaccard(item_a.description_tokens, item_b.description_tokens)
    return {
        "semantic": candidate.semantic_score,
        "keyword": max(candidate.keyword_score, _jaccard_text(profile_a.keyword_text, profile_b.keyword_text)),
        "blocking": candidate.blocking_score,
        "name_fuzzy": name_score,
        "brand": brand_compatibility(item_a, item_b),
        "size": sizes_match(item_a.size_spec, item_b.size_spec),
        "category": category_compatibility(item_a, item_b),
        "storage": term_compatibility(profile_a.storage_terms, profile_b.storage_terms),
        "packaging": term_compatibility(profile_a.packaging_terms, profile_b.packaging_terms),
        "organic": 1.0 if item_a.is_organic == item_b.is_organic else ORGANIC_MISMATCH_SCORE,
        "description": desc_score,
    }


def weighted_score(features: dict[str, float], item_a: ProductRecord) -> float:
    """Composite match confidence score."""
    semantic_weight = SCORE_SEMANTIC_WEIGHT_BASE
    keyword_weight = SCORE_KEYWORD_WEIGHT_BASE
    if _is_national_brand(item_a):
        semantic_weight -= NATIONAL_BRAND_KEYWORD_WEIGHT_SHIFT
        keyword_weight += NATIONAL_BRAND_KEYWORD_WEIGHT_SHIFT
    else:
        semantic_weight += PRIVATE_LABEL_SEMANTIC_WEIGHT_SHIFT
        keyword_weight -= PRIVATE_LABEL_SEMANTIC_WEIGHT_SHIFT
    semantic_weight = max(0.0, semantic_weight)
    keyword_weight = max(0.0, keyword_weight)

    weights = {
        "semantic": semantic_weight,
        "keyword": keyword_weight,
        "name_fuzzy": SCORE_NAME_FUZZY_WEIGHT,
        "brand": SCORE_BRAND_WEIGHT,
        "size": SCORE_SIZE_WEIGHT,
        "category": SCORE_CATEGORY_WEIGHT,
        "storage": SCORE_STORAGE_WEIGHT,
        "packaging": SCORE_PACKAGING_WEIGHT,
        "description": SCORE_DESCRIPTION_WEIGHT,
        "blocking": SCORE_BLOCKING_WEIGHT,
    }
    total = sum(weights.values())
    score = sum(features.get(k, 0.0) * w for k, w in weights.items()) / total
    return max(0.0, min(score, 1.0))


def brand_compatibility(a: ProductRecord, b: ProductRecord) -> float:
    """Brand compatibility, including national-brand and private-label treatment."""
    if a.brand_normalized and b.brand_normalized and a.brand_normalized == b.brand_normalized:
        return BRAND_EXACT_SCORE
    if a.is_private_label and b.is_private_label:
        return BRAND_PRIVATE_LABEL_EQUIVALENT_SCORE
    if a.is_private_label != b.is_private_label:
        return BRAND_PRIVATE_TO_NATIONAL_SCORE
    if a.brand_normalized and b.brand_normalized:
        return BRAND_DIFFERENT_NATIONAL_SCORE
    if a.brand_normalized or b.brand_normalized:
        return BRAND_ONE_MISSING_SCORE
    return BRAND_BOTH_MISSING_SCORE


def category_compatibility(a: ProductRecord, b: ProductRecord) -> float:
    a_path = [c.lower() for c in (a.category_0, a.category_1, a.category_2, a.category_3) if c]
    b_path = [c.lower() for c in (b.category_0, b.category_1, b.category_2, b.category_3) if c]
    if a.category_bucket and b.category_bucket and a.category_bucket == b.category_bucket:
        bucket_score = CATEGORY_BUCKET_MATCH_SCORE
    elif not a.category_bucket or not b.category_bucket:
        bucket_score = CATEGORY_MISSING_SCORE
    else:
        bucket_score = CATEGORY_BUCKET_MISMATCH_SCORE
    overlap = _jaccard(frozenset(a_path), frozenset(b_path))
    return max(bucket_score, overlap)


def term_compatibility(a_terms: frozenset[str], b_terms: frozenset[str]) -> float:
    if not a_terms or not b_terms:
        return TERM_MISSING_SCORE
    if a_terms & b_terms:
        return TERM_MATCH_SCORE
    return TERM_MISMATCH_SCORE


def is_hard_incompatible(
    item_a: ProductRecord,
    item_b: ProductRecord,
    features: dict[str, float],
) -> bool:
    """Conservative safeguards the LLM should not override."""
    incompatible_national_brands = (
        not item_a.is_private_label
        and not item_b.is_private_label
        and bool(item_a.brand_normalized)
        and bool(item_b.brand_normalized)
        and item_a.brand_normalized != item_b.brand_normalized
    )
    if incompatible_national_brands and features["name_fuzzy"] < NATIONAL_BRAND_NAME_FUZZY_OVERRIDE_THRESHOLD:
        return True
    if features["size"] == 0.0 and not item_a.size_spec.is_empty and not item_b.size_spec.is_empty:
        return True
    if features["category"] <= HARD_CATEGORY_MAX_SCORE and features["name_fuzzy"] < CATEGORY_NAME_FUZZY_OVERRIDE_THRESHOLD:
        return True
    if features["storage"] <= HARD_STORAGE_MAX_SCORE and features["name_fuzzy"] < STORAGE_NAME_FUZZY_OVERRIDE_THRESHOLD:
        return True
    return False


def _needs_llm(
    _item_a: ProductRecord,
    score: float,
    _features: dict[str, float],
    borderline_low: float,
    borderline_high: float,
) -> bool:
    return borderline_low <= score <= borderline_high


def _mark_close_races(scores: list[CandidateScore]) -> list[CandidateScore]:
    if len(scores) < 2:
        return scores
    if scores[0].score > CLOSE_RACE_MAX_TOP_SCORE:
        return scores
    if scores[1].score < CLOSE_RACE_MIN_SECOND_SCORE:
        return scores
    if scores[0].score - scores[1].score > CLOSE_RACE_SCORE_DELTA:
        return scores
    top = scores[0]
    scores[0] = CandidateScore(
        item_id_b=top.item_id_b,
        score=top.score,
        features=top.features,
        sources=top.sources,
        hard_incompatible=top.hard_incompatible,
        needs_llm=True,
    )
    return scores


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _jaccard_text(a: str, b: str) -> float:
    return _jaccard(frozenset(a.split()), frozenset(b.split()))


def _is_national_brand(item: ProductRecord) -> bool:
    return bool(item.brand_normalized) and not item.is_private_label
