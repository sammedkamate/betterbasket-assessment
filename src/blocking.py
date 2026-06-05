"""Store B blocking indexes and candidate retrieval for Store A items."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from src.config import MAX_CANDIDATES_PER_A
from src.models import ProductRecord


@dataclass
class StoreBIndex:
    """
    Inverted indexes over Wegmans (Store B) products.

    - brand_index: normalized brand -> item_ids (all B items with that brand)
    - category_index: coarse category_bucket -> item_ids
    - token_index: match_token -> item_ids
    - private_label_ids: subset of B SKUs that are Wegmans private label
    """

    products: dict[str, ProductRecord] = field(default_factory=dict)
    brand_index: dict[str, list[str]] = field(default_factory=dict)
    category_index: dict[str, list[str]] = field(default_factory=dict)
    token_index: dict[str, list[str]] = field(default_factory=dict)
    private_label_ids: set[str] = field(default_factory=set)

    @property
    def size(self) -> int:
        return len(self.products)


def build_store_b_index(store_b: list[ProductRecord]) -> StoreBIndex:
    """Build brand, category-bucket, and token inverted indexes from Store B."""
    index = StoreBIndex()
    brand_lists: dict[str, list[str]] = defaultdict(list)
    category_lists: dict[str, list[str]] = defaultdict(list)
    token_lists: dict[str, list[str]] = defaultdict(list)

    for record in store_b:
        item_id = record.item_id
        if item_id in index.products:
            continue
        index.products[item_id] = record

        if record.is_private_label:
            index.private_label_ids.add(item_id)

        if record.brand_normalized:
            brand_lists[record.brand_normalized].append(item_id)

        if record.category_bucket:
            category_lists[record.category_bucket].append(item_id)

        for token in record.match_tokens:
            token_lists[token].append(item_id)

    index.brand_index = dict(brand_lists)
    index.category_index = dict(category_lists)
    index.token_index = dict(token_lists)
    return index


def index_stats(index: StoreBIndex) -> dict:
    """Summary statistics for QA and phase-2 reporting."""
    brand_sizes = [len(v) for v in index.brand_index.values()]
    token_sizes = [len(v) for v in index.token_index.values()]
    return {
        "product_count": index.size,
        "private_label_count": len(index.private_label_ids),
        "brand_key_count": len(index.brand_index),
        "category_bucket_count": len(index.category_index),
        "token_key_count": len(index.token_index),
        "avg_items_per_brand": round(sum(brand_sizes) / len(brand_sizes), 2)
        if brand_sizes
        else 0,
        "max_items_per_brand": max(brand_sizes) if brand_sizes else 0,
        "avg_items_per_token": round(sum(token_sizes) / len(token_sizes), 2)
        if token_sizes
        else 0,
        "max_items_per_token": max(token_sizes) if token_sizes else 0,
    }


def _token_overlap(a: ProductRecord, b: ProductRecord) -> int:
    if not a.match_tokens or not b.match_tokens:
        return 0
    return len(a.match_tokens & b.match_tokens)


def _rank_candidate_ids(
    candidate_ids: list[str],
    item_a: ProductRecord,
    index: StoreBIndex,
    max_candidates: int,
) -> list[str]:
    """Rank by token overlap (desc), then item_id; dedupe; cap."""
    seen: set[str] = set()
    scored: list[tuple[int, str]] = []
    for item_id in candidate_ids:
        if item_id in seen or item_id not in index.products:
            continue
        seen.add(item_id)
        overlap = _token_overlap(item_a, index.products[item_id])
        scored.append((overlap, item_id))

    scored.sort(key=lambda x: (-x[0], x[1]))
    return [item_id for _, item_id in scored[:max_candidates]]


def get_candidate_ids(
    item_a: ProductRecord,
    index: StoreBIndex,
    *,
    max_candidates: int = MAX_CANDIDATES_PER_A,
) -> list[str]:
    """
    Retrieve Store B item_ids that might match item_a.

    Strategy (plan):
    1. National brand present in B -> brand_index pool
    2. Private label -> same category_bucket (B PL only) + token hits (B PL only)
    3. Else -> token_index union + category_bucket, plus brand if available
    """
    pool: list[str] = []

    if not item_a.is_private_label and item_a.brand_normalized:
        brand_hits = index.brand_index.get(item_a.brand_normalized)
        if brand_hits:
            return _rank_candidate_ids(brand_hits, item_a, index, max_candidates)

    if item_a.is_private_label:
        if item_a.category_bucket:
            bucket_hits = index.category_index.get(item_a.category_bucket, [])
            pool.extend(bid for bid in bucket_hits if bid in index.private_label_ids)
        for token in item_a.match_tokens:
            for bid in index.token_index.get(token, []):
                if bid in index.private_label_ids:
                    pool.append(bid)
    else:
        for token in item_a.match_tokens:
            pool.extend(index.token_index.get(token, []))
        if item_a.category_bucket:
            pool.extend(index.category_index.get(item_a.category_bucket, []))
        if item_a.brand_normalized:
            pool.extend(index.brand_index.get(item_a.brand_normalized, []))

    return _rank_candidate_ids(pool, item_a, index, max_candidates)


def get_candidates(
    item_a: ProductRecord,
    index: StoreBIndex,
    *,
    max_candidates: int = MAX_CANDIDATES_PER_A,
) -> list[ProductRecord]:
    """Return up to max_candidates Store B ProductRecords for item_a."""
    ids = get_candidate_ids(item_a, index, max_candidates=max_candidates)
    return [index.products[i] for i in ids if i in index.products]
