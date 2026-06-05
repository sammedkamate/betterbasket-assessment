"""Product profiles used by hybrid retrieval and scoring."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.config import DESCRIPTION_LLM_MAX_CHARS, MATCH_STOPWORDS
from src.models import ProductRecord, SizeSpec

_WS_RE = re.compile(r"\s+")

PACKAGING_TERMS: frozenset[str] = frozenset(
    {
        "bag",
        "bags",
        "bar",
        "bars",
        "bottle",
        "bottles",
        "box",
        "boxes",
        "can",
        "cans",
        "carton",
        "case",
        "cup",
        "cups",
        "jar",
        "jars",
        "packet",
        "packets",
        "pouch",
        "pouches",
        "tub",
        "tray",
        "wrapper",
    }
)

FORM_TERMS: frozenset[str] = frozenset(
    {
        "fresh",
        "frozen",
        "refrigerated",
        "shelf",
        "stable",
        "dry",
        "powder",
        "liquid",
        "whole",
        "sliced",
        "diced",
        "crushed",
        "chunk",
        "chunks",
        "ground",
        "shredded",
    }
)


@dataclass(frozen=True)
class ProductMatchProfile:
    """Text and compatibility fields for one normalized product."""

    product: ProductRecord
    semantic_text: str
    keyword_text: str
    category_path: tuple[str, ...] = field(default_factory=tuple)
    packaging_terms: frozenset[str] = field(default_factory=frozenset)
    storage_terms: frozenset[str] = field(default_factory=frozenset)

    @property
    def item_id(self) -> str:
        return self.product.item_id

    @property
    def brand(self) -> str:
        return self.product.brand_normalized

    @property
    def size_spec(self) -> SizeSpec:
        return self.product.size_spec


def build_product_profile(product: ProductRecord) -> ProductMatchProfile:
    """Build retrieval/scoring profile from a ProductRecord."""
    category_path = tuple(
        c
        for c in (
            product.category_0,
            product.category_1,
            product.category_2,
            product.category_3,
        )
        if c
    )
    size_text = _size_text(product.size_spec)
    desc = product.description_clean[:DESCRIPTION_LLM_MAX_CHARS]
    source_text = " ".join(
        part
        for part in (
            product.name,
            product.brand_normalized,
            " ".join(category_path),
            product.category_bucket or "",
            product.storage_type or "",
            size_text,
            desc,
        )
        if part
    )
    source_text_l = source_text.lower()
    packaging = _extract_terms(source_text_l, PACKAGING_TERMS)
    storage = _extract_terms(source_text_l, FORM_TERMS)
    if product.storage_type:
        storage = frozenset(set(storage) | {product.storage_type.lower()})

    keyword_tokens = set(product.match_tokens)
    keyword_tokens.update(_tokens(" ".join(category_path)))
    keyword_tokens.update(packaging)
    keyword_tokens.update(storage)
    if product.brand_normalized:
        keyword_tokens.update(product.brand_normalized.split())
    if product.is_organic:
        keyword_tokens.add("organic")

    return ProductMatchProfile(
        product=product,
        semantic_text=_normalize_space(source_text_l),
        keyword_text=" ".join(sorted(keyword_tokens)),
        category_path=category_path,
        packaging_terms=packaging,
        storage_terms=storage,
    )


def build_profiles(products: list[ProductRecord]) -> dict[str, ProductMatchProfile]:
    """Build profiles keyed by item_id."""
    return {p.item_id: build_product_profile(p) for p in products}


def _size_text(spec: SizeSpec) -> str:
    if spec.is_empty:
        return ""
    parts = []
    if spec.pack_count and spec.pack_count != 1:
        parts.append(f"{spec.pack_count} pack")
    if spec.amount is not None and spec.unit:
        parts.append(f"{spec.amount:g} {spec.unit}")
    elif spec.unit:
        parts.append(spec.unit)
    return " ".join(parts)


def _tokens(text: str) -> set[str]:
    out: set[str] = set()
    for token in re.findall(r"[a-z0-9]+", text.lower()):
        if len(token) > 2 and token not in MATCH_STOPWORDS:
            out.add(token)
    return out


def _extract_terms(text: str, terms: frozenset[str]) -> frozenset[str]:
    tokens = _tokens(text)
    found = set(tokens & terms)
    if "shelf stable" in text:
        found.add("shelf_stable")
    return frozenset(found)


def _normalize_space(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()
