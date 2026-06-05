"""Tests for Store B blocking indexes and candidate retrieval."""

from __future__ import annotations

import unittest
from pathlib import Path

from src.blocking import build_store_b_index, get_candidate_ids, get_candidates
from src.config import DEFAULT_STORE_A, DEFAULT_STORE_B, MAX_CANDIDATES_PER_A
from src.loader import load_product_by_id_a, load_product_by_id_b, load_products_b
from src.normalize import build_product_record

ROOT = Path(__file__).resolve().parent.parent


def _make_b(
    item_id: str,
    brand: str = "",
    bucket: str = "food",
    tokens: tuple[str, ...] = (),
    *,
    is_pl: bool = False,
) -> "ProductRecord":
    from src.models import ProductRecord

    return ProductRecord(
        item_id=item_id,
        store="B",
        name=f"Product {item_id}",
        brand_raw=brand,
        brand_normalized=brand,
        url="",
        category_0=None,
        category_1=None,
        category_2=None,
        category_3=None,
        category_bucket=bucket,
        is_private_label=is_pl,
        match_tokens=frozenset(tokens),
    )


class TestBlockingIndex(unittest.TestCase):
    def test_brand_index_retrieval(self) -> None:
        store_b = [
            _make_b("1", "chobani", tokens=("greek", "yogurt", "honey")),
            _make_b("2", "chobani", tokens=("greek", "yogurt", "plain")),
            _make_b("3", "heinz", tokens=("ketchup",)),
        ]
        index = build_store_b_index(store_b)
        item_a = build_product_record(
            store="A",
            item_id="a1",
            name="Chobani Greek Honey Blended 5.3 oz",
            brand_raw="Chobani",
        )
        ids = get_candidate_ids(item_a, index)
        self.assertIn("1", ids)
        self.assertIn("2", ids)
        self.assertNotIn("3", ids)

    def test_private_label_uses_pl_pool_only(self) -> None:
        store_b = [
            _make_b("pl1", "wegmans", "food", ("organic", "sauce"), is_pl=True),
            _make_b("nb1", "hunts", "food", ("organic", "sauce")),
        ]
        index = build_store_b_index(store_b)
        item_a = build_product_record(
            store="A",
            item_id="a2",
            name="Great Value Organic Tomato Sauce 15 oz",
            brand_raw="",
        )
        self.assertTrue(item_a.is_private_label)
        ids = get_candidate_ids(item_a, index)
        self.assertIn("pl1", ids)
        self.assertNotIn("nb1", ids)

    def test_cap_at_max_candidates(self) -> None:
        store_b = [_make_b(str(i), "brandx", tokens=(f"token{i % 3}",)) for i in range(150)]
        index = build_store_b_index(store_b)
        item_a = build_product_record(
            store="A",
            item_id="a3",
            name="BrandX Item token0",
            brand_raw="BrandX",
        )
        cands = get_candidates(item_a, index)
        self.assertLessEqual(len(cands), MAX_CANDIDATES_PER_A)

    def test_token_fallback_without_brand(self) -> None:
        store_b = [
            _make_b("10", "", "food", ("apples", "gala")),
            _make_b("11", "", "food", ("banana",)),
        ]
        index = build_store_b_index(store_b)
        item_a = build_product_record(
            store="A",
            item_id="a4",
            name="Fresh Gala Apples",
            brand_raw="",
        )
        ids = get_candidate_ids(item_a, index)
        self.assertIn("10", ids)


class TestBlockingGolden(unittest.TestCase):
    @unittest.skipUnless(DEFAULT_STORE_B.exists(), "Store B CSV missing")
    def test_chobani_in_brand_pool(self) -> None:
        store_b = load_products_b(DEFAULT_STORE_B)
        index = build_store_b_index(store_b)
        self.assertIn("chobani", index.brand_index)

    @unittest.skipUnless(
        DEFAULT_STORE_A.exists() and DEFAULT_STORE_B.exists(),
        "CSV files missing",
    )
    def test_chobani_honey_candidate_includes_92544(self) -> None:
        store_b = load_products_b(DEFAULT_STORE_B)
        index = build_store_b_index(store_b)
        chobani_a = load_product_by_id_a(DEFAULT_STORE_A, "2197626")
        self.assertIsNotNone(chobani_a)
        assert chobani_a is not None
        ids = get_candidate_ids(chobani_a, index)
        self.assertIn("92544", ids)
        b_match = load_product_by_id_b(DEFAULT_STORE_B, "92544")
        self.assertIsNotNone(b_match)


if __name__ == "__main__":
    unittest.main()
