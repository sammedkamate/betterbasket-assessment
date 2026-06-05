"""Tests for hybrid product profile, retrieval, and scoring."""

from __future__ import annotations

import unittest

from src.models import ProductRecord
from src.normalize import build_product_record
from src.profiles import build_product_profile
from src.retrieval import HybridRetriever
from src.scoring import brand_compatibility, score_candidates, weighted_score


def _product(
    store: str,
    item_id: str,
    name: str,
    brand: str = "",
    item_info: str = "",
    sizing_comp: str = "",
    is_private_label: str = "",
) -> ProductRecord:
    return build_product_record(
        store=store,
        item_id=item_id,
        name=name,
        brand_raw=brand,
        item_info=item_info,
        sizing_comp=sizing_comp,
        is_private_label_col=is_private_label,
    )


class TestProductProfiles(unittest.TestCase):
    def test_profile_includes_category_storage_packaging_and_size(self) -> None:
        product = _product(
            "B",
            "b1",
            "Wegmans Organic Tomato Sauce, 15 oz Can",
            "Wegmans",
            '{"category_0":"Grocery","category_1":"Pantry","storage_type":"Shelf Stable"}',
        )
        profile = build_product_profile(product)
        self.assertIn("grocery", profile.semantic_text)
        self.assertIn("15 oz", profile.semantic_text)
        self.assertIn("can", profile.packaging_terms)
        self.assertTrue(any("shelf" in t for t in profile.storage_terms))


class TestHybridRetrieval(unittest.TestCase):
    def test_semantic_and_keyword_retrieve_plausible_candidate(self) -> None:
        store_b = [
            _product("B", "b1", "Wegmans Organic Tomato Sauce, 15 oz Can", "Wegmans"),
            _product("B", "b2", "Wegmans Blueberry Yogurt, 5.3 oz", "Wegmans"),
        ]
        retriever = HybridRetriever.build(store_b)
        item_a = _product("A", "a1", "Great Value Organic Tomato Sauce, 15 oz Can", "")
        ids = [c.item_id for c in retriever.retrieve(item_a, top_k=2)]
        self.assertIn("b1", ids)


class TestCompatibilityScoring(unittest.TestCase):
    def test_brand_compatibility_national_private_label_and_mixed(self) -> None:
        chobani_a = _product("A", "a1", "Chobani Greek Yogurt, 5.3 oz", "Chobani")
        chobani_b = _product("B", "b1", "Chobani Greek Yogurt, 5.3 oz", "Chobani")
        heinz_b = _product("B", "b2", "Heinz Greek Yogurt, 5.3 oz", "Heinz")
        gv_a = _product("A", "a2", "Great Value Tomato Sauce, 15 oz", "")
        weg_b = _product("B", "b3", "Wegmans Tomato Sauce, 15 oz", "Wegmans")
        self.assertEqual(brand_compatibility(chobani_a, chobani_b), 1.0)
        self.assertLess(brand_compatibility(chobani_a, heinz_b), 0.2)
        self.assertGreater(brand_compatibility(gv_a, weg_b), 0.8)
        self.assertLess(brand_compatibility(gv_a, chobani_b), 0.3)

    def test_size_mismatch_caps_score_and_marks_hard_incompatible(self) -> None:
        store_b = [_product("B", "b1", "Wegmans Organic Tomato Sauce, 8 oz Can", "Wegmans")]
        retriever = HybridRetriever.build(store_b)
        item_a = _product("A", "a1", "Great Value Organic Tomato Sauce, 15 oz Can", "")
        candidates = retriever.retrieve(item_a, top_k=1)
        scored = score_candidates(
            item_a,
            candidates,
            retriever.store_b_index.products,
            retriever.profiles_b,
        )
        self.assertTrue(scored)
        self.assertEqual(scored[0].features["size"], 0.0)
        self.assertTrue(scored[0].hard_incompatible)
        self.assertLess(scored[0].score, 0.5)

    def test_chobani_style_match_scores_highly(self) -> None:
        store_b = [_product("B", "92544", "Chobani Greek Honey Blended Yogurt, 5.3 oz", "Chobani")]
        retriever = HybridRetriever.build(store_b)
        item_a = _product("A", "2197626", "Chobani Greek Honey Blended 5.3 oz", "Chobani")
        scored = score_candidates(
            item_a,
            retriever.retrieve(item_a, top_k=1),
            retriever.store_b_index.products,
            retriever.profiles_b,
        )
        self.assertEqual(scored[0].item_id_b, "92544")
        self.assertGreater(scored[0].score, 0.75)

    def test_dynamic_semantic_keyword_weighting_by_brand_type(self) -> None:
        national = _product("A", "a1", "Chobani Greek Yogurt, 5.3 oz", "Chobani")
        private = _product("A", "a2", "Great Value Greek Yogurt, 5.3 oz", "")
        features = {
            "semantic": 0.4,
            "keyword": 1.0,
            "name_fuzzy": 0.8,
            "brand": 0.8,
            "size": 1.0,
            "category": 0.8,
            "storage": 0.5,
            "packaging": 0.5,
            "description": 0.0,
            "blocking": 0.5,
        }
        self.assertGreater(weighted_score(features, national), weighted_score(features, private))


if __name__ == "__main__":
    unittest.main()
