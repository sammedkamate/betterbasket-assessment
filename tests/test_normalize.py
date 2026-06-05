"""Unit tests for normalization and size parsing."""

from __future__ import annotations

import unittest
from pathlib import Path

from src.config import DEFAULT_STORE_A, DEFAULT_STORE_B
from src.loader import load_product_by_id_a, load_product_by_id_b
from src.models import SizeSpec
from src.normalize import (
    build_product_record,
    clean_description,
    detect_private_label,
    normalize_brand,
    normalize_name,
    parse_size,
    parse_size_from_text,
    sizes_match,
)

ROOT = Path(__file__).resolve().parent.parent


class TestSizeParsing(unittest.TestCase):
    def test_oz_variants_match(self) -> None:
        a = parse_size_from_text("5.3 oz")
        b = parse_size_from_text("5.3 ounce")
        self.assertEqual(a.unit, "oz")
        self.assertEqual(b.unit, "oz")
        self.assertAlmostEqual(a.amount or 0, 5.3)
        self.assertEqual(sizes_match(a, b), 1.0)

    def test_fl_oz_variants(self) -> None:
        a = parse_size_from_text("16 fl. oz.")
        b = parse_size_from_text("16 fl oz")
        self.assertEqual(a.unit, "fl_oz")
        self.assertEqual(sizes_match(a, b), 1.0)

    def test_multipack_total_equivalence(self) -> None:
        a = parse_size_from_text("4 Count, 5.3 oz")
        b = parse_size_from_text("21.2 ounce")
        self.assertEqual(a.pack_count, 4)
        self.assertAlmostEqual((a.pack_count * (a.amount or 0)), 21.2, places=1)
        self.assertEqual(sizes_match(a, b), 1.0)

    def test_size_mismatch_tomato_sauce(self) -> None:
        a = parse_size_from_text("15 oz Can")
        b = parse_size_from_text("8 ounce")
        self.assertEqual(sizes_match(a, b), 0.0)

    def test_compact_size(self) -> None:
        spec = parse_size("18oz", "")
        self.assertEqual(spec.unit, "oz")
        self.assertAlmostEqual(spec.amount or 0, 18.0)

    def test_multipack_in_name(self) -> None:
        spec = parse_size(None, "(4 pack) Great Value Organic Tomato Ketchup, 20 oz")
        self.assertEqual(spec.pack_count, 4)
        self.assertEqual(spec.unit, "oz")
        self.assertAlmostEqual(spec.amount or 0, 20.0)


class TestBrandAndPrivateLabel(unittest.TestCase):
    def test_chobani_brand_from_name(self) -> None:
        brand = normalize_brand("", "Chobani Whole Milk Greek Yogurt Honey Blended 5.3 oz Cup")
        self.assertEqual(brand, "chobani")

    def test_great_value_brand_from_name(self) -> None:
        brand = normalize_brand("", "Great Value Organic Tomato Sauce, 15 oz Can")
        self.assertEqual(brand, "great value")

    def test_great_value_private_label(self) -> None:
        pl = detect_private_label(
            "A",
            "great value",
            "Great Value Organic Tomato Sauce, 15 oz Can",
            None,
            (),
        )
        self.assertTrue(pl)

    def test_wegmans_private_label_tags(self) -> None:
        pl = detect_private_label(
            "B",
            "wegmans",
            "Wegmans Dressing, Basil Vinaigrette",
            None,
            ("wegmans_brand", "gluten_free"),
        )
        self.assertTrue(pl)

    def test_chobani_not_private_label(self) -> None:
        pl = detect_private_label("B", "chobani", "Chobani Greek Honey Blended Yogurt", None, ())
        self.assertFalse(pl)


class TestDescription(unittest.TestCase):
    def test_strip_html(self) -> None:
        raw = "<h2>Title</h2><p>Real product info here.</p>"
        clean = clean_description(raw)
        self.assertNotIn("<", clean)
        self.assertIn("real product info", clean)


class TestGoldenRows(unittest.TestCase):
    @unittest.skipUnless(DEFAULT_STORE_A.exists(), "Store A CSV missing")
    def test_chobani_honey_a(self) -> None:
        product = load_product_by_id_a(DEFAULT_STORE_A, "2197626")
        self.assertIsNotNone(product)
        assert product is not None
        self.assertEqual(product.brand_normalized, "chobani")
        self.assertFalse(product.is_private_label)
        self.assertEqual(product.size_spec.unit, "oz")
        self.assertAlmostEqual(product.size_spec.amount or 0, 5.3, places=1)
        self.assertIn("honey", product.name_normalized)

    @unittest.skipUnless(DEFAULT_STORE_B.exists(), "Store B CSV missing")
    def test_chobani_honey_b(self) -> None:
        product = load_product_by_id_b(DEFAULT_STORE_B, "92544")
        self.assertIsNotNone(product)
        assert product is not None
        self.assertEqual(product.brand_normalized, "chobani")
        self.assertEqual(product.size_spec.unit, "oz")
        self.assertAlmostEqual(product.size_spec.amount or 0, 5.3, places=1)
        self.assertTrue(len(product.description_clean) > 10)

    @unittest.skipUnless(DEFAULT_STORE_A.exists(), "Store A CSV missing")
    def test_great_value_tomato_sauce_a(self) -> None:
        product = load_product_by_id_a(DEFAULT_STORE_A, "1929545")
        self.assertIsNotNone(product)
        assert product is not None
        self.assertTrue(product.is_private_label)
        self.assertEqual(product.size_spec.unit, "oz")
        self.assertAlmostEqual(product.size_spec.amount or 0, 15.0, places=1)


class TestNameNormalization(unittest.TestCase):
    def test_strips_brand_and_pack(self) -> None:
        name = normalize_name(
            "(4 pack) Chobani Non-Fat Greek Yogurt, Blueberry 5.3 oz",
            "chobani",
        )
        self.assertNotIn("chobani", name.split()[0:1])
        self.assertNotIn("4 pack", name)


if __name__ == "__main__":
    unittest.main()
