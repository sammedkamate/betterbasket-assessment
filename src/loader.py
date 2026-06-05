"""CSV loading with JSON field parsing into ProductRecord."""

from __future__ import annotations

import csv
from collections.abc import Iterator
from pathlib import Path
from typing import TextIO

from src.models import ProductRecord
from src.normalize import build_product_record, is_grocery_scope


def _open_csv(path: Path) -> TextIO:
    return path.open(encoding="utf-8", newline="")


def iter_store_a_rows(
    path: Path,
    *,
    grocery_only: bool = True,
) -> Iterator[dict[str, str]]:
    """Yield raw dict rows from Store A (Walmart) CSV."""
    with _open_csv(path) as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if grocery_only:
                cat0 = _category_0_from_row(row) or (row.get("category") or "").strip()
                if not is_grocery_scope("A", cat0 or None, row.get("name", "")):
                    continue
            yield row


def iter_store_b_rows(path: Path) -> Iterator[dict[str, str]]:
    """Yield raw dict rows from Store B (Wegmans) CSV."""
    with _open_csv(path) as fh:
        reader = csv.DictReader(fh)
        yield from reader


def _category_0_from_row(row: dict[str, str]) -> str | None:
    from src.normalize import parse_json_field

    info = parse_json_field(row.get("item_info"))
    cat = info.get("category_0")
    return str(cat).strip() if cat else None


def row_to_product_a(row: dict[str, str]) -> ProductRecord:
    """Parse one Store A CSV row into a ProductRecord."""
    return build_product_record(
        store="A",
        item_id=row.get("item_id", ""),
        name=row.get("name", ""),
        brand_raw=row.get("brand_raw", ""),
        url=row.get("url", ""),
        description=row.get("description", ""),
        item_info=row.get("item_info"),
        sizing_comp=row.get("sizing_comp"),
        tags=row.get("tags"),
        is_private_label_col=row.get("is_private_label"),
        is_organic_col=None,
    )


def row_to_product_b(row: dict[str, str]) -> ProductRecord:
    """Parse one Store B CSV row into a ProductRecord."""
    return build_product_record(
        store="B",
        item_id=row.get("item_id", ""),
        name=row.get("name", ""),
        brand_raw=row.get("brand_raw", ""),
        url=row.get("url", ""),
        description=row.get("description", ""),
        item_info=row.get("item_info"),
        sizing_comp=row.get("sizing_comp"),
        tags=row.get("tags"),
        is_private_label_col=None,
        is_organic_col=row.get("is_organic"),
    )


def iter_products_a(
    path: Path,
    *,
    grocery_only: bool = True,
) -> Iterator[ProductRecord]:
    """Stream normalized Store A products."""
    for row in iter_store_a_rows(path, grocery_only=grocery_only):
        yield row_to_product_a(row)


def iter_products_b(path: Path) -> Iterator[ProductRecord]:
    """Stream normalized Store B products."""
    for row in iter_store_b_rows(path):
        yield row_to_product_b(row)


def load_products_a(
    path: Path,
    *,
    grocery_only: bool = True,
    limit: int | None = None,
) -> list[ProductRecord]:
    """Load Store A products into memory (optional limit for dev)."""
    out: list[ProductRecord] = []
    for product in iter_products_a(path, grocery_only=grocery_only):
        out.append(product)
        if limit is not None and len(out) >= limit:
            break
    return out


def load_products_b(path: Path, *, limit: int | None = None) -> list[ProductRecord]:
    """Load Store B products into memory (optional limit for dev)."""
    out: list[ProductRecord] = []
    for product in iter_products_b(path):
        out.append(product)
        if limit is not None and len(out) >= limit:
            break
    return out


def load_product_by_id_a(path: Path, item_id: str) -> ProductRecord | None:
    """Load a single Store A product by item_id (linear scan)."""
    target = str(item_id).strip()
    for product in iter_products_a(path, grocery_only=False):
        if product.item_id == target:
            return product
    return None


def load_product_by_id_b(path: Path, item_id: str) -> ProductRecord | None:
    """Load a single Store B product by item_id (linear scan)."""
    target = str(item_id).strip()
    for product in iter_products_b(path):
        if product.item_id == target:
            return product
    return None
