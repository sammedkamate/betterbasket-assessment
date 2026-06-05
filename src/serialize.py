"""Serialize ProductRecord for JSONL cache and summaries."""

from __future__ import annotations

import json
from typing import Any

from src.models import ProductRecord, SizeSpec


def size_spec_to_dict(spec: SizeSpec) -> dict[str, Any]:
    return {
        "pack_count": spec.pack_count,
        "amount": spec.amount,
        "unit": spec.unit,
        "is_weight_based": spec.is_weight_based,
    }


def product_record_to_dict(record: ProductRecord) -> dict[str, Any]:
    return {
        "item_id": record.item_id,
        "store": record.store,
        "name": record.name,
        "brand_raw": record.brand_raw,
        "brand_normalized": record.brand_normalized,
        "url": record.url,
        "category_0": record.category_0,
        "category_1": record.category_1,
        "category_2": record.category_2,
        "category_3": record.category_3,
        "category_bucket": record.category_bucket,
        "size_spec": size_spec_to_dict(record.size_spec),
        "description_clean": record.description_clean,
        "description_tokens": sorted(record.description_tokens),
        "storage_type": record.storage_type,
        "ingredients": record.ingredients,
        "is_organic": record.is_organic,
        "is_private_label": record.is_private_label,
        "name_normalized": record.name_normalized,
        "match_tokens": sorted(record.match_tokens),
        "tags": list(record.tags),
    }


def size_spec_from_dict(data: dict[str, Any]) -> SizeSpec:
    return SizeSpec(
        pack_count=int(data.get("pack_count", 1)),
        amount=data.get("amount"),
        unit=data.get("unit"),
        is_weight_based=bool(data.get("is_weight_based", False)),
    )


def product_record_from_dict(data: dict[str, Any]) -> ProductRecord:
    return ProductRecord(
        item_id=data["item_id"],
        store=data["store"],
        name=data["name"],
        brand_raw=data.get("brand_raw", ""),
        brand_normalized=data.get("brand_normalized", ""),
        url=data.get("url", ""),
        category_0=data.get("category_0"),
        category_1=data.get("category_1"),
        category_2=data.get("category_2"),
        category_3=data.get("category_3"),
        category_bucket=data.get("category_bucket"),
        size_spec=size_spec_from_dict(data.get("size_spec", {})),
        description_clean=data.get("description_clean", ""),
        description_tokens=frozenset(data.get("description_tokens", [])),
        storage_type=data.get("storage_type"),
        ingredients=data.get("ingredients"),
        is_organic=bool(data.get("is_organic", False)),
        is_private_label=bool(data.get("is_private_label", False)),
        name_normalized=data.get("name_normalized", ""),
        match_tokens=frozenset(data.get("match_tokens", [])),
        tags=tuple(data.get("tags", [])),
    )


def read_jsonl(path: str | Any) -> list[ProductRecord]:
    from pathlib import Path

    records: list[ProductRecord] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(product_record_from_dict(json.loads(line)))
    return records


def write_jsonl(path: str | Any, records: list[ProductRecord]) -> None:
    from pathlib import Path

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(product_record_to_dict(record), ensure_ascii=False))
            fh.write("\n")
