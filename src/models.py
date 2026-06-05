"""Core datatypes for parsed product rows."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class SizeSpec:
    """Canonical size representation parsed from sizing_comp and/or name."""

    pack_count: int = 1
    amount: float | None = None
    unit: str | None = None
    is_weight_based: bool = False

    @property
    def is_empty(self) -> bool:
        return self.amount is None and self.unit is None


@dataclass
class ProductRecord:
    """Normalized product ready for blocking and scoring."""

    item_id: str
    store: str  # "A" (Walmart) or "B" (Wegmans)
    name: str
    brand_raw: str
    brand_normalized: str
    url: str
    category_0: str | None
    category_1: str | None
    category_2: str | None
    category_3: str | None
    category_bucket: str | None
    size_spec: SizeSpec = field(default_factory=SizeSpec)
    description_clean: str = ""
    description_tokens: frozenset[str] = field(default_factory=frozenset)
    storage_type: str | None = None
    ingredients: str | None = None
    is_organic: bool = False
    is_private_label: bool = False
    name_normalized: str = ""
    match_tokens: frozenset[str] = field(default_factory=frozenset)
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        self.item_id = str(self.item_id).strip()
