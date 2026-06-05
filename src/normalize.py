"""Name, brand, size, description, category, and private-label normalization."""

from __future__ import annotations

import ast
import html
import json
import re
from typing import Any

from src.config import (
    DESCRIPTION_BOILERPLATE_PHRASES,
    DESCRIPTION_MAX_CHARS,
    GROCERY_CATEGORY_0_A,
    MATCH_STOPWORDS,
    STORE_A_CATEGORY_BUCKETS,
    STORE_B_CATEGORY_BUCKETS,
    STORE_B_HEALTH_CATEGORY_1,
    WALMART_PRIVATE_LABEL_BRANDS,
    WEGMANS_PRIVATE_LABEL_MARKERS,
)
from src.models import ProductRecord, SizeSpec

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_NON_ALNUM_RE = re.compile(r"[^\w\s]")
_WS_RE = re.compile(r"\s+")

# Multipack: "(4 pack)", "4 pack", "4-Pack"
_MULTIPACK_RE = re.compile(
    r"(?:\(\s*(\d+)\s*pack\s*\)|(?:^|[,\s])(\d+)\s*[- ]?pack\b)",
    re.IGNORECASE,
)

# "4 Count, 5.3 oz" or "24 Count"
_COUNT_WITH_SIZE_RE = re.compile(
    r"(\d+)\s*count\s*,?\s*(\d+(?:\.\d+)?)\s*"
    r"(fl\.?\s*oz\.?|fluid\s*ounce?s?|oz\.?|ounce?s?|lb\.?|pound?s?|g|gram?s?|ml)\b",
    re.IGNORECASE,
)
_COUNT_ONLY_RE = re.compile(r"(\d+)\s*count\b", re.IGNORECASE)

_SIZE_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*"
    r"(fl\.?\s*oz\.?|fluid\s*ounce?s?|oz\.?|ounce?s?|lb\.?|pound?s?|lbs|"
    r"ct\.?|count|pk|pack|g|gram?s?|ml|mL|ea\.?|each)\b",
    re.IGNORECASE,
)

# Compact forms: "18oz", "5.3oz"
_COMPACT_SIZE_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(oz|fl\.?\s*oz\.?|lb|g|ml)\b",
    re.IGNORECASE,
)

_EACH_RE = re.compile(r"\b(?:each|ea\.?|per\s+lb)\b", re.IGNORECASE)

# Dimensions like "5 x 7" from size_user_friendly — not volume; treat as each.
_DIMENSION_RE = re.compile(r"^\s*\d+(?:\.\d+)?\s*x\s*\d+(?:\.\d+)?\s*$", re.IGNORECASE)

_UNIT_CANONICAL: dict[str, str] = {
    "oz": "oz",
    "ounce": "oz",
    "ounces": "oz",
    "fl oz": "fl_oz",
    "fl. oz.": "fl_oz",
    "fl. oz": "fl_oz",
    "fluid ounce": "fl_oz",
    "fluid ounces": "fl_oz",
    "lb": "lb",
    "lbs": "lb",
    "pound": "lb",
    "pounds": "lb",
    "ct": "ct",
    "ct.": "ct",
    "count": "ct",
    "pk": "ct",
    "pack": "ct",
    "ea": "each",
    "ea.": "each",
    "each": "each",
    "g": "g",
    "gram": "g",
    "grams": "g",
    "ml": "ml",
}


def parse_json_field(value: Any) -> dict[str, Any]:
    """Parse item_info, sizing_comp, or tags from CSV (JSON string or dict)."""
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        return {}
    text = value.strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def parse_tags_field(value: Any) -> tuple[str, ...]:
    """Parse tags column (JSON array or Python-list repr)."""
    if value is None:
        return ()
    if isinstance(value, (list, tuple)):
        return tuple(str(t).strip() for t in value if str(t).strip())
    if not isinstance(value, str):
        return ()
    text = value.strip()
    if not text or text == "{}":
        return ()
    try:
        parsed = json.loads(text.replace("'", '"'))
        if isinstance(parsed, list):
            return tuple(str(t).strip() for t in parsed)
    except json.JSONDecodeError:
        pass
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (list, tuple, set)):
            return tuple(str(t).strip() for t in parsed)
    except (SyntaxError, ValueError):
        pass
    return (text,)


def clean_description(raw: str | None, max_chars: int = DESCRIPTION_MAX_CHARS) -> str:
    """Strip HTML, decode entities, remove boilerplate, collapse whitespace."""
    if not raw:
        return ""
    text = html.unescape(raw)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _NON_ALNUM_RE.sub(" ", text.lower())
    text = _WS_RE.sub(" ", text).strip()
    for phrase in DESCRIPTION_BOILERPLATE_PHRASES:
        text = text.replace(phrase, " ")
    text = _WS_RE.sub(" ", text).strip()
    if len(text) > max_chars:
        text = text[:max_chars].rsplit(" ", 1)[0]
    return text


def description_tokens(description_clean: str) -> frozenset[str]:
    if not description_clean:
        return frozenset()
    return frozenset(
        t for t in description_clean.split() if len(t) > 2 and t not in MATCH_STOPWORDS
    )


def normalize_brand(brand_raw: str | None, name: str = "") -> str:
    """Lowercase brand with punctuation stripped; infer from name prefix if missing."""
    brand = _clean_text(brand_raw or "")
    if brand:
        return brand
    if not name:
        return ""
    name_lower = _clean_text(name)
    for pl in sorted(WALMART_PRIVATE_LABEL_BRANDS, key=len, reverse=True):
        if name_lower.startswith(pl):
            return pl
    # National brands: first token before comma/dash (Chobani®, L'Oreal, etc.).
    prefix = re.split(r"[,–—\-|]", name, maxsplit=1)[0].strip()
    prefix = re.sub(r"[®™]", "", prefix)
    words = prefix.split()
    if not words:
        return ""
    return _clean_text(words[0])


def _clean_text(text: str) -> str:
    text = html.unescape(text or "")
    text = text.replace("®", "").replace("™", "")
    text = text.lower()
    text = _NON_ALNUM_RE.sub(" ", text)
    return _WS_RE.sub(" ", text).strip()


def detect_private_label(
    store: str,
    brand_normalized: str,
    name: str,
    is_private_label_flag: Any,
    tags: tuple[str, ...],
) -> bool:
    """Detect Walmart or Wegmans private-label items."""
    if store == "A":
        if _truthy(is_private_label_flag):
            return True
        if brand_normalized in WALMART_PRIVATE_LABEL_BRANDS:
            return True
        name_lower = name.lower()
        for pl in WALMART_PRIVATE_LABEL_BRANDS:
            if name_lower.startswith(pl):
                return True
        return False

    # Store B
    if brand_normalized in {"wegmans"} or brand_normalized.startswith("wegmans "):
        return True
    tags_lower = {t.lower().replace(" ", "_") for t in tags}
    if tags_lower & WEGMANS_PRIVATE_LABEL_MARKERS:
        return True
    if "wegmans brand" in name.lower():
        return True
    return False


def _truthy(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "t"}


def _canonical_unit(raw_unit: str) -> str | None:
    key = raw_unit.lower().strip().rstrip(".")
    key = _WS_RE.sub(" ", key)
    if key in ("fluid ounce", "fluid ounces"):
        return "fl_oz"
    if key.startswith("fl"):
        return "fl_oz"
    return _UNIT_CANONICAL.get(key) or _UNIT_CANONICAL.get(key.rstrip("."))


def _parse_amount_unit(match: re.Match[str]) -> tuple[float, str | None]:
    amount = float(match.group(1))
    unit_raw = match.group(2)
    unit = _canonical_unit(unit_raw) if unit_raw else None
    return amount, unit


def parse_size_from_text(text: str) -> SizeSpec:
    """Extract SizeSpec from product name or size_user_friendly string."""
    if not text:
        return SizeSpec()

    pack_count = 1
    m_pack = _MULTIPACK_RE.search(text)
    if m_pack:
        pack_count = int(m_pack.group(1) or m_pack.group(2))

    if _EACH_RE.search(text) and not _SIZE_RE.search(text):
        return SizeSpec(pack_count=pack_count, amount=1.0, unit="each", is_weight_based=True)

    m_cs = _COUNT_WITH_SIZE_RE.search(text)
    if m_cs:
        pack_count = int(m_cs.group(1))
        amount = float(m_cs.group(2))
        unit = _canonical_unit(m_cs.group(3))
        return SizeSpec(pack_count=pack_count, amount=amount, unit=unit)

    m_count = _COUNT_ONLY_RE.search(text)
    if m_count and not _SIZE_RE.search(text):
        return SizeSpec(pack_count=int(m_count.group(1)), amount=float(m_count.group(1)), unit="ct")

    for pattern in (_SIZE_RE, _COMPACT_SIZE_RE):
        matches = list(pattern.finditer(text))
        if matches:
            # Prefer last size token (often the net content after product title).
            amount, unit = _parse_amount_unit(matches[-1])
            return SizeSpec(pack_count=pack_count, amount=amount, unit=unit)

    return SizeSpec(pack_count=pack_count)


def parse_size(size_user_friendly: str | None, name: str) -> SizeSpec:
    """Parse size with sizing_comp priority, then name regex."""
    if size_user_friendly:
        suf = size_user_friendly.strip()
        if _DIMENSION_RE.match(suf):
            return SizeSpec(pack_count=1, amount=1.0, unit="each")
        spec = parse_size_from_text(suf)
        if not spec.is_empty:
            return spec

    spec = parse_size_from_text(name)
    if spec.is_empty and _EACH_RE.search(name):
        return SizeSpec(pack_count=spec.pack_count, amount=1.0, unit="each", is_weight_based=True)
    return spec


def sizes_match(a: SizeSpec, b: SizeSpec, tolerance: float = 0.02) -> float:
    """
    Compare two SizeSpecs; return score in [0, 1].
    Used by matchers; defined here alongside parsing.
    """
    if a.is_empty or b.is_empty:
        return 0.5

    def total_amount(spec: SizeSpec) -> tuple[float | None, str | None]:
        if spec.amount is None or spec.unit is None:
            return None, None
        return spec.pack_count * spec.amount, spec.unit

    amt_a, unit_a = total_amount(a)
    amt_b, unit_b = total_amount(b)
    if amt_a is None or amt_b is None or unit_a is None or unit_b is None:
        return 0.5

    if unit_a != unit_b:
        converted = _convert_equivalent(unit_a, amt_a, unit_b)
        if converted is None:
            return 0.0
        amt_a = converted

    if a.pack_count != b.pack_count and unit_a not in ("ct", "each"):
        # Allow total-volume equivalence (4 x 5.3 oz vs 21.2 oz).
        pass

    if amt_a <= 0 or amt_b <= 0:
        return 0.5
    ratio = min(amt_a, amt_b) / max(amt_a, amt_b)
    if ratio >= 1.0 - tolerance:
        return 1.0
    if ratio < 0.9:
        return 0.0
    return ratio


def _convert_equivalent(from_unit: str, amount: float, to_unit: str) -> float | None:
    """Safe unit conversions for matching."""
    if from_unit == to_unit:
        return amount
    # fl_oz <-> ml
    if from_unit == "fl_oz" and to_unit == "ml":
        return amount * 29.5735
    if from_unit == "ml" and to_unit == "fl_oz":
        return amount / 29.5735
    # oz (weight) <-> g
    if from_unit == "oz" and to_unit == "g":
        return amount * 28.3495
    if from_unit == "g" and to_unit == "oz":
        return amount / 28.3495
    # ounce label on B may mean weight while A says oz — treat oz and fl_oz as
    # equivalent for liquids when amounts are close (handled by tolerance).
    if {from_unit, to_unit} <= {"oz", "fl_oz"}:
        return amount
    return None


def normalize_name(name: str, brand_normalized: str = "") -> str:
    """Lowercase name with pack noise and brand prefix removed."""
    text = _clean_text(name)
    text = _MULTIPACK_RE.sub(" ", text)
    text = re.sub(r"\(\d+\s*pack\)", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\d+\s*count\b", " ", text, flags=re.IGNORECASE)
    if brand_normalized:
        if text.startswith(brand_normalized):
            text = text[len(brand_normalized) :].strip()
        # Also strip brand tokens at start
        brand_tokens = brand_normalized.split()
        name_tokens = text.split()
        if brand_tokens and name_tokens[: len(brand_tokens)] == brand_tokens:
            text = " ".join(name_tokens[len(brand_tokens) :])
    return _WS_RE.sub(" ", text).strip()


def extract_match_tokens(name_normalized: str, brand_normalized: str) -> frozenset[str]:
    """Meaningful tokens for inverted-index blocking."""
    tokens: set[str] = set()
    for part in (name_normalized, brand_normalized):
        for tok in part.split():
            if len(tok) > 2 and tok not in MATCH_STOPWORDS:
                tokens.add(tok)
    return frozenset(tokens)


def category_bucket(
    store: str,
    category_0: str | None,
    category_1: str | None = None,
) -> str | None:
    """Map store-specific taxonomy to a shared coarse bucket."""
    if not category_0:
        return None
    cat0 = category_0.strip()
    if store == "A":
        return STORE_A_CATEGORY_BUCKETS.get(cat0)
    bucket = STORE_B_CATEGORY_BUCKETS.get(cat0)
    if bucket == "general" and category_1 and category_1.strip() in STORE_B_HEALTH_CATEGORY_1:
        if "health" in category_1.lower() or "medicine" in category_1.lower():
            return "health"
        if "personal care" in category_1.lower() or "makeup" in category_1.lower():
            return "personal_care"
        if "baby" in category_1.lower():
            return "baby"
    return bucket


def is_grocery_scope(store: str, category_0: str | None, name: str) -> bool:
    """Whether item is in grocery-focused scope (A only; B items all eligible)."""
    if store == "B":
        return True
    if category_0 and category_0.strip() in GROCERY_CATEGORY_0_A:
        return True
    if not category_0 or not category_0.strip():
        return _looks_grocery_like(name)
    return False


def _looks_grocery_like(name: str) -> bool:
    """Heuristic for uncategorized Walmart rows with grocery-like names."""
    grocery_hints = (
        "oz",
        "ounce",
        "lb",
        "count",
        "organic",
        "frozen",
        "milk",
        "yogurt",
        "cheese",
        "bread",
        "cereal",
        "sauce",
        "snack",
    )
    lower = name.lower()
    return any(h in lower for h in grocery_hints)


def infer_organic(name: str, tags: tuple[str, ...], is_organic_col: Any) -> bool:
    if _truthy(is_organic_col):
        return True
    if any("organic" in t.lower() for t in tags):
        return True
    return "organic" in name.lower()


def build_product_record(
    *,
    store: str,
    item_id: str,
    name: str,
    brand_raw: str = "",
    url: str = "",
    description: str = "",
    item_info: Any = None,
    sizing_comp: Any = None,
    tags: Any = None,
    is_private_label_col: Any = None,
    is_organic_col: Any = None,
) -> ProductRecord:
    """Build a fully normalized ProductRecord from raw CSV fields."""
    info = parse_json_field(item_info)
    sizing = parse_json_field(sizing_comp)
    tag_tuple = parse_tags_field(tags)

    category_0 = _str_or_none(info.get("category_0"))
    category_1 = _str_or_none(info.get("category_1"))
    category_2 = _str_or_none(info.get("category_2"))
    category_3 = _str_or_none(info.get("category_3"))
    storage_type = _str_or_none(info.get("storage_type"))
    ingredients = _str_or_none(info.get("ingredients"))

    brand_normalized = normalize_brand(brand_raw, name)
    size_user_friendly = _str_or_none(sizing.get("size_user_friendly"))
    size_spec = parse_size(size_user_friendly, name)

    desc_clean = clean_description(description)
    is_pl = detect_private_label(
        store, brand_normalized, name, is_private_label_col, tag_tuple
    )
    is_organic = infer_organic(name, tag_tuple, is_organic_col)
    name_norm = normalize_name(name, brand_normalized)
    bucket = category_bucket(store, category_0, category_1)

    return ProductRecord(
        item_id=item_id,
        store=store,
        name=name.strip(),
        brand_raw=(brand_raw or "").strip(),
        brand_normalized=brand_normalized,
        url=(url or "").strip(),
        category_0=category_0,
        category_1=category_1,
        category_2=category_2,
        category_3=category_3,
        category_bucket=bucket,
        size_spec=size_spec,
        description_clean=desc_clean,
        description_tokens=description_tokens(desc_clean),
        storage_type=storage_type,
        ingredients=ingredients,
        is_organic=is_organic,
        is_private_label=is_pl,
        name_normalized=name_norm,
        match_tokens=extract_match_tokens(name_norm, brand_normalized),
        tags=tag_tuple,
    )


def _str_or_none(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None
