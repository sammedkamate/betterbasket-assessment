"""Paths, thresholds, and normalization constants."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_STORE_A = PROJECT_ROOT / "grocery_store_a_items_final.csv"
DEFAULT_STORE_B = PROJECT_ROOT / "grocery_store_b_items_final.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "matches.csv"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DEBUG_OUTPUT = DEFAULT_DATA_DIR / "match_debug.csv"
DEFAULT_LLM_CACHE = DEFAULT_DATA_DIR / "llm_match_cache.jsonl"
DEFAULT_NORMALIZED_STORE_A = DEFAULT_DATA_DIR / "normalized_store_a.jsonl"
DEFAULT_NORMALIZED_STORE_B = DEFAULT_DATA_DIR / "normalized_store_b.jsonl"
DEFAULT_CANDIDATE_SAMPLES = DEFAULT_DATA_DIR / "candidate_samples.jsonl"
OPENAI_CREDS = PROJECT_ROOT / "openai_creds.yaml"

# Store A categories included in grocery-focused matching scope.
GROCERY_CATEGORY_0_A: frozenset[str] = frozenset(
    {
        "Food",
        "Health and Medicine",
        "Personal Care",
        "Household Essentials",
        "Pets",
        "Baby",
        "Beauty",
    }
)

# Walmart / store-brand names (normalized lowercase).
WALMART_PRIVATE_LABEL_BRANDS: frozenset[str] = frozenset(
    {
        "great value",
        "marketside",
        "equate",
        "mainstays",
        "freshness guaranteed",
        "sam's choice",
        "parent's choice",
        "ol' roy",
        "special kitty",
        "bettergoods",
        "backyard grill",
        "world table",
        "clear american",
        "golden rewards",
        "pen+gear",
        "your zone",
        "hyper tough",
        "better homes & gardens",
    }
)

WEGMANS_PRIVATE_LABEL_MARKERS: frozenset[str] = frozenset(
    {"wegmans", "wegmans brand", "wegmans_brand"}
)

# Tokens dropped from inverted-index keys (not from fuzzy name compare).
MATCH_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "by",
        "count",
        "ct",
        "each",
        "for",
        "fresh",
        "new",
        "of",
        "or",
        "oz",
        "pack",
        "pk",
        "the",
        "value",
        "with",
        "without",
    }
)

# Store A category_0 -> coarse bucket for blocking/scoring.
STORE_A_CATEGORY_BUCKETS: dict[str, str] = {
    "Food": "food",
    "Health and Medicine": "health",
    "Personal Care": "personal_care",
    "Beauty": "personal_care",
    "Household Essentials": "household",
    "Pets": "pets",
    "Baby": "baby",
}

# Store B category_0 -> same coarse buckets.
STORE_B_CATEGORY_BUCKETS: dict[str, str] = {
    "Grocery": "food",
    "Frozen": "food",
    "Dairy": "food",
    "Bakery": "food",
    "Meat": "food",
    "Produce & Floral": "food",
    "Prepared Foods": "food",
    "Cheese": "food",
    "Seafood": "food",
    "More Departments": "general",
    "Beer, Wine & Spirits": "food",
}

# B buckets that align with A "health" / personal paths when category_1 hints apply.
STORE_B_HEALTH_CATEGORY_1: frozenset[str] = frozenset(
    {
        "Health & Wellness",
        "Vitamins & Supplements",
        "Medicine & First Aid",
        "Personal Care and Makeup",
    }
)

DESCRIPTION_BOILERPLATE_PHRASES: tuple[str, ...] = (
    "visit us at",
    "great value products provide",
    "chosen with care",
    "we only offer products we love",
    "the wegmans family",
)

DESCRIPTION_MAX_CHARS = 500
DESCRIPTION_LLM_MAX_CHARS = 200

# Candidate retrieval caps. Blocking is the fast brand/category/token recall
# layer. It can return up to this many Store B records before hybrid retrieval
# merges and reranks them.
MAX_CANDIDATES_PER_A = 100

# Hybrid retrieval / matching defaults.
# Final number of merged Store B candidates kept per Store A item after
# semantic retrieval, keyword retrieval, and blocking retrieval are combined.
DEFAULT_MATCH_TOP_K = 50

# Minimum final confidence required to write a row to matches.csv.
DEFAULT_MIN_CONFIDENCE = 0.70

# Scores in this band are considered ambiguous enough for LLM review. The LLM
# is skipped for strong scored matches and very weak candidates.
DEFAULT_LLM_BORDERLINE_LOW = 0.60
DEFAULT_LLM_BORDERLINE_HIGH = 0.70

# Number of top scored Store B candidates sent to the LLM for an ambiguous item.
DEFAULT_LLM_TOP_N = 2

# Minimum LLM confidence required before an LLM-selected candidate can replace
# the scorer's top candidate.
LLM_ACCEPT_CONFIDENCE = 0.70

# Hard cap for LLM calls in one pipeline run. This prevents rate-limit spirals;
# set to None only if your Azure quota can handle the full workload.
DEFAULT_MAX_LLM_CALLS = 250

# Retrieval merge weights. These only rank the candidate pool before final
# scoring; they do not decide the final match.
RETRIEVAL_SEARCH_MULTIPLIER = 3
RETRIEVAL_SEMANTIC_WEIGHT_BASE = 0.50
RETRIEVAL_KEYWORD_WEIGHT_BASE = 0.30
RETRIEVAL_BLOCKING_WEIGHT = 0.20

# Final scoring weights. Semantic/keyword weights are adjusted dynamically below
# based on whether the Store A item is a national brand or private-label/generic.
SCORE_SEMANTIC_WEIGHT_BASE = 0.21
SCORE_KEYWORD_WEIGHT_BASE = 0.16
SCORE_NAME_FUZZY_WEIGHT = 0.10
SCORE_BRAND_WEIGHT = 0.15
SCORE_SIZE_WEIGHT = 0.14
SCORE_CATEGORY_WEIGHT = 0.10
SCORE_STORAGE_WEIGHT = 0.04
SCORE_PACKAGING_WEIGHT = 0.04
SCORE_DESCRIPTION_WEIGHT = 0.04
SCORE_BLOCKING_WEIGHT = 0.02

# Dynamic semantic/keyword adjustment:
# - national brands get keyword boost because exact product tokens, flavor, and
#   variant matter more once brand is known
# - private-label/generic items get semantic boost because equivalent products
#   often use different wording across stores
NATIONAL_BRAND_KEYWORD_WEIGHT_SHIFT = 0.04
PRIVATE_LABEL_SEMANTIC_WEIGHT_SHIFT = 0.04

# Compatibility feature scores.
BRAND_EXACT_SCORE = 1.00
BRAND_PRIVATE_LABEL_EQUIVALENT_SCORE = 0.85
BRAND_PRIVATE_TO_NATIONAL_SCORE = 0.25
BRAND_DIFFERENT_NATIONAL_SCORE = 0.10
BRAND_ONE_MISSING_SCORE = 0.55
BRAND_BOTH_MISSING_SCORE = 0.70
CATEGORY_BUCKET_MATCH_SCORE = 0.80
CATEGORY_MISSING_SCORE = 0.50
CATEGORY_BUCKET_MISMATCH_SCORE = 0.15
TERM_MISSING_SCORE = 0.55
TERM_MATCH_SCORE = 1.00
TERM_MISMATCH_SCORE = 0.35
ORGANIC_MISMATCH_SCORE = 0.75

# Hard incompatibility safeguards. These cap unsafe candidates and prevent the
# LLM from overriding obvious mismatches.
HARD_INCOMPATIBLE_MAX_SCORE = 0.49
NATIONAL_BRAND_NAME_FUZZY_OVERRIDE_THRESHOLD = 0.92
CATEGORY_NAME_FUZZY_OVERRIDE_THRESHOLD = 0.88
STORAGE_NAME_FUZZY_OVERRIDE_THRESHOLD = 0.88
HARD_CATEGORY_MAX_SCORE = 0.15
HARD_STORAGE_MAX_SCORE = 0.35

# LLM routing thresholds. LLM review happens only when the final score is in the
# borderline band above, or when the top two candidates are very close.
CLOSE_RACE_SCORE_DELTA = 0.03
CLOSE_RACE_MIN_SECOND_SCORE = 0.62
CLOSE_RACE_MAX_TOP_SCORE = 0.72
