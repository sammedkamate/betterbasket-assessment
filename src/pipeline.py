"""End-to-end BetterBasket product matching pipeline."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

from src.config import (
    DEFAULT_CANDIDATE_SAMPLES,
    DEFAULT_DEBUG_OUTPUT,
    DEFAULT_LLM_BORDERLINE_HIGH,
    DEFAULT_LLM_BORDERLINE_LOW,
    DEFAULT_LLM_CACHE,
    DEFAULT_LLM_TOP_N,
    DEFAULT_MATCH_TOP_K,
    DEFAULT_MAX_LLM_CALLS,
    DEFAULT_MIN_CONFIDENCE,
    DEFAULT_NORMALIZED_STORE_A,
    DEFAULT_NORMALIZED_STORE_B,
    DEFAULT_OUTPUT,
    DEFAULT_STORE_A,
    DEFAULT_STORE_B,
    LLM_ACCEPT_CONFIDENCE,
    OPENAI_CREDS,
)
from src.llm_matcher import LLMMatcher
from src.loader import load_products_a, load_products_b
from src.models import ProductRecord
from src.retrieval import HybridRetriever
from src.scoring import CandidateScore, score_candidates
from src.serialize import read_jsonl, write_jsonl


@dataclass
class PipelineResult:
    """Artifacts and summary statistics from the end-to-end match run."""

    output_path: Path
    debug_path: Path
    samples_path: Path | None
    total_a: int
    matched_count: int
    llm_reviewed_count: int
    llm_selected_count: int


def run_pipeline(
    *,
    store_a_path: Path = DEFAULT_STORE_A,
    store_b_path: Path = DEFAULT_STORE_B,
    output_path: Path = DEFAULT_OUTPUT,
    debug_path: Path = DEFAULT_DEBUG_OUTPUT,
    no_write: bool = False,
    use_cache: bool = False,
    write_samples: bool = False,
    limit_a: int | None = None,
    limit_b: int | None = None,
    top_k: int = DEFAULT_MATCH_TOP_K,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    use_llm: bool = True,
    llm_cache_path: Path = DEFAULT_LLM_CACHE,
    llm_borderline_low: float = DEFAULT_LLM_BORDERLINE_LOW,
    llm_borderline_high: float = DEFAULT_LLM_BORDERLINE_HIGH,
    llm_top_n: int = DEFAULT_LLM_TOP_N,
    max_llm_calls: int | None = DEFAULT_MAX_LLM_CALLS,
) -> PipelineResult:
    """Run the full hybrid matcher and write matches.csv plus debug CSV."""
    store_a, store_b = _load_products(
        store_a_path,
        store_b_path,
        use_cache=use_cache,
        no_write=no_write,
        limit_a=limit_a,
        limit_b=limit_b,
    )
    retriever = HybridRetriever.build(store_b)
    llm = LLMMatcher(creds_path=OPENAI_CREDS, cache_path=llm_cache_path) if use_llm else None

    if not no_write:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        debug_path.parent.mkdir(parents=True, exist_ok=True)
        if write_samples:
            DEFAULT_CANDIDATE_SAMPLES.parent.mkdir(parents=True, exist_ok=True)

    matched_count = 0
    llm_reviewed_count = 0
    llm_selected_count = 0
    llm_rate_limited = False
    samples_path = DEFAULT_CANDIDATE_SAMPLES if write_samples and not no_write else None

    match_fh = None
    debug_fh = None
    samples_fh = None
    try:
        writer = None
        debug_writer = None
        if not no_write:
            match_fh = output_path.open("w", encoding="utf-8", newline="")
            writer = csv.DictWriter(match_fh, fieldnames=["item_id_A", "item_id_B", "score"])
            writer.writeheader()
            debug_fh = debug_path.open("w", encoding="utf-8", newline="")
            debug_writer = _debug_writer(debug_fh)
            if samples_path:
                samples_fh = samples_path.open("w", encoding="utf-8")

        for item_a in store_a:
            retrieved = retriever.retrieve(item_a, top_k=top_k)
            scored = score_candidates(
                item_a,
                retrieved,
                retriever.store_b_index.products,
                retriever.profiles_b,
                borderline_low=llm_borderline_low,
                borderline_high=llm_borderline_high,
            )
            if not scored:
                continue

            if samples_fh:
                _write_sample(samples_fh, item_a, scored[:5], retriever)

            selected = scored[0]
            selected_by = "score"
            llm_rationale = ""
            can_call_llm = (
                llm is not None
                and selected.needs_llm
                and not llm_rate_limited
                and (max_llm_calls is None or llm_reviewed_count < max_llm_calls)
            )
            if can_call_llm:
                llm_reviewed_count += 1
                llm_candidates = [
                    (retriever.product_b(score.item_id_b), score)
                    for score in scored[:llm_top_n]
                    if not score.hard_incompatible
                ]
                if llm_candidates:
                    try:
                        decision = llm.decide(item_a, llm_candidates)
                    except Exception as exc:
                        if _is_rate_limit_error(exc):
                            llm_rate_limited = True
                            llm_rationale = "LLM skipped after rate limit"
                            decision = None
                        else:
                            raise
                    if decision is None:
                        pass
                    else:
                        llm_rationale = decision.rationale
                        if decision.item_id_b:
                            matching_score = next(
                                (
                                    score
                                    for _, score in llm_candidates
                                    if score.item_id_b == decision.item_id_b
                                ),
                                None,
                            )
                            if matching_score and decision.confidence >= LLM_ACCEPT_CONFIDENCE:
                                selected = CandidateScore(
                                    item_id_b=matching_score.item_id_b,
                                    score=max(matching_score.score, decision.confidence),
                                    features=matching_score.features,
                                    sources=matching_score.sources,
                                    hard_incompatible=matching_score.hard_incompatible,
                                    needs_llm=matching_score.needs_llm,
                                )
                                selected_by = "llm"
                                llm_selected_count += 1

            if selected.score >= min_confidence and not selected.hard_incompatible:
                if writer:
                    writer.writerow(
                        {
                            "item_id_A": item_a.item_id,
                            "item_id_B": selected.item_id_b,
                            "score": selected.score,
                        }
                    )
                matched_count += 1

            if debug_writer:
                _write_debug(
                    debug_writer,
                    item_a,
                    scored,
                    selected,
                    retriever.product_b(selected.item_id_b),
                    selected_by,
                    llm_rationale,
                )
    finally:
        for fh in (samples_fh, debug_fh, match_fh):
            if fh:
                fh.close()

    return PipelineResult(
        output_path=output_path,
        debug_path=debug_path,
        samples_path=samples_path,
        total_a=len(store_a),
        matched_count=matched_count,
        llm_reviewed_count=llm_reviewed_count,
        llm_selected_count=llm_selected_count,
    )


def _load_products(
    store_a_path: Path,
    store_b_path: Path,
    *,
    use_cache: bool,
    no_write: bool,
    limit_a: int | None,
    limit_b: int | None,
) -> tuple[list[ProductRecord], list[ProductRecord]]:
    if use_cache and DEFAULT_NORMALIZED_STORE_A.exists() and DEFAULT_NORMALIZED_STORE_B.exists():
        store_a = read_jsonl(DEFAULT_NORMALIZED_STORE_A)
        store_b = read_jsonl(DEFAULT_NORMALIZED_STORE_B)
    else:
        store_a = load_products_a(store_a_path, grocery_only=False)
        store_b = load_products_b(store_b_path)
        if not no_write:
            write_jsonl(DEFAULT_NORMALIZED_STORE_A, store_a)
            write_jsonl(DEFAULT_NORMALIZED_STORE_B, store_b)

    if limit_a is not None:
        store_a = store_a[:limit_a]
    if limit_b is not None:
        store_b = store_b[:limit_b]
    return store_a, store_b


def _debug_writer(fh) -> csv.DictWriter:
    writer = csv.DictWriter(
        fh,
        fieldnames=[
            "item_id_A",
            "name_A",
            "item_id_B",
            "name_B",
            "score",
            "selected_by",
            "hard_incompatible",
            "needs_llm",
            "sources",
            "features_json",
            "llm_rationale",
        ],
    )
    writer.writeheader()
    return writer


def _write_debug(
    writer: csv.DictWriter,
    item_a: ProductRecord,
    scored: list[CandidateScore],
    selected: CandidateScore,
    selected_b: ProductRecord,
    selected_by: str,
    llm_rationale: str,
) -> None:
    top = scored[0]
    writer.writerow(
        {
            "item_id_A": item_a.item_id,
            "name_A": item_a.name,
            "item_id_B": selected.item_id_b,
            "name_B": selected_b.name,
            "score": selected.score,
            "selected_by": selected_by,
            "hard_incompatible": selected.hard_incompatible,
            "needs_llm": top.needs_llm,
            "sources": "|".join(selected.sources),
            "features_json": json.dumps(selected.features, sort_keys=True),
            "llm_rationale": llm_rationale,
        }
    )


def _write_sample(
    fh,
    item_a: ProductRecord,
    scored: list[CandidateScore],
    retriever: HybridRetriever,
) -> None:
    row = {
        "item_id_A": item_a.item_id,
        "name_A": item_a.name,
        "candidates": [
            {
                "item_id_B": score.item_id_b,
                "name_B": retriever.product_b(score.item_id_b).name,
                "score": score.score,
                "hard_incompatible": score.hard_incompatible,
                "features": score.features,
            }
            for score in scored
        ],
    }
    fh.write(json.dumps(row, ensure_ascii=False))
    fh.write("\n")


def _is_rate_limit_error(exc: Exception) -> bool:
    return exc.__class__.__name__ == "RateLimitError"
