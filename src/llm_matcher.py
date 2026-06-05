"""Optional Azure OpenAI adjudication for ambiguous product matches."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, urlunparse

import yaml

from src.config import DESCRIPTION_LLM_MAX_CHARS, OPENAI_CREDS
from src.models import ProductRecord
from src.scoring import CandidateScore


@dataclass(frozen=True)
class LLMDecision:
    """Structured LLM match decision."""

    item_id_b: str | None
    confidence: float
    rationale: str = ""


class LLMMatcher:
    """Azure OpenAI wrapper with a simple decision cache."""

    def __init__(
        self,
        *,
        creds_path: Path = OPENAI_CREDS,
        cache_path: Path | None = None,
    ) -> None:
        self.creds_path = creds_path
        self.cache_path = cache_path
        self.cache: dict[str, LLMDecision] = {}
        if cache_path and cache_path.exists():
            self._load_cache(cache_path)
        self._client: Any | None = None
        self._deployment_name: str | None = None

    def decide(
        self,
        item_a: ProductRecord,
        candidates: list[tuple[ProductRecord, CandidateScore]],
    ) -> LLMDecision:
        """Return selected Store B candidate or NONE."""
        cache_key = self._cache_key(item_a, candidates)
        if cache_key in self.cache:
            return self.cache[cache_key]
        client, deployment = self._get_client()
        prompt = self._build_prompt(item_a, candidates)
        response = client.chat.completions.create(
            model=deployment,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You match grocery products. Choose the Store B item a shopper "
                        "would consider essentially the same product, or NONE. Return "
                        "strict JSON only."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
        )
        content = response.choices[0].message.content or "{}"
        decision = self._parse_decision(content, {b.item_id for b, _ in candidates})
        self.cache[cache_key] = decision
        if self.cache_path:
            self._append_cache(cache_key, decision)
        return decision

    def _get_client(self) -> tuple[Any, str]:
        if self._client is not None and self._deployment_name:
            return self._client, self._deployment_name

        config = yaml.safe_load(self.creds_path.read_text(encoding="utf-8")) or {}
        openai_config = config.get("openai", config)
        endpoint = str(openai_config["endpoint"]).rstrip("/")
        api_key = openai_config["api_key"]
        deployment = openai_config["deployment_name"]
        if _is_openai_v1_base_url(endpoint):
            from openai import OpenAI

            self._client = OpenAI(
                base_url=f"{endpoint}/",
                api_key=api_key,
            )
        else:
            from openai import AzureOpenAI

            self._client = AzureOpenAI(
                azure_endpoint=_azure_resource_endpoint(endpoint),
                api_key=api_key,
                api_version=openai_config.get("api_version", "2024-10-21"),
            )
        self._deployment_name = deployment
        return self._client, deployment

    def _build_prompt(
        self,
        item_a: ProductRecord,
        candidates: list[tuple[ProductRecord, CandidateScore]],
    ) -> str:
        payload = {
            "store_a": _product_payload(item_a),
            "store_b_candidates": [
                {
                    **_product_payload(item_b),
                    "candidate_score": score.score,
                    "features": score.features,
                }
                for item_b, score in candidates
            ],
            "instructions": (
                "Return JSON: {\"item_id_B\": \"...\" | null, "
                "\"confidence\": 0.0-1.0, \"rationale\": \"short\"}. "
                "Do not pick candidates with clearly incompatible brand, size, "
                "category, storage type, or packaging."
            ),
        }
        return json.dumps(payload, ensure_ascii=False)

    def _parse_decision(self, raw: str, allowed_ids: set[str]) -> LLMDecision:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return LLMDecision(None, 0.0, "Invalid JSON from LLM")
        item_id = data.get("item_id_B") or data.get("item_id_b")
        item_id_s = str(item_id).strip() if item_id is not None else ""
        if not item_id_s or item_id_s.upper() == "NONE" or item_id_s not in allowed_ids:
            item_id_s = ""
        try:
            confidence = float(data.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        return LLMDecision(
            item_id_b=item_id_s or None,
            confidence=max(0.0, min(confidence, 1.0)),
            rationale=str(data.get("rationale", ""))[:240],
        )

    def _load_cache(self, path: Path) -> None:
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                self.cache[row["key"]] = LLMDecision(
                    item_id_b=row.get("item_id_b"),
                    confidence=float(row.get("confidence", 0.0)),
                    rationale=row.get("rationale", ""),
                )

    def _append_cache(self, key: str, decision: LLMDecision) -> None:
        assert self.cache_path is not None
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "key": key,
                        "item_id_b": decision.item_id_b,
                        "confidence": decision.confidence,
                        "rationale": decision.rationale,
                    },
                    ensure_ascii=False,
                )
            )
            fh.write("\n")

    @staticmethod
    def _cache_key(
        item_a: ProductRecord,
        candidates: list[tuple[ProductRecord, CandidateScore]],
    ) -> str:
        return "|".join([item_a.item_id, *[b.item_id for b, _ in candidates]])


def _product_payload(product: ProductRecord) -> dict[str, Any]:
    return {
        "item_id": product.item_id,
        "name": product.name,
        "brand": product.brand_normalized,
        "private_label": product.is_private_label,
        "size": {
            "pack_count": product.size_spec.pack_count,
            "amount": product.size_spec.amount,
            "unit": product.size_spec.unit,
        },
        "category": [
            c
            for c in (
                product.category_0,
                product.category_1,
                product.category_2,
                product.category_3,
            )
            if c
        ],
        "storage_type": product.storage_type,
        "organic": product.is_organic,
        "description": product.description_clean[:DESCRIPTION_LLM_MAX_CHARS],
    }


def _is_openai_v1_base_url(endpoint: str) -> bool:
    """Whether endpoint is already an OpenAI-compatible /openai/v1 API base."""
    parsed = urlparse(endpoint)
    return parsed.path.rstrip("/").endswith("/openai/v1")


def _azure_resource_endpoint(endpoint: str) -> str:
    """Normalize Azure endpoint to the resource root expected by AzureOpenAI."""
    parsed = urlparse(endpoint)
    path = parsed.path.rstrip("/")
    if path.endswith("/openai/v1"):
        path = path[: -len("/openai/v1")]
    elif path.endswith("/openai"):
        path = path[: -len("/openai")]
    return urlunparse((parsed.scheme, parsed.netloc, path, "", "", "")).rstrip("/")
