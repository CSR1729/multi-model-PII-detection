from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

from .table_column_signals import TableColumnSignal
from .table_controls import required_controls_for_table
from .table_models import (
    ALLOWED_TABLE_CONFIDENCE,
    TableClassificationResult,
    TableLLMReviewStatus,
    is_valid_table_archetype,
    is_valid_table_classification,
    max_table_classification,
)
from .table_risk import minimum_score_for_classification


SYSTEM_PROMPT = """You are a bounded table-level data classification reviewer.
Use only the provided safe summary. Do not infer from raw values because raw values are not provided.
You may improve explanations, suggest additive controls, suggest confidence, suggest an archetype, or upgrade classification.
You must not downgrade the deterministic classification or remove required controls.
Return JSON only. Do not use markdown."""


def review_table_with_llm(
    *,
    llm_client: Any,
    result: TableClassificationResult,
    signals: list[TableColumnSignal],
    domain_hint: str | None = None,
    timeout_seconds: float = 60.0,
) -> TableClassificationResult:
    payload = _safe_payload(result, signals, domain_hint)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(payload, sort_keys=True)},
    ]

    try:
        response_text = llm_client.complete(messages, timeout=timeout_seconds)
    except Exception:
        return _with_status(result, "failed_fallback", "SLM review failed; deterministic table result retained")

    try:
        parsed = json.loads(response_text)
    except Exception:
        return _with_status(result, "invalid_response_fallback", "SLM returned malformed JSON; deterministic table result retained")
    if not isinstance(parsed, dict):
        return _with_status(result, "invalid_response_fallback", "SLM response must be a JSON object")

    classification = parsed.get("classification", result.classification)
    if not isinstance(classification, str) or not is_valid_table_classification(classification):
        return _with_status(result, "invalid_response_fallback", "SLM returned an invalid table classification")
    if max_table_classification(result.classification, classification) != classification:
        return _with_status(result, "downgrade_rejected", "SLM attempted to downgrade deterministic classification")

    archetype = parsed.get("archetype", result.archetype)
    if not isinstance(archetype, str) or not is_valid_table_archetype(archetype):
        return _with_status(result, "invalid_response_fallback", "SLM returned an invalid table archetype")

    confidence = parsed.get("confidence", result.confidence)
    if not isinstance(confidence, str) or confidence not in ALLOWED_TABLE_CONFIDENCE:
        return _with_status(result, "invalid_response_fallback", "SLM returned an invalid confidence")

    review_required_raw = parsed.get("review_required", result.review_required)
    if not isinstance(review_required_raw, bool):
        return _with_status(result, "invalid_response_fallback", "SLM returned an invalid review_required value")

    response_controls = _optional_string_list(parsed, "required_controls")
    if response_controls is None:
        return _with_status(result, "invalid_response_fallback", "SLM returned invalid required_controls")
    if "required_controls" in parsed and not set(result.required_controls).issubset(response_controls):
        return _with_status(result, "invalid_response_fallback", "SLM attempted to remove deterministic controls")

    additional_controls = _optional_string_list(parsed, "additional_controls")
    if additional_controls is None:
        return _with_status(result, "invalid_response_fallback", "SLM returned invalid additional_controls")

    control_reasons = _optional_string_list(parsed, "control_reasons")
    if control_reasons is None:
        return _with_status(result, "invalid_response_fallback", "SLM returned invalid control_reasons")

    slm_reasons = _optional_string_list(parsed, "classification_reasons")
    if slm_reasons is None:
        return _with_status(result, "invalid_response_fallback", "SLM returned invalid classification_reasons")
    review_reasons = _optional_string_list(parsed, "review_reasons")
    if review_reasons is None:
        return _with_status(result, "invalid_response_fallback", "SLM returned invalid review_reasons")
    explanation = parsed.get("explanation")
    if explanation is not None and not isinstance(explanation, str):
        return _with_status(result, "invalid_response_fallback", "SLM returned invalid explanation")

    deterministic_controls, deterministic_control_reasons = required_controls_for_table(
        classification,
        signals,
        result.combination_risks,
        archetype,
    )
    required_controls = _ordered_unique(
        [*result.required_controls, *deterministic_controls, *response_controls, *additional_controls]
    )
    next_control_reasons = _ordered_unique([*result.control_reasons, *deterministic_control_reasons, *control_reasons])
    next_reasons = _ordered_unique(
        [
            *result.classification_reasons,
            *slm_reasons,
            *review_reasons,
            *([explanation] if explanation else []),
        ]
    )

    return replace(
        result,
        classification=classification,
        confidence=confidence,
        risk_score=max(result.risk_score, minimum_score_for_classification(classification)),
        archetype=archetype,
        review_required=result.review_required or review_required_raw,
        classification_reasons=next_reasons,
        required_controls=required_controls,
        control_reasons=next_control_reasons,
        llm_review_status="success",
    )


def _safe_payload(
    result: TableClassificationResult,
    signals: list[TableColumnSignal],
    domain_hint: str | None,
) -> dict[str, Any]:
    return {
        "table_name": result.table_name,
        "domain_hint": domain_hint,
        "deterministic_classification": result.classification,
        "deterministic_min_classification": result.deterministic_min_classification,
        "risk_score": result.risk_score,
        "table_archetype": result.archetype,
        "review_required": result.review_required,
        "combination_risks": list(result.combination_risks),
        "required_controls": list(result.required_controls),
        "column_signal_summary": [
            {
                "column_name": signal.column_name,
                "data_classification": signal.data_classification,
                "data_category": signal.data_category,
                "pii_category": signal.pii_category,
                "pii_sub_labels": list(signal.pii_sub_labels),
                "sub_labels": list(signal.sub_labels),
                "sensitive_sub_labels": list(signal.sensitive_sub_labels),
                "needs_human_review": signal.needs_human_review,
                "llm_review_status": signal.llm_review_status,
            }
            for signal in signals
        ],
    }


def _with_status(
    result: TableClassificationResult,
    status: TableLLMReviewStatus,
    reason: str,
) -> TableClassificationResult:
    return replace(
        result,
        llm_review_status=status,
        classification_reasons=_ordered_unique([*result.classification_reasons, reason]),
    )


def _optional_string_list(parsed: dict[str, Any], key: str) -> set[str] | None:
    if key not in parsed:
        return set()
    values = parsed[key]
    if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
        return None
    return set(values)


def _ordered_unique(values: list[str] | tuple[str, ...] | set[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        if value not in seen:
            ordered.append(value)
            seen.add(value)
    return ordered
