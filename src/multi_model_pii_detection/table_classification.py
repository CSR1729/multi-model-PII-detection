from __future__ import annotations

from typing import Any

from .models import ColumnPIIResult
from .table_archetypes import detect_table_archetype
from .table_column_signals import signals_from_column_results
from .table_combinations import (
    COMBINATION_BUSINESS_SPARSE_PII_CONFLICT,
    COMBINATION_FREE_TEXT_PII_REVIEW,
    COMBINATION_MANY_REVIEW_COLUMNS,
    detect_combination_risks,
    minimum_classification_for_combination_risks,
)
from .table_controls import required_controls_for_table
from .table_llm_review import review_table_with_llm
from .table_models import TableClassificationResult, max_table_classification
from .table_policy_rag import PolicyRetriever, apply_policy_context
from .table_risk import assess_table_risk, minimum_score_for_classification


def classify_table(
    column_results: list[ColumnPIIResult],
    table_name: str,
    domain_hint: str | None = None,
    use_llm: bool = False,
    llm_client: Any = None,
    use_policy_rag: bool = False,
    policy_retriever: PolicyRetriever | None = None,
) -> TableClassificationResult:
    signals = signals_from_column_results(column_results)
    risk = assess_table_risk(signals)
    archetype_detection = detect_table_archetype(table_name, signals, domain_hint)
    combination_risks = detect_combination_risks(
        signals,
        table_name=table_name,
        domain_hint=domain_hint,
        archetype=archetype_detection.archetype,
    )
    combination_min, combination_reasons = minimum_classification_for_combination_risks(combination_risks)
    deterministic_min = max_table_classification(risk.deterministic_min_classification, combination_min)
    final_classification = max_table_classification(risk.score_classification, deterministic_min)
    risk_score = max(risk.risk_score, minimum_score_for_classification(final_classification))
    controls, control_reasons = required_controls_for_table(
        final_classification,
        signals,
        combination_risks,
        archetype_detection.archetype,
    )
    review_required = (
        risk.review_required
        or archetype_detection.review_required
        or any(
            risk_id
            in {
                COMBINATION_FREE_TEXT_PII_REVIEW,
                COMBINATION_MANY_REVIEW_COLUMNS,
                COMBINATION_BUSINESS_SPARSE_PII_CONFLICT,
            }
            for risk_id in combination_risks
        )
    )

    classification_reasons = [
        *risk.classification_reasons,
        *combination_reasons,
        f"archetype detected as {archetype_detection.archetype}",
        f"final classification selected as {final_classification}",
    ]
    deterministic_min_reasons = [*risk.deterministic_min_reasons, *combination_reasons]
    result = TableClassificationResult(
        table_name=table_name,
        classification=final_classification,
        deterministic_min_classification=deterministic_min,
        confidence=_confidence_for(review_required, signals, combination_risks),
        risk_score=risk_score,
        archetype=archetype_detection.archetype,
        review_required=review_required,
        classification_reasons=_ordered_unique(classification_reasons),
        deterministic_min_reasons=_ordered_unique(deterministic_min_reasons),
        combination_risks=combination_risks,
        required_controls=controls,
        control_reasons=control_reasons,
        llm_review_status="not_implemented" if use_llm else "not_requested",
        policy_context_ids=[],
    )

    if use_llm and llm_client is not None:
        result = review_table_with_llm(
            llm_client=llm_client,
            result=result,
            signals=signals,
            domain_hint=domain_hint,
        )
    if use_policy_rag:
        result = apply_policy_context(
            result=result,
            signals=signals,
            policy_retriever=policy_retriever,
            domain_hint=domain_hint,
        )
    return result


def _confidence_for(review_required: bool, signals: list[object], combination_risks: list[str]) -> str:
    if not signals or COMBINATION_MANY_REVIEW_COLUMNS in combination_risks:
        return "low"
    if review_required:
        return "medium"
    return "high"


def _ordered_unique(values: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        if value not in seen:
            ordered.append(value)
            seen.add(value)
    return ordered
