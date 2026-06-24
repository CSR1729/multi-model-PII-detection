from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Protocol

from .table_column_signals import TableColumnSignal
from .table_models import TableClassificationResult


@dataclass(frozen=True)
class PolicyContext:
    policy_id: str
    title: str
    source: str
    snippet: str
    applicable_controls: list[str] = field(default_factory=list)
    classification_guidance: str = ""

    def __post_init__(self) -> None:
        for field_name in ("policy_id", "title", "source", "snippet", "classification_guidance"):
            if not isinstance(getattr(self, field_name), str):
                raise ValueError(f"{field_name} must be a string")
        if not isinstance(self.applicable_controls, list) or not all(
            isinstance(control, str) for control in self.applicable_controls
        ):
            raise ValueError("applicable_controls must be a list of strings")
        object.__setattr__(self, "applicable_controls", list(self.applicable_controls))


class PolicyRetriever(Protocol):
    def retrieve(self, query: dict[str, Any]) -> list[PolicyContext] | list[dict[str, Any]]:
        ...


def apply_policy_context(
    *,
    result: TableClassificationResult,
    signals: list[TableColumnSignal],
    policy_retriever: PolicyRetriever | None,
    domain_hint: str | None = None,
) -> TableClassificationResult:
    if policy_retriever is None:
        return result

    query = safe_policy_query(result, signals, domain_hint)
    try:
        raw_contexts = policy_retriever.retrieve(query)
    except Exception:
        return result

    contexts = _normalize_contexts(raw_contexts)
    if not contexts:
        return result

    policy_ids = _ordered_unique([*result.policy_context_ids, *[context.policy_id for context in contexts]])
    controls = _ordered_unique(
        [
            *result.required_controls,
            *[control for context in contexts for control in context.applicable_controls],
        ]
    )
    control_reasons = _ordered_unique(
        [
            *result.control_reasons,
            *[
                f"policy {context.policy_id} recommends {control}"
                for context in contexts
                for control in context.applicable_controls
            ],
        ]
    )
    classification_reasons = _ordered_unique(
        [
            *result.classification_reasons,
            *[
                f"policy {context.policy_id}: {context.classification_guidance}"
                for context in contexts
                if context.classification_guidance
            ],
        ]
    )

    return replace(
        result,
        policy_context_ids=policy_ids,
        required_controls=controls,
        control_reasons=control_reasons,
        classification_reasons=classification_reasons,
    )


def safe_policy_query(
    result: TableClassificationResult,
    signals: list[TableColumnSignal],
    domain_hint: str | None = None,
) -> dict[str, Any]:
    return {
        "table_name": result.table_name,
        "domain_hint": domain_hint,
        "deterministic_classification": result.classification,
        "table_archetype": result.archetype,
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
            }
            for signal in signals
        ],
        "combination_risks": list(result.combination_risks),
        "required_controls": list(result.required_controls),
    }


def _normalize_contexts(raw_contexts: object) -> list[PolicyContext]:
    if not isinstance(raw_contexts, list):
        return []
    contexts: list[PolicyContext] = []
    for raw in raw_contexts:
        try:
            if isinstance(raw, PolicyContext):
                contexts.append(raw)
            elif isinstance(raw, dict):
                contexts.append(PolicyContext(**raw))
        except (TypeError, ValueError):
            return []
    return contexts


def _ordered_unique(values: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        if value not in seen:
            ordered.append(value)
            seen.add(value)
    return ordered
