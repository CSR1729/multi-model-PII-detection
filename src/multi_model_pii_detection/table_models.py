from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


TableClassification = Literal[
    "public_table",
    "internal_table",
    "business_confidential_table",
    "pii_restricted_table",
    "highly_restricted_table",
]
TableConfidence = Literal["low", "medium", "high"]
TableArchetype = Literal[
    "customer_master",
    "account_master",
    "transaction_fact",
    "payment_card_table",
    "auth_secret_store",
    "telecom_subscriber_profile",
    "telecom_network_kpi_fact",
    "healthcare_patient_record",
    "education_student_record",
    "audit_finance_ledger",
    "insurance_policy_table",
    "product_reference",
    "support_ticket_table",
    "application_log",
    "unknown_mixed_table",
]
TableLLMReviewStatus = Literal[
    "not_requested",
    "not_implemented",
    "success",
    "failed_fallback",
    "invalid_response_fallback",
    "downgrade_rejected",
]

ALLOWED_TABLE_CLASSIFICATIONS: tuple[TableClassification, ...] = (
    "public_table",
    "internal_table",
    "business_confidential_table",
    "pii_restricted_table",
    "highly_restricted_table",
)
TABLE_RISK_ORDER: dict[TableClassification, int] = {
    classification: index for index, classification in enumerate(ALLOWED_TABLE_CLASSIFICATIONS)
}
ALLOWED_TABLE_CONFIDENCE: tuple[TableConfidence, ...] = ("low", "medium", "high")
ALLOWED_TABLE_ARCHETYPES: tuple[TableArchetype, ...] = (
    "customer_master",
    "account_master",
    "transaction_fact",
    "payment_card_table",
    "auth_secret_store",
    "telecom_subscriber_profile",
    "telecom_network_kpi_fact",
    "healthcare_patient_record",
    "education_student_record",
    "audit_finance_ledger",
    "insurance_policy_table",
    "product_reference",
    "support_ticket_table",
    "application_log",
    "unknown_mixed_table",
)
ALLOWED_TABLE_LLM_STATUSES: tuple[TableLLMReviewStatus, ...] = (
    "not_requested",
    "not_implemented",
    "success",
    "failed_fallback",
    "invalid_response_fallback",
    "downgrade_rejected",
)


def is_valid_table_classification(value: str) -> bool:
    return value in TABLE_RISK_ORDER


def is_valid_table_archetype(value: str) -> bool:
    return value in ALLOWED_TABLE_ARCHETYPES


def max_table_classification(*classifications: TableClassification) -> TableClassification:
    if not classifications:
        raise ValueError("at least one table classification is required")
    invalid = [classification for classification in classifications if not is_valid_table_classification(classification)]
    if invalid:
        raise ValueError(f"invalid table classification: {invalid[0]}")
    return max(classifications, key=lambda classification: TABLE_RISK_ORDER[classification])


def _validate_string_list(field_name: str, values: list[str]) -> list[str]:
    if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
        raise ValueError(f"{field_name} must be a list of strings")
    return list(values)


@dataclass(frozen=True)
class TableClassificationResult:
    table_name: str
    classification: TableClassification
    deterministic_min_classification: TableClassification
    confidence: TableConfidence
    risk_score: float
    archetype: TableArchetype = "unknown_mixed_table"
    review_required: bool = False
    classification_reasons: list[str] = field(default_factory=list)
    deterministic_min_reasons: list[str] = field(default_factory=list)
    combination_risks: list[str] = field(default_factory=list)
    required_controls: list[str] = field(default_factory=list)
    control_reasons: list[str] = field(default_factory=list)
    llm_review_status: TableLLMReviewStatus = "not_requested"
    policy_context_ids: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not isinstance(self.table_name, str) or not self.table_name:
            raise ValueError("table_name must be a non-empty string")
        if not is_valid_table_classification(self.classification):
            raise ValueError("invalid table classification")
        if not is_valid_table_classification(self.deterministic_min_classification):
            raise ValueError("invalid deterministic minimum table classification")
        if self.confidence not in ALLOWED_TABLE_CONFIDENCE:
            raise ValueError("invalid table confidence")
        if not isinstance(self.risk_score, (int, float)) or isinstance(self.risk_score, bool):
            raise ValueError("risk_score must be numeric")
        if self.risk_score < 0 or self.risk_score > 100:
            raise ValueError("risk_score must be between 0 and 100")
        if not is_valid_table_archetype(self.archetype):
            raise ValueError("invalid table archetype")
        if not isinstance(self.review_required, bool):
            raise ValueError("review_required must be boolean")
        if self.llm_review_status not in ALLOWED_TABLE_LLM_STATUSES:
            raise ValueError("invalid table LLM review status")

        for field_name in (
            "classification_reasons",
            "deterministic_min_reasons",
            "combination_risks",
            "required_controls",
            "control_reasons",
            "policy_context_ids",
        ):
            object.__setattr__(self, field_name, _validate_string_list(field_name, getattr(self, field_name)))
