from __future__ import annotations

from multi_model_pii_detection.models import ColumnPIIResult
from multi_model_pii_detection.table_column_signals import signals_from_column_results
from multi_model_pii_detection.table_combinations import (
    COMBINATION_BUSINESS_SPARSE_PII_CONFLICT,
    COMBINATION_CONTAINS_SENSITIVE_SECRETS,
    COMBINATION_CUSTOMER_WITH_TRANSACTION,
    COMBINATION_FINANCIAL_WITH_DIRECT_OR_CONTACT,
    COMBINATION_FREE_TEXT_PII_REVIEW,
    COMBINATION_GOVERNMENT_WITH_DIRECT_OR_CONTACT,
    COMBINATION_MANY_REVIEW_COLUMNS,
    COMBINATION_TELECOM_WITH_CUSTOMER_PII,
    detect_combination_risks,
    minimum_classification_for_combination_risks,
)


def _column(
    name: str,
    data_classification: str,
    data_category: str,
    *,
    pii_category: str = "non_pii",
    pii_sub_labels: list[str] | None = None,
    sub_labels: list[str] | None = None,
    needs_human_review: bool = False,
) -> ColumnPIIResult:
    return ColumnPIIResult(
        column_name=name,
        pii_category=pii_category,
        pii_sub_labels=pii_sub_labels or [],
        needs_human_review=needs_human_review,
        reason="deterministic",
        data_classification=data_classification,
        data_category=data_category,
        sub_labels=sub_labels or [],
    )


def _risks(columns: list[ColumnPIIResult], table_name: str = "table", domain_hint: str | None = None) -> list[str]:
    return detect_combination_risks(
        signals_from_column_results(columns),
        table_name=table_name,
        domain_hint=domain_hint,
    )


def test_combination_risks_are_detected() -> None:
    assert COMBINATION_CONTAINS_SENSITIVE_SECRETS in _risks(
        [_column("token", "sensitive_non_pii", "sensitive_secret", sub_labels=["token"])]
    )
    assert COMBINATION_FINANCIAL_WITH_DIRECT_OR_CONTACT in _risks(
        [
            _column("bank_account", "pii", "financial_identifier", pii_category="financial_pii", pii_sub_labels=["bank_account_number"]),
            _column("email", "pii", "contact_information", pii_category="contact_pii", pii_sub_labels=["email"]),
        ]
    )
    assert COMBINATION_GOVERNMENT_WITH_DIRECT_OR_CONTACT in _risks(
        [
            _column("ssn", "pii", "government_identifier", pii_category="government_id_pii", pii_sub_labels=["social_security_number"]),
            _column("full_name", "pii", "direct_identifier", pii_category="identity_pii", pii_sub_labels=["person_name"]),
        ]
    )
    assert COMBINATION_CUSTOMER_WITH_TRANSACTION in _risks(
        [
            _column("customer_id", "pii", "quasi_identifier", pii_category="organization_linked_pii", pii_sub_labels=["customer_id"]),
            _column("transaction_id", "business_identifier", "business_identifier", sub_labels=["transaction_id"]),
        ],
        table_name="customer_transactions",
    )
    assert COMBINATION_TELECOM_WITH_CUSTOMER_PII in _risks(
        [
            _column("device_id", "pii", "digital_identifier", pii_category="digital_pii", pii_sub_labels=["device_id"]),
            _column("customer_id", "pii", "quasi_identifier", pii_category="organization_linked_pii", pii_sub_labels=["customer_id"]),
        ],
        table_name="subscriber_devices",
        domain_hint="telecom",
    )


def test_review_and_conflict_combination_risks_are_detected() -> None:
    risks = _risks(
        [
            _column("notes", "pii", "contact_information", pii_category="contact_pii", pii_sub_labels=["email"], needs_human_review=True),
            _column("comments", "pii", "contact_information", pii_category="contact_pii", pii_sub_labels=["phone"], needs_human_review=True),
            _column("message", "pii", "direct_identifier", pii_category="identity_pii", pii_sub_labels=["person_name"], needs_human_review=True),
            _column("order_id", "business_identifier", "business_identifier", sub_labels=["order_id"]),
        ]
    )

    assert COMBINATION_FREE_TEXT_PII_REVIEW in risks
    assert COMBINATION_MANY_REVIEW_COLUMNS in risks
    assert COMBINATION_BUSINESS_SPARSE_PII_CONFLICT in risks


def test_combination_risks_can_force_highly_restricted() -> None:
    classification, reasons = minimum_classification_for_combination_risks(
        [COMBINATION_FINANCIAL_WITH_DIRECT_OR_CONTACT]
    )

    assert classification == "highly_restricted_table"
    assert reasons
