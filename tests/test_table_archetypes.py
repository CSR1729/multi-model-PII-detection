from __future__ import annotations

from multi_model_pii_detection.models import ColumnPIIResult
from multi_model_pii_detection.table_archetypes import detect_table_archetype
from multi_model_pii_detection.table_column_signals import signals_from_column_results


def _column(
    name: str,
    data_classification: str,
    data_category: str,
    *,
    pii_category: str = "non_pii",
    pii_sub_labels: list[str] | None = None,
    sub_labels: list[str] | None = None,
) -> ColumnPIIResult:
    return ColumnPIIResult(
        column_name=name,
        pii_category=pii_category,
        pii_sub_labels=pii_sub_labels or [],
        needs_human_review=False,
        reason="deterministic",
        data_classification=data_classification,
        data_category=data_category,
        sub_labels=sub_labels or [],
    )


def _signals(columns: list[ColumnPIIResult]):
    return signals_from_column_results(columns)


def test_telecom_subscriber_table_archetype() -> None:
    detection = detect_table_archetype(
        "telecom_subscriber",
        _signals(
            [
                _column("msisdn_phone", "pii", "contact_information", pii_category="contact_pii", pii_sub_labels=["phone"]),
                _column("device_id", "pii", "digital_identifier", pii_category="digital_pii", pii_sub_labels=["device_id"]),
                _column("customer_id", "pii", "quasi_identifier", pii_category="organization_linked_pii", pii_sub_labels=["customer_id"]),
            ]
        ),
        domain_hint="telecom",
    )

    assert detection.archetype == "telecom_subscriber_profile"
    assert detection.review_required is False


def test_telecom_kpi_table_archetype() -> None:
    detection = detect_table_archetype(
        "telecom_network_kpis",
        _signals(
            [
                _column("cell_id", "business_identifier", "business_identifier", sub_labels=["cell_id"]),
                _column("tower_id", "business_identifier", "business_identifier", sub_labels=["tower_id"]),
                _column("drop_rate", "non_sensitive", "metric_non_sensitive", sub_labels=["rate"]),
            ]
        ),
        domain_hint="telecom",
    )

    assert detection.archetype == "telecom_network_kpi_fact"


def test_banking_transaction_table_archetype() -> None:
    detection = detect_table_archetype(
        "banking_transactions",
        _signals(
            [
                _column("transaction_id", "business_identifier", "business_identifier", sub_labels=["transaction_id"]),
                _column("account_id", "business_identifier", "business_identifier", sub_labels=["account_id"]),
                _column("transaction_amount", "non_sensitive", "metric_non_sensitive", sub_labels=["amount"]),
            ]
        ),
        domain_hint="banking",
    )

    assert detection.archetype == "transaction_fact"


def test_secret_heavy_table_archetype() -> None:
    detection = detect_table_archetype(
        "service_secrets",
        _signals(
            [
                _column("api_key", "sensitive_non_pii", "sensitive_secret", sub_labels=["api_key"]),
                _column("private_key", "sensitive_non_pii", "sensitive_secret", sub_labels=["private_key"]),
            ]
        ),
    )

    assert detection.archetype == "auth_secret_store"


def test_product_reference_table_archetype() -> None:
    detection = detect_table_archetype(
        "product_catalog",
        _signals(
            [
                _column("product_id", "business_identifier", "business_identifier", sub_labels=["product_id"]),
                _column("sku", "business_identifier", "business_identifier", sub_labels=["sku"]),
                _column("product_name", "business_identifier", "business_identifier", sub_labels=["product_name"]),
            ]
        ),
    )

    assert detection.archetype == "product_reference"


def test_weak_mixed_table_returns_unknown() -> None:
    detection = detect_table_archetype(
        "misc",
        _signals([_column("status", "non_sensitive", "non_sensitive")]),
    )

    assert detection.archetype == "unknown_mixed_table"
    assert detection.review_required is True
