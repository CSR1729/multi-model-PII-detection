from __future__ import annotations

from copy import deepcopy

from multi_model_pii_detection import api
from multi_model_pii_detection.models import ColumnPIIResult
from multi_model_pii_detection.table_classification import classify_table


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
        reason=f"{name} deterministic reason",
        data_classification=data_classification,
        data_category=data_category,
        sub_labels=sub_labels or [],
    )


def test_metrics_table_classifies_as_internal() -> None:
    result = classify_table(
        [
            _column("order_total", "non_sensitive", "metric_non_sensitive", sub_labels=["amount"]),
            _column("event_count", "non_sensitive", "metric_non_sensitive", sub_labels=["count"]),
        ],
        table_name="sales_metrics",
    )

    assert result.classification == "internal_table"
    assert result.deterministic_min_classification == "internal_table"


def test_business_ids_only_classify_as_business_confidential() -> None:
    result = classify_table(
        [
            _column("order_id", "business_identifier", "business_identifier", sub_labels=["order_id"]),
            _column("product_id", "business_identifier", "business_identifier", sub_labels=["product_id"]),
            _column("invoice_id", "business_identifier", "business_identifier", sub_labels=["invoice_id"]),
        ],
        table_name="order_reference",
    )

    assert result.classification == "business_confidential_table"
    assert result.deterministic_min_classification == "business_confidential_table"


def test_direct_and_contact_pii_classifies_as_pii_restricted() -> None:
    result = classify_table(
        [
            _column("full_name", "pii", "direct_identifier", pii_category="identity_pii", pii_sub_labels=["person_name"]),
            _column("email", "pii", "contact_information", pii_category="contact_pii", pii_sub_labels=["email"]),
            _column("phone", "pii", "contact_information", pii_category="contact_pii", pii_sub_labels=["phone"]),
        ],
        table_name="customer_contacts",
    )

    assert result.classification == "pii_restricted_table"
    assert result.risk_score < 90


def test_secret_table_classifies_as_highly_restricted() -> None:
    result = classify_table(
        [
            _column(
                "api_secret",
                "sensitive_non_pii",
                "sensitive_secret",
                sub_labels=["api_key", "secret"],
            )
        ],
        table_name="service_secrets",
    )

    assert result.classification == "highly_restricted_table"
    assert "contains_sensitive_secrets" in result.combination_risks
    assert "secret_scanning" in result.required_controls


def test_financial_identifier_with_contact_pii_forces_highly_restricted() -> None:
    result = classify_table(
        [
            _column("bank_account", "pii", "financial_identifier", pii_category="financial_pii", pii_sub_labels=["bank_account_number"]),
            _column("email", "pii", "contact_information", pii_category="contact_pii", pii_sub_labels=["email"]),
        ],
        table_name="customer_bank_accounts",
    )

    assert result.classification == "highly_restricted_table"
    assert "financial_identifier_with_contact_or_direct_pii" in result.combination_risks


def test_government_identifier_with_direct_pii_forces_highly_restricted() -> None:
    result = classify_table(
        [
            _column("ssn", "pii", "government_identifier", pii_category="government_id_pii", pii_sub_labels=["social_security_number"]),
            _column("full_name", "pii", "direct_identifier", pii_category="identity_pii", pii_sub_labels=["person_name"]),
        ],
        table_name="tax_customers",
    )

    assert result.classification == "highly_restricted_table"
    assert "government_identifier_with_contact_or_direct_pii" in result.combination_risks


def test_health_record_rules() -> None:
    health_only = classify_table(
        [_column("diagnosis", "pii", "health_information", pii_category="health_pii", pii_sub_labels=["diagnosis"])],
        table_name="patient_diagnoses",
    )
    health_with_contact = classify_table(
        [
            _column("diagnosis", "pii", "health_information", pii_category="health_pii", pii_sub_labels=["diagnosis"]),
            _column("email", "pii", "contact_information", pii_category="contact_pii", pii_sub_labels=["email"]),
        ],
        table_name="patient_contacts",
    )

    assert health_only.classification == "pii_restricted_table"
    assert health_with_contact.classification == "highly_restricted_table"


def test_classify_table_does_not_call_dataframe_detector_or_mutate_columns(monkeypatch) -> None:
    column_results = [
        _column("email", "pii", "contact_information", pii_category="contact_pii", pii_sub_labels=["email"]),
    ]
    before = deepcopy(column_results)

    def fail_if_called(*args, **kwargs):
        raise AssertionError("detect_dataframe_pii should not be called")

    monkeypatch.setattr(api, "detect_dataframe_pii", fail_if_called)

    classify_table(column_results, table_name="customers")

    assert column_results == before


def test_use_llm_without_client_is_marked_not_implemented() -> None:
    result = classify_table(
        [_column("email", "pii", "contact_information", pii_category="contact_pii", pii_sub_labels=["email"])],
        table_name="customers",
        use_llm=True,
    )

    assert result.llm_review_status == "not_implemented"
