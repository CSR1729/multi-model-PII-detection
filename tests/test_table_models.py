from __future__ import annotations

import pytest

from multi_model_pii_detection.table_models import (
    TableClassificationResult,
    is_valid_table_archetype,
    is_valid_table_classification,
    max_table_classification,
)


def test_table_classification_result_validates_and_copies_lists() -> None:
    reasons = ["ordinary PII present"]
    result = TableClassificationResult(
        table_name="customers",
        classification="pii_restricted_table",
        deterministic_min_classification="pii_restricted_table",
        confidence="high",
        risk_score=72,
        archetype="customer_master",
        review_required=True,
        classification_reasons=reasons,
        deterministic_min_reasons=["PII columns require restriction"],
        combination_risks=["free_text_pii_review_required"],
        required_controls=["rbac"],
        control_reasons=["pii_restricted_table requires rbac"],
        llm_review_status="not_requested",
        policy_context_ids=["policy-1"],
    )

    reasons.append("mutated outside")

    assert result.classification == "pii_restricted_table"
    assert result.classification_reasons == ["ordinary PII present"]
    assert result.review_required is True


@pytest.mark.parametrize(
    ("field_name", "field_value", "match"),
    [
        ("classification", "secret_table", "invalid table classification"),
        ("deterministic_min_classification", "secret_table", "invalid deterministic minimum"),
        ("confidence", "certain", "invalid table confidence"),
        ("archetype", "mystery_table", "invalid table archetype"),
        ("llm_review_status", "completed", "invalid table LLM review status"),
        ("risk_score", 101, "risk_score must be between"),
    ],
)
def test_table_classification_result_rejects_invalid_values(field_name: str, field_value: object, match: str) -> None:
    kwargs = {
        "table_name": "customers",
        "classification": "internal_table",
        "deterministic_min_classification": "internal_table",
        "confidence": "medium",
        "risk_score": 10,
        "archetype": "unknown_mixed_table",
        "llm_review_status": "not_requested",
    }
    kwargs[field_name] = field_value

    with pytest.raises(ValueError, match=match):
        TableClassificationResult(**kwargs)


def test_table_classification_helpers() -> None:
    assert is_valid_table_classification("pii_restricted_table") is True
    assert is_valid_table_classification("secret_table") is False
    assert is_valid_table_archetype("telecom_network_kpi_fact") is True
    assert is_valid_table_archetype("network_table") is False
    assert (
        max_table_classification(
            "internal_table",
            "business_confidential_table",
            "highly_restricted_table",
            "pii_restricted_table",
        )
        == "highly_restricted_table"
    )


def test_max_table_classification_requires_valid_values() -> None:
    with pytest.raises(ValueError, match="at least one"):
        max_table_classification()
    with pytest.raises(ValueError, match="invalid table classification"):
        max_table_classification("internal_table", "secret_table")
