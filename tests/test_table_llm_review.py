from __future__ import annotations

import json

from multi_model_pii_detection.models import ColumnPIIResult
from multi_model_pii_detection.table_classification import classify_table


class FakeTableLLM:
    def __init__(self, response: str | Exception):
        self.response = response
        self.calls = 0
        self.messages = []

    def complete(self, messages, *, timeout: float) -> str:
        self.calls += 1
        self.messages = messages
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def _column(
    name: str,
    data_classification: str,
    data_category: str,
    *,
    pii_category: str = "non_pii",
    pii_sub_labels: list[str] | None = None,
    sub_labels: list[str] | None = None,
    reason: str = "deterministic reason",
) -> ColumnPIIResult:
    return ColumnPIIResult(
        column_name=name,
        pii_category=pii_category,
        pii_sub_labels=pii_sub_labels or [],
        needs_human_review=False,
        reason=reason,
        data_classification=data_classification,
        data_category=data_category,
        sub_labels=sub_labels or [],
    )


def test_valid_slm_response_enriches_explanation() -> None:
    client = FakeTableLLM(
        json.dumps(
            {
                "classification": "pii_restricted_table",
                "archetype": "customer_master",
                "confidence": "high",
                "classification_reasons": ["SLM confirmed this is a customer table"],
                "additional_controls": ["manual_review"],
                "control_reasons": ["SLM suggested manual review for stewardship"],
                "review_required": True,
            }
        )
    )

    result = classify_table(
        [_column("email", "pii", "contact_information", pii_category="contact_pii", pii_sub_labels=["email"])],
        table_name="customers",
        use_llm=True,
        llm_client=client,
    )

    assert client.calls == 1
    assert result.llm_review_status == "success"
    assert result.archetype == "customer_master"
    assert "SLM confirmed this is a customer table" in result.classification_reasons
    assert "manual_review" in result.required_controls


def test_slm_downgrade_attempt_is_rejected() -> None:
    client = FakeTableLLM(
        json.dumps(
            {
                "classification": "pii_restricted_table",
                "archetype": "auth_secret_store",
                "confidence": "high",
            }
        )
    )

    result = classify_table(
        [_column("api_secret", "sensitive_non_pii", "sensitive_secret", sub_labels=["api_key"])],
        table_name="auth_secrets",
        use_llm=True,
        llm_client=client,
    )

    assert result.classification == "highly_restricted_table"
    assert result.llm_review_status == "downgrade_rejected"


def test_invalid_slm_values_fall_back() -> None:
    invalid_responses = [
        {"classification": "secret_table", "archetype": "customer_master", "confidence": "high"},
        {"classification": "pii_restricted_table", "archetype": "mystery", "confidence": "high"},
        {"classification": "pii_restricted_table", "archetype": "customer_master", "confidence": "certain"},
    ]

    for response in invalid_responses:
        result = classify_table(
            [_column("email", "pii", "contact_information", pii_category="contact_pii", pii_sub_labels=["email"])],
            table_name="customers",
            use_llm=True,
            llm_client=FakeTableLLM(json.dumps(response)),
        )

        assert result.classification == "pii_restricted_table"
        assert result.llm_review_status == "invalid_response_fallback"


def test_malformed_or_failed_slm_response_falls_back() -> None:
    malformed = classify_table(
        [_column("email", "pii", "contact_information", pii_category="contact_pii", pii_sub_labels=["email"])],
        table_name="customers",
        use_llm=True,
        llm_client=FakeTableLLM("not json"),
    )
    failed = classify_table(
        [_column("email", "pii", "contact_information", pii_category="contact_pii", pii_sub_labels=["email"])],
        table_name="customers",
        use_llm=True,
        llm_client=FakeTableLLM(RuntimeError("timeout")),
    )

    assert malformed.llm_review_status == "invalid_response_fallback"
    assert failed.llm_review_status == "failed_fallback"


def test_deterministic_controls_cannot_be_removed() -> None:
    client = FakeTableLLM(
        json.dumps(
            {
                "classification": "pii_restricted_table",
                "archetype": "customer_master",
                "confidence": "high",
                "required_controls": ["rbac"],
            }
        )
    )

    result = classify_table(
        [_column("email", "pii", "contact_information", pii_category="contact_pii", pii_sub_labels=["email"])],
        table_name="customers",
        use_llm=True,
        llm_client=client,
    )

    assert result.llm_review_status == "invalid_response_fallback"
    assert "encrypt_at_rest" in result.required_controls


def test_raw_values_and_column_reasons_are_not_sent_to_slm() -> None:
    client = FakeTableLLM(
        json.dumps(
            {
                "classification": "pii_restricted_table",
                "archetype": "customer_master",
                "confidence": "high",
            }
        )
    )

    classify_table(
        [
            _column(
                "email",
                "pii",
                "contact_information",
                pii_category="contact_pii",
                pii_sub_labels=["email"],
                reason="raw sample alice@example.com appeared in a note",
            )
        ],
        table_name="customers",
        use_llm=True,
        llm_client=client,
    )

    payload = json.dumps(client.messages)
    assert "alice@example.com" not in payload
    assert "raw sample" not in payload
    assert "deterministic reason" not in payload
