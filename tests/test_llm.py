from __future__ import annotations

import json

import pytest

from multi_model_pii_detection.consolidation import consolidate_evidence, evidence_to_result
from multi_model_pii_detection.context import classify_column_context, compute_column_stats
from multi_model_pii_detection.llm import SYSTEM_PROMPT, default_llm_client, review_with_llm
from multi_model_pii_detection.masking import masked_samples
from multi_model_pii_detection.models import DetectionConfig, RuntimeDependencyError
from multi_model_pii_detection.validators import run_structured_validators


class FakeLLMClient:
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


def deterministic_email_inputs():
    values = ["alice@example.com", "bob@example.org"]
    stats = compute_column_stats(values)
    context = classify_column_context("email", values, stats)
    evidence = consolidate_evidence(
        "email",
        run_structured_validators("email", values),
        context,
        DetectionConfig(),
    )
    return context, evidence, evidence_to_result(evidence)


def test_deterministic_result_defaults_to_not_requested_llm_status() -> None:
    _, _, deterministic = deterministic_email_inputs()

    assert deterministic.llm_review_status == "not_requested"
    assert "not evaluated" in deterministic.llm_review_reason


def test_llm_valid_taxonomy_output_overrides_deterministic_result() -> None:
    context, evidence, deterministic = deterministic_email_inputs()
    client = FakeLLMClient(
        json.dumps(
            {
                "column_name": "email",
                "pii_category": "contact_pii",
                "pii_sub_labels": ["email"],
                "needs_human_review": False,
                "reason": "high match with strict email validator",
            }
        )
    )

    result = review_with_llm(
        llm_client=client,
        column_name="email",
        masked_samples=["<EMAIL>"],
        evidence=evidence,
        context=context,
        deterministic_result=deterministic,
        config=DetectionConfig(),
    )

    assert client.calls == 1
    assert result.reason == "high match with strict email validator"
    assert result.pii_sub_labels == ["email"]
    assert result.llm_review_status == "completed"
    assert "masked samples" in result.llm_review_reason


def test_llm_valid_canonical_sensitive_output_overrides_deterministic_result() -> None:
    context, evidence, deterministic = deterministic_email_inputs()
    client = FakeLLMClient(
        json.dumps(
            {
                "column_name": "api_secret",
                "data_classification": "sensitive_non_pii",
                "data_category": "sensitive_secret",
                "sub_labels": ["api_key", "secret"],
                "pii_category": "non_pii",
                "pii_sub_labels": [],
                "needs_human_review": False,
                "reason": "secret-like credential evidence",
            }
        )
    )

    result = review_with_llm(
        llm_client=client,
        column_name="api_secret",
        masked_samples=["api_key=abcdef"],
        evidence=evidence,
        context=context,
        deterministic_result=deterministic,
        config=DetectionConfig(),
    )

    assert client.calls == 1
    assert result.data_classification == "sensitive_non_pii"
    assert result.data_category == "sensitive_secret"
    assert result.sub_labels == ["api_key", "secret"]
    assert result.pii_category == "non_pii"
    assert result.pii_sub_labels == []
    assert result.llm_review_status == "completed"


def test_llm_valid_canonical_business_output_supports_prompt_labels() -> None:
    context, evidence, deterministic = deterministic_email_inputs()
    client = FakeLLMClient(
        json.dumps(
            {
                "pii_category": "non_pii",
                "pii_sub_labels": [],
                "data_classification": "business_identifier",
                "data_category": "business_identifier",
                "sub_labels": ["plan_name"],
                "needs_human_review": False,
                "reason": "Column contains plan names.",
            }
        )
    )

    result = review_with_llm(
        llm_client=client,
        column_name="plan_name",
        masked_samples=["Unlimited 5G Plan"],
        evidence=evidence,
        context=context,
        deterministic_result=deterministic,
        config=DetectionConfig(),
    )

    assert result.data_classification == "business_identifier"
    assert result.data_category == "business_identifier"
    assert result.sub_labels == ["plan_name"]
    assert result.pii_category == "non_pii"
    assert result.llm_review_status == "completed"


def test_slm_system_prompt_contains_strict_decision_rules() -> None:
    assert "You are a strict column-level data classification reviewer." in SYSTEM_PROMPT
    assert "Business identifiers are not automatically PII." in SYSTEM_PROMPT
    assert "Secrets override everything." in SYSTEM_PROMPT
    assert "tower_id and cell_id are business/network identifiers" in SYSTEM_PROMPT
    assert "Return JSON only. Do not use markdown." in SYSTEM_PROMPT


def test_invalid_llm_category_falls_back_to_deterministic_result() -> None:
    context, evidence, deterministic = deterministic_email_inputs()
    client = FakeLLMClient(
        json.dumps(
            {
                "column_name": "email",
                "pii_category": "secret_pii",
                "pii_sub_labels": ["email"],
                "needs_human_review": False,
                "reason": "invalid",
            }
        )
    )

    result = review_with_llm(
        llm_client=client,
        column_name="email",
        masked_samples=["<EMAIL>"],
        evidence=evidence,
        context=context,
        deterministic_result=deterministic,
        config=DetectionConfig(),
    )

    assert result.column_name == deterministic.column_name
    assert result.pii_category == deterministic.pii_category
    assert result.pii_sub_labels == deterministic.pii_sub_labels
    assert result.llm_review_status == "failed_fallback"


def test_malformed_or_failed_llm_response_falls_back() -> None:
    context, evidence, deterministic = deterministic_email_inputs()
    for response in ("not json", RuntimeError("timeout")):
        result = review_with_llm(
            llm_client=FakeLLMClient(response),
            column_name="email",
            masked_samples=["<EMAIL>"],
            evidence=evidence,
            context=context,
            deterministic_result=deterministic,
            config=DetectionConfig(),
        )
        assert result.column_name == deterministic.column_name
        assert result.pii_category == deterministic.pii_category
        assert result.pii_sub_labels == deterministic.pii_sub_labels
        assert result.llm_review_status == "failed_fallback"
        assert "deterministic result returned" in result.llm_review_reason


def test_default_llm_client_uses_config_and_env(monkeypatch) -> None:
    monkeypatch.setenv("TEST_PII_LLM_KEY", "env-secret")

    client = default_llm_client(
        DetectionConfig(
            llm_enabled=True,
            llm_base_url="https://llm.example/v1",
            llm_model="review-model",
            llm_api_key_env="TEST_PII_LLM_KEY",
        )
    )

    assert client.api_key == "env-secret"
    assert client.base_url == "https://llm.example/v1"
    assert client.model == "review-model"


def test_default_llm_client_requires_config_when_enabled() -> None:
    with pytest.raises(RuntimeDependencyError, match="llm_base_url"):
        default_llm_client(DetectionConfig(llm_enabled=True, llm_model="review-model", llm_api_key="key"))


def test_llm_payload_uses_strictly_masked_samples() -> None:
    context, evidence, deterministic = deterministic_email_inputs()
    client = FakeLLMClient(
        json.dumps(
            {
                "column_name": "notes",
                "pii_category": "contact_pii",
                "pii_sub_labels": ["email"],
                "needs_human_review": True,
                "reason": "masked evidence contains contact information",
            }
        )
    )
    raw_values = [
        "password=supersecret123",
        "Alice Johnson lives at 123 Main St and emailed alice@example.com on 1990-01-02",
        "phone +91-8722989659 Aadhaar 1234 5678 9012",
        "PAN ABCDE1234F GSTIN 27ABCDE1234F1Z5 IFSC HDFC0001234 UPI alice@upi",
        "Authorization: Bearer abcdef1234567890abcdef1234567890",
    ]

    review_with_llm(
        llm_client=client,
        column_name="notes",
        masked_samples=masked_samples(raw_values, 8),
        evidence=evidence,
        context=context,
        deterministic_result=deterministic,
        config=DetectionConfig(llm_enabled=True),
    )

    payload = client.messages[-1]["content"]
    for raw_fragment in (
        "Alice Johnson",
        "123 Main St",
        "1990-01-02",
        "alice@example.com",
        "+91-8722989659",
        "supersecret123",
        "1234 5678 9012",
        "ABCDE1234F",
        "27ABCDE1234F1Z5",
        "HDFC0001234",
        "alice@upi",
        "abcdef1234567890abcdef1234567890",
    ):
        assert raw_fragment not in payload
    assert "<EMAIL>" in payload
    assert "<SECRET>" in payload
