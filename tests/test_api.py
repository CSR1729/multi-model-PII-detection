from __future__ import annotations

import json

import pandas as pd

from multi_model_pii_detection import DetectionConfig, DetectorSignal, detect_dataframe_pii


class FakeMLDetector:
    def detect_column(self, column_name: str, values: list[str], config: DetectionConfig):
        if column_name == "full_name":
            return [
                DetectorSignal("hikmaai-distilbert-pii", "person_name", "weak", 1.0, len(values), "model name match"),
                DetectorSignal("gliner_medium-v2.1", "person_name", "weak", 1.0, len(values), "model name match"),
            ]
        return []


class EchoDeterministicLLM:
    def __init__(self):
        self.calls = 0
        self.messages = []

    def complete(self, messages, *, timeout: float) -> str:
        self.calls += 1
        self.messages = messages
        payload = json.loads(messages[-1]["content"])
        return json.dumps(payload["deterministic_result"])


class FailingLLM:
    def __init__(self):
        self.calls = 0

    def complete(self, messages, *, timeout: float) -> str:
        self.calls += 1
        raise RuntimeError("timeout")


def test_detect_dataframe_pii_smoke_without_llm_or_external_services() -> None:
    df = pd.DataFrame(
        {
            "email": ["alice@example.com"],
            "api_secret": ["password=supersecret123"],
            "product_name": ["Blue Mug"],
        }
    )

    results = detect_dataframe_pii(
        df,
        config=DetectionConfig(ml_detector=FakeMLDetector()),
    )
    by_column = {result.column_name: result for result in results}

    assert by_column["email"].pii_category == "contact_pii"
    assert by_column["email"].data_classification == "pii"
    assert by_column["api_secret"].pii_category == "non_pii"
    assert by_column["api_secret"].data_classification == "sensitive_non_pii"
    assert by_column["product_name"].data_classification == "business_identifier"


def test_detect_dataframe_pii_returns_column_level_results_without_default_llm_review() -> None:
    df = pd.DataFrame(
        {
            "email": ["alice@example.com", "bob@example.org"],
            "iban": ["GB82 WEST 1234 5698 7654 32", "GB82 WEST 1234 5698 7654 32"],
            "order_id": ["ORD-1001", "ORD-1002"],
            "full_name": ["Alice Johnson", "Bob Smith"],
            "notes": [
                "Customer mentioned carol@example.com during onboarding and asked for follow up.",
                "Long operational note without a direct identifier but enough text for review.",
            ],
        }
    )
    llm = EchoDeterministicLLM()

    results = detect_dataframe_pii(
        df,
        llm_client=llm,
        config=DetectionConfig(ml_detector=FakeMLDetector()),
    )
    by_column = {result.column_name: result for result in results}

    assert llm.calls == 0
    assert by_column["email"].pii_category == "contact_pii"
    assert by_column["email"].data_classification == "pii"
    assert by_column["email"].pii_sub_labels == ["email"]
    assert by_column["email"].needs_human_review is False
    assert by_column["email"].llm_review_status == "skipped_disabled"
    assert by_column["iban"].pii_category == "financial_pii"
    assert by_column["iban"].pii_sub_labels == ["iban"]
    assert by_column["order_id"].pii_category == "non_pii"
    assert by_column["order_id"].data_classification == "business_identifier"
    assert by_column["full_name"].pii_category == "identity_pii"
    assert by_column["full_name"].pii_sub_labels == ["person_name"]
    assert by_column["notes"].pii_category == "contact_pii"
    assert by_column["notes"].needs_human_review is True


def test_enabled_llm_runs_only_for_ambiguous_pii_columns() -> None:
    df = pd.DataFrame(
        {
            "email": ["alice@example.com", "bob@example.org"],
            "order_id": ["ORD-1001", "ORD-1002"],
            "notes": [
                "Customer mentioned carol@example.com during onboarding and asked for follow up.",
                "Long operational note without a direct identifier but enough text for review.",
            ],
        }
    )
    llm = EchoDeterministicLLM()

    results = detect_dataframe_pii(
        df,
        llm_client=llm,
        config=DetectionConfig(ml_detector=FakeMLDetector(), llm_enabled=True),
    )
    by_column = {result.column_name: result for result in results}

    assert llm.calls == 1
    assert by_column["notes"].needs_human_review is True
    assert by_column["notes"].llm_review_status == "completed"
    assert by_column["email"].needs_human_review is False
    assert by_column["email"].llm_review_status == "skipped_not_ambiguous"
    assert by_column["order_id"].data_classification == "business_identifier"


def test_enabled_llm_can_send_unmasked_samples_when_configured() -> None:
    df = pd.DataFrame(
        {
            "notes": [
                "Customer mentioned carol@example.com during onboarding and asked for follow up.",
                "Long operational note without a direct identifier but enough text for review.",
            ],
        }
    )
    llm = EchoDeterministicLLM()

    result = detect_dataframe_pii(
        df,
        llm_client=llm,
        config=DetectionConfig(
            ml_detector=FakeMLDetector(),
            llm_enabled=True,
            mask_llm_samples=False,
        ),
    )[0]

    payload = json.loads(llm.messages[-1]["content"])
    assert llm.calls == 1
    assert result.llm_review_status == "completed"
    assert result.llm_review_reason == "LLM review completed using unmasked samples"
    assert payload["samples_masked"] is False
    assert "carol@example.com" in json.dumps(payload["sample_values"])
    assert "<EMAIL>" not in json.dumps(payload["sample_values"])


def test_enabled_llm_skips_columns_with_sensitive_secret_signals() -> None:
    df = pd.DataFrame(
        {
            "notes": [
                "Alice emailed alice@example.com and shared password=supersecret123 in the note.",
                "Long operational note without a direct identifier but enough text for review.",
            ],
        }
    )
    llm = EchoDeterministicLLM()

    detect_dataframe_pii(
        df,
        llm_client=llm,
        config=DetectionConfig(ml_detector=FakeMLDetector(), llm_enabled=True),
    )

    assert llm.calls == 0
    result = detect_dataframe_pii(
        df,
        llm_client=llm,
        config=DetectionConfig(ml_detector=FakeMLDetector(), llm_enabled=True),
    )[0]
    assert result.llm_review_status == "skipped_sensitive_secret"
    assert "sensitive secret" in result.llm_review_reason


def test_enabled_llm_skips_all_sensitive_secret_columns() -> None:
    df = pd.DataFrame(
        {
            "api_secret": ["api_key=abcdef1234567890abcdef1234567890"],
            "token": ["token=abcdef1234567890abcdef1234567890"],
            "password": ["password=supersecret123"],
            "private_key": ["-----BEGIN PRIVATE KEY-----\nabcdef\n-----END PRIVATE KEY-----"],
        }
    )
    llm = EchoDeterministicLLM()

    results = detect_dataframe_pii(
        df,
        llm_client=llm,
        config=DetectionConfig(ml_detector=FakeMLDetector(), llm_enabled=True),
    )

    assert llm.calls == 0
    assert {result.data_classification for result in results} == {"sensitive_non_pii"}
    assert {result.data_category for result in results} == {"sensitive_secret"}
    assert {result.llm_review_status for result in results} == {"skipped_sensitive_secret"}


def test_enabled_llm_can_review_sensitive_secret_columns_when_configured() -> None:
    df = pd.DataFrame(
        {
            "api_secret": ["api_key=abcdef1234567890abcdef1234567890"],
        }
    )
    llm = EchoDeterministicLLM()

    result = detect_dataframe_pii(
        df,
        llm_client=llm,
        config=DetectionConfig(
            ml_detector=FakeMLDetector(),
            llm_enabled=True,
            allow_sensitive_secret_llm_review=True,
        ),
    )[0]

    assert llm.calls == 1
    assert result.data_classification == "sensitive_non_pii"
    assert result.data_category == "sensitive_secret"
    assert result.sub_labels == ["api_key", "secret"]
    assert result.llm_review_status == "completed"


def test_enabled_llm_failure_falls_back_with_audit_status() -> None:
    df = pd.DataFrame(
        {
            "notes": [
                "Customer mentioned carol@example.com during onboarding and asked for follow up.",
                "Long operational note without a direct identifier but enough text for review.",
            ],
        }
    )
    llm = FailingLLM()

    result = detect_dataframe_pii(
        df,
        llm_client=llm,
        config=DetectionConfig(ml_detector=FakeMLDetector(), llm_enabled=True),
    )[0]

    assert llm.calls == 1
    assert result.pii_category == "contact_pii"
    assert result.llm_review_status == "failed_fallback"
    assert "deterministic result returned" in result.llm_review_reason


def test_llm_audit_fields_do_not_include_raw_sensitive_values() -> None:
    df = pd.DataFrame(
        {
            "api_secret": [
                "password=supersecret123",
                "Authorization: Bearer abcdef1234567890abcdef1234567890",
            ],
        }
    )

    result = detect_dataframe_pii(
        df,
        llm_client=EchoDeterministicLLM(),
        config=DetectionConfig(ml_detector=FakeMLDetector(), llm_enabled=True),
    )[0]
    audit_text = f"{result.llm_review_status} {result.llm_review_reason}"

    assert result.llm_review_status == "skipped_sensitive_secret"
    assert "supersecret123" not in audit_text
    assert "abcdef1234567890abcdef1234567890" not in audit_text


def test_systematic_sampling_detects_tail_pii_but_first_sampling_preserves_old_behavior() -> None:
    values = [f"item-{index:03d}" for index in range(120)]
    values[-1] = "tail@example.com"
    df = pd.DataFrame({"mixed": values})

    systematic = detect_dataframe_pii(
        df,
        config=DetectionConfig(ml_detector=FakeMLDetector(), max_sample_values=10),
    )[0]
    first = detect_dataframe_pii(
        df,
        config=DetectionConfig(
            ml_detector=FakeMLDetector(),
            max_sample_values=10,
            sampling_strategy="first",
        ),
    )[0]

    assert systematic.pii_category == "contact_pii"
    assert systematic.pii_sub_labels == ["email"]
    assert systematic.needs_human_review is True
    assert first.pii_category == "non_pii"
    assert first.pii_sub_labels == []
