from __future__ import annotations

import json

from multi_model_pii_detection.models import ColumnPIIResult
from multi_model_pii_detection.table_classification import classify_table
from multi_model_pii_detection.table_policy_rag import PolicyContext


class FakePolicyRetriever:
    def __init__(self, contexts=None, error: Exception | None = None):
        self.contexts = contexts or []
        self.error = error
        self.calls = 0
        self.queries = []

    def retrieve(self, query):
        self.calls += 1
        self.queries.append(query)
        if self.error is not None:
            raise self.error
        return self.contexts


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


def test_policy_context_model_returns_relevant_snippet_fields() -> None:
    context = PolicyContext(
        policy_id="privacy-1",
        title="PII Handling",
        source="internal-policy",
        snippet="Mask direct identifiers in restricted datasets.",
        applicable_controls=["mask_direct_identifiers"],
        classification_guidance="Customer contact data is restricted.",
    )

    assert context.policy_id == "privacy-1"
    assert "restricted" in context.snippet
    assert context.applicable_controls == ["mask_direct_identifiers"]


def test_policy_context_is_added_without_changing_classification() -> None:
    retriever = FakePolicyRetriever(
        [
            PolicyContext(
                policy_id="privacy-1",
                title="PII Handling",
                source="internal-policy",
                snippet="Mask direct identifiers in restricted datasets.",
                applicable_controls=["manual_review"],
                classification_guidance="Customer contact data requires restricted handling.",
            )
        ]
    )

    result = classify_table(
        [_column("email", "pii", "contact_information", pii_category="contact_pii", pii_sub_labels=["email"])],
        table_name="customers",
        use_policy_rag=True,
        policy_retriever=retriever,
    )

    assert retriever.calls == 1
    assert result.classification == "pii_restricted_table"
    assert result.policy_context_ids == ["privacy-1"]
    assert "manual_review" in result.required_controls
    assert any("privacy-1" in reason for reason in result.classification_reasons)


def test_no_raw_values_are_sent_to_policy_retriever() -> None:
    retriever = FakePolicyRetriever([])

    classify_table(
        [
            _column(
                "email",
                "pii",
                "contact_information",
                pii_category="contact_pii",
                pii_sub_labels=["email"],
                reason="raw value alice@example.com appeared in input",
            )
        ],
        table_name="customers",
        use_policy_rag=True,
        policy_retriever=retriever,
    )

    payload = json.dumps(retriever.queries)
    assert "alice@example.com" not in payload
    assert "raw value" not in payload


def test_missing_or_failed_policy_retriever_does_not_break_classification() -> None:
    missing = classify_table(
        [_column("email", "pii", "contact_information", pii_category="contact_pii", pii_sub_labels=["email"])],
        table_name="customers",
        use_policy_rag=True,
        policy_retriever=None,
    )
    failed = classify_table(
        [_column("email", "pii", "contact_information", pii_category="contact_pii", pii_sub_labels=["email"])],
        table_name="customers",
        use_policy_rag=True,
        policy_retriever=FakePolicyRetriever(error=RuntimeError("store unavailable")),
    )

    assert missing.classification == "pii_restricted_table"
    assert failed.classification == "pii_restricted_table"
    assert missing.policy_context_ids == []
    assert failed.policy_context_ids == []


def test_rag_controls_are_additive_only() -> None:
    retriever = FakePolicyRetriever(
        [
            {
                "policy_id": "dlp-1",
                "title": "DLP",
                "source": "internal-policy",
                "snippet": "Restricted data requires DLP.",
                "applicable_controls": ["dlp_alerts"],
                "classification_guidance": "Do not lower deterministic classification.",
            }
        ]
    )

    result = classify_table(
        [_column("email", "pii", "contact_information", pii_category="contact_pii", pii_sub_labels=["email"])],
        table_name="customers",
        use_policy_rag=True,
        policy_retriever=retriever,
    )

    assert result.classification == "pii_restricted_table"
    assert "encrypt_at_rest" in result.required_controls
    assert "dlp_alerts" in result.required_controls
