from __future__ import annotations

from multi_model_pii_detection.models import ColumnPIIResult
from multi_model_pii_detection.table_classification import classify_table
from multi_model_pii_detection.table_column_signals import signals_from_column_results
from multi_model_pii_detection.table_controls import required_controls_for_table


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


def test_controls_match_classification() -> None:
    controls, reasons = required_controls_for_table("pii_restricted_table", [], [], "unknown_mixed_table")

    assert "rbac" in controls
    assert "mask_direct_identifiers" in controls
    assert "encrypt_at_rest" in controls
    assert "encrypt_in_transit" in controls
    assert "audit_access" in controls
    assert "retention_policy" in controls
    assert reasons


def test_secrets_add_secret_specific_controls() -> None:
    result = classify_table(
        [_column("api_secret", "sensitive_non_pii", "sensitive_secret", sub_labels=["api_key"])],
        table_name="auth_secrets",
    )

    assert result.classification == "highly_restricted_table"
    assert "strict_rbac" in result.required_controls
    assert "secret_scanning" in result.required_controls
    assert "credential_rotation_review" in result.required_controls
    assert "block_raw_export_to_external_llms" in result.required_controls


def test_free_text_pii_adds_dlp_and_manual_review_controls() -> None:
    signals = signals_from_column_results(
        [
            _column(
                "notes",
                "pii",
                "contact_information",
                pii_category="contact_pii",
                pii_sub_labels=["email"],
                needs_human_review=True,
            )
        ]
    )

    controls, _ = required_controls_for_table(
        "pii_restricted_table",
        signals,
        ["free_text_pii_review_required"],
        "support_ticket_table",
    )

    assert "dlp_alerts" in controls
    assert "manual_review" in controls
