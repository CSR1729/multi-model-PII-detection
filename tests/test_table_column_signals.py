from __future__ import annotations

from types import SimpleNamespace

from multi_model_pii_detection.models import ColumnPIIResult
from multi_model_pii_detection.table_column_signals import signals_from_column_results


def _column(
    name: str,
    *,
    data_classification: str = "non_sensitive",
    data_category: str = "non_sensitive",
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
        reason=f"{name} reason",
        data_classification=data_classification,
        data_category=data_category,
        sub_labels=sub_labels or [],
        llm_review_status="not_requested",
    )


def test_signals_extract_pii_sensitive_business_and_non_sensitive_columns() -> None:
    signals = signals_from_column_results(
        [
            _column(
                "email",
                data_classification="pii",
                data_category="contact_information",
                pii_category="contact_pii",
                pii_sub_labels=["email"],
                sub_labels=["email"],
                needs_human_review=True,
            ),
            _column(
                "api_secret",
                data_classification="sensitive_non_pii",
                data_category="sensitive_secret",
                sub_labels=["api_key", "secret"],
            ),
            _column("order_id", data_classification="business_identifier", data_category="business_identifier"),
            _column("order_total", data_classification="non_sensitive", data_category="metric_non_sensitive"),
        ]
    )

    assert signals[0].column_name == "email"
    assert signals[0].pii_sub_labels == ("email",)
    assert signals[0].needs_human_review is True
    assert signals[1].sensitive_sub_labels == ("api_key", "secret")
    assert signals[2].data_classification == "business_identifier"
    assert signals[3].data_category == "metric_non_sensitive"


def test_signals_do_not_mutate_or_share_input_lists() -> None:
    pii_labels = ["email"]
    sub_labels = ["email"]
    result = _column(
        "email",
        data_classification="pii",
        data_category="contact_information",
        pii_category="contact_pii",
        pii_sub_labels=pii_labels,
        sub_labels=sub_labels,
    )

    before_pii_labels = list(result.pii_sub_labels)
    before_sub_labels = list(result.sub_labels)
    signal = signals_from_column_results([result])[0]
    result.pii_sub_labels.append("phone")
    result.sub_labels.append("phone")

    assert before_pii_labels == ["email"]
    assert before_sub_labels == ["email"]
    assert signal.pii_sub_labels == ("email",)
    assert signal.sub_labels == ("email",)


def test_missing_optional_fields_are_handled_safely() -> None:
    signal = signals_from_column_results([SimpleNamespace(column_name="unknown")])[0]

    assert signal.column_name == "unknown"
    assert signal.data_classification == "non_sensitive"
    assert signal.data_category == "non_sensitive"
    assert signal.pii_category == "non_pii"
    assert signal.pii_sub_labels == ()
    assert signal.sub_labels == ()
    assert signal.sensitive_sub_labels == ()
    assert signal.needs_human_review is False
    assert signal.llm_review_status is None
