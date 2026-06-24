from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .models import ColumnPIIResult


@dataclass(frozen=True)
class TableColumnSignal:
    column_name: str
    data_classification: str
    data_category: str
    pii_category: str
    pii_sub_labels: tuple[str, ...]
    sub_labels: tuple[str, ...]
    sensitive_sub_labels: tuple[str, ...]
    needs_human_review: bool
    llm_review_status: str | None


def signals_from_column_results(column_results: Iterable[ColumnPIIResult]) -> list[TableColumnSignal]:
    signals: list[TableColumnSignal] = []
    for result in column_results:
        data_classification = str(getattr(result, "data_classification", "non_sensitive") or "non_sensitive")
        data_category = str(getattr(result, "data_category", "non_sensitive") or "non_sensitive")
        pii_sub_labels = _string_tuple(getattr(result, "pii_sub_labels", ()) or ())
        sub_labels = _string_tuple(getattr(result, "sub_labels", ()) or ())
        sensitive_sub_labels = sub_labels if data_classification == "sensitive_non_pii" or data_category == "sensitive_secret" else ()

        signals.append(
            TableColumnSignal(
                column_name=str(getattr(result, "column_name", "") or ""),
                data_classification=data_classification,
                data_category=data_category,
                pii_category=str(getattr(result, "pii_category", "non_pii") or "non_pii"),
                pii_sub_labels=pii_sub_labels,
                sub_labels=sub_labels,
                sensitive_sub_labels=sensitive_sub_labels,
                needs_human_review=bool(getattr(result, "needs_human_review", False)),
                llm_review_status=getattr(result, "llm_review_status", None),
            )
        )
    return signals


def _string_tuple(values: Iterable[object]) -> tuple[str, ...]:
    return tuple(str(value) for value in values if isinstance(value, str))
