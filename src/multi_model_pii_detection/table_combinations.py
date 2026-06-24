from __future__ import annotations

import re

from .table_column_signals import TableColumnSignal
from .table_models import TableClassification, max_table_classification


COMBINATION_CONTAINS_SENSITIVE_SECRETS = "contains_sensitive_secrets"
COMBINATION_FINANCIAL_WITH_DIRECT_OR_CONTACT = "financial_identifier_with_contact_or_direct_pii"
COMBINATION_GOVERNMENT_WITH_DIRECT_OR_CONTACT = "government_identifier_with_contact_or_direct_pii"
COMBINATION_CUSTOMER_WITH_TRANSACTION = "customer_identifier_with_transaction_history"
COMBINATION_TELECOM_WITH_CUSTOMER_PII = "telecom_device_or_subscriber_with_customer_pii"
COMBINATION_FREE_TEXT_PII_REVIEW = "free_text_pii_review_required"
COMBINATION_MANY_REVIEW_COLUMNS = "many_review_required_columns"
COMBINATION_BUSINESS_SPARSE_PII_CONFLICT = "business_identifier_sparse_pii_conflict"

HIGH_RESTRICTION_COMBINATION_RISKS = {
    COMBINATION_CONTAINS_SENSITIVE_SECRETS,
    COMBINATION_FINANCIAL_WITH_DIRECT_OR_CONTACT,
    COMBINATION_GOVERNMENT_WITH_DIRECT_OR_CONTACT,
    COMBINATION_CUSTOMER_WITH_TRANSACTION,
    COMBINATION_TELECOM_WITH_CUSTOMER_PII,
}

TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
FREE_TEXT_TOKENS = {"comment", "comments", "description", "feedback", "freetext", "message", "messages", "notes"}
CUSTOMER_LABELS = {"customer_id", "person_name", "email", "phone"}
TRANSACTION_LABELS = {"transaction_id", "transaction_reference", "order_id", "amount", "balance"}
TRANSACTION_TOKENS = {"transaction", "transactions", "txn", "order", "orders", "amount", "balance", "history"}
TELECOM_TOKENS = {"telecom", "subscriber", "msisdn", "imsi", "imei", "sim", "device"}


def detect_combination_risks(
    signals: list[TableColumnSignal],
    *,
    table_name: str = "",
    domain_hint: str | None = None,
    archetype: str | None = None,
) -> list[str]:
    categories = {signal.data_category for signal in signals}
    data_classes = {signal.data_classification for signal in signals}
    labels = {label for signal in signals for label in (*signal.pii_sub_labels, *signal.sub_labels)}
    column_tokens = {token for signal in signals for token in _tokens(signal.column_name)}
    context_tokens = _tokens(table_name) | _tokens(domain_hint or "") | column_tokens

    risks: list[str] = []
    if "sensitive_secret" in categories or "sensitive_non_pii" in data_classes:
        risks.append(COMBINATION_CONTAINS_SENSITIVE_SECRETS)
    if "financial_identifier" in categories and categories & {"direct_identifier", "contact_information"}:
        risks.append(COMBINATION_FINANCIAL_WITH_DIRECT_OR_CONTACT)
    if "government_identifier" in categories and categories & {"direct_identifier", "contact_information"}:
        risks.append(COMBINATION_GOVERNMENT_WITH_DIRECT_OR_CONTACT)
    if labels & CUSTOMER_LABELS and (labels & TRANSACTION_LABELS or context_tokens & TRANSACTION_TOKENS):
        risks.append(COMBINATION_CUSTOMER_WITH_TRANSACTION)
    if _has_telecom_customer_device_risk(labels, context_tokens, archetype):
        risks.append(COMBINATION_TELECOM_WITH_CUSTOMER_PII)
    if any(
        signal.needs_human_review
        and signal.data_classification == "pii"
        and _tokens(signal.column_name) & FREE_TEXT_TOKENS
        for signal in signals
    ):
        risks.append(COMBINATION_FREE_TEXT_PII_REVIEW)
    if sum(1 for signal in signals if signal.needs_human_review) >= 3:
        risks.append(COMBINATION_MANY_REVIEW_COLUMNS)
    if "business_identifier" in categories and any(
        signal.needs_human_review and signal.data_classification == "pii" for signal in signals
    ):
        risks.append(COMBINATION_BUSINESS_SPARSE_PII_CONFLICT)

    return risks


def minimum_classification_for_combination_risks(risks: list[str]) -> tuple[TableClassification, list[str]]:
    minimum: TableClassification = "internal_table"
    reasons: list[str] = []
    for risk in risks:
        if risk in HIGH_RESTRICTION_COMBINATION_RISKS:
            minimum = max_table_classification(minimum, "highly_restricted_table")
            reasons.append(f"{risk} forces highly_restricted_table")
        elif risk in {
            COMBINATION_FREE_TEXT_PII_REVIEW,
            COMBINATION_MANY_REVIEW_COLUMNS,
            COMBINATION_BUSINESS_SPARSE_PII_CONFLICT,
        }:
            minimum = max_table_classification(minimum, "pii_restricted_table")
            reasons.append(f"{risk} requires at least pii_restricted_table")
    return minimum, reasons


def _has_telecom_customer_device_risk(labels: set[str], context_tokens: set[str], archetype: str | None) -> bool:
    telecom_context = bool(context_tokens & TELECOM_TOKENS) or archetype == "telecom_subscriber_profile"
    has_device_or_subscriber = bool(labels & {"device_id", "phone", "customer_id"} or context_tokens & {"msisdn", "imsi", "imei", "sim"})
    has_customer_pii = bool(labels & {"customer_id", "person_name", "email", "phone"})
    return telecom_context and has_device_or_subscriber and has_customer_pii


def _tokens(value: str) -> set[str]:
    tokens = {token.lower() for token in TOKEN_RE.findall(value)}
    compact = re.sub(r"[^A-Za-z0-9]", "", value).lower()
    if compact:
        tokens.add(compact)
    return tokens
