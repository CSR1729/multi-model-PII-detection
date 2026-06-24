from __future__ import annotations

import re
from collections import Counter, defaultdict
from statistics import mean
from typing import Iterable

from .masking import normalize_values
from .models import ColumnContext, ColumnStats, ContextClass


TOKEN_RE = re.compile(r"[A-Za-z0-9]+")

PII_TOKENS = {
    "address",
    "aadhaar",
    "aadhar",
    "age",
    "bank",
    "bic",
    "birth",
    "card",
    "citizenship",
    "cookie",
    "credit",
    "customer",
    "device",
    "diagnosis",
    "dob",
    "driver",
    "email",
    "employee",
    "gender",
    "health",
    "iban",
    "ifsc",
    "insurance",
    "ip",
    "license",
    "medical",
    "mrn",
    "name",
    "national",
    "nationality",
    "pan",
    "passport",
    "patient",
    "phone",
    "postal",
    "prescription",
    "salary",
    "ssn",
    "student",
    "swift",
    "tax",
    "username",
    "upi",
    "voter",
    "zip",
}

BUSINESS_ID_TOKENS = {
    "account",
    "accountid",
    "asset",
    "batch",
    "case",
    "invoice",
    "item",
    "order",
    "po",
    "product",
    "purchase",
    "quote",
    "serial",
    "shipment",
    "sku",
    "supplier",
    "ticket",
    "tracking",
    "transaction",
    "transactionid",
    "vendor",
}

METRIC_TOKENS = {"count", "duration", "metric", "num", "number", "pct", "percent", "qty", "quantity", "rate", "score", "total"}
DATE_TOKENS = {"created", "date", "day", "month", "timestamp", "updated", "year"}
STATUS_TOKENS = {"category", "flag", "stage", "state", "status", "type"}
AMOUNT_TOKENS = {"amount", "balance", "cost", "fee", "price", "revenue", "spend", "total", "value"}
CODE_TOKENS = {"code", "key", "ref", "reference"}
PERSON_NAME_TOKENS = {"full", "fullname", "name", "person"}
PERSON_RELATED_TOKENS = {"customer", "employee", "member", "patient", "person", "student", "user"}
PRODUCT_NAME_TOKENS = {"itemname", "planname", "productname", "skuname"}
PRODUCT_MODIFIER_TOKENS = {"item", "plan", "product", "sku"}
QUASI_ID_COMPACT_TOKENS = {"customerid", "employeeid", "memberid", "patientid", "studentid", "userid"}
QUASI_ID_PREFIX_TOKENS = {"customer", "employee", "member", "patient", "student", "user"}
BUSINESS_ID_COMPACT_TOKENS = {
    "accountid",
    "caseid",
    "invoiceid",
    "itemid",
    "orderid",
    "planid",
    "productid",
    "shipmentid",
    "skuid",
    "ticketid",
    "transactionid",
}
BUSINESS_ID_PREFIX_TOKENS = {
    "account",
    "case",
    "invoice",
    "item",
    "order",
    "plan",
    "product",
    "shipment",
    "sku",
    "ticket",
    "transaction",
}
DIRECT_PII_TOKENS = {
    "aadhaar",
    "aadhar",
    "address",
    "age",
    "bank",
    "birth",
    "birthdate",
    "card",
    "credit",
    "dob",
    "email",
    "health",
    "iban",
    "ifsc",
    "insurance",
    "medical",
    "mrn",
    "pan",
    "passport",
    "phone",
    "salary",
    "ssn",
    "tax",
    "upi",
}
PII_DATE_TOKENS = {"birthdate", "dateofbirth", "dob"}
PERSONAL_DATE_PREFIX_TOKENS = {"birth"}
NON_PERSONAL_DATE_COMPACT_TOKENS = {
    "createddate",
    "eventdate",
    "invoicedate",
    "orderdate",
    "transactiondate",
    "updateddate",
}
NON_PERSONAL_DATE_PREFIX_TOKENS = {"created", "event", "invoice", "order", "transaction", "updated"}
AMOUNT_CONTEXT_TOKENS = {
    "amount",
    "balance",
    "commission",
    "cost",
    "fee",
    "premium",
    "price",
    "revenue",
    "spend",
    "total",
    "value",
}
METRIC_CONTEXT_TOKENS = {"count", "metric", "pct", "percent", "percentage", "qty", "quantity", "rate", "score"}
FREE_TEXT_TOKENS = {"comment", "comments", "description", "feedback", "freetext", "message", "notes"}


def column_name_tokens(column_name: str) -> set[str]:
    tokens = {token.lower() for token in TOKEN_RE.findall(column_name)}
    compact = re.sub(r"[^A-Za-z0-9]", "", column_name).lower()
    if compact:
        tokens.add(compact)
    return tokens


def _shape_signature(value: str) -> str:
    chars: list[str] = []
    previous = ""
    for char in value[:48]:
        if char.isdigit():
            marker = "9"
        elif char.isalpha():
            marker = "A"
        elif char.isspace():
            marker = " "
        else:
            marker = char
        if marker != previous:
            chars.append(marker)
            previous = marker
    return "".join(chars)


def compute_column_stats(values: Iterable[object], *, max_values: int = 100, sampling_strategy: str = "systematic") -> ColumnStats:
    raw_values = list(values)
    samples = normalize_values(raw_values, max_values, strategy=sampling_strategy)
    total_count = len(raw_values)
    non_null_count = len(samples)
    null_ratio = 1.0 if total_count == 0 else (total_count - non_null_count) / total_count
    unique_ratio = 0.0 if non_null_count == 0 else len(set(samples)) / non_null_count
    lengths = [len(value) for value in samples]
    joined = "".join(samples)
    numeric_count = sum(char.isdigit() for char in joined)
    alpha_count = sum(char.isalpha() for char in joined)
    char_count = len(joined)
    shape_counts = Counter(_shape_signature(value) for value in samples if value)
    return ColumnStats(
        total_count=total_count,
        non_null_count=non_null_count,
        null_ratio=round(null_ratio, 4),
        unique_ratio=round(unique_ratio, 4),
        avg_length=round(mean(lengths), 2) if lengths else 0.0,
        max_length=max(lengths, default=0),
        numeric_ratio=round(numeric_count / char_count, 4) if char_count else 0.0,
        alpha_ratio=round(alpha_count / char_count, 4) if char_count else 0.0,
        shape_signatures=tuple(signature for signature, _ in shape_counts.most_common(5)),
    )


def _add_score(
    scores: dict[ContextClass, float],
    reasons: dict[ContextClass, list[str]],
    classification: ContextClass,
    weight: float,
    reason: str,
) -> None:
    scores[classification] += weight
    if reason not in reasons[classification]:
        reasons[classification].append(reason)


def _has_id_context(tokens: set[str], prefixes: set[str], compact_tokens: set[str]) -> bool:
    return bool(tokens & compact_tokens or ({"id", "identifier"} & tokens and tokens & prefixes))


def classify_column_context(column_name: str, values: Iterable[object], stats: ColumnStats | None = None) -> ColumnContext:
    if stats is None:
        stats = compute_column_stats(values)
    tokens = column_name_tokens(column_name)
    scores: dict[ContextClass, float] = defaultdict(float)
    reasons_by_class: dict[ContextClass, list[str]] = defaultdict(list)

    if tokens & FREE_TEXT_TOKENS:
        _add_score(scores, reasons_by_class, "free_text", 5.0, "column name indicates free-text content")
    if stats.avg_length >= 45 or stats.max_length >= 120:
        _add_score(scores, reasons_by_class, "free_text", 3.0, "long text values indicate free-text content")

    if tokens & AMOUNT_CONTEXT_TOKENS:
        _add_score(scores, reasons_by_class, "amount", 5.0, "column name indicates monetary amount")
    if tokens & METRIC_CONTEXT_TOKENS:
        _add_score(scores, reasons_by_class, "metric", 4.0, "column name indicates metric-like values")

    if tokens & PII_DATE_TOKENS or ("date" in tokens and tokens & PERSONAL_DATE_PREFIX_TOKENS):
        _add_score(scores, reasons_by_class, "pii_like", 5.0, "column name indicates a personal birth date")
    elif tokens & NON_PERSONAL_DATE_COMPACT_TOKENS or ("date" in tokens and tokens & NON_PERSONAL_DATE_PREFIX_TOKENS):
        _add_score(scores, reasons_by_class, "date", 5.0, "column name indicates an operational date/time field")
    elif tokens & DATE_TOKENS:
        _add_score(scores, reasons_by_class, "date", 3.0, "column name indicates a date/time field")

    if tokens & PRODUCT_NAME_TOKENS or ("name" in tokens and tokens & PRODUCT_MODIFIER_TOKENS):
        _add_score(scores, reasons_by_class, "business_id", 5.0, "column name identifies a product or business object")
    elif tokens & PRODUCT_MODIFIER_TOKENS:
        _add_score(scores, reasons_by_class, "business_id", 3.0, "column name references a product or business object")

    if _has_id_context(tokens, QUASI_ID_PREFIX_TOKENS, QUASI_ID_COMPACT_TOKENS):
        _add_score(scores, reasons_by_class, "pii_like", 5.0, "column name indicates a person-linked identifier")

    if _has_id_context(tokens, BUSINESS_ID_PREFIX_TOKENS, BUSINESS_ID_COMPACT_TOKENS):
        _add_score(scores, reasons_by_class, "business_id", 5.0, "column name indicates an internal business identifier")
    elif {"id", "identifier"} & tokens and stats.unique_ratio >= 0.8:
        _add_score(scores, reasons_by_class, "business_id", 2.5, "high-cardinality identifier-like values")

    product_name_context = bool(tokens & PRODUCT_NAME_TOKENS or ("name" in tokens and tokens & PRODUCT_MODIFIER_TOKENS))
    if tokens & DIRECT_PII_TOKENS:
        _add_score(scores, reasons_by_class, "pii_like", 4.0, "column name contains direct PII-oriented tokens")
    if tokens & PERSON_NAME_TOKENS and not product_name_context:
        if tokens & PERSON_RELATED_TOKENS or "fullname" in tokens or "full" in tokens or tokens == {"name"}:
            _add_score(scores, reasons_by_class, "pii_like", 4.0, "column name indicates a person name")
        else:
            _add_score(scores, reasons_by_class, "pii_like", 2.0, "column name may indicate a person name")

    if tokens & STATUS_TOKENS:
        _add_score(scores, reasons_by_class, "status", 4.0, "column name indicates status-like values")
    if stats.unique_ratio <= 0.2 and stats.non_null_count >= 5:
        _add_score(scores, reasons_by_class, "status", 2.0, "low-cardinality status-like values")
    if stats.numeric_ratio >= 0.85 and stats.avg_length <= 8:
        _add_score(scores, reasons_by_class, "metric", 2.0, "numeric metric-like values")
    if tokens & CODE_TOKENS:
        _add_score(scores, reasons_by_class, "code", 2.0, "column name indicates code-like values")
    if stats.unique_ratio >= 0.85:
        _add_score(scores, reasons_by_class, "code", 1.5, "high-cardinality code-like values")

    if not scores:
        classification: ContextClass = "code"
        confidence = 0.55
        reasons = ["no strong contextual pattern"]
    else:
        priority: dict[ContextClass, int] = {
            "pii_like": 7,
            "amount": 6,
            "metric": 5,
            "date": 4,
            "business_id": 3,
            "free_text": 2,
            "status": 1,
            "code": 0,
        }
        classification = max(scores, key=lambda item: (scores[item], priority[item]))
        best_score = scores[classification]
        confidence = round(min(0.92, 0.55 + (best_score * 0.065)), 2)
        reasons = reasons_by_class[classification] or ["no strong contextual pattern"]

    return ColumnContext(
        classification=classification,
        confidence=confidence,
        reasons=tuple(reasons),
        stats=stats,
    )
