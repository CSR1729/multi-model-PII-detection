from __future__ import annotations

import re
from dataclasses import dataclass

from .table_column_signals import TableColumnSignal
from .table_models import TableArchetype


TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


@dataclass(frozen=True)
class ArchetypeProfile:
    table_tokens: frozenset[str]
    column_tokens: frozenset[str]
    labels: frozenset[str]
    data_categories: frozenset[str]
    domains: frozenset[str]


@dataclass(frozen=True)
class TableArchetypeDetection:
    archetype: TableArchetype
    review_required: bool
    scores: dict[str, int]


ARCHETYPE_PROFILES: dict[TableArchetype, ArchetypeProfile] = {
    "customer_master": ArchetypeProfile(
        frozenset({"customer", "customers", "client", "clients", "party"}),
        frozenset({"customer", "client", "person", "name", "email", "phone", "address"}),
        frozenset({"customer_id", "person_name", "email", "phone", "street_address"}),
        frozenset({"direct_identifier", "contact_information", "quasi_identifier"}),
        frozenset({"banking", "telecom", "crm"}),
    ),
    "account_master": ArchetypeProfile(
        frozenset({"account", "accounts"}),
        frozenset({"account", "customer", "status", "type", "branch"}),
        frozenset({"account_id", "customer_id", "branch_code"}),
        frozenset({"business_identifier", "quasi_identifier"}),
        frozenset({"banking", "finance"}),
    ),
    "transaction_fact": ArchetypeProfile(
        frozenset({"transaction", "transactions", "txn", "payment", "payments", "orders", "order"}),
        frozenset({"transaction", "txn", "amount", "balance", "order", "customer", "account", "reference"}),
        frozenset({"transaction_id", "transaction_reference", "order_id", "account_id", "customer_id", "amount", "balance"}),
        frozenset({"financial_identifier", "business_identifier", "metric_non_sensitive", "quasi_identifier"}),
        frozenset({"banking", "finance", "payments"}),
    ),
    "payment_card_table": ArchetypeProfile(
        frozenset({"card", "cards", "payment_card", "pan"}),
        frozenset({"card", "pan", "expiry", "token", "payment"}),
        frozenset({"credit_card_number"}),
        frozenset({"financial_identifier"}),
        frozenset({"banking", "payments"}),
    ),
    "auth_secret_store": ArchetypeProfile(
        frozenset({"secret", "secrets", "credential", "credentials", "auth", "token", "keys"}),
        frozenset({"secret", "token", "password", "key", "auth", "credential", "connection"}),
        frozenset({"api_key", "token", "password", "secret", "auth_header", "private_key", "connection_string"}),
        frozenset({"sensitive_secret"}),
        frozenset({"security", "platform"}),
    ),
    "telecom_subscriber_profile": ArchetypeProfile(
        frozenset({"subscriber", "subscribers", "telecom", "msisdn", "sim"}),
        frozenset({"subscriber", "msisdn", "imsi", "imei", "sim", "device", "phone", "customer"}),
        frozenset({"phone", "device_id", "customer_id", "person_name", "email"}),
        frozenset({"contact_information", "digital_identifier", "quasi_identifier", "direct_identifier"}),
        frozenset({"telecom"}),
    ),
    "telecom_network_kpi_fact": ArchetypeProfile(
        frozenset({"kpi", "kpis", "network", "cell", "tower", "telecom"}),
        frozenset({"kpi", "cell", "tower", "metric", "count", "rate", "latency", "throughput", "network"}),
        frozenset({"cell_id", "tower_id", "count", "rate", "metric"}),
        frozenset({"business_identifier", "metric_non_sensitive"}),
        frozenset({"telecom"}),
    ),
    "healthcare_patient_record": ArchetypeProfile(
        frozenset({"patient", "patients", "medical", "health", "healthcare"}),
        frozenset({"patient", "medical", "diagnosis", "prescription", "insurance", "mrn"}),
        frozenset({"patient_id", "medical_record_number", "diagnosis", "prescription", "insurance_id"}),
        frozenset({"health_information", "quasi_identifier", "direct_identifier"}),
        frozenset({"healthcare", "medical"}),
    ),
    "education_student_record": ArchetypeProfile(
        frozenset({"student", "students", "education", "school"}),
        frozenset({"student", "grade", "course", "birth", "name"}),
        frozenset({"student_id", "person_name", "date_of_birth"}),
        frozenset({"quasi_identifier", "direct_identifier"}),
        frozenset({"education"}),
    ),
    "audit_finance_ledger": ArchetypeProfile(
        frozenset({"audit", "ledger", "finance", "financial"}),
        frozenset({"ledger", "audit", "account", "amount", "balance", "transaction"}),
        frozenset({"bank_account_number", "transaction_reference", "salary", "amount", "balance"}),
        frozenset({"financial_identifier", "metric_non_sensitive"}),
        frozenset({"banking", "finance"}),
    ),
    "insurance_policy_table": ArchetypeProfile(
        frozenset({"insurance", "policy", "policies", "claim", "claims"}),
        frozenset({"insurance", "policy", "claim", "premium", "beneficiary"}),
        frozenset({"insurance_id", "health_plan_beneficiary_number", "customer_id"}),
        frozenset({"health_information", "quasi_identifier", "business_identifier"}),
        frozenset({"insurance"}),
    ),
    "product_reference": ArchetypeProfile(
        frozenset({"product", "products", "catalog", "sku", "plan"}),
        frozenset({"product", "sku", "plan", "item", "catalog", "price"}),
        frozenset({"product_id", "product_name", "sku", "plan_name"}),
        frozenset({"business_identifier", "metric_non_sensitive"}),
        frozenset({"retail", "commerce", "telecom"}),
    ),
    "support_ticket_table": ArchetypeProfile(
        frozenset({"support", "ticket", "tickets", "case", "cases"}),
        frozenset({"ticket", "case", "support", "message", "comment", "notes", "customer"}),
        frozenset({"ticket_id", "customer_id", "email", "phone"}),
        frozenset({"business_identifier", "contact_information", "quasi_identifier"}),
        frozenset({"support", "crm"}),
    ),
    "application_log": ArchetypeProfile(
        frozenset({"log", "logs", "event", "events", "application"}),
        frozenset({"log", "event", "timestamp", "ip", "url", "user", "device", "error", "message"}),
        frozenset({"ip_address", "url", "device_id", "username"}),
        frozenset({"digital_identifier", "non_sensitive"}),
        frozenset({"platform", "security"}),
    ),
    "unknown_mixed_table": ArchetypeProfile(frozenset(), frozenset(), frozenset(), frozenset(), frozenset()),
}


def detect_table_archetype(
    table_name: str,
    signals: list[TableColumnSignal],
    domain_hint: str | None = None,
) -> TableArchetypeDetection:
    table_tokens = _tokens(table_name)
    domain_tokens = _tokens(domain_hint or "")
    scores: dict[str, int] = {}

    for archetype, profile in ARCHETYPE_PROFILES.items():
        if archetype == "unknown_mixed_table":
            continue
        score = len(table_tokens & profile.table_tokens) * 4
        if domain_tokens & profile.domains:
            score += 2
        for signal in signals:
            column_tokens = _tokens(signal.column_name)
            score += len(column_tokens & profile.column_tokens) * 2
            if signal.data_category in profile.data_categories:
                score += 3
            labels = set(signal.pii_sub_labels) | set(signal.sub_labels)
            score += len(labels & profile.labels) * 3
        scores[archetype] = score

    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    top_archetype, top_score = ordered[0] if ordered else ("unknown_mixed_table", 0)
    second_score = ordered[1][1] if len(ordered) > 1 else 0
    if top_score >= 6 and top_score - second_score >= 2:
        return TableArchetypeDetection(top_archetype, False, scores)
    return TableArchetypeDetection("unknown_mixed_table", True, scores)


def _tokens(value: str) -> set[str]:
    tokens = {token.lower() for token in TOKEN_RE.findall(value)}
    compact = re.sub(r"[^A-Za-z0-9]", "", value).lower()
    if compact:
        tokens.add(compact)
    return tokens
