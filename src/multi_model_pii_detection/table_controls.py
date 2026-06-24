from __future__ import annotations

from .table_column_signals import TableColumnSignal
from .table_combinations import (
    COMBINATION_BUSINESS_SPARSE_PII_CONFLICT,
    COMBINATION_CONTAINS_SENSITIVE_SECRETS,
    COMBINATION_FINANCIAL_WITH_DIRECT_OR_CONTACT,
    COMBINATION_FREE_TEXT_PII_REVIEW,
    COMBINATION_GOVERNMENT_WITH_DIRECT_OR_CONTACT,
    COMBINATION_MANY_REVIEW_COLUMNS,
    COMBINATION_TELECOM_WITH_CUSTOMER_PII,
)
from .table_models import TableClassification


BASE_CONTROLS_BY_CLASSIFICATION: dict[TableClassification, tuple[str, ...]] = {
    "public_table": (),
    "internal_table": ("rbac",),
    "business_confidential_table": ("rbac", "audit_access", "retention_policy"),
    "pii_restricted_table": (
        "rbac",
        "mask_direct_identifiers",
        "encrypt_at_rest",
        "encrypt_in_transit",
        "audit_access",
        "retention_policy",
        "access_approval_for_raw_data",
    ),
    "highly_restricted_table": (
        "strict_rbac",
        "encrypt_at_rest",
        "encrypt_in_transit",
        "audit_all_access",
        "retention_policy",
        "access_approval_for_raw_data",
        "dlp_alerts",
        "block_raw_export_to_external_llms",
    ),
}


def required_controls_for_table(
    classification: TableClassification,
    signals: list[TableColumnSignal],
    combination_risks: list[str],
    archetype: str,
) -> tuple[list[str], list[str]]:
    controls: list[str] = []
    reasons: list[str] = []

    for control in BASE_CONTROLS_BY_CLASSIFICATION[classification]:
        _add_control(controls, reasons, control, f"{classification} requires {control}")

    categories = {signal.data_category for signal in signals}
    if categories & {
        "direct_identifier",
        "contact_information",
        "quasi_identifier",
        "digital_identifier",
        "government_identifier",
        "financial_identifier",
        "health_information",
        "location",
    }:
        _add_control(controls, reasons, "mask_direct_identifiers", "PII-like data categories require masking")
    if categories & {"government_identifier", "financial_identifier", "health_information"}:
        _add_control(controls, reasons, "audit_all_access", "regulated identifiers require full access audit")
        _add_control(controls, reasons, "dlp_alerts", "regulated identifiers require DLP alerts")
    if "sensitive_secret" in categories:
        _add_secret_controls(controls, reasons)

    for risk in combination_risks:
        if risk == COMBINATION_CONTAINS_SENSITIVE_SECRETS:
            _add_secret_controls(controls, reasons)
        elif risk in {COMBINATION_FINANCIAL_WITH_DIRECT_OR_CONTACT, COMBINATION_GOVERNMENT_WITH_DIRECT_OR_CONTACT}:
            _add_control(controls, reasons, "audit_all_access", f"{risk} requires full access audit")
            _add_control(controls, reasons, "dlp_alerts", f"{risk} requires DLP alerts")
            _add_control(controls, reasons, "block_raw_export_to_external_llms", f"{risk} requires blocking raw external LLM export")
        elif risk in {COMBINATION_FREE_TEXT_PII_REVIEW, COMBINATION_MANY_REVIEW_COLUMNS}:
            _add_control(controls, reasons, "manual_review", f"{risk} requires manual review")
            _add_control(controls, reasons, "dlp_alerts", f"{risk} requires DLP alerts")
        elif risk == COMBINATION_BUSINESS_SPARSE_PII_CONFLICT:
            _add_control(controls, reasons, "manual_review", f"{risk} requires manual review")
        elif risk == COMBINATION_TELECOM_WITH_CUSTOMER_PII:
            _add_control(controls, reasons, "mask_direct_identifiers", f"{risk} requires masking")
            _add_control(controls, reasons, "dlp_alerts", f"{risk} requires DLP alerts")

    if archetype == "auth_secret_store":
        _add_secret_controls(controls, reasons)
    elif archetype in {"support_ticket_table", "application_log"}:
        _add_control(controls, reasons, "manual_review", f"{archetype} can contain free-text identifiers")
        _add_control(controls, reasons, "dlp_alerts", f"{archetype} requires DLP scanning")
    elif archetype in {"payment_card_table", "healthcare_patient_record"}:
        _add_control(controls, reasons, "audit_all_access", f"{archetype} requires full access audit")
        _add_control(controls, reasons, "dlp_alerts", f"{archetype} requires DLP alerts")

    return controls, reasons


def _add_secret_controls(controls: list[str], reasons: list[str]) -> None:
    _add_control(controls, reasons, "strict_rbac", "sensitive secrets require strict RBAC")
    _add_control(controls, reasons, "secret_scanning", "sensitive secrets require secret scanning")
    _add_control(controls, reasons, "credential_rotation_review", "sensitive secrets require credential rotation review")
    _add_control(controls, reasons, "dlp_alerts", "sensitive secrets require DLP alerts")
    _add_control(controls, reasons, "block_raw_export_to_external_llms", "sensitive secrets cannot be exported raw to external LLMs")
    _add_control(controls, reasons, "audit_all_access", "sensitive secrets require full access audit")


def _add_control(controls: list[str], reasons: list[str], control: str, reason: str) -> None:
    if control not in controls:
        controls.append(control)
    if reason not in reasons:
        reasons.append(reason)
