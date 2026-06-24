from __future__ import annotations

from multi_model_pii_detection import TableClassificationResult, classify_table
from multi_model_pii_detection.models import ColumnPIIResult


def column(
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
        reason="example column classification",
        data_classification=data_classification,
        data_category=data_category,
        sub_labels=sub_labels or [],
    )


EXAMPLES: dict[str, tuple[str, str | None, list[ColumnPIIResult]]] = {
    "banking_customer_table": (
        "banking_customers",
        "banking",
        [
            column("customer_id", "pii", "quasi_identifier", pii_category="organization_linked_pii", pii_sub_labels=["customer_id"]),
            column("full_name", "pii", "direct_identifier", pii_category="identity_pii", pii_sub_labels=["person_name"]),
            column("email", "pii", "contact_information", pii_category="contact_pii", pii_sub_labels=["email"]),
        ],
    ),
    "banking_transaction_table": (
        "banking_transactions",
        "banking",
        [
            column("transaction_id", "business_identifier", "business_identifier", sub_labels=["transaction_id"]),
            column("customer_id", "pii", "quasi_identifier", pii_category="organization_linked_pii", pii_sub_labels=["customer_id"]),
            column("amount", "non_sensitive", "metric_non_sensitive", sub_labels=["amount"]),
        ],
    ),
    "telecom_subscriber_table": (
        "telecom_subscriber",
        "telecom",
        [
            column("msisdn_phone", "pii", "contact_information", pii_category="contact_pii", pii_sub_labels=["phone"]),
            column("device_id", "pii", "digital_identifier", pii_category="digital_pii", pii_sub_labels=["device_id"]),
            column("customer_id", "pii", "quasi_identifier", pii_category="organization_linked_pii", pii_sub_labels=["customer_id"]),
        ],
    ),
    "telecom_network_kpi_table": (
        "telecom_network_kpis",
        "telecom",
        [
            column("cell_id", "business_identifier", "business_identifier", sub_labels=["cell_id"]),
            column("tower_id", "business_identifier", "business_identifier", sub_labels=["tower_id"]),
            column("drop_rate", "non_sensitive", "metric_non_sensitive", sub_labels=["rate"]),
        ],
    ),
    "product_reference_table": (
        "product_catalog",
        None,
        [
            column("product_id", "business_identifier", "business_identifier", sub_labels=["product_id"]),
            column("sku", "business_identifier", "business_identifier", sub_labels=["sku"]),
            column("product_name", "business_identifier", "business_identifier", sub_labels=["product_name"]),
        ],
    ),
    "secret_store_table": (
        "service_secrets",
        "security",
        [
            column("api_key", "sensitive_non_pii", "sensitive_secret", sub_labels=["api_key"]),
            column("private_key", "sensitive_non_pii", "sensitive_secret", sub_labels=["private_key"]),
        ],
    ),
    "support_ticket_table": (
        "support_tickets",
        "support",
        [
            column("ticket_id", "business_identifier", "business_identifier", sub_labels=["ticket_id"]),
            column("customer_email", "pii", "contact_information", pii_category="contact_pii", pii_sub_labels=["email"]),
            column("notes", "pii", "contact_information", pii_category="contact_pii", pii_sub_labels=["email"], needs_human_review=True),
        ],
    ),
}


def classify_examples() -> dict[str, TableClassificationResult]:
    return {
        name: classify_table(columns, table_name=table_name, domain_hint=domain_hint)
        for name, (table_name, domain_hint, columns) in EXAMPLES.items()
    }


if __name__ == "__main__":
    for name, result in classify_examples().items():
        print(f"{name}: {result.classification} ({result.archetype})")
