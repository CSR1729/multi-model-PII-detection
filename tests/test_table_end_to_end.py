from __future__ import annotations

import pandas as pd

from multi_model_pii_detection import DetectionConfig, DetectorSignal, classify_table, detect_dataframe_pii


class FakeMLDetector:
    def detect_column(self, column_name: str, values: list[str], config: DetectionConfig):
        if column_name == "full_name":
            return [
                DetectorSignal("hikmaai-distilbert-pii", "person_name", "weak", 1.0, len(values), "model name match"),
                DetectorSignal("gliner_medium-v2.1", "person_name", "weak", 1.0, len(values), "model name match"),
            ]
        return []


def test_detect_dataframe_pii_results_feed_table_classifier() -> None:
    df = pd.DataFrame(
        {
            "full_name": ["Alice Johnson", "Bob Smith"],
            "email": ["alice@example.com", "bob@example.org"],
            "api_secret": ["api_key=abcdef1234567890abcdef1234567890", "api_key=1234567890abcdef1234567890abcdef"],
            "order_total": [100.25, 42.0],
        }
    )

    column_results = detect_dataframe_pii(df, config=DetectionConfig(ml_detector=FakeMLDetector()))
    table_result = classify_table(column_results, table_name="customer_credentials", domain_hint="banking")

    assert table_result.classification == "highly_restricted_table"
    assert "contains_sensitive_secrets" in table_result.combination_risks
    assert "secret_scanning" in table_result.required_controls
    assert table_result.llm_review_status == "not_requested"


def test_banking_customer_transactions_table_forces_highly_restricted() -> None:
    df = pd.DataFrame(
        {
            "full_name": ["Alice Johnson", "Bob Smith"],
            "email": ["alice@example.com", "bob@example.org"],
            "customer_id": ["CUST-1001", "CUST-1002"],
            "transaction_id": ["TXN-9001", "TXN-9002"],
            "order_id": ["ORD-7001", "ORD-7002"],
            "iban": ["GB82WEST12345698765432", "DE89370400440532013000"],
            "amount": [1250.75, 89.10],
        }
    )

    column_results = detect_dataframe_pii(df, config=DetectionConfig(ml_detector=FakeMLDetector()))
    by_column = {result.column_name: result for result in column_results}
    table_result = classify_table(
        column_results,
        table_name="banking_customer_transactions",
        domain_hint="banking",
    )

    assert by_column["full_name"].data_category == "direct_identifier"
    assert by_column["email"].data_category == "contact_information"
    assert by_column["iban"].data_category == "financial_identifier"
    assert table_result.classification == "highly_restricted_table"
    assert table_result.archetype == "transaction_fact"
    assert "financial_identifier_with_contact_or_direct_pii" in table_result.combination_risks
    assert "customer_identifier_with_transaction_history" in table_result.combination_risks
    assert "audit_all_access" in table_result.required_controls
    assert "block_raw_export_to_external_llms" in table_result.required_controls


def test_exported_classify_table_handles_telecom_kpi_results() -> None:
    df = pd.DataFrame(
        {
            "cell_id": ["CELL-1", "CELL-2"],
            "tower_id": ["TOWER-1", "TOWER-2"],
            "drop_rate": [0.01, 0.02],
            "packet_count": [1000, 1250],
        }
    )

    column_results = detect_dataframe_pii(df, config=DetectionConfig(ml_detector=FakeMLDetector()))
    table_result = classify_table(column_results, table_name="telecom_network_kpis", domain_hint="telecom")

    assert table_result.classification in {"internal_table", "business_confidential_table"}
    assert table_result.archetype == "telecom_network_kpi_fact"
