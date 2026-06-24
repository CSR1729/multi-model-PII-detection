from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from multi_model_pii_detection import DetectionConfig, DetectorSignal, detect_dataframe_pii


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DEFAULT_REPORT = ROOT / "reports" / "p2b_validation_report.md"
ROW_COUNT = 100


class EvaluationMLDetector:
    """No-network detector with one targeted weak generic-ID signal for evaluation."""

    def detect_column(self, column_name: str, values: list[str], config: DetectionConfig) -> list[DetectorSignal]:
        if column_name == "sparse_generic_id":
            return [
                DetectorSignal(
                    "gliner_medium-v2.1",
                    "national_id_number",
                    "weak",
                    0.05,
                    1,
                    "evaluation weak generic ID signal",
                )
            ]
        return []


class CountingLLM:
    def __init__(self) -> None:
        self.calls = 0

    def complete(self, messages: list[dict[str, str]], *, timeout: float) -> str:
        self.calls += 1
        raise AssertionError("LLM should not be called during default evaluation")


def repeated(values: list[Any], count: int = ROW_COUNT) -> list[Any]:
    return [values[index % len(values)] for index in range(count)]


def synthetic_golden_dataframe() -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    df = pd.DataFrame(
        {
            "email": repeated(["alice@example.com", "bob@example.org"]),
            "phone": repeated(["+1 (212) 555-0198", "+91-8722989659"]),
            "ssn": repeated(["123-45-6789", "234-56-7890"]),
            "credit_card_number": repeated(["4111 1111 1111 1111", "5555 5555 5555 4444"]),
            "pan_number": repeated(["ABCDE1234F", "FGHIJ5678K"]),
            "aadhaar_number": repeated(["1234 5678 9012", "2345 6789 0123"]),
            "gstin": repeated(["27ABCDE1234F1Z5", "29FGHIJ5678K1Z2"]),
            "ifsc_code": repeated(["HDFC0001234", "ICIC0005678"]),
            "upi_id": repeated(["alice@upi", "bob@ybl"]),
            "iban": repeated(["GB82 WEST 1234 5698 7654 32", "GB82 WEST 1234 5698 7654 32"]),
            "customer_id": repeated(["CUST-1001", "CUST-1002"]),
            "employee_id": repeated(["EMP-1001", "EMP-1002"]),
            "patient_id": repeated(["PAT-1001", "PAT-1002"]),
            "student_id": repeated(["STU-1001", "STU-1002"]),
            "account_id": repeated(["ACC-1001", "ACC-1002"]),
            "transaction_id": repeated(["TXN-1001", "TXN-1002"]),
            "product_name": repeated(["Blue Mug", "Desk Lamp"]),
            "order_total": repeated([19.99, 42.50]),
            "transaction_amount": repeated([199.99, 242.50]),
            "api_secret": repeated(["api_key=abcdef1234567890abcdef1234567890", "password=supersecret123"]),
            "auth_token": repeated(["Bearer abcdef1234567890abcdef1234567890", "token=abcdef1234567890abcdef1234567890"]),
            "password": repeated(["password=supersecret123", "passwd=supersafesecret"]),
            "private_key": repeated(["-----BEGIN PRIVATE KEY-----\nabcdef\n-----END PRIVATE KEY-----"]),
            "normal_website": repeated(["https://example.com/profile?id=42", "https://example.org/docs?page=1"]),
            "reset_url": repeated(["https://example.com/reset?token=abcdef1234567890abcdef"]),
            "signed_url": repeated(["https://example.com/file?X-Amz-Signature=abcdef1234567890abcdef"]),
            "loc_info": repeated(
                [
                    "Flat 14, MG Road, Chennai 600001",
                    "Apartment 2B, Sector 21, Noida 201301",
                ]
            ),
            "notes_free_text": repeated(
                [
                    "Alice Johnson asked us to email alice@example.com after visiting 123 Main St.",
                    "Customer asked for a callback about the onboarding note and address update.",
                ]
            ),
            "clean_non_sensitive_text": repeated(
                [
                    "The shipment was packed and the quality check passed.",
                    "General operational note without identifiers.",
                ]
            ),
            "sparse_email": ["alice@example.com"] + ["none"] * (ROW_COUNT - 1),
            "sparse_ssn": ["123-45-6789"] + ["none"] * (ROW_COUNT - 1),
            "sparse_pan": ["ABCDE1234F"] + ["none"] * (ROW_COUNT - 1),
            "sparse_iban": ["GB82 WEST 1234 5698 7654 32"] + ["none"] * (ROW_COUNT - 1),
            "sparse_card_number": [
                "4111 1111 1111 1111",
                "5555 5555 5555 4444",
                "4012 8888 8888 1881",
                "3782 822463 10005",
            ]
            + ["none"] * (ROW_COUNT - 4),
            "misc_sparse_values": [
                "4111 1111 1111 1111",
                "5555 5555 5555 4444",
                "4012 8888 8888 1881",
                "3782 822463 10005",
            ]
            + [f"item-{index:03d}" for index in range(ROW_COUNT - 4)],
            "sparse_generic_id": ["ID-1001"] + ["none"] * (ROW_COUNT - 1),
        }
    )
    expected = {
        "email": {"data_classification": "pii", "data_category": "contact_information", "pii_category": "contact_pii"},
        "phone": {"data_classification": "pii", "data_category": "contact_information", "pii_category": "contact_pii"},
        "ssn": {"data_classification": "pii", "data_category": "government_identifier", "pii_category": "government_id_pii"},
        "credit_card_number": {"data_classification": "pii", "data_category": "financial_identifier", "pii_category": "financial_pii"},
        "pan_number": {"data_classification": "pii", "data_category": "government_identifier", "pii_category": "government_id_pii"},
        "aadhaar_number": {"data_classification": "pii", "data_category": "government_identifier", "pii_category": "government_id_pii"},
        "gstin": {"data_classification": "pii", "data_category": "government_identifier", "pii_category": "government_id_pii"},
        "ifsc_code": {"data_classification": "pii", "data_category": "financial_identifier", "pii_category": "financial_pii"},
        "upi_id": {"data_classification": "pii", "data_category": "financial_identifier", "pii_category": "financial_pii"},
        "iban": {"data_classification": "pii", "data_category": "financial_identifier", "pii_category": "financial_pii"},
        "customer_id": {"data_classification": "pii", "data_category": "quasi_identifier", "pii_category": "organization_linked_pii"},
        "employee_id": {"data_classification": "pii", "data_category": "quasi_identifier", "pii_category": "organization_linked_pii"},
        "patient_id": {"data_classification": "pii", "data_category": "quasi_identifier", "pii_category": "organization_linked_pii"},
        "student_id": {"data_classification": "pii", "data_category": "quasi_identifier", "pii_category": "organization_linked_pii"},
        "account_id": {"data_classification": "business_identifier", "data_category": "business_identifier", "pii_category": "non_pii"},
        "transaction_id": {"data_classification": "business_identifier", "data_category": "business_identifier", "pii_category": "non_pii"},
        "product_name": {"data_classification": "business_identifier", "data_category": "business_identifier", "pii_category": "non_pii"},
        "order_total": {"data_classification": "non_sensitive", "data_category": "metric_non_sensitive", "pii_category": "non_pii"},
        "transaction_amount": {"data_classification": "non_sensitive", "data_category": "metric_non_sensitive", "pii_category": "non_pii"},
        "api_secret": {"data_classification": "sensitive_non_pii", "data_category": "sensitive_secret", "pii_category": "non_pii"},
        "auth_token": {"data_classification": "sensitive_non_pii", "data_category": "sensitive_secret", "pii_category": "non_pii"},
        "password": {"data_classification": "sensitive_non_pii", "data_category": "sensitive_secret", "pii_category": "non_pii"},
        "private_key": {"data_classification": "sensitive_non_pii", "data_category": "sensitive_secret", "pii_category": "non_pii"},
        "normal_website": {"data_classification": "pii", "data_category": "digital_identifier", "pii_category": "digital_pii"},
        "reset_url": {"data_classification": "sensitive_non_pii", "data_category": "sensitive_secret", "pii_category": "non_pii"},
        "signed_url": {"data_classification": "sensitive_non_pii", "data_category": "sensitive_secret", "pii_category": "non_pii"},
        "loc_info": {"data_classification": "pii", "data_category": "contact_information", "pii_category": "contact_pii"},
        "notes_free_text": {"data_classification": "pii", "data_category": "contact_information", "pii_category": "contact_pii"},
        "clean_non_sensitive_text": {"data_classification": "non_sensitive", "pii_category": "non_pii"},
        "sparse_email": {"data_classification": "pii", "data_category": "contact_information", "needs_human_review": True},
        "sparse_ssn": {"data_classification": "pii", "data_category": "government_identifier", "needs_human_review": True},
        "sparse_pan": {"data_classification": "pii", "data_category": "government_identifier", "needs_human_review": True},
        "sparse_iban": {"data_classification": "pii", "data_category": "financial_identifier", "needs_human_review": True},
        "sparse_card_number": {"data_classification": "pii", "data_category": "financial_identifier", "needs_human_review": True},
        "misc_sparse_values": {"data_classification": "non_sensitive", "pii_category": "non_pii", "needs_human_review": True},
        "sparse_generic_id": {"data_classification": "non_sensitive", "pii_category": "non_pii"},
    }
    return df, expected


def detect(df: pd.DataFrame) -> tuple[list[dict[str, Any]], int]:
    llm = CountingLLM()
    results = detect_dataframe_pii(
        df,
        llm_client=llm,
        config=DetectionConfig(ml_detector=EvaluationMLDetector()),
    )
    return [asdict(result) for result in results], llm.calls


def row_for(result: dict[str, Any], expected: dict[str, Any] | None = None) -> dict[str, Any]:
    row = {
        "column": result["column_name"],
        "pii_category": result["pii_category"],
        "pii_sub_labels": ", ".join(result["pii_sub_labels"]) or "-",
        "data_classification": result["data_classification"],
        "data_category": result["data_category"],
        "sub_labels": ", ".join(result["sub_labels"]) or "-",
        "review": str(result["needs_human_review"]),
        "llm_review_status": result["llm_review_status"],
        "llm_review_reason": result["llm_review_reason"],
        "reason": result["reason"],
    }
    if expected is not None:
        mismatches = [
            key
            for key, expected_value in expected.items()
            if result.get(key) != expected_value
        ]
        row["expected"] = "PASS" if not mismatches else "FAIL: " + ", ".join(mismatches)
    return row


def expected_mismatches(result: dict[str, Any], expected: dict[str, Any] | None) -> list[str]:
    if expected is None:
        return []
    return [
        key
        for key, expected_value in expected.items()
        if result.get(key) != expected_value
    ]


def quality_summary(results: list[dict[str, Any]], expected: dict[str, dict[str, Any]]) -> dict[str, list[str]]:
    false_positives: list[str] = []
    false_negatives: list[str] = []
    other_mismatches: list[str] = []
    review_columns: list[str] = []

    for result in results:
        column = result["column_name"]
        if result["needs_human_review"]:
            review_columns.append(column)
        column_expected = expected.get(column)
        mismatches = expected_mismatches(result, column_expected)
        if not mismatches or column_expected is None:
            continue

        expected_class = column_expected.get("data_classification")
        actual_class = result["data_classification"]
        if expected_class in {"non_sensitive", "business_identifier"} and actual_class == "pii":
            false_positives.append(f"{column} ({', '.join(mismatches)})")
        elif expected_class in {"pii", "sensitive_non_pii"} and actual_class in {"non_sensitive", "business_identifier"}:
            false_negatives.append(f"{column} ({', '.join(mismatches)})")
        else:
            other_mismatches.append(f"{column} ({', '.join(mismatches)})")

    return {
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "other_mismatches": other_mismatches,
        "review_columns": review_columns,
    }


def markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in rows:
        values = []
        for column in columns:
            value = str(row.get(column, ""))
            value = value.replace("|", "\\|").replace("\n", " ")
            values.append(value)
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def build_report() -> str:
    sections: list[str] = ["# P2B Detector Validation Report", ""]
    golden_df, expected = synthetic_golden_dataframe()
    golden_results, golden_llm_calls = detect(golden_df)
    golden_rows = [row_for(result, expected.get(result["column_name"])) for result in golden_results]
    golden_pass = sum(1 for row in golden_rows if row["expected"] == "PASS")
    golden_quality = quality_summary(golden_results, expected)

    sections.extend(
        [
            "## Synthetic Golden Dataset",
            "",
            f"- Rows: {len(golden_df)}",
            f"- Columns: {len(golden_df.columns)}",
            f"- LLM calls with default config: {golden_llm_calls}",
            f"- Expected checks passed: {golden_pass}/{len(golden_rows)}",
            f"- False positives: {', '.join(golden_quality['false_positives']) or 'none'}",
            f"- False negatives: {', '.join(golden_quality['false_negatives']) or 'none'}",
            f"- Other expectation mismatches: {', '.join(golden_quality['other_mismatches']) or 'none'}",
            f"- Review-heavy columns: {', '.join(golden_quality['review_columns']) or 'none'}",
            "",
            markdown_table(
                golden_rows,
                [
                    "column",
                    "expected",
                    "pii_category",
                    "pii_sub_labels",
                    "data_classification",
                    "data_category",
                    "sub_labels",
                    "review",
                    "llm_review_status",
                    "llm_review_reason",
                    "reason",
                ],
            ),
            "",
        ]
    )

    sections.append("## Bundled CSVs")
    sections.append("")
    for csv_path in sorted(DATA_DIR.glob("*.csv")):
        df = pd.read_csv(csv_path)
        results, llm_calls = detect(df)
        rows = [row_for(result) for result in results]
        review_columns = [result["column_name"] for result in results if result["needs_human_review"]]
        sections.extend(
            [
                f"### {csv_path.name}",
                "",
                f"- Shape: {df.shape[0]} rows x {df.shape[1]} columns",
                f"- LLM calls with default config: {llm_calls}",
                f"- Review columns: {len(review_columns)}/{len(results)} ({', '.join(review_columns) or 'none'})",
                "",
                markdown_table(
                    rows,
                    [
                        "column",
                        "pii_category",
                        "pii_sub_labels",
                        "data_classification",
                        "data_category",
                        "sub_labels",
                        "review",
                        "llm_review_status",
                        "llm_review_reason",
                        "reason",
                    ],
                ),
                "",
            ]
        )
    return "\n".join(sections)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate deterministic PII detection behavior.")
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    report = build_report()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
