from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import multiprocessing as mp
from pathlib import Path
from typing import Any

import pandas as pd

from multi_model_pii_detection import detect_dataframe_pii


ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "data" / "evaluation"
DEFAULT_REPORT = ROOT / "reports" / "targeted_dataset_evaluation_report.md"

DATASETS = (
    ("pii_business_conflicts", "pii_business_conflicts.csv", "pii_business_conflicts_expected_labels.csv"),
    ("sparse_and_mixed_pii", "sparse_and_mixed_pii.csv", "sparse_and_mixed_pii_expected_labels.csv"),
    ("regional_and_secret_edge_cases", "regional_and_secret_edge_cases.csv", "regional_and_secret_edge_cases_expected_labels.csv"),
)

SENSITIVE_CLASSES = {"pii", "sensitive_non_pii"}
NON_SENSITIVE_CLASSES = {"business_identifier", "non_sensitive"}


class CountingLLM:
    def __init__(self) -> None:
        self.calls = 0

    def complete(self, messages: list[dict[str, str]], *, timeout: float) -> str:
        self.calls += 1
        raise AssertionError("LLM should not be called during default targeted evaluation")


def split_labels(value: str | None) -> list[str]:
    if not value:
        return []
    return [label.strip() for label in value.split(",") if label.strip()]


def join_labels(labels: list[str]) -> str:
    return ", ".join(labels) if labels else "-"


def parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    raise ValueError(f"Invalid boolean value: {value!r}")


def load_expected(path: Path) -> dict[str, dict[str, Any]]:
    expected: dict[str, dict[str, Any]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            column_name = row["column_name"]
            expected[column_name] = {
                "expected_data_classification": row["expected_data_classification"],
                "expected_data_category": row["expected_data_category"],
                "expected_sub_labels": split_labels(row.get("expected_sub_labels")),
                "expected_needs_human_review": parse_bool(row["expected_needs_human_review"]),
                "rationale": row["rationale"],
            }
    return expected


def detect(df: pd.DataFrame) -> tuple[list[dict[str, Any]], int]:
    llm = CountingLLM()
    # Intentionally no DetectionConfig override: this evaluates the detector's default configuration.
    results = detect_dataframe_pii(df, llm_client=llm)
    return [asdict(result) for result in results], llm.calls


def detect_dataset_worker(csv_path: str, queue: Any) -> None:
    try:
        df = pd.read_csv(csv_path)
        results, llm_calls = detect(df)
        queue.put({"ok": True, "results": results, "llm_calls": llm_calls})
    except Exception as exc:
        queue.put({"ok": False, "error": f"{type(exc).__name__}: {exc}"})


def detect_with_timeout(csv_path: Path, timeout_seconds: float) -> tuple[list[dict[str, Any]] | None, int, str | None]:
    context = mp.get_context("spawn")
    queue = context.Queue()
    process = context.Process(target=detect_dataset_worker, args=(str(csv_path), queue))
    process.start()
    process.join(timeout_seconds)
    if process.is_alive():
        process.terminate()
        process.join(10)
        return None, 0, f"default detector run timed out after {timeout_seconds:g} seconds"
    if queue.empty():
        return None, 0, f"default detector process exited with code {process.exitcode} without returning results"
    payload = queue.get()
    if not payload["ok"]:
        return None, 0, payload["error"]
    return payload["results"], int(payload["llm_calls"]), None


def compare(result: dict[str, Any], expected: dict[str, Any]) -> list[str]:
    mismatches: list[str] = []
    if result["data_classification"] != expected["expected_data_classification"]:
        mismatches.append("data_classification")
    if result["data_category"] != expected["expected_data_category"]:
        mismatches.append("data_category")
    if set(result["sub_labels"]) != set(expected["expected_sub_labels"]):
        mismatches.append("sub_labels")
    if result["needs_human_review"] != expected["expected_needs_human_review"]:
        mismatches.append("needs_human_review")
    return mismatches


def row_for(dataset_name: str, result: dict[str, Any], expected: dict[str, Any]) -> dict[str, Any]:
    mismatches = compare(result, expected)
    return {
        "dataset_name": dataset_name,
        "column_name": result["column_name"],
        "expected_classification": expected["expected_data_classification"],
        "expected_category": expected["expected_data_category"],
        "expected_sub_labels": join_labels(expected["expected_sub_labels"]),
        "expected_review": str(expected["expected_needs_human_review"]),
        "detected_pii_category": result["pii_category"],
        "detected_pii_sub_labels": join_labels(result["pii_sub_labels"]),
        "detected_data_classification": result["data_classification"],
        "detected_data_category": result["data_category"],
        "detected_sub_labels": join_labels(result["sub_labels"]),
        "detected_review": str(result["needs_human_review"]),
        "llm_review_status": result["llm_review_status"],
        "reason": result["reason"],
        "result": "PASS" if not mismatches else "FAIL: " + ", ".join(mismatches),
        "mismatches": mismatches,
        "rationale": expected["rationale"],
    }


def error_row_for(dataset_name: str, column_name: str, expected: dict[str, Any], error: str) -> dict[str, Any]:
    return {
        "dataset_name": dataset_name,
        "column_name": column_name,
        "expected_classification": expected["expected_data_classification"],
        "expected_category": expected["expected_data_category"],
        "expected_sub_labels": join_labels(expected["expected_sub_labels"]),
        "expected_review": str(expected["expected_needs_human_review"]),
        "detected_pii_category": "detector_error",
        "detected_pii_sub_labels": "-",
        "detected_data_classification": "detector_error",
        "detected_data_category": "detector_error",
        "detected_sub_labels": "-",
        "detected_review": "unknown",
        "llm_review_status": "not_available",
        "reason": error,
        "result": "FAIL: detector_error",
        "mismatches": ["detector_error"],
        "rationale": expected["rationale"],
    }


def validate_expected_columns(dataset_name: str, df: pd.DataFrame, expected: dict[str, dict[str, Any]]) -> None:
    columns = set(df.columns)
    expected_columns = set(expected)
    missing_expected = columns - expected_columns
    extra_expected = expected_columns - columns
    if missing_expected or extra_expected:
        raise ValueError(
            f"{dataset_name} expected-label map mismatch; "
            f"missing expected labels for {sorted(missing_expected)}; "
            f"extra expected labels for {sorted(extra_expected)}"
        )


def classify_quality(rows: list[dict[str, Any]]) -> dict[str, list[str]]:
    false_positives: list[str] = []
    false_negatives: list[str] = []
    overconfident: list[str] = []
    review_heavy: list[str] = []
    discussion: list[str] = []
    unexpected_review: list[str] = []

    for row in rows:
        label = f"{row['dataset_name']}.{row['column_name']}"
        expected_class = row["expected_classification"]
        detected_class = row["detected_data_classification"]
        failed = row["result"].startswith("FAIL")
        if detected_class == "detector_error":
            if failed:
                discussion.append(label)
            continue
        expected_review = row["expected_review"] == "True"
        detected_review = row["detected_review"] == "True"

        if detected_review:
            review_heavy.append(label)
        if expected_class in NON_SENSITIVE_CLASSES and detected_class in SENSITIVE_CLASSES:
            false_positives.append(label)
        if expected_class in SENSITIVE_CLASSES and detected_class in NON_SENSITIVE_CLASSES:
            false_negatives.append(label)
        if expected_review and not detected_review:
            overconfident.append(label)
        if not expected_review and detected_review:
            unexpected_review.append(label)
        if failed or label in false_positives or label in false_negatives or label in overconfident:
            discussion.append(label)

    return {
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "overconfident": overconfident,
        "review_heavy": review_heavy,
        "unexpected_review": unexpected_review,
        "discussion": sorted(set(discussion)),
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


def list_or_none(values: list[str]) -> str:
    return ", ".join(values) if values else "none"


def build_report(timeout_seconds: float | None = None) -> str:
    all_rows: list[dict[str, Any]] = []
    dataset_summaries: list[str] = []
    detector_errors: list[str] = []
    total_llm_calls = 0

    for dataset_name, csv_name, expected_name in DATASETS:
        csv_path = EVAL_DIR / csv_name
        expected_path = EVAL_DIR / expected_name
        df = pd.read_csv(csv_path)
        expected = load_expected(expected_path)
        validate_expected_columns(dataset_name, df, expected)

        if timeout_seconds is not None and timeout_seconds > 0:
            results, llm_calls, detector_error = detect_with_timeout(csv_path, timeout_seconds)
        else:
            try:
                results, llm_calls = detect(df)
                detector_error = None
            except Exception as exc:  # Keep the failure visible in the markdown report.
                results = None
                llm_calls = 0
                detector_error = f"{type(exc).__name__}: {exc}"

        if detector_error is not None or results is None:
            error = detector_error or "detector did not return results"
            detector_errors.append(f"{dataset_name}: {error}")
            dataset_summaries.append(
                f"- {dataset_name}: {df.shape[0]} rows x {df.shape[1]} columns; detector run failed: {error}"
            )
            all_rows.extend(error_row_for(dataset_name, column, expected[column], error) for column in df.columns)
            continue

        total_llm_calls += llm_calls
        by_column = {result["column_name"]: result for result in results}
        dataset_rows = [row_for(dataset_name, by_column[column], expected[column]) for column in df.columns]
        all_rows.extend(dataset_rows)
        passed = sum(1 for row in dataset_rows if row["result"] == "PASS")
        dataset_summaries.append(
            f"- {dataset_name}: {df.shape[0]} rows x {df.shape[1]} columns; "
            f"LLM calls: {llm_calls}; passed {passed}/{len(dataset_rows)}"
        )

    quality = classify_quality(all_rows)
    passed = sum(1 for row in all_rows if row["result"] == "PASS")
    failed = len(all_rows) - passed
    detector_error_count = sum(1 for row in all_rows if row["detected_data_classification"] == "detector_error")

    sections = [
        "# Targeted Dataset Evaluation Report",
        "",
        "## Summary",
        "",
        f"- Total columns tested: {len(all_rows)}",
        f"- Passed: {passed}",
        f"- Failed: {failed}",
        f"- Detector execution errors: {detector_error_count}",
        f"- Per-dataset detector timeout: {timeout_seconds:g} seconds" if timeout_seconds else "- Per-dataset detector timeout: none",
        f"- LLM calls with default config: {total_llm_calls}",
        f"- False positives: {len(quality['false_positives'])} ({list_or_none(quality['false_positives'])})",
        f"- False negatives: {len(quality['false_negatives'])} ({list_or_none(quality['false_negatives'])})",
        f"- Overconfident classifications: {len(quality['overconfident'])} ({list_or_none(quality['overconfident'])})",
        f"- Review-heavy columns: {len(quality['review_heavy'])} ({list_or_none(quality['review_heavy'])})",
        f"- Unexpected review flags: {len(quality['unexpected_review'])} ({list_or_none(quality['unexpected_review'])})",
        f"- Columns to discuss before tuning: {list_or_none(quality['discussion'])}",
        "",
        "## Dataset Runs",
        "",
        *dataset_summaries,
        "",
    ]

    if detector_errors:
        sections.extend(
            [
                "## Detector Run Failures",
                "",
                *[f"- {error}" for error in detector_errors],
                "",
            ]
        )

    sections.extend(
        [
            "## Column Results",
            "",
            markdown_table(
                all_rows,
                [
                    "dataset_name",
                    "column_name",
                    "expected_classification",
                    "expected_category",
                    "expected_sub_labels",
                    "expected_review",
                    "detected_pii_category",
                    "detected_pii_sub_labels",
                    "detected_data_classification",
                    "detected_data_category",
                    "detected_sub_labels",
                    "detected_review",
                    "llm_review_status",
                    "reason",
                    "result",
                ],
            ),
            "",
            "## Expected Label Rationales",
            "",
            markdown_table(
                all_rows,
                ["dataset_name", "column_name", "expected_classification", "expected_category", "expected_sub_labels", "expected_review", "rationale"],
            ),
            "",
        ]
    )
    return "\n".join(sections)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate targeted PII detector stress-test datasets.")
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    parser.add_argument(
        "--detector-timeout-seconds",
        type=float,
        default=None,
        help="Optional per-dataset timeout for the default detector run. Timed-out datasets are reported as failures.",
    )
    args = parser.parse_args()

    report = build_report(timeout_seconds=args.detector_timeout_seconds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
