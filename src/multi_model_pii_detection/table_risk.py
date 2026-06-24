from __future__ import annotations

from dataclasses import dataclass

from .table_column_signals import TableColumnSignal
from .table_models import TableClassification, max_table_classification


CATEGORY_SEVERITY: dict[str, int] = {
    "sensitive_secret": 100,
    "government_identifier": 90,
    "health_information": 88,
    "financial_identifier": 85,
    "location": 80,
    "direct_identifier": 70,
    "contact_information": 65,
    "quasi_identifier": 55,
    "digital_identifier": 45,
    "business_identifier": 30,
    "metric_non_sensitive": 5,
    "non_sensitive": 0,
}
RISKY_MIN_SEVERITY = 30


@dataclass(frozen=True)
class TableRiskAssessment:
    max_category_severity: int
    risky_column_count: int
    review_required_count: int
    density_bonus: int
    review_penalty: int
    risk_score: int
    score_classification: TableClassification
    deterministic_min_classification: TableClassification
    deterministic_min_reasons: list[str]
    classification_reasons: list[str]
    review_required: bool


def assess_table_risk(signals: list[TableColumnSignal]) -> TableRiskAssessment:
    categories = {signal.data_category for signal in signals}
    max_severity = max((CATEGORY_SEVERITY.get(signal.data_category, 0) for signal in signals), default=0)
    risky_count = sum(1 for signal in signals if CATEGORY_SEVERITY.get(signal.data_category, 0) >= RISKY_MIN_SEVERITY)
    review_count = sum(1 for signal in signals if signal.needs_human_review)
    density_bonus = 10 if risky_count >= 3 else 0
    review_penalty = 15 if review_count >= 3 else 10 if review_count else 0
    risk_score = _clamp_score(max_severity + density_bonus + review_penalty)
    score_classification = classification_from_score(risk_score)
    deterministic_min, min_reasons = deterministic_minimum_for_signals(signals)
    classification_reasons = [
        f"max data category severity is {max_severity}",
        f"risk score {risk_score} maps to {score_classification}",
    ]
    if density_bonus:
        classification_reasons.append(f"density bonus applied for {risky_count} risky columns")
    if review_penalty:
        classification_reasons.append(f"review penalty applied for {review_count} review-required columns")
    if categories:
        classification_reasons.append("observed data categories: " + ", ".join(sorted(categories)))

    return TableRiskAssessment(
        max_category_severity=max_severity,
        risky_column_count=risky_count,
        review_required_count=review_count,
        density_bonus=density_bonus,
        review_penalty=review_penalty,
        risk_score=risk_score,
        score_classification=score_classification,
        deterministic_min_classification=deterministic_min,
        deterministic_min_reasons=min_reasons,
        classification_reasons=classification_reasons,
        review_required=review_count > 0,
    )


def deterministic_minimum_for_signals(signals: list[TableColumnSignal]) -> tuple[TableClassification, list[str]]:
    categories = {signal.data_category for signal in signals}
    data_classes = {signal.data_classification for signal in signals}
    labels = {label for signal in signals for label in (*signal.pii_sub_labels, *signal.sub_labels)}
    minimum: TableClassification = "internal_table"
    reasons = ["internal_table is the default minimum for table classification"]

    has_business = "business_identifier" in categories or "business_identifier" in data_classes
    has_sensitive_secret = "sensitive_secret" in categories or "sensitive_non_pii" in data_classes
    has_pii = "pii" in data_classes or bool(
        categories
        & {
            "government_identifier",
            "health_information",
            "financial_identifier",
            "location",
            "direct_identifier",
            "contact_information",
            "quasi_identifier",
            "digital_identifier",
        }
    )
    has_direct_or_contact = bool(categories & {"direct_identifier", "contact_information"})
    has_financial = "financial_identifier" in categories
    has_government = "government_identifier" in categories
    has_health = "health_information" in categories

    if has_business and not has_pii and not has_sensitive_secret:
        minimum = max_table_classification(minimum, "business_confidential_table")
        reasons.append("business identifiers require business_confidential_table")
    if has_pii:
        minimum = max_table_classification(minimum, "pii_restricted_table")
        reasons.append("PII categories require pii_restricted_table")
    if has_health:
        minimum = max_table_classification(minimum, "pii_restricted_table")
        reasons.append("health information requires at least pii_restricted_table")
    if has_sensitive_secret:
        minimum = max_table_classification(minimum, "highly_restricted_table")
        reasons.append("sensitive secrets force highly_restricted_table")
    if has_financial and has_direct_or_contact:
        minimum = max_table_classification(minimum, "highly_restricted_table")
        reasons.append("financial identifiers combined with direct/contact PII force highly_restricted_table")
    if has_government and has_direct_or_contact:
        minimum = max_table_classification(minimum, "highly_restricted_table")
        reasons.append("government identifiers combined with direct/contact PII force highly_restricted_table")
    if has_health and (has_direct_or_contact or has_government):
        minimum = max_table_classification(minimum, "highly_restricted_table")
        reasons.append("health information combined with direct/contact/government identifiers forces highly_restricted_table")
    if "credit_card_number" in labels:
        minimum = max_table_classification(minimum, "pii_restricted_table")
        reasons.append("payment card labels require PII restriction")

    return minimum, reasons


def classification_from_score(score: int | float) -> TableClassification:
    if score >= 90:
        return "highly_restricted_table"
    if score >= 60:
        return "pii_restricted_table"
    if score >= 25:
        return "business_confidential_table"
    return "internal_table"


def minimum_score_for_classification(classification: TableClassification) -> int:
    if classification == "highly_restricted_table":
        return 90
    if classification == "pii_restricted_table":
        return 60
    if classification == "business_confidential_table":
        return 25
    return 0


def _clamp_score(score: int) -> int:
    return max(0, min(100, score))
