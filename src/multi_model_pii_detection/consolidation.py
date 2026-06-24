from __future__ import annotations

from dataclasses import dataclass
from collections import defaultdict

from .models import ColumnContext, ColumnPIIResult, ConsolidatedEvidence, DataClassification, DetectionConfig, DetectorSignal
from .taxonomy import (
    LABEL_TO_DATA_CLASSIFICATION,
    category_for_label,
    data_category_for_label,
    data_classification_for_label,
    is_pii_label,
    sort_labels,
)


MODEL_SOURCES = {"hikmaai-distilbert-pii", "gliner_medium-v2.1"}
BUSINESS_PROTECTED_LABELS = {
    "bank_account_number",
    "customer_id",
    "employee_id",
    "health_plan_beneficiary_number",
    "insurance_id",
    "medical_record_number",
    "national_id_number",
    "patient_id",
    "student_id",
    "tax_number",
    "transaction_reference",
}
CLASS_PRIORITY = {
    "sensitive_non_pii": 3,
    "pii": 2,
    "business_identifier": 1,
    "non_sensitive": 0,
}
VERIFIED_VALIDATOR_LABELS = {
    "aadhaar_number",
    "credit_card_number",
    "gstin",
    "iban",
    "ifsc_code",
    "pan_number",
    "routing_number",
}
STRICT_VALIDATOR_LABELS = {
    "email",
    "geolocation_coordinates",
    "ip_address",
    "national_insurance_number",
    "social_security_number",
    "swift_bic",
    "upi_id",
    "url",
}
CONTEXTUAL_PII_LABELS = {
    "age",
    "bank_account_number",
    "city",
    "cookie_id",
    "customer_id",
    "date_of_birth",
    "device_id",
    "driver_license_number",
    "employee_id",
    "gender",
    "health_plan_beneficiary_number",
    "insurance_id",
    "medical_record_number",
    "national_id_number",
    "passport_number",
    "patient_id",
    "person_name",
    "phone",
    "postal_code",
    "salary",
    "state_or_region",
    "street_address",
    "student_id",
    "tax_number",
    "transaction_reference",
    "voter_id",
}
PERSON_LINKED_ID_LABELS = {"customer_id", "employee_id", "patient_id", "student_id"}
GENERIC_ID_LABELS = BUSINESS_PROTECTED_LABELS | {
    "driver_license_number",
    "passport_number",
    "social_security_number",
    "voter_id",
}
BUSINESS_CONTEXT_SUPPRESSED_LABELS = GENERIC_ID_LABELS | {"person_name", "phone"}
AMOUNT_CONTEXT_SUPPRESSED_LABELS = GENERIC_ID_LABELS | {
    "account_id",
    "invoice_id",
    "order_id",
    "phone",
    "product_id",
    "product_name",
    "sku",
    "ticket_id",
    "transaction_id",
}
SELECT_SCORE = 20.0
CONFIRMED_SCORE = 25.0
AMBIGUOUS_SCORE = 5.0
DEFAULT_REVIEW_THRESHOLD = 0.60
SMALL_SAMPLE_SIZE = 30
LABEL_REVIEW_THRESHOLDS = {
    "email": 0.20,
    "social_security_number": 0.20,
    "national_insurance_number": 0.20,
    "pan_number": 0.20,
    "aadhaar_number": 0.20,
    "gstin": 0.20,
    "iban": 0.20,
    "credit_card_number": 0.20,
    "routing_number": 0.20,
    "ifsc_code": 0.20,
    "upi_id": 0.20,
    "phone": 0.80,
    "person_name": 0.80,
    "street_address": 0.50,
    "customer_id": 0.80,
    "employee_id": 0.80,
    "patient_id": 0.80,
    "student_id": 0.80,
    "national_id_number": 0.80,
}
HIGH_COVERAGE_CONTEXT_FREE_LABELS = {"phone", "street_address"}
GENERIC_CONTEXT_CLASSES = {"code", "status"}


@dataclass(frozen=True)
class LabelScore:
    score: float
    reliability: str
    strongest_ratio: float
    confirmed: bool
    ambiguous: bool
    suppressed: bool = False


def consolidate_evidence(
    column_name: str,
    signals: list[DetectorSignal],
    context: ColumnContext,
    config: DetectionConfig,
) -> ConsolidatedEvidence:
    by_label: dict[str, list[DetectorSignal]] = defaultdict(list)
    for signal in signals:
        if signal.sub_label in LABEL_TO_DATA_CLASSIFICATION:
            by_label[signal.sub_label].append(signal)

    if not by_label:
        return _non_sensitive_evidence(
            column_name,
            signals,
            context,
            needs_human_review=False,
            reason=f"no reliable PII or sensitive evidence; context classified as {context.classification}",
        )

    label_scores: dict[str, LabelScore] = {}
    conflicts: list[str] = []

    for label, label_signals in by_label.items():
        label_scores[label] = _score_label(label, label_signals, context)

    selected = {label for label, score in label_scores.items() if score.score >= SELECT_SCORE and not score.suppressed}
    confirmed = {label for label, score in label_scores.items() if score.confirmed and not score.suppressed}
    ambiguous = {
        label
        for label, score in label_scores.items()
        if score.ambiguous or score.suppressed
    }

    suppressed_labels = {label for label, score in label_scores.items() if score.suppressed}
    if suppressed_labels:
        conflicts.extend(_conflict_reasons(suppressed_labels, context))

    if not selected:
        return _non_sensitive_evidence(
            column_name,
            signals,
            context,
            needs_human_review=bool(ambiguous or conflicts),
            reason=_reason_for_non_pii(context, ambiguous, conflicts, by_label),
            ambiguous_labels=tuple(sort_labels(ambiguous)),
            conflicts=tuple(conflicts),
        )

    selected_class = _selected_classification(selected, by_label, label_scores)
    labels_for_class = sort_labels(
        {label for label in selected if data_classification_for_label(label) == selected_class}
    )

    if selected_class == "pii":
        pii_category, selected_labels = _selected_pii_category(labels_for_class, by_label, label_scores)
        data_category = data_category_for_label(selected_labels[0]) or pii_category
        pii_sub_labels = selected_labels
    else:
        pii_category = "non_pii"
        pii_sub_labels = []
        if selected_class == "sensitive_non_pii":
            selected_labels = sort_labels(set(labels_for_class) | ({"url"} if "url" in selected else set()))
            data_category = "sensitive_secret"
        else:
            selected_labels = labels_for_class
            data_category = data_category_for_label(selected_labels[0]) or selected_class

    sparse_free_text = (
        context.classification == "free_text"
        and any(label_scores[label].strongest_ratio < config.min_strong_match_ratio for label in selected)
    )
    ambiguous_selected = selected & ambiguous
    sparse_pii_review = (
        selected_class == "pii"
        and any(
            _label_requires_review(label, label_scores[label], context, config)
            for label in labels_for_class
        )
    )
    non_business_ambiguity = any(
        data_classification_for_label(label) != "business_identifier" for label in ambiguous_selected
    )
    needs_review = bool(conflicts or sparse_free_text or sparse_pii_review or non_business_ambiguity)
    if selected_class == "sensitive_non_pii":
        needs_review = False
    if selected_class == "business_identifier" and not conflicts:
        needs_review = False

    reason = _reason_for_detection(
        selected_labels,
        by_label,
        context,
        needs_review,
        conflicts,
        sparse_free_text,
        sparse_pii_review,
    )

    return ConsolidatedEvidence(
        column_name=column_name,
        pii_category=pii_category,
        pii_sub_labels=pii_sub_labels,
        needs_human_review=needs_review,
        reason=reason,
        data_classification=selected_class,
        data_category=data_category,
        sub_labels=selected_labels,
        signals=tuple(signals),
        context=context,
        ambiguous_labels=tuple(sort_labels(ambiguous)),
        conflicts=tuple(conflicts),
    )


def evidence_to_result(evidence: ConsolidatedEvidence) -> ColumnPIIResult:
    return ColumnPIIResult(
        column_name=evidence.column_name,
        pii_category=evidence.pii_category,
        pii_sub_labels=list(evidence.pii_sub_labels),
        needs_human_review=evidence.needs_human_review,
        reason=evidence.reason,
        data_classification=evidence.data_classification,
        data_category=evidence.data_category,
        sub_labels=list(evidence.sub_labels),
    )


def _non_sensitive_evidence(
    column_name: str,
    signals: list[DetectorSignal],
    context: ColumnContext,
    *,
    needs_human_review: bool,
    reason: str,
    ambiguous_labels: tuple[str, ...] = (),
    conflicts: tuple[str, ...] = (),
) -> ConsolidatedEvidence:
    data_classification = "business_identifier" if context.classification == "business_id" else "non_sensitive"
    data_category = (
        "business_identifier"
        if data_classification == "business_identifier"
        else "metric_non_sensitive"
        if context.classification in {"amount", "metric"}
        else "non_sensitive"
    )
    return ConsolidatedEvidence(
        column_name=column_name,
        pii_category="non_pii",
        pii_sub_labels=[],
        needs_human_review=needs_human_review,
        reason=reason,
        data_classification=data_classification,
        data_category=data_category,
        sub_labels=[],
        signals=tuple(signals),
        context=context,
        ambiguous_labels=ambiguous_labels,
        conflicts=conflicts,
    )


def _score_label(label: str, signals: list[DetectorSignal], context: ColumnContext) -> LabelScore:
    if _is_suppressed_by_context(label, signals, context):
        return LabelScore(
            score=0.0,
            reliability="context_conflict",
            strongest_ratio=max(signal.match_ratio for signal in signals),
            confirmed=False,
            ambiguous=True,
            suppressed=True,
        )

    label_class = data_classification_for_label(label)
    strongest_ratio = max(signal.match_ratio for signal in signals)
    model_sources = {signal.source for signal in signals if signal.source in MODEL_SOURCES}
    model_agreement = len(model_sources) >= 2
    validator_signals = [signal for signal in signals if signal.source == "validator"]
    strong_validator = any(signal.confidence == "strong" for signal in validator_signals)
    weak_validator = any(signal.confidence == "weak" for signal in validator_signals)
    context_support = _context_supports_label(label, context)

    if label_class == "sensitive_non_pii" and validator_signals:
        score = 100.0 + (strongest_ratio * 10.0)
        return LabelScore(score, "sensitive_secret", strongest_ratio, True, False)

    if strong_validator and label in VERIFIED_VALIDATOR_LABELS:
        score = 70.0 + (strongest_ratio * 20.0)
        return LabelScore(score, "verified_validator", strongest_ratio, True, False)

    if strong_validator and (label in STRICT_VALIDATOR_LABELS or context_support):
        score = 45.0 + (strongest_ratio * 15.0)
        return LabelScore(score, "strict_validator", strongest_ratio, True, False)

    if model_agreement:
        score = 30.0 + (strongest_ratio * 10.0)
        return LabelScore(score, "model_agreement", strongest_ratio, True, False)

    if weak_validator and context_support:
        score = 25.0 + (strongest_ratio * 10.0)
        return LabelScore(score, "contextual_validator", strongest_ratio, score >= CONFIRMED_SCORE, False)

    if weak_validator and label in HIGH_COVERAGE_CONTEXT_FREE_LABELS and strongest_ratio >= LABEL_REVIEW_THRESHOLDS[label]:
        score = 24.0 + (strongest_ratio * 8.0)
        return LabelScore(score, "high_coverage_validator", strongest_ratio, score >= CONFIRMED_SCORE, False)

    if strong_validator:
        score = 22.0 + (strongest_ratio * 8.0)
        return LabelScore(score, "strict_validator_without_context", strongest_ratio, score >= CONFIRMED_SCORE, score < CONFIRMED_SCORE)

    if any(signal.source in MODEL_SOURCES for signal in signals):
        score = 6.0 + (strongest_ratio * 6.0)
        return LabelScore(score, "model_only", strongest_ratio, False, score >= AMBIGUOUS_SCORE)

    if weak_validator:
        score = 6.0 + (strongest_ratio * 6.0)
        return LabelScore(score, "weak_validator", strongest_ratio, False, score >= AMBIGUOUS_SCORE)

    return LabelScore(0.0, "unknown", strongest_ratio, False, False)


def _context_supports_label(label: str, context: ColumnContext) -> bool:
    label_class = data_classification_for_label(label)
    if label_class == "sensitive_non_pii":
        return True
    if context.classification == "pii_like":
        return label_class == "pii"
    if context.classification == "business_id":
        return label_class == "business_identifier"
    if context.classification in {"amount", "metric"}:
        return label in {"salary"}
    if context.classification == "free_text":
        return label_class in {"pii", "sensitive_non_pii"}
    if context.classification == "date":
        return label in {"date_of_birth"} and any(
            token in " ".join(context.reasons).lower()
            for token in ("birth", "personal")
        )
    if context.classification == "code":
        return label_class in {"business_identifier", "sensitive_non_pii"}
    return False


def _is_suppressed_by_context(label: str, signals: list[DetectorSignal], context: ColumnContext) -> bool:
    if data_classification_for_label(label) == "sensitive_non_pii":
        return False
    if context.classification == "business_id":
        if label == "person_name":
            return True
        if label == "phone":
            return True
        if label in BUSINESS_CONTEXT_SUPPRESSED_LABELS and not _has_business_context_override(label, signals):
            return True
    if context.classification in {"amount", "metric"}:
        if label == "phone" and _has_high_coverage_validator(label, signals):
            return False
        if label in AMOUNT_CONTEXT_SUPPRESSED_LABELS:
            return True
        if data_classification_for_label(label) == "business_identifier":
            return True
    return False


def _has_business_context_override(label: str, signals: list[DetectorSignal]) -> bool:
    if label in VERIFIED_VALIDATOR_LABELS - {"aadhaar_number", "pan_number", "gstin", "ifsc_code"}:
        return any(signal.source == "validator" and signal.confidence == "strong" for signal in signals)
    return False


def _has_high_coverage_validator(label: str, signals: list[DetectorSignal]) -> bool:
    return any(
        signal.source == "validator"
        and signal.sub_label == label
        and signal.match_ratio >= LABEL_REVIEW_THRESHOLDS.get(label, DEFAULT_REVIEW_THRESHOLD)
        for signal in signals
    )


def _conflict_reasons(labels: set[str], context: ColumnContext) -> list[str]:
    if not labels:
        return []
    if context.classification == "business_id":
        return ["business identifier context conflicts with generic PII-like evidence"]
    if context.classification in {"amount", "metric"}:
        return ["amount/metric context conflicts with generic identifier evidence"]
    return ["context conflicts with weak PII-like evidence"]


def _selected_classification(
    selected: set[str],
    by_label: dict[str, list[DetectorSignal]],
    label_scores: dict[str, LabelScore],
) -> DataClassification:
    scores: dict[str, float] = defaultdict(float)
    for label in selected:
        label_class = data_classification_for_label(label) or "non_sensitive"
        scores[label_class] += _label_score(by_label[label], label_scores[label])
    return max(scores.items(), key=lambda item: (item[1], CLASS_PRIORITY.get(item[0], 0)))[0]  # type: ignore[return-value]


def _selected_pii_category(
    labels: list[str],
    by_label: dict[str, list[DetectorSignal]],
    label_scores: dict[str, LabelScore],
) -> tuple[str, list[str]]:
    category_scores: dict[str, float] = defaultdict(float)
    for label in labels:
        if not is_pii_label(label):
            continue
        category = category_for_label(label)
        if category:
            category_scores[category] += _label_score(by_label[label], label_scores[label])
    pii_category = max(category_scores.items(), key=lambda item: item[1])[0]
    labels_in_category = sort_labels(
        {label for label in labels if category_for_label(label) == pii_category}
    )
    return pii_category, labels_in_category


def _label_score(signals: list[DetectorSignal], score: LabelScore) -> float:
    return score.score


def _review_threshold(label: str, config: DetectionConfig) -> float:
    fallback = config.min_strong_match_ratio or DEFAULT_REVIEW_THRESHOLD
    return LABEL_REVIEW_THRESHOLDS.get(label, fallback)


def _label_requires_review(
    label: str,
    score: LabelScore,
    context: ColumnContext,
    config: DetectionConfig,
) -> bool:
    if score.reliability == "model_agreement":
        return False
    if label == "credit_card_number":
        return _credit_card_requires_review(score, context, config)
    return score.strongest_ratio < _review_threshold(label, config)


def _credit_card_requires_review(score: LabelScore, context: ColumnContext, config: DetectionConfig) -> bool:
    sample_size = context.stats.non_null_count
    review_threshold = _review_threshold("credit_card_number", config)
    if score.strongest_ratio < review_threshold:
        return True
    if sample_size < SMALL_SAMPLE_SIZE and score.strongest_ratio < config.min_strong_match_ratio:
        return True
    return context.classification in GENERIC_CONTEXT_CLASSES and score.strongest_ratio <= review_threshold


def _reason_for_non_pii(
    context: ColumnContext,
    ambiguous: set[str],
    conflicts: list[str],
    by_label: dict[str, list[DetectorSignal]] | None = None,
) -> str:
    evidence = _evidence_summaries(sort_labels(ambiguous), by_label or {})
    if conflicts:
        suffix = f"; evidence: {evidence}" if evidence else ""
        return f"treated as non_pii because {conflicts[0]}{suffix}; context classified as {context.classification}"
    if ambiguous:
        return f"only ambiguous evidence: {evidence}; context classified as {context.classification}"
    return f"no reliable PII or sensitive evidence; context classified as {context.classification}"


def _evidence_summaries(labels: list[str], by_label: dict[str, list[DetectorSignal]]) -> str:
    summaries: list[str] = []
    for label in labels[:3]:
        signals = by_label.get(label, [])
        if not signals:
            summaries.append(label)
            continue
        best = max(signals, key=lambda signal: (signal.confidence == "strong", signal.match_ratio))
        summaries.append(f"{label}: {best.evidence_summary}")
    return "; ".join(summaries)


def _reason_for_detection(
    labels: list[str],
    by_label: dict[str, list[DetectorSignal]],
    context: ColumnContext,
    needs_review: bool,
    conflicts: list[str],
    sparse_free_text: bool,
    sparse_pii_review: bool,
) -> str:
    summaries: list[str] = []
    for label in labels[:3]:
        best = max(by_label[label], key=lambda signal: (signal.confidence == "strong", signal.match_ratio))
        summaries.append(f"{label}: {best.evidence_summary}")
    reason = "; ".join(summaries)
    reason += f"; context classified as {context.classification}"
    if sparse_free_text:
        reason += "; sparse free-text evidence requires review"
    if sparse_pii_review:
        reason += "; sparse or small-sample PII evidence requires review"
    if conflicts:
        reason += f"; conflict: {conflicts[0]}"
    if needs_review and not (sparse_free_text or sparse_pii_review or conflicts):
        reason += "; ambiguous or single-source evidence requires review"
    return reason
