from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import asdict, replace
from typing import Any

from .models import (
    ColumnContext,
    ColumnPIIResult,
    ConsolidatedEvidence,
    DetectionConfig,
    LLMReviewStatus,
    RuntimeDependencyError,
)
from .taxonomy import (
    ALLOWED_CATEGORIES,
    ALLOWED_DATA_CATEGORIES,
    CANONICAL_TAXONOMY,
    LABEL_TO_CATEGORY,
    LABEL_TO_DATA_CLASSIFICATION,
    PII_TAXONOMY,
    category_for_label,
    data_category_for_label,
    data_classification_for_label,
    sort_labels,
)


SYSTEM_PROMPT = """
You are a strict column-level data classification reviewer.

Your job is not to freely classify data from scratch.
Your job is to review deterministic evidence and return a safe, schema-valid JSON decision.

Use only the canonical taxonomy in this prompt and in the user payload.
Do not invent data_classification values.
Do not invent data_category values.
Do not invent sub_labels.
If uncertain, keep needs_human_review=true.

Allowed data_classification values:
1. "pii"
2. "sensitive_non_pii"
3. "business_identifier"
4. "non_sensitive"

Allowed data_category values:
- "contact_information"
- "direct_identifier"
- "government_identifier"
- "financial_identifier"
- "digital_identifier"
- "quasi_identifier"
- "health_information"
- "location"
- "sensitive_secret"
- "business_identifier"
- "metric_non_sensitive"
- "non_sensitive"

Allowed PII categories and labels:
- contact_pii:
  - email
  - phone
  - street_address
  - city
  - state_or_region
  - postal_code
- identity_pii:
  - person_name
  - date_of_birth
  - age
  - gender
  - nationality
  - place_of_birth
- government_id_pii:
  - social_security_number
  - national_insurance_number
  - tax_number
  - aadhaar_number
  - pan_number
  - gstin
  - passport_number
  - driver_license_number
  - national_id_number
  - voter_id
- financial_pii:
  - credit_card_number
  - bank_account_number
  - iban
  - swift_bic
  - routing_number
  - ifsc_code
  - upi_id
  - salary
  - transaction_reference
- health_pii:
  - medical_record_number
  - insurance_id
  - diagnosis
  - prescription
  - health_plan_beneficiary_number
- digital_pii:
  - username
  - password
  - ip_address
  - url
  - device_id
  - cookie_id
- location_pii:
  - geolocation_coordinates
  - precise_location
- organization_linked_pii:
  - customer_id
  - employee_id
  - patient_id
  - student_id

Allowed sensitive_non_pii sub_labels:
- api_key
- token
- password
- secret
- auth_header
- private_key
- connection_string

Allowed business_identifier sub_labels:
- account_id
- transaction_id
- invoice_id
- order_id
- product_id
- product_name
- plan_name
- sku
- ticket_id
- branch_code
- tower_id
- cell_id
- reference_id

Allowed non_sensitive sub_labels:
- amount
- balance
- score
- count
- rate
- metric
- status
- operational_date
- non_personal_date
- non_sensitive_text

Decision rules:

1. Secrets override everything.
If the column contains API keys, passwords, tokens, private keys, auth headers, connection strings, or other credentials, classify as:
data_classification = "sensitive_non_pii"
data_category = "sensitive_secret"
pii_category = "non_pii"
pii_sub_labels = []

2. Clear direct PII should remain PII.
Emails, phone numbers, names, dates of birth, addresses, government IDs, financial IDs, IP addresses, URLs, and device identifiers should be PII when evidence is strong.

3. Business identifiers are not automatically PII.
Columns such as account_id, transaction_id, order_id, invoice_id, product_id, plan_name, tower_id, cell_id, ticket_id, and reference_id are usually business_identifier unless there is strong and specific PII evidence.

4. Do not classify account_id as social_security_number only because values look like 9 digits.
If the column name is account_id/internal_account_id and evidence conflicts with business context, keep:
data_classification = "business_identifier"
data_category = "business_identifier"
sub_labels = ["account_id"]
needs_human_review = true
Only classify as social_security_number if the column name or context clearly indicates SSN, national_id, tax_id, or social_security_number.

5. Telecom identifier rules:
- msisdn is a phone/contact identifier.
- device_imei is a digital/device identifier.
- imsi is a telecom subscriber/device identifier; use digital_identifier with sub_label device_id unless a more specific allowed label exists.
- sim_iccid is a telecom SIM identifier; use digital_identifier with sub_label device_id unless a more specific allowed label exists.
- tower_id and cell_id are business/network identifiers, not personal PII by themselves.

6. Product and plan names are business identifiers.
Columns like product_name, plan_name, item_name, loan_product, and tariff_plan must not be classified as person_name or auth_header unless the values clearly contain real secrets.

7. Metrics are non-sensitive unless they contain identifiers.
Columns like transaction_amount, account_balance, monthly_charge, overage_charge, data_usage_gb, sms_count, dropped_call_rate, latency_ms, rsrp_dbm, and sinr_db should usually be:
data_classification = "non_sensitive"
data_category = "metric_non_sensitive"

8. Postal codes and regions alone are weak quasi-identifiers.
If zip_code, postal_code, state_region, city, or region appears alone, prefer non_sensitive with needs_human_review=true unless combined with address/person context.

9. Do not overrule deterministic evidence unless the reason is clear.
If deterministic evidence says the column is ambiguous, do not set needs_human_review=false unless the classification is clearly safe and strongly supported.

10. Never include raw PII, secrets, tokens, addresses, phone numbers, account numbers, or identifiers in the reason.
Use descriptions like "values match phone format" or "samples contain token-like strings".

Return JSON only. Do not use markdown.

Required JSON schema:
{
  "pii_category": "string",
  "pii_sub_labels": ["string"],
  "data_classification": "string",
  "data_category": "string",
  "sub_labels": ["string"],
  "needs_human_review": true,
  "reason": "string"
}

For non-PII classifications, always use:
pii_category = "non_pii"
pii_sub_labels = []

Example 1:
Column: account_id
Evidence: values look like SSN, but context is business_id.
Correct output:
{
  "pii_category": "non_pii",
  "pii_sub_labels": [],
  "data_classification": "business_identifier",
  "data_category": "business_identifier",
  "sub_labels": ["account_id"],
  "needs_human_review": true,
  "reason": "Business account identifier conflicts with SSN-like numeric pattern; review required."
}

Example 2:
Column: plan_name
Evidence: values are telecom plan names.
Correct output:
{
  "pii_category": "non_pii",
  "pii_sub_labels": [],
  "data_classification": "business_identifier",
  "data_category": "business_identifier",
  "sub_labels": ["plan_name"],
  "needs_human_review": false,
  "reason": "Column contains product or plan names, not personal identifiers."
}

Example 3:
Column: imsi
Evidence: 15-digit telecom subscriber identifiers.
Correct output:
{
  "pii_category": "digital_pii",
  "pii_sub_labels": ["device_id"],
  "data_classification": "pii",
  "data_category": "digital_identifier",
  "sub_labels": ["device_id"],
  "needs_human_review": false,
  "reason": "Column contains telecom subscriber or device identifiers."
}

Example 4:
Column: api_token
Evidence: token and secret validators matched.
Correct output:
{
  "pii_category": "non_pii",
  "pii_sub_labels": [],
  "data_classification": "sensitive_non_pii",
  "data_category": "sensitive_secret",
  "sub_labels": ["token", "secret"],
  "needs_human_review": false,
  "reason": "Column contains token-like sensitive credentials."
}

Example 5:
Column: transaction_amount
Evidence: numeric monetary values, amount context.
Correct output:
{
  "pii_category": "non_pii",
  "pii_sub_labels": [],
  "data_classification": "non_sensitive",
  "data_category": "metric_non_sensitive",
  "sub_labels": ["amount"],
  "needs_human_review": false,
  "reason": "Column contains monetary metric values."
}
""".strip()


class SimpleLLMClient:
    """Minimal OpenAI-compatible chat-completions client."""

    def __init__(self, api_key: str, base_url: str, model: str) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model

    def complete(self, messages: list[dict[str, str]], *, timeout: float) -> str:
        payload = json.dumps(
            {
                "model": self.model,
                "messages": messages,
                "temperature": 0,
                "response_format": {"type": "json_object"},
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            method="POST",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(f"LLM request failed: {exc}") from exc
        return str(body["choices"][0]["message"]["content"])


def default_llm_client(config: DetectionConfig) -> SimpleLLMClient:
    api_key = config.llm_api_key or os.environ.get(config.llm_api_key_env)
    missing = []
    if not config.llm_base_url:
        missing.append("llm_base_url")
    if not config.llm_model:
        missing.append("llm_model")
    if not api_key:
        missing.append("llm_api_key")
    if missing:
        fields = ", ".join(missing)
        raise RuntimeDependencyError(f"LLM review is enabled but missing configuration: {fields}")
    return SimpleLLMClient(
        api_key=api_key,
        base_url=config.llm_base_url,
        model=config.llm_model,
    )


def should_review_with_llm(evidence: ConsolidatedEvidence, config: DetectionConfig) -> bool:
    return llm_review_decision(evidence, config)[0]


def llm_review_decision(evidence: ConsolidatedEvidence, config: DetectionConfig) -> tuple[bool, LLMReviewStatus, str]:
    if not config.llm_enabled:
        return False, "skipped_disabled", "LLM review skipped because llm_enabled is false"
    contains_sensitive_secret = _contains_sensitive_secret(evidence)
    if contains_sensitive_secret and not config.allow_sensitive_secret_llm_review:
        return (
            False,
            "skipped_sensitive_secret",
            "LLM review skipped because sensitive secret evidence must not be sent to an LLM",
        )
    if config.llm_review_policy != "ambiguous_only":
        return False, "not_requested", "LLM review policy did not request review"
    if contains_sensitive_secret and evidence.data_classification == "sensitive_non_pii":
        return True, "not_requested", "LLM review requested for sensitive secret evidence"
    if not evidence.needs_human_review or evidence.data_classification != "pii":
        return (
            False,
            "skipped_not_ambiguous",
            "LLM review skipped because deterministic evidence is not ambiguous PII",
        )
    return True, "not_requested", "LLM review requested for ambiguous deterministic PII evidence"


def with_llm_audit(
    result: ColumnPIIResult,
    status: LLMReviewStatus,
    reason: str,
) -> ColumnPIIResult:
    return replace(result, llm_review_status=status, llm_review_reason=reason[:240])


def review_with_llm(
    *,
    llm_client: SimpleLLMClient,
    column_name: str,
    masked_samples: list[str],
    samples_are_masked: bool = True,
    evidence: ConsolidatedEvidence,
    context: ColumnContext,
    deterministic_result: ColumnPIIResult,
    config: DetectionConfig,
) -> ColumnPIIResult:
    messages = _build_messages(
        column_name,
        masked_samples,
        samples_are_masked,
        evidence,
        context,
        deterministic_result,
    )
    try:
        content = llm_client.complete(messages, timeout=config.llm_timeout_seconds)
        parsed = _parse_json_object(content)
        reviewed = _validate_llm_result(parsed, deterministic_result)
        sample_description = "masked samples" if samples_are_masked else "unmasked samples"
        return with_llm_audit(reviewed, "completed", f"LLM review completed using {sample_description}")
    except Exception:
        return with_llm_audit(
            deterministic_result,
            "failed_fallback",
            "LLM review failed; deterministic result returned",
        )


def _contains_sensitive_secret(evidence: ConsolidatedEvidence) -> bool:
    return any(
        data_classification_for_label(signal.sub_label) == "sensitive_non_pii"
        for signal in evidence.signals
    )


def _build_messages(
    column_name: str,
    samples: list[str],
    samples_are_masked: bool,
    evidence: ConsolidatedEvidence,
    context: ColumnContext,
    deterministic_result: ColumnPIIResult,
) -> list[dict[str, str]]:
    detector_outputs = [
        {
            "source": signal.source,
            "sub_label": signal.sub_label,
            "confidence": signal.confidence,
            "match_ratio": signal.match_ratio,
            "sample_count": signal.sample_count,
            "evidence_summary": signal.evidence_summary,
        }
        for signal in evidence.signals
    ]
    payload = {
        "column_name": column_name,
        "sample_values": samples,
        "samples_masked": samples_are_masked,
        "detector_outputs": detector_outputs,
        "context_classification": {
            "classification": context.classification,
            "confidence": context.confidence,
            "reasons": list(context.reasons),
        },
        "statistics": asdict(context.stats),
        "deterministic_result": asdict(deterministic_result),
        "allowed_taxonomy": PII_TAXONOMY,
        "allowed_canonical_taxonomy": CANONICAL_TAXONOMY,
        "output_schema": {
            "column_name": "string",
            "data_classification": "one of: pii, sensitive_non_pii, business_identifier, non_sensitive",
            "data_category": "one canonical data category for the selected data_classification",
            "sub_labels": "list of allowed canonical labels for the selected data_classification, or []",
            "pii_category": "one allowed PII taxonomy category when data_classification is pii, otherwise non_pii",
            "pii_sub_labels": "list of allowed PII labels when data_classification is pii, otherwise []",
            "needs_human_review": "boolean",
            "reason": "concise string with no raw PII values",
        },
    }
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(payload, sort_keys=True)},
    ]


def _parse_json_object(content: str) -> dict[str, Any]:
    text = content.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    if not text.startswith("{"):
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError("LLM response did not contain a JSON object")
        text = text[start : end + 1]
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("LLM response JSON must be an object")
    return parsed


def _validate_llm_result(parsed: dict[str, Any], fallback: ColumnPIIResult) -> ColumnPIIResult:
    if any(key in parsed for key in ("data_classification", "data_category", "sub_labels")):
        return _validate_canonical_llm_result(parsed, fallback)
    return _validate_legacy_pii_llm_result(parsed, fallback)


def _validate_legacy_pii_llm_result(parsed: dict[str, Any], fallback: ColumnPIIResult) -> ColumnPIIResult:
    category = parsed.get("pii_category")
    if category not in ALLOWED_CATEGORIES:
        raise ValueError("invalid category")
    labels_raw = parsed.get("pii_sub_labels", [])
    if not isinstance(labels_raw, list) or not all(isinstance(label, str) for label in labels_raw):
        raise ValueError("invalid labels")
    if category == "non_pii":
        labels: list[str] = []
        data_classification = "non_sensitive"
        data_category = "non_sensitive"
    else:
        labels = sort_labels(set(labels_raw))
        if not labels or any(LABEL_TO_CATEGORY.get(label) != category for label in labels):
            raise ValueError("sub-labels do not belong to selected category")
        data_classification = "pii"
        data_category = data_category_for_label(labels[0]) or category
    needs_review = parsed.get("needs_human_review")
    if not isinstance(needs_review, bool):
        raise ValueError("needs_human_review must be boolean")
    reason = parsed.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("reason must be a non-empty string")
    column_name = parsed.get("column_name", fallback.column_name)
    if not isinstance(column_name, str) or not column_name:
        column_name = fallback.column_name
    return ColumnPIIResult(
        column_name=column_name,
        pii_category=category,
        pii_sub_labels=labels,
        needs_human_review=needs_review,
        reason=reason.strip()[:500],
        data_classification=data_classification,
        data_category=data_category,
        sub_labels=list(labels),
    )


def _validate_canonical_llm_result(parsed: dict[str, Any], fallback: ColumnPIIResult) -> ColumnPIIResult:
    data_classification = parsed.get("data_classification")
    if data_classification not in CANONICAL_TAXONOMY:
        raise ValueError("invalid data_classification")
    data_category_raw = parsed.get("data_category")
    if not isinstance(data_category_raw, str) or data_category_raw not in ALLOWED_DATA_CATEGORIES:
        raise ValueError("invalid data_category")

    labels_raw = parsed.get("sub_labels", [])
    if not isinstance(labels_raw, list) or not all(isinstance(label, str) for label in labels_raw):
        raise ValueError("invalid sub_labels")
    labels = sort_labels(set(labels_raw))
    if any(LABEL_TO_DATA_CLASSIFICATION.get(label) != data_classification for label in labels):
        raise ValueError("sub_labels do not belong to selected data_classification")

    needs_review = parsed.get("needs_human_review")
    if not isinstance(needs_review, bool):
        raise ValueError("needs_human_review must be boolean")
    reason = parsed.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("reason must be a non-empty string")
    column_name = parsed.get("column_name", fallback.column_name)
    if not isinstance(column_name, str) or not column_name:
        column_name = fallback.column_name

    if data_classification == "pii":
        pii_sub_labels_raw = parsed.get("pii_sub_labels", labels)
        if not isinstance(pii_sub_labels_raw, list) or not all(isinstance(label, str) for label in pii_sub_labels_raw):
            raise ValueError("invalid pii_sub_labels")
        pii_sub_labels = sort_labels(set(pii_sub_labels_raw))
        if not pii_sub_labels or any(label not in LABEL_TO_CATEGORY for label in pii_sub_labels):
            raise ValueError("invalid PII sub-labels")
        category = parsed.get("pii_category") or category_for_label(pii_sub_labels[0])
        if category not in ALLOWED_CATEGORIES or category == "non_pii":
            raise ValueError("invalid PII category")
        if any(LABEL_TO_CATEGORY.get(label) != category for label in pii_sub_labels):
            raise ValueError("PII sub-labels do not belong to selected category")
        return ColumnPIIResult(
            column_name=column_name,
            pii_category=category,
            pii_sub_labels=pii_sub_labels,
            needs_human_review=needs_review,
            reason=reason.strip()[:500],
            data_classification="pii",
            data_category=data_category_raw,
            sub_labels=list(pii_sub_labels),
        )

    if labels and any(label in LABEL_TO_CATEGORY for label in labels):
        raise ValueError("non-PII classifications cannot include PII labels")

    return ColumnPIIResult(
        column_name=column_name,
        pii_category="non_pii",
        pii_sub_labels=[],
        needs_human_review=needs_review,
        reason=reason.strip()[:500],
        data_classification=data_classification,
        data_category=data_category_raw,
        sub_labels=labels,
    )
