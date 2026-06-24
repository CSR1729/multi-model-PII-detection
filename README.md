# Multi-Model PII Detection

Column-level PII detection for `pandas.DataFrame` inputs. The package combines
structured validators, required ML detectors, deterministic column context, and
an optional OpenAI-compatible LLM reviewer for ambiguous columns.

```python
import pandas as pd

from multi_model_pii_detection import DetectionConfig, detect_dataframe_pii

df = pd.DataFrame({"email": ["alice@example.com", "bob@example.org"]})
results = detect_dataframe_pii(df)
```

## Production Defaults

`detect_dataframe_pii(df)` is deterministic by default except for the required
local ML detectors. LLM review is disabled unless explicitly enabled through
`DetectionConfig.llm_enabled=True`.

Legacy fields remain available:

- `pii_category`
- `pii_sub_labels`
- `needs_human_review`
- `reason`

Canonical additive fields are also returned:

- `data_classification`: `pii`, `sensitive_non_pii`, `business_identifier`, or `non_sensitive`
- `data_category`: broader canonical category
- `sub_labels`: canonical labels
- `llm_review_status`: audit status for optional LLM review
- `llm_review_reason`: concise audit reason with no raw sample values

## LLM Review

LLM review is optional and only runs for ambiguous deterministic PII evidence.
Sensitive secrets are never sent for LLM review.

```python
config = DetectionConfig(
    llm_enabled=True,
    llm_base_url="https://llm.example/v1",
    llm_model="review-model",
    llm_api_key_env="PII_DETECTION_LLM_API_KEY",
)
results = detect_dataframe_pii(df, config=config)
```

Required LLM configuration when review is enabled and needed:

- `llm_base_url`
- `llm_model`
- either `llm_api_key` or an environment variable named by `llm_api_key_env`

LLM audit statuses:

- `not_requested`: review decision was not evaluated or a future policy did not request review
- `skipped_disabled`: LLM review is disabled
- `skipped_not_ambiguous`: deterministic result is not ambiguous PII
- `skipped_sensitive_secret`: sensitive secret evidence was present and not sent to the LLM
- `completed`: LLM review completed using masked samples
- `failed_fallback`: LLM review failed and the deterministic result was returned

Before any LLM call, samples are aggressively masked. Emails, phone numbers,
addresses, dates, URLs, IPs, coordinates, SSNs, Aadhaar, PAN, GSTIN, IFSC, UPI,
API keys, tokens, passwords, auth headers, private keys, and simple person-name
shapes are replaced with placeholders.

For trusted local LLM deployments, masking can be disabled explicitly:

```python
config = DetectionConfig(llm_enabled=True, mask_llm_samples=False)
```

Local deployments can also opt in to reviewing columns with sensitive-secret
evidence:

```python
config = DetectionConfig(
    llm_enabled=True,
    mask_llm_samples=False,
    allow_sensitive_secret_llm_review=True,
)
```

## Regional Validators

Use `enabled_regions` to control region-specific detection:

```python
config = DetectionConfig(enabled_regions=("US", "EU", "IN"))
```

Supported regional examples include US SSN/routing, EU IBAN/VAT-style patterns,
and India Aadhaar, PAN, GSTIN, IFSC, and UPI/VPA. Masking remains region
independent so sensitive-looking values are still redacted before LLM review.

## Taxonomy

- `pii`: direct identifiers, quasi-identifiers, financial identifiers,
  government identifiers, contact information, location, and applicable
  health/biometric categories.
- `sensitive_non_pii`: API keys, tokens, passwords, secrets, auth credentials,
  and private keys.
- `business_identifier`: order IDs, product IDs, transaction IDs, invoice IDs,
  internal account IDs, SKUs, tickets, and product names where not personally
  identifying.
- `non_sensitive`: amounts, scores, counts, statuses, operational dates, and
  clean non-sensitive text.

## Example Outputs

| column | pii_category | pii_sub_labels | data_classification | data_category | review |
| --- | --- | --- | --- | --- | --- |
| `email` | `contact_pii` | `["email"]` | `pii` | `contact_information` | `False` |
| `account_id` | `non_pii` | `[]` | `business_identifier` | `business_identifier` | usually `False` |
| `api_secret` | `non_pii` | `[]` | `sensitive_non_pii` | `sensitive_secret` | `False` |
| `product_name` | `non_pii` | `[]` | `business_identifier` | `business_identifier` | `False` |
| `order_total` | `non_pii` | `[]` | `non_sensitive` | `metric_non_sensitive` | `False` |
| sparse `credit_card_number` | `financial_pii` | `["credit_card_number"]` | `pii` | `financial_identifier` | `True` |

Reasons include matched evidence coverage, context classification, conflicts
such as business/metric suppression, and sparse/ambiguous review requirements.
They intentionally do not include raw sample values.

## Table Classification

Table classification is an additive layer on top of the existing column detector.
The column detector is unchanged: call `detect_dataframe_pii(df)` first, then pass
the resulting `ColumnPIIResult` objects to `classify_table`.

```python
from multi_model_pii_detection import classify_table, detect_dataframe_pii

column_results = detect_dataframe_pii(df)
table_result = classify_table(
    column_results,
    table_name="telecom_subscriber",
    domain_hint="telecom",
)
```

The deterministic rules are authoritative. The classifier uses column
`data_category` and `sub_labels` values, combination-risk rules, weighted
archetype detection, and additive controls. It never needs raw dataframe values.

Classification levels:

- `public_table`: allowed model value, but not emitted by deterministic v1
- `internal_table`: no detected sensitive categories
- `business_confidential_table`: business identifiers without PII
- `pii_restricted_table`: ordinary PII, health, location, contact, direct,
  quasi, digital, financial, or government categories
- `highly_restricted_table`: secrets or dangerous combinations such as
  financial/government identifiers with direct/contact PII

Risk scoring starts from the highest column `data_category` severity, adds a
density bonus for three or more risky columns, and adds a review penalty for
review-required columns. Combination risks can raise the final classification
but never lower it.

Required controls are additive. Examples include `rbac`,
`mask_direct_identifiers`, `encrypt_at_rest`, `encrypt_in_transit`,
`audit_access`, `audit_all_access`, `retention_policy`, `secret_scanning`,
`credential_rotation_review`, `dlp_alerts`, `manual_review`, and
`block_raw_export_to_external_llms`.

Optional SLM review is bounded: it may enrich explanations, suggest an
archetype, raise confidence, add controls, or upgrade classification. It cannot
downgrade deterministic classification, remove deterministic controls, override
hard secret/government/financial/health rules, or receive raw PII values.

Optional RAG policy context is policy memory only. It receives safe summaries,
can add policy IDs, explanation text, and controls, and cannot decide or lower
the final classification.

## ML Model Cache

Production runtime loads:

- `HikmaAI/hikmaai-distilbert-pii` through Hugging Face Transformers
- `urchade/gliner_medium-v2.1` through GLiNER

Model detector instances are cached in process by model names and reused across
columns and repeated `detect_dataframe_pii` calls. Injecting `ml_detector` in
`DetectionConfig` bypasses required model loading and the cache.

For tests or development:

```python
from multi_model_pii_detection.ml import clear_model_cache, model_cache_stats

clear_model_cache()
print(model_cache_stats())
```

The cache is process-local and has no eviction policy.
