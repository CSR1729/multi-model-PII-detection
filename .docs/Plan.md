# Multi-Model PII Detection and Table Classification

## 1. Short Problem Statement

This project identifies sensitive information in tabular datasets and assigns both column-level and table-level classifications. It is designed for `pandas.DataFrame` inputs where each column may contain personally identifiable information (PII), sensitive non-PII secrets, business identifiers, metrics, operational values, or non-sensitive data.

The core problem is that column names and values alone are often ambiguous. For example, an `account_id` column may look like a government identifier, a `name` column may refer to a product instead of a person, and a free-text column may contain sparse PII. The project reduces these errors by combining deterministic validators, data profiling, column context, required ML detectors, evidence consolidation, and optional bounded LLM review.

At the table level, the project uses the column results to classify the sensitivity of the whole table and recommend controls such as masking, encryption, audit logging, DLP alerts, and manual review.

## 2. Process of Column-Level Detection

Column-level detection starts in `detect_dataframe_pii(df)` inside `src/multi_model_pii_detection/api.py`.

### Libraries Used

The column-level pipeline uses:

- `pandas` for dataframe input validation and column iteration.
- `re` for regular-expression validators, tokenization, masking, and pattern matching.
- `ipaddress` for validating IP address candidates.
- `statistics.mean` for column profiling statistics.
- `torch` as a required runtime dependency for local ML models.
- `transformers` for the Hugging Face token-classification pipeline.
- `gliner` for the GLiNER named-entity detector.
- `urllib.request` and `urllib.error` for the OpenAI-compatible LLM HTTP client.
- Standard Python dataclasses and typing utilities for structured results.

### Detection Flow

1. Input validation:
   - `detect_dataframe_pii(df)` requires a `pandas.DataFrame`.
   - If `DetectionConfig` is not supplied, default configuration is used.
   - If no custom `ml_detector` is injected, the required ML detectors are loaded through `get_required_model_detectors(config)`.

2. Sampling and normalization:
   - Each dataframe column is converted to a list of values.
   - `normalize_values(...)` removes null or empty values and limits the number of sampled values.
   - The default sampling strategy is systematic sampling, controlled by `DetectionConfig.max_sample_values` and `DetectionConfig.sampling_strategy`.

3. Data profiling:
   - `compute_column_stats(...)` in `context.py` calculates profile statistics for the column.
   - The profile includes total count, non-null count, null ratio, unique ratio, average length, max length, numeric ratio, alpha ratio, and common shape signatures.
   - These stats help distinguish metrics, IDs, status-like fields, free text, and PII-like fields.

4. Column context classification:
   - `classify_column_context(...)` uses column-name tokens and profile statistics.
   - It classifies context into categories such as `pii_like`, `business_id`, `metric`, `date`, `code`, `status`, `amount`, or `free_text`.
   - This context is used later to suppress weak false positives, such as treating product names as business identifiers instead of person names.

5. Structured validators:
   - `run_structured_validators(...)` applies deterministic rules from `validators.py`.
   - Validators detect examples such as email, phone, SSN, IBAN, SWIFT/BIC, credit cards, IP addresses, URLs, coordinates, Aadhaar, PAN, GSTIN, IFSC, UPI, tax numbers, addresses, dates of birth, names, health identifiers, credentials, and business identifiers.
   - Some validators are global, while others are controlled by `DetectionConfig.enabled_regions`, such as `US`, `EU`, and `IN`.
   - Validator output is represented as `DetectorSignal` objects with source, sub-label, confidence, match ratio, sample count, and evidence summary.

6. ML model detection:
   - The required ML detector class is `RequiredModelDetectors` in `ml.py`.
   - It loads `HikmaAI/hikmaai-distilbert-pii` through Hugging Face Transformers.
   - It also loads `urchade/gliner_medium-v2.1` through GLiNER.
   - Model outputs are mapped into the repository's canonical taxonomy, then converted into `DetectorSignal` objects.
   - Loaded model detector instances are cached in process by model name to avoid repeated loading.

7. Evidence consolidation:
   - `consolidate_evidence(...)` combines validator signals, ML signals, and column context.
   - It scores labels based on validator strength, ML agreement, match coverage, and context support.
   - It can suppress weak evidence when context conflicts with the detected label, such as amount-like or business-ID columns that resemble generic identifiers.
   - It produces canonical column classifications:
     - `pii`
     - `sensitive_non_pii`
     - `business_identifier`
     - `non_sensitive`
   - The final column result is returned as `ColumnPIIResult`.

8. Masking:
   - Before any LLM call, `_llm_samples(...)` prepares samples.
   - By default, `masked_samples(...)` replaces sensitive-looking values with placeholders such as `<EMAIL>`, `<PHONE>`, `<SSN>`, `<AADHAAR>`, `<PAN>`, `<TOKEN>`, `<PRIVATE_KEY>`, and `<PERSON_NAME>`.
   - Masking is enabled by default through `DetectionConfig.mask_llm_samples=True`.

### LLM Inclusion at Column Level

LLM review is optional and disabled by default. It is enabled with `DetectionConfig.llm_enabled=True`.

The LLM flow is implemented in `llm.py`:

- `llm_review_decision(...)` decides whether review is needed.
- The default policy is `ambiguous_only`.
- Sensitive secrets are not sent to the LLM unless `allow_sensitive_secret_llm_review=True`.
- `SimpleLLMClient` calls an OpenAI-compatible `/chat/completions` endpoint.
- The LLM receives masked samples, deterministic evidence, detector summaries, column context, profiling statistics, and the allowed taxonomy.
- The LLM must return schema-valid JSON.
- If the LLM fails or returns invalid output, the deterministic result is retained with a fallback audit status.

The LLM is a reviewer, not the primary classifier. It can help resolve ambiguous deterministic PII evidence, but the deterministic result remains the fallback and safety boundary.

## 3. Process of Table-Level Detection

Table-level detection starts in `classify_table(...)` inside `src/multi_model_pii_detection/table_classification.py`.

The table classifier does not inspect raw dataframe values. It consumes the column-level `ColumnPIIResult` objects produced by `detect_dataframe_pii(df)`.

### Libraries Used

The table-level pipeline uses:

- Standard Python dataclasses and typing utilities for table result models.
- `re` for table-name, domain-hint, and column-name tokenization.
- `json` for optional table LLM request and response handling.
- The same OpenAI-compatible client interface when table-level LLM review is enabled.
- Internal modules for table signals, risk scoring, archetype detection, combination-risk detection, controls, optional LLM review, and optional policy RAG.

### Detection Flow

1. Convert column results into table signals:
   - `signals_from_column_results(...)` converts each `ColumnPIIResult` into a `TableColumnSignal`.
   - Signals include column name, data classification, data category, PII category, sub-labels, sensitive sub-labels, human-review flag, and LLM review status.

2. Assess table risk:
   - `assess_table_risk(...)` in `table_risk.py` calculates the highest data-category severity across all columns.
   - It also counts risky columns and review-required columns.
   - A density bonus is added when several risky columns exist.
   - A review penalty is added when columns require human review.
   - The score maps to a table classification.

3. Apply deterministic minimum classification:
   - `deterministic_minimum_for_signals(...)` enforces minimum classifications based on observed categories.
   - Business identifiers without PII require at least `business_confidential_table`.
   - PII categories require at least `pii_restricted_table`.
   - Sensitive secrets force `highly_restricted_table`.
   - Dangerous combinations, such as financial identifiers with direct or contact PII, can also force `highly_restricted_table`.

4. Detect table archetype:
   - `detect_table_archetype(...)` in `table_archetypes.py` compares table names, domain hints, column names, labels, and data categories against weighted archetype profiles.
   - Supported archetypes include customer master, account master, transaction fact, payment card table, auth secret store, telecom subscriber profile, healthcare patient record, product reference, support ticket table, application log, and unknown mixed table.
   - If archetype confidence is weak or mixed, review is required.

5. Detect combination risks:
   - `detect_combination_risks(...)` in `table_combinations.py` identifies cross-column risk patterns.
   - Examples include sensitive secrets, financial identifiers with direct/contact PII, government identifiers with direct/contact PII, customer identifiers with transaction history, telecom subscriber/device risks, free-text PII review, many review-required columns, and business identifier conflicts with sparse PII.
   - Combination risks can raise the final table classification but cannot lower it.

6. Select final classification:
   - `classify_table(...)` combines score-based classification, deterministic minimum classification, and combination-risk minimum classification.
   - The final value is the highest-risk classification among those candidates.

7. Add required controls:
   - `required_controls_for_table(...)` in `table_controls.py` adds controls based on classification, categories, combination risks, and archetype.
   - Representative controls include:
     - `rbac`
     - `strict_rbac`
     - `mask_direct_identifiers`
     - `encrypt_at_rest`
     - `encrypt_in_transit`
     - `audit_access`
     - `audit_all_access`
     - `retention_policy`
     - `access_approval_for_raw_data`
     - `secret_scanning`
     - `credential_rotation_review`
     - `dlp_alerts`
     - `manual_review`
     - `block_raw_export_to_external_llms`

8. Return table result:
   - The final output is `TableClassificationResult`.
   - It includes table name, final classification, deterministic minimum classification, confidence, risk score, archetype, review flag, classification reasons, combination risks, required controls, control reasons, LLM review status, and policy context IDs.

### Table Classification Levels

The table classifier supports these classification levels:

- `public_table`
- `internal_table`
- `business_confidential_table`
- `pii_restricted_table`
- `highly_restricted_table`

The deterministic v1 behavior generally emits `internal_table`, `business_confidential_table`, `pii_restricted_table`, or `highly_restricted_table`, depending on the column signals and risk combinations.

### LLM Inclusion at Table Level

Table-level LLM review is optional and controlled by `classify_table(..., use_llm=True, llm_client=...)`.

The table LLM review is implemented in `table_llm_review.py`:

- The LLM receives only a safe table summary.
- Raw dataframe values are not sent.
- The payload includes table name, domain hint, deterministic classification, risk score, archetype, review flag, combination risks, required controls, and column signal summaries.
- The LLM may improve explanations, suggest an archetype, raise confidence, add controls, or upgrade classification.
- The LLM must not downgrade the deterministic classification.
- The LLM must not remove deterministic controls.
- If the LLM fails, returns invalid JSON, attempts a downgrade, or removes controls, the deterministic result is retained with an audit status.

The table pipeline also supports optional policy RAG through `apply_policy_context(...)` in `table_policy_rag.py`. Policy RAG receives a safe policy query and may add policy IDs, explanation text, and controls. It does not directly decide or lower the final classification.

## 4. Conclusion

The project uses a deterministic-first, multi-model design for PII detection. At the column level, it combines data profiling, context classification, structured validators, required ML models, evidence consolidation, masking, and optional LLM review. This makes the detector more robust than a single regex, model, or prompt-based approach.

At the table level, it builds on trusted column results instead of re-reading raw values. It evaluates severity, density, deterministic minimum requirements, archetypes, and cross-column combination risks to classify the entire table and recommend controls.

LLM usage is intentionally bounded. Column-level LLM review is optional, usually limited to ambiguous PII, and uses masked samples by default. Table-level LLM review receives only safe summaries and cannot downgrade deterministic decisions or remove required controls. This keeps the system auditable while still allowing LLMs to improve explanations and help with ambiguous cases.

Overall, the pipeline supports both detection and governance: it identifies sensitive columns, classifies whole tables, explains why decisions were made, and recommends practical controls for handling sensitive data.
