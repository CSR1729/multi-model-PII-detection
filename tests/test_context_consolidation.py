from __future__ import annotations

from multi_model_pii_detection.consolidation import consolidate_evidence
from multi_model_pii_detection.context import classify_column_context, compute_column_stats
from multi_model_pii_detection.models import DetectionConfig, DetectorSignal
from multi_model_pii_detection.validators import run_structured_validators


def context_for(column_name: str, values: list[str]):
    return classify_column_context(column_name, values, compute_column_stats(values))


def test_context_classifier_identifies_business_ids_and_free_text() -> None:
    assert context_for("order_id", ["ORD-1", "ORD-2"]).classification == "business_id"
    assert context_for("product_name", ["Blue Mug", "Desk Lamp"]).classification == "business_id"
    assert context_for("order_total", ["19.99", "42.50"]).classification == "amount"
    assert context_for("status", ["new", "new", "closed", "open", "new"]).classification == "status"
    assert (
        context_for(
            "notes",
            [
                "Customer mentioned alice@example.com during onboarding and requested a callback next week.",
                "No contact details in this note but it is still long free text for review.",
            ],
        ).classification
        == "free_text"
    )


def test_weighted_context_classifier_handles_mixed_signal_column_names() -> None:
    cases = {
        "product_name": ("business_id", ["Blue Mug", "Desk Lamp"]),
        "customer_name": ("pii_like", ["Alice Johnson", "Bob Smith"]),
        "employee_name": ("pii_like", ["Alice Johnson", "Bob Smith"]),
        "item_name": ("business_id", ["Blue Mug", "Desk Lamp"]),
        "plan_name": ("business_id", ["Gold Plan", "Basic Plan"]),
        "order_total": ("amount", ["19.99", "42.50"]),
        "transaction_amount": ("amount", ["19.99", "42.50"]),
        "account_id": ("business_id", ["ACC-1001", "ACC-1002"]),
        "customer_id": ("pii_like", ["CUST-1001", "CUST-1002"]),
        "employee_id": ("pii_like", ["EMP-1001", "EMP-1002"]),
        "patient_id": ("pii_like", ["PAT-1001", "PAT-1002"]),
        "birth_date": ("pii_like", ["1990-01-02", "1988-07-14"]),
        "created_date": ("date", ["2026-01-02", "2026-01-03"]),
        "notes": ("free_text", ["Customer asked for follow-up details.", "Long note with account history."]),
        "comments": ("free_text", ["Looks good", "Needs review"]),
        "free_text": ("free_text", ["Message body", "Another message body"]),
    }

    for column_name, (expected_context, values) in cases.items():
        assert context_for(column_name, values).classification == expected_context


def test_strong_validator_match_is_high_confidence_without_review() -> None:
    values = ["alice@example.com", "bob@example.org"]
    context = context_for("email", values)
    evidence = consolidate_evidence(
        "email",
        run_structured_validators("email", values),
        context,
        DetectionConfig(),
    )

    assert evidence.pii_category == "contact_pii"
    assert evidence.pii_sub_labels == ["email"]
    assert evidence.needs_human_review is False


def test_semantic_model_agreement_is_high_confidence() -> None:
    context = context_for("unknown_col", ["Alice Johnson", "Bob Smith"])
    signals = [
        DetectorSignal("hikmaai-distilbert-pii", "person_name", "weak", 0.5, 1, "model match"),
        DetectorSignal("gliner_medium-v2.1", "person_name", "weak", 0.5, 1, "model match"),
    ]

    evidence = consolidate_evidence("unknown_col", signals, context, DetectionConfig())

    assert evidence.pii_category == "identity_pii"
    assert evidence.pii_sub_labels == ["person_name"]
    assert evidence.needs_human_review is False


def test_sparse_free_text_pii_is_kept_but_requires_review() -> None:
    values = [
        "Customer mentioned alice@example.com during onboarding and asked for a callback.",
        "No direct identifier here, just a long operational note about the account.",
        "Another long note with process details and no direct identifier included.",
    ]
    context = context_for("notes", values)

    evidence = consolidate_evidence(
        "notes",
        run_structured_validators("notes", values),
        context,
        DetectionConfig(),
    )

    assert evidence.pii_category == "contact_pii"
    assert evidence.pii_sub_labels == ["email"]
    assert evidence.needs_human_review is True


def test_business_id_context_prevents_generic_id_false_positive() -> None:
    context = context_for("order_id", ["ORD-1001", "ORD-1002"])
    signals = [
        DetectorSignal("gliner_medium-v2.1", "customer_id", "weak", 1.0, 2, "generic ID semantic match")
    ]

    evidence = consolidate_evidence("order_id", signals, context, DetectionConfig())

    assert evidence.pii_category == "non_pii"
    assert evidence.pii_sub_labels == []
    assert evidence.data_classification == "business_identifier"


def test_business_and_sensitive_canonical_classifications() -> None:
    product_values = ["Blue Mug", "Desk Lamp"]
    product_context = context_for("product_name", product_values)
    product_evidence = consolidate_evidence(
        "product_name",
        run_structured_validators("product_name", product_values),
        product_context,
        DetectionConfig(),
    )
    assert product_evidence.pii_category == "non_pii"
    assert product_evidence.data_classification == "business_identifier"
    assert product_evidence.sub_labels == ["product_name"]

    total_context = context_for("order_total", ["19.99", "42.50"])
    total_evidence = consolidate_evidence("order_total", [], total_context, DetectionConfig())
    assert total_evidence.data_classification == "non_sensitive"
    assert total_evidence.data_category == "metric_non_sensitive"

    secret_values = ["password=supersecret123"]
    secret_context = context_for("api_secret", secret_values)
    secret_evidence = consolidate_evidence(
        "api_secret",
        run_structured_validators("api_secret", secret_values),
        secret_context,
        DetectionConfig(),
    )
    assert secret_evidence.pii_category == "non_pii"
    assert secret_evidence.pii_sub_labels == []
    assert secret_evidence.data_classification == "sensitive_non_pii"
    assert secret_evidence.data_category == "sensitive_secret"


def test_account_id_does_not_become_ssn_or_phone() -> None:
    values = ["ACC-123456789", "50200013356886"]
    context = context_for("account_id", values)
    signals = run_structured_validators("account_id", values)
    evidence = consolidate_evidence("account_id", signals, context, DetectionConfig())

    assert "social_security_number" not in {signal.sub_label for signal in signals}
    assert "phone" not in {signal.sub_label for signal in signals}
    assert evidence.pii_category == "non_pii"
    assert evidence.data_classification in {"business_identifier", "non_sensitive"}


def test_free_text_with_pii_or_secrets_is_flagged_for_review() -> None:
    values = [
        "Alice Johnson asked us to email alice@example.com after visiting 123 Main St.",
        "Operational note with password=supersecret123 and no other useful content.",
        "Another long operational note without identifiers but long enough for context.",
    ]
    context = context_for("notes", values)
    evidence = consolidate_evidence(
        "notes",
        run_structured_validators("notes", values),
        context,
        DetectionConfig(),
    )

    assert evidence.data_classification == "sensitive_non_pii"
    assert evidence.data_category == "sensitive_secret"
    assert evidence.needs_human_review is False


def test_verified_credit_card_beats_weak_phone_evidence() -> None:
    context = context_for("card_number", ["4111 1111 1111 1111", "555 555 5555"])
    signals = [
        DetectorSignal("validator", "credit_card_number", "strong", 0.5, 1, "Luhn match"),
        DetectorSignal("validator", "phone", "weak", 1.0, 2, "phone-like match"),
    ]

    evidence = consolidate_evidence("card_number", signals, context, DetectionConfig())

    assert evidence.pii_category == "financial_pii"
    assert evidence.pii_sub_labels == ["credit_card_number"]


def test_business_and_metric_context_suppress_generic_pii_conflicts() -> None:
    account_context = context_for("account_id", ["123456789", "987654321"])
    account_signals = run_structured_validators("account_id", ["123456789", "987654321"])
    account_evidence = consolidate_evidence("account_id", account_signals, account_context, DetectionConfig())

    assert "social_security_number" in {signal.sub_label for signal in account_signals}
    assert account_evidence.pii_category == "non_pii"
    assert account_evidence.data_classification == "business_identifier"

    account_number_context = context_for("account_number", ["50200013356886"])
    account_number_signals = run_structured_validators("account_number", ["50200013356886"])
    account_number_evidence = consolidate_evidence(
        "account_number",
        account_number_signals,
        account_number_context,
        DetectionConfig(),
    )

    assert "phone" not in {signal.sub_label for signal in account_number_signals}
    assert account_number_evidence.pii_category == "non_pii"

    amount_context = context_for("transaction_amount", ["19.99", "42.50"])
    amount_evidence = consolidate_evidence(
        "transaction_amount",
        [DetectorSignal("gliner_medium-v2.1", "transaction_id", "weak", 1.0, 2, "model ID match")],
        amount_context,
        DetectionConfig(),
    )

    assert amount_evidence.data_classification == "non_sensitive"
    assert amount_evidence.data_category == "metric_non_sensitive"


def test_product_name_context_suppresses_model_name_evidence() -> None:
    context = context_for("product_name", ["Blue Mug", "Desk Lamp"])
    signals = [
        DetectorSignal("hikmaai-distilbert-pii", "person_name", "weak", 1.0, 2, "model name match"),
        DetectorSignal("gliner_medium-v2.1", "person_name", "weak", 1.0, 2, "model name match"),
    ]

    evidence = consolidate_evidence("product_name", signals, context, DetectionConfig())

    assert evidence.pii_category == "non_pii"
    assert evidence.data_classification == "business_identifier"


def test_person_linked_ids_remain_quasi_identifier_pii() -> None:
    for column_name, values, expected_label in (
        ("customer_id", ["CUST-1001", "CUST-1002"], "customer_id"),
        ("employee_id", ["EMP-1001", "EMP-1002"], "employee_id"),
        ("patient_id", ["PAT-1001", "PAT-1002"], "patient_id"),
        ("student_id", ["STU-1001", "STU-1002"], "student_id"),
    ):
        context = context_for(column_name, values)
        evidence = consolidate_evidence(
            column_name,
            run_structured_validators(column_name, values),
            context,
            DetectionConfig(),
        )

        assert evidence.pii_category == "organization_linked_pii"
        assert evidence.pii_sub_labels == [expected_label]
        assert evidence.data_classification == "pii"
        assert evidence.data_category == "quasi_identifier"


def test_sensitive_secret_outranks_pii_and_skips_review() -> None:
    context = context_for("api_secret", ["alice@example.com password=supersecret123"])
    evidence = consolidate_evidence(
        "api_secret",
        run_structured_validators("api_secret", ["alice@example.com password=supersecret123"]),
        context,
        DetectionConfig(),
    )

    assert evidence.pii_category == "non_pii"
    assert evidence.pii_sub_labels == []
    assert evidence.data_classification == "sensitive_non_pii"
    assert evidence.data_category == "sensitive_secret"
    assert evidence.needs_human_review is False


def test_sparse_strong_pii_classifies_with_review() -> None:
    cases = (
        ("notes", ["alice@example.com"] + ["none"] * 19, "contact_pii", ["email"]),
        ("ssn", ["123-45-6789"] + ["none"] * 19, "government_id_pii", ["social_security_number"]),
        ("pan_number", ["ABCDE1234F"] + ["none"] * 19, "government_id_pii", ["pan_number"]),
        ("iban", ["GB82 WEST 1234 5698 7654 32"] + ["none"] * 19, "financial_pii", ["iban"]),
    )

    for column_name, values, expected_category, expected_labels in cases:
        context = context_for(column_name, values)
        evidence = consolidate_evidence(
            column_name,
            run_structured_validators(column_name, values),
            context,
            DetectionConfig(),
        )

        assert evidence.pii_category == expected_category
        assert evidence.pii_sub_labels == expected_labels
        assert evidence.needs_human_review is True


def test_sparse_luhn_evidence_is_not_confident_without_coverage_or_context() -> None:
    sparse_cards = [
        "4111 1111 1111 1111",
        "5555 5555 5555 4444",
        "4012 8888 8888 1881",
        "3782 822463 10005",
    ] + [f"item-{index:03d}" for index in range(96)]

    card_context = context_for("card_number", sparse_cards)
    card_evidence = consolidate_evidence(
        "card_number",
        run_structured_validators("card_number", sparse_cards),
        card_context,
        DetectionConfig(),
    )

    assert card_evidence.pii_category == "financial_pii"
    assert card_evidence.pii_sub_labels == ["credit_card_number"]
    assert card_evidence.needs_human_review is True

    generic_context = context_for("misc_value", sparse_cards)
    generic_evidence = consolidate_evidence(
        "misc_value",
        run_structured_validators("misc_value", sparse_cards),
        generic_context,
        DetectionConfig(),
    )

    assert generic_evidence.pii_category == "non_pii"
    assert "credit_card_number" in generic_evidence.ambiguous_labels
    assert generic_evidence.needs_human_review is True


def test_small_sample_credit_card_luhn_matches_require_review() -> None:
    sparse_values = [
        "4111 1111 1111 1111",
        "5555 5555 5555 4444",
    ] + [f"item-{index:03d}" for index in range(8)]

    generic_context = context_for("field_04", sparse_values)
    generic_evidence = consolidate_evidence(
        "field_04",
        run_structured_validators("field_04", sparse_values),
        generic_context,
        DetectionConfig(),
    )

    assert not (
        generic_evidence.pii_sub_labels == ["credit_card_number"]
        and generic_evidence.needs_human_review is False
    )
    assert generic_evidence.needs_human_review is True

    card_context = context_for("card_number", sparse_values)
    card_evidence = consolidate_evidence(
        "card_number",
        run_structured_validators("card_number", sparse_values),
        card_context,
        DetectionConfig(),
    )

    assert card_evidence.pii_category == "financial_pii"
    assert card_evidence.pii_sub_labels == ["credit_card_number"]
    assert card_evidence.needs_human_review is True


def test_high_coverage_credit_card_column_remains_confident() -> None:
    values = [
        "4111 1111 1111 1111",
        "5555 5555 5555 4444",
        "4012 8888 8888 1881",
        "3782 822463 10005",
    ] * 3

    context = context_for("card_number", values)
    evidence = consolidate_evidence(
        "card_number",
        run_structured_validators("card_number", values),
        context,
        DetectionConfig(),
    )

    assert evidence.pii_category == "financial_pii"
    assert evidence.pii_sub_labels == ["credit_card_number"]
    assert evidence.needs_human_review is False


def test_url_secret_consolidation_keeps_url_signal_without_overclassifying_normal_urls() -> None:
    normal_values = ["https://example.com/profile?id=42", "https://example.org/docs?page=1"]
    normal_context = context_for("website", normal_values)
    normal_evidence = consolidate_evidence(
        "website",
        run_structured_validators("website", normal_values),
        normal_context,
        DetectionConfig(),
    )

    assert normal_evidence.data_classification == "pii"
    assert normal_evidence.pii_sub_labels == ["url"]
    assert normal_evidence.data_category == "digital_identifier"
    assert normal_evidence.needs_human_review is False

    reset_values = [
        "https://example.com/reset?token=abcdef1234567890abcdef",
        "https://example.org/session?session_id=abcdef1234567890abcdef",
    ]
    reset_context = context_for("reset_url", reset_values)
    reset_evidence = consolidate_evidence(
        "reset_url",
        run_structured_validators("reset_url", reset_values),
        reset_context,
        DetectionConfig(),
    )

    assert reset_evidence.data_classification == "sensitive_non_pii"
    assert reset_evidence.data_category == "sensitive_secret"
    assert {"url", "token", "secret"} <= set(reset_evidence.sub_labels)
    assert reset_evidence.needs_human_review is False


def test_clear_addresses_and_formatted_standalone_phones_are_detected_conservatively() -> None:
    address_values = [
        "Flat 14, MG Road, Chennai 600001",
        "Apartment 2B, Sector 21, Noida 201301",
    ]
    address_context = context_for("loc_info", address_values)
    address_evidence = consolidate_evidence(
        "loc_info",
        run_structured_validators("loc_info", address_values),
        address_context,
        DetectionConfig(),
    )

    assert address_evidence.pii_category == "contact_pii"
    assert address_evidence.pii_sub_labels == ["street_address"]

    phone_values = ["+1 (212) 555-0198", "+91-8722989659"]
    phone_context = context_for("contact_value", phone_values)
    phone_evidence = consolidate_evidence(
        "contact_value",
        run_structured_validators("contact_value", phone_values),
        phone_context,
        DetectionConfig(),
    )

    assert phone_evidence.pii_category == "contact_pii"
    assert phone_evidence.pii_sub_labels == ["phone"]
    assert phone_evidence.needs_human_review is False


def test_sparse_weak_generic_id_evidence_does_not_overclassify_as_pii() -> None:
    context = context_for("unknown_col", ["ID-1001"] + ["none"] * 19)
    signals = [
        DetectorSignal("gliner_medium-v2.1", "national_id_number", "weak", 0.05, 1, "model generic ID match")
    ]

    evidence = consolidate_evidence("unknown_col", signals, context, DetectionConfig())

    assert evidence.pii_category == "non_pii"
    assert evidence.pii_sub_labels == []
    assert evidence.data_classification == "non_sensitive"
