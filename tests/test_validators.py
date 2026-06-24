from __future__ import annotations

from multi_model_pii_detection.masking import mask_value
from multi_model_pii_detection.validators import run_structured_validators


def labels_for(column_name: str, values: list[str], *, enabled_regions=("US", "EU", "IN")) -> set[str]:
    return {
        signal.sub_label
        for signal in run_structured_validators(column_name, values, enabled_regions=enabled_regions)
    }


def test_global_and_us_validators_detect_common_pii() -> None:
    assert "email" in labels_for("email", ["alice@example.com", "bob@example.org"])
    assert "social_security_number" in labels_for("ssn", ["123-45-6789"])
    assert "routing_number" in labels_for("routing_number", ["021000021"])
    assert "postal_code" in labels_for("zip_code", ["94105", "10001-1234"])
    assert "phone" in labels_for("phone", ["+1 (212) 555-0198"])
    assert "ip_address" in labels_for("ip_address", ["192.168.1.1"])
    assert "url" in labels_for("website", ["https://example.com/path"])
    assert "credit_card_number" in labels_for("card_number", ["4111 1111 1111 1111"])
    assert "geolocation_coordinates" in labels_for("coordinates", ["40.7128,-74.0060"])


def test_url_secret_detection_distinguishes_normal_and_tokenized_urls() -> None:
    normal_labels = labels_for("website", ["https://example.com/profile?id=42"])
    reset_labels = labels_for("reset_url", ["https://example.com/reset?token=abcdef1234567890abcdef"])
    signed_labels = labels_for("signed_url", ["https://example.com/file?X-Amz-Signature=abcdef1234567890abcdef"])

    assert "url" in normal_labels
    assert not (normal_labels & {"api_key", "token", "secret"})
    assert {"url", "token", "secret"} <= reset_labels
    assert {"url", "token", "secret"} <= signed_labels


def test_location_context_detects_clear_address_like_values() -> None:
    labels = labels_for(
        "loc_info",
        [
            "Flat 14, MG Road, Chennai 600001",
            "Apartment 2B, Sector 21, Noida 201301",
        ],
    )

    assert "street_address" in labels


def test_eu_validators_detect_financial_tax_and_postcode_patterns() -> None:
    assert "iban" in labels_for("iban", ["GB82 WEST 1234 5698 7654 32"])
    assert "swift_bic" in labels_for("swift", ["DEUTDEFF"])
    assert "tax_number" in labels_for("vat_number", ["DE123456789"])
    assert "postal_code" in labels_for("postal_code", ["SW1A 1AA", "10115"])
    assert "national_insurance_number" in labels_for("nino", ["AB 12 34 56 C"])


def test_contextual_validators_use_column_name_to_reduce_false_positives() -> None:
    assert "age" in labels_for("age", ["34", "51"])
    assert "gender" in labels_for("gender", ["female", "male"])
    assert "salary" in labels_for("salary", ["$120,000", "95000"])
    assert "customer_id" in labels_for("customer_id", ["CUST-1001"])
    assert "postal_code" not in labels_for("order_id", ["94105"])


def test_p0_false_positive_guards_for_account_and_product_fields() -> None:
    assert "social_security_number" not in labels_for("account_id", ["ACC-123456789"])
    assert "phone" not in labels_for("account_number", ["50200013356886"])
    assert "person_name" not in labels_for("product_name", ["Blue Mug", "Desk Lamp"])


def test_sensitive_secret_validators_detect_common_secret_shapes() -> None:
    assert "secret" in labels_for("api_secret", ["password=supersecret123"])
    assert "token" in labels_for("token", ["abcdef1234567890abcdef1234567890"])
    assert "password" in labels_for("password", ["hunter2"])
    assert "auth_header" in labels_for("authorization", ["Bearer abcdef1234567890abcdef1234567890"])
    assert "private_key" in labels_for(
        "private_key",
        ["-----BEGIN PRIVATE KEY-----\nabcdef\n-----END PRIVATE KEY-----"],
    )


def test_india_regional_validators_require_in_region() -> None:
    india_cases = {
        "aadhaar": ("aadhaar_number", ["1234 5678 9012"]),
        "pan_number": ("pan_number", ["ABCDE1234F"]),
        "gstin": ("gstin", ["27ABCDE1234F1Z5"]),
        "ifsc": ("ifsc_code", ["HDFC0001234"]),
        "upi": ("upi_id", ["alice@upi"]),
    }

    for column_name, (expected_label, values) in india_cases.items():
        assert expected_label in labels_for(column_name, values, enabled_regions=("IN",))
        assert expected_label not in labels_for(column_name, values, enabled_regions=("US", "EU"))


def test_eu_iban_validator_requires_eu_region() -> None:
    values = ["GB82 WEST 1234 5698 7654 32"]

    assert "iban" in labels_for("iban", values, enabled_regions=("EU",))
    assert "iban" not in labels_for("iban", values, enabled_regions=("US", "IN"))


def test_sparse_pan_or_gstin_like_product_codes_are_not_overclassified() -> None:
    values = [
        "PROD-1001",
        "PROD-1002",
        "ABCDE1234F",
        "PROD-1003",
        "27ABCDE1234F1Z5",
        "PROD-1004",
        "PROD-1005",
        "PROD-1006",
        "PROD-1007",
        "PROD-1008",
    ]
    labels = labels_for("product_code", values, enabled_regions=("IN",))

    assert "pan_number" not in labels
    assert "gstin" not in labels


def test_masking_redacts_regional_identifiers_even_when_regions_would_be_disabled() -> None:
    value = "PAN ABCDE1234F Aadhaar 1234 5678 9012 GSTIN 27ABCDE1234F1Z5 IFSC HDFC0001234 UPI alice@upi"

    assert mask_value(value) == "PAN <PAN> Aadhaar <AADHAAR> GSTIN <GSTIN> IFSC <IFSC> UPI <UPI>"
