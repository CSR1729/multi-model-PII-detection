from __future__ import annotations

PII_TAXONOMY: dict[str, tuple[str, ...]] = {
    "identity_pii": (
        "person_name",
        "date_of_birth",
        "age",
        "gender",
        "nationality",
        "place_of_birth",
    ),
    "contact_pii": (
        "email",
        "phone",
        "street_address",
        "city",
        "state_or_region",
        "postal_code",
    ),
    "government_id_pii": (
        "social_security_number",
        "national_insurance_number",
        "tax_number",
        "aadhaar_number",
        "pan_number",
        "gstin",
        "passport_number",
        "driver_license_number",
        "national_id_number",
        "voter_id",
    ),
    "financial_pii": (
        "credit_card_number",
        "bank_account_number",
        "iban",
        "swift_bic",
        "routing_number",
        "ifsc_code",
        "upi_id",
        "salary",
        "transaction_reference",
    ),
    "health_pii": (
        "medical_record_number",
        "insurance_id",
        "diagnosis",
        "prescription",
        "health_plan_beneficiary_number",
    ),
    "digital_pii": (
        "username",
        "password",
        "ip_address",
        "device_id",
        "cookie_id",
        "url",
    ),
    "location_pii": (
        "geolocation_coordinates",
        "precise_location",
    ),
    "organization_linked_pii": (
        "employee_id",
        "customer_id",
        "patient_id",
        "student_id",
    ),
    "non_pii": (),
}

SENSITIVE_NON_PII_TAXONOMY: dict[str, tuple[str, ...]] = {
    "sensitive_secret": (
        "api_key",
        "token",
        "password",
        "secret",
        "auth_header",
        "private_key",
        "connection_string",
    ),
}

BUSINESS_IDENTIFIER_TAXONOMY: dict[str, tuple[str, ...]] = {
    "business_identifier": (
        "account_id",
        "transaction_id",
        "invoice_id",
        "order_id",
        "product_id",
        "product_name",
        "plan_name",
        "sku",
        "ticket_id",
        "branch_code",
        "tower_id",
        "cell_id",
        "reference_id",
    ),
}

NON_SENSITIVE_TAXONOMY: dict[str, tuple[str, ...]] = {
    "metric_non_sensitive": (
        "amount",
        "balance",
        "score",
        "count",
        "rate",
        "metric",
        "status",
        "operational_date",
        "non_personal_date",
        "non_sensitive_text",
    ),
}

CANONICAL_TAXONOMY: dict[str, dict[str, tuple[str, ...]]] = {
    "pii": {category: labels for category, labels in PII_TAXONOMY.items() if category != "non_pii"},
    "sensitive_non_pii": SENSITIVE_NON_PII_TAXONOMY,
    "business_identifier": BUSINESS_IDENTIFIER_TAXONOMY,
    "non_sensitive": NON_SENSITIVE_TAXONOMY,
}

LABEL_TO_CATEGORY: dict[str, str] = {
    label: category
    for category, labels in PII_TAXONOMY.items()
    for label in labels
}

LABEL_TO_DATA_CLASSIFICATION: dict[str, str] = {
    label: data_classification
    for data_classification, categories in CANONICAL_TAXONOMY.items()
    for labels in categories.values()
    for label in labels
}

LABEL_TO_DATA_CATEGORY: dict[str, str] = {
    label: category
    for categories in CANONICAL_TAXONOMY.values()
    for category, labels in categories.items()
    for label in labels
}

PII_DATA_CATEGORY_OVERRIDES = {
    "person_name": "direct_identifier",
    "date_of_birth": "quasi_identifier",
    "age": "quasi_identifier",
    "gender": "quasi_identifier",
    "nationality": "quasi_identifier",
    "place_of_birth": "quasi_identifier",
    "email": "contact_information",
    "phone": "contact_information",
    "street_address": "contact_information",
    "city": "contact_information",
    "state_or_region": "contact_information",
    "postal_code": "contact_information",
    "social_security_number": "government_identifier",
    "national_insurance_number": "government_identifier",
    "tax_number": "government_identifier",
    "aadhaar_number": "government_identifier",
    "pan_number": "government_identifier",
    "gstin": "government_identifier",
    "passport_number": "government_identifier",
    "driver_license_number": "government_identifier",
    "national_id_number": "government_identifier",
    "voter_id": "government_identifier",
    "credit_card_number": "financial_identifier",
    "bank_account_number": "financial_identifier",
    "iban": "financial_identifier",
    "swift_bic": "financial_identifier",
    "routing_number": "financial_identifier",
    "ifsc_code": "financial_identifier",
    "upi_id": "financial_identifier",
    "salary": "financial_identifier",
    "transaction_reference": "financial_identifier",
    "medical_record_number": "health_information",
    "insurance_id": "health_information",
    "diagnosis": "health_information",
    "prescription": "health_information",
    "health_plan_beneficiary_number": "health_information",
    "username": "digital_identifier",
    "ip_address": "digital_identifier",
    "device_id": "digital_identifier",
    "cookie_id": "digital_identifier",
    "url": "digital_identifier",
    "geolocation_coordinates": "location",
    "precise_location": "location",
    "employee_id": "quasi_identifier",
    "customer_id": "quasi_identifier",
    "patient_id": "quasi_identifier",
    "student_id": "quasi_identifier",
}
LABEL_TO_DATA_CATEGORY.update(PII_DATA_CATEGORY_OVERRIDES)
ALLOWED_DATA_CATEGORIES = frozenset(LABEL_TO_DATA_CATEGORY.values()) | {
    "business_identifier",
    "metric_non_sensitive",
    "non_sensitive",
    "sensitive_secret",
}

ALLOWED_CATEGORIES = frozenset(PII_TAXONOMY)
ALLOWED_SUB_LABELS = frozenset(LABEL_TO_CATEGORY)
TAXONOMY_LABEL_ORDER = tuple(
    label
    for labels in PII_TAXONOMY.values()
    for label in labels
)
CANONICAL_LABEL_ORDER = tuple(
    label
    for categories in CANONICAL_TAXONOMY.values()
    for labels in categories.values()
    for label in labels
)
ALLOWED_CANONICAL_LABELS = frozenset(LABEL_TO_DATA_CLASSIFICATION)


def category_for_label(label: str) -> str | None:
    return LABEL_TO_CATEGORY.get(label)


def data_classification_for_label(label: str) -> str | None:
    return LABEL_TO_DATA_CLASSIFICATION.get(label)


def data_category_for_label(label: str) -> str | None:
    return LABEL_TO_DATA_CATEGORY.get(label)


def is_pii_label(label: str) -> bool:
    return label in LABEL_TO_CATEGORY


def sort_labels(labels: set[str] | list[str] | tuple[str, ...]) -> list[str]:
    label_set = set(labels)
    ordered: list[str] = []
    for label in CANONICAL_LABEL_ORDER:
        if label in label_set and label not in ordered:
            ordered.append(label)
    ordered.extend(sorted(label_set - set(ordered)))
    return ordered
