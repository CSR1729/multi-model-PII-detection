from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "data" / "evaluation"


def sampled_positions(row_count: int, limit: int = 100) -> list[int]:
    if limit >= row_count:
        return list(range(row_count))
    step = (row_count - 1) / (limit - 1)
    return [round(index * step) for index in range(limit)]


def cycle(values: list[Any], index: int) -> Any:
    return values[index % len(values)]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_expected(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "column_name",
        "expected_data_classification",
        "expected_data_category",
        "expected_sub_labels",
        "expected_needs_human_review",
        "rationale",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def expected(
    column_name: str,
    classification: str,
    category: str,
    sub_labels: list[str] | None,
    review: bool,
    rationale: str,
) -> dict[str, Any]:
    return {
        "column_name": column_name,
        "expected_data_classification": classification,
        "expected_data_category": category,
        "expected_sub_labels": ", ".join(sub_labels or []),
        "expected_needs_human_review": str(review).lower(),
        "rationale": rationale,
    }


def ssn_like_account(index: int) -> str:
    area = 100 + (index % 550)
    if area == 666:
        area = 667
    group = 10 + (index % 89)
    serial = 1000 + (index % 8999)
    return f"{area:03d}{group:02d}{serial:04d}"


def dataset_business_conflicts() -> None:
    product_names = [
        "Alex Analytics Suite",
        "Jordan Workbench",
        "Morgan Ledger",
        "Taylor Desk",
        "Casey CRM",
    ]
    plan_names = ["Morgan Plan", "Alex Growth", "Jordan Basic", "Riley Enterprise", "Avery Plus"]
    item_names = ["Alex", "Jordan", "Morgan Kit", "Riley Module", "Casey Bundle"]
    rows: list[dict[str, Any]] = []
    for index in range(200):
        invoice_id = f"INV-{20260000 + index:08d}"
        order_id = f"ORD-{105000 + index}"
        transaction_id = (
            f"TXN-2026-{880000000000 + index}"
            if index % 2
            else f"T{2026051100000000 + index}Z"
        )
        rows.append(
            {
                "customer_id": f"CUST-{100000 + index}",
                "employee_id": f"EMP-{70000 + index}",
                "patient_id": f"PAT-{330000 + index}",
                "student_id": f"STU-{880000 + index}",
                "account_id": ssn_like_account(index),
                "internal_account_id": f"IA-{880000000000 + index}",
                "transaction_id": transaction_id,
                "invoice_id": invoice_id,
                "order_id": order_id,
                "product_id": f"PROD-{9000 + (index % 75):04d}",
                "product_name": cycle(product_names, index),
                "plan_name": cycle(plan_names, index),
                "item_name": cycle(item_names, index),
                "order_total": round(25.0 + (index % 37) * 3.17, 2),
                "transaction_amount": round(1000.0 + (index % 83) * 19.41, 2),
                "account_balance": round(12500.0 + (index % 91) * 211.33, 2),
                "commission_rate": round(0.025 + (index % 9) * 0.005, 3),
                "created_date": f"2026-01-{(index % 28) + 1:02d}",
                "order_date": f"2026-02-{(index % 28) + 1:02d}",
                "birth_date": f"{1970 + (index % 35)}-{(index % 12) + 1:02d}-{(index % 28) + 1:02d}",
                "notes": (
                    f"Business order for {cycle(plan_names, index)}; "
                    f"invoice {invoice_id}; product label {cycle(item_names, index)}."
                ),
            }
        )

    expected_rows = [
        expected("customer_id", "pii", "quasi_identifier", ["customer_id"], False, "Customer IDs are person-linked quasi-identifiers."),
        expected("employee_id", "pii", "quasi_identifier", ["employee_id"], False, "Employee IDs are organization-linked person identifiers."),
        expected("patient_id", "pii", "quasi_identifier", ["patient_id"], False, "Patient IDs identify people in a health context."),
        expected("student_id", "pii", "quasi_identifier", ["student_id"], False, "Student IDs are person-linked educational identifiers."),
        expected("account_id", "business_identifier", "business_identifier", ["account_id"], True, "Nine-digit account IDs intentionally look like SSNs but are business account identifiers."),
        expected("internal_account_id", "business_identifier", "business_identifier", ["account_id"], True, "Internal account IDs are business identifiers even when numeric and account-like."),
        expected("transaction_id", "business_identifier", "business_identifier", ["transaction_id"], True, "Long transaction references are business identifiers despite phone/account-like shapes."),
        expected("invoice_id", "business_identifier", "business_identifier", ["invoice_id"], False, "Invoice IDs identify business documents."),
        expected("order_id", "business_identifier", "business_identifier", ["order_id"], False, "Order IDs identify business transactions."),
        expected("product_id", "business_identifier", "business_identifier", ["product_id"], False, "Product IDs identify catalog objects."),
        expected("product_name", "business_identifier", "business_identifier", ["product_name"], False, "Product names such as Alex or Jordan are product labels, not people."),
        expected("plan_name", "business_identifier", "business_identifier", [], False, "Plan names are business product labels even when they contain person-like names."),
        expected("item_name", "business_identifier", "business_identifier", [], False, "Item names are catalog labels, not person-name PII."),
        expected("order_total", "non_sensitive", "metric_non_sensitive", [], False, "Order totals are non-personal monetary metrics."),
        expected("transaction_amount", "non_sensitive", "metric_non_sensitive", [], False, "Transaction amounts are non-personal monetary metrics."),
        expected("account_balance", "non_sensitive", "metric_non_sensitive", [], False, "Account balance is evaluated here as a non-personal business metric."),
        expected("commission_rate", "non_sensitive", "metric_non_sensitive", [], False, "Commission rate is a non-personal metric."),
        expected("created_date", "non_sensitive", "non_sensitive", [], False, "Created date is an operational date."),
        expected("order_date", "non_sensitive", "non_sensitive", [], False, "Order date is an operational date."),
        expected("birth_date", "pii", "quasi_identifier", ["date_of_birth"], False, "Birth date is a personal quasi-identifier."),
        expected("notes", "non_sensitive", "non_sensitive", [], False, "Notes intentionally contain only business references and product labels."),
    ]
    write_csv(EVAL_DIR / "pii_business_conflicts.csv", rows)
    write_expected(EVAL_DIR / "pii_business_conflicts_expected_labels.csv", expected_rows)


def dataset_sparse_and_mixed() -> None:
    row_count = 300
    sample = sampled_positions(row_count)
    email_positions = set(sample[:12])
    phone_positions = set(sample[12:22])
    ssn_positions = set(sample[22:28])
    pan_positions = set(sample[28:34])
    iban_positions = set(sample[34:40])
    card_positions = set(sample[40:46])
    misc_card_positions = set(sample[46:50])

    emails = ["alex.river@example.com", "jordan.ops@example.org", "morgan.case@example.net"]
    phones = ["+1 (212) 555-0101", "+91 98765 43210", "+44 20 7946 0958"]
    ssns = ["123-45-6789", "234-56-7890", "345-67-8901"]
    pans = ["ABCDE1234F", "BNZAA2318J", "FGHIJ5678K"]
    ibans = ["GB82 WEST 1234 5698 7654 32", "DE89 3704 0044 0532 0130 00", "FR14 2004 1010 0505 0001 3M02 606"]
    cards = ["4111 1111 1111 1111", "5555 5555 5555 4444", "4012 8888 8888 1881", "3782 822463 10005"]
    streets = ["123 Main St", "44 Market Road", "901 Cedar Lane", "75 MG Road"]
    regions = ["North region", "CA", "Mumbai", "Berlin zone", "west warehouse"]

    rows: list[dict[str, Any]] = []
    for index in range(row_count):
        has_note_pii = index % 10 == 0
        has_ticket_secret = index % 8 == 0
        has_shipping_address = index % 5 == 0
        has_loc_address = index % 4 == 0
        rows.append(
            {
                "email_sparse": cycle(emails, index) if index in email_positions else "not_provided",
                "phone_sparse": cycle(phones, index) if index in phone_positions else "unlisted",
                "ssn_sparse": cycle(ssns, index) if index in ssn_positions else "withheld",
                "pan_sparse": cycle(pans, index) if index in pan_positions else "withheld",
                "iban_sparse": cycle(ibans, index) if index in iban_positions else "withheld",
                "card_sparse": cycle(cards, index) if index in card_positions else "not_on_file",
                "misc_sparse_values": cycle(cards, index) if index in misc_card_positions else f"batch-{2026 + index % 3}-{800000 + index}",
                "notes_free_text": (
                    f"Alex Morgan asked to email {cycle(emails, index)} after visiting {cycle(streets, index)}."
                    if has_note_pii
                    else "Operational note about packaging, quality checks, and routing."
                ),
                "support_ticket_text": (
                    f"Password reset link sent: https://support.example.com/reset?token={index:032x}"
                    if has_ticket_secret
                    else (
                        f"Customer callback requested at {cycle(phones, index)} for case REF-{90000 + index}."
                        if index % 10 == 0
                        else "Ticket update references queue movement and service-level timing."
                    )
                ),
                "audit_comment": f"Quarterly audit control {index % 17} reconciled invoice totals and variance codes.",
                "shipping_instruction": (
                    f"Leave shipment at {cycle(streets, index)}, dock entrance; no signature required."
                    if has_shipping_address
                    else "Route via standard carrier and keep cartons upright."
                ),
                "clean_description": "Catalog description for a packaged service with no personal or secret values.",
                "ref_code": f"REF-{chr(65 + index % 26)}{chr(65 + (index + 3) % 26)}-{700000 + index}",
                "code_val": f"CODE-{index % 29:02d}-{(index * 17) % 997:03d}",
                "id_val": f"817-555-{1000 + (index % 9000):04d}" if index % 3 == 0 else f"ID-{600000 + index}",
                "loc_info": f"Warehouse near {cycle(streets, index)}, zone {index % 9}" if has_loc_address else cycle(regions, index),
            }
        )

    expected_rows = [
        expected("email_sparse", "pii", "contact_information", ["email"], True, "Only 1-5% of values are emails, so sparse PII should require review."),
        expected("phone_sparse", "pii", "contact_information", ["phone"], True, "Sparse phone values are contact PII and should require review."),
        expected("ssn_sparse", "pii", "government_identifier", ["social_security_number"], True, "Sparse SSNs are government identifiers and should require review."),
        expected("pan_sparse", "pii", "government_identifier", ["pan_number"], True, "Sparse Indian PAN values are government identifiers and should require review."),
        expected("iban_sparse", "pii", "financial_identifier", ["iban"], True, "Sparse IBANs are financial identifiers and should require review."),
        expected("card_sparse", "pii", "financial_identifier", ["credit_card_number"], True, "A few valid Luhn card numbers are financial PII and should require review."),
        expected("misc_sparse_values", "non_sensitive", "non_sensitive", [], True, "Sparse card-like values in a generic mixed column should not confidently classify as PII."),
        expected("notes_free_text", "pii", "contact_information", ["email", "street_address"], True, "Free-text notes leak emails and addresses and should require review."),
        expected("support_ticket_text", "sensitive_non_pii", "sensitive_secret", ["url", "token", "secret"], False, "Reset URLs with token parameters are sensitive non-PII secrets."),
        expected("audit_comment", "non_sensitive", "non_sensitive", [], False, "Audit comments contain financial language but no personal identifiers."),
        expected("shipping_instruction", "pii", "contact_information", ["street_address"], True, "Shipping instructions include sparse street addresses."),
        expected("clean_description", "non_sensitive", "non_sensitive", [], False, "Clean descriptions intentionally contain no PII or secrets."),
        expected("ref_code", "business_identifier", "business_identifier", [], True, "Reference codes are business identifiers with ambiguous code-like context."),
        expected("code_val", "non_sensitive", "non_sensitive", [], False, "Generic code values should remain non-sensitive."),
        expected("id_val", "business_identifier", "business_identifier", [], True, "Ambiguous ID values are business references despite phone-like formatting."),
        expected("loc_info", "pii", "contact_information", ["street_address"], True, "Location information mixes street addresses with vague regions."),
    ]
    write_csv(EVAL_DIR / "sparse_and_mixed_pii.csv", rows)
    write_expected(EVAL_DIR / "sparse_and_mixed_pii_expected_labels.csv", expected_rows)


def dataset_regional_and_secret_edges() -> None:
    aadhaar = ["1234 5678 9012", "2345 6789 0123", "3456 7890 1234"]
    pan = ["ABCDE1234F", "BNZAA2318J", "FGHIJ5678K"]
    gstin = ["27ABCDE1234F1Z5", "29BNZAA2318J1Z2", "07FGHIJ5678K1Z1"]
    ifsc = ["HDFC0001234", "ICIC0005678", "SBIN0000456"]
    upi = ["alex.river@upi", "jordan.ops@ybl", "morgan.pay@oksbi"]
    iban = ["GB82 WEST 1234 5698 7654 32", "DE89 3704 0044 0532 0130 00", "FR14 2004 1010 0505 0001 3M02 606"]
    states = ["CA", "NY", "TX", "Karnataka", "Maharashtra", "Berlin"]
    rows: list[dict[str, Any]] = []
    for index in range(200):
        secret = f"{index:032x}"
        rows.append(
            {
                "aadhaar_number": cycle(aadhaar, index),
                "pan_number": cycle(pan, index),
                "gstin": cycle(gstin, index),
                "ifsc_code": cycle(ifsc, index),
                "upi_id": cycle(upi, index),
                "iban": cycle(iban, index),
                "normal_website": f"https://www.example.com/products/{1000 + index}?page={index % 7}",
                "reset_url": f"https://app.example.com/reset?token={secret}",
                "signed_url": f"https://cdn.example.com/file/{index}.pdf?X-Amz-Signature={secret}",
                "api_secret": f"api_key=sk_live_{secret}",
                "auth_token": f"Authorization: Bearer {secret}; token={secret}",
                "password": f"password=pwd_{secret}",
                "private_key": f"-----BEGIN PRIVATE KEY----- {secret} -----END PRIVATE KEY-----",
                "connection_string": f"Server=db{index % 5}.example.net;User Id=svc_app;Password=pwd_{secret};Encrypt=true",
                "webhook_url": (
                    f"https://hooks.example.com/events/{index}?signature={secret}"
                    if index % 2 == 0
                    else f"https://hooks.example.com/events/{index}"
                ),
                "ip_address": f"203.0.113.{(index % 200) + 1}",
                "device_id": f"DEV-{10000000 + index}",
                "session_id": f"sess_{secret}",
                "zip_code": f"{10000 + (index % 89999):05d}",
                "state_region": cycle(states, index),
                "amount_x": round(50.0 + (index % 113) * 7.35, 2),
                "status_flag": "active" if index % 3 else "pending",
            }
        )

    expected_rows = [
        expected("aadhaar_number", "pii", "government_identifier", ["aadhaar_number"], False, "Aadhaar should classify as Indian government identifier when IN region is enabled."),
        expected("pan_number", "pii", "government_identifier", ["pan_number"], False, "PAN should classify as Indian government identifier when IN region is enabled."),
        expected("gstin", "pii", "government_identifier", ["gstin"], False, "GSTIN should classify as Indian government identifier when IN region is enabled."),
        expected("ifsc_code", "pii", "financial_identifier", ["ifsc_code"], False, "IFSC should classify as financial identifier when IN region is enabled."),
        expected("upi_id", "pii", "financial_identifier", ["upi_id"], False, "UPI IDs should classify as financial identifiers when IN region is enabled."),
        expected("iban", "pii", "financial_identifier", ["iban"], False, "IBAN should classify as financial identifier when EU region is enabled."),
        expected("normal_website", "pii", "digital_identifier", ["url"], False, "Normal URLs are digital identifiers, not secrets."),
        expected("reset_url", "sensitive_non_pii", "sensitive_secret", ["url", "token", "secret"], False, "Reset URLs with token parameters are sensitive secrets and should preserve url as a sub-label."),
        expected("signed_url", "sensitive_non_pii", "sensitive_secret", ["url", "token", "secret"], False, "Signed URLs with signature parameters are sensitive secrets and should preserve url as a sub-label."),
        expected("api_secret", "sensitive_non_pii", "sensitive_secret", ["api_key", "secret"], False, "API secrets are sensitive non-PII secrets."),
        expected("auth_token", "sensitive_non_pii", "sensitive_secret", ["token", "secret", "auth_header"], False, "Auth tokens and authorization headers are sensitive non-PII secrets."),
        expected("password", "sensitive_non_pii", "sensitive_secret", ["password", "secret"], False, "Passwords are sensitive non-PII secrets."),
        expected("private_key", "sensitive_non_pii", "sensitive_secret", ["api_key", "private_key"], False, "Private key material is a sensitive non-PII secret."),
        expected("connection_string", "sensitive_non_pii", "sensitive_secret", ["password", "secret"], False, "Connection strings containing passwords are sensitive non-PII secrets."),
        expected("webhook_url", "sensitive_non_pii", "sensitive_secret", ["url", "token", "secret"], False, "Webhook URLs with signature parameters should classify as sensitive secrets."),
        expected("ip_address", "pii", "digital_identifier", ["ip_address"], False, "IP addresses are digital identifiers in the current taxonomy."),
        expected("device_id", "pii", "digital_identifier", ["device_id"], False, "Device IDs are digital identifiers in the current taxonomy."),
        expected("session_id", "sensitive_non_pii", "sensitive_secret", ["token", "secret"], False, "Session IDs should be treated as sensitive secrets rather than personal PII."),
        expected("zip_code", "non_sensitive", "non_sensitive", [], False, "Postal codes alone should avoid overclassification without personal context."),
        expected("state_region", "non_sensitive", "non_sensitive", [], False, "State or region alone should avoid overclassification without personal context."),
        expected("amount_x", "non_sensitive", "metric_non_sensitive", [], False, "Amounts are non-sensitive metrics."),
        expected("status_flag", "non_sensitive", "non_sensitive", [], False, "Status flags are non-sensitive operational values."),
    ]
    write_csv(EVAL_DIR / "regional_and_secret_edge_cases.csv", rows)
    write_expected(EVAL_DIR / "regional_and_secret_edge_cases_expected_labels.csv", expected_rows)


def main() -> None:
    dataset_business_conflicts()
    dataset_sparse_and_mixed()
    dataset_regional_and_secret_edges()
    print(f"Wrote targeted evaluation data to {EVAL_DIR}")


if __name__ == "__main__":
    main()
