from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass
from typing import Callable, Iterable

from .context import column_name_tokens
from .masking import normalize_values
from .models import DetectorSignal
from .taxonomy import ALLOWED_CANONICAL_LABELS


EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
SSN_RE = re.compile(r"(?<![A-Za-z0-9_-])(?!000|666|9\d\d)\d{3}[- ]?(?!00)\d{2}[- ]?(?!0000)\d{4}(?![A-Za-z0-9_-])")
NINO_RE = re.compile(r"\b(?!BG|GB|KN|NK|NT|TN|ZZ)[A-CEGHJ-PR-TW-Z]{2}\s?\d{2}\s?\d{2}\s?\d{2}\s?[A-D]\b", re.IGNORECASE)
SWIFT_RE = re.compile(r"\b[A-Z]{4}[A-Z]{2}[A-Z0-9]{2}(?:[A-Z0-9]{3})?\b")
URL_RE = re.compile(r"\b(?:https?://|www\.)[^\s<>()]+\b", re.IGNORECASE)
POSTCODE_EU_RE = re.compile(r"\b(?:[A-Z]{1,2}\d[A-Z\d]?\s?\d[A-Z]{2}|[A-Z]{0,2}-?\d{4,6})\b", re.IGNORECASE)
ZIP_RE = re.compile(r"\b\d{5}(?:-\d{4})?\b")
STREET_RE = re.compile(
    r"\b\d{1,6}\s+[A-Za-z0-9.' -]{2,}\s+(?:st|street|ave|avenue|rd|road|blvd|boulevard|ln|lane|dr|drive|ct|court|way|platz|strasse|straat|rue|via)\b",
    re.IGNORECASE,
)
COORD_RE = re.compile(r"\b(-?\d{1,2}(?:\.\d+)?)\s*,\s*(-?\d{1,3}(?:\.\d+)?)\b")
DATE_RE = re.compile(r"\b(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})\b")
VAT_RE = re.compile(r"\b[A-Z]{2}[A-Z0-9]{8,12}\b", re.IGNORECASE)
EIN_RE = re.compile(r"\b\d{2}-?\d{7}\b")
CURRENCY_RE = re.compile(r"(?:[$€£]\s?\d[\d,]*(?:\.\d{2})?|\d[\d,]*(?:\.\d{2})?\s?(?:usd|eur|gbp))", re.IGNORECASE)
GENERIC_ID_RE = re.compile(r"\b[A-Z0-9][A-Z0-9_-]{4,31}\b", re.IGNORECASE)
PASSPORT_RE = re.compile(r"\b[A-Z0-9]{6,9}\b", re.IGNORECASE)
PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?)?\d{3,4}[\s.-]?\d{3,4}(?!\w)")
AUTH_HEADER_RE = re.compile(r"\b(?:Bearer|Basic)\s+[A-Za-z0-9._~+/\-]+=*", re.IGNORECASE)
SECRET_ASSIGNMENT_RE = re.compile(
    r"\b(?:api[_-]?key|access[_-]?token|refresh[_-]?token|token|password|passwd|pwd|secret)\s*[:=]\s*['\"]?[^'\"\s,;]+",
    re.IGNORECASE,
)
URL_SECRET_PARAM_RE = re.compile(
    r"[?&](?:access[_-]?token|auth|api[_-]?key|refresh[_-]?token|session(?:[_-]?id)?|signature|sig|token|x-amz-signature)=",
    re.IGNORECASE,
)
PRIVATE_KEY_HEADER_RE = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----", re.IGNORECASE)
LONG_TOKEN_RE = re.compile(r"\b[A-Za-z0-9_-]{24,}\b")
AADHAAR_RE = re.compile(r"(?<!\d)\d{4}[\s-]?\d{4}[\s-]?\d{4}(?!\d)")
PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b", re.IGNORECASE)
GSTIN_RE = re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][A-Z\d]Z[A-Z\d]\b", re.IGNORECASE)
IFSC_RE = re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b", re.IGNORECASE)
UPI_RE = re.compile(r"\b[A-Za-z0-9._-]{2,}@[A-Za-z]{2,}\b")
LOCATION_CONTEXT_TOKENS = {"addr", "address", "loc", "location", "locinfo"}


@dataclass(frozen=True)
class _Rule:
    sub_label: str
    matcher: Callable[[str, set[str]], bool]
    strict: bool
    name: str
    regions: tuple[str, ...] = ("GLOBAL",)
    context_tokens: tuple[str, ...] = ()
    min_ratio_without_context: float = 0.0


def _digits(value: str) -> str:
    return re.sub(r"\D", "", value)


def _luhn_valid(number: str) -> bool:
    digits = [int(char) for char in number if char.isdigit()]
    if len(digits) < 13 or len(digits) > 19:
        return False
    checksum = 0
    parity = len(digits) % 2
    for index, digit in enumerate(digits):
        if index % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        checksum += digit
    return checksum % 10 == 0


def _routing_valid(value: str) -> bool:
    digits = _digits(value)
    if len(digits) != 9:
        return False
    checksum = (
        3 * (int(digits[0]) + int(digits[3]) + int(digits[6]))
        + 7 * (int(digits[1]) + int(digits[4]) + int(digits[7]))
        + int(digits[2])
        + int(digits[5])
        + int(digits[8])
    )
    return checksum != 0 and checksum % 10 == 0


def _iban_valid(value: str) -> bool:
    compact = re.sub(r"\s+", "", value).upper()
    if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{11,30}", compact):
        return False
    rearranged = compact[4:] + compact[:4]
    numeric = "".join(str(ord(char) - 55) if char.isalpha() else char for char in rearranged)
    return int(numeric) % 97 == 1


def _aadhaar_match(value: str, _tokens: set[str]) -> bool:
    return bool(AADHAAR_RE.fullmatch(value.strip()))


def _pan_match(value: str, _tokens: set[str]) -> bool:
    return bool(PAN_RE.search(value))


def _gstin_match(value: str, _tokens: set[str]) -> bool:
    return bool(GSTIN_RE.search(value))


def _ifsc_match(value: str, _tokens: set[str]) -> bool:
    return bool(IFSC_RE.search(value))


def _upi_match(value: str, _tokens: set[str]) -> bool:
    return bool(UPI_RE.search(value) and not EMAIL_RE.search(value))


def _ip_match(value: str, _tokens: set[str]) -> bool:
    for candidate in re.findall(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", value):
        try:
            ipaddress.ip_address(candidate)
        except ValueError:
            continue
        return True
    return False


def _credit_card_match(value: str, _tokens: set[str]) -> bool:
    for candidate in re.findall(r"\b(?:\d[ -]?){13,19}\b", value):
        if _luhn_valid(candidate):
            return True
    return False


def _phone_match(value: str, tokens: set[str]) -> bool:
    for match in PHONE_RE.findall(value):
        digits = _digits(match)
        has_phone_context = bool({"phone", "mobile", "tel", "telephone", "cell"} & tokens)
        has_phone_format = bool(re.search(r"^\+|[().\s-]", match.strip())) and not match.strip().isdigit()
        if 7 <= len(digits) <= 15 and (has_phone_context or (has_phone_format and value.strip() == match.strip())):
            return True
    return False


def _street_address_match(value: str, tokens: set[str]) -> bool:
    if STREET_RE.search(value):
        return True
    if not (tokens & LOCATION_CONTEXT_TOKENS):
        return False
    has_address_word = bool(
        re.search(
            r"\b(?:apt|apartment|building|flat|floor|lane|mg road|nagar|road|rd|sector|street|st)\b",
            value,
            re.IGNORECASE,
        )
    )
    has_locality_or_postal = bool(re.search(r"\b[A-Z][a-z]+(?:,\s*[A-Z]{2})?\s+\d{5,6}\b|\b\d{5,6}\b", value))
    return has_address_word and has_locality_or_postal


def _coord_match(value: str, _tokens: set[str]) -> bool:
    for match in COORD_RE.finditer(value):
        lat = float(match.group(1))
        lon = float(match.group(2))
        if -90 <= lat <= 90 and -180 <= lon <= 180:
            return True
    return False


def _age_match(value: str, tokens: set[str]) -> bool:
    if "age" not in tokens:
        return False
    if not re.fullmatch(r"\d{1,3}", value.strip()):
        return False
    return 0 <= int(value.strip()) <= 120


def _gender_match(value: str, tokens: set[str]) -> bool:
    if not ({"gender", "sex"} & tokens):
        return False
    return value.strip().lower() in {"m", "f", "male", "female", "nonbinary", "non-binary", "other"}


def _column_token_match(required: set[str], value_pattern: re.Pattern[str] | None = None) -> Callable[[str, set[str]], bool]:
    def matcher(value: str, tokens: set[str]) -> bool:
        if not (tokens & required):
            return False
        return bool(value.strip()) if value_pattern is None else bool(value_pattern.search(value))

    return matcher


def _postal_match(value: str, tokens: set[str]) -> bool:
    if not ({"zip", "postal", "postcode"} & tokens):
        return False
    return bool(ZIP_RE.fullmatch(value.strip()) or POSTCODE_EU_RE.fullmatch(value.strip()))


def _tax_match(value: str, tokens: set[str]) -> bool:
    if not ({"tax", "tin", "ein", "vat"} & tokens):
        return False
    return bool(VAT_RE.search(value) or EIN_RE.search(value) or GENERIC_ID_RE.fullmatch(value.strip()))


def _bank_account_match(value: str, tokens: set[str]) -> bool:
    if not ({"bank", "account", "acct"} & tokens):
        return False
    digits = _digits(value)
    return 6 <= len(digits) <= 17 and not _routing_valid(value) and not _luhn_valid(digits)


def _salary_match(value: str, tokens: set[str]) -> bool:
    if not ({"salary", "wage", "income", "compensation"} & tokens):
        return False
    return bool(CURRENCY_RE.search(value) or re.fullmatch(r"\d{4,9}(?:\.\d{2})?", value.strip()))


def _transaction_ref_match(value: str, tokens: set[str]) -> bool:
    if not ({"transaction", "txn", "reference", "ref"} & tokens):
        return False
    return bool(GENERIC_ID_RE.fullmatch(value.strip()))


def _routing_match(value: str, tokens: set[str]) -> bool:
    return _routing_valid(value) and (value.strip() == _digits(value) or bool({"routing", "aba"} & tokens))


def _dob_match(value: str, tokens: set[str]) -> bool:
    if not ({"dob", "birth", "dateofbirth"} & tokens):
        return False
    return bool(DATE_RE.search(value))


def _name_match(value: str, tokens: set[str]) -> bool:
    if {"product", "sku", "item"} & tokens:
        return False
    if not ({"name", "fullname", "person"} & tokens):
        return False
    text = value.strip()
    return bool(re.fullmatch(r"[A-Z][A-Za-z'.-]+(?:\s+[A-Z][A-Za-z'.-]+){1,3}", text))


def _has_secret_context(tokens: set[str], required: set[str]) -> bool:
    return bool(tokens & required)


def _api_key_match(value: str, tokens: set[str]) -> bool:
    return (
        _has_secret_context(tokens, {"apikey", "key"})
        and bool(value.strip())
    ) or bool(re.search(r"\bapi[_-]?key\s*[:=]", value, re.IGNORECASE))


def _token_match(value: str, tokens: set[str]) -> bool:
    return (
        _has_secret_context(tokens, {"token", "accesstoken", "refreshtoken", "session"})
        and bool(value.strip())
    ) or bool(
        re.search(r"\b(?:access[_-]?token|refresh[_-]?token|session(?:[_-]?id)?|token)\s*[:=]", value, re.IGNORECASE)
        or URL_SECRET_PARAM_RE.search(value)
    )


def _password_match(value: str, tokens: set[str]) -> bool:
    return (
        _has_secret_context(tokens, {"password", "passwd", "pwd"})
        and bool(value.strip())
    ) or bool(re.search(r"\b(?:password|passwd|pwd)\s*[:=]", value, re.IGNORECASE))


def _secret_match(value: str, tokens: set[str]) -> bool:
    return (
        _has_secret_context(tokens, {"secret", "apisecret", "clientsecret"})
        and bool(value.strip())
    ) or bool(SECRET_ASSIGNMENT_RE.search(value) or URL_SECRET_PARAM_RE.search(value) or LONG_TOKEN_RE.fullmatch(value.strip()))


def _auth_header_match(value: str, _tokens: set[str]) -> bool:
    return bool(AUTH_HEADER_RE.search(value))


def _private_key_match(value: str, _tokens: set[str]) -> bool:
    return bool(PRIVATE_KEY_HEADER_RE.search(value))


def _business_identifier_match(required: set[str]) -> Callable[[str, set[str]], bool]:
    def matcher(value: str, tokens: set[str]) -> bool:
        if not (tokens & required):
            return False
        return bool(value.strip())

    return matcher


RULES: tuple[_Rule, ...] = (
    _Rule("email", lambda value, tokens: bool(EMAIL_RE.search(value)), True, "strict email validator"),
    _Rule("social_security_number", lambda value, tokens: bool(SSN_RE.search(value)), True, "strict US SSN validator", ("US",)),
    _Rule("national_insurance_number", lambda value, tokens: bool(NINO_RE.search(value)), True, "strict UK NINO validator", ("EU",)),
    _Rule("routing_number", _routing_match, True, "US routing checksum validator", ("US",)),
    _Rule("iban", lambda value, tokens: _iban_valid(value), True, "IBAN checksum validator", ("EU",)),
    _Rule("swift_bic", lambda value, tokens: bool(SWIFT_RE.search(value)), True, "SWIFT/BIC validator"),
    _Rule("credit_card_number", _credit_card_match, True, "Luhn credit card validator"),
    _Rule("ip_address", _ip_match, True, "IP address validator"),
    _Rule("url", lambda value, tokens: bool(URL_RE.search(value)), True, "URL validator"),
    _Rule("geolocation_coordinates", _coord_match, True, "coordinate range validator"),
    _Rule("phone", _phone_match, False, "phone format validator"),
    _Rule("postal_code", _postal_match, False, "ZIP/EU postcode validator"),
    _Rule("street_address", _street_address_match, False, "street address pattern validator"),
    _Rule("tax_number", _tax_match, False, "tax/VAT/TIN validator", ("US", "EU")),
    _Rule("aadhaar_number", _aadhaar_match, True, "Aadhaar validator", ("IN",), ("aadhaar", "aadhar", "uidai", "nationalid"), 0.6),
    _Rule("pan_number", _pan_match, True, "PAN validator", ("IN",), ("pan", "pannumber", "tax"), 0.6),
    _Rule("gstin", _gstin_match, True, "GSTIN validator", ("IN",), ("gstin", "gst", "tax"), 0.6),
    _Rule("bank_account_number", _bank_account_match, False, "bank account shape validator"),
    _Rule("ifsc_code", _ifsc_match, True, "IFSC validator", ("IN",), ("ifsc", "bank", "branch"), 0.6),
    _Rule("upi_id", _upi_match, True, "UPI/VPA validator", ("IN",), ("upi", "vpa", "payment"), 0.6),
    _Rule("salary", _salary_match, False, "salary amount validator"),
    _Rule("transaction_reference", _transaction_ref_match, False, "transaction reference validator"),
    _Rule("date_of_birth", _dob_match, False, "date of birth context validator"),
    _Rule("person_name", _name_match, False, "person name context validator"),
    _Rule("age", _age_match, False, "age context validator"),
    _Rule("gender", _gender_match, False, "gender value validator"),
    _Rule("nationality", _column_token_match({"nationality", "citizenship", "country"}), False, "nationality context validator"),
    _Rule("place_of_birth", _column_token_match({"placeofbirth", "birthplace", "pob"}), False, "place of birth context validator"),
    _Rule("city", _column_token_match({"city", "town"}), False, "city context validator"),
    _Rule("state_or_region", _column_token_match({"state", "region", "province", "county"}), False, "state/region context validator"),
    _Rule("passport_number", _column_token_match({"passport"}, PASSPORT_RE), False, "passport context validator"),
    _Rule("driver_license_number", _column_token_match({"driver", "license", "licence", "dl"}, GENERIC_ID_RE), False, "driver license context validator"),
    _Rule("national_id_number", _column_token_match({"nationalid", "national", "identity", "nid"}, GENERIC_ID_RE), False, "national ID context validator"),
    _Rule("voter_id", _column_token_match({"voter"}, GENERIC_ID_RE), False, "voter ID context validator"),
    _Rule("medical_record_number", _column_token_match({"mrn", "medicalrecord", "medical"}, GENERIC_ID_RE), False, "medical record context validator"),
    _Rule("insurance_id", _column_token_match({"insurance", "policy"}, GENERIC_ID_RE), False, "insurance ID context validator"),
    _Rule("diagnosis", _column_token_match({"diagnosis", "condition", "icd"}), False, "diagnosis context validator"),
    _Rule("prescription", _column_token_match({"prescription", "rx", "medication", "drug"}), False, "prescription context validator"),
    _Rule("health_plan_beneficiary_number", _column_token_match({"hpb", "hicn", "mbi", "beneficiary"}, GENERIC_ID_RE), False, "health plan beneficiary context validator"),
    _Rule("username", _column_token_match({"username", "user", "login"}, GENERIC_ID_RE), False, "username context validator"),
    _Rule("password", _column_token_match({"password", "passwd", "pwd"}), False, "password context validator"),
    _Rule("device_id", _column_token_match({"device", "imei", "meid"}, GENERIC_ID_RE), False, "device ID context validator"),
    _Rule("cookie_id", _column_token_match({"cookie", "session"}, GENERIC_ID_RE), False, "cookie ID context validator"),
    _Rule("precise_location", _column_token_match({"location", "latitude", "longitude", "lat", "lon"}), False, "precise location context validator"),
    _Rule("employee_id", _column_token_match({"employee", "emp"}, GENERIC_ID_RE), False, "employee ID context validator"),
    _Rule("customer_id", _column_token_match({"customer", "client"}, GENERIC_ID_RE), False, "customer ID context validator"),
    _Rule("patient_id", _column_token_match({"patient"}, GENERIC_ID_RE), False, "patient ID context validator"),
    _Rule("student_id", _column_token_match({"student"}, GENERIC_ID_RE), False, "student ID context validator"),
    _Rule("api_key", _api_key_match, True, "API key secret validator"),
    _Rule("token", _token_match, True, "token secret validator"),
    _Rule("password", _password_match, True, "password secret validator"),
    _Rule("secret", _secret_match, True, "generic secret validator"),
    _Rule("auth_header", _auth_header_match, True, "authorization header validator"),
    _Rule("private_key", _private_key_match, True, "private key validator"),
    _Rule("account_id", _business_identifier_match({"accountid", "acctid"}), False, "account ID business identifier validator"),
    _Rule("order_id", _business_identifier_match({"orderid"}), False, "order ID business identifier validator"),
    _Rule("transaction_id", _business_identifier_match({"transactionid", "txnid"}), False, "transaction ID business identifier validator"),
    _Rule("product_name", _business_identifier_match({"productname"}), False, "product name business identifier validator"),
    _Rule("product_id", _business_identifier_match({"productid"}), False, "product ID business identifier validator"),
    _Rule("invoice_id", _business_identifier_match({"invoiceid"}), False, "invoice ID business identifier validator"),
    _Rule("sku", _business_identifier_match({"sku"}), False, "SKU business identifier validator"),
    _Rule("ticket_id", _business_identifier_match({"ticketid"}), False, "ticket ID business identifier validator"),
)


def run_structured_validators(
    column_name: str,
    values: Iterable[object],
    *,
    max_values: int = 100,
    sampling_strategy: str = "systematic",
    enabled_regions: Iterable[str] = ("US", "EU", "IN"),
) -> list[DetectorSignal]:
    tokens = column_name_tokens(column_name)
    samples = normalize_values(values, max_values, strategy=sampling_strategy)
    if not samples:
        return []

    enabled_region_set = {region.upper() for region in enabled_regions}
    signals: list[DetectorSignal] = []
    for rule in RULES:
        if rule.sub_label not in ALLOWED_CANONICAL_LABELS:
            continue
        if "GLOBAL" not in rule.regions and not (enabled_region_set & set(rule.regions)):
            continue
        matched = sum(1 for value in samples if rule.matcher(value, tokens))
        if matched == 0:
            continue
        ratio = matched / len(samples)
        if rule.context_tokens and not (tokens & set(rule.context_tokens)) and ratio < rule.min_ratio_without_context:
            continue
        confidence = "strong" if rule.strict and ratio >= 0.05 else "weak"
        signals.append(
            DetectorSignal(
                source="validator",
                sub_label=rule.sub_label,
                confidence=confidence,
                match_ratio=round(ratio, 4),
                sample_count=matched,
                evidence_summary=f"{matched}/{len(samples)} non-empty values matched {rule.name}",
            )
        )
    return signals
