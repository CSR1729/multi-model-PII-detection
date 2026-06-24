from __future__ import annotations

import re
from typing import Iterable


EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
URL_RE = re.compile(r"\b(?:https?://|www\.)\S+\b", re.IGNORECASE)
IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
LONG_DIGIT_RE = re.compile(r"\b\d[\d \-]{5,}\d\b")
COORD_RE = re.compile(r"\b-?\d{1,2}\.\d{3,}\s*,\s*-?\d{1,3}\.\d{3,}\b")
SSN_RE = re.compile(r"(?<![A-Za-z0-9_-])(?!000|666|9\d\d)\d{3}[- ]?(?!00)\d{2}[- ]?(?!0000)\d{4}(?![A-Za-z0-9_-])")
AADHAAR_RE = re.compile(r"(?<!\d)\d{4}[\s-]?\d{4}[\s-]?\d{4}(?!\d)")
PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b", re.IGNORECASE)
GSTIN_RE = re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][A-Z\d]Z[A-Z\d]\b", re.IGNORECASE)
IFSC_RE = re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b", re.IGNORECASE)
UPI_RE = re.compile(r"\b[A-Za-z0-9._-]{2,}@[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?)?\d{3,4}[\s.-]?\d{3,4}(?!\w)")
DATE_RE = re.compile(r"\b(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})\b")
STREET_RE = re.compile(
    r"\b\d{1,6}\s+[A-Za-z0-9.' -]{2,}\s+(?:st|street|ave|avenue|rd|road|blvd|boulevard|ln|lane|dr|drive|ct|court|way|platz|strasse|straat|rue|via)\b",
    re.IGNORECASE,
)
AUTH_HEADER_RE = re.compile(r"\b(?:Bearer|Basic)\s+[A-Za-z0-9._~+/\-]+=*", re.IGNORECASE)
SECRET_ASSIGNMENT_RE = re.compile(
    r"\b(?:api[_-]?key|access[_-]?token|refresh[_-]?token|token|password|passwd|pwd|secret)\s*[:=]\s*['\"]?[^'\"\s,;]+",
    re.IGNORECASE,
)
PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
    re.IGNORECASE | re.DOTALL,
)
PRIVATE_KEY_HEADER_RE = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----", re.IGNORECASE)
LONG_TOKEN_RE = re.compile(r"\b[A-Za-z0-9_-]{24,}\b")
NAME_RE = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3}\b")


def normalize_values(
    values: Iterable[object],
    limit: int | None = None,
    *,
    strategy: str = "systematic",
) -> list[str]:
    normalized: list[str] = []
    for value in values:
        if value is None:
            continue
        text = str(value).strip()
        if not text:
            continue
        normalized.append(text)
    if limit is None or limit >= len(normalized):
        return normalized
    if limit <= 0:
        return []
    if strategy == "first":
        return normalized[:limit]
    if strategy != "systematic":
        raise ValueError("sampling strategy must be 'systematic' or 'first'")
    if limit == 1:
        return [normalized[0]]
    step = (len(normalized) - 1) / (limit - 1)
    indices = [round(index * step) for index in range(limit)]
    return [normalized[index] for index in indices]


def mask_value(value: object) -> str:
    text = "" if value is None else str(value)
    text = PRIVATE_KEY_RE.sub("<PRIVATE_KEY>", text)
    text = PRIVATE_KEY_HEADER_RE.sub("<PRIVATE_KEY>", text)
    text = AUTH_HEADER_RE.sub("<AUTH_HEADER>", text)
    text = SECRET_ASSIGNMENT_RE.sub("<SECRET>", text)
    text = EMAIL_RE.sub("<EMAIL>", text)
    text = URL_RE.sub("<URL>", text)
    text = IP_RE.sub("<IP_ADDRESS>", text)
    text = COORD_RE.sub("<COORDINATES>", text)
    text = AADHAAR_RE.sub("<AADHAAR>", text)
    text = PAN_RE.sub("<PAN>", text)
    text = GSTIN_RE.sub("<GSTIN>", text)
    text = IFSC_RE.sub("<IFSC>", text)
    text = UPI_RE.sub("<UPI>", text)
    text = SSN_RE.sub("<SSN>", text)
    text = PHONE_RE.sub("<PHONE>", text)
    text = DATE_RE.sub("<DATE>", text)
    text = STREET_RE.sub("<STREET_ADDRESS>", text)
    text = LONG_DIGIT_RE.sub("<NUMBER_SEQUENCE>", text)
    text = LONG_TOKEN_RE.sub("<TOKEN>", text)
    text = NAME_RE.sub("<PERSON_NAME>", text)
    if len(text) > 80:
        text = text[:77] + "..."
    return text


def masked_samples(values: Iterable[object], count: int) -> list[str]:
    samples: list[str] = []
    seen: set[str] = set()
    for value in values:
        raw = "" if value is None else str(value).strip()
        if not raw:
            continue
        masked = mask_value(raw)
        if masked in seen:
            continue
        seen.add(masked)
        samples.append(masked)
        if len(samples) >= count:
            break
    return samples
