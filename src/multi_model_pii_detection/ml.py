from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from threading import Lock
from typing import Any, Iterable

from .masking import normalize_values
from .models import DetectionConfig, DetectorSignal, MLDetector, RuntimeDependencyError
from .taxonomy import ALLOWED_SUB_LABELS, TAXONOMY_LABEL_ORDER


MODEL_LABEL_HINTS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("email", "e-mail"), "email"),
    (("phone", "telephone", "mobile"), "phone"),
    (("person", "name", "per"), "person_name"),
    (("dob", "birth"), "date_of_birth"),
    (("age",), "age"),
    (("gender", "sex"), "gender"),
    (("nationality", "citizenship"), "nationality"),
    (("address", "street"), "street_address"),
    (("city",), "city"),
    (("state", "region", "province"), "state_or_region"),
    (("zip", "postal", "postcode"), "postal_code"),
    (("ssn", "social_security"), "social_security_number"),
    (("nino", "national_insurance"), "national_insurance_number"),
    (("tax", "tin", "ein", "vat"), "tax_number"),
    (("passport",), "passport_number"),
    (("driver", "license", "licence"), "driver_license_number"),
    (("national_id", "identity"), "national_id_number"),
    (("credit", "card"), "credit_card_number"),
    (("bank", "account"), "bank_account_number"),
    (("iban",), "iban"),
    (("swift", "bic"), "swift_bic"),
    (("routing", "aba"), "routing_number"),
    (("salary", "wage"), "salary"),
    (("medical", "mrn"), "medical_record_number"),
    (("insurance",), "insurance_id"),
    (("diagnosis", "condition"), "diagnosis"),
    (("prescription", "medication", "drug"), "prescription"),
    (("username", "login"), "username"),
    (("password", "passwd"), "password"),
    (("ip", "ip_address"), "ip_address"),
    (("device", "imei"), "device_id"),
    (("cookie", "session"), "cookie_id"),
    (("url", "uri", "website"), "url"),
    (("coordinate", "latitude", "longitude", "geo"), "geolocation_coordinates"),
    (("employee",), "employee_id"),
    (("customer", "client"), "customer_id"),
    (("patient",), "patient_id"),
    (("student",), "student_id"),
)
_MODEL_CACHE_LOCK = Lock()
_MODEL_DETECTOR_CACHE: dict[tuple[str, str], MLDetector] = {}
_MODEL_CACHE_HITS = 0
_MODEL_CACHE_MISSES = 0


@dataclass(frozen=True)
class ModelCacheStats:
    size: int
    hits: int
    misses: int


class RequiredModelDetectors:
    def __init__(self, config: DetectionConfig) -> None:
        try:
            from gliner import GLiNER
            from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline
            import torch  # noqa: F401
        except ImportError as exc:
            raise RuntimeDependencyError(
                "Mandatory ML dependencies are missing. Install pandas, torch, transformers, and gliner."
            ) from exc

        try:
            tokenizer = AutoTokenizer.from_pretrained(config.hikmaai_model)
            model = AutoModelForTokenClassification.from_pretrained(config.hikmaai_model)
            tokenizer.model_input_names = [
                name for name in tokenizer.model_input_names if name != "token_type_ids"
            ]
            self._hikmaai_pipeline = pipeline(
                "token-classification",
                model=model,
                tokenizer=tokenizer,
                aggregation_strategy="simple",
            )
            self._gliner = GLiNER.from_pretrained(config.gliner_model)
        except Exception as exc:
            raise RuntimeDependencyError(f"Mandatory ML models could not be loaded: {exc}") from exc

    def detect_column(
        self,
        column_name: str,
        values: list[str],
        config: DetectionConfig,
    ) -> list[DetectorSignal]:
        samples = normalize_values(values, config.max_sample_values, strategy=config.sampling_strategy)
        return self._detect_hikmaai(samples) + self._detect_gliner(samples, config)

    def _detect_hikmaai(self, samples: list[str]) -> list[DetectorSignal]:
        counts: dict[str, int] = defaultdict(int)
        scores: dict[str, list[float]] = defaultdict(list)
        for text in samples:
            labels_in_cell: set[str] = set()
            for entity in self._hikmaai_pipeline(text):
                label = _map_model_label(str(entity.get("entity_group") or entity.get("entity") or ""))
                if not label:
                    continue
                labels_in_cell.add(label)
                try:
                    scores[label].append(float(entity.get("score", 0.0)))
                except (TypeError, ValueError):
                    scores[label].append(0.0)
            for label in labels_in_cell:
                counts[label] += 1
        return _signals_from_counts("hikmaai-distilbert-pii", counts, scores, len(samples))

    def _detect_gliner(self, samples: list[str], config: DetectionConfig) -> list[DetectorSignal]:
        requested_labels = [label.replace("_", " ") for label in TAXONOMY_LABEL_ORDER]
        reverse = {label.replace("_", " "): label for label in TAXONOMY_LABEL_ORDER}
        counts: dict[str, int] = defaultdict(int)
        scores: dict[str, list[float]] = defaultdict(list)
        for text in samples:
            labels_in_cell: set[str] = set()
            entities = self._gliner.predict_entities(text, requested_labels, threshold=config.gliner_threshold)
            for entity in entities:
                label = reverse.get(str(entity.get("label", "")).lower().replace("_", " "))
                if not label:
                    label = _map_model_label(str(entity.get("label", "")))
                if not label:
                    continue
                labels_in_cell.add(label)
                try:
                    scores[label].append(float(entity.get("score", 0.0)))
                except (TypeError, ValueError):
                    scores[label].append(0.0)
            for label in labels_in_cell:
                counts[label] += 1
        return _signals_from_counts("gliner_medium-v2.1", counts, scores, len(samples))


def get_required_model_detectors(config: DetectionConfig) -> MLDetector:
    key = _model_cache_key(config)
    global _MODEL_CACHE_HITS, _MODEL_CACHE_MISSES

    with _MODEL_CACHE_LOCK:
        cached = _MODEL_DETECTOR_CACHE.get(key)
        if cached is not None:
            _MODEL_CACHE_HITS += 1
            return cached

        detector = _build_required_model_detectors(config)
        _MODEL_DETECTOR_CACHE[key] = detector
        _MODEL_CACHE_MISSES += 1
        return detector


def model_cache_stats() -> ModelCacheStats:
    with _MODEL_CACHE_LOCK:
        return ModelCacheStats(
            size=len(_MODEL_DETECTOR_CACHE),
            hits=_MODEL_CACHE_HITS,
            misses=_MODEL_CACHE_MISSES,
        )


def clear_model_cache() -> None:
    global _MODEL_CACHE_HITS, _MODEL_CACHE_MISSES
    with _MODEL_CACHE_LOCK:
        _MODEL_DETECTOR_CACHE.clear()
        _MODEL_CACHE_HITS = 0
        _MODEL_CACHE_MISSES = 0


def _model_cache_key(config: DetectionConfig) -> tuple[str, str]:
    return (config.hikmaai_model, config.gliner_model)


def _build_required_model_detectors(config: DetectionConfig) -> RequiredModelDetectors:
    return RequiredModelDetectors(config)


def _signals_from_counts(
    source: str,
    counts: dict[str, int],
    scores: dict[str, list[float]],
    denominator: int,
) -> list[DetectorSignal]:
    if denominator == 0:
        return []
    signals: list[DetectorSignal] = []
    for label, count in counts.items():
        if label not in ALLOWED_SUB_LABELS:
            continue
        avg_score = sum(scores[label]) / len(scores[label]) if scores[label] else 0.0
        ratio = count / denominator
        confidence = "strong" if avg_score >= 0.85 or ratio >= 0.6 else "weak"
        signals.append(
            DetectorSignal(
                source=source,
                sub_label=label,
                confidence=confidence,
                match_ratio=round(ratio, 4),
                sample_count=count,
                evidence_summary=f"{count}/{denominator} sampled values matched {source} semantic label {label}",
            )
        )
    return signals


def _map_model_label(raw_label: str) -> str | None:
    normalized = raw_label.lower().replace("-", "_").replace(" ", "_")
    if normalized in ALLOWED_SUB_LABELS:
        return normalized
    for hints, sub_label in MODEL_LABEL_HINTS:
        if any(hint in normalized for hint in hints):
            return sub_label
    return None
