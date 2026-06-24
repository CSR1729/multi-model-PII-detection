from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol


ConfidenceTier = Literal["strong", "weak"]
DataClassification = Literal["pii", "sensitive_non_pii", "business_identifier", "non_sensitive"]
LLMReviewStatus = Literal[
    "not_requested",
    "skipped_disabled",
    "skipped_not_ambiguous",
    "skipped_sensitive_secret",
    "completed",
    "failed_fallback",
]
SamplingStrategy = Literal["systematic", "first"]
ContextClass = Literal[
    "pii_like",
    "business_id",
    "metric",
    "date",
    "code",
    "status",
    "amount",
    "free_text",
]


class RuntimeDependencyError(RuntimeError):
    """Raised when mandatory model dependencies are not installed or loadable."""


@dataclass(frozen=True)
class DetectorSignal:
    source: str
    sub_label: str
    confidence: ConfidenceTier
    match_ratio: float
    sample_count: int
    evidence_summary: str


@dataclass(frozen=True)
class ColumnStats:
    total_count: int
    non_null_count: int
    null_ratio: float
    unique_ratio: float
    avg_length: float
    max_length: int
    numeric_ratio: float
    alpha_ratio: float
    shape_signatures: tuple[str, ...]


@dataclass(frozen=True)
class ColumnContext:
    classification: ContextClass
    confidence: float
    reasons: tuple[str, ...]
    stats: ColumnStats


@dataclass(frozen=True)
class ConsolidatedEvidence:
    column_name: str
    pii_category: str
    pii_sub_labels: list[str]
    needs_human_review: bool
    reason: str
    data_classification: DataClassification = "non_sensitive"
    data_category: str = "non_sensitive"
    sub_labels: list[str] = field(default_factory=list)
    signals: tuple[DetectorSignal, ...] = ()
    context: ColumnContext | None = None
    ambiguous_labels: tuple[str, ...] = ()
    conflicts: tuple[str, ...] = ()


@dataclass(frozen=True)
class ColumnPIIResult:
    column_name: str
    pii_category: str
    pii_sub_labels: list[str]
    needs_human_review: bool
    reason: str
    data_classification: DataClassification = "non_sensitive"
    data_category: str = "non_sensitive"
    sub_labels: list[str] = field(default_factory=list)
    llm_review_status: LLMReviewStatus = "not_requested"
    llm_review_reason: str = "LLM review decision was not evaluated"


class MLDetector(Protocol):
    def detect_column(
        self,
        column_name: str,
        values: list[str],
        config: "DetectionConfig",
    ) -> list[DetectorSignal]:
        ...


@dataclass
class DetectionConfig:
    max_sample_values: int = 100
    sampling_strategy: SamplingStrategy = "systematic"
    enabled_regions: tuple[str, ...] = ("US", "EU", "IN")
    masked_sample_count: int = 8
    min_strong_match_ratio: float = 0.6
    min_weak_match_ratio: float = 0.05
    free_text_sparse_threshold: float = 0.2
    gliner_threshold: float = 0.5
    hikmaai_model: str = "HikmaAI/hikmaai-distilbert-pii"
    gliner_model: str = "urchade/gliner_medium-v2.1"
    llm_enabled: bool = False
    llm_review_policy: Literal["ambiguous_only"] = "ambiguous_only"
    llm_base_url: str | None = None
    llm_model: str | None = None
    llm_api_key: str | None = None
    llm_api_key_env: str = "PII_DETECTION_LLM_API_KEY"
    llm_timeout_seconds: float = 60.0
    mask_llm_samples: bool = True
    allow_sensitive_secret_llm_review: bool = False
    ml_detector: MLDetector | None = None
    extra: dict[str, Any] = field(default_factory=dict)
