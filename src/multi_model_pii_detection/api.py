from __future__ import annotations

from typing import Any

from .consolidation import consolidate_evidence, evidence_to_result
from .context import classify_column_context, compute_column_stats
from .llm import SimpleLLMClient, default_llm_client, llm_review_decision, review_with_llm, with_llm_audit
from .masking import masked_samples, normalize_values
from .ml import get_required_model_detectors
from .models import ColumnPIIResult, DetectionConfig
from .validators import run_structured_validators


def _llm_samples(values: list[str], config: DetectionConfig) -> list[str]:
    if config.mask_llm_samples:
        return masked_samples(values, config.masked_sample_count)
    return normalize_values(
        values,
        config.masked_sample_count,
        strategy="first",
    )


def detect_dataframe_pii(
    df: Any,
    *,
    llm_client: SimpleLLMClient | None = None,
    config: DetectionConfig | None = None,
) -> list[ColumnPIIResult]:
    try:
        import pandas as pd
    except ImportError as exc:
        from .models import RuntimeDependencyError

        raise RuntimeDependencyError("pandas is required for detect_dataframe_pii") from exc

    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas.DataFrame")

    config = config or DetectionConfig()
    ml_detector = config.ml_detector or get_required_model_detectors(config)

    results: list[ColumnPIIResult] = []
    for column_name in df.columns:
        values = df[column_name].tolist()
        sampled_values = normalize_values(values, config.max_sample_values, strategy=config.sampling_strategy)
        stats = compute_column_stats(
            values,
            max_values=config.max_sample_values,
            sampling_strategy=config.sampling_strategy,
        )
        context = classify_column_context(str(column_name), values, stats)
        signals = run_structured_validators(
            str(column_name),
            sampled_values,
            max_values=config.max_sample_values,
            sampling_strategy=config.sampling_strategy,
            enabled_regions=config.enabled_regions,
        )
        signals.extend(ml_detector.detect_column(str(column_name), sampled_values, config))
        evidence = consolidate_evidence(str(column_name), signals, context, config)
        should_review, llm_status, llm_reason = llm_review_decision(evidence, config)
        deterministic_result = with_llm_audit(evidence_to_result(evidence), llm_status, llm_reason)
        reviewed = deterministic_result
        if should_review:
            active_llm_client = llm_client or default_llm_client(config)
            reviewed = review_with_llm(
                llm_client=active_llm_client,
                column_name=str(column_name),
                masked_samples=_llm_samples(sampled_values, config),
                samples_are_masked=config.mask_llm_samples,
                evidence=evidence,
                context=context,
                deterministic_result=deterministic_result,
                config=config,
            )
        results.append(reviewed)
    return results
