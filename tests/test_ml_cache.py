from __future__ import annotations

import pandas as pd
import pytest

from multi_model_pii_detection import DetectionConfig, detect_dataframe_pii
import multi_model_pii_detection.ml as ml_module


class CountingDetector:
    def __init__(self) -> None:
        self.columns: list[str] = []

    def detect_column(self, column_name: str, values: list[str], config: DetectionConfig):
        self.columns.append(column_name)
        return []


@pytest.fixture(autouse=True)
def isolated_model_cache():
    ml_module.clear_model_cache()
    yield
    ml_module.clear_model_cache()


def test_required_model_detector_cache_reuses_factory_across_columns_and_calls(monkeypatch) -> None:
    created: list[CountingDetector] = []

    def build_detector(config: DetectionConfig) -> CountingDetector:
        detector = CountingDetector()
        created.append(detector)
        return detector

    monkeypatch.setattr(ml_module, "_build_required_model_detectors", build_detector)

    config = DetectionConfig(hikmaai_model="hikmaai-cache-test", gliner_model="gliner-cache-test")
    detect_dataframe_pii(pd.DataFrame({"alpha": ["x"], "beta": ["y"], "gamma": ["z"]}), config=config)
    detect_dataframe_pii(pd.DataFrame({"delta": ["q"]}), config=config)

    assert len(created) == 1
    assert created[0].columns == ["alpha", "beta", "gamma", "delta"]
    assert ml_module.model_cache_stats().size == 1
    assert ml_module.model_cache_stats().misses == 1
    assert ml_module.model_cache_stats().hits == 1


def test_required_model_detector_cache_is_keyed_by_model_names(monkeypatch) -> None:
    created: list[CountingDetector] = []

    def build_detector(config: DetectionConfig) -> CountingDetector:
        detector = CountingDetector()
        created.append(detector)
        return detector

    monkeypatch.setattr(ml_module, "_build_required_model_detectors", build_detector)

    detect_dataframe_pii(
        pd.DataFrame({"alpha": ["x"]}),
        config=DetectionConfig(hikmaai_model="hikmaai-a", gliner_model="gliner-a"),
    )
    detect_dataframe_pii(
        pd.DataFrame({"beta": ["y"]}),
        config=DetectionConfig(hikmaai_model="hikmaai-b", gliner_model="gliner-a"),
    )

    assert len(created) == 2
    assert ml_module.model_cache_stats().size == 2
    assert ml_module.model_cache_stats().misses == 2
    assert ml_module.model_cache_stats().hits == 0


def test_injected_ml_detector_bypasses_required_model_cache(monkeypatch) -> None:
    def fail_build(config: DetectionConfig) -> CountingDetector:
        raise AssertionError("required model factory should not be called")

    monkeypatch.setattr(ml_module, "_build_required_model_detectors", fail_build)
    detector = CountingDetector()

    detect_dataframe_pii(
        pd.DataFrame({"alpha": ["x"], "beta": ["y"]}),
        config=DetectionConfig(ml_detector=detector),
    )

    assert detector.columns == ["alpha", "beta"]
    assert ml_module.model_cache_stats().size == 0
    assert ml_module.model_cache_stats().misses == 0
    assert ml_module.model_cache_stats().hits == 0
