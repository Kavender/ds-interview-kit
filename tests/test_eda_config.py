import pytest
from clarasight.eda_config import DatasetConfig, get_config_for_view, _DEFAULT_CUSTOM_CONFIG


def test_default_config_fields():
    assert _DEFAULT_CUSTOM_CONFIG.label == "Custom Dataset"
    assert _DEFAULT_CUSTOM_CONFIG.percentile_cols == []
    assert _DEFAULT_CUSTOM_CONFIG.default_display_cols == []


def test_known_view_returns_registered_config(monkeypatch):
    from clarasight.eda_config import DATASET_CONFIG
    monkeypatch.setitem(
        DATASET_CONFIG,
        "test_view",
        DatasetConfig(
            label="Test",
            percentile_cols=["score"],
            default_display_cols=["id", "score"],
        ),
    )
    cfg = get_config_for_view("test_view")
    assert cfg.label == "Test"
    assert "score" in cfg.percentile_cols


def test_unknown_view_returns_default():
    cfg = get_config_for_view("nonexistent_view_xyz")
    assert cfg is _DEFAULT_CUSTOM_CONFIG


def test_custom_prefix_returns_default():
    cfg = get_config_for_view("custom_anything")
    assert cfg is _DEFAULT_CUSTOM_CONFIG
