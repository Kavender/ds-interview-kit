from dataclasses import dataclass


@dataclass(frozen=True)
class DatasetConfig:
    label: str
    percentile_cols: list[str]
    default_display_cols: list[str]


DATASET_CONFIG: dict[str, DatasetConfig] = {}

_DEFAULT_CUSTOM_CONFIG = DatasetConfig(
    label="Custom Dataset",
    percentile_cols=[],
    default_display_cols=[],
)


def get_config_for_view(view_name: str) -> DatasetConfig:
    """Return config for a known dataset, or the generic default for unknown views."""
    return DATASET_CONFIG.get(view_name, _DEFAULT_CUSTOM_CONFIG)
