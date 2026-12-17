"""Feature-selection settings shared by PDP, Edvise, and legacy configs."""

from __future__ import annotations

import typing as t
import warnings

import pydantic as pyd


class FeatureSelectionConfig(pyd.BaseModel):
    """
    See Also:
        - :func:`modeling.feature_selection.select_features()`
    """

    force_include_cols: t.Optional[list[str]] = None
    incomplete_threshold: float = pyd.Field(
        default=0.2,
        description=(
            "Max fraction of nulls allowed for a feature to be kept. "
            "Config may set a stricter (lower) value; values above 0.2 are capped."
        ),
    )
    low_variance_threshold: float = pyd.Field(
        default=0.0,
        description=(
            "Deprecated and ignored. Kept for compatibility with existing configs "
            "and model cards. A non-zero value does not change feature selection."
        ),
    )
    collinear_threshold: t.Optional[float] = 10.0
    feature_families: t.Optional[dict[str, list[str]]] = pyd.Field(
        default=None,
        description=(
            "Quota groups for this school, keyed by family name. Each name must "
            "match a modeling column. Omit to use the PDP and Edvise families."
        ),
    )

    @pyd.field_validator("incomplete_threshold", mode="after")
    @classmethod
    def _cap_incomplete_threshold(cls, value: float) -> float:
        max_threshold = 0.2
        if value > max_threshold:
            warnings.warn(
                f"incomplete_threshold={value} exceeds max {max_threshold}; "
                "capping for feature selection",
                UserWarning,
                stacklevel=2,
            )
            return max_threshold
        return value
