"""CIP-format detection and program-of-study column resolution for feature generation."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Sequence

import pandas as pd

from edvise.utils.data_cleaning import convert_to_snake_case

from .column_names import CourseInputColumns

LOGGER = logging.getLogger(__name__)

# Matches full CIP codes (e.g. 52.0301, 24.01) used by extract_short_cip_code.
CIP_LIKE_PATTERN = re.compile(r"^\d[\d.]+$")

# Matches integer-like CIP codes serialized as floats (e.g. "131202.0" or "13.0").
_FLOAT_CIP_SUFFIX_RE = re.compile(r"^(\d+)\.0+$")
_CIP_DIGITS_RE = re.compile(r"^\d+(?:\.\d+)*$")
_CIP_PROGRAM_COLS: tuple[str, ...] = (
    "term_program_of_study",
    "program_of_study_term_1",
    "program_of_study_year_1",
)

DEFAULT_MIN_CIP_FRACTION = 0.05

PROGRAM_OF_STUDY_ONE_HOT_SOURCE_COLS: tuple[str, ...] = (
    "term_program_of_study",
    "term_program_of_study_area",
    "program_of_study_term_1",
    "program_of_study_year_1",
    "declared_major_at_entry",
)


def _has_col(df: pd.DataFrame, col: str | None) -> bool:
    return bool(col) and col in df.columns


def is_cip_like_value(value: object) -> bool:
    """True when ``value`` looks like a numeric CIP code, not free text."""
    if value is None or pd.isna(value):
        return False
    text = str(value).strip()
    if not text:
        return False
    return CIP_LIKE_PATTERN.match(text) is not None


def column_cip_match_fraction(ser: pd.Series) -> float:
    """Share of non-null values in ``ser`` that match :func:`is_cip_like_value`."""
    non_null = ser.dropna()
    if non_null.empty:
        return 0.0
    return float(non_null.map(is_cip_like_value).mean())


def has_sufficient_cip_values(
    df: pd.DataFrame,
    col: str | None,
    *,
    min_fraction: float = DEFAULT_MIN_CIP_FRACTION,
    min_count: int = 1,
) -> bool:
    """True when ``col`` exists and enough non-null values look like CIP codes."""
    if not _has_col(df, col):
        return False
    ser = df[col].astype("string")
    non_null = ser.dropna()
    if len(non_null) < min_count:
        return False
    return column_cip_match_fraction(ser) >= min_fraction


def warn_non_cip_program_column(
    df: pd.DataFrame,
    col: str,
    *,
    role: str,
    logger: logging.Logger | None = None,
) -> None:
    """Log when a program column is populated but values are not CIP-like."""
    log = logger or LOGGER
    if col not in df.columns:
        return
    ser = df[col].astype("string")
    n_non_null = int(ser.notna().sum())
    if n_non_null == 0:
        return
    frac = column_cip_match_fraction(ser)
    if frac < DEFAULT_MIN_CIP_FRACTION:
        log.warning(
            "Column %r (%s) has %s populated values but only %.1f%% match CIP format; "
            "program-of-study features will be skipped.",
            col,
            role,
            n_non_null,
            frac * 100,
        )


def resolve_term_program_of_study_source(
    df: pd.DataFrame,
    cols: CourseInputColumns,
    *,
    logger: logging.Logger | None = None,
) -> str | None:
    """
    Physical course column to read for PDP-style ``term_program_of_study`` features.

    Checks ``term_program_of_study`` then ``term_declared_major``; each must contain
    a sufficient share of CIP-like values.
    """
    candidates: list[tuple[str, str | None]] = [
        ("term_program_of_study", cols.term_program_of_study),
        ("term_declared_major", cols.term_declared_major),
    ]
    for role, col in candidates:
        if col is None or col not in df.columns:
            continue
        if has_sufficient_cip_values(df, col):
            return col
        warn_non_cip_program_column(df, col, role=role, logger=logger)
    return None


def canonical_cip_code(value: object) -> str | None:
    """
    Return a CIP code in dotted form, restoring leading zeros lost in float storage.

    ``"131202.0"``, ``"131202"``, and ``"13.1202"`` become ``"13.1202"``.
    ``"30104.0"`` becomes ``"03.0104"``. Returns ``None`` when ``value`` is missing
    or is not a numeric CIP code.
    """
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    float_match = _FLOAT_CIP_SUFFIX_RE.match(text)
    if float_match:
        text = float_match.group(1)
    if _CIP_DIGITS_RE.fullmatch(text) is None:
        return None
    if "." in text:
        left, _, right = text.partition(".")
        if len(left) == 1:
            left = left.zfill(2)
        return f"{left}.{right}" if right else f"{left}.0"
    digits = text
    if len(digits) == 1:
        digits = digits.zfill(2)
    elif len(digits) == 3:
        digits = digits.zfill(4)
    elif len(digits) == 5:
        digits = digits.zfill(6)
    if len(digits) == 2:
        # Keep a decimal so extract_short_cip_code can read the 2-digit area.
        return f"{digits}.0"
    if len(digits) == 4:
        return f"{digits[:2]}.{digits[2:]}"
    if len(digits) == 6:
        return f"{digits[:2]}.{digits[2:]}"
    return digits


def canonicalize_cip_program_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rewrite CIP program columns to dotted form before area and change features."""
    updates: dict[str, pd.Series] = {}
    for col in _CIP_PROGRAM_COLS:
        if col not in df.columns:
            continue
        canonical = df[col].map(canonical_cip_code)
        updates[col] = canonical.where(canonical.notna(), df[col]).astype("string")
    if not updates:
        return df
    return df.assign(**updates)


def normalize_program_of_study_value(value: object) -> str | None:
    """
    Canonicalize a program-of-study value into a snake_case column-name suffix.

    Handles CIP formatting variants (``"131202.0"``, ``"131202"``, and ``"13.1202"``
    all normalize to ``"13_1202"``; ``"30104.0"`` normalizes to ``"03_0104"``) as
    well as free-text majors (e.g. ``"Nursing - BS"`` and ``"Nursing (BS)"`` both
    normalize to ``"nursing_bs"``). Returns ``None`` for missing or blank values.
    """
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    canonical = canonical_cip_code(text)
    if canonical is not None and canonical.endswith(".0"):
        canonical = canonical[:-2]
    normalized = convert_to_snake_case(canonical if canonical is not None else text)
    return normalized or None


def program_of_study_one_hot_cols(
    columns: Iterable[str],
    *,
    sources: Sequence[str] = PROGRAM_OF_STUDY_ONE_HOT_SOURCE_COLS,
) -> list[str]:
    """Return column names matching program-of-study one-hot prefixes for ``sources``."""
    valid_sources = [s for s in sources if s in PROGRAM_OF_STUDY_ONE_HOT_SOURCE_COLS]
    if not valid_sources:
        return []
    prefixes = tuple(f"{s}_is_" for s in valid_sources)
    return [col for col in columns if col.startswith(prefixes)]


def program_of_study_value_one_hot_cols(
    columns: Iterable[str],
    *,
    sources: Sequence[str] = PROGRAM_OF_STUDY_ONE_HOT_SOURCE_COLS,
) -> list[str]:
    """Like :func:`program_of_study_one_hot_cols`, without ``<col>_is_missing`` flags."""
    missing_flags = {f"{s}_is_missing" for s in sources}
    return [
        col
        for col in program_of_study_one_hot_cols(columns, sources=sources)
        if col not in missing_flags
    ]


def one_hot_encode_program_of_study_columns(
    df: pd.DataFrame,
    *,
    cols: Sequence[str] = PROGRAM_OF_STUDY_ONE_HOT_SOURCE_COLS,
) -> pd.DataFrame:
    """
    One-hot encode program-of-study categorical columns into nullable boolean columns.

    For each present column ``<col>``:
    - Normalizes values via :func:`normalize_program_of_study_value`.
    - Emits ``<col>_is_<val>`` via :func:`pandas.get_dummies` (nullable ``"boolean"``
      dtype, ``False`` where null).
    - Emits ``<col>_is_missing`` (nullable ``"boolean"`` dtype, ``True`` where null).

    Keeping nulls as ``False`` plus a single ``_is_missing`` indicator avoids
    dropping every program column on schools exceeding ``MAX_INCOMPLETE_THRESHOLD``
    and avoids duplicate ``*_missing_flag`` columns during imputation.
    """
    frames: list[pd.DataFrame] = []
    for col in cols:
        if col not in df.columns:
            continue
        normalized = df[col].map(normalize_program_of_study_value).astype("string")
        dummies = pd.get_dummies(
            normalized,
            prefix=col,
            prefix_sep="_is_",
            dummy_na=False,
            dtype="boolean",
        )
        dummies[f"{col}_is_missing"] = normalized.isna().astype("boolean")
        frames.append(dummies)
    if not frames:
        return df
    return pd.concat([df, *frames], axis=1)
