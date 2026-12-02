"""Cohort-level top-feature heat map tables from advisor / inference output."""

from __future__ import annotations

import math
import re
import typing as t
from collections import Counter

import numpy as np
import pandas as pd

SUPPORT_SCORE_COL = "Support Score"
DEFAULT_INDICATOR_COLUMN_LABEL = "Indicator"

ALLOWED_TOP_N = frozenset({3, 5, 10})
DEFAULT_TOP_N = 10
DEFAULT_MIN_SCORE = 0.0
DEFAULT_MAX_SCORE = 1.0

_RANK_NAME_RE = re.compile(
    r"^(?P<label>Feature|Indicator)_(?P<rank>\d+)_Name$",
    re.IGNORECASE,
)


def unwrap_excel_csv_text(value: object) -> object:
    """Unwrap ``=\"...\"`` Excel/Sheets text formulas used in inference_output.csv."""
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    text = str(value)
    if text.startswith("\t"):
        text = text[1:]
    if text.startswith('="') and text.endswith('"'):
        return text[2:-1].replace('""', '"')
    return text


def normalize_inference_output_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Copy and unwrap Excel CSV formulas; normalize support-score column name."""
    if df.empty:
        return df.copy()

    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    for col in out.columns:
        out[col] = out[col].map(unwrap_excel_csv_text)

    support_aliases = {
        SUPPORT_SCORE_COL,
        "support_score",
        "SupportScore",
        "predicted_prob",
    }
    support_col = next((c for c in out.columns if c in support_aliases), None)
    if support_col is None:
        raise ValueError(
            f"Inference output is missing a support score column "
            f"(expected one of {sorted(support_aliases)})."
        )
    if support_col != SUPPORT_SCORE_COL:
        out = out.rename(columns={support_col: SUPPORT_SCORE_COL})
    out[SUPPORT_SCORE_COL] = pd.to_numeric(out[SUPPORT_SCORE_COL], errors="coerce")
    return out


def _discover_rank_slots(columns: t.Iterable[str]) -> list[tuple[int, str, str, str]]:
    """
    Return ``(rank, name_col, value_col, importance_col)`` slots sorted by rank.

    Accepts both ``Feature_N_*`` and ``Indicator_N_*`` prefixes.
    """
    name_cols: dict[tuple[str, int], str] = {}
    for col in columns:
        match = _RANK_NAME_RE.match(str(col).strip())
        if match:
            label = match.group("label")
            rank = int(match.group("rank"))
            name_cols[(label, rank)] = str(col).strip()

    if not name_cols:
        raise ValueError(
            "Inference output has no Feature_N_Name / Indicator_N_Name columns."
        )

    labels = {label for label, _rank in name_cols}
    preferred = (
        DEFAULT_INDICATOR_COLUMN_LABEL
        if DEFAULT_INDICATOR_COLUMN_LABEL in labels
        else sorted(labels)[0]
    )
    ranks = sorted(rank for label, rank in name_cols if label == preferred)

    slots: list[tuple[int, str, str, str]] = []
    for rank in ranks:
        name_col = name_cols[(preferred, rank)]
        value_col = f"{preferred}_{rank}_Value"
        importance_col = f"{preferred}_{rank}_Importance"
        slots.append((rank, name_col, value_col, importance_col))
    return slots


def validate_top_n(top_n: int | None) -> int:
    value = DEFAULT_TOP_N if top_n is None else int(top_n)
    if value not in ALLOWED_TOP_N:
        raise ValueError(f"top_n must be one of {sorted(ALLOWED_TOP_N)}; got {value}.")
    return value


def filter_by_support_score(
    df: pd.DataFrame,
    *,
    min_score: float = DEFAULT_MIN_SCORE,
    max_score: float = DEFAULT_MAX_SCORE,
) -> pd.DataFrame:
    """Inclusive support-score filter. Defaults to the full sample ``[0, 1]``."""
    if min_score > max_score:
        raise ValueError(
            f"min_score ({min_score}) cannot be greater than max_score ({max_score})."
        )
    normalized = normalize_inference_output_frame(df)
    mask = normalized[SUPPORT_SCORE_COL].between(
        float(min_score), float(max_score), inclusive="both"
    )
    return normalized.loc[mask].copy()


def _explode_rank_rows(df: pd.DataFrame) -> pd.DataFrame:
    slots = _discover_rank_slots(df.columns)
    parts: list[pd.DataFrame] = []
    for rank, name_col, value_col, importance_col in slots:
        part = pd.DataFrame(
            {
                "rank": rank,
                "indicator": df[name_col],
                "feature_value": (
                    df[value_col] if value_col in df.columns else pd.NA
                ),
                "importance": (
                    pd.to_numeric(df[importance_col], errors="coerce")
                    if importance_col in df.columns
                    else np.nan
                ),
            }
        )
        parts.append(part)
    exploded = pd.concat(parts, ignore_index=True)
    exploded["indicator"] = (
        exploded["indicator"].map(unwrap_excel_csv_text).astype("string").str.strip()
    )
    exploded = exploded[
        exploded["indicator"].notna()
        & (exploded["indicator"] != "")
        & (exploded["indicator"].str.lower() != "nan")
    ]
    return exploded.reset_index(drop=True)


def _top_indicators(exploded: pd.DataFrame, top_n: int) -> list[str]:
    totals = (
        exploded.groupby("indicator", dropna=False)
        .size()
        .sort_values(ascending=False, kind="mergesort")
    )
    return [str(name) for name in totals.head(top_n).index.tolist()]


def _rank_of_most_frequent(rank_counts: dict[int, int]) -> int | None:
    if not rank_counts:
        return None
    return sorted(rank_counts.items(), key=lambda item: (-item[1], item[0]))[0][0]


def compute_frequency_by_rank(
    df: pd.DataFrame,
    *,
    min_score: float = DEFAULT_MIN_SCORE,
    max_score: float = DEFAULT_MAX_SCORE,
    top_n: int | None = None,
) -> dict[str, t.Any]:
    """
    Build the indicator × rank frequency table for a filtered cohort.

    Returns a JSON-serializable dict with metadata and one row per top indicator.
    """
    top_n_value = validate_top_n(top_n)
    filtered = filter_by_support_score(df, min_score=min_score, max_score=max_score)
    eligible = int(len(filtered))
    ranks = (
        [rank for rank, *_rest in _discover_rank_slots(filtered.columns)]
        if not filtered.empty
        else []
    )

    if filtered.empty:
        return {
            "min_score": float(min_score),
            "max_score": float(max_score),
            "top_n": top_n_value,
            "eligible_student_count": 0,
            "ranks": ranks,
            "rows": [],
        }

    exploded = _explode_rank_rows(filtered)
    ranks = sorted(exploded["rank"].unique().tolist()) if not exploded.empty else ranks
    indicators = _top_indicators(exploded, top_n_value)

    rows: list[dict[str, t.Any]] = []
    for indicator in indicators:
        subset = exploded.loc[exploded["indicator"] == indicator]
        counts = Counter(int(r) for r in subset["rank"].tolist())
        rank_counts = {str(rank): int(counts.get(rank, 0)) for rank in ranks}
        total_count = int(sum(counts.values()))
        rows.append(
            {
                "indicator": indicator,
                "rank_counts": rank_counts,
                "total_count": total_count,
                "share_of_eligible": (
                    float(total_count) / float(eligible) if eligible else 0.0
                ),
                "rank_of_most_frequent": _rank_of_most_frequent(dict(counts)),
            }
        )

    return {
        "min_score": float(min_score),
        "max_score": float(max_score),
        "top_n": top_n_value,
        "eligible_student_count": eligible,
        "ranks": ranks,
        "rows": rows,
    }


def _mean_or_mode(values: pd.Series) -> t.Any:
    cleaned = values.dropna()
    if cleaned.empty:
        return None
    numeric = pd.to_numeric(cleaned, errors="coerce")
    if numeric.notna().all():
        return float(numeric.mean())
    modes = cleaned.astype("string").mode(dropna=True)
    return None if modes.empty else str(modes.iloc[0])


def _numeric_sd(values: pd.Series) -> float | None:
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    if len(numeric) < 2:
        return None
    return float(numeric.std(ddof=1))


def _rms(values: pd.Series) -> float | None:
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    if numeric.empty:
        return None
    return float(math.sqrt(float(np.mean(np.square(numeric.to_numpy(dtype=float))))))


def compute_feature_summary(
    df: pd.DataFrame,
    *,
    min_score: float = DEFAULT_MIN_SCORE,
    max_score: float = DEFAULT_MAX_SCORE,
    top_n: int | None = None,
) -> dict[str, t.Any]:
    """Build mean/mode value and importance summary stats for top indicators."""
    top_n_value = validate_top_n(top_n)
    filtered = filter_by_support_score(df, min_score=min_score, max_score=max_score)
    eligible = int(len(filtered))

    if filtered.empty:
        return {
            "min_score": float(min_score),
            "max_score": float(max_score),
            "top_n": top_n_value,
            "eligible_student_count": 0,
            "rows": [],
        }

    exploded = _explode_rank_rows(filtered)
    indicators = _top_indicators(exploded, top_n_value)
    rows: list[dict[str, t.Any]] = []
    for indicator in indicators:
        subset = exploded.loc[exploded["indicator"] == indicator]
        counts = Counter(int(r) for r in subset["rank"].tolist())
        importance = pd.to_numeric(subset["importance"], errors="coerce")
        rows.append(
            {
                "indicator": indicator,
                "n": int(len(subset)),
                "rank_of_most_frequent": _rank_of_most_frequent(dict(counts)),
                "value_mean_or_mode": _mean_or_mode(subset["feature_value"]),
                "value_sd": _numeric_sd(subset["feature_value"]),
                "importance_mean": (
                    float(importance.mean()) if importance.notna().any() else None
                ),
                "importance_sd": _numeric_sd(subset["importance"]),
                "importance_rms": _rms(subset["importance"]),
            }
        )

    return {
        "min_score": float(min_score),
        "max_score": float(max_score),
        "top_n": top_n_value,
        "eligible_student_count": eligible,
        "rows": rows,
    }
