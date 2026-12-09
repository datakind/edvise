"""Shared rule for a usable course row.

Edvise and PDP validation both require ``course_prefix`` and ``course_number``.
:func:`select_usable_course_rows` is the pre-validation converter for both
course schemas: the text ``MISSING`` is treated as null, and a row is kept
only when both identifiers are present.

edvise-api calls this same function when listing inference terms. That list
is built from the uploaded file before schema validation, so the term list
and the validated file keep the same rows.
"""

from __future__ import annotations

import logging

import pandas as pd

LOGGER = logging.getLogger(__name__)

COURSE_IDENTIFIER_COLUMNS: tuple[str, str] = ("course_prefix", "course_number")


def course_identifier_is_present(series: pd.Series) -> pd.Series:
    """True where ``series`` has a real identifier.

    Pandas nulls are absent. The text ``MISSING`` (any case, trimmed) is
    treated as null, using the same rule as
    :func:`edvise.utils.data_cleaning.replace_missing_sentinel`.
    """
    from edvise.utils.data_cleaning import replace_missing_sentinel

    present = replace_missing_sentinel(series).notna()
    return present


def select_usable_course_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Drop course rows that lack a usable prefix and number.

    A row is kept only when ``course_prefix`` and ``course_number`` are both
    present after the text ``MISSING`` is treated as null. The index of kept
    rows is preserved. When either identifier column is missing, every row is
    rejected and an empty frame with the original columns is returned.

    This is the converter both course schemas run before Pandera checks, and
    the filter edvise-api uses when listing inference terms from an upload
    that has not been validated yet.
    """
    missing_cols = [col for col in COURSE_IDENTIFIER_COLUMNS if col not in df.columns]
    if missing_cols:
        if len(df):
            LOGGER.warning(
                "Rejected all %s course row(s); missing identifier column(s) %s.",
                len(df),
                missing_cols,
            )
        return df.iloc[0:0].copy()

    present = course_identifier_is_present(
        df["course_prefix"]
    ) & course_identifier_is_present(df["course_number"])
    n_rejected = int((~present).sum())
    if n_rejected == 0:
        return df
    pct_rejected = n_rejected / len(df) * 100.0
    LOGGER.warning(
        "Rejected %s of %s course row(s) (%.1f%%) missing course_prefix or "
        "course_number; the text MISSING is treated as null.",
        n_rejected,
        len(df),
        pct_rejected,
    )
    return df.loc[present].copy()
