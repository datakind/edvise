import itertools
import logging
import typing as t

import numpy as np
import pandas as pd
import scipy.stats as ss
from functools import cached_property, wraps
from edvise import utils as edvise_utils
from edvise.configs.es import DEFAULT_ES_STUDENT_GROUP_COLS
from edvise.data_audit.raw_course_grade_map import (
    apply_raw_course_grade_map,
    resolve_es_grade_map,
)
from edvise.data_audit.schemas._edvise_shared import (
    enrollment_series_to_pdp,
    term_series_to_pdp,
)
from edvise.feature_generation.constants import DEFAULT_MIN_NUM_CREDITS_FULL_TIME
from edvise.shared.utils import as_percent, validate_optional_column

LOGGER = logging.getLogger(__name__)

DEFAULT_BIAS_VARS = ["first_gen", "gender", "race", "ethnicity", "student_age"]
DEFAULT_ES_BIAS_VARS = list(DEFAULT_ES_STUDENT_GROUP_COLS)

# column name -> log label for cohort categorical percent breakdowns
PDP_COHORT_PCT_BREAKDOWN_COLS: dict[str, str] = {
    "credential_type_sought_year_1": "credential types",
    "enrollment_type": "enrollment types",
    "enrollment_intensity_first_term": "enrollment intensities",
}
ES_COHORT_PCT_BREAKDOWN_COLS: dict[str, str] = {
    "enrollment_type": "enrollment types",
    "intended_program_type": "intended program types",
}

# Edvise Schema (ES) cohort column -> PDP / EdaSummary expected name.
# Used so webapp EDA charts work for ES batches without a second summary class.
ES_TO_PDP_EDA_COLUMN_ALIASES: dict[str, str] = {
    "learner_id": "student_id",
    "learner_age": "student_age",
    "entry_year": "cohort",
    "entry_term": "cohort_term",
    "intended_program_type": "credential_type_sought_year_1",
    "pell_recipient_year1": "pell_status_first_year",
    "first_generation_status": "first_gen",
}

_FIRST_GEN_ALIAS_ALLOWED_VALUES = frozenset({"Y", "N", "YES", "NO"})

# Course id alias so ES/GenAI course frames join to aliased cohort student_id.
_ES_TO_PDP_EDA_COURSE_ID_ALIASES: dict[str, str] = {
    "learner_id": "student_id",
}

_COURSE_CREDITS_ATTEMPTED_COLS: tuple[str, ...] = (
    "course_credits_attempted",
    "number_of_credits_attempted",
    "credits_attempted",
)


def normalize_eda_cohort_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Alias ES cohort column names to the PDP names ``EdaSummary`` expects.

    If the PDP target column already exists, it is left unchanged (PDP wins).
    ``first_generation_status`` is only aliased to ``first_gen`` when values are
    Y/N-compatible, matching chart logic that maps those codes to Yes/No.
    """
    rename_map: dict[str, str] = {}
    for es_name, pdp_name in ES_TO_PDP_EDA_COLUMN_ALIASES.items():
        if pdp_name in df.columns or es_name not in df.columns:
            continue
        if es_name == "first_generation_status":
            vals = df[es_name].dropna().astype(str).str.strip().str.upper()
            uniq = {v for v in vals.tolist() if v}
            if uniq and not uniq.issubset(_FIRST_GEN_ALIAS_ALLOWED_VALUES):
                LOGGER.warning(
                    "Skipping first_generation_status -> first_gen alias: "
                    "values are not Y/N-compatible (%s)",
                    sorted(uniq)[:10],
                )
                continue
        rename_map[es_name] = pdp_name
    if not rename_map:
        return df
    LOGGER.debug("EDA cohort column aliases applied: %s", rename_map)
    return df.rename(columns=rename_map)


def normalize_eda_enrollment_type_values(
    df: pd.DataFrame,
    *,
    enrollment_type_col: str = "enrollment_type",
) -> pd.DataFrame:
    """
    Map ES / free-text enrollment-type labels to PDP categories.

    Uses :func:`enrollment_series_to_pdp` so values like ``Transfer`` and
    ``First-time freshman`` become ``TRANSFER-IN`` / ``FIRST-TIME``. Already-canonical
    PDP codes are unchanged. Unmapped labels become null.

    Applied once in ``EdaSummary`` so transfer counts, GPA-by-type, and
    type×intensity charts share one vocabulary.
    """
    if enrollment_type_col not in df.columns:
        return df
    mapped = enrollment_series_to_pdp(df[enrollment_type_col])
    out = df.copy()
    out[enrollment_type_col] = mapped
    LOGGER.debug(
        "EDA %s normalized to PDP categories: %s",
        enrollment_type_col,
        mapped.value_counts(dropna=False).to_dict(),
    )
    return out


def _course_credits_attempted_col(
    df_course: pd.DataFrame,
    *,
    credits_attempted_col: str | None = None,
) -> str | None:
    if credits_attempted_col is not None:
        return (
            credits_attempted_col
            if credits_attempted_col in df_course.columns
            else None
        )
    for col in _COURSE_CREDITS_ATTEMPTED_COLS:
        if col in df_course.columns:
            return col
    return None


def _prepare_eda_course_frame(
    df_course: pd.DataFrame,
    *,
    student_id_col: str = "student_id",
    course_year_col: str = "academic_year",
    course_term_col: str = "academic_term",
) -> pd.DataFrame | None:
    """Return a course frame with id/year/term join keys when possible."""
    course = df_course.copy()
    for es_name, pdp_name in _ES_TO_PDP_EDA_COURSE_ID_ALIASES.items():
        if (
            pdp_name == student_id_col
            and pdp_name not in course.columns
            and es_name in course.columns
        ):
            course = course.rename(columns={es_name: pdp_name})
    if student_id_col not in course.columns:
        LOGGER.debug(
            "EDA year-1 derivation skipped: course frame missing %s/learner_id",
            student_id_col,
        )
        return None
    if course_year_col not in course.columns:
        LOGGER.debug(
            "EDA year-1 derivation skipped: course frame missing %s",
            course_year_col,
        )
        return None
    course = course.assign(
        _eda_year=course[course_year_col].astype("string").str.strip(),
        _eda_term=(
            term_series_to_pdp(course[course_term_col])
            if course_term_col in course.columns
            else pd.Series(pd.NA, index=course.index, dtype="string")
        ),
    )
    return course


def enrich_eda_cohort_year1_features(
    df_cohort: pd.DataFrame,
    df_course: pd.DataFrame | None,
    *,
    min_num_credits_full_time: float = DEFAULT_MIN_NUM_CREDITS_FULL_TIME,
    student_id_col: str = "student_id",
    cohort_col: str = "cohort",
    cohort_term_col: str = "cohort_term",
    gpa_col: str = "gpa_group_year_1",
    enrollment_intensity_col: str = "enrollment_intensity_first_term",
    course_year_col: str = "academic_year",
    course_term_col: str = "academic_term",
    grade_col: str = "grade",
    credits_attempted_col: str | None = None,
) -> pd.DataFrame:
    """
    Derive missing year-1 GPA / first-term enrollment intensity from course rows.

    Intended for ES / GenAI cohort files that lack PDP fields
    ``gpa_group_year_1`` and ``enrollment_intensity_first_term``.

    * **GPA** — credit-weighted mean of numeric/letter GPA grades in the student's
      entry year (``cohort``). Pass/fail and other non-GPA grades are excluded.
      Courses outside the entry year are excluded.
    * **Intensity** — sum of credits attempted in the entry year+term; ``FULL-TIME``
      when that sum is ``>= min_num_credits_full_time`` (default 12), else
      ``PART-TIME``.

    Existing PDP columns are left unchanged. Returns ``df_cohort`` unchanged when
    both fields already exist or course data is insufficient.

    Column names default to the post-aliasing PDP schema; pass ``*_col`` overrides
    when calling on frames that use different physical names.
    """
    need_gpa = gpa_col not in df_cohort.columns
    need_intensity = enrollment_intensity_col not in df_cohort.columns
    if not need_gpa and not need_intensity:
        return df_cohort
    if df_course is None or df_course.empty:
        return df_cohort
    if student_id_col not in df_cohort.columns or cohort_col not in df_cohort.columns:
        LOGGER.debug(
            "EDA year-1 derivation skipped: cohort missing %s/%s after aliasing",
            student_id_col,
            cohort_col,
        )
        return df_cohort

    # Lazy imports: feature_generation.course imports data_audit.default_grade_map,
    # which loads data_audit.__init__ → eda; a module-level import cycles.
    from edvise.feature_generation.course import course_grade_numeric
    from edvise.feature_generation.student_term import student_term_enrollment_intensity

    course = _prepare_eda_course_frame(
        df_course,
        student_id_col=student_id_col,
        course_year_col=course_year_col,
        course_term_col=course_term_col,
    )
    if course is None:
        return df_cohort

    credits_col = _course_credits_attempted_col(
        course, credits_attempted_col=credits_attempted_col
    )
    out = df_cohort.copy()
    cohort_keys = out.assign(
        _eda_year=out[cohort_col].astype("string").str.strip(),
        _eda_term=(
            term_series_to_pdp(out[cohort_term_col])
            if cohort_term_col in out.columns
            else pd.Series(pd.NA, index=out.index, dtype="string")
        ),
    )[[student_id_col, "_eda_year", "_eda_term"]]

    if need_gpa and credits_col is not None and grade_col in course.columns:
        graded_src = apply_raw_course_grade_map(
            course,
            resolve_es_grade_map(None),
            grade_col=grade_col,
        )
        graded = graded_src.assign(
            _gpa_points=course_grade_numeric(graded_src, col=grade_col),
            _credits=pd.to_numeric(graded_src[credits_col], errors="coerce"),
        )
        graded = graded.loc[
            graded["_gpa_points"].notna()
            & graded["_credits"].notna()
            & graded["_credits"].gt(0)
        ]
        year_courses = graded.merge(
            cohort_keys[[student_id_col, "_eda_year"]].drop_duplicates(),
            on=[student_id_col, "_eda_year"],
            how="inner",
        )
        if not year_courses.empty:
            weighted = (
                year_courses.assign(
                    _quality=year_courses["_gpa_points"] * year_courses["_credits"]
                )
                .groupby(student_id_col, sort=False)
                .agg(_quality=("_quality", "sum"), _credits=("_credits", "sum"))
            )
            gpa = weighted["_quality"] / weighted["_credits"]
            out = out.merge(
                gpa.rename(gpa_col).reset_index(),
                on=student_id_col,
                how="left",
            )
            LOGGER.info(
                "EDA derived %s for %s / %s students from course grades",
                gpa_col,
                int(out[gpa_col].notna().sum()),
                len(out),
            )
        else:
            LOGGER.info(
                "EDA could not derive %s: no graded entry-year courses", gpa_col
            )

    if (
        need_intensity
        and credits_col is not None
        and cohort_term_col in out.columns
        and course_term_col in course.columns
    ):
        attempted = course.assign(
            _credits=pd.to_numeric(course[credits_col], errors="coerce")
        )
        attempted = attempted.loc[
            attempted["_credits"].notna() & attempted["_credits"].gt(0)
        ]
        first_term = attempted.merge(
            cohort_keys.dropna(subset=["_eda_term"]).drop_duplicates(),
            on=[student_id_col, "_eda_year", "_eda_term"],
            how="inner",
        )
        if not first_term.empty:
            credits_df = (
                first_term.groupby(student_id_col, sort=False)["_credits"]
                .sum()
                .rename("num_credits_attempted")
                .reset_index()
            )
            credits_df[enrollment_intensity_col] = student_term_enrollment_intensity(
                credits_df,
                min_num_credits_full_time=min_num_credits_full_time,
                num_credits_col="num_credits_attempted",
            )
            out = out.merge(
                credits_df[[student_id_col, enrollment_intensity_col]],
                on=student_id_col,
                how="left",
            )
            LOGGER.info(
                "EDA derived %s for %s / %s students (full-time cutoff=%s credits)",
                enrollment_intensity_col,
                int(out[enrollment_intensity_col].notna().sum()),
                len(out),
                min_num_credits_full_time,
            )
        else:
            LOGGER.info(
                "EDA could not derive %s: no entry-term course credits",
                enrollment_intensity_col,
            )

    return out


def assess_unique_values(data: pd.DataFrame, cols: str | list[str]) -> dict[str, int]:
    """
    Assess unique values in ``data`` given by the combination of columns in ``cols`` ,
    including counts of nunique, duplicates, and nulls.

    Args:
        data
        cols
    """
    unique_data = data.loc[:, edvise_utils.types.to_list(cols)]
    is_duplicated = unique_data.duplicated()
    return {
        "num_uniques": is_duplicated.eq(False).sum(),
        "num_dupes": is_duplicated.sum(),
        "num_with_null_values": unique_data.isna().sum(axis="columns").gt(0).sum(),
    }


def compute_summary_stats(
    data: pd.DataFrame,
    *,
    include: t.Optional[str | list[str]] = None,
    exclude: t.Optional[str | list[str]] = None,
    percentiles: t.Optional[list[float]] = None,
) -> pd.DataFrame:
    """
    Compute summary stats for columns in ``data`` matching one or multiple dtypes
    using standard :meth:`pd.DataFrame.describe()` , supplemented with null count/pct.

    Args:
        data
        include: One or multiple dtypes whose columns will be included in result.
        exclude: One or multiple dtypes whose columns will be excluded from result.
        percentiles: Percentiles to include in result, given as floats between 0 and 1.

    References:
        - https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.DataFrame.select_dtypes.html
        - https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.DataFrame.describe.html
    """
    num_rows = data.shape[0]
    include = edvise_utils.types.to_list(include) if include is not None else None
    exclude = edvise_utils.types.to_list(exclude) if exclude is not None else None
    data_selected = data.select_dtypes(include=include, exclude=exclude)  # type: ignore
    data_described = data_selected.describe(percentiles=percentiles).T.assign(
        null_count=data_selected.isna().sum(),
        null_pct=lambda df: (100 * df["null_count"] / num_rows).round(decimals=1),
    )
    return data_described


def compute_group_counts_pcts(
    data: pd.DataFrame,
    cols: str | list[str],
    *,
    sort: bool = True,
    ascending: bool = False,
    dropna: bool = True,
) -> pd.DataFrame:
    """
    Compute value counts and percent totals in ``data`` for groups defined by ``cols`` .

    Args:
        data
        cols
        sort
        ascending
        dropna

    References:
        - https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.value_counts.html
    """
    return (
        # data.value_counts(cols, dropna = False) for some reason still drops NaNs. We use
        # data[cols].value_counts() to avoid this error
        data[cols]
        .value_counts(sort=sort, ascending=ascending, dropna=dropna)
        .to_frame(name="count")
        .assign(
            pct=lambda df: (100 * df["count"] / df["count"].sum()).round(decimals=1)
        )
    )


def compute_crosstabs(
    data: pd.DataFrame,
    index_cols: str | list[str],
    column_cols: str | list[str],
    value_col: t.Optional[str] = None,
    aggfunc: t.Optional[t.Callable] = None,
    margins: bool = True,
    normalize: bool | t.Literal["all", "index", "columns"] = False,
) -> pd.DataFrame:
    """
    Args:
        data
        index_cols
        column_cols
        value_col
        aggfunc
        margins
        normalize

    References:
        - https://pandas.pydata.org/docs/reference/api/pandas.crosstab.html
    """
    index = (
        data[index_cols]
        if isinstance(index_cols, str)
        else [data[col] for col in index_cols]
    )
    columns = (
        data[column_cols]
        if isinstance(column_cols, str)
        else [data[col] for col in column_cols]
    )
    values = None if value_col is None else data[value_col]
    ct = pd.crosstab(
        index,
        columns,
        values=values,  # type: ignore
        aggfunc=aggfunc,  # type: ignore
        margins=margins,
        normalize=normalize,
    )
    assert isinstance(ct, pd.DataFrame)  # type guard
    if normalize is not False:
        ct = ct.round(decimals=3)
    return ct


def compute_pairwise_associations(
    df: pd.DataFrame,
    *,
    ref_col: t.Optional[str] = None,
    exclude_cols: t.Optional[str | list[str]] = None,
) -> pd.DataFrame:
    """
    Compute pairwise associations between all columns and each other or, instead,
    all columns and a specified reference column.

    Per-pair association metrics depend on the data types of each:

        - nominal-nominal => Cramer's V
        - numeric-numeric => Spearman rank correlation
        - nominal-numeric => Correlation ratio

    Args:
        df
        ref_col: Reference column against which associations are to be computed.
            If None, all pairwise associations are computed.
        exclude_cols: One or multiple columns to exclude from computing associations;
            for example, if values are unique identifiers or all a single value,
            making their associations irrelevant.

    References:
        - https://en.wikipedia.org/wiki/Cram%C3%A9r%27s_V
        - https://en.wikipedia.org/wiki/Correlation_ratio
    """
    # cast datetime columns to numeric, boolean to string
    df = df.assign(
        **{
            col: pd.to_numeric(df[col])
            for col in df.select_dtypes(include="datetime").columns
        }
        | {
            col: df[col].astype("string")
            for col in df.select_dtypes(include="boolean").columns
        }
    )
    # identify and organize columns in df
    if exclude_cols:
        df = df.drop(columns=exclude_cols)
    cols = df.columns.tolist()
    nominal_cols = set(
        df.select_dtypes(include=["category", "string", "boolean"]).columns.tolist()
    )
    numeric_cols = set(df.select_dtypes(include="number").columns.tolist())
    single_value_cols = _get_single_value_columns(df)
    # store col-col association values
    ref_cols = cols if ref_col is None else [ref_col]
    df_assoc = pd.DataFrame(index=cols, columns=ref_cols, dtype="Float32")
    for col1, col2 in itertools.product(cols, ref_cols):
        if not pd.isna(df_assoc.at[col1, col2]):
            continue

        is_symmetric = False
        if col1 == col2:  # self-association
            assoc = 1.0
        elif col1 in single_value_cols or col2 in single_value_cols:  # n/a
            assoc = None
        elif col1 in nominal_cols and col2 in nominal_cols:  # nom-nom
            assoc = _cramers_v(df[col1], df[col2])
            is_symmetric = True
        elif (col1 in nominal_cols and col2 in numeric_cols) or (
            col1 in numeric_cols and col2 in nominal_cols
        ):  # nom-num
            assoc = _correlation_ratio(df[col1], df[col2])
        elif col1 in numeric_cols and col2 in numeric_cols:  # num-num
            assoc = df[col1].corr(df[col2], method="spearman")
            is_symmetric = True
        else:
            LOGGER.warning(
                " ⚠️ '%s' and/or '%s' columns' dtypes (%s and/or %s) aren't supported "
                "for association computation; skipping ...",
                col1,
                col2,
                df[col1].dtype,
                df[col2].dtype,
            )
            assoc = None

        df_assoc.loc[col1, col2] = assoc
        if is_symmetric and len(ref_cols) > 1:
            df_assoc.loc[col2, col1] = assoc
        if assoc is not None:
            LOGGER.debug("%s – %s association = %s", col1, col2, assoc)
    return df_assoc


def _get_single_value_columns(df: pd.DataFrame) -> set[str]:
    sv_cols = []
    for col in df.columns:
        try:
            nunique = df[col].nunique()
        except TypeError:  # womp
            continue
        if nunique == 1:
            sv_cols.append(col)
    return set(sv_cols)


def _cramers_v(s1: pd.Series, s2: pd.Series) -> float | None:
    """
    Compute Cramer's V statistic for nominal-nominal association,
    which is symmetric -- i.e. V(x, y) == V(y, x).

    References:
        - https://en.wikipedia.org/wiki/Cram%C3%A9r%27s_V

    See Also:
        - :func:`scipy.stats.contingency.association()`
    """
    if not pd.api.types.is_string_dtype(s1) or not pd.api.types.is_string_dtype(s2):
        raise ValueError()

    s1, s2 = _drop_incomplete_pairs(s1, s2)
    if s1.empty or s2.empty:
        return None

    confusion_matrix = pd.crosstab(s1, s2)
    correction = False if confusion_matrix.shape[0] == 2 else True
    try:
        result = ss.contingency.association(
            confusion_matrix, method="cramer", correction=correction
        )
        assert isinstance(result, float)
        return result
    except ValueError:
        return None


def _correlation_ratio(s1: pd.Series, s2: pd.Series) -> float | None:
    """
    Compute the Correlation Ratio for nominal-numeric association.

    References:
        - https://en.wikipedia.org/wiki/Correlation_ratio

    Note:
        ``s1`` and ``s2`` are automatically detected as being categorical or numeric,
        and handled correspondingly in the calculations.
    """
    if pd.api.types.is_string_dtype(s1) and pd.api.types.is_numeric_dtype(s2):
        categories = s1
        measurements = s2
    elif pd.api.types.is_numeric_dtype(s1) and pd.api.types.is_string_dtype(s2):
        categories = s2
        measurements = s1
    else:
        raise ValueError()

    categories, measurements = _drop_incomplete_pairs(categories, measurements)
    if categories.empty or measurements.empty:
        return None

    fcat, _ = pd.factorize(categories)
    cat_num = np.max(fcat) + 1
    y_avg_array = np.zeros(cat_num)
    n_array = np.zeros(cat_num)
    for i in range(0, cat_num):
        cat_measures = measurements[np.argwhere(fcat == i).flatten()]
        n_array[i] = len(cat_measures)
        y_avg_array[i] = np.average(cat_measures)
    y_total_avg = np.sum(np.multiply(y_avg_array, n_array)) / np.sum(n_array)
    numerator = np.sum(
        np.multiply(n_array, np.power(np.subtract(y_avg_array, y_total_avg), 2))
    )
    denominator = np.sum(np.power(np.subtract(measurements, y_total_avg), 2))
    if numerator == 0:
        eta = 0.0
    else:
        eta = np.sqrt(numerator / denominator)
    return eta


def _drop_incomplete_pairs(s1: pd.Series, s2: pd.Series) -> tuple[pd.Series, pd.Series]:
    df = pd.DataFrame({"s1": s1, "s2": s2})
    df = df.dropna(axis="index", how="any", ignore_index=True)  # type: ignore
    return (df["s1"], df["s2"])


def _missing_mask(series: pd.Series) -> pd.Series:
    """Pandas-null or the string ``MISSING`` (any case, trimmed)."""
    missing = series.isna()
    if not (
        pd.api.types.is_object_dtype(series.dtype)
        or pd.api.types.is_string_dtype(series.dtype)
        or isinstance(series.dtype, pd.CategoricalDtype)
    ):
        return missing
    token = series.astype("string").str.strip().str.upper().eq("MISSING").fillna(False)
    return missing | token


def log_high_null_columns(df: pd.DataFrame, threshold: float = 0.2) -> None:
    null_ratios = pd.Series(
        {col: _missing_mask(series).mean() for col, series in df.items()}
    ).sort_values(ascending=False)
    high_nulls = null_ratios[null_ratios > threshold]

    if high_nulls.empty:
        LOGGER.info(" No columns with more than %.0f%% null values.", threshold * 100)
    else:
        LOGGER.info(
            " Printing columns with >20% missing values to later be dropped during feature selection:"
        )
        for col, ratio in high_nulls.items():
            LOGGER.warning(
                ' Column "%s" has %.1f%% null values. ',
                col,
                ratio * 100,
            )


def compute_gateway_course_ids_and_cips(
    df_course: pd.DataFrame,
) -> tuple[list[str], list[str], bool, list[str], list[str]]:
    """
    Returns: (ids, cips, has_upper_level_gateway, lower_ids, lower_cips)
      - ids: all gateway course IDs (M/E)
      - cips: CIP 2-digit codes from LOWER-LEVEL rows only (same as lower_cips)
      - has_upper_level_gateway: True if any gateway course's course_number has first digit >= 2
        (after leading letters); works for any digit length (e.g. 10000 vs 20000).
      - lower_ids: gateway IDs where that first digit is < 2
      - lower_cips: CIP 2-digit codes for lower_ids
    """

    # ---- helpers ----
    def _s(x: pd.Series) -> pd.Series:
        """Normalize to string, strip, and remove literal 'nan' (categorical-safe)."""
        s = x.astype("string")  # cast before fillna to avoid Categorical fill errors
        s = s.fillna("")
        s = s.str.strip().replace("^nan$", "", regex=True)
        return s

    def _cip_series(x: pd.Series) -> list[str]:
        """
        Accept canonical CIP codes like '24', '24.02', '24.0201' and return unique 2-digit series (e.g., '24').
        Ignores placeholders and malformed values.
        """
        s = x.astype("string").str.strip().replace("^nan$", pd.NA, regex=True)
        # Strictly match valid CIP shapes and capture the 2-digit series as group 1
        series = (
            s.str.extract(r"^\s*(\d{2})(?:\.(\d{2})(?:\d{2})?)?\s*$", expand=True)[0]
            .dropna()
            .astype("string")
            .loc[lambda z: z.ne("")]
            .drop_duplicates()
            .tolist()
        )
        return list(series)

    def _first_digit_after_leading_letters(num: pd.Series) -> pd.Series:
        """
        First digit of the numeric part of ``course_number``, after any leading letters
        (e.g. ``ENG``) and non-digits (spaces, hyphens). Independent of how many digits
        follow: ``10000`` → 1, ``2000`` → 2, ``20000`` → 2.
        """
        s = _s(num)
        extracted = s.str.extract(r"^(?:[A-Za-z]+[^0-9]*)?(\d)", expand=True)[0]
        return pd.to_numeric(extracted, errors="coerce")

    def _starts_with_any(arr: list[str], prefixes: list[str]) -> bool:
        arr = list(arr)  # handles numpy arrays / pandas .unique()
        return len(arr) > 0 and all(
            any(str(p).upper().startswith(ch) for ch in prefixes) for p in arr
        )

    # ---- column checks ----
    required = {"math_or_english_gateway", "course_prefix", "course_number"}
    if not required.issubset(df_course.columns):
        LOGGER.warning(" ⚠️ Cannot compute key_course_ids: required columns missing.")
        return ([], [], False, [], [])

    # ---- full-length masks ----
    gate = _s(df_course["math_or_english_gateway"])
    is_gateway = gate.isin({"M", "E"})  # full-length
    if not is_gateway.any():
        LOGGER.info(" No Math/English gateway courses found.")
        return ([], [], False, [], [])

    first_digit = _first_digit_after_leading_letters(df_course["course_number"])
    upper_mask = is_gateway & first_digit.ge(2).fillna(False)
    lower_mask = is_gateway & first_digit.lt(2).fillna(False)
    has_upper_level_gateway = bool(upper_mask.any())

    # ---- IDs ----
    ids_series = (
        _s(df_course.loc[is_gateway, "course_prefix"])
        + _s(df_course.loc[is_gateway, "course_number"])
    ).str.strip()
    ids = ids_series[ids_series.ne("")].drop_duplicates().tolist()
    LOGGER.info(" Identified %d unique gateway course IDs: %s", len(ids), ids)

    lower_ids_series = (
        _s(df_course.loc[lower_mask, "course_prefix"])
        + _s(df_course.loc[lower_mask, "course_number"])
    ).str.strip()
    lower_ids = lower_ids_series[lower_ids_series.ne("")].drop_duplicates().tolist()
    LOGGER.info(
        " Identified %d lower-level (first course-number digit <2) gateway IDs.",
        len(lower_ids),
    )

    # ---- CIP extraction from LOWER rows only ----
    if "course_cip" in df_course.columns:
        lower_cips = _cip_series(df_course.loc[lower_mask, "course_cip"])
        cips = lower_cips.copy()
        if not lower_cips:
            LOGGER.warning(
                " ⚠️ 'course_cip' present but yielded no lower-level CIP codes."
            )
        else:
            LOGGER.info(
                " CIPs restricted to lower-level (first course-number digit <2) rows: %s",
                cips,
            )
    else:
        cips, lower_cips = [], []
        LOGGER.info(" No 'course_cip' column; skipping CIP extraction.")

    # ---- log upper-level anomalies (if any) ----
    if has_upper_level_gateway:
        upper_ids_series = (
            _s(df_course.loc[upper_mask, "course_prefix"])
            + _s(df_course.loc[upper_mask, "course_number"])
        ).str.strip()
        upper_ids = upper_ids_series[upper_ids_series.ne("")].drop_duplicates().tolist()
        LOGGER.warning(
            " ⚠️ Warning: courses with first course-number digit >=2 flagged as gateway "
            "(%d found). Course IDs: %s. This is unusual; contact the school for more information.",
            len(upper_ids),
            upper_ids,
        )
        LOGGER.info(
            " ✅ Lower-level IDs found: %d; lower-level CIP codes found: %d",
            len(lower_ids),
            len(lower_cips),
        )
    else:
        LOGGER.info(
            " No gateway courses with first course-number digit >=2 were detected."
        )

    # ---- prefix sanity check (compact) ----
    pref_e = (
        _s(df_course.loc[gate.eq("E"), "course_prefix"])
        .replace("", pd.NA)
        .dropna()
        .unique()
    )
    pref_m = (
        _s(df_course.loc[gate.eq("M"), "course_prefix"])
        .replace("", pd.NA)
        .dropna()
        .unique()
    )

    e_ok, m_ok = (
        _starts_with_any(pref_e, ["E", "W"]),
        _starts_with_any(pref_m, ["M", "S"]),
    )
    if e_ok and m_ok:
        LOGGER.info(" Prefix starts look correct (E/W for English, M/S for Math).")
    elif not e_ok and not m_ok:
        LOGGER.warning(
            " ⚠️ Prefixes MAY be swapped. Consider swapping E <-> M. E=%s, M=%s",
            list(pref_e),
            list(pref_m),
        )
    else:
        LOGGER.warning(
            " ⚠️ Prefixes MAY be incorrect; one group inconsistent. English OK=%s, Math OK=%s",
            e_ok,
            m_ok,
        )

    return ids, cips, has_upper_level_gateway, lower_ids, lower_cips


def log_record_drops(
    df_name: str,
    df_before: pd.DataFrame,
    df_after: pd.DataFrame,
) -> None:
    """
    Logs row counts before and after processing for cohort and course data.
    Also logs the number of dropped students and dropped course records.
    """
    n_rows_before = len(df_before)
    n_rows_after = len(df_after)
    n_rows_dropped = n_rows_before - n_rows_after

    LOGGER.info(
        " %s file: %d → %d rows (%d total records dropped) after preprocessing",
        df_name,
        n_rows_before,
        n_rows_after,
        n_rows_dropped,
    )


def log_terms(df: pd.DataFrame, col_a: str, col_b: str) -> None:
    """
    Log value counts for every non-null (``col_a``, ``col_b``) pair, sorted by both columns.
    """
    if not {col_a, col_b}.issubset(df.columns):
        LOGGER.warning(
            " ⚠️ Missing fields: '%s' or '%s' in dataframe.",
            col_a,
            col_b,
        )
        return
    pair_counts = (
        df[[col_a, col_b]]
        .dropna()
        .value_counts()
        .reset_index(name="count")
        .sort_values(by=[col_a, col_b])
    )
    LOGGER.info(
        "All %s / %s pairs with counts:\n%s",
        col_a,
        col_b,
        pair_counts.to_string(index=False),
    )


def _log_misjoined_value_counts(df: pd.DataFrame, columns: list[str]) -> None:
    """Log value counts for each column in ``columns`` that is present in ``df``."""
    for col in columns:
        if col not in df.columns:
            continue
        vc = df[col].value_counts(dropna=False)
        LOGGER.info(
            " Value counts for mismatched records in column '%s' to identify potential trends:\n%s",
            col,
            vc.to_string(),
        )


# Defaults for :func:`log_misjoined_records` (PDP-style columns; Edvise can override)
DEFAULT_MISJOINED_VALUE_COUNT_COLUMNS: tuple[str, ...] = (
    "enrollment_type",
    "enrollment_intensity_first_term",
)
DEFAULT_MISJOINED_GROUPED_COUNT_COLUMN_GROUPS: tuple[tuple[str, ...], ...] = (
    ("cohort", "cohort_term"),
    ("academic_year", "academic_term"),
)


def _log_misjoined_grouped_counts(df: pd.DataFrame, group_cols: list[str]) -> None:
    """Log group sizes when every column in ``group_cols`` exists in ``df``."""
    if not group_cols or not all(c in df.columns for c in group_cols):
        return
    label = " and ".join(group_cols)
    counts = df.groupby(group_cols, dropna=False, observed=True).size().sort_index()
    LOGGER.info(
        " Grouped counts for mismatched records by %s to identify potential trends:\n%s",
        label,
        counts.to_string(),
    )


def log_misjoined_records(
    df_cohort: pd.DataFrame,
    df_course: pd.DataFrame,
    merge_key: str = "study_id",
    *,
    value_count_columns: t.Optional[t.Sequence[str]] = None,
    grouped_count_column_groups: t.Optional[t.Sequence[t.Sequence[str]]] = None,
) -> None:
    """
    Merges raw cohort and course data, identifies misjoined student records,
    and logs value counts for mismatches to help identify possible trends.

    Args:
        df_cohort: Cohort-level student data
        df_course: Course-level student data
        merge_key: Column to join on (excluded from the duplicate-column drop on the
            course side). For PDP, callers should pass a key present in *both* frames —
            e.g. :func:`~edvise.utils.data_cleaning.resolve_misjoin_merge_key` with
            ``preferred=student_id_col_pre_val`` so raw ``study_id`` and API-validated
            inference ``student_id`` both work. After full schema validation, columns
            align with ``student_id_col``.
        value_count_columns: Columns for per-column value counts on misjoined rows.
            Defaults to :data:`DEFAULT_MISJOINED_VALUE_COUNT_COLUMNS`.
        grouped_count_column_groups: Each inner sequence is one ``groupby`` key set
            for size counts; the log label is those names joined with *and*. Defaults
            to :data:`DEFAULT_MISJOINED_GROUPED_COUNT_COLUMN_GROUPS`.
    """
    vcols = (
        list(value_count_columns)
        if value_count_columns is not None
        else list(DEFAULT_MISJOINED_VALUE_COUNT_COLUMNS)
    )
    ggroups = (
        [list(g) for g in grouped_count_column_groups]
        if grouped_count_column_groups is not None
        else [list(g) for g in DEFAULT_MISJOINED_GROUPED_COUNT_COLUMN_GROUPS]
    )
    # Drop from course any column that also exists on cohort (except the merge key)
    # so each shared name appears once, from the cohort frame.
    _overlap = (set(df_cohort.columns) & set(df_course.columns)) - {merge_key}
    _dropped_from_course = sorted(_overlap)
    LOGGER.info(
        "Dropped duplicate fields from course file in the merge: %s",
        _dropped_from_course,
    )
    df_course_slim = df_course.drop(columns=_dropped_from_course, errors="ignore")
    df_merged = df_cohort.merge(
        df_course_slim,
        on=merge_key,
        how="outer",
        indicator=True,
    )

    # Count merge results
    merge_counts = df_merged["_merge"].value_counts()
    left_only = merge_counts.get("left_only", 0)
    right_only = merge_counts.get("right_only", 0)
    both = merge_counts.get("both", 0)
    total = len(df_merged)
    total_misjoined = left_only + right_only
    pct_misjoined = (total_misjoined / total) * 100 if total else 0

    # Filter misjoined records only
    df_misjoined = df_merged[df_merged["_merge"] != "both"]

    # Log mismatch summary (custom format)
    if pct_misjoined < 0.1:
        pct_str = "<0.1%%"
    else:
        pct_str = f"{pct_misjoined:.1f}%%"

    LOGGER.warning(
        " ⚠️ inspect_misjoined_records: Found %d total misjoined records (%s of data): "
        "%d records in cohort file not found in course file, %d records in course file not found in cohort file.",
        total_misjoined,
        pct_str,
        left_only,
        right_only,
    )

    # Print misjoined ids
    misjoined_ids = df_misjoined[merge_key].dropna().unique().tolist()
    LOGGER.info(f" Misjoined student IDs: {misjoined_ids}")

    # Additional warning if mismatch is significant
    if total_misjoined > 100 or pct_misjoined > 10:
        LOGGER.warning(
            " ⚠️ inspect_misjoined_records: HIGH mismatch detected — %d records (%.1f%% of data). This is uncommon: please contact data team for further investigation.",
            total_misjoined,
            pct_misjoined,
        )

    # Log dropped student impact
    dropped_students = df_misjoined[merge_key].dropna().nunique()
    total_students = df_merged[merge_key].dropna().nunique()
    pct_dropped = (dropped_students / total_students) * 100 if total_students else 0

    # Note: PDP has enrollment_intensity_first_term; Edvise may omit — missing cols are skipped.
    _log_misjoined_value_counts(df_misjoined, vcols)
    for group_cols in ggroups:
        _log_misjoined_grouped_counts(df_misjoined, group_cols)

    pct_rollup = (
        "<0.1 percent of all students"
        if pct_dropped < 0.1
        else f"{pct_dropped:.1f}%% of all students"
    )
    LOGGER.warning(
        " ⚠️ inspect_misjoined_records: These mismatches will later result in dropping %d students (%s).",
        dropped_students,
        pct_rollup,
    )


def pct_breakdown(series: pd.Series) -> pd.Series:
    return series.value_counts(dropna=False, normalize=True).map(as_percent)


def print_column_pct_breakdowns(
    df: pd.DataFrame,
    columns: t.Mapping[str, str],
) -> None:
    """Log percent value breakdowns for ``columns`` (name -> log label)."""
    for col, label in columns.items():
        if col not in df.columns:
            LOGGER.warning(
                "⚠️ Skipping percent breakdown; column '%s' not found",
                col,
            )
            continue
        LOGGER.info(
            "Percent breakdown for %s:\n%s",
            label,
            pct_breakdown(df[col]).to_string(),
        )


def print_retention(
    df_cohort: pd.DataFrame,
    *,
    cohort_col: str = "cohort",
    retention_col: str = "retention",
) -> None:
    missing = [c for c in (cohort_col, retention_col) if c not in df_cohort.columns]
    if missing:
        LOGGER.warning(
            "⚠️ Skipping retention breakdown; missing columns: %s",
            missing,
        )
        return

    retention = df_cohort.groupby(cohort_col)[retention_col].apply(pct_breakdown)

    LOGGER.warning(
        "⚠️ Breakdown for retention by cohort: "
        "IF MOST RECENT YEAR'S SPLIT IS DISPROPORTIONATE, "
        "exclude from training by changing max_academic_year in the config!\n%s",
        retention.to_string(),
    )


def warn_null_graduation_target_columns(
    df: pd.DataFrame,
    target_cfg: t.Any,
) -> None:
    """Warn if a graduation model's ``years_to_degree_col`` is missing or all-null."""
    if target_cfg is None or getattr(target_cfg, "type_", None) != "graduation":
        return

    col = getattr(target_cfg, "years_to_degree_col", None)
    if not col:
        return

    if col not in df.columns:
        LOGGER.warning(
            "⚠️ Graduation model: target column '%s' is missing from cohort data.",
            col,
        )
        return

    null_pct = float(df[col].isna().mean())
    LOGGER.info(
        "Graduation target column '%s' null rate: %s%%",
        col,
        as_percent(null_pct),
    )
    if null_pct >= 1.0:
        LOGGER.warning(
            "⚠️ Graduation model: target column '%s' is 100%% null. "
            "Students with null years-to-degree are treated as never graduated "
            "for labeling.",
            col,
        )


def log_top_majors(
    df_cohort: pd.DataFrame,
    *,
    major_col: str = "program_of_study_term_1",
    n: int = 10,
) -> None:
    """Log the top-N values for a major / program-of-study column."""
    if major_col not in df_cohort.columns:
        LOGGER.warning(
            "⚠️ Skipping top majors; column '%s' not found",
            major_col,
        )
        return

    top_majors = df_cohort[major_col].value_counts(dropna=False).head(n)
    LOGGER.info(
        " Top majors (%s): \n%s ",
        major_col,
        top_majors.to_string(),
    )


def validate_ids_terms_consistency(
    student_df: t.Optional[pd.DataFrame],
    semester_df: pd.DataFrame,
    course_df: pd.DataFrame,
    *,
    id_col: str = "student_id",
    sem_col: str = "semester_code",
    student_id_col: t.Optional[str] = None,
) -> t.Dict[str, t.Any]:
    """
    Check key-level and ID-level consistency between Course, Semester and Student.

    Returns:
    {
        "summary": {....},
        "unmatched_course_side": DataFrame[(id, sem)],
        "unmatched_semester_side": DataFrame[(id, sem)],
        "course_ids_not_in_semester": DataFrame[id],
        "course_ids_not_in_student": DataFrame[id],
        "semester_ids_not_in_student": DataFrame[id],
        "course_terms_not_in_semester_terms": DataFrame[sem],
        "null_course_keys": DataFrame[(id, sem)],
        "null_semester_keys": DataFrame[(id, sem)],
    }
    """
    student_id_col = student_id_col or id_col
    c_keys = course_df[[id_col, sem_col]].copy()
    s_keys = semester_df[[id_col, sem_col]].copy()

    st = None
    if student_df is not None:
        st = student_df[[student_id_col]].drop_duplicates().copy()
        if student_id_col != id_col:
            st = st.rename(columns={student_id_col: id_col})

    null_course_keys = course_df.loc[
        course_df[id_col].isna() | course_df[sem_col].isna(),
        [id_col, sem_col],
    ].drop_duplicates()

    null_semester_keys = semester_df.loc[
        semester_df[id_col].isna() | semester_df[sem_col].isna(),
        [id_col, sem_col],
    ].drop_duplicates()

    course_keys = c_keys.drop_duplicates()
    sem_keys = s_keys.drop_duplicates()

    unmatched_course_side = (
        course_keys.merge(sem_keys, on=[id_col, sem_col], how="left", indicator=True)
        .loc[lambda df: df["_merge"].eq("left_only"), [id_col, sem_col]]
        .sort_values([id_col, sem_col])
        .reset_index(drop=True)
    )

    unmatched_semester_side = (
        sem_keys.merge(course_keys, on=[id_col, sem_col], how="left", indicator=True)
        .loc[lambda df: df["_merge"].eq("left_only"), [id_col, sem_col]]
        .sort_values([id_col, sem_col])
        .reset_index(drop=True)
    )

    course_ids = course_df[[id_col]].dropna().drop_duplicates()
    semester_ids = semester_df[[id_col]].dropna().drop_duplicates()

    course_ids_not_in_semester = (
        course_ids.merge(semester_ids, on=id_col, how="left", indicator=True)
        .loc[lambda df: df["_merge"].eq("left_only"), [id_col]]
        .sort_values(id_col)
        .reset_index(drop=True)
    )

    if st is not None:
        course_ids_not_in_student = (
            course_ids.merge(st, on=id_col, how="left", indicator=True)
            .loc[lambda df: df["_merge"].eq("left_only"), [id_col]]
            .sort_values(id_col)
            .reset_index(drop=True)
        )
        semester_ids_not_in_student = (
            semester_ids.merge(st, on=id_col, how="left", indicator=True)
            .loc[lambda df: df["_merge"].eq("left_only"), [id_col]]
            .sort_values(id_col)
            .reset_index(drop=True)
        )
    else:
        course_ids_not_in_student = pd.DataFrame(columns=[id_col])
        semester_ids_not_in_student = pd.DataFrame(columns=[id_col])

    course_terms = set(course_df[sem_col].dropna().unique())
    semester_terms = set(semester_df[sem_col].dropna().unique())
    course_terms_missing = sorted(course_terms - semester_terms)
    course_terms_not_in_semester_terms = pd.DataFrame({sem_col: course_terms_missing})

    summary = {
        "total_semesters_in_semester_file": int(len(semester_df)),
        "unique_student_semesters_in_courses": int(len(course_keys)),
        "unmatched_course_keys": int(len(unmatched_course_side)),
        "unmatched_semester_keys": int(len(unmatched_semester_side)),
        "course_ids_not_in_semester": int(len(course_ids_not_in_semester)),
        "course_ids_not_in_student": int(len(course_ids_not_in_student)),
        "semester_ids_not_in_student": int(len(semester_ids_not_in_student)),
        "course_terms_not_in_semester_terms": int(
            len(course_terms_not_in_semester_terms)
        ),
        "course_rows_with_null_keys": int(len(null_course_keys)),
        "semester_rows_with_null_keys": int(len(null_semester_keys)),
    }

    return {
        "summary": summary,
        "unmatched_course_side": unmatched_course_side,
        "unmatched_semester_side": unmatched_semester_side,
        "course_ids_not_in_semester": course_ids_not_in_semester,
        "course_ids_not_in_student": course_ids_not_in_student,
        "semester_ids_not_in_student": semester_ids_not_in_student,
        "course_terms_not_in_semester_terms": course_terms_not_in_semester_terms,
        "null_course_keys": null_course_keys,
        "null_semester_keys": null_semester_keys,
    }


def find_dupes(df: pd.DataFrame, primary_keys: list[str]) -> pd.DataFrame:
    """
    Find duplicate rows by key columns and print a summary of column-level conflicts
    within duplicate groups.

    Returns
    -------
    dupes : pd.DataFrame
        All rows involved in duplicate key groups (sorted by student_id)
    """
    dupes = df[df.duplicated(subset=primary_keys, keep=False)].copy()

    # Always sort by student_id (guard in case column missing)
    if "student_id" in dupes.columns:
        dupes = dupes.sort_values("student_id", ignore_index=True)

    total_rows = len(df)
    dupe_rows = len(dupes)
    pct_dupes = (dupe_rows / total_rows * 100) if total_rows > 0 else 0.0

    print(
        f"{dupe_rows} duplicate rows based on {primary_keys} "
        f"({pct_dupes:.2f}% of {total_rows} total rows)"
    )

    if dupes.empty:
        conflicts = pd.DataFrame(columns=["column", "pct_conflicting_groups"])
        print(conflicts)
        return dupes

    grp = dupes.groupby(primary_keys, dropna=False)

    # does each column conflict within each dup group?
    conflict = grp.nunique(dropna=False) > 1

    # keep only groups with at least one conflict
    conflict = conflict[conflict.any(axis=1)]

    if conflict.empty:
        conflicts = pd.DataFrame(columns=["column", "pct_conflicting_groups"])
        print(conflicts)
        return dupes

    conflicts = (
        conflict.mean()
        .mul(100)
        .rename("pct_conflicting_groups")
        .reset_index()
        .rename(columns={"index": "column"})
        .sort_values("pct_conflicting_groups", ascending=False)
        .reset_index(drop=True)
    )

    print(conflicts)
    return dupes


def check_earned_vs_attempted(
    df: pd.DataFrame,
    *,
    earned_col: str,
    attempted_col: str,
) -> t.Dict[str, pd.DataFrame]:
    """
    CUSTOM SCHOOL FUNCTION

    Row-wise checks that:
      1. credits_earned <= credits_attempted
      2. credits_earned = 0 when credits_attempted = 0
    """
    earned = pd.to_numeric(df[earned_col], errors="coerce")
    attempted = pd.to_numeric(df[attempted_col], errors="coerce")

    earned_gt_attempted = earned > attempted
    earned_when_no_attempt = (attempted == 0) & (earned > 0)
    mask = earned_gt_attempted | earned_when_no_attempt

    anomalies = df[mask].copy()
    anomalies["earned_gt_attempted"] = earned_gt_attempted[mask]
    anomalies["earned_when_no_attempt"] = earned_when_no_attempt[mask]

    total_rows = len(df)
    n_earned_gt = int(earned_gt_attempted.sum())
    n_earned_no_attempt = int(earned_when_no_attempt.sum())
    n_total = int(mask.sum())
    summary = pd.DataFrame(
        {
            "earned_gt_attempted": [n_earned_gt],
            "earned_gt_attempted_pct": [
                round(100 * n_earned_gt / total_rows, 2) if total_rows else 0
            ],
            "earned_when_no_attempt": [n_earned_no_attempt],
            "earned_when_no_attempt_pct": [
                round(100 * n_earned_no_attempt / total_rows, 2) if total_rows else 0
            ],
            "total_anomalous_rows": [n_total],
            "total_anomalous_rows_pct": [
                round(100 * n_total / total_rows, 2) if total_rows else 0
            ],
        }
    )

    return {"anomalies": anomalies, "summary": summary}


def log_semester_reconciliation_summary(
    *,
    logger: logging.Logger,
    merged: pd.DataFrame,
    agg: pd.DataFrame,
    s: pd.DataFrame,
    id_col: str,
    sem_col: str,
    sem_has_attempted: bool,
    sem_has_earned: bool,
    diff_attempted_col: str = "diff_attempted",
    match_attempted_col: str = "match_attempted",
    diff_earned_col: str = "diff_earned",
    match_earned_col: str = "match_earned",
) -> None:
    """
    Log a concise, consistent reconciliation report.

    Assumes:
      - s is the semester slice used for merge (has id_col, sem_col)
      - agg is course aggregates (has id_col, sem_col)
      - merged is s merged with agg and has:
          has_course_rows, diff_* and match_* cols (as available)
    """
    total_sem_rows = int(len(s))
    mismatch_mask = pd.Series(False, index=merged.index)

    if sem_has_attempted and match_attempted_col in merged.columns:
        mismatch_mask |= ~merged[match_attempted_col].fillna(True)

    if sem_has_earned and match_earned_col in merged.columns:
        mismatch_mask |= ~merged[match_earned_col].fillna(True)

    mismatch_rows = int(mismatch_mask.sum())
    mismatch_rate = mismatch_rows / total_sem_rows if total_sem_rows else 0.0

    no_course_rows = (
        int((~merged["has_course_rows"]).sum())
        if "has_course_rows" in merged.columns
        else 0
    )

    logger.warning(
        "Semester reconciliation: rows=%d, mismatches=%d (%.1f%%), semester_rows_without_course_rows=%d",
        total_sem_rows,
        mismatch_rows,
        100 * mismatch_rate,
        no_course_rows,
    )

    LOGGER.warning(
        "Semester reconciliation scope: %d student-semester rows compared; raw key coverage verified prior to aggregation",
        total_sem_rows,
    )

    def _log_credit_diff(label: str, diff_col: str, match_col: str) -> None:
        if diff_col not in merged.columns or match_col not in merged.columns:
            return

        mism = int((~merged[match_col].fillna(True)).sum())
        neg = int((merged[diff_col] < 0).sum())
        pos = int((merged[diff_col] > 0).sum())

        logger.warning(
            " - %s: mismatches=%d (%.1f%%); direction sem>courses=%d, courses>sem=%d; abs_diff median=%.1f, p90=%.1f, max=%.1f",
            label,
            mism,
            100 * mism / total_sem_rows if total_sem_rows else 0.0,
            neg,
            pos,
            float(merged[diff_col].abs().median()),
            float(merged[diff_col].abs().quantile(0.90)),
            float(merged[diff_col].abs().max()),
        )

    if sem_has_attempted:
        _log_credit_diff("Attempted credits", diff_attempted_col, match_attempted_col)

    if sem_has_earned:
        _log_credit_diff("Earned credits", diff_earned_col, match_earned_col)


def validate_credit_consistency(
    course_df: pd.DataFrame,
    semester_df: t.Optional[pd.DataFrame] = None,
    cohort_df: t.Optional[pd.DataFrame] = None,
    *,
    id_col: str = "student_id",
    sem_col: str = "semester",
    course_credits_attempted_col: str = "credits_attempted",
    course_credits_earned_col: str = "credits_earned",
    semester_credits_attempted_col: str = "number_of_semester_credits_attempted",
    semester_credits_earned_col: str = "number_of_semester_credits_earned",
    semester_courses_count_col: str = "number_of_semester_courses_enrolled",
    cohort_credits_attempted_col: str = "inst_tot_credits_attempted",
    cohort_credits_earned_col: str = "inst_tot_credits_earned",
    credit_tol: float = 0.0,
) -> t.Dict[str, t.Any]:
    LOGGER.info(
        "Starting credit consistency validation "
        "(course_df=%d rows, semester_df=%s, cohort_df=%s)",
        len(course_df),
        "provided" if semester_df is not None else "None",
        "provided" if cohort_df is not None else "None",
    )

    # -------------------------------------------------------
    # Resolve course credit column names
    # -------------------------------------------------------
    resolved_attempted = (
        course_credits_attempted_col
        if course_credits_attempted_col in course_df.columns
        else "course_credits_attempted"
        if "course_credits_attempted" in course_df.columns
        else None
    )

    resolved_earned = (
        course_credits_earned_col
        if course_credits_earned_col in course_df.columns
        else "course_credits_earned"
        if "course_credits_earned" in course_df.columns
        else None
    )

    has_course_credit_cols = (
        resolved_attempted is not None and resolved_earned is not None
    )

    # =======================================================
    # A) COURSE-LEVEL CHECKS
    # =======================================================
    course_anomalies = None
    course_anomalies_summary = None

    if has_course_credit_cols:
        LOGGER.info("Running course-level earned <= attempted checks")

        cchk = course_df[
            [c for c in [id_col, sem_col] if c in course_df.columns]
            + [resolved_attempted, resolved_earned]
        ].copy()

        cchk[resolved_attempted] = pd.to_numeric(
            cchk[resolved_attempted], errors="coerce"
        )
        cchk[resolved_earned] = pd.to_numeric(cchk[resolved_earned], errors="coerce")

        cchk["diff"] = cchk[resolved_earned] - cchk[resolved_attempted]
        cchk["earned_exceeds_attempted"] = cchk["diff"] > credit_tol
        cchk["attempted_negative"] = cchk[resolved_attempted] < 0
        cchk["earned_negative"] = cchk[resolved_earned] < 0

        course_anomalies = cchk.loc[
            cchk["earned_exceeds_attempted"]
            | cchk["attempted_negative"]
            | cchk["earned_negative"]
        ]

        total_course_rows = len(cchk)
        n_anomalies = int(len(course_anomalies))
        course_anomalies_summary = {
            "rows_checked": total_course_rows,
            "rows_with_anomalies": n_anomalies,
            "pct_of_data": round(100 * n_anomalies / total_course_rows, 2)
            if total_course_rows
            else 0,
        }

        if len(course_anomalies) > 0:
            LOGGER.warning(
                "Detected %d course-level anomalies (%.2f%% of course data)",
                len(course_anomalies),
                course_anomalies_summary["pct_of_data"],
            )
        else:
            LOGGER.info("No course-level credit anomalies detected")

    # =======================================================
    # B) SEMESTER RECONCILIATION
    # =======================================================
    mismatches = None
    merged = None
    reconciliation_summary = None

    if (
        semester_df is not None
        and has_course_credit_cols
        and id_col in course_df.columns
        and sem_col in course_df.columns
        and id_col in semester_df.columns
        and sem_col in semester_df.columns
    ):
        LOGGER.info("Reconciling semester aggregates with course data")

        sem_has_attempted = semester_credits_attempted_col in semester_df.columns
        sem_has_earned = semester_credits_earned_col in semester_df.columns
        sem_has_count = semester_courses_count_col in semester_df.columns

        c = course_df[[id_col, sem_col, resolved_attempted, resolved_earned]].copy()
        c[resolved_attempted] = pd.to_numeric(c[resolved_attempted], errors="coerce")
        c[resolved_earned] = pd.to_numeric(c[resolved_earned], errors="coerce")

        s_cols = [id_col, sem_col]
        if sem_has_attempted:
            s_cols.append(semester_credits_attempted_col)
        if sem_has_earned:
            s_cols.append(semester_credits_earned_col)
        if sem_has_count:
            s_cols.append(semester_courses_count_col)

        s = semester_df[s_cols].copy()

        agg = (
            c.groupby([id_col, sem_col], dropna=False)
            .agg(
                course_sum_attempted=(resolved_attempted, "sum"),
                course_sum_earned=(resolved_earned, "sum"),
                course_count=(resolved_attempted, "size"),
            )
            .reset_index()
        )

        merged = s.merge(agg, on=[id_col, sem_col], how="left", indicator="_merge")
        merged["has_course_rows"] = merged["_merge"] == "both"

        if sem_has_attempted:
            merged["diff_attempted"] = merged["course_sum_attempted"] - pd.to_numeric(
                merged[semester_credits_attempted_col], errors="coerce"
            )
            merged["match_attempted"] = merged["diff_attempted"].abs() <= credit_tol

        if sem_has_earned:
            merged["diff_earned"] = merged["course_sum_earned"] - pd.to_numeric(
                merged[semester_credits_earned_col], errors="coerce"
            )
            merged["match_earned"] = merged["diff_earned"].abs() <= credit_tol

        mismatch_mask = pd.Series(False, index=merged.index)
        if sem_has_attempted:
            mismatch_mask |= ~merged["match_attempted"].fillna(True)
        if sem_has_earned:
            mismatch_mask |= ~merged["match_earned"].fillna(True)

        mismatches = merged.loc[mismatch_mask]

        total_sem = int(len(s))
        n_mismatched = int(len(mismatches))
        reconciliation_summary = {
            "total_semester_rows": total_sem,
            "mismatched_rows": n_mismatched,
            "pct_of_data": round(100 * n_mismatched / total_sem, 2) if total_sem else 0,
        }

        # 🔹 Clean summary logging
        log_semester_reconciliation_summary(
            logger=LOGGER,
            merged=merged,
            agg=agg,
            s=s,
            id_col=id_col,
            sem_col=sem_col,
            sem_has_attempted=sem_has_attempted,
            sem_has_earned=sem_has_earned,
        )

    # =======================================================
    # C) COHORT CHECKS
    # =======================================================
    cohort_anomalies = None
    cohort_anomalies_summary = None

    if (
        cohort_df is not None
        and cohort_credits_attempted_col in cohort_df.columns
        and cohort_credits_earned_col in cohort_df.columns
    ):
        LOGGER.info("Running cohort-level earned <= attempted checks")

        cohort_checks = check_earned_vs_attempted(
            cohort_df,
            earned_col=cohort_credits_earned_col,
            attempted_col=cohort_credits_attempted_col,
        )

        cohort_anomalies = cohort_checks.get("anomalies")
        cohort_anomalies_summary = cohort_checks.get("summary")

        if isinstance(cohort_anomalies, pd.DataFrame) and len(cohort_anomalies) > 0:
            pct = None
            if (
                cohort_anomalies_summary is not None
                and isinstance(cohort_anomalies_summary, pd.DataFrame)
                and "total_anomalous_rows_pct" in cohort_anomalies_summary.columns
            ):
                pct = cohort_anomalies_summary["total_anomalous_rows_pct"].iloc[0]
            if pct is not None:
                LOGGER.warning(
                    "Detected %d cohort-level anomalies (%.2f%% of cohort data)",
                    len(cohort_anomalies),
                    pct,
                )
            else:
                LOGGER.warning(
                    "Detected %d cohort-level anomalies", len(cohort_anomalies)
                )
        else:
            LOGGER.info("No cohort-level credit anomalies detected")

    # =======================================================
    # Final Summary
    # =======================================================
    LOGGER.info(
        "Credit validation summary: course_anomalies=%d, semester_mismatches=%s, cohort_anomalies=%s",
        0 if course_anomalies is None else int(len(course_anomalies)),
        "skipped" if mismatches is None else int(len(mismatches)),
        "skipped" if cohort_anomalies is None else int(len(cohort_anomalies)),
    )

    return {
        "course_anomalies": course_anomalies,
        "course_anomalies_summary": course_anomalies_summary,
        "reconciliation_summary": reconciliation_summary,
        "reconciliation_mismatches": mismatches,
        "reconciliation_merged_detail": merged,
        "cohort_anomalies": cohort_anomalies,
        "cohort_anomalies_summary": cohort_anomalies_summary,
    }


def check_pf_grade_consistency(
    df,
    grade_col="grade",
    pf_col="pass_fail_flag",
    credits_col="credits_earned",
    *,
    # TODO: add these to the config and allow for customization
    # change to no default values
    passing_grades=(
        "P",
        "P*",
        "A",
        "A-",
        "B+",
        "B",
        "B-",
        "C+",
        "C",
        "C-",
        "D+",
        "D",
        "D-",
    ),
    failing_grades=(
        "F",
        "E",
        "^E",
        "F*",
        "REF",
        "NR",
        "W",
        "W*",
        "I",
    ),
    pass_flags=("P",),
    fail_flags=("F",),
):
    """
    CUSTOM SCHOOL FUNCTION

    Checks that:
      1. Students NEVER earn credits for failing grades.
      2. Students DO always earn credits for passing grades.
      3. Grade and pass_fail_flag are consistent.

    Returns (anomalies_df, summary_df)
    """
    LOGGER.info(
        "Running PF/grade consistency checks "
        "(rows=%d, grade_col=%s, pf_col=%s, credits_col=%s)",
        len(df),
        grade_col,
        pf_col,
        credits_col,
    )

    out = df.copy()

    # Normalize
    g = out[grade_col].astype(str).str.strip().str.upper()
    pf = out[pf_col].astype(str).str.strip().str.upper()
    credits = pd.to_numeric(out[credits_col], errors="coerce")  # keep NaNs as NaN
    LOGGER.debug(
        "Normalized grade/PF/credits (non-null counts: grade=%d, pf=%d, credits=%d)",
        g.notna().sum(),
        pf.notna().sum(),
        credits.notna().sum(),
    )

    # Pass/fail from grade (for disagreement only)
    pfg = pd.Series(
        np.where(
            g.isin(passing_grades),
            True,
            np.where(g.isin(failing_grades), False, np.nan),
        ),
        index=out.index,
        dtype="object",
    )

    # Pass/fail from flag (drives credit rules)
    pff = pd.Series(
        np.where(
            pf.isin(pass_flags), True, np.where(pf.isin(fail_flags), False, np.nan)
        ),
        index=out.index,
        dtype="object",
    )

    LOGGER.debug(
        "Derived PF indicators (from grade: pass=%d fail=%d unknown=%d; "
        "from flag: pass=%d fail=%d unknown=%d)",
        int((pfg == True).sum()),
        int((pfg == False).sum()),
        int(pfg.isna().sum()),
        int((pff == True).sum()),
        int((pff == False).sum()),
        int(pff.isna().sum()),
    )

    # ----------------------------
    # Rule checks
    # ----------------------------
    rows_with_earned_with_failing_pf = (pff == False) & credits.notna() & (credits > 0)
    rows_with_no_credits_with_passing = (pff == True) & credits.notna() & (credits == 0)
    rows_with_grade_pf_disagree = pfg.notna() & pff.notna() & (pfg != pff)

    LOGGER.debug(
        "Rule violations: earned_with_failing_pf=%d, "
        "no_credits_with_passing=%d, grade_pf_disagree=%d",
        int(rows_with_earned_with_failing_pf.sum()),
        int(rows_with_no_credits_with_passing.sum()),
        int(rows_with_grade_pf_disagree.sum()),
    )
    # Collect anomalies
    mask = (
        rows_with_earned_with_failing_pf
        | rows_with_no_credits_with_passing
        | rows_with_grade_pf_disagree
    )
    anomalies = out.loc[mask].copy()
    anomalies["earned_with_failing_grade"] = rows_with_earned_with_failing_pf.loc[
        anomalies.index
    ]
    anomalies["no_credits_with_passing_grade"] = rows_with_no_credits_with_passing.loc[
        anomalies.index
    ]
    anomalies["grade_pf_disagree"] = rows_with_grade_pf_disagree.loc[anomalies.index]

    # Summary
    total_rows = len(df)
    n_earned_failing = int(rows_with_earned_with_failing_pf.sum())
    n_no_credits_passing = int(rows_with_no_credits_with_passing.sum())
    n_grade_pf_disagree = int(rows_with_grade_pf_disagree.sum())
    n_total = int(mask.sum())
    summary = pd.DataFrame(
        {
            "earned_with_failing_grade": [n_earned_failing],
            "earned_with_failing_grade_pct": [
                round(100 * n_earned_failing / total_rows, 2) if total_rows else 0
            ],
            "no_credits_with_passing_grade": [n_no_credits_passing],
            "no_credits_with_passing_grade_pct": [
                round(100 * n_no_credits_passing / total_rows, 2) if total_rows else 0
            ],
            "grade_pf_disagree": [n_grade_pf_disagree],
            "grade_pf_disagree_pct": [
                round(100 * n_grade_pf_disagree / total_rows, 2) if total_rows else 0
            ],
            "total_anomalous_rows": [n_total],
            "total_anomalous_rows_pct": [
                round(100 * n_total / total_rows, 2) if total_rows else 0
            ],
        }
    )

    if summary["total_anomalous_rows"].iloc[0] > 0:
        LOGGER.warning(
            "Detected %d PF/grade consistency anomalies (%.2f%% of data)",
            summary["total_anomalous_rows"].iloc[0],
            summary["total_anomalous_rows_pct"].iloc[0],
        )
    else:
        LOGGER.info("No PF/grade consistency anomalies detected")

    LOGGER.debug("PF/grade anomaly summary:\n%s", summary)
    return anomalies, summary


def log_grade_distribution(df_course: pd.DataFrame, grade_col: str = "grade") -> None:
    """
    Logs value counts of the 'grade' column and flags if 'M' grades exceed 5%.
    Also flags when grades contain only status codes (P, F, I, W, A, M, O) and no numeric grades.

    Args:
        df (pd.DataFrame): The course or student dataset.
        grade_col (str): Name of the grade column to analyze (default is "grade").

    Logs:
        - Value counts for all grades
        - Percentage of 'M' grades
        - Warning if 'M' grades exceed 5% of all non-null grades
        - Warning if no numeric grades exist (only status-only grades like P, F, I, W, A, M, O)
    """
    # Status-only grades: P=Pass, F=Fail, I=Incomplete, W=Withdraw, A=Audit, M=Missing, O=Other.
    status_only_grades = frozenset({"P", "F", "I", "W", "A", "M", "O"})
    gpa_letter_grades = frozenset(
        {"A", "A-", "B+", "B", "B-", "C+", "C", "C-", "D+", "D", "D-"}
    )

    def grade_is_numeric(val: t.Any) -> bool:
        """True if grade has a numeric GPA equivalent (float or GPA letter)."""
        if pd.isna(val):
            return False
        s = str(val).strip().upper()
        if not s:
            return False
        if s in status_only_grades:
            return False
        coerced = pd.to_numeric(s, errors="coerce")
        if not pd.isna(coerced):
            return True
        if s in gpa_letter_grades:
            return True
        return False

    resolved_grade_col = validate_optional_column(
        df_course, grade_col, "grade", logger=LOGGER
    )
    if resolved_grade_col is None:
        return

    grade_counts = df_course[resolved_grade_col].value_counts(dropna=False).sort_index()
    total_grades = df_course[resolved_grade_col].notna().sum()

    LOGGER.info("Grade value counts:\n%s", grade_counts.to_string())

    if "M" in grade_counts.index and total_grades > 0:
        m_count = grade_counts["M"]
        m_pct = (m_count / total_grades) * 100

        if m_pct > 5:
            LOGGER.warning(
                "High proportion of 'M' grades: %d (%.1f%% of non-null grades). Consider reaching out to schoool for additional information.",
                m_count,
                m_pct,
            )
        else:
            LOGGER.info("'M' grades: %d (%.1f%% of non-null grades).", m_count, m_pct)
    else:
        LOGGER.info("'M' grade not found or no valid grade data available.")

    if total_grades > 0:
        grades_series = (
            df_course[resolved_grade_col].astype("string").str.strip().str.upper()
        )
        any_numeric = grades_series.apply(grade_is_numeric).any()
        if not any_numeric:
            unique_vals = sorted(grades_series.dropna().unique())
            LOGGER.warning(
                "No numeric grades detected. Grades are only status codes (e.g. P=Pass, F=Fail, "
                "I=Incomplete, W=Withdraw, A=Audit, M=Missing, O=Other). Unique values: %s. "
                "Analytics that depend on numeric course grades (e.g. GPA, mean grade) will be unusable.",
                unique_vals,
            )


def order_terms(
    df: pd.DataFrame, term_col: str, season_order: dict[str, int] | None = None
) -> pd.DataFrame:
    """
    CUSTOM SCHOOL FUNCTION

    Make df[term_col] an ordered categorical based on Season + Year.
    Expects terms like 'Spring 2024', 'Fall 2023', etc.
    Compatible with CleanSpec.term_order_fn(df, term_col).

    Args:
        df: DataFrame containing the term column
        term_col: Name of the column containing term strings
        season_order: Optional dict mapping season names to sort order.
                     Defaults to Spring=1, Summer=2, Fall=3, Winter=4
    """
    if term_col not in df.columns:
        return df

    if season_order is None:
        season_order = {"Spring": 1, "Summer": 2, "Fall": 3, "Winter": 4}

    out = df.copy()
    out[term_col] = out[term_col].astype("string")

    unique_terms = out[term_col].dropna().unique()
    if len(unique_terms) == 0:
        return out

    sorted_terms = sorted(
        unique_terms, key=lambda term: _parse_term(term, season_order)
    )

    out[term_col] = pd.Categorical(
        out[term_col],
        categories=sorted_terms,
        ordered=True,
    )

    LOGGER.info(
        "term_order_fn: term_col=%s, categories=%s",
        term_col,
        list(out[term_col].cat.categories),
    )
    return out


def _parse_term(term: str, season_order: dict[str, int]) -> tuple[int, int]:
    """
    Parse a term string like 'Spring 2024' into (year, season_rank) for sorting.

    Returns (9999, 999) for invalid/NA terms to push them to the end.
    """
    if pd.isna(term):
        return (9999, 999)

    parts = str(term).strip().split()
    if len(parts) != 2:
        return (9999, 999)

    season, year = parts
    try:
        year_int = int(year)
    except ValueError:
        year_int = 9999

    return (year_int, season_order.get(season, 999))


def convert_numeric_columns(df, columns):
    """
    CUSTOM SCHOOL FUNCTION

    Converts string-based numeric columns to a numeric dtype for plotting purposes ONLY
    (we want to maintain dtypes in our modeling dataframe, so ONLY use this for help with EDA).

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame containing the columns to clean.
    columns : list of str
        List of column names to clean and convert.

    Returns
    -------
    pd.DataFrame
        DataFrame with specified columns cleaned and converted to numeric.
    """
    df = df.copy()
    for col in columns:
        s = df[col].astype(str).str.strip()
        s = s.str.replace(",", "", regex=False)  # remove commas
        s = s.str.replace(
            r"[^\d.\-]", "", regex=True
        )  # keep only digits, dot (decimals), dash (negative sign)
        df[col] = pd.to_numeric(s, errors="coerce")
    return df


def check_variable_missingness(
    df: pd.DataFrame,
    var_list: list[str],
    null_threshold_pct: float = 50.0,
) -> None:
    """
    Log missingness diagnostics for variables.

    For each variable in `var_list`, this function:
    - Verifies the column exists in the DataFrame.
    - Logs the percentage distribution of all values, including NaNs and "MISSING".
    - Flags variables whose share of null or "MISSING" values meets or exceeds
      the specified null threshold.

    This function is intended for exploratory data validation and bias auditing.
    It does not modify the input DataFrame and does not return any values.

    Parameters
    ----------
    df : pandas.DataFrame
        Input DataFrame containing bias-related variables to be checked.
    var_list : list of str, optional
        List of column names to inspect for value distribution and missingness.
    null_threshold_pct : float, optional
        Percentage threshold for missing values at or above which a warning
        is logged. Default is 50.0.

    Returns
    -------
    None
        All results are reported via logging.
    """

    LOGGER.info(" Missing Variable Check: ")

    for var in var_list:
        if var not in df.columns:
            LOGGER.warning(f"\n⚠️  MISSING COLUMN: '{var}' not found in DataFrame")
            continue

        LOGGER.info(f"\n--- {var} ---")

        pct_counts = (
            df[var].value_counts(dropna=False, normalize=True).mul(100).round(2)
        )
        null_pct = round(100 * float(_missing_mask(df[var]).mean()), 2)

        for value, pct in pct_counts.items():
            label = "NaN" if pd.isna(value) else value
            LOGGER.info(f"{label}: {pct}%")

        if null_pct >= null_threshold_pct:
            LOGGER.warning(
                f"⚠️  NOTE: >={null_threshold_pct}% missingness in '{var}' "
                f"({null_pct}% nulls; threshold = {null_threshold_pct}%)"
            )


def check_bias_variables(
    df: pd.DataFrame,
    bias_vars: list[str] | None = None,
) -> None:
    if bias_vars is None:
        bias_vars = DEFAULT_BIAS_VARS
    LOGGER.info("Check Bias Variables Missingness")
    check_variable_missingness(df, bias_vars)


def duplicate_conflict_columns(
    df: pd.DataFrame, primary_keys: list[str]
) -> pd.DataFrame:
    dup = df[df.duplicated(subset=primary_keys, keep=False)]

    if dup.empty:
        return pd.DataFrame(columns=["column", "pct_conflicting_groups"])

    grp = dup.groupby(primary_keys, dropna=False)

    # For each group + column: does this column conflict?
    conflict = grp.nunique(dropna=False) > 1

    # Keep only groups that have *any* conflict
    conflict = conflict[conflict.any(axis=1)]

    if conflict.empty:
        return pd.DataFrame(columns=["column", "pct_conflicting_groups"])

    # Percent of conflicting groups where each column conflicts
    pct = conflict.mean().mul(100)

    return (
        pct.rename("pct_conflicting_groups")
        .reset_index()
        .rename(columns={"index": "column"})
        .sort_values("pct_conflicting_groups", ascending=False)
        .reset_index(drop=True)
    )


class EdaSummary:
    """
    Provides summary statistics and analysis for student cohort and course data.

    This class encapsulates EDA (Exploratory Data Analysis) calculations that can be
    used across multiple contexts: dashboards, reports, and API endpoints.

    Args:
        df_cohort: DataFrame containing cohort/student-level data
        df_course: Optional DataFrame containing course-level data
    """

    @staticmethod
    def _pell_recipient_yes_no(series: pd.Series) -> pd.Series:
        """
        Map raw ``pell_status_first_year`` values to recipient labels.

        Only ``Y`` / ``YES`` (case-insensitive, trimmed) count as recipients; every other
        value, including missing, ``N``, ``UK``, and other unknown codes, is non-recipient.
        """
        s = series.astype("string").fillna("").str.strip().str.upper()
        return pd.Series(
            np.where(s.isin(("Y", "YES")), "Yes", "No"), index=series.index
        )

    @staticmethod
    def required_columns(
        *,
        cohort: list[str] | None = None,
        course: list[str] | None = None,
    ) -> t.Callable[[t.Callable[..., t.Any]], t.Callable[..., t.Any]]:
        """
        Decorator for EdaSummary methods that require specific columns.

        Logs a warning and returns None if required columns are missing.
        """

        def decorator(func):
            @wraps(func)
            def wrapper(self, *args, **kwargs):
                required_map = {
                    "cohort": (cohort or [], "df_cohort"),
                    "course": (course or [], "df_course"),
                }

                for label, (cols, df_attr) in required_map.items():
                    if not cols:
                        continue
                    df = getattr(self, df_attr, None)
                    if df is None:
                        LOGGER.warning(
                            "%s: could not compute because %s is missing",
                            func.__name__,
                            df_attr,
                        )
                        return None
                    missing = [c for c in cols if c not in df.columns]
                    if missing:
                        LOGGER.warning(
                            "%s: could not compute because missing %s columns: %s",
                            func.__name__,
                            label,
                            missing,
                        )
                        return None

                return func(self, *args, **kwargs)

            return wrapper

        return decorator

    def __init__(
        self,
        df_cohort: pd.DataFrame,
        df_course: pd.DataFrame | None = None,
        *,
        min_num_credits_full_time: float = DEFAULT_MIN_NUM_CREDITS_FULL_TIME,
    ):
        """
        Initialize EdaSummary with cohort and course data.

        Args:
            df_cohort: DataFrame containing cohort/student data with columns like
                'student_id', 'enrollment_type', 'gpa_group_year_1', etc.
                ES column names (e.g. ``learner_id``, ``entry_year``) are aliased
                to the PDP names chart methods expect. ES ``enrollment_type``
                labels (e.g. ``Transfer``) are normalized to PDP categories.
            df_course: Optional DataFrame containing course data. When present and
                cohort lacks year-1 GPA / first-term intensity, those fields are
                derived from entry-year / entry-term course rows.
            min_num_credits_full_time: Credit cutoff used when deriving
                ``enrollment_intensity_first_term`` (default 12).
        """
        aliased = normalize_eda_enrollment_type_values(
            normalize_eda_cohort_columns(df_cohort)
        )
        self.df_cohort = enrich_eda_cohort_year1_features(
            aliased,
            df_course,
            min_num_credits_full_time=min_num_credits_full_time,
        )
        self.df_course = df_course

    def cohort_years(self, formatted: bool = True) -> list[str]:
        """
        Get the unique cohort years from the cohort data, sorted.
        If formatted is True, return the years as "YYYY - YYYY" format.
        Otherwise, return the years as "YYYY-YYYY" format.
        """

        years = (
            self.df_cohort["cohort"]
            .dropna()
            .astype(str)
            .sort_values()
            .drop_duplicates()
        )
        if formatted:
            years = years.str.replace("-", " - ", regex=False)

        return t.cast(list[str], years.tolist())

    def _format_series_data(self, df: pd.DataFrame) -> list[dict[str, t.Any]]:
        result = (
            df.reset_index(names="name")
            .assign(
                data=lambda d: [
                    [None if pd.isna(x) else round(float(x), 2) for x in row]
                    for row in d.drop(columns="name").to_numpy()
                ]
            )
            .loc[:, ["name", "data"]]
            .to_dict(orient="records")
        )
        return t.cast(list[dict[str, t.Any]], result)

    @cached_property
    @required_columns(cohort=["student_id"])
    def total_students(self) -> dict[str, t.Any]:
        """
        Total number of cohort records (rows in the cohort DataFrame).
        """
        return {
            "name": "Total Students",
            "value": int(self.df_cohort["student_id"].nunique()),
        }

    @cached_property
    @required_columns(cohort=["enrollment_type"])
    def transfer_students(self) -> dict[str, t.Any] | None:
        """
        Compute the number of transfer students.
        Returns None if there are no transfer students.
        """
        n = int((self.df_cohort["enrollment_type"] == "TRANSFER-IN").sum())
        return {"name": "Transfer Students", "value": n} if n else None

    @cached_property
    @required_columns(cohort=["gpa_group_year_1"])
    def avg_year1_gpa_all_students(self) -> dict[str, t.Any]:
        """
        Compute the average GPA for all students.
        """
        return {
            "name": "Avg. Year 1 GPA - All Students",
            "value": round(
                float(
                    pd.to_numeric(
                        self.df_cohort["gpa_group_year_1"], errors="coerce"
                    ).mean()
                ),
                2,
            ),
        }

    @cached_property
    @required_columns(cohort=["enrollment_type", "gpa_group_year_1"])
    def gpa_by_enrollment_type(self) -> dict[str, list | float | None]:
        """
        Compute GPA by enrollment type across cohort years.

        Returns:
            Dictionary with:
                - cohort_years: List of cohort year strings
                - series: List of dicts with 'name' and 'data' keys
        """

        gpa_df = (
            self.df_cohort.assign(
                gpa=pd.to_numeric(self.df_cohort["gpa_group_year_1"], errors="coerce"),
                enrollment_type=self.df_cohort["enrollment_type"]
                .astype(str)
                .str.strip()
                .str.title(),
            )
            .loc[
                lambda d: (
                    d["enrollment_type"].isin(["First-Time", "Re-Admit", "Transfer-In"])
                    & d["gpa"].notna()
                )
            ][["cohort", "enrollment_type", "gpa"]]
            .groupby(["enrollment_type", "cohort"], observed=True)["gpa"]
            .mean()
            .unstack()
            .reindex(columns=self.cohort_years(formatted=False))
        )

        series_data = self._format_series_data(gpa_df)

        return {
            "cohort_years": self.cohort_years(formatted=True),
            "series": series_data,
            "min_gpa": round(float(gpa_df.replace(0, np.nan).min().min()), 2)
            if pd.notna(gpa_df.replace(0, np.nan).min().min())
            else None,
        }

    @cached_property
    @required_columns(cohort=["enrollment_intensity_first_term", "gpa_group_year_1"])
    def gpa_by_enrollment_intensity(self) -> dict[str, list | float]:
        """
        Compute GPA by enrollment intensity across cohort years.

        Returns:
            Dictionary with:
                - cohort_years: List of cohort year strings
                - series: List of dicts with 'name' and 'data' keys
        """

        gpa_df = (
            self.df_cohort.assign(
                gpa=pd.to_numeric(self.df_cohort["gpa_group_year_1"], errors="coerce"),
                enrollment_intensity_first_term=self.df_cohort[
                    "enrollment_intensity_first_term"
                ]
                .astype(str)
                .str.strip()
                .str.title(),
            )
            .loc[
                lambda d: (
                    d["enrollment_intensity_first_term"].isin(
                        ["Full-Time", "Part-Time"]
                    )
                    & d["gpa"].notna()
                )
            ][["cohort", "enrollment_intensity_first_term", "gpa"]]
            .groupby(["enrollment_intensity_first_term", "cohort"], observed=True)[
                "gpa"
            ]
            .mean()
            .unstack()
            .reindex(columns=self.cohort_years(formatted=False))
        )

        series_data = self._format_series_data(gpa_df)

        return {
            "cohort_years": self.cohort_years(formatted=True),
            "series": series_data,
            "min_gpa": round(float(gpa_df.replace(0, np.nan).min().min()), 2),
        }

    @cached_property
    @required_columns(cohort=["cohort_term"])
    def students_by_cohort_term(self) -> dict[str, t.Any]:
        """
        Student counts by term across cohort years. Only terms with count > 0 anywhere are included.
        """
        df = self.df_cohort
        counts_df = (
            df.assign(cohort_term=df["cohort_term"].astype(str).str.strip().str.title())
            .groupby(["cohort", "cohort_term"], observed=True)
            .size()
            .unstack(level=1, fill_value=0)
            .reindex(index=self.cohort_years(formatted=False), fill_value=0)
            .astype(int)
        )
        ordered_terms = ["Fall", "Winter", "Spring", "Summer"]
        reindexed = counts_df.reindex(columns=ordered_terms, fill_value=0).astype(int)
        terms_with_data = [term for term in ordered_terms if reindexed[term].sum() > 0]
        years = self.cohort_years(formatted=True)
        year_totals = reindexed.sum(axis=1).tolist()
        by_year = []
        for i, year in enumerate(years):
            total = int(year_totals[i])
            terms_for_year = []
            for term_name in terms_with_data:
                count = int(reindexed.iloc[i][term_name])
                pct = round(100 * count / total, 2) if total else 0
                terms_for_year.append(
                    {"count": count, "percentage": pct, "name": term_name}
                )
            by_year.append({"year": year, "total": total, "terms": terms_for_year})
        return {"years": years, "by_year": by_year}

    @cached_property
    @required_columns(course=["academic_year", "academic_term"])
    def course_enrollments(self) -> dict[str, t.Any]:
        """
        Course enrollment counts by academic_term across academic_year (when courses were offered).
        Returns empty dict when df_course is None.
        """
        if self.df_course is None:
            return {}

        df = self.df_course
        years_raw = (
            df["academic_year"].dropna().astype(str).sort_values().drop_duplicates()
        )
        years_formatted = [
            y.replace("-", " - ", 1) if "-" in y else y for y in years_raw
        ]
        years_raw = years_raw.tolist()
        counts_df = (
            df.dropna(subset=["academic_term"])
            .assign(
                academic_term=lambda d: (
                    d["academic_term"].astype(str).str.strip().str.title()
                )
            )
            .groupby(["academic_year", "academic_term"], observed=True)
            .size()
            .unstack(level=1, fill_value=0)
            .reindex(index=years_raw, fill_value=0)
            .astype(int)
        )
        ordered_terms = ["Fall", "Winter", "Spring", "Summer"]
        reindexed = counts_df.reindex(columns=ordered_terms, fill_value=0).astype(int)
        terms_with_data = [term for term in ordered_terms if reindexed[term].sum() > 0]
        year_totals = reindexed.sum(axis=1).tolist()
        by_year = []
        for i, year in enumerate(years_formatted):
            total = int(year_totals[i])
            terms_for_year = []
            for term_name in terms_with_data:
                count = int(reindexed.iloc[i][term_name])
                pct = round(100 * count / total, 2) if total else 0
                terms_for_year.append(
                    {"count": count, "percentage": pct, "name": term_name}
                )
            by_year.append({"year": year, "total": total, "terms": terms_for_year})
        return {"years": years_formatted, "by_year": by_year}

    @cached_property
    @required_columns(cohort=["credential_type_sought_year_1"])
    def degree_types(self) -> dict[str, t.Any]:
        """
        Compute degree type counts and percentages.

        Returns:
            Dict with keys:
                - total: Total number of students with a degree type
                - degrees: List of { count, percentage, name } per degree type
        """
        value_counts = (
            self.df_cohort["credential_type_sought_year_1"]
            .fillna("Unknown")
            .astype(str)
            .str.strip()
            .str.title()
            .str.replace("'S", "'s", regex=False)
            .value_counts()
        )
        total = int(value_counts.sum())
        if total == 0:
            return {"total": 0, "degrees": []}

        degree_df = value_counts.rename("count").to_frame().reset_index(names="name")
        degree_df["percentage"] = (degree_df["count"] / total * 100).round(2)
        degree_df["count"] = degree_df["count"].astype(int)
        degrees = degree_df[["name", "count", "percentage"]].to_dict(orient="records")

        return {"total": total, "degrees": degrees}

    @cached_property
    @required_columns(cohort=["enrollment_type", "enrollment_intensity_first_term"])
    def enrollment_type_by_intensity(self) -> dict[str, t.Any]:
        """
        Compute enrollment type by intensity.

        Returns:
            Dictionary with keys:
                - total: Row count in the cross-tab (students with both fields)
                - categories: Enrollment type names (stack axis)
                - series: Per intensity, ``data`` is list of
                  ``{ name, count, percentage }`` (percentage of total)
        """
        df = self.df_cohort.dropna(
            subset=["enrollment_type", "enrollment_intensity_first_term"]
        )
        counts_df = (
            df.assign(
                enrollment_type=df["enrollment_type"]
                .astype(str)
                .str.strip()
                .str.title(),
                enrollment_intensity_first_term=df["enrollment_intensity_first_term"]
                .astype(str)
                .str.strip()
                .str.title(),
            )[["enrollment_type", "enrollment_intensity_first_term"]]
            .dropna()
            .groupby(
                ["enrollment_intensity_first_term", "enrollment_type"],
                observed=True,
            )
            .size()
            .unstack(fill_value=0)
        )
        total = int(counts_df.to_numpy().sum())
        if total == 0:
            return {"total": 0, "categories": [], "series": []}

        return {
            "total": total,
            "categories": counts_df.columns.tolist(),
            "series": [
                {
                    "name": str(intensity),
                    "data": [
                        {
                            "name": str(cat),
                            "count": int(counts_df.loc[intensity, cat]),
                            "percentage": round(
                                100 * counts_df.loc[intensity, cat] / total, 2
                            ),
                        }
                        for cat in counts_df.columns
                    ],
                }
                for intensity in counts_df.index
            ],
        }

    @cached_property
    @required_columns(cohort=["first_gen", "pell_status_first_year"])
    def pell_recipient_by_first_gen(self) -> dict[str, t.Any] | None:
        """
        Compute Pell recipient status by first generation status.

        Returns:
            Dictionary with keys:
                - categories: Sorted list of Pell status values
                - series: List of dictionaries with keys:
                    - name: First generation status value
                    - data: List of counts per category
        """
        df = self.df_cohort
        if "first_gen" not in df.columns or "pell_status_first_year" not in df.columns:
            return None
        df = df.dropna(subset=["first_gen"])
        if df["first_gen"].dropna().empty:
            return None

        pell_df = (
            df.assign(
                pell_status_first_year=self._pell_recipient_yes_no(
                    df["pell_status_first_year"]
                ),
                first_gen=df["first_gen"]
                .fillna("N")
                .astype(str)
                .str.upper()
                .map({"Y": "Yes", "N": "No"}),
            )[["pell_status_first_year", "first_gen"]]
            .value_counts()
            .unstack(fill_value=0)
        )

        return {
            "categories": pell_df.index.tolist(),
            "series": self._format_series_data(pell_df.T),
        }

    @cached_property
    @required_columns(cohort=["pell_status_first_year"])
    def pell_recipient_status(self) -> dict[str, t.Any] | None:
        """
        Compute Pell recipient status without first generation split.

        Only ``Y`` / ``YES`` (case-insensitive, trimmed) count as recipients; every other
        value, including missing, ``N``, and unknown codes, is counted as non-recipient (No).

        Returns:
            Dictionary with keys:
                - series: Single series with counts per Pell status
        """
        data = (
            self._pell_recipient_yes_no(self.df_cohort["pell_status_first_year"])
            .value_counts()
            .to_dict()
        )
        if not data:
            return None
        return {
            "series": [{"name": "All Students", "data": data}],
        }

    @cached_property
    @required_columns(cohort=["gender", "student_age"])
    def student_age_by_gender(self) -> dict[str, t.Any]:
        """
        Compute student age groups by gender.

        Returns:
            Dictionary with keys:
                - categories: Sorted list of gender values (excluding NaN)
                - series: List of dictionaries with keys:
                    - name: Age group ("20 or younger", "20 - 24", "Older than 24")
                    - data: List of counts per category
        """

        age_group_df = (
            self.df_cohort.assign(
                gender=self.df_cohort["gender"].astype(str).str.strip().str.title(),
                student_age=self.df_cohort["student_age"]
                .astype(str)
                .str.strip()
                .str.title(),
            )[["gender", "student_age"]]
            .loc[lambda d: d["gender"] != "Uk"]
            .dropna()
            .value_counts()
            .unstack(fill_value=0)
        )

        return {
            "categories": age_group_df.index.tolist(),
            "series": self._format_series_data(age_group_df.T),
        }

    @cached_property
    @required_columns(cohort=["race", "pell_status_first_year"])
    def race_by_pell_status(self) -> dict[str, t.Any]:
        """
        Compute race by Pell recipient status.

        Returns:
            Dictionary with keys:
                - categories: Race values ordered by count descending (most common first)
                - series: List of dicts with "name" (Pell status) and "data" (counts per category)
        """

        race_df = self.df_cohort.assign(
            race=self.df_cohort["race"].astype(str).str.strip().str.title(),
            pell_status_first_year=self._pell_recipient_yes_no(
                self.df_cohort["pell_status_first_year"]
            ),
        )[["race", "pell_status_first_year"]].dropna(subset=["race"])

        counts_df = (
            race_df.groupby(["pell_status_first_year", "race"], observed=True)
            .size()
            .unstack(fill_value=0)
        )

        return {
            "categories": counts_df.columns.tolist(),
            "series": self._format_series_data(counts_df),
        }
