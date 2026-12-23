import functools as ft
import re
import logging
import typing as t

import pandas as pd
import numpy as np

from edvise.data_audit.default_grade_map import (
    INCOMPLETE_GRADE_CODES,
    LETTER_GPA_GRADE_CODES,
    NON_GPA_STATUS_GRADE_CODES,
    NON_NUMERIC_GRADE_CODES,
    NON_PASS_FAIL_GRADE_CODES,
)
from . import constants, shared
from .column_names import (
    CourseFeatureSpec,
    CourseInputColumns,
    PDP_COURSE_INPUT_COLUMNS,
)

LOGGER = logging.getLogger(__name__)

GradeSemantics = t.Literal["pdp", "es"]
# GPA bins in course_grade(). [0, 0.7) F, [0.7, 1.7) D, [1.7, 2.7) C, [2.7, 3.7) B, [3.7, 4.0] A.
COURSE_GRADE_LETTER_BINS: tuple[str, ...] = ("F", "D", "C", "B", "A")
# course_grade() renames these before they become dummy columns.
_COURSE_GRADE_STATUS_RENAMES = {"AU": "AUDIT", "O": "OTHER"}


def add_features(
    df: pd.DataFrame,
    *,
    cols: CourseInputColumns = PDP_COURSE_INPUT_COLUMNS,
    spec: CourseFeatureSpec | None = None,
    min_passing_grade: float = constants.DEFAULT_MIN_PASSING_GRADE,
    course_level_pattern: str = constants.DEFAULT_COURSE_LEVEL_PATTERN,
    grade_semantics: GradeSemantics = "pdp",
) -> pd.DataFrame:
    """
    Compute course-level features from a pdp course dataset,
    and add as columns to ``df`` .

    Args:
        df: Course-level input frame (standardized for the product in ``cols``).
        cols: Physical column names for the product (default: PDP).
        spec: Which feature columns to add; default is all. ``course_grade`` requires
            ``course_grade_numeric`` in the same run.
        min_passing_grade: Minimum numeric grade considered by institution as "passing".
            Note that this is represented as a float, while grades are strings
            since the values include both numeric and alpha-categorical values.
            This value is only compared against numeric grades; relevant categoricals
            are handled appropriately, e.g. "P" => "Pass" is always considered "passing".
        course_level_pattern: Regex string that extracts a course's level from its number
            (e.g. 1 from "101"). *Must* include exactly one capture group,
            which is taken to be the course level.
        grade_semantics: ``"pdp"`` treats ``A`` as audit; ``"es"`` expects letter grades
            to be mapped to GPA strings at data audit (see ``preprocessing.features.grade_map``).
    """
    LOGGER.info("adding course features ...")
    s = spec or CourseFeatureSpec.all()
    if s.course_grade and not s.course_grade_numeric:
        raise ValueError(
            "course_grade requires course_grade_numeric=True in the same run."
        )

    assign_kw: dict = {}
    if s.course_id:
        assign_kw["course_id"] = ft.partial(
            course_id,
            prefix_col=cols.course_prefix,
            number_col=cols.course_number,
        )
    if s.course_subject_area:
        assign_kw["course_subject_area"] = ft.partial(
            course_subject_area, col=cols.course_cip
        )
    if s.course_passed:
        assign_kw["course_passed"] = ft.partial(
            course_passed, col=cols.grade, min_passing_grade=min_passing_grade
        )
    if s.course_completed:
        assign_kw["course_completed"] = ft.partial(course_completed, col=cols.grade)
    if s.course_level:
        assign_kw["course_level"] = ft.partial(
            course_level, col=cols.course_number, pattern=course_level_pattern
        )
    if s.course_grade_numeric:
        assign_kw["course_grade_numeric"] = ft.partial(
            course_grade_numeric, col=cols.grade
        )
    if s.course_grade:
        assign_kw["course_grade"] = ft.partial(
            course_grade,
            grade_col=cols.grade,
            grade_num_col="course_grade_numeric",
            grade_semantics=grade_semantics,
        )

    return df.assign(**assign_kw)


def course_id(
    df: pd.DataFrame,
    *,
    prefix_col: str = "course_prefix",
    number_col: str = "course_number",
) -> pd.Series:
    return df[prefix_col].str.cat(df[number_col], sep="")


def course_subject_area(df: pd.DataFrame, *, col: str = "course_cip") -> pd.Series:
    return shared.extract_short_cip_code(df[col])


def course_passed(
    df: pd.DataFrame, *, col: str = "grade", min_passing_grade: float
) -> pd.Series:
    series = (
        df[col]
        .astype("string")
        .map(
            ft.partial(_grade_is_passing, min_passing_grade=min_passing_grade),  # type: ignore
            na_action="ignore",
        )
        .astype("boolean")
    )
    assert isinstance(series, pd.Series)  # type guard
    return series


def course_completed(df: pd.DataFrame, *, col: str = "grade") -> pd.Series:
    return ~(df[col].astype("string").isin(INCOMPLETE_GRADE_CODES))


def course_level_pattern_for_config(cfg: object) -> str:
    """``course_level_pattern`` from the run config, or the feature-generation default."""
    features = getattr(getattr(cfg, "preprocessing", None), "features", None)
    pattern = getattr(features, "course_level_pattern", None)
    if isinstance(pattern, str) and pattern:
        return pattern
    return constants.DEFAULT_COURSE_LEVEL_PATTERN


def course_level_labels(
    numbers: pd.Series,
    pattern: str = constants.DEFAULT_COURSE_LEVEL_PATTERN,
) -> dict[int, str]:
    """Label each level from the course numbers that pattern assigns to it.

    The level is the pattern's capture, the same digit the feature uses.
    The label is that digit padded to the course ID's length: ``5100`` → ``5000``,
    ``210`` → ``200``. Several lengths in one level stay together (``500 or 5000``).
    A number the pattern does not match is left out.
    """
    numbers = numbers.dropna().astype("string").str.strip().drop_duplicates()
    if numbers.empty:
        return {}
    level = numbers.str.extract(pattern, expand=False)
    matched = level.notna()
    if not matched.any():
        return {}
    course_ids = numbers[matched].str.extract(r"(\d+)", expand=False)
    level = level[matched]
    ok = course_ids.notna() & course_ids.str.len().ge(3) & level.str.fullmatch(r"\d")
    if not ok.any():
        return {}
    widths: dict[int, set[int]] = {}
    for digit, course_id in zip(level[ok], course_ids[ok], strict=True):
        widths.setdefault(int(digit), set()).add(len(course_id))
    return {
        bucket: " or ".join(
            f"{bucket}{'0' * (width - 1)}" for width in sorted(level_widths)
        )
        for bucket, level_widths in sorted(widths.items())
    }


def course_level(
    df: pd.DataFrame, *, col: str = "course_number", pattern: str
) -> pd.Series:
    return (
        df[col]
        .astype("string")
        .str.strip()
        .str.extract(pattern, expand=False)
        .astype("Int8")
    )


def extract_course_level_from_course_number(num):
    """
    *CUSTOM SCHOOL FUNCTION*

    Across Texas, it is standard that the first digit of a course number indicates
    the course level (i.e. 100-level course, 200-level, etc.). This function extracts
    the course level from the course number.

    Args:
        num (str): course number

    Raises:
        Exception: Course number not expected, when the format of the course number is not handled in the function

    Returns:
        int: course level of the course number
    """

    stripped_num = num.strip()

    if re.match(r"[A-Z]", stripped_num[-1]):
        stripped_num = stripped_num[:-1]

    len_num = len(stripped_num)

    if len_num == 4:
        return int(stripped_num[0])
    elif len_num == 3:
        return 0
    else:
        raise Exception("Course number not expected.")


def course_grade_numeric(df: pd.DataFrame, *, col: str = "grade") -> pd.Series:
    """Numeric GPA from ``grade`` after ES ``grade_map`` (numeric strings or letters masked)."""
    s = df[col].astype("string").str.strip().str.upper()
    masked = s.where(~s.isin(NON_NUMERIC_GRADE_CODES), pd.NA)
    return pd.to_numeric(masked, errors="coerce").astype("Float32")


def course_grade_categories() -> frozenset[str]:
    """Labels :func:`course_grade` can return for PDP or ES.

    Letter grades stay as stored, including plus and minus. Numeric GPA values
    become :data:`COURSE_GRADE_LETTER_BINS`. ``AU`` and ``O`` are renamed to
    ``AUDIT`` and ``OTHER``. PDP also renames a raw ``A`` to ``AUDIT``.
    """
    status = {
        _COURSE_GRADE_STATUS_RENAMES.get(code, code)
        for code in NON_GPA_STATUS_GRADE_CODES
    }
    return frozenset(COURSE_GRADE_LETTER_BINS) | set(LETTER_GPA_GRADE_CODES) | status


def course_grade(
    df: pd.DataFrame,
    *,
    grade_col: str = "grade",
    grade_num_col: str = "course_grade_numeric",
    grade_semantics: GradeSemantics = "pdp",
) -> pd.Series:
    non_numeric_grades = df[grade_col].mask(
        ~df[grade_col].isin(NON_NUMERIC_GRADE_CODES), pd.NA
    )
    # PDP uses "A" for audit; ES schools map letters to GPA at data audit instead.
    if grade_semantics == "pdp":
        non_numeric_grades = non_numeric_grades.replace("A", value="AUDIT")
    # "O" looks like "0", so course_grade_categories() and this replace share AUDIT/OTHER.
    non_numeric_grades = non_numeric_grades.replace(
        _COURSE_GRADE_STATUS_RENAMES
    ).astype("string")
    letter_grades = pd.cut(
        df[grade_num_col],
        # pandas' binning args here are bad if you want (standard!) left-inclusive bins
        # and *labels* for those bins; despite appearances, binning is like so:
        # [0, 0.7) => F, [0.7, 1.7) => D, [1.7, 2.7) => C, [2.7, 3.7) => B, [3.7, 4.0] => A
        bins=[0.0, 0.69, 1.69, 2.69, 3.69, 4.01],
        labels=list(COURSE_GRADE_LETTER_BINS),
        right=True,
        include_lowest=True,
    ).astype("string")
    # NOTE: this assumes that "F" ("Fail") grades are equivalent to "F" letter grades
    return non_numeric_grades.combine_first(letter_grades)


def _grade_is_passing(grade: str, min_passing_grade: float) -> bool | None:
    if grade in NON_PASS_FAIL_GRADE_CODES:
        return None
    elif grade == "P" or grade == "PASS":
        return True
    elif grade == "F":
        return False
    else:
        return float(grade) >= min_passing_grade


def convert_number_of_courses_cols_to_term_flag_cols(df, col_prefix, orig_col):
    """
    *CUSTOM SCHOOL FUNCTION*

    For some columns specifying how many courses a student took with that
     characteristic that term, it may be less noisy and more predictive to instead
     convert these columns to a 1/0 flag to indicate if a student took a course
     with that characteristic this term.

     Subject has a lot of possible values, so the
     numeric variables for number of courses taken in each subject are very sparse
     and not that varied. Intuitively, it may be more predictive of completion (or not)
     if a student took,
     for example, a math class this semester, versus how many math classes they took
     (likely only 1 anyways) or the percent of classes that they took in math. Subject
     data is a good candidate for this function. We also can make this choice
     to drop the number of courses taken in a Subject from any later aggregations - we can
     get at this through Major and Major department (v2).

     For other columns, like grade, it may be more important for completion, for example,
     how many F's a student received, versus if they received an F at all. Grade data can
     be used in this function, but it's likely that you'll want to keep the raw number or
     percent of grades in each category, as well as the flag.

    Args:
        df (pd.DataFrame): data containing columns prefixed with col_prefix + orig_col
        col_prefix (str): prefix of columns to use to convert to flag columns
        orig_col (str): name of original column aggregated to columns starting with col_prefix.
            For example, "Subject" uses the columns prefixed with f"{col_prefix}Subject" columns to convert to
            to flag columns

    Returns:
        pd.DataFrame: original data containing the flag columns and excluding
            the numeric columns
    """
    n_courses_cols = [
        col for col in df.columns if col.startswith(col_prefix + orig_col)
    ]
    term_flag_df = (
        df[n_courses_cols]
        .mask(df[n_courses_cols] > 0, 1)
        .rename(
            mapper=lambda x: x.replace(col_prefix, "taking_course_") + "_this_term",
            axis="columns",
        )
    )
    full_df = pd.concat([df, term_flag_df], axis=1).drop(columns=n_courses_cols)

    return full_df


def rank_local_dfwi_courses(
    course_df: pd.DataFrame,
    *,
    cols: CourseInputColumns = PDP_COURSE_INPUT_COLUMNS,
    grade_col: str | None = None,
    prefix_col: str | None = None,
    number_col: str | None = None,
    min_enrollments: int = 30,  # ignore tiny Ns
    D_grades: set[str] = {"D", "DD"},
    F_grades: set[str] = {"F", "NP", "WF"},
    W_grades: set[str] = {"W", "WD"},
    I_grades: set[str] = {"I", "IP"},
    completed_grades: set[str] = {"A", "B", "C", "P"},
) -> pd.DataFrame:
    """
    Returns per-course DFW/DFWI ranking with robust metrics:
      - enrollments_den: graded or withdrawn (A-F,P,NP,WF or W*)
      - dfw_count / dfwi_count
      - dfw_rate / dfwi_rate

    If ``grade_col`` / ``prefix_col`` / ``number_col`` are omitted, names come from
    ``cols`` (default :data:`PDP_COURSE_INPUT_COLUMNS`).
    """
    gcol = grade_col if grade_col is not None else cols.grade
    pcol = prefix_col if prefix_col is not None else cols.course_prefix
    ncol = number_col if number_col is not None else cols.course_number
    df = course_df[[pcol, ncol, gcol]].copy()
    df["key"] = course_id(df, prefix_col=pcol, number_col=ncol)
    g = df[gcol].astype("string").str.strip().str.upper()

    is_D = g.isin(D_grades)  # could be
    is_F = g.isin(F_grades)  # F, WF, NP
    is_W = g.isin(W_grades)
    is_I = g.isin(I_grades)  # optional add to numerator
    completed = g.isin(completed_grades)
    in_den = completed | is_W  # denominator = graded OR withdrew

    # Aggregate per course key
    agg = (
        df.assign(is_D=is_D, is_F=is_F, is_W=is_W, is_I=is_I, in_den=in_den)
        .groupby("key", as_index=False)
        .agg(
            enrollments_den=("in_den", "sum"),
            D=("is_D", "sum"),
            F=("is_F", "sum"),
            W=("is_W", "sum"),
            I=("is_I", "sum"),
        )
    )

    # Numerator (DFW vs DFWI)
    agg["dfw_count"] = agg["D"] + agg["F"] + agg["W"]
    agg["dfwi_count"] = agg["dfw_count"] + agg["I"]
    num_col = "dfwi_count"

    # Rates
    n = agg["enrollments_den"].to_numpy(dtype=float)
    d = agg[num_col].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        agg["rate"] = np.where(n > 0, d / n, np.nan)

    # Filter tiny-N and optional restriction set
    out = agg[agg["enrollments_den"] >= min_enrollments].copy()

    out = out.sort_values(
        ["rate", "enrollments_den"], ascending=[False, False]
    ).reset_index(drop=True)
    return out[["key", "enrollments_den", "D", "F", "W", "I", num_col, "rate"]]
