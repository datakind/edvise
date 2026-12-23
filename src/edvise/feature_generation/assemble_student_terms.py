"""Shared helpers to assemble student-term features from cohort/course tables."""

from __future__ import annotations

import logging
import os
import typing as t

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from edvise import feature_generation, utils
from edvise.dataio.read import read_resolved_parquet
from edvise.feature_generation.column_names import (
    CohortInputColumns,
    CourseFeatureSpec,
    CourseInputColumns,
    CumulativeFeatureSpec,
    SectionFeatureSpec,
    StudentFeatureSpec,
    StudentTermAddFeatureSpec,
    StudentTermAggregateSpec,
    TermFeatureSpec,
)
from edvise.feature_generation.course import (
    GradeSemantics,
    course_level_labels,
)
from edvise.shared.logger import local_fs_path
from edvise.shared.validation import require, warn_if

LOGGER = logging.getLogger(__name__)
_STANDARDIZED_COURSE_NAME = "df_course_standardized.parquet"


def course_level_labels_for_run(
    run_path: str,
    *,
    column: str = "course_number",
    pattern: str = feature_generation.constants.DEFAULT_COURSE_LEVEL_PATTERN,
) -> dict[int, str]:
    """Labels for this run, from course numbers that match its level pattern."""
    path = local_fs_path(os.path.join(run_path, _STANDARDIZED_COURSE_NAME))
    if not os.path.isfile(path):
        LOGGER.info("No %s; course-level labels stay as written", path)
        return {}
    try:
        values = pq.read_table(path, columns=[column]).column(column).unique()
        numbers = pd.Series(values.to_pylist())
    except (OSError, KeyError, ValueError, pa.ArrowInvalid):
        LOGGER.info(
            "Could not read %s from %s; course-level labels stay as written",
            column,
            path,
        )
        return {}
    labels = course_level_labels(numbers, pattern)
    LOGGER.info("Course-level labels from course IDs: %s", labels)
    return labels


def read_standardized_silver_pair(run_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read standardized course/cohort parquet inputs from a run folder."""
    course_path = os.path.join(run_path, _STANDARDIZED_COURSE_NAME)
    cohort_path = os.path.join(run_path, "df_cohort_standardized.parquet")
    return read_resolved_parquet(course_path), read_resolved_parquet(cohort_path)


def student_level_merge_keys(
    df_cohort: pd.DataFrame,
    df_course: pd.DataFrame,
    *,
    cohort_cols: CohortInputColumns,
) -> list[str]:
    """Resolve student-level merge keys present in both frames."""
    keys: list[str] = []
    if (
        cohort_cols.institution_id
        and cohort_cols.institution_id in df_cohort.columns
        and cohort_cols.institution_id in df_course.columns
    ):
        keys.append(cohort_cols.institution_id)
    keys.append(cohort_cols.student_id)
    return keys


def warn_cohort_course_key_overlap(
    df_cohort: pd.DataFrame, df_course: pd.DataFrame, keys: list[str]
) -> None:
    """Warn when cohort/course join key overlap is unexpectedly low."""
    cohort_keys = set(zip(*[df_cohort[k] for k in keys])) if keys else set()
    course_keys = set(zip(*[df_course[k] for k in keys])) if keys else set()
    require(
        bool(cohort_keys) and bool(course_keys),
        f"No {keys} keys found in cohort or course for overlap check",
    )
    overlap = len(cohort_keys & course_keys) / min(len(cohort_keys), len(course_keys))
    warn_if(
        overlap < 0.10,
        f"Cohort/course key overlap is low ({overlap:.3f}).",
    )


def make_student_term_dataset(
    df_cohort: pd.DataFrame,
    df_course: pd.DataFrame,
    *,
    merge_on: list[str],
    cohort_input_columns: CohortInputColumns,
    course_input_columns: CourseInputColumns,
    min_passing_grade: float = feature_generation.constants.DEFAULT_MIN_PASSING_GRADE,
    min_num_credits_full_time: float = feature_generation.constants.DEFAULT_MIN_NUM_CREDITS_FULL_TIME,
    course_level_pattern: str = feature_generation.constants.DEFAULT_COURSE_LEVEL_PATTERN,
    core_terms: set[str] = feature_generation.constants.DEFAULT_CORE_TERMS,
    key_course_subject_areas: t.Optional[list[t.Union[str, list[str]]]] = None,
    key_course_ids: t.Optional[list[t.Union[str, list[str]]]] = None,
    course_feature_spec: CourseFeatureSpec | None = None,
    student_feature_spec: StudentFeatureSpec | None = None,
    term_feature_spec: TermFeatureSpec | None = None,
    section_feature_spec: SectionFeatureSpec | None = None,
    student_term_aggregate_spec: StudentTermAggregateSpec | None = None,
    student_term_add_feature_spec: StudentTermAddFeatureSpec | None = None,
    cumulative_feature_spec: CumulativeFeatureSpec | None = None,
    grade_semantics: GradeSemantics = "pdp",
    first_term_of_year: str = feature_generation.constants.DEFAULT_FIRST_TERM_OF_YEAR,
) -> pd.DataFrame:
    """Generate student-term features from standardized cohort/course dataframes.

    ``first_term_of_year`` is the institution calendar (``"FALL"`` or ``"SUMMER"``),
    from ``preprocessing.features.first_term_of_year``. It is not inferred from the
    term column's category order.
    """
    first_term = first_term_of_year

    df_students = df_cohort.pipe(
        feature_generation.student.add_features,
        first_term_of_year=first_term,
        cols=cohort_input_columns,
        spec=student_feature_spec,
    )

    df_courses_plus = (
        df_course.pipe(
            feature_generation.course.add_features,
            cols=course_input_columns,
            spec=course_feature_spec,
            min_passing_grade=min_passing_grade,
            course_level_pattern=course_level_pattern,
            grade_semantics=grade_semantics,
        )
        .pipe(
            feature_generation.term.add_features,
            first_term_of_year=first_term,
            core_terms=core_terms,
            year_col=course_input_columns.academic_year,
            term_col=course_input_columns.academic_term,
            spec=term_feature_spec,
        )
        .pipe(
            feature_generation.section.add_features,
            section_id_cols=["term_id", "course_id", course_input_columns.section_id],
            student_id_col=course_input_columns.student_id,
            spec=section_feature_spec,
        )
    )

    student_term_id_cols = [course_input_columns.student_id, "term_id"]
    df_student_terms = (
        feature_generation.student_term.aggregate_from_course_level_features(
            df_courses_plus,
            student_term_id_cols=student_term_id_cols,
            cols=course_input_columns,
            min_passing_grade=min_passing_grade,
            key_course_subject_areas=key_course_subject_areas,
            key_course_ids=key_course_ids,
            spec=student_term_aggregate_spec,
        )
        .merge(df_students, how="inner", on=merge_on)
        .pipe(
            feature_generation.student_term.add_features,
            cols=course_input_columns,
            min_num_credits_full_time=min_num_credits_full_time,
            spec=student_term_add_feature_spec,
        )
    )

    cumulative_ids = [k for k in merge_on if k in df_student_terms.columns]
    # term_rank follows first_term_of_year. Sorting the academic_term categorical
    # would keep Summer last even when the year starts in Summer.
    if "term_rank" in df_student_terms.columns:
        cumulative_sort_cols = ["term_rank"]
    else:
        cumulative_sort_cols = [
            course_input_columns.academic_year,
            course_input_columns.academic_term,
        ]
    return feature_generation.cumulative.add_features(
        df_student_terms,
        student_id_cols=cumulative_ids,
        sort_cols=cumulative_sort_cols,
        spec=cumulative_feature_spec,
    ).rename(columns=utils.data_cleaning.convert_to_snake_case)
