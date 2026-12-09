import pandas as pd
import logging
import typing as t

LOGGER = logging.getLogger(__name__)

from edvise.utils.drop_columns_safely import drop_columns_safely
from edvise.data_audit.es_cohort_credential_years import add_es_credential_year_columns
from edvise.utils.data_cleaning import (
    replace_missing_sentinel_with_null,
    replace_na_firstgen_and_pell,
    strip_trailing_decimal_strings,
)


def add_empty_columns_if_missing(
    df: pd.DataFrame,
    col_val_dtypes: dict[str, tuple[t.Optional[t.Any], str]],
) -> pd.DataFrame:
    return df.assign(
        **{
            col: pd.Series(data=val, index=df.index, dtype=dtype)
            for col, (val, dtype) in col_val_dtypes.items()
            if col not in df.columns
        }
    )


def drop_and_fill_columns(
    df: pd.DataFrame,
    cols_to_drop: t.Sequence[str],
    col_val_dtypes: dict[str, tuple[t.Optional[t.Any], str]],
    *,
    after_drop: t.Callable[[pd.DataFrame], pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """
    :func:`drop_columns_safely` on ``cols_to_drop``, optionally run ``after_drop`` (e.g. PDP
    first-gen / Pell NA handling), then :func:`add_empty_columns_if_missing`.
    """
    df = drop_columns_safely(df, list(cols_to_drop))
    if after_drop is not None:
        df = after_drop(df)
    if col_val_dtypes:
        df = add_empty_columns_if_missing(df, col_val_dtypes)
    return df


class PDPCohortStandardizer:
    def standardize(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Drop some columns from raw cohort dataset.

        Args:
            df: As output by :func:`dataio.read_raw_pdp_cohort_data_from_file()` .
        """
        cols_to_drop = [
            # not a viable target variable, but highly correlated with it
            "time_to_credential",
            # not all demographics used for target variable bias checks
            "incarcerated_status",
            "military_status",
            "employment_status",
            "disability_status",
            "naspa_first_generation",
            # covered indirectly by course dataset fields/features
            "gateway_math_status",
            "gateway_english_status",
            "attempted_gateway_math_year_1",
            "attempted_gateway_english_year_1",
            "completed_gateway_math_year_1",
            "completed_gateway_english_year_1",
            "gateway_math_grade_y_1",
            "gateway_english_grade_y_1",
            "attempted_dev_math_y_1",
            "attempted_dev_english_y_1",
            "completed_dev_math_y_1",
            "completed_dev_english_y_1",
            # let's assume we don't need other institution "demographics"
            "most_recent_bachelors_at_other_institution_state",
            "most_recent_associates_or_certificate_at_other_institution_state",
            "most_recent_last_enrollment_at_other_institution_state",
            "first_bachelors_at_other_institution_state",
            "first_associates_or_certificate_at_other_institution_state",
            "most_recent_bachelors_at_other_institution_carnegie",
            "most_recent_associates_or_certificate_at_other_institution_carnegie",
            "most_recent_last_enrollment_at_other_institution_carnegie",
            "first_bachelors_at_other_institution_carnegie",
            "first_associates_or_certificate_at_other_institution_carnegie",
            "most_recent_bachelors_at_other_institution_locale",
            "most_recent_associates_or_certificate_at_other_institution_locale",
            "most_recent_last_enrollment_at_other_institution_locale",
            "first_bachelors_at_other_institution_locale",
            "first_associates_or_certificate_at_other_institution_locale",
        ]
        col_val_dtypes = {
            "years_to_latest_associates_at_cohort_inst": (None, "Int8"),
            "years_to_latest_certificate_at_cohort_inst": (None, "Int8"),
            "years_to_latest_associates_at_other_inst": (None, "Int8"),
            "years_to_latest_certificate_at_other_inst": (None, "Int8"),
            "first_year_to_associates_at_cohort_inst": (None, "Int8"),
            "first_year_to_certificate_at_cohort_inst": (None, "Int8"),
            "first_year_to_associates_at_other_inst": (None, "Int8"),
            "first_year_to_certificate_at_other_inst": (None, "Int8"),
        }
        return drop_and_fill_columns(
            replace_missing_sentinel_with_null(df),
            cols_to_drop,
            col_val_dtypes,
            after_drop=replace_na_firstgen_and_pell,
        )


class PDPCourseStandardizer:
    def standardize(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Drop columns that are not used downstream.

        Rows missing ``course_prefix`` or ``course_number`` are removed by
        :func:`edvise.utils.data_cleaning.drop_course_rows_missing_identifiers`
        before schema validation.

        Args:
            df: As output by :func:`dataio.read_raw_pdp_course_data_from_file()` .
        """
        df = replace_missing_sentinel_with_null(df)
        df = strip_trailing_decimal_strings(df)
        cols_to_drop = [
            # student demographics found in raw cohort dataset
            "cohort",
            "cohort_term",
            "student_age",
            "race",
            "ethnicity",
            "gender",
            # course name and aspects of core-ness not needed
            "course_name",
            "core_course_type",
            "core_competency_completed",
            "credential_engine_identifier",
            # enrollment record at other insts not needed
            "enrollment_record_at_other_institution_s_state_s",
            "enrollment_record_at_other_institution_s_carnegie_s",
            "enrollment_record_at_other_institution_s_locale_s",
        ]

        return drop_and_fill_columns(
            df, cols_to_drop, {"term_program_of_study": (None, "string")}
        )


class ESCourseStandardizer:
    """Edvise course rows.

    :func:`edvise.utils.data_cleaning.drop_course_rows_missing_identifiers`
    removes rows whose ``course_prefix`` or ``course_number`` is null or the
    text ``MISSING`` before validation.
    This step replaces any remaining ``MISSING`` sentinels with null.
    """

    def standardize(self, df: pd.DataFrame) -> pd.DataFrame:
        return replace_missing_sentinel_with_null(df)


class ESCohortStandardizer:
    """Edvise learner (cohort) rows: PDP-style credential year columns from matriculation + award dates."""

    def standardize(self, df: pd.DataFrame) -> pd.DataFrame:
        return add_es_credential_year_columns(replace_missing_sentinel_with_null(df))
