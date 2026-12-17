"""Quota buckets for academic coverage during feature selection.

Inside each bucket, ``frac_`` / ``num_`` / ``cum*`` columns that share a stem
collapse to one column before the quota counts them. Stems come from
:func:`edvise.model_prep.target_associations.feature_family`.

After that, selection keeps each bucket between :data:`QUOTA_MIN` and
:data:`QUOTA_MAX` survivors. A short bucket gets its strongest dropped member
back. A long bucket drops its weakest members. A dropped prefix twin is not
restored.

Course-id columns are not in these buckets. Selection collapses those
separately, so the count, fraction, cumulative, and ``took_`` forms of one
course become a single column.

Members are columns that can still be on the modeling frame after PDP and ES
cleanup. Columns that cleanup drops — leakage and metadata, the enrollment-year
helper used only for masking, and first-term snapshots that duplicate the
checkpoint term — are left out.
"""

from __future__ import annotations

from edvise.feature_generation.course import course_grade_categories

# One survivor keeps the bucket represented. The max keeps one bucket from
# filling the model and crowding out the others.
QUOTA_MIN = 1
QUOTA_MAX = 3

_GRADE_TOKENS = tuple(sorted(code.lower() for code in course_grade_categories()))
_LEVEL_TOKENS = ("0", "0_1", "1", "2", "3", "4", "5", "6", "7", "8", "9")
_YEARS = (1, 2, 3, 4)
_GRADE_PREFIXES = (
    "frac_courses_course_grade_",
    "num_courses_course_grade_",
    "cumfrac_num_courses_course_grade_",
)
_LEVEL_PREFIXES = (
    "frac_courses_course_level_",
    "num_courses_course_level_",
    "cumfrac_num_courses_course_level_",
)
_TERM_DIFF_SUFFIXES = (
    "_diff_prev_term",
    "_diff_term_1_to_term_2",
    "_diff_term_2_to_term_3",
    "_diff_term_3_to_term_4",
)


def _prefixed(prefixes: tuple[str, ...], tokens: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(f"{prefix}{token}" for prefix in prefixes for token in tokens)


def _term_diffs(stem: str) -> tuple[str, ...]:
    return tuple(f"{stem}{suffix}" for suffix in _TERM_DIFF_SUFFIXES)


def _year_cols(template: str) -> tuple[str, ...]:
    return tuple(template.format(year=year) for year in _YEARS)


_GRADES = (
    "course_grade_numeric_mean",
    "cummean_course_grade_numeric_mean",
    "cummin_course_grade_numeric_mean",
    *_prefixed(_GRADE_PREFIXES, _GRADE_TOKENS),
    # PDP snapshots. Absent on ES, so the quota does not try to restore them.
    "gpa_group_term_1",
    "gpa_group_year_1",
)

_CREDITS = (
    "num_credits_earned",
    "num_credits_attempted",
    "frac_credits_earned",
    "cumsum_num_credits_earned",
    "cummean_num_credits_earned",
    "cummin_num_credits_earned",
    "cumsum_num_credits_attempted",
    "cummean_num_credits_attempted",
    "cummin_num_credits_attempted",
    *_year_cols("number_of_credits_earned_year_{year}"),
    *_year_cols("number_of_credits_attempted_year_{year}"),
    *_year_cols("frac_credits_earned_year_{year}"),
    "credits_earned_ap",
    "credits_earned_dual_enrollment",
)

_COURSE_SUCCESS = (
    "frac_courses_passed",
    "num_courses_passed",
    "cumfrac_num_courses_passed",
    "frac_courses_completed",
    "num_courses_completed",
    "cumfrac_num_courses_completed",
    "frac_courses_grade_above_section_avg",
    "num_courses_grade_above_section_avg",
    "cumfrac_num_courses_grade_above_section_avg",
    "frac_courses_grade_is_failing_or_withdrawal",
    "num_courses_grade_is_failing_or_withdrawal",
    "cumfrac_num_courses_grade_is_failing_or_withdrawal",
    "student_pass_rate_above_sections_avg",
    "cumsum_student_pass_rate_above_sections_avg",
    "student_completion_rate_above_sections_avg",
    "cumsum_student_completion_rate_above_sections_avg",
)

_GRADE_VARIABILITY = (
    "course_grade_numeric_std",
    "cumstd_course_grade_numeric_mean",
)

_COURSE_LEVEL = (
    "course_level_mean",
    "course_level_std",
    "cummean_course_level_mean",
    "cummin_course_level_mean",
    "cumstd_course_level_mean",
    *_prefixed(_LEVEL_PREFIXES, _LEVEL_TOKENS),
)

_MOMENTUM = (
    *_term_diffs("course_grade_numeric_mean"),
    *_term_diffs("course_level_mean"),
    *_term_diffs("num_credits_earned"),
    *_term_diffs("num_courses"),
    "diff_gpa_term_1_to_year_1",
    "term_program_of_study_changed_prev_term",
    "term_program_of_study_area_changed_prev_term",
    "term_degree_changed_prev_term",
)

# First-term and year-1 program snapshots are omitted. Cleanup drops them when
# the checkpoint already is that term (or year), so they are not quota members.
_PROGRAM_FIT = (
    "term_program_of_study",
    "term_program_of_study_area",
    "frac_courses_in_term_program_of_study_area",
    "num_courses_in_term_program_of_study_area",
    "cumfrac_num_courses_in_term_program_of_study_area",
    "term_degree",
    "credential_type_sought_year_1",
    "declared_major_at_entry",
    "intended_program_type",
)

_SECTION_CONTEXT = (
    "section_num_students_enrolled_mean",
    "section_num_students_enrolled_std",
    "frac_sections_students_passed",
    "frac_sections_students_completed",
)

# Enrollment intensity and terms enrolled. Course-load columns such as
# ``num_courses`` stay outside this bucket; their term-to-term diffs are momentum.
# ``year_of_enrollment_at_cohort_inst`` is dropped after masking, and the
# first-term intensity snapshots are dropped when they duplicate the checkpoint.
_ENROLLMENT = (
    "enrollment_type",
    "student_term_enrollment_intensity",
    "dual_and_summer_enrollment",
    "cumfrac_terms_enrolled",
    "cumnum_terms_enrolled",
    "cumfrac_core_terms_enrolled",
    "cumnum_core_terms_enrolled",
    "cumfrac_noncore_terms_enrolled",
    "cumnum_noncore_terms_enrolled",
    "term_is_pre_cohort",
    "cumsum_term_is_pre_cohort",
    "term_is_while_student_enrolled_at_other_inst",
    "cumsum_term_is_while_student_enrolled_at_other_inst",
    "frac_courses_enrolled_at_other_institution_s_y",
    "num_courses_enrolled_at_other_institution_s_y",
    "cumfrac_num_courses_enrolled_at_other_institution_s_y",
)

FEATURE_FAMILIES: dict[str, tuple[str, ...]] = {
    "grades": _GRADES,
    "credits": _CREDITS,
    "course_success": _COURSE_SUCCESS,
    "grade_variability": _GRADE_VARIABILITY,
    "course_level": _COURSE_LEVEL,
    "momentum": _MOMENTUM,
    "program_fit": _PROGRAM_FIT,
    "section_context": _SECTION_CONTEXT,
    "enrollment": _ENROLLMENT,
}

_COLUMN_TO_FAMILY: dict[str, str] = {
    column: family for family, columns in FEATURE_FAMILIES.items() for column in columns
}

if len(_COLUMN_TO_FAMILY) != sum(len(columns) for columns in FEATURE_FAMILIES.values()):
    raise RuntimeError("feature quota families overlap")
if QUOTA_MIN < 1 or QUOTA_MAX < QUOTA_MIN:
    raise RuntimeError(
        "feature quota min must be at least 1 and no larger than the max"
    )


def quota_family(name: str) -> str | None:
    """Return the coverage bucket for ``name``, or None when it has no quota."""
    return _COLUMN_TO_FAMILY.get(name)
