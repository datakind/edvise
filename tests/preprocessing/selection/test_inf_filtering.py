"""Tests for edvise.student_selection.filter_inference functions."""

import pandas as pd
import pytest

from edvise.student_selection.filter_inference import (
    _filter_by_joined_columns,
    exclude_training_cohort_students,
    filter_inference_cohort,
    filter_inference_term,
    graduation_open_window,
)


# Tests for _filter_by_joined_columns
def test_filter_by_joined_columns_single_match():
    """Single value in list matches one row; returns filtered DataFrame without temp column."""
    df = pd.DataFrame(
        {
            "first": ["FALL", "SPRING"],
            "second": ["2024-25", "2023-24"],
            "id": [1, 2],
        }
    )
    result = _filter_by_joined_columns(
        df,
        selection_list=["fall 2024-25"],
        first_column="first",
        second_column="second",
        selection_type="test",
    )
    assert len(result) == 1
    assert result["id"].iloc[0] == 1
    assert "test_selection" not in result.columns


def test_filter_by_joined_columns_multi_value():
    """Multiple values in list; union of matching rows returned."""
    df = pd.DataFrame(
        {
            "first": ["FALL", "SPRING", "FALL"],
            "second": ["2024-25", "2024-25", "2023-24"],
            "id": [1, 2, 3],
        }
    )
    result = _filter_by_joined_columns(
        df,
        selection_list=["fall 2024-25", "spring 2024-25"],
        first_column="first",
        second_column="second",
        selection_type="test",
    )
    assert len(result) == 2
    assert set(result["id"]) == {1, 2}
    assert "test_selection" not in result.columns


def test_filter_by_joined_columns_case_insensitive():
    """Selection list with mixed case matches data built lowercase (case-insensitive)."""
    df = pd.DataFrame(
        {
            "first": ["FALL"],
            "second": ["2024-25"],
            "id": [1],
        }
    )
    result = _filter_by_joined_columns(
        df,
        selection_list=["Fall 2024-25"],
        first_column="first",
        second_column="second",
        selection_type="test",
    )
    assert len(result) == 1
    assert result["id"].iloc[0] == 1


def test_filter_by_joined_columns_empty_list_raises():
    """Empty selection_list raises ValueError with message about no non-empty labels."""
    df = pd.DataFrame(
        {
            "first": ["FALL"],
            "second": ["2024-25"],
            "id": [1],
        }
    )
    with pytest.raises(ValueError, match="test_list had no non-empty test labels"):
        _filter_by_joined_columns(
            df,
            selection_list=[],
            first_column="first",
            second_column="second",
            selection_type="test",
        )


def test_filter_by_joined_columns_whitespace_only_raises():
    """Selection list with only whitespace raises ValueError."""
    df = pd.DataFrame(
        {
            "first": ["FALL"],
            "second": ["2024-25"],
            "id": [1],
        }
    )
    with pytest.raises(ValueError, match="test_list had no non-empty test labels"):
        _filter_by_joined_columns(
            df,
            selection_list=["  ", "\t", ""],
            first_column="first",
            second_column="second",
            selection_type="test",
        )


def test_filter_by_joined_columns_no_match_raises():
    """Valid list but no rows match raises ValueError (empty DataFrame)."""
    df = pd.DataFrame(
        {
            "first": ["FALL"],
            "second": ["2024-25"],
            "id": [1],
        }
    )
    with pytest.raises(ValueError, match="Filtered test resulted in empty DataFrame"):
        _filter_by_joined_columns(
            df,
            selection_list=["spring 2023-24"],
            first_column="first",
            second_column="second",
            selection_type="test",
        )


def test_filter_by_joined_columns_drops_temp_column():
    """Output DataFrame does not contain the temporary selection column."""
    df = pd.DataFrame(
        {
            "first": ["FALL"],
            "second": ["2024-25"],
            "id": [1],
        }
    )
    result = _filter_by_joined_columns(
        df,
        selection_list=["fall 2024-25"],
        first_column="first",
        second_column="second",
        selection_type="test",
    )
    assert "test_selection" not in result.columns


def test_filter_by_joined_columns_preserves_original():
    """Original dataframe is not modified by filtering."""
    df = pd.DataFrame(
        {
            "first": ["FALL", "SPRING"],
            "second": ["2024-25", "2023-24"],
            "id": [1, 2],
        }
    )
    original_len = len(df)
    result = _filter_by_joined_columns(
        df,
        selection_list=["fall 2024-25"],
        first_column="first",
        second_column="second",
        selection_type="test",
    )
    assert len(df) == original_len  # Original unchanged
    assert len(result) == 1  # Result is filtered


# Tests for filter_inference_cohort wrapper
def test_filter_inference_cohort_uses_correct_defaults():
    """Wrapper uses correct default column names."""
    df = pd.DataFrame(
        {
            "cohort_term": ["FALL"],
            "cohort": ["2024-25"],
            "id": [1],
        }
    )
    result = filter_inference_cohort(df, cohorts_list=["fall 2024-25"])
    assert len(result) == 1
    assert result["id"].iloc[0] == 1


def test_filter_inference_cohort_custom_columns():
    """Wrapper accepts custom column names."""
    df = pd.DataFrame(
        {
            "term": ["FALL"],
            "cohort_yr": ["2024-25"],
            "id": [1],
        }
    )
    result = filter_inference_cohort(
        df,
        cohorts_list=["fall 2024-25"],
        cohort_term_column="term",
        cohort_column="cohort_yr",
    )
    assert len(result) == 1
    assert result["id"].iloc[0] == 1


# Tests for filter_inference_term wrapper
def test_filter_inference_term_uses_correct_defaults():
    """Wrapper uses correct default column names."""
    df = pd.DataFrame(
        {
            "academic_term": ["FALL"],
            "academic_year": ["2024-25"],
            "id": [1],
        }
    )
    result = filter_inference_term(df, term_list=["fall 2024-25"])
    assert len(result) == 1
    assert result["id"].iloc[0] == 1


def test_filter_inference_term_custom_columns():
    """Wrapper accepts custom column names."""
    df = pd.DataFrame(
        {
            "term": ["FALL"],
            "year": ["2024-25"],
            "id": [1],
        }
    )
    result = filter_inference_term(
        df,
        term_list=["fall 2024-25"],
        academic_term_col="term",
        academic_year_col="year",
    )
    assert len(result) == 1
    assert result["id"].iloc[0] == 1


# Tests for exclude_training_cohort_students
def test_exclude_training_cohort_students_removes_stop_outs():
    df = pd.DataFrame(
        {
            "cohort_term": ["FALL", "FALL", "SPRING"],
            "cohort": ["2023-24", "2024-25", "2024-25"],
            "id": [1, 2, 3],
        }
    )
    result = exclude_training_cohort_students(
        df,
        training_cohorts=["fall 2023-24"],
    )
    assert set(result["id"]) == {2, 3}


def test_exclude_training_cohort_students_no_training_cohorts():
    df = pd.DataFrame(
        {
            "cohort_term": ["FALL"],
            "cohort": ["2024-25"],
            "id": [1],
        }
    )
    result = exclude_training_cohort_students(df, training_cohorts=[])
    assert len(result) == 1


def test_exclude_training_cohort_students_missing_columns_returns_unchanged():
    df = pd.DataFrame({"id": [1]})
    result = exclude_training_cohort_students(
        df,
        training_cohorts=["fall 2024-25"],
    )
    assert len(result) == 1


def test_exclude_training_cohort_students_all_excluded_raises():
    df = pd.DataFrame(
        {
            "cohort_term": ["FALL"],
            "cohort": ["2023-24"],
            "id": [1],
        }
    )
    with pytest.raises(
        ValueError,
        match="Excluding training cohort students resulted in empty DataFrame",
    ):
        exclude_training_cohort_students(
            df,
            training_cohorts=["fall 2023-24"],
        )


_INTENSITY_LIMITS = {
    "FULL-TIME": (3.0, "year"),
    "PART-TIME": (4.5, "year"),
}


def _entry_term_row(
    *,
    student_id: int,
    cohort_term: str,
    cohort: str,
    intensity: str,
    term_rank: int = 0,
) -> dict:
    return {
        "id": student_id,
        "academic_term": cohort_term,
        "academic_year": cohort,
        "student_term_enrollment_intensity": intensity,
        "term_rank": term_rank,
    }


def _checkpoint_row(
    *,
    student_id: int,
    cohort_term: str,
    cohort: str,
    intensity: str,
    ckpt_term: str = "SPRING",
    ckpt_year: str = "2025-26",
    term_rank: int = 5,
) -> dict:
    return {
        "id": student_id,
        "cohort_term": cohort_term,
        "cohort": cohort,
        "student_term_enrollment_intensity": intensity,
        "academic_term": ckpt_term,
        "academic_year": ckpt_year,
        "term_rank": term_rank,
    }


def test_exclude_training_cohort_keeps_in_window_part_time():
    """As of spring 2025-26 a shared cohort drops labelable FT and keeps open PT."""
    # Consistent 2-term/year calendar: spring 2021-22 = 0, fall 2023-24 = 3, spring 2025-26 = 8.
    df = pd.DataFrame(
        [
            # FT fall 2023-24: entry=3, budget=6 → max_rank=8 ≤ 8 → labelable
            _checkpoint_row(
                student_id=1,
                cohort_term="FALL",
                cohort="2023-24",
                intensity="FULL-TIME",
                term_rank=8,
            ),
            # PT fall 2023-24: entry=3, budget=9 → max_rank=11 > 8 → still open
            _checkpoint_row(
                student_id=2,
                cohort_term="FALL",
                cohort="2023-24",
                intensity="PART-TIME",
                term_rank=8,
            ),
            # PT spring 2021-22: entry=0, budget=9 → max_rank=8 ≤ 8 → labelable
            _checkpoint_row(
                student_id=3,
                cohort_term="SPRING",
                cohort="2021-22",
                intensity="PART-TIME",
                term_rank=8,
            ),
            # Labelable, but this cohort was not used in training
            _checkpoint_row(
                student_id=4,
                cohort_term="FALL",
                cohort="2021-22",
                intensity="FULL-TIME",
                term_rank=8,
            ),
        ]
    )
    student_terms = pd.DataFrame(
        [
            _entry_term_row(
                student_id=1,
                cohort_term="FALL",
                cohort="2023-24",
                intensity="FULL-TIME",
                term_rank=3,
            ),
            _entry_term_row(
                student_id=2,
                cohort_term="FALL",
                cohort="2023-24",
                intensity="PART-TIME",
                term_rank=3,
            ),
            _entry_term_row(
                student_id=3,
                cohort_term="SPRING",
                cohort="2021-22",
                intensity="PART-TIME",
                term_rank=0,
            ),
            _entry_term_row(
                student_id=4,
                cohort_term="FALL",
                cohort="2021-22",
                intensity="FULL-TIME",
                term_rank=0,
            ),
            # Inference-term rows (must not drive the open-window budget).
            {
                "id": 3,
                "academic_term": "SPRING",
                "academic_year": "2025-26",
                "student_term_enrollment_intensity": "PART-TIME",
                "term_rank": 8,
            },
        ]
    )
    result = exclude_training_cohort_students(
        df,
        training_cohorts=["fall 2023-24", "spring 2021-22"],
        as_of_term="spring 2025-26",
        intensity_time_limits=_INTENSITY_LIMITS,
        num_terms_in_year=2,
        student_terms=student_terms,
        student_id_col="id",
    )
    assert set(result["id"]) == {2, 4}


def test_exclude_training_cohort_uses_as_of_term_not_checkpoint_term():
    """Delayed training-cohort students whose checkpoint is earlier than as_of_term are still excluded."""
    # 4-term/year calendar: fall 2022-23 = 12, fall 2024-25 = 20, spring 2025-26 = 26.
    # FT 4-year budget = 15 terms → student_max_term_rank = 12 + 15 - 1 = 26.
    # As of spring 2025-26 (rank 26), fall 2022-23 is labelable and must be excluded
    # even when the student's checkpoint landed in fall 2024-25 (rank 20 < 26).
    df = pd.DataFrame(
        [
            _checkpoint_row(
                student_id=1,
                cohort_term="FALL",
                cohort="2022-23",
                intensity="FULL-TIME",
                ckpt_term="FALL",
                ckpt_year="2024-25",
                term_rank=20,
            ),
            _checkpoint_row(
                student_id=2,
                cohort_term="SPRING",
                cohort="2022-23",
                intensity="FULL-TIME",
                ckpt_term="FALL",
                ckpt_year="2024-25",
                term_rank=20,
            ),
            _checkpoint_row(
                student_id=3,
                cohort_term="FALL",
                cohort="2024-25",
                intensity="FULL-TIME",
                ckpt_term="SPRING",
                ckpt_year="2025-26",
                term_rank=26,
            ),
        ]
    )
    student_terms = pd.DataFrame(
        [
            _entry_term_row(
                student_id=1,
                cohort_term="FALL",
                cohort="2022-23",
                intensity="FULL-TIME",
                term_rank=12,
            ),
            {
                "id": 1,
                "academic_term": "SPRING",
                "academic_year": "2025-26",
                "student_term_enrollment_intensity": "FULL-TIME",
                "term_rank": 26,
            },
        ]
    )
    result = exclude_training_cohort_students(
        df,
        training_cohorts=["fall 2022-23"],
        as_of_term="spring 2025-26",
        intensity_time_limits={"FULL-TIME": [4.0, "year"]},
        num_terms_in_year=4,
        student_terms=student_terms,
        student_id_col="id",
    )
    assert set(result["id"]) == {2, 3}


def test_student_terms_open_window_uses_entry_intensity_on_sparse_index():
    """Cohort-entry intensity follows the sparse index left by term filtering."""
    specs = (
        (1, "2023-24", "FULL-TIME"),  # labelable at 3.0 years
        (2, "2023-24", "PART-TIME"),  # same elapsed time, window still open
        (4, "2021-22", "FULL-TIME"),  # outside the training cohorts
    )
    rows = []
    term_rows = []
    for student_id, cohort, entry_intensity in specs:
        row = _checkpoint_row(
            student_id=student_id,
            cohort_term="FALL",
            cohort=cohort,
            intensity="FULL-TIME",
        )
        rows.append(row)
        if cohort != "2023-24":
            continue
        term_rows.append(
            _entry_term_row(
                student_id=student_id,
                cohort_term="FALL",
                cohort=cohort,
                intensity=entry_intensity,
            )
        )
        # Checkpoint-term intensity must not override cohort entry.
        term_rows.append(
            {
                "id": student_id,
                "academic_term": "SPRING",
                "academic_year": "2025-26",
                "student_term_enrollment_intensity": "FULL-TIME",
                "term_rank": 5,
            }
        )
    result = exclude_training_cohort_students(
        pd.DataFrame(rows, index=[10, 25, 40]),
        training_cohorts=["fall 2023-24"],
        as_of_term="spring 2025-26",
        intensity_time_limits=_INTENSITY_LIMITS,
        num_terms_in_year=2,
        student_terms=pd.DataFrame(term_rows),
        student_id_col="id",
    )
    assert list(result["id"]) == [2, 4]
    assert list(result.index) == [25, 40]


def test_exclude_training_cohort_uses_entry_intensity_not_checkpoint():
    """PT at enrollment keeps the 4.5-year window even if FT at checkpoint."""
    df = pd.DataFrame(
        [
            _checkpoint_row(
                student_id=1,
                cohort_term="FALL",
                cohort="2023-24",
                intensity="FULL-TIME",
            ),
        ]
    )
    student_terms = pd.DataFrame(
        [
            _entry_term_row(
                student_id=1,
                cohort_term="FALL",
                cohort="2023-24",
                intensity="PART-TIME",
            ),
        ]
    )
    result = exclude_training_cohort_students(
        df,
        training_cohorts=["fall 2023-24"],
        as_of_term="spring 2025-26",
        intensity_time_limits=_INTENSITY_LIMITS,
        num_terms_in_year=2,
        student_terms=student_terms,
        student_id_col="id",
    )
    assert set(result["id"]) == {1}


def test_exclude_training_cohort_unknown_intensity_stays_excluded():
    df = pd.DataFrame(
        [
            _checkpoint_row(
                student_id=1,
                cohort_term="FALL",
                cohort="2024-25",
                intensity="FULL-TIME",
                term_rank=1,
            ),
            {
                "id": 2,
                "cohort_term": "FALL",
                "cohort": "2024-25",
                "student_term_enrollment_intensity": pd.NA,
                "academic_term": "SPRING",
                "academic_year": "2025-26",
                "term_rank": 1,
            },
        ]
    )
    student_terms = pd.DataFrame(
        [
            _entry_term_row(
                student_id=1,
                cohort_term="FALL",
                cohort="2024-25",
                intensity="FULL-TIME",
            ),
        ]
    )
    result = exclude_training_cohort_students(
        df,
        training_cohorts=["fall 2024-25"],
        as_of_term="spring 2025-26",
        intensity_time_limits=_INTENSITY_LIMITS,
        num_terms_in_year=2,
        student_terms=student_terms,
        student_id_col="id",
    )
    assert set(result["id"]) == {1}


def test_graduation_open_window_only_for_graduation():
    graduation = type(
        "Preprocessing",
        (),
        {
            "target": type(
                "Target",
                (),
                {
                    "type_": "graduation",
                    "intensity_time_limits": _INTENSITY_LIMITS,
                    "num_terms_in_year": 2,
                },
            )()
        },
    )()
    credits = type(
        "Preprocessing",
        (),
        {
            "target": type(
                "Target",
                (),
                {"type_": "credits_earned", "intensity_time_limits": _INTENSITY_LIMITS},
            )()
        },
    )()
    window = graduation_open_window(
        graduation, ["fall 2024-25", "spring 2025-26", "spring 2024-25"]
    )
    assert window["as_of_term"] == "spring 2025-26"
    assert window["num_terms_in_year"] == 2
    assert graduation_open_window(credits, ["spring 2025-26"]) == {}
    # Fall 2024, then Spring 2025, then Fall 2025.
    assert (
        graduation_open_window(graduation, ["spring 2024-25", "fall 2024-25"])[
            "as_of_term"
        ]
        == "spring 2024-25"
    )
    assert (
        graduation_open_window(graduation, ["spring 2024-25", "fall 2025-26"])[
            "as_of_term"
        ]
        == "fall 2025-26"
    )
