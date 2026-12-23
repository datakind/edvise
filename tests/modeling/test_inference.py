import numpy as np
import pandas as pd
import pytest

from edvise.dataio.read import read_features_table
from edvise.feature_generation.assemble_student_terms import (
    course_level_labels_for_run,
)
from edvise.feature_generation.constants import DEFAULT_COURSE_LEVEL_PATTERN
from edvise.feature_generation.course import course_level_labels

# PDP config templates. The default pattern matches only 3-digit numbers.
_TEMPLATE_COURSE_LEVEL_PATTERN = (
    r"^(?:[A-Z_-]+)?(?P<course_level>\d)\d{2}(?:-?[A-Z\d]+)?$"
)
from edvise.modeling.inference import (
    MAX_STUDENTS_FEATURES_WITH_MOST_IMPACT,
    _as_excel_csv_text,
    _get_mapped_feature_name,
    apply_course_level_labels,
    format_dataframe_for_excel_csv,
    is_feature_defined_in_table,
    select_top_features_for_display,
    generate_ranked_feature_table,
    sample_features_with_most_impact_students,
    top_shap_features,
    support_score_distribution_table,
)


@pytest.mark.parametrize(
    [
        "features",
        "unique_ids",
        "predicted_probabilities",
        "shap_values",
        "n_features",
        "needs_support_threshold_prob",
        "features_table",
        "exp",
    ],
    [
        (
            pd.DataFrame(
                {
                    "x1": ["val1", "val2", "val3"],
                    "x2": [True, False, True],
                    "x3": [2.0, 1.0001, 0.5],
                    "x4": [1, 2, 3],
                }
            ),
            pd.Series([1, 2, 3]),
            [0.9, 0.1, 0.5],
            np.array(
                [[1.0, 0.9, 0.8, 0.7], [0.0, -1.0, 0.9, -0.8], [0.25, 0.0, -0.5, 0.75]]
            ),
            3,
            0.5,
            {
                "x1": {"name": "feature #1"},
                "x2": {"name": "feature #2"},
                "x3": {"name": "feature #3"},
            },
            pd.DataFrame(
                {
                    "Student ID": ["1", "3", "2"],
                    "Support Score": ["0.90", "0.50", "0.10"],
                    "Indicator_1_Name": ["feature #1", "x4", "feature #2"],
                    "Indicator_1_Value": ["val1", "3", "False"],
                    "Indicator_1_Importance": ["1.00", "0.75", "-1.00"],
                    "Indicator_2_Name": ["feature #2", "feature #3", "feature #3"],
                    "Indicator_2_Value": ["True", "0.5", "1.0"],
                    "Indicator_2_Importance": ["0.90", "-0.50", "0.90"],
                    "Indicator_3_Name": ["feature #3", "feature #1", "x4"],
                    "Indicator_3_Value": ["2.0", "val3", "2"],
                    "Indicator_3_Importance": ["0.80", "0.25", "-0.80"],
                }
            ),
        ),
        (
            pd.DataFrame(
                {
                    "x1": ["val1", "val2", "val3"],
                    "x2": [True, False, True],
                    "x3": [2.0, 1.0, 0.5],
                    "x4": [1, 2, 3],
                }
            ),
            pd.Series([1, 2, 3]),
            [0.9, 0.1, 0.5],
            np.array(
                [[1.0, 0.9, 0.8, 0.7], [0.0, -1.0, 0.9, -0.8], [0.25, 0.0, -0.5, 0.75]]
            ),
            1,
            None,
            None,
            pd.DataFrame(
                {
                    "Student ID": ["1", "3", "2"],
                    "Support Score": ["0.90", "0.50", "0.10"],
                    "Indicator_1_Name": ["x1", "x4", "x2"],
                    "Indicator_1_Value": ["val1", "3", "False"],
                    "Indicator_1_Importance": ["1.00", "0.75", "-1.00"],
                }
            ),
        ),
    ],
)
def test_select_top_features_for_display(
    features,
    unique_ids,
    predicted_probabilities,
    shap_values,
    n_features,
    needs_support_threshold_prob,
    features_table,
    exp,
):
    obs = select_top_features_for_display(
        features,
        unique_ids,
        predicted_probabilities,
        shap_values,
        n_features=n_features,
        needs_support_threshold_prob=needs_support_threshold_prob,
        features_table=features_table,
    )
    assert isinstance(obs, pd.DataFrame) and not obs.empty
    assert pd.testing.assert_frame_equal(obs, exp) is None


def test_as_excel_csv_text_forces_text_formula():
    assert _as_excel_csv_text("0.90") == '="0.90"'
    assert _as_excel_csv_text("PART-TIME") == '="PART-TIME"'
    assert _as_excel_csv_text("\t3") == '="3"'
    assert _as_excel_csv_text('="already"') == '="already"'


def test_format_dataframe_for_excel_csv():
    df = pd.DataFrame({"Support Score": ["0.90"], "Indicator_1_Value": ["PART-TIME"]})
    out = format_dataframe_for_excel_csv(df)
    assert out.loc[0, "Support Score"] == '="0.90"'
    assert out.loc[0, "Indicator_1_Value"] == '="PART-TIME"'


@pytest.fixture
def ranked_feature_table_data():
    features = pd.DataFrame(
        {
            "pell_status": [False, True, False],
            "english_math_gateway": ["E", "M", "M"],
            "term_gpa": [4.0, 3.0, 2.0],
        }
    )
    shap_values = np.array(
        [
            [0.1, -0.2, 0.05],
            [0.3, 0.1, -0.05],
            [0.2, -0.1, 0.15],
        ]
    )
    features_table = {
        "pell_status": {"name": "Pell Status"},
        "english_math_gateway": {"name": "English or Math Gateway"},
        "term_gpa": {"name": "Term GPA"},
    }
    return features, shap_values, features_table


# --- generate_ranked_feature_table tests ---


@pytest.mark.parametrize("use_features_table", [True, False])
@pytest.mark.parametrize("metadata", [True, False])
def test_generate_ranked_feature_table_columns_and_sorting(
    ranked_feature_table_data, use_features_table, metadata
):
    """
    Verifies:
    - returned columns match expectation based on metadata flag
    - sorting is descending by numeric average |SHAP|
    - readable names resolve correctly with and without features_table
    """
    features, shap_values, features_table = ranked_feature_table_data
    selected_features_table = features_table if use_features_table else None

    result = generate_ranked_feature_table(
        features=features,
        shap_values=shap_values,
        features_table=selected_features_table,
        metadata=metadata,
    )

    assert isinstance(result, pd.DataFrame) and not result.empty

    # Columns expected
    base_cols = {
        "feature_name",
        "readable_feature_name",
        "data_type",
        "average_shap_magnitude",
    }
    if metadata:
        expected_cols = base_cols | {"short_feature_desc", "long_feature_desc"}
    else:
        expected_cols = base_cols

    assert set(result.columns) == expected_cols

    # Check sorting numerically by recomputing avg |SHAP|
    avg_abs = np.mean(np.abs(shap_values), axis=0)  # shape: (n_features,)

    # Map the dataframe values back to numeric for comparison
    def to_float(val: str) -> float:
        return 0.0 if val == "<0.0000" else float(val)

    df_values = result["average_shap_magnitude"].map(to_float).to_numpy()
    # Ensure descending
    assert np.all(df_values[:-1] >= df_values[1:])

    # Ensure values match the inputs (after rounding to 4 decimals as in the function)
    # Build a mapping from feature -> avg |SHAP|
    feat_to_avg = {col: round(float(v), 4) for col, v in zip(features.columns, avg_abs)}
    # Compare per-row by feature_name (original raw column)
    for _, row in result.iterrows():
        raw_feat = row["feature_name"]
        expected_val = feat_to_avg[raw_feat]
        observed_val = to_float(row["average_shap_magnitude"])
        assert observed_val == expected_val or (
            expected_val == 0.0 and observed_val == 0.0
        )

    # Name mapping expectations
    if use_features_table:
        # With a features table, we should see at least one human-friendly name
        assert (result["readable_feature_name"] == "English or Math Gateway").any()
    else:
        # Without a features table, readable names should fall back to raw column names
        assert (result["readable_feature_name"] == "term_gpa").any()


@pytest.mark.parametrize("metadata", [True, False])
def test_generate_ranked_feature_table_dtype_labels(
    ranked_feature_table_data, metadata
):
    """
    Spot-check that data_type is one of the three categories and that booleans/numerics/categoricals
    are labeled consistently.
    """
    features, shap_values, features_table = ranked_feature_table_data

    # Coerce one column to boolean and one to category for the test (if they exist)
    if "is_first_term" in features.columns:
        features = features.copy()
        features["is_first_term"] = features["is_first_term"].astype(bool)
    if "major" in features.columns:
        features = features.copy()
        features["major"] = features["major"].astype("category")

    result = generate_ranked_feature_table(
        features=features,
        shap_values=shap_values,
        features_table=features_table,
        metadata=metadata,
    )

    assert set(result["data_type"].unique()).issubset(
        {"Boolean", "Continuous", "Categorical"}
    )


def test_generate_ranked_feature_table_original_dtypes():
    """
    Test that original_dtypes correctly identifies boolean features that were
    converted to numeric types during sklearn processing.
    """
    # Create a feature that's float64 (simulating sklearn conversion)
    # but was originally boolean
    features = pd.DataFrame(
        {
            "cummax_in_12_creds_took_course_subject_area_math": [0.0, 1.0, 0.0],
            "term_gpa": [4.0, 3.0, 2.0],
            "course_grade_numeric_mean_cumstd": [1.5, 2.0, 1.8],
        }
    )
    shap_values = np.array(
        [
            [0.1, 0.05, 0.02],
            [0.3, -0.05, 0.01],
            [0.2, 0.15, 0.03],
        ]
    )

    # original_dtypes uses string values as they would be stored in JSON
    # This matches the actual format from MLflow: {"term_is_core": "bool", ...}
    original_dtypes = {
        "cummax_in_12_creds_took_course_subject_area_math": "bool",
        "term_gpa": "float64",
        "course_grade_numeric_mean_cumstd": "float64",
    }

    result = generate_ranked_feature_table(
        features=features,
        shap_values=shap_values,
        features_table=None,
        metadata=False,
        original_dtypes=original_dtypes,
    )

    # The boolean feature should be classified as "Boolean" even though it's float64
    bool_feature = result[
        result["feature_name"] == "cummax_in_12_creds_took_course_subject_area_math"
    ]
    assert len(bool_feature) == 1
    assert bool_feature.iloc[0]["data_type"] == "Boolean", (
        f"Expected 'Boolean' but got '{bool_feature.iloc[0]['data_type']}'"
    )

    # The numeric features should be classified as "Continuous"
    numeric_feature = result[result["feature_name"] == "term_gpa"]
    assert len(numeric_feature) == 1
    assert numeric_feature.iloc[0]["data_type"] == "Continuous"

    # Test that None original_dtypes works (backward compatibility)
    result_no_original = generate_ranked_feature_table(
        features=features,
        shap_values=shap_values,
        features_table=None,
        metadata=False,
        original_dtypes=None,
    )

    # Without original_dtypes, the float64 feature should be classified as "Continuous"
    bool_feature_no_original = result_no_original[
        result_no_original["feature_name"]
        == "cummax_in_12_creds_took_course_subject_area_math"
    ]
    assert len(bool_feature_no_original) == 1
    assert bool_feature_no_original.iloc[0]["data_type"] == "Continuous"


def test_generate_ranked_feature_table_prefers_original_dtype_with_missing_sentinel():
    features = pd.DataFrame(
        {
            "term_gpa": [4.0, "MISSING", 2.0],
            "is_first_term": [True, "MISSING", False],
        }
    )
    shap_values = np.array([[0.1, 0.2], [0.3, 0.1], [0.2, 0.4]])

    result = generate_ranked_feature_table(
        features=features,
        shap_values=shap_values,
        features_table=None,
        metadata=False,
        original_dtypes={"term_gpa": "float64", "is_first_term": "boolean"},
    ).set_index("feature_name")

    assert result.loc["term_gpa", "data_type"] == "Continuous"
    assert result.loc["is_first_term", "data_type"] == "Boolean"


# --- _get_mapped_feature_name tests ---


@pytest.mark.parametrize(
    ["feature_col", "features_table", "exp"],
    [
        (
            "academic_term",
            {"academic_term": {"name": "academic term"}},
            "academic term",
        ),
        ("foo_bar", {"academic_term": {"name": "academic term"}}, "foo_bar"),
        (
            "num_courses_course_subject_area_24",
            {
                r"num_courses_course_subject_area_(\d+)": {
                    "name": "number of courses taken in subject area {} this term"
                }
            },
            "number of courses taken in subject area 24 this term",
        ),
        (
            "num_courses_course_id_engl_101",
            {
                r"num_courses_course_id_(.*)": {
                    "name": "number of times course '{}' taken this term"
                }
            },
            "number of times course 'engl_101' taken this term",
        ),
        (
            "num_courses_course_id_engl_101_cumfrac",
            {
                r"num_courses_course_id_(.*)_cumfrac": {
                    "name": "fraction of times course '{}' taken so far"
                }
            },
            "fraction of times course 'engl_101' taken so far",
        ),
    ],
)
def test_get_mapped_feature_name_no_metadata(feature_col, features_table, exp):
    obs = _get_mapped_feature_name(feature_col, features_table, metadata=False)
    assert isinstance(obs, str)
    assert obs == exp


@pytest.mark.parametrize(
    ["feature_col", "features_table", "exp_defined"],
    [
        ("academic_term", {"academic_term": {"name": "academic term"}}, True),
        ("foo_bar", {"academic_term": {"name": "academic term"}}, False),
        (
            "num_courses_course_subject_area_51",
            {
                r"^num_courses_course_subject_area_(.*)$": {
                    "name": "number of courses taken in subject area {} this term"
                }
            },
            True,
        ),
        (
            "cummax_in_12_creds_took_course_id_englb_101",
            {
                r"^cummax_in_12_creds_took_course_id_(.*)$": {
                    "name": "course with id '{}' taken within student's first 12 credits"
                }
            },
            True,
        ),
    ],
)
def test_is_feature_defined_in_table(feature_col, features_table, exp_defined):
    assert is_feature_defined_in_table(feature_col, features_table) is exp_defined


@pytest.mark.parametrize(
    ["feature_col", "features_table", "exp_name"],
    [
        (
            "academic_term",
            {
                "academic_term": {
                    "name": "academic term",
                    "short_desc": "sd",
                    "long_desc": "ld",
                }
            },
            "academic term",
        ),
        (
            "foo_bar",
            {},
            "foo_bar",
        ),
        (
            "num_courses_course_subject_area_24",
            {
                r"num_courses_course_subject_area_(\d+)": {
                    "name": "number of courses taken in subject area {} this term",
                    "short_feature_desc": "short",
                    "long_feature_desc": "long",
                }
            },
            "number of courses taken in subject area 24 this term",
        ),
    ],
)
def test_get_mapped_feature_name_with_metadata(feature_col, features_table, exp_name):
    """
    When metadata=True, expect a 3-tuple: (name, short_desc|None, long_desc|None).
    """
    obs = _get_mapped_feature_name(feature_col, features_table, metadata=True)
    assert isinstance(obs, tuple) and len(obs) == 3
    name, short_desc, long_desc = obs
    assert name == exp_name
    # short/long may be None depending on table; just ensure tuple structure


def test_apply_course_level_labels_follows_the_feature_key_and_course_id():
    table = read_features_table("shared/assets/features_table.toml")
    labels = course_level_labels(
        pd.Series(["2100", "2200", "5100", "ENG5300A", "101", "3100", "410"]),
        _TEMPLATE_COURSE_LEVEL_PATTERN,
    )
    assert labels[2] == "2000"
    assert labels[5] == "5000"
    assert labels[1] == "100"
    assert labels[3] == "3000"
    assert labels[4] == "400"
    widened = apply_course_level_labels(table, labels)
    assert widened is not None

    name, short_desc, long_desc = _get_mapped_feature_name(
        "cumfrac_num_courses_course_level_2", widened, metadata=True
    )
    assert name == "fraction of 2000 level courses taken so far"
    assert (
        short_desc
        == "Share of all 2000 level courses a student took out of all courses they have taken up to that term"
    )
    assert long_desc is not None
    assert "2000 level" in long_desc
    assert "200 level" not in long_desc

    five_name, five_short, five_long = _get_mapped_feature_name(
        "frac_courses_course_level_5", widened, metadata=True
    )
    assert five_name == "fraction of 5000 level courses taken this term"
    assert five_short == "Share of a student's total courses that were 5000 level"
    assert five_long is not None
    assert "5000 level" in five_long
    assert "500 level" not in five_long

    one_name, _, _ = _get_mapped_feature_name(
        "frac_courses_course_level_1", widened, metadata=True
    )
    assert one_name == "fraction of 100 level courses taken this term"
    num_name, _, _ = _get_mapped_feature_name(
        "num_courses_course_level_5", widened, metadata=True
    )
    assert num_name == "number of 5000 level courses taken this term"
    cum_name, _, _ = _get_mapped_feature_name(
        "cumfrac_num_courses_course_level_5", widened, metadata=True
    )
    assert cum_name == "fraction of 5000 level courses taken so far"
    count_name, _, _ = _get_mapped_feature_name(
        "num_courses_course_level_2", widened, metadata=True
    )
    assert count_name == "number of 2000 level courses taken this term"
    assert "3000 or 400 level" in widened["cummean_course_level_mean"]["long_desc"]
    assert "100 and 400 level" in widened["cumstd_course_level_mean"]["long_desc"]
    assert widened["num_courses"] == table["num_courses"]
    assert "200 level" in table["cumfrac_num_courses_course_level_2"]["name"]
    assert "500 level" in table["frac_courses_course_level_5"]["name"]


def test_apply_course_level_labels_stays_inside_the_feature_key():
    table = {
        "frac_courses_course_level_5": {
            "name": "fraction of 500 level courses taken this term",
            "short_desc": "compared with 200 level",
            "long_desc": "500 level",
        },
        "frac_courses_course_level_2": {
            "name": "fraction of 200 level courses taken this term",
            "short_desc": "200 level",
            "long_desc": "200 level",
        },
    }
    labels = course_level_labels(
        pd.Series(["2100", "5100"]), _TEMPLATE_COURSE_LEVEL_PATTERN
    )
    widened = apply_course_level_labels(table, labels)
    assert widened is not None
    assert (
        widened["frac_courses_course_level_5"]["name"]
        == "fraction of 5000 level courses taken this term"
    )
    assert (
        widened["frac_courses_course_level_5"]["short_desc"]
        == "compared with 200 level"
    )
    assert (
        widened["frac_courses_course_level_2"]["name"]
        == "fraction of 2000 level courses taken this term"
    )


def test_apply_course_level_labels_keeps_every_width_in_one_feature():
    table = read_features_table("shared/assets/features_table.toml")
    labels = course_level_labels(
        pd.Series(["500", "501", "5100", "0100", "101"]),
        _TEMPLATE_COURSE_LEVEL_PATTERN,
    )
    assert labels[5] == "500 or 5000"
    assert labels[0] == "0000"
    widened = apply_course_level_labels(table, labels)
    assert widened is not None
    assert (
        widened["frac_courses_course_level_5"]["name"]
        == "fraction of 500 or 5000 level courses taken this term"
    )
    assert "0000 or 100 level" in widened["frac_courses_course_level_0_1"]["long_desc"]
    assert (
        "0000 or 100 level"
        in widened["cumfrac_num_courses_course_level_0_1"]["short_desc"]
    )


def test_apply_course_level_labels_fills_only_the_levels_named_by_the_key():
    table = {
        "frac_courses_course_level_0_1": {
            "name": "fraction of intro level courses taken this term",
            "short_desc": "000 or 100 level, unlike 200 level",
            "long_desc": "000 or 100 level",
        }
    }
    labels = course_level_labels(
        pd.Series(["0100", "1100", "2100"]), _TEMPLATE_COURSE_LEVEL_PATTERN
    )
    widened = apply_course_level_labels(table, labels)
    assert widened is not None
    assert (
        widened["frac_courses_course_level_0_1"]["short_desc"]
        == "0000 or 1000 level, unlike 200 level"
    )
    assert widened["frac_courses_course_level_0_1"]["long_desc"] == "0000 or 1000 level"
    assert table["frac_courses_course_level_0_1"]["short_desc"].endswith("200 level")


def test_apply_course_level_labels_does_not_widen_a_label_twice():
    table = {
        "frac_courses_course_level_5": {
            "name": "fraction of 500 level courses taken this term",
            "short_desc": "500 level",
            "long_desc": "500 level",
        }
    }
    once = apply_course_level_labels(table, {5: "5000"})
    twice = apply_course_level_labels(once, {5: "5000"})
    assert once is not None and twice is not None
    assert (
        twice["frac_courses_course_level_5"]["name"]
        == "fraction of 5000 level courses taken this term"
    )
    assert twice["frac_courses_course_level_5"]["long_desc"] == "5000 level"


def test_apply_course_level_labels_leaves_three_digit_labels_untouched():
    table = {
        "frac_courses_course_level_2": {
            "name": "fraction of 200 level courses taken this term",
            "short_desc": "200 level",
            "long_desc": "200 level",
        },
        "num_courses": {"name": "number of courses taken this term"},
    }
    labels = course_level_labels(pd.Series(["210", "220", "210"]))
    assert labels == {2: "200"}
    assert apply_course_level_labels(table, labels) is table


def test_apply_course_level_labels_leaves_table_when_there_are_no_course_ids():
    table = {
        "frac_courses_course_level_5": {
            "name": "fraction of 500 level courses taken this term",
            "short_desc": "Share of a student's total courses that were 500 level",
            "long_desc": "500 level courses",
        }
    }
    assert apply_course_level_labels(table, None) is table
    assert apply_course_level_labels(table, {}) is table
    assert apply_course_level_labels(None, {5: "5000"}) is None


@pytest.mark.parametrize(
    ["numbers", "pattern", "exp"],
    [
        (["101", "210", "ENG301A"], DEFAULT_COURSE_LEVEL_PATTERN, {1: "100", 2: "200"}),
        (["510", "5100"], DEFAULT_COURSE_LEVEL_PATTERN, {5: "500"}),
        (["510", "5100"], _TEMPLATE_COURSE_LEVEL_PATTERN, {5: "500 or 5000"}),
        (
            ["1200", "ENG2001", "MATH1100"],
            _TEMPLATE_COURSE_LEVEL_PATTERN,
            {1: "1000", 2: "2000"},
        ),
        (
            ["210", "220", "5100", "ENG5300A", "MATH 5001"],
            _TEMPLATE_COURSE_LEVEL_PATTERN,
            {2: "200", 5: "5000"},
        ),
        (["500", "5000"], _TEMPLATE_COURSE_LEVEL_PATTERN, {5: "500 or 5000"}),
        (["098", "0100", "0120"], _TEMPLATE_COURSE_LEVEL_PATTERN, {0: "000 or 0000"}),
        (["12", "9", "101"], DEFAULT_COURSE_LEVEL_PATTERN, {1: "100"}),
        ([None, "", "not-a-course"], DEFAULT_COURSE_LEVEL_PATTERN, {}),
        (
            ["2001", "210", "4100", "4200"],
            _TEMPLATE_COURSE_LEVEL_PATTERN,
            {2: "200 or 2000", 4: "4000"},
        ),
        (["2001-01", "210"], _TEMPLATE_COURSE_LEVEL_PATTERN, {2: "200"}),
        (["ENG51000A"], _TEMPLATE_COURSE_LEVEL_PATTERN, {5: "50000"}),
        (["5100", "5100", "5100", "510"], DEFAULT_COURSE_LEVEL_PATTERN, {5: "500"}),
        (
            ["500", "5000", "50000"],
            _TEMPLATE_COURSE_LEVEL_PATTERN,
            {5: "500 or 5000 or 50000"},
        ),
        (
            [5100, 2200, 101],
            _TEMPLATE_COURSE_LEVEL_PATTERN,
            {1: "100", 2: "2000", 5: "5000"},
        ),
        (
            [" 5100 ", "ENG 2001", "6000", "901"],
            _TEMPLATE_COURSE_LEVEL_PATTERN,
            {5: "5000", 6: "6000", 9: "900"},
        ),
    ],
)
def test_course_level_labels(numbers, pattern, exp):
    assert course_level_labels(pd.Series(numbers, dtype="object"), pattern) == exp


def test_course_level_labels_for_run(tmp_path):
    assert course_level_labels_for_run(tmp_path) == {}
    pd.DataFrame({"other": ["1200"]}).to_parquet(
        tmp_path / "df_course_standardized.parquet"
    )
    assert course_level_labels_for_run(tmp_path) == {}
    pd.DataFrame(
        {"course_number": ["210", "220", "5100", "ENG5300", "101"]}
    ).to_parquet(tmp_path / "df_course_standardized.parquet")
    assert course_level_labels_for_run(tmp_path) == {1: "100", 2: "200"}
    assert course_level_labels_for_run(
        tmp_path, pattern=_TEMPLATE_COURSE_LEVEL_PATTERN
    ) == {1: "100", 2: "200", 5: "5000"}
    pd.DataFrame({"course_number": ["5100", "5100", "510", "5100"]}).to_parquet(
        tmp_path / "df_course_standardized.parquet"
    )
    assert course_level_labels_for_run(tmp_path) == {5: "500"}
    assert course_level_labels_for_run(
        tmp_path, pattern=_TEMPLATE_COURSE_LEVEL_PATTERN
    ) == {5: "500 or 5000"}


@pytest.fixture
def sample_data():
    features = pd.DataFrame(
        {
            "feature1": [1, 2, 3],
            "feature2": [4, 5, 6],
            "feature3": [7, 8, 9],
            "feature4": [0, 1, 0],
            "feature5": [2, 2, 2],
            "feature6": [1, 1, 1],
            "feature7": [0, 0, 1],
            "feature8": [3, 3, 3],
            "feature9": [4, 4, 4],
            "feature10": [5, 5, 5],
            "feature11": [6, 6, 6],
        }
    )
    unique_ids = pd.Series([101, 102, 103])
    shap_values = np.array(
        [
            [0.1, 0.3, 0.2, 0.0, 0.4, 0.1, 0.0, 0.3, 0.2, 0.5, 0.6],
            [0.2, 0.2, 0.1, 0.0, 0.3, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
            [0.3, 0.1, 0.3, 0.0, 0.2, 0.0, 0.0, 0.1, 0.4, 0.3, 0.4],
        ]
    )
    features_table = {
        "feature1": {
            "name": "Feature 1 Name",
            "short_desc": "A short description of feature 1",
            "long_desc": "A long description of feature 1",
        },
        "feature2": {
            "name": "Feature 2 Name",
            "short_desc": "A short description of feature 2",
            "long_desc": "A long description of feature 2",
        },
        "feature3": {
            "name": "Feature 3 Name",
        },
    }
    return features, unique_ids, shap_values, features_table


def test_top_shap_features_behavior(sample_data):
    features, unique_ids, shap_values, features_table = sample_data
    result = top_shap_features(
        features, unique_ids, shap_values, features_table=features_table
    )

    # Check output shape and columns
    assert isinstance(result, pd.DataFrame)
    assert set(result.columns) == {
        "student_id",
        "feature_name",
        "shap_value",
        "feature_value",
        "feature_readable_name",
        "feature_short_desc",
        "feature_long_desc",
    }

    # Check top 10 feature selection
    top_features = result["feature_name"].unique()
    assert len(top_features) == 10

    grouped = result.groupby("feature_readable_name")["shap_value"].apply(
        lambda x: np.mean(np.abs(x))
    )
    shap_values = grouped.sort_values(ascending=False).values
    assert all(
        shap_values[i] >= shap_values[i + 1] for i in range(len(shap_values) - 1)
    )

    assert len(grouped) == 10
    print(grouped)
    assert grouped.index[0] == "Feature 1 Name"
    assert grouped.index[1] == "Feature 2 Name"

    assert (
        result["feature_short_desc"]
        .apply(lambda x: isinstance(x, str) or x is None)
        .all()
    )
    assert (
        result["feature_long_desc"]
        .apply(lambda x: isinstance(x, str) or x is None)
        .all()
    )


def test_handles_fewer_than_10_features():
    features = pd.DataFrame(
        {
            "feature1": [1, 2],
            "feature2": [3, 4],
        }
    )
    unique_ids = pd.Series([1, 2])
    shap_values = np.array([[0.5, 0.1], [0.3, 0.4]])

    result = top_shap_features(features, unique_ids, shap_values)
    assert set(result["feature_name"].unique()) == {"feature1", "feature2"}
    assert len(result) == 4  # 2 students × 2 features


def test_empty_input():
    features = pd.DataFrame()
    unique_ids = pd.Series(dtype=int)
    shap_values = np.empty((0, 0))

    with pytest.raises(ValueError):
        top_shap_features(features, unique_ids, shap_values)


def test_sample_features_with_most_impact_students_keeps_small_cohorts():
    df = pd.DataFrame(
        {
            "student_id": [1, 1, 2, 2],
            "feature_name": ["f1", "f2", "f1", "f2"],
            "shap_value": [0.1, 0.2, 0.3, 0.4],
        }
    )

    result = sample_features_with_most_impact_students(df, max_students=4)

    pd.testing.assert_frame_equal(result, df)


def test_sample_features_with_most_impact_students_caps_large_cohorts():
    n_students = MAX_STUDENTS_FEATURES_WITH_MOST_IMPACT + 500
    n_features = 10
    rows = []
    for student_id in range(n_students):
        for feature_idx in range(n_features):
            rows.append(
                {
                    "student_id": student_id,
                    "feature_name": f"feature_{feature_idx}",
                    "shap_value": 0.1,
                }
            )
    df = pd.DataFrame(rows)

    result = sample_features_with_most_impact_students(
        df,
        max_students=MAX_STUDENTS_FEATURES_WITH_MOST_IMPACT,
        random_state=42,
    )

    assert result["student_id"].nunique() == MAX_STUDENTS_FEATURES_WITH_MOST_IMPACT
    assert len(result) == MAX_STUDENTS_FEATURES_WITH_MOST_IMPACT * n_features
    assert result.groupby("student_id").size().eq(n_features).all()


def test_support_score_distribution_table():
    unique_ids = pd.Series([1, 2, 3])
    predicted_probabilities = [0.9, 0.1, 0.5]

    result = support_score_distribution_table(
        df_serving=pd.DataFrame({"x1": [1, 2, 3]}),
        unique_ids=unique_ids,
        pred_probs=predicted_probabilities,
        shap_values=pd.DataFrame(np.zeros((3, 1))),
        inference_params={"num_top_features": 3, "min_prob_pos_label": 0.5},
        features_table=None,
    )

    assert isinstance(result, pd.DataFrame)
    assert set(result.columns) == {
        "bin_lower",
        "bin_upper",
        "support_score",
        "count_of_students",
        "pct",
    }
    assert result["count_of_students"].sum() == len(unique_ids)
    assert np.isclose(result["pct"].sum(), 1.0, atol=1e-6)

    bin_width = 0.2 / 5
    # Binning logic checks
    for _, row in result.iterrows():
        expected_midpoint = (row["bin_lower"] + row["bin_upper"]) / 2.0
        assert np.isclose(row["support_score"], expected_midpoint, atol=1e-8)
        assert np.isclose(row["bin_upper"] - row["bin_lower"], bin_width, atol=1e-8)
        assert 0.0 <= row["bin_lower"] < row["bin_upper"] <= 1.0
