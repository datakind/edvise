import numpy as np
import pandas as pd
import pytest

from edvise.modeling import feature_selection as fs


@pytest.fixture(scope="module")
def df():
    return pd.DataFrame(
        {
            "id": ["01", "02", "03", "04", "05"],
            "categorical_feature": ["a", "a", "b", "c", "b"],
            "include_feature": [3.142, 1.414, 1.618, 2.718, 0.693],
            "good_feature": [1, 2, 3, 4, 5],
            "partially_incomplete_feature": [np.nan, np.nan, 8, 5, 3],
            "incomplete_feature": [np.nan, 0.0, np.nan, np.nan, np.nan],
            "low_variance_feature": [1, 1, 1, 1, 2],
            "zero_variance_feature": [1, 1, 1, 1, 1],
            "high_collinear_feature": [6, 7, 8, 9, 10],
            "low_collinear_feature": [6.5, 1.5, 4, 3.5, 2],
        }
    ).astype({"id": "string", "categorical_feature": "category"})


@pytest.mark.parametrize(
    ["threshold", "exp_dropped_cols"],
    [
        (0.5, ["incomplete_feature"]),
        (0.4, ["incomplete_feature", "partially_incomplete_feature"]),
    ],
)
def test_drop_incomplete_features(df, threshold, exp_dropped_cols):
    df_result = fs.drop_incomplete_features(df, threshold=threshold)
    assert df.columns.difference(df_result.columns).tolist() == exp_dropped_cols
    assert df_result.shape[0] == df.shape[0]


def test_select_features_caps_incomplete_threshold(df, caplog):
    """Values above MAX_INCOMPLETE_THRESHOLD are capped before dropping incompletes."""
    # partially_incomplete_feature is 40% null; incomplete_feature is 80% null.
    # Cap at 0.2 => both drop. Without the cap (0.5), only incomplete_feature drops.
    with caplog.at_level("WARNING"):
        df_result = fs.select_features(
            df,
            non_feature_cols=["id"],
            force_include_cols=["include_feature"],
            incomplete_threshold=0.5,
            low_variance_threshold=0.0,
            collinear_threshold=None,
        )
    dropped = df.columns.difference(df_result.columns).tolist()
    assert "incomplete_feature" in dropped
    assert "partially_incomplete_feature" in dropped
    assert any("capping for feature selection" in msg for msg in caplog.messages)
    assert not any("low_variance_threshold" in msg for msg in caplog.messages)


def test_select_features_allows_stricter_incomplete_threshold(df):
    df_result = fs.select_features(
        df,
        non_feature_cols=["id"],
        force_include_cols=["include_feature"],
        incomplete_threshold=0.1,
        low_variance_threshold=0.0,
        collinear_threshold=None,
    )
    dropped = df.columns.difference(df_result.columns).tolist()
    assert "incomplete_feature" in dropped
    assert "partially_incomplete_feature" in dropped


def test_drop_low_variance_features_drops_exact_constants(df):
    """tol=0.99 drops a single value and keeps a column that is only 80% one value."""
    df_result = fs.drop_low_variance_features(df)
    dropped = set(df.columns.difference(df_result.columns))
    assert "zero_variance_feature" in dropped
    assert "low_variance_feature" in df_result.columns
    # One non-null value in five rows is under 99% of the row total.
    assert "incomplete_feature" in df_result.columns
    assert df_result.shape[0] == df.shape[0]


def test_drop_low_variance_features_drops_constant_labels():
    features = pd.DataFrame(
        {
            "const_label": pd.Series(["fall", "fall", "fall"], dtype="category"),
            "const_bool": [True, True, True],
            "grade": pd.Series(["A", "B", "A"], dtype="string"),
        }
    )
    returned = fs.drop_low_variance_features(features)
    assert returned.columns.tolist() == ["grade"]


def test_drop_low_variance_features_counts_nulls_in_the_row_total():
    """A repeated value must cover 99% of rows. Nulls stay in that total."""
    mostly_null = pd.DataFrame(
        {"mostly_null_constant": [1.0, np.nan, 1.0], "other": [1, 2, 3]}
    )
    assert fs.drop_low_variance_features(mostly_null).columns.tolist() == [
        "mostly_null_constant",
        "other",
    ]
    with_one_null = pd.DataFrame(
        {"almost_constant": [1.0] * 99 + [np.nan], "other": range(100)}
    )
    assert fs.drop_low_variance_features(with_one_null).columns.tolist() == ["other"]


def test_select_features_does_not_apply_variance_threshold(df, caplog):
    with caplog.at_level("WARNING"):
        result = fs.select_features(
            df,
            non_feature_cols=["id"],
            force_include_cols=["include_feature"],
            low_variance_threshold=0.2,
            collinear_threshold=None,
        )
    assert "low_variance_feature" in result.columns
    assert "zero_variance_feature" not in result.columns
    assert any(
        "deprecated" in message and "ignored" in message for message in caplog.messages
    )


def test_drop_duplicate_features_bool_matches_numeric_twin():
    related_features = pd.DataFrame(
        {
            "A": [2, 12, 6.5, 4, 3.5],
            "bool": [True, False, True, False, True],
            "numeric": [1, 0, 1, 0, 1],
        }
    )
    returned_df = fs.drop_duplicate_features(related_features, force_include_cols=[])
    assert returned_df.columns.tolist() == ["A", "bool"]
    assert returned_df.shape[0] == related_features.shape[0]


def test_drop_duplicate_features_drops_every_twin_set(caplog):
    """Every identical pair is removed, including numeric-only frames and categoricals."""
    features = pd.DataFrame(
        {
            "a": [1, 2, 3, 4],
            "a_copy": [1, 2, 3, 4],
            "b": [8, 1, 3, 5],
            "b_copy": [8, 1, 3, 5],
            "color": pd.Series(["red", "blue", "red", "green"], dtype="category"),
            "color_copy": pd.Series(["red", "blue", "red", "green"], dtype="string"),
        }
    )
    with caplog.at_level("INFO"):
        returned_df = fs.drop_duplicate_features(features)
    assert returned_df.columns.tolist() == ["a", "b", "color"]
    summary = next(
        message for message in caplog.messages if message.startswith("dropping")
    )
    assert "a_copy (duplicate of a)" in summary
    assert "b_copy (duplicate of b)" in summary
    assert "color_copy (duplicate of color)" in summary


def test_drop_duplicate_features_distinguishes_null_positions():
    features = pd.DataFrame(
        {
            "a": [1.0, np.nan, 3.0],
            "same": [1.0, np.nan, 3.0],
            "different": [1.0, 2.0, 3.0],
        }
    )
    returned_df = fs.drop_duplicate_features(features)
    assert returned_df.columns.tolist() == ["a", "different"]


def test_drop_duplicate_features_prefers_force_include_over_earlier_twin():
    features = pd.DataFrame(
        {"copy": [1, 2, 3], "original": [1, 2, 3], "other": [3, 1, 2]}
    )
    returned_df = fs.drop_duplicate_features(features, force_include_cols=["original"])
    assert returned_df.columns.tolist() == ["original", "other"]


def test_drop_duplicate_features_warns_when_force_includes_match(caplog):
    features = pd.DataFrame(
        {
            "keep_me": [1, 2, 3, 4],
            "also_forced": [1, 2, 3, 4],
            "other": [4, 1, 3, 2],
        }
    )
    with caplog.at_level("WARNING"):
        returned_df = fs.drop_duplicate_features(
            features, force_include_cols=["also_forced", "keep_me"]
        )
    assert returned_df.columns.tolist() == ["keep_me", "other"]
    assert any(
        "Duplicate force-included columns" in message for message in caplog.messages
    )


def test_select_features_drops_identical_columns_before_model_selection():
    """Identical numerics are removed even when the frame has no boolean column.

    Keeping the earlier column shows the duplicate step ran before the model.
    """
    features = pd.DataFrame(
        {
            "a": [1, 2, 3, 4, 5],
            "a_copy": [1, 2, 3, 4, 5],
            "b": [5, 1, 4, 2, 3],
            "b_copy": [5, 1, 4, 2, 3],
            "c": [0, 1, 0, 1, 0],
        }
    )
    returned_df = fs.select_features(
        features,
        force_include_cols=["b_copy"],
        collinear_threshold=1e12,
    )
    assert returned_df.columns.tolist() == ["a", "b_copy", "c"]


def _predictive_frame() -> pd.DataFrame:
    signal = np.linspace(-3, 3, 120)
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "target": (signal > 0).astype(int),
            "frac_courses_passed": signal,
            "num_credits_earned": rng.normal(size=signal.shape[0]),
            "noise": rng.normal(size=signal.shape[0]),
        }
    )


def test_shuffling_keeps_the_predictive_feature_and_force_include():
    features = _predictive_frame()
    returned = fs.drop_by_shuffling(
        features.drop(columns=["target"]),
        target_col="target",
        target=features["target"],
        force_include_cols=["num_credits_earned"],
        random_state=0,
    )
    assert "frac_courses_passed" in returned.columns
    assert "num_credits_earned" in returned.columns
    assert returned.shape[0] == len(features)


def test_select_features_restores_an_empty_family_after_shuffling():
    features = _predictive_frame()
    predictors = features.drop(columns=["target"])
    shuffled = fs.drop_by_shuffling(
        predictors,
        target_col="target",
        target=features["target"],
        random_state=0,
    )
    assert "frac_courses_passed" in shuffled.columns
    assert "num_credits_earned" not in shuffled.columns
    returned = fs.select_features(
        features,
        non_feature_cols=["target"],
        target_col="target",
        random_state=0,
    )
    assert "frac_courses_passed" in returned.columns
    assert "num_credits_earned" in returned.columns
    assert "target" in returned.columns


def test_apply_feature_family_quotas_does_not_restore_mostly_null_columns():
    source = pd.DataFrame(
        {
            "frac_courses_passed": [0.2, 0.8, 0.4, 0.9],
            "num_courses_passed": [pd.NA, pd.NA, pd.NA, 1],
            "course_grade_numeric_mean_diff_prev_term": [pd.NA, pd.NA, pd.NA, pd.NA],
            "noise": [1, 0, 1, 0],
        }
    )
    selected = source.loc[:, ["noise"]]
    restored = fs.apply_feature_family_quotas(
        selected,
        source,
        candidate_cols=source.columns,
        incomplete_cols=[
            "num_courses_passed",
            "course_grade_numeric_mean_diff_prev_term",
        ],
        aucs=pd.Series(
            {
                "frac_courses_passed": 0.90,
                "num_courses_passed": 0.99,
                "course_grade_numeric_mean_diff_prev_term": 0.99,
            }
        ),
    )
    assert restored.columns.tolist() == ["frac_courses_passed", "noise"]


def test_select_features_leaves_mostly_null_columns_dropped():
    features = pd.DataFrame(
        {
            "target": [0, 1, 0, 1],
            "frac_courses_passed": [0.2, 0.8, 0.4, 0.9],
            "num_courses_passed": [pd.NA, pd.NA, pd.NA, 1],
            "course_grade_numeric_mean_diff_prev_term": [pd.NA, pd.NA, pd.NA, pd.NA],
        }
    )
    selected = fs.select_features(
        features,
        non_feature_cols=["target"],
        target_col="target",
        collinear_threshold=None,
    )
    assert "frac_courses_passed" in selected.columns
    assert "num_courses_passed" not in selected.columns
    assert "course_grade_numeric_mean_diff_prev_term" not in selected.columns


def test_apply_feature_family_quotas_drops_weakest_above_the_max():
    source = pd.DataFrame(
        {
            "frac_courses_passed": [0.2, 0.8, 0.4, 0.9],
            "frac_courses_completed": [0.1, 0.7, 0.2, 0.8],
            "frac_courses_grade_above_section_avg": [0.0, 1.0, 0.0, 1.0],
            "student_pass_rate_above_sections_avg": [0, 0, 1, 1],
            "noise": [1, 0, 1, 0],
        }
    )
    trimmed = fs.apply_feature_family_quotas(
        source,
        source,
        candidate_cols=source.columns,
        max_count=3,
        aucs=pd.Series(
            {
                "frac_courses_passed": 0.90,
                "frac_courses_completed": 0.80,
                "frac_courses_grade_above_section_avg": 0.70,
                "student_pass_rate_above_sections_avg": 0.10,
            }
        ),
    )
    assert trimmed.columns.tolist() == [
        "frac_courses_passed",
        "frac_courses_completed",
        "frac_courses_grade_above_section_avg",
        "noise",
    ]


def test_apply_feature_family_quotas_keeps_force_includes_above_the_max(caplog):
    source = pd.DataFrame(
        {
            "frac_courses_passed": [0.2, 0.8, 0.4, 0.9],
            "num_courses_passed": [1, 4, 2, 5],
            "noise": [1, 0, 1, 0],
        }
    )
    with caplog.at_level("WARNING"):
        kept = fs.apply_feature_family_quotas(
            source,
            source,
            candidate_cols=source.columns,
            force_include_cols=["frac_courses_passed", "num_courses_passed"],
            max_count=1,
            aucs=pd.Series({"frac_courses_passed": 0.90, "num_courses_passed": 0.20}),
        )
    assert kept.columns.tolist() == [
        "frac_courses_passed",
        "num_courses_passed",
        "noise",
    ]
    assert any("force-included" in message for message in caplog.messages)


def test_apply_feature_family_quotas_keeps_one_prefix_twin():
    source = pd.DataFrame(
        {
            "num_credits_earned": [1, 4, 2, 8],
            "frac_credits_earned": [0.1, 0.4, 0.2, 0.8],
            "cummin_num_credits_earned": [1, 1, 1, 1],
            "num_courses_grade_is_failing_or_withdrawal": [1, 2, 1, 2],
            "frac_courses_grade_is_failing_or_withdrawal": [0.2, 0.5, 0.1, 0.4],
            "noise": [0, 1, 0, 1],
        }
    )
    kept = fs.apply_feature_family_quotas(
        source.drop(columns=["frac_credits_earned", "cummin_num_credits_earned"]),
        source,
        candidate_cols=source.columns,
        aucs=pd.Series(
            {
                "frac_credits_earned": 0.95,
                "num_credits_earned": 0.70,
                "cummin_num_credits_earned": 0.40,
                "frac_courses_grade_is_failing_or_withdrawal": 0.80,
                "num_courses_grade_is_failing_or_withdrawal": 0.80,
            }
        ),
    )
    assert kept.columns.tolist() == [
        "frac_credits_earned",
        "frac_courses_grade_is_failing_or_withdrawal",
        "noise",
    ]


def test_course_id_stem_groups_the_same_course():
    assert fs.course_id_stem("num_courses_course_id_psy_101") == "psy_101"
    assert fs.course_id_stem("frac_courses_course_id_psy_101") == "psy_101"
    assert fs.course_id_stem("took_course_id_psy_101") == "psy_101"
    assert fs.course_id_stem("cumfrac_num_courses_course_id_psy_101") == "psy_101"
    assert fs.course_id_stem("cumsum_num_courses_course_id_psy_101") == "psy_101"
    assert fs.course_id_stem("cummax_took_course_id_psy_101") == "psy_101"
    assert fs.course_id_stem("cummax_in_12_creds_took_course_id_psy_101") == "psy_101"
    assert fs.course_id_stem("num_courses_course_grade_a") is None
    assert fs.course_id_stem("took_course_subject_area_51") is None
    assert fs.course_id_stem("frac_courses_passed") is None


def test_collapse_same_course_keeps_the_stronger_column():
    source = pd.DataFrame(
        {
            "frac_courses_course_id_psy_101": [0.0, 0.5, 1.0, 0.2],
            "num_courses_course_id_psy_101": [0, 1, 2, 1],
            "took_course_id_psy_101": [False, True, True, True],
            "frac_courses_course_id_eng_101": [0.1, 0.0, 0.4, 0.2],
            "num_courses_course_grade_a": [1, 0, 2, 1],
            "took_course_subject_area_51": [True, False, True, False],
            "noise": [1, 0, 1, 0],
        }
    )
    kept = fs.collapse_same_course_features(
        source,
        source,
        candidate_cols=source.columns,
        aucs=pd.Series(
            {
                "frac_courses_course_id_psy_101": 0.80,
                "num_courses_course_id_psy_101": 0.70,
                "took_course_id_psy_101": 0.60,
                "frac_courses_course_id_eng_101": 0.55,
                "num_courses_course_grade_a": 0.90,
            }
        ),
    )
    assert kept.columns.tolist() == [
        "frac_courses_course_id_psy_101",
        "frac_courses_course_id_eng_101",
        "num_courses_course_grade_a",
        "took_course_subject_area_51",
        "noise",
    ]


def test_collapse_same_course_replaces_a_weaker_selected_column():
    source = pd.DataFrame(
        {
            "frac_courses_course_id_psy_101": [0.0, 0.5, 1.0, 0.2],
            "num_courses_course_id_psy_101": [0, 1, 2, 1],
            "took_course_id_psy_101": [False, True, True, True],
        }
    )
    kept = fs.collapse_same_course_features(
        source.loc[:, ["took_course_id_psy_101"]],
        source,
        candidate_cols=source.columns,
        aucs=pd.Series(
            {
                "frac_courses_course_id_psy_101": 0.80,
                "num_courses_course_id_psy_101": 0.70,
                "took_course_id_psy_101": 0.60,
            }
        ),
    )
    assert kept.columns.tolist() == ["frac_courses_course_id_psy_101"]


def test_collapse_same_course_prefers_a_fraction_when_scores_tie():
    source = pd.DataFrame(
        {
            "num_courses_course_id_psy_101": [0, 1, 2, 1],
            "frac_courses_course_id_psy_101": [0.0, 0.5, 1.0, 0.2],
            "took_course_id_psy_101": [False, True, True, True],
            "cummax_took_course_id_psy_101": [False, True, True, True],
        }
    )
    kept = fs.collapse_same_course_features(
        source,
        source,
        candidate_cols=source.columns,
        aucs=pd.Series({col: 0.70 for col in source.columns}),
    )
    assert kept.columns.tolist() == ["frac_courses_course_id_psy_101"]


def test_collapse_same_course_does_not_restore_a_mostly_null_column():
    source = pd.DataFrame(
        {
            "frac_courses_course_id_psy_101": [pd.NA, pd.NA, pd.NA, 0.2],
            "num_courses_course_id_psy_101": [0, 1, 2, 1],
        }
    )
    kept = fs.collapse_same_course_features(
        source.loc[:, ["num_courses_course_id_psy_101"]],
        source,
        candidate_cols=source.columns,
        incomplete_cols=["frac_courses_course_id_psy_101"],
        aucs=pd.Series(
            {
                "frac_courses_course_id_psy_101": 0.99,
                "num_courses_course_id_psy_101": 0.60,
            }
        ),
    )
    assert kept.columns.tolist() == ["num_courses_course_id_psy_101"]


def test_collapse_same_course_keeps_a_forced_weaker_column(caplog):
    source = pd.DataFrame(
        {
            "frac_courses_course_id_psy_101": [0.0, 0.5, 1.0, 0.2],
            "num_courses_course_id_psy_101": [0, 1, 2, 1],
            "took_course_id_psy_101": [False, True, True, True],
        }
    )
    with caplog.at_level("WARNING"):
        kept = fs.collapse_same_course_features(
            source,
            source,
            candidate_cols=source.columns,
            force_include_cols=[
                "num_courses_course_id_psy_101",
                "took_course_id_psy_101",
            ],
            aucs=pd.Series(
                {
                    "frac_courses_course_id_psy_101": 0.90,
                    "num_courses_course_id_psy_101": 0.40,
                    "took_course_id_psy_101": 0.30,
                }
            ),
        )
    assert kept.columns.tolist() == [
        "num_courses_course_id_psy_101",
        "took_course_id_psy_101",
    ]
    assert any("force-included" in message for message in caplog.messages)


def test_select_features_keeps_one_column_per_course():
    features = pd.DataFrame(
        {
            "target": [0, 1, 0, 1],
            "frac_courses_course_id_psy_101": [0.0, 1.0, 0.0, 1.0],
            "num_courses_course_id_psy_101": [0, 2, 0, 1],
            "took_course_id_psy_101": [False, True, False, True],
            "frac_courses_course_id_mat_126": [0.2, 0.1, 0.4, 0.0],
            "num_courses_course_grade_a": [1, 3, 1, 4],
        }
    )
    selected = fs.select_features(
        features,
        non_feature_cols=["target"],
        target_col="target",
        collinear_threshold=None,
    )
    assert "frac_courses_course_id_psy_101" in selected.columns
    assert "num_courses_course_id_psy_101" not in selected.columns
    assert "took_course_id_psy_101" not in selected.columns
    assert "frac_courses_course_id_mat_126" in selected.columns
    assert "num_courses_course_grade_a" in selected.columns
    assert "target" in selected.columns


def test_shuffling_uses_an_absolute_auc_floor(monkeypatch):
    from feature_engine.selection import SelectByShuffling

    captured: dict[str, float | None] = {}

    class _RecordingSelector(SelectByShuffling):
        def __init__(self, *args, **kwargs):
            captured["threshold"] = kwargs.get("threshold")
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(
        "feature_engine.selection.SelectByShuffling", _RecordingSelector
    )
    features = _predictive_frame()
    features["flat"] = 0.0
    returned = fs.drop_by_shuffling(
        features.drop(columns=["target"]),
        target_col="target",
        target=features["target"],
        random_state=0,
    )
    assert captured["threshold"] == fs.SHUFFLE_AUC_DROP_MIN
    assert "frac_courses_passed" in returned.columns
    assert "flat" not in returned.columns


def _checkpoint(type_: str, n: int | None = None) -> object:
    return type("Checkpoint", (), {"type_": type_, "n": n})()


def _cumulative_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "target": [0, 1, 0, 1, 0, 1],
            "cumsum_num_credits_earned": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "frac_courses_passed": [0.1, 0.2, 0.3, 0.8, 0.9, 1.0],
        }
    )


@pytest.mark.parametrize(
    ("type_", "n"),
    [("first", None), ("first_within_cohort", None), ("nth", 0)],
)
def test_first_term_checkpoint_drops_cumulative_features(type_: str, n: int | None):
    selected = fs.select_features(
        _cumulative_frame(),
        non_feature_cols=["target"],
        force_include_cols=["cumsum_num_credits_earned"],
        target_col="target",
        collinear_threshold=None,
        checkpoint=_checkpoint(type_, n),
    )
    assert "cumsum_num_credits_earned" not in selected.columns
    assert "frac_courses_passed" in selected.columns
    assert "target" in selected.columns


@pytest.mark.parametrize(
    ("checkpoint",),
    [
        (None,),
        (_checkpoint("nth", 1),),
        (_checkpoint("first_at_num_credits_earned"),),
    ],
)
def test_later_checkpoint_keeps_cumulative_features(checkpoint: object | None):
    selected = fs.select_features(
        _cumulative_frame(),
        non_feature_cols=["target"],
        target_col="target",
        collinear_threshold=None,
        checkpoint=checkpoint,
    )
    assert "cumsum_num_credits_earned" in selected.columns
    assert "frac_courses_passed" in selected.columns


def _stronger_cumulative_frame() -> pd.DataFrame:
    """Term credits are unrelated to the target. The running total tracks it."""
    return pd.DataFrame(
        {
            "target": [0, 0, 0, 1, 1, 1],
            "num_credits_earned": [3.0, 6.0, 3.0, 6.0, 3.0, 6.0],
            "cumsum_num_credits_earned": [1.0, 2.0, 3.0, 10.0, 11.0, 12.0],
            "cumfrac_terms_enrolled": [1.0, 0.5, 1.0, 0.5, 1.0, 0.5],
            "frac_courses_passed": [0.2, 0.4, 0.3, 0.8, 0.9, 0.7],
        }
    )


def test_first_term_drops_cumulative_features_even_when_they_score_higher():
    selected = fs.select_features(
        _stronger_cumulative_frame(),
        non_feature_cols=["target"],
        target_col="target",
        collinear_threshold=None,
        checkpoint=_checkpoint("first_within_cohort"),
    )
    assert "cumsum_num_credits_earned" not in selected.columns
    assert "cumfrac_terms_enrolled" not in selected.columns
    assert "num_credits_earned" in selected.columns
    assert "frac_courses_passed" in selected.columns


def test_apply_feature_family_quotas_uses_the_passed_families():
    source = pd.DataFrame(
        {
            "term_prop_courses_grade_f": [0.1, 0.2, 0.3, 0.4],
            "term_prop_courses_grade_p": [0.4, 0.3, 0.2, 0.1],
            "term_prop_courses_grade_w": [1.0, 0.0, 1.0, 0.0],
            "term_prop_courses_grade_i": [0.0, 1.0, 0.0, 1.0],
            "has_taken_sta_2023": [1.0, 1.0, 0.0, 0.0],
        }
    )
    kept = fs.apply_feature_family_quotas(
        source,
        source,
        candidate_cols=list(source.columns),
        feature_families={
            "grades": [
                "term_prop_courses_grade_f",
                "term_prop_courses_grade_p",
                "term_prop_courses_grade_w",
                "term_prop_courses_grade_i",
            ]
        },
        aucs=pd.Series(
            {
                "term_prop_courses_grade_f": 0.9,
                "term_prop_courses_grade_p": 0.8,
                "term_prop_courses_grade_w": 0.7,
                "term_prop_courses_grade_i": 0.6,
            }
        ),
    )
    assert "term_prop_courses_grade_i" not in kept.columns
    assert "term_prop_courses_grade_f" in kept.columns
    assert "has_taken_sta_2023" in kept.columns


def test_feature_selection_config_dumps_families():
    from edvise.configs.feature_selection import FeatureSelectionConfig

    families = {"grades": ["term_prop_courses_grade_f"]}
    dumped = FeatureSelectionConfig(feature_families=families).model_dump()
    assert dumped["feature_families"] == families
    assert FeatureSelectionConfig().feature_families is None


def test_selection_params_reads_the_config():
    class _Section:
        def model_dump(self):
            return {
                "incomplete_threshold": 0.2,
                "collinear_threshold": 10.0,
                "feature_families": {"grades": ["term_prop_courses_grade_f"]},
            }

    class _Modeling:
        feature_selection = _Section()

    class _Preprocessing:
        checkpoint = object()

    class _Cfg:
        modeling = _Modeling()
        non_feature_cols = ["student_id", "target"]
        target_col = "target"
        random_state = 12345
        preprocessing = _Preprocessing()

    cfg = _Cfg()
    params = fs.selection_params(cfg)
    assert params["target_col"] == "target"
    assert params["random_state"] == 12345
    assert params["checkpoint"] is cfg.preprocessing.checkpoint
    assert params["non_feature_cols"] == ["student_id", "target"]
    assert params["feature_families"] == {"grades": ["term_prop_courses_grade_f"]}


def test_later_checkpoint_keeps_the_stronger_cumulative_credit_column():
    selected = fs.select_features(
        _stronger_cumulative_frame(),
        non_feature_cols=["target"],
        target_col="target",
        collinear_threshold=None,
        checkpoint=_checkpoint("nth", 1),
    )
    assert "cumsum_num_credits_earned" in selected.columns
    assert "num_credits_earned" not in selected.columns
    assert "cumfrac_terms_enrolled" in selected.columns
