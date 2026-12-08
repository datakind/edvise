"""Tests for cohort feature heat map calculations."""

from __future__ import annotations

import pandas as pd
import pytest

from edvise.heatmap.compute import (
    compute_feature_summary,
    compute_frequency_by_rank,
    filter_by_support_score,
    unwrap_excel_csv_text,
    validate_top_n,
)


def _sample_inference_output() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Student ID": ["1", "2", "3", "4"],
            "Support Score": ['="0.90"', '="0.70"', '="0.20"', '="0.55"'],
            "Indicator_1_Name": [
                '="dual enrollment"',
                '="dual enrollment"',
                '="program"',
                '="GPA"',
            ],
            "Indicator_1_Value": ['="1"', '="0"', '="MISSING"', '="3.1"'],
            "Indicator_1_Importance": ['="0.20"', '="0.10"', '="-0.05"', '="0.15"'],
            "Indicator_2_Name": [
                '="GPA"',
                '="AP credits"',
                '="hybrid"',
                '="dual enrollment"',
            ],
            "Indicator_2_Value": ['="2.5"', '="3"', '="1"', '="1"'],
            "Indicator_2_Importance": ['="0.08"', '="0.12"', '="-0.02"', '="0.05"'],
        }
    )


def test_unwrap_excel_csv_text():
    assert unwrap_excel_csv_text('="0.90"') == "0.90"
    assert unwrap_excel_csv_text('="say ""hi"""') == 'say "hi"'
    assert unwrap_excel_csv_text("plain") == "plain"


def test_validate_top_n_defaults_and_rejects_invalid():
    assert validate_top_n(None) == 10
    assert validate_top_n(5) == 5
    with pytest.raises(ValueError, match="top_n must be one of"):
        validate_top_n(7)


def test_filter_by_support_score_is_inclusive():
    filtered = filter_by_support_score(
        _sample_inference_output(), min_score=0.55, max_score=1.0
    )
    assert len(filtered) == 3
    assert set(filtered["Support Score"].tolist()) == {0.90, 0.70, 0.55}


def test_compute_frequency_by_rank_full_sample_default_top_n():
    result = compute_frequency_by_rank(_sample_inference_output(), top_n=3)
    assert result["eligible_student_count"] == 4
    assert result["top_n"] == 3
    assert result["min_score"] == 0.0
    assert result["max_score"] == 1.0
    assert result["ranks"] == [1, 2]

    by_name = {row["indicator"]: row for row in result["rows"]}
    assert by_name["dual enrollment"]["rank_counts"] == {"1": 2, "2": 1}
    assert by_name["dual enrollment"]["total_count"] == 3
    assert by_name["dual enrollment"]["rank_of_most_frequent"] == 1


def test_compute_frequency_by_rank_filtered_range():
    result = compute_frequency_by_rank(
        _sample_inference_output(),
        min_score=0.55,
        max_score=1.0,
        top_n=3,
    )
    assert result["eligible_student_count"] == 3
    by_name = {row["indicator"]: row for row in result["rows"]}
    assert "program" not in by_name
    assert by_name["dual enrollment"]["rank_counts"]["1"] == 2


def test_compute_feature_summary_numeric_and_text_values():
    result = compute_feature_summary(
        _sample_inference_output(),
        min_score=0.55,
        max_score=1.0,
        top_n=3,
    )
    assert result["eligible_student_count"] == 3
    dual = next(row for row in result["rows"] if row["indicator"] == "dual enrollment")
    assert dual["n"] == 3
    assert dual["importance_mean"] == pytest.approx((0.20 + 0.10 + 0.05) / 3)
    assert dual["importance_rms"] is not None
    assert dual["value_mean_or_mode"] == pytest.approx((1 + 0 + 1) / 3)


def test_feature_prefix_columns_are_supported():
    df = pd.DataFrame(
        {
            "Support Score": [0.8, 0.9],
            "Feature_1_Name": ["alpha", "alpha"],
            "Feature_1_Value": [1, 2],
            "Feature_1_Importance": [0.1, 0.2],
        }
    )
    result = compute_frequency_by_rank(df, top_n=3)
    assert result["rows"][0]["indicator"] == "alpha"
    assert result["rows"][0]["rank_counts"] == {"1": 2}
