import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # headless test env
import pytest
from sklearn.metrics import roc_auc_score

from edvise.modeling.h2o_ml import evaluation, training


def test_build_roc_curve_table_score_passes_own_rounded_threshold():
    # If only thresholds are rounded, 0.12345 >= round(0.12345, 4) is often False.
    y_true = np.array([1, 0])
    y_scores = np.array([0.12345, 0.0])

    roc_df = evaluation.build_roc_curve_table(y_true, y_scores)
    own_thresh = float(np.round(0.12345, 4))
    row = roc_df.loc[roc_df["threshold"] == own_thresh].iloc[0]
    assert row["true_positive"] == 1


def test_build_roc_curve_table_matches_sklearn_auc_on_random_scores():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, size=400)
    y_scores = rng.random(400)

    roc_df = evaluation.build_roc_curve_table(y_true, y_scores).sort_values(
        "false_positive_rate"
    )
    auc_table = float(
        np.trapz(roc_df["true_positive_rate"], roc_df["false_positive_rate"])
    )
    assert auc_table == pytest.approx(roc_auc_score(y_true, y_scores), abs=0.01)


def test_select_classification_threshold_fixed_returns_fallback():
    result = evaluation.select_classification_threshold(
        np.array([0, 1]),
        np.array([0.1, 0.9]),
        strategy="fixed",
        fallback_threshold=0.45,
    )
    assert result.threshold == pytest.approx(0.45)
    assert result.strategy == "fixed"
    assert result.youden_j is None


def test_select_classification_threshold_youden_j_picks_best_on_grid():
    # Perfect separation: negatives <= 0.4, positives >= 0.8
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.4, 0.8, 0.9, 0.95])

    result = evaluation.select_classification_threshold(
        y_true,
        y_prob,
        strategy="youden_j",
        fallback_threshold=0.5,
        min_class_count=1,
    )

    assert result.strategy == "youden_j"
    assert result.selection_split == "validate"
    assert result.fallback_reason is None
    # Any cutoff in (0.4, 0.8] is perfect; tie-break prefers closest to 0.5
    assert result.threshold == pytest.approx(0.5)
    assert result.youden_j == pytest.approx(1.0)
    assert result.tpr == pytest.approx(1.0)
    assert result.fpr == pytest.approx(0.0)
    assert result.n_positives == 3
    assert result.n_negatives == 3


def test_select_classification_threshold_youden_j_tiebreak_lower_when_equidistant():
    # Coarse grid so 0.4 and 0.6 are the only perfect cutoffs and equidistant from 0.5
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.35, 0.65, 0.9])

    result = evaluation.select_classification_threshold(
        y_true,
        y_prob,
        strategy="youden_j",
        fallback_threshold=0.5,
        grid_step=0.2,
        min_class_count=1,
    )
    assert result.threshold == pytest.approx(0.4)
    assert result.youden_j == pytest.approx(1.0)


def test_select_classification_threshold_youden_j_honors_sample_weights():
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.2, 0.6, 0.55, 0.9])
    # Huge weight on the negative at 0.6 makes mid cutoffs costly
    weights = np.array([1.0, 100.0, 1.0, 1.0])

    unweighted = evaluation.select_classification_threshold(
        y_true,
        y_prob,
        strategy="youden_j",
        fallback_threshold=0.5,
        min_class_count=1,
    )
    weighted = evaluation.select_classification_threshold(
        y_true,
        y_prob,
        strategy="youden_j",
        fallback_threshold=0.5,
        sample_weight=weights,
        min_class_count=1,
    )

    assert unweighted.strategy == "youden_j"
    assert weighted.strategy == "youden_j"
    assert unweighted.threshold == pytest.approx(0.5)
    assert weighted.threshold == pytest.approx(0.65)


def test_select_classification_threshold_youden_j_falls_back_one_class():
    result = evaluation.select_classification_threshold(
        np.array([1, 1, 1]),
        np.array([0.2, 0.5, 0.9]),
        strategy="youden_j",
        fallback_threshold=0.55,
        min_class_count=1,
    )
    assert result.threshold == pytest.approx(0.55)
    assert result.fallback_reason == "insufficient_label_diversity"


def test_select_classification_threshold_youden_j_falls_back_min_class_count():
    # Both classes present, but below the minimum guardrail
    y_true = np.array([0] * 50 + [1] * 50)
    y_prob = np.concatenate([np.linspace(0.0, 0.4, 50), np.linspace(0.6, 1.0, 50)])

    result = evaluation.select_classification_threshold(
        y_true,
        y_prob,
        strategy="youden_j",
        fallback_threshold=0.5,
        min_class_count=1000,
    )
    assert result.threshold == pytest.approx(0.5)
    assert result.fallback_reason == "insufficient_class_count"
    assert result.n_positives == 50
    assert result.n_negatives == 50


def test_select_classification_threshold_rejects_unknown_strategy():
    with pytest.raises(ValueError, match="Unknown classification_threshold_strategy"):
        evaluation.select_classification_threshold(
            np.array([0, 1]),
            np.array([0.2, 0.8]),
            strategy="not_a_real_strategy",  # type: ignore[arg-type]
            min_class_count=1,
        )


def test_create_and_log_h2o_model_comparison(monkeypatch, tmp_path):
    # Fake leaderboard with only GBM models
    fake_lb = pd.DataFrame(
        {
            "model_id": [
                "GBM_lr_annealing_selection_AutoML_2_20250823_00331_select_model",
                "GBM_grid_1_AutoML_2_20250823_00331_model_119",
                "GBM_grid_1_AutoML_2_20250823_00331_model_167",
            ],
            "logloss": [0.5538, 0.5539, 0.5544],
            "auc": [0.7906, 0.7900, 0.7896],
        }
    )

    class DummyAML:
        leaderboard = fake_lb

    # monkeypatch utils._to_pandas to return our fake lb
    monkeypatch.setattr(evaluation.utils, "_to_pandas", lambda _: fake_lb)

    # monkeypatch mlflow.log_figure so it doesn’t try to actually log
    called = {}

    def fake_log_figure(fig, artifact_path):
        called["artifact_path"] = artifact_path

    monkeypatch.setattr(evaluation.mlflow, "log_figure", fake_log_figure)
    monkeypatch.setattr(evaluation.mlflow, "active_run", lambda: True)

    # Run the function
    best = evaluation.create_and_log_h2o_model_comparison(
        DummyAML(), artifact_path="model_comparison.png"
    )

    # Assertions
    assert "framework" in best.columns
    assert set(best["framework"]) <= training.VALID_H2O_FRAMEWORKS
    # Best logloss should be the first row (lowest value)
    assert best.iloc[0]["logloss"] == pytest.approx(min(fake_lb["logloss"]))
    # MLflow log was called with expected path
    assert called["artifact_path"] == "model_comparison.png"
